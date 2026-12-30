"""SQLite WAL durable store for events, incidence, fragments, manifests, journals, and receipts."""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from erasure.checkpoints import (
    decode_node_state,
    decode_shard,
    encode_node_state,
    encode_shard,
    fragment_content_hash,
)
from erasure.types import (
    BudgetInfeasibleError,
    CODEC_VERSION,
    Event,
    IncompatibleModelError,
    JOURNAL_INDEX_ENTRY_BYTES,
    JOURNAL_ROW_FIXED_BYTES,
    MANIFEST_ENTRY_FIXED_BYTES,
    MANIFEST_ROW_FIXED_BYTES,
    NeighborEntry,
    NodeState,
    Receipt,
    RecoveryError,
    SERVICE_STATE_FIXED_BYTES,
    ServiceConfig,
    fingerprint_targets,
    receipt_logical_bytes,
)

FaultHook = Callable[[str], None]
JOURNAL_TRUST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class BudgetBreakdown:
    """Exact logical byte breakdown of committed repair artifacts and common store."""

    budget_b: int
    total_repair_bytes: int
    unique_fragment_bytes: int
    manifest_bytes: int
    service_state_bytes: int
    receipt_bytes: int
    journal_bytes: int
    journal_index_bytes: int
    common_event_bytes: int
    common_incidence_bytes: int
    num_unique_fragments: int
    num_manifests: int
    num_journal_entries: int
    num_receipts: int
    db_file_bytes: int
    wal_file_bytes: int
    shm_file_bytes: int

    @property
    def within_budget(self) -> bool:
        return self.total_repair_bytes <= self.budget_b

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "budget_b": self.budget_b,
            "total_repair_bytes": self.total_repair_bytes,
            "unique_fragment_bytes": self.unique_fragment_bytes,
            "manifest_bytes": self.manifest_bytes,
            "service_state_bytes": self.service_state_bytes,
            "receipt_bytes": self.receipt_bytes,
            "journal_bytes": self.journal_bytes,
            "journal_index_bytes": self.journal_index_bytes,
            "common_event_bytes": self.common_event_bytes,
            "common_incidence_bytes": self.common_incidence_bytes,
            "num_unique_fragments": self.num_unique_fragments,
            "num_manifests": self.num_manifests,
            "num_journal_entries": self.num_journal_entries,
            "num_receipts": self.num_receipts,
            "db_file_bytes": self.db_file_bytes,
            "wal_file_bytes": self.wal_file_bytes,
            "shm_file_bytes": self.shm_file_bytes,
            "within_budget": self.within_budget,
        }


@dataclass(frozen=True)
class ServiceStateRow:
    """Snapshot of the single service_state row."""

    active_epoch: int
    head_position: int
    next_position: int
    last_timestamp: float | None
    last_event_id: str | None
    anchor_cut: int
    anchor_manifest_id: int | None
    head_manifest_id: int | None
    model_id: str
    config_hash: str
    policy: str
    horizon_h: int
    budget_b: int
    shard_size: int
    num_nodes: int
    memory_dim: int
    codec_version: int
    replay_on_restart: bool
    retry_ttl_epochs: int
    journal_min_cut: int | None
    feature_dim: int = 0
    checkpoint_interval: int = 20
    anchor_rollover_chunk: int = 10
    top_k: int = 5
    work_limit: int = 10000
    journal_index_enabled: bool = True


@dataclass(frozen=True)
class ManifestInfo:
    manifest_id: int
    cut: int
    epoch: int
    kind: str
    valid: bool
    created_epoch: int
    byte_length: int


@dataclass(frozen=True)
class JournalRecord:
    position: int
    event_id: str
    source: int
    destination: int
    pre_src: NodeState
    pre_dst: NodeState
    post_src: NodeState
    post_dst: NodeState
    epoch: int


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    position INTEGER PRIMARY KEY,
    event_id TEXT UNIQUE NOT NULL,
    timestamp REAL NOT NULL,
    source INTEGER NOT NULL,
    destination INTEGER NOT NULL,
    feature_blob BLOB NOT NULL,
    is_post_deploy INTEGER NOT NULL,
    edge_type TEXT NOT NULL DEFAULT 'all'
);

CREATE INDEX IF NOT EXISTS idx_events_event_id ON events(event_id);

CREATE TABLE IF NOT EXISTS tombstones (
    position INTEGER PRIMARY KEY,
    deletion_epoch INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS incidence (
    node_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    event_id TEXT NOT NULL,
    PRIMARY KEY (node_id, position)
);

CREATE INDEX IF NOT EXISTS idx_incidence_node_pos_desc ON incidence(node_id, position DESC);

CREATE TABLE IF NOT EXISTS fragments (
    fragment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT UNIQUE NOT NULL,
    shard_id INTEGER NOT NULL,
    state_bytes BLOB NOT NULL,
    codec_version INTEGER NOT NULL,
    byte_length INTEGER NOT NULL,
    created_epoch INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS manifests (
    manifest_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cut INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    kind TEXT NOT NULL,
    valid INTEGER NOT NULL DEFAULT 1,
    created_epoch INTEGER NOT NULL,
    byte_length INTEGER NOT NULL,
    UNIQUE(cut, epoch, kind)
);

CREATE TABLE IF NOT EXISTS manifest_fragments (
    manifest_id INTEGER NOT NULL REFERENCES manifests(manifest_id) ON DELETE CASCADE,
    shard_id INTEGER NOT NULL,
    fragment_id INTEGER NOT NULL REFERENCES fragments(fragment_id),
    PRIMARY KEY (manifest_id, shard_id)
);

CREATE TABLE IF NOT EXISTS service_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active_epoch INTEGER NOT NULL,
    head_position INTEGER NOT NULL,
    next_position INTEGER NOT NULL,
    last_timestamp REAL,
    last_event_id TEXT,
    anchor_cut INTEGER NOT NULL,
    anchor_manifest_id INTEGER REFERENCES manifests(manifest_id),
    head_manifest_id INTEGER REFERENCES manifests(manifest_id),
    model_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    policy TEXT NOT NULL,
    horizon_h INTEGER NOT NULL,
    budget_b INTEGER NOT NULL,
    shard_size INTEGER NOT NULL,
    num_nodes INTEGER NOT NULL,
    memory_dim INTEGER NOT NULL,
    codec_version INTEGER NOT NULL,
    replay_on_restart INTEGER NOT NULL,
    retry_ttl_epochs INTEGER NOT NULL,
    journal_min_cut INTEGER,
    feature_dim INTEGER NOT NULL DEFAULT 0,
    checkpoint_interval INTEGER NOT NULL DEFAULT 20,
    anchor_rollover_chunk INTEGER NOT NULL DEFAULT 10,
    top_k INTEGER NOT NULL DEFAULT 5,
    work_limit INTEGER NOT NULL DEFAULT 10000,
    journal_index_enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS deletion_receipts (
    request_id TEXT PRIMARY KEY,
    target_fingerprint TEXT NOT NULL,
    target_positions_json TEXT NOT NULL,
    target_event_ids_json TEXT NOT NULL,
    status TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    head_position INTEGER NOT NULL,
    fallback_reason TEXT,
    created_at_epoch INTEGER NOT NULL,
    expires_at_epoch INTEGER NOT NULL,
    byte_length INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS journal_entries (
    position INTEGER PRIMARY KEY,
    event_id TEXT NOT NULL,
    source INTEGER NOT NULL,
    destination INTEGER NOT NULL,
    pre_src BLOB NOT NULL,
    pre_dst BLOB NOT NULL,
    post_src BLOB NOT NULL,
    post_dst BLOB NOT NULL,
    epoch INTEGER NOT NULL,
    byte_length INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS journal_index (
    node_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY (node_id, position)
);

CREATE TABLE IF NOT EXISTS model_blobs (
    model_id TEXT PRIMARY KEY,
    weights_bytes BLOB NOT NULL,
    config_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS budget_counters (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    frag_count INTEGER NOT NULL,
    frag_bytes INTEGER NOT NULL,
    man_count INTEGER NOT NULL,
    man_bytes INTEGER NOT NULL,
    rec_count INTEGER NOT NULL,
    rec_bytes INTEGER NOT NULL,
    j_count INTEGER NOT NULL,
    j_bytes INTEGER NOT NULL,
    ji_count INTEGER NOT NULL
);
"""

_BUDGET_TRIGGERS_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_frag_ai AFTER INSERT ON fragments BEGIN
    UPDATE budget_counters SET frag_count = frag_count + 1, frag_bytes = frag_bytes + NEW.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_frag_au AFTER UPDATE OF byte_length ON fragments BEGIN
    UPDATE budget_counters SET frag_bytes = frag_bytes + NEW.byte_length - OLD.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_frag_ad AFTER DELETE ON fragments BEGIN
    UPDATE budget_counters SET frag_count = frag_count - 1, frag_bytes = frag_bytes - OLD.byte_length WHERE id = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_man_ai AFTER INSERT ON manifests WHEN NEW.valid = 1 BEGIN
    UPDATE budget_counters SET man_count = man_count + 1, man_bytes = man_bytes + NEW.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_man_au AFTER UPDATE OF valid, byte_length ON manifests BEGIN
    UPDATE budget_counters SET
        man_count = man_count + (CASE WHEN NEW.valid = 1 THEN 1 ELSE 0 END) - (CASE WHEN OLD.valid = 1 THEN 1 ELSE 0 END),
        man_bytes = man_bytes + (CASE WHEN NEW.valid = 1 THEN NEW.byte_length ELSE 0 END) - (CASE WHEN OLD.valid = 1 THEN OLD.byte_length ELSE 0 END)
    WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_man_ad AFTER DELETE ON manifests WHEN OLD.valid = 1 BEGIN
    UPDATE budget_counters SET man_count = man_count - 1, man_bytes = man_bytes - OLD.byte_length WHERE id = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_rec_ai AFTER INSERT ON deletion_receipts BEGIN
    UPDATE budget_counters SET rec_count = rec_count + 1, rec_bytes = rec_bytes + NEW.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_rec_au AFTER UPDATE OF byte_length ON deletion_receipts BEGIN
    UPDATE budget_counters SET rec_bytes = rec_bytes + NEW.byte_length - OLD.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_rec_ad AFTER DELETE ON deletion_receipts BEGIN
    UPDATE budget_counters SET rec_count = rec_count - 1, rec_bytes = rec_bytes - OLD.byte_length WHERE id = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_j_ai AFTER INSERT ON journal_entries BEGIN
    UPDATE budget_counters SET j_count = j_count + 1, j_bytes = j_bytes + NEW.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_j_au AFTER UPDATE OF byte_length ON journal_entries BEGIN
    UPDATE budget_counters SET j_bytes = j_bytes + NEW.byte_length - OLD.byte_length WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_j_ad AFTER DELETE ON journal_entries BEGIN
    UPDATE budget_counters SET j_count = j_count - 1, j_bytes = j_bytes - OLD.byte_length WHERE id = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_ji_ai AFTER INSERT ON journal_index BEGIN
    UPDATE budget_counters SET ji_count = ji_count + 1 WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_ji_ad AFTER DELETE ON journal_index BEGIN
    UPDATE budget_counters SET ji_count = ji_count - 1 WHERE id = 1;
END;
"""


class SQLiteStore:
    """Durable SQLite store enforcing WAL mode, synchronous=FULL, and foreign keys."""

    def __init__(self, db_path: str | Path, *, check_same_thread: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None lets us manage BEGIN IMMEDIATE / COMMIT / ROLLBACK explicitly.
        self.conn = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=check_same_thread,
        )
        self.conn.row_factory = sqlite3.Row
        self.journal_mode, self.synchronous_level = self._configure_pragmas()
        self.conn.executescript(_SCHEMA_SQL)
        self._ensure_schema_migrations()

    def _ensure_schema_migrations(self) -> None:
        """Idempotently add newer columns when opening legacy SQLite DBs."""
        ev_cols = {str(r["name"]) for r in self.conn.execute("PRAGMA table_info(events)").fetchall()}
        if "edge_type" not in ev_cols:
            self.conn.execute("ALTER TABLE events ADD COLUMN edge_type TEXT NOT NULL DEFAULT 'all'")
        st_cols = {str(r["name"]) for r in self.conn.execute("PRAGMA table_info(service_state)").fetchall()}
        migrations = [
            ("feature_dim", "INTEGER NOT NULL DEFAULT 0"),
            ("checkpoint_interval", "INTEGER NOT NULL DEFAULT 20"),
            ("anchor_rollover_chunk", "INTEGER NOT NULL DEFAULT 10"),
            ("top_k", "INTEGER NOT NULL DEFAULT 5"),
            ("work_limit", "INTEGER NOT NULL DEFAULT 10000"),
            ("journal_index_enabled", "INTEGER NOT NULL DEFAULT 1"),
        ]
        for col, ddl in migrations:
            if col not in st_cols:
                self.conn.execute(f"ALTER TABLE service_state ADD COLUMN {col} {ddl}")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS tombstones (position INTEGER PRIMARY KEY, deletion_epoch INTEGER NOT NULL)"
        )
        if self.conn.execute("PRAGMA user_version").fetchone()[0] < JOURNAL_TRUST_SCHEMA_VERSION:
            self.begin()
            try:
                if self.conn.execute("PRAGMA user_version").fetchone()[0] < JOURNAL_TRUST_SCHEMA_VERSION:
                    # Legacy fallback commits could leave stale but complete journal suffixes.
                    self.conn.execute("DELETE FROM journal_index")
                    self.conn.execute("DELETE FROM journal_entries")
                    self.conn.execute("UPDATE service_state SET journal_min_cut = NULL")
                    self.conn.execute(f"PRAGMA user_version = {JOURNAL_TRUST_SCHEMA_VERSION}")
                self.commit()
            except BaseException:
                self.rollback()
                raise
        self._ensure_budget_counters()

    def _ensure_budget_counters(self) -> None:
        """Initialize the O(1) budget_counters row and install atomic SQLite triggers."""
        row = self.conn.execute("SELECT 1 FROM budget_counters WHERE id = 1").fetchone()
        if row is None:
            self.begin()
            try:
                if self.conn.execute("SELECT 1 FROM budget_counters WHERE id = 1").fetchone() is None:
                    self.conn.execute(
                        """
                        INSERT INTO budget_counters (
                            id, frag_count, frag_bytes, man_count, man_bytes,
                            rec_count, rec_bytes, j_count, j_bytes, ji_count
                        )
                        SELECT
                            1,
                            (SELECT COUNT(*) FROM fragments),
                            (SELECT COALESCE(SUM(byte_length), 0) FROM fragments),
                            (SELECT COUNT(*) FROM manifests WHERE valid = 1),
                            (SELECT COALESCE(SUM(byte_length), 0) FROM manifests WHERE valid = 1),
                            (SELECT COUNT(*) FROM deletion_receipts),
                            (SELECT COALESCE(SUM(byte_length), 0) FROM deletion_receipts),
                            (SELECT COUNT(*) FROM journal_entries),
                            (SELECT COALESCE(SUM(byte_length), 0) FROM journal_entries),
                            (SELECT COUNT(*) FROM journal_index)
                        """
                    )
                self.commit()
            except BaseException:
                self.rollback()
                raise
        self.conn.executescript(_BUDGET_TRIGGERS_SQL)

    def rebuild_budget_counters(self) -> None:
        """Recompute budget_counters from table metadata (maintenance/migration helper)."""
        self.conn.execute(
            """
            UPDATE budget_counters SET
                frag_count = (SELECT COUNT(*) FROM fragments),
                frag_bytes = (SELECT COALESCE(SUM(byte_length), 0) FROM fragments),
                man_count = (SELECT COUNT(*) FROM manifests WHERE valid = 1),
                man_bytes = (SELECT COALESCE(SUM(byte_length), 0) FROM manifests WHERE valid = 1),
                rec_count = (SELECT COUNT(*) FROM deletion_receipts),
                rec_bytes = (SELECT COALESCE(SUM(byte_length), 0) FROM deletion_receipts),
                j_count = (SELECT COUNT(*) FROM journal_entries),
                j_bytes = (SELECT COALESCE(SUM(byte_length), 0) FROM journal_entries),
                ji_count = (SELECT COUNT(*) FROM journal_index)
            WHERE id = 1
            """
        )

    def _configure_pragmas(self) -> tuple[str, int]:
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        # Required so INSERT OR REPLACE fires DELETE triggers for replaced rows (keeps budget_counters exact).
        self.conn.execute("PRAGMA recursive_triggers = ON;")
        mode_row = self.conn.execute("PRAGMA journal_mode = WAL;").fetchone()
        mode = str(mode_row[0]).lower() if mode_row else ""
        if mode != "wal":
            raise RuntimeError(f"Expected SQLite WAL mode, got {mode!r}")
        self.conn.execute("PRAGMA synchronous = FULL;")
        sync_row = self.conn.execute("PRAGMA synchronous;").fetchone()
        sync_level = int(sync_row[0]) if sync_row else -1
        if sync_level != 2:  # FULL == 2 in SQLite
            raise RuntimeError(f"Expected SQLite synchronous=FULL (2), got {sync_level}")
        fk_row = self.conn.execute("PRAGMA foreign_keys;").fetchone()
        if not fk_row or int(fk_row[0]) != 1:
            raise RuntimeError("Failed to enable SQLite foreign_keys")
        return mode, sync_level

    def close(self) -> None:
        self.conn.close()

    def is_initialized(self) -> bool:
        row = self.conn.execute("SELECT 1 FROM service_state WHERE id = 1").fetchone()
        return row is not None

    def get_service_state(self) -> ServiceStateRow:
        row = self.conn.execute("SELECT * FROM service_state WHERE id = 1").fetchone()
        if row is None:
            raise RecoveryError("Database service_state is missing (uninitialized store)")
        return ServiceStateRow(
            active_epoch=int(row["active_epoch"]),
            head_position=int(row["head_position"]),
            next_position=int(row["next_position"]),
            last_timestamp=float(row["last_timestamp"]) if row["last_timestamp"] is not None else None,
            last_event_id=str(row["last_event_id"]) if row["last_event_id"] is not None else None,
            anchor_cut=int(row["anchor_cut"]),
            anchor_manifest_id=int(row["anchor_manifest_id"]) if row["anchor_manifest_id"] is not None else None,
            head_manifest_id=int(row["head_manifest_id"]) if row["head_manifest_id"] is not None else None,
            model_id=str(row["model_id"]),
            config_hash=str(row["config_hash"]),
            policy=str(row["policy"]),
            horizon_h=int(row["horizon_h"]),
            budget_b=int(row["budget_b"]),
            shard_size=int(row["shard_size"]),
            num_nodes=int(row["num_nodes"]),
            memory_dim=int(row["memory_dim"]),
            codec_version=int(row["codec_version"]),
            replay_on_restart=bool(row["replay_on_restart"]),
            retry_ttl_epochs=int(row["retry_ttl_epochs"]),
            journal_min_cut=int(row["journal_min_cut"]) if row["journal_min_cut"] is not None else None,
            feature_dim=int(row["feature_dim"]),
            checkpoint_interval=int(row["checkpoint_interval"]),
            anchor_rollover_chunk=int(row["anchor_rollover_chunk"]),
            top_k=int(row["top_k"]),
            work_limit=int(row["work_limit"]),
            journal_index_enabled=bool(row["journal_index_enabled"]),
        )

    def verify_compatibility(self, config: ServiceConfig) -> None:
        state = self.get_service_state()
        if state.model_id != config.model_id:
            raise IncompatibleModelError(
                f"Model mismatch: store={state.model_id} != config={config.model_id}"
            )
        if state.codec_version != config.codec_version:
            raise IncompatibleModelError(
                f"Codec mismatch: store={state.codec_version} != config={config.codec_version}"
            )
        if state.num_nodes != config.num_nodes or state.memory_dim != config.memory_dim:
            raise IncompatibleModelError(
                f"Shape mismatch: store=({state.num_nodes},{state.memory_dim}) "
                f"!= config=({config.num_nodes},{config.memory_dim})"
            )
        if state.feature_dim not in (0, config.feature_dim):
            raise IncompatibleModelError(
                f"Feature dim mismatch: store={state.feature_dim} != config={config.feature_dim}"
            )
        if state.policy != config.policy:
            raise IncompatibleModelError(
                f"Policy mismatch: store={state.policy} != config={config.policy}"
            )
        if state.horizon_h != config.horizon_h or state.budget_b != config.budget_b:
            raise IncompatibleModelError(
                f"Constraint mismatch: store=(H={state.horizon_h},B={state.budget_b}) "
                f"!= config=(H={config.horizon_h},B={config.budget_b})"
            )
        if state.shard_size != config.shard_size:
            raise IncompatibleModelError(
                f"Shard size mismatch: store={state.shard_size} != config={config.shard_size}"
            )
        if state.top_k != config.top_k:
            raise IncompatibleModelError(
                f"top_k mismatch: store={state.top_k} != config={config.top_k}"
            )
        if state.checkpoint_interval != config.checkpoint_interval:
            raise IncompatibleModelError(
                f"checkpoint_interval mismatch: store={state.checkpoint_interval} != config={config.checkpoint_interval}"
            )
        if state.anchor_rollover_chunk != config.anchor_rollover_chunk:
            raise IncompatibleModelError(
                f"anchor_rollover_chunk mismatch: store={state.anchor_rollover_chunk} != config={config.anchor_rollover_chunk}"
            )
        if state.work_limit != config.work_limit:
            raise IncompatibleModelError(
                f"work_limit mismatch: store={state.work_limit} != config={config.work_limit}"
            )
        if state.retry_ttl_epochs != config.retry_ttl_epochs:
            raise IncompatibleModelError(
                f"retry_ttl_epochs mismatch: store={state.retry_ttl_epochs} != config={config.retry_ttl_epochs}"
            )
        if bool(state.journal_index_enabled) != bool(config.journal_index_enabled):
            raise IncompatibleModelError(
                f"journal_index_enabled mismatch: store={state.journal_index_enabled} != config={config.journal_index_enabled}"
            )
        if state.config_hash != config.config_hash():
            raise IncompatibleModelError(
                f"config_hash mismatch: store={state.config_hash} != config={config.config_hash()}"
            )

    def begin(self) -> None:
        self.conn.execute("BEGIN IMMEDIATE;")

    def commit(self) -> None:
        self.conn.execute("COMMIT;")

    def rollback(self) -> None:
        if self.conn.in_transaction:
            self.conn.execute("ROLLBACK;")

    @contextmanager
    def write_transaction(self, *, on_uncertain_commit: Callable[[], None] | None = None) -> Iterator[None]:
        """Roll back on any interruption, including interrupts before COMMIT."""
        if self.conn.in_transaction:
            raise sqlite3.OperationalError("A write transaction is already active")
        try:
            self.begin()
            yield
        except BaseException:
            self.rollback()
            raise
        if not self.conn.in_transaction:
            return  # The caller explicitly abandoned this attempt.
        try:
            self.commit()
        except BaseException:
            if self.conn.in_transaction:
                self.rollback()
            elif on_uncertain_commit is not None:
                on_uncertain_commit()
            raise

    def wal_checkpoint_truncate(self) -> None:
        """Explicitly checkpoint WAL pages (used only at controlled measurement points)."""
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def integrity_check(self) -> list[str]:
        """Run SQLite PRAGMA integrity_check and return result rows (['ok'] when healthy)."""
        return [str(r[0]) for r in self.conn.execute("PRAGMA integrity_check;").fetchall()]

    def event_count(self) -> int:
        """Return the number of active (non-deleted) events currently stored."""
        return int(self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    def store_model_blob(self, model_id: str, weights_bytes: bytes, config_dict: dict) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO model_blobs (model_id, weights_bytes, config_json)
            VALUES (?, ?, ?)
            """,
            (model_id, weights_bytes, json.dumps(config_dict, sort_keys=True)),
        )

    def load_model_blob(self, model_id: str) -> tuple[bytes, dict] | None:
        row = self.conn.execute(
            "SELECT weights_bytes, config_json FROM model_blobs WHERE model_id = ?",
            (model_id,),
        ).fetchone()
        if row is None:
            return None
        return bytes(row["weights_bytes"]), json.loads(row["config_json"])

    def verify_model_digest(self, model_id: str, weights_bytes: bytes) -> dict[str, object]:
        """Verify serialized weights match the digest bound in ``model_blobs`` (if bound).

        Backward-compatible: legacy DBs without a stored ``model_blobs`` row report
        ``bound=False`` and ``match=True``.
        """
        actual_sha = hashlib.sha256(weights_bytes).hexdigest()
        stored = self.load_model_blob(model_id)
        if stored is None:
            return {
                "model_id": model_id,
                "bound": False,
                "match": True,
                "expected_sha256": None,
                "actual_sha256": actual_sha,
            }
        blob, _ = stored
        expected_sha = hashlib.sha256(blob).hexdigest()
        return {
            "model_id": model_id,
            "bound": True,
            "match": expected_sha == actual_sha,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
        }

    def storage_health(self) -> dict[str, int | str]:
        """Report physical SQLite file sizes, page/freelist metrics, and auto_vacuum mode."""
        db_b, wal_b, shm_b = self.physical_file_sizes()
        page_size = int(self.conn.execute("PRAGMA page_size;").fetchone()[0])
        page_count = int(self.conn.execute("PRAGMA page_count;").fetchone()[0])
        freelist_count = int(self.conn.execute("PRAGMA freelist_count;").fetchone()[0])
        av_code = int(self.conn.execute("PRAGMA auto_vacuum;").fetchone()[0])
        av_name = {0: "NONE", 1: "FULL", 2: "INCREMENTAL"}.get(av_code, str(av_code))
        return {
            "db_file_bytes": db_b,
            "wal_file_bytes": wal_b,
            "shm_file_bytes": shm_b,
            "page_size": page_size,
            "page_count": page_count,
            "freelist_count": freelist_count,
            "freelist_bytes": freelist_count * page_size,
            "auto_vacuum": av_name,
        }

    def compact(self, *, full_vacuum: bool = False) -> dict[str, object]:
        """Truncate WAL and optionally reclaim freelist pages via incremental/full vacuum."""
        before = self.storage_health()
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        if full_vacuum:
            self.conn.execute("VACUUM;")
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        elif before["auto_vacuum"] == "INCREMENTAL" and int(before["freelist_count"]) > 0:
            self.conn.execute("PRAGMA incremental_vacuum;")
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        after = self.storage_health()
        return {
            "full_vacuum": full_vacuum,
            "before": before,
            "after": after,
            "reclaimed_wal_bytes": int(before["wal_file_bytes"]) - int(after["wal_file_bytes"]),
            "reclaimed_db_bytes": int(before["db_file_bytes"]) - int(after["db_file_bytes"]),
        }

    # ------------------------------------------------------------------
    # Fragment & manifest operations (must be called inside a transaction)
    # ------------------------------------------------------------------

    def _upsert_fragment(
        self,
        shard_id: int,
        state_bytes: bytes,
        epoch: int,
        codec_version: int = CODEC_VERSION,
    ) -> tuple[int, bool, int]:
        """Insert immutable fragment if not already present.

        Returns (fragment_id, created_new, byte_length).
        """
        content_hash = fragment_content_hash(shard_id, state_bytes, codec_version)
        existing = self.conn.execute(
            "SELECT fragment_id, byte_length FROM fragments WHERE content_hash = ?",
            (content_hash,),
        ).fetchone()
        if existing is not None:
            return int(existing["fragment_id"]), False, int(existing["byte_length"])
        byte_len = len(state_bytes)
        cur = self.conn.execute(
            """
            INSERT INTO fragments (content_hash, shard_id, state_bytes, codec_version, byte_length, created_epoch)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (content_hash, shard_id, state_bytes, codec_version, byte_len, epoch),
        )
        return int(cur.lastrowid), True, byte_len

    def write_snapshot_manifest(
        self,
        *,
        cut: int,
        epoch: int,
        kind: str,
        memories: np.ndarray | None,
        timestamps: np.ndarray | None,
        config: ServiceConfig,
        reuse_fragment_map: dict[int, int] | None = None,
        shard_overrides: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[int, int, int, int, int]:
        """Write a complete manifest mapping every shard to a fragment.

        When ``shard_overrides`` supplies ``(shard_mem, shard_ts)`` for every non-reused
        shard, ``memories`` and ``timestamps`` may be ``None`` to avoid full-graph copies.

        Returns (manifest_id, fragments_reused, fragments_written, bytes_written, bytes_reused).
        """
        num_shards = config.num_shards()
        manifest_bytes = MANIFEST_ROW_FIXED_BYTES + num_shards * MANIFEST_ENTRY_FIXED_BYTES

        existing = self.conn.execute(
            "SELECT manifest_id FROM manifests WHERE cut = ? AND epoch = ? AND kind = ?",
            (cut, epoch, kind),
        ).fetchone()
        if existing is not None:
            mid = int(existing["manifest_id"])
            self.conn.execute("DELETE FROM manifest_fragments WHERE manifest_id = ?", (mid,))
            self.conn.execute(
                "UPDATE manifests SET valid = 1, created_epoch = ?, byte_length = ? WHERE manifest_id = ?",
                (epoch, manifest_bytes, mid),
            )
        else:
            cur = self.conn.execute(
                """
                INSERT INTO manifests (cut, epoch, kind, valid, created_epoch, byte_length)
                VALUES (?, ?, ?, 1, ?, ?)
                """,
                (cut, epoch, kind, epoch, manifest_bytes),
            )
            mid = int(cur.lastrowid)

        reused = 0
        written = 0
        bytes_written = 0
        bytes_reused = 0
        reuse_map = reuse_fragment_map or {}
        overrides = shard_overrides or {}

        # Batch byte_length lookup for reused fragments instead of one SELECT per shard.
        reused_fids = sorted({int(fid) for sid, fid in reuse_map.items() if 0 <= sid < num_shards})
        frag_lengths: dict[int, int] = {}
        chunk_size = 900
        for i in range(0, len(reused_fids), chunk_size):
            chunk = reused_fids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            for r in self.conn.execute(
                f"SELECT fragment_id, byte_length FROM fragments WHERE fragment_id IN ({placeholders})",
                chunk,
            ).fetchall():
                frag_lengths[int(r["fragment_id"])] = int(r["byte_length"])

        mf_rows: list[tuple[int, int, int]] = []
        for shard_id in range(num_shards):
            if shard_id in reuse_map:
                frag_id = int(reuse_map[shard_id])
                if frag_id not in frag_lengths:
                    raise RecoveryError(f"Attempted to reuse missing fragment_id={frag_id}")
                reused += 1
                bytes_reused += frag_lengths[frag_id]
            else:
                if shard_id in overrides:
                    shard_mem, shard_ts = overrides[shard_id]
                else:
                    if memories is None or timestamps is None:
                        raise ValueError(
                            f"Missing memories/timestamps for non-reused shard_id={shard_id}"
                        )
                    start, end = config.shard_bounds(shard_id)
                    shard_mem = memories[start:end]
                    shard_ts = timestamps[start:end]
                blob = encode_shard(
                    shard_id,
                    shard_mem,
                    shard_ts,
                    codec_version=config.codec_version,
                )
                frag_id, created_new, blen = self._upsert_fragment(
                    shard_id, blob, epoch, config.codec_version
                )
                if created_new:
                    written += 1
                    bytes_written += blen
                else:
                    reused += 1
                    bytes_reused += blen

            mf_rows.append((mid, shard_id, frag_id))

        self.conn.executemany(
            """
            INSERT INTO manifest_fragments (manifest_id, shard_id, fragment_id)
            VALUES (?, ?, ?)
            """,
            mf_rows,
        )

        return mid, reused, written, bytes_written + manifest_bytes, bytes_reused

    def get_manifest_fragment_map(self, manifest_id: int) -> dict[int, int]:
        rows = self.conn.execute(
            "SELECT shard_id, fragment_id FROM manifest_fragments WHERE manifest_id = ?",
            (manifest_id,),
        ).fetchall()
        return {int(r["shard_id"]): int(r["fragment_id"]) for r in rows}

    def load_manifest_state(
        self,
        manifest_id: int,
        config: ServiceConfig,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Load full (memories, timestamps, bytes_loaded) for a manifest.

        Raises RecoveryError if any shard mapping or fragment blob is missing.
        """
        mrow = self.conn.execute(
            "SELECT manifest_id, valid FROM manifests WHERE manifest_id = ?",
            (manifest_id,),
        ).fetchone()
        if mrow is None or int(mrow["valid"]) != 1:
            raise RecoveryError(f"Manifest {manifest_id} missing or invalid")

        rows = self.conn.execute(
            """
            SELECT mf.shard_id, f.state_bytes, f.byte_length
            FROM manifest_fragments mf
            JOIN fragments f ON mf.fragment_id = f.fragment_id
            WHERE mf.manifest_id = ?
            ORDER BY mf.shard_id ASC
            """,
            (manifest_id,),
        ).fetchall()

        expected_shards = config.num_shards()
        if len(rows) != expected_shards:
            raise RecoveryError(
                f"Incomplete manifest {manifest_id}: found {len(rows)}/{expected_shards} shards"
            )

        memories = np.zeros((config.num_nodes, config.memory_dim), dtype=np.float32)
        timestamps = np.zeros((config.num_nodes,), dtype=np.float64)
        bytes_loaded = 0

        for row in rows:
            sid = int(row["shard_id"])
            blob = bytes(row["state_bytes"])
            bytes_loaded += int(row["byte_length"])
            start, end = config.shard_bounds(sid)
            smem, sts = decode_shard(
                blob,
                expected_shard_id=sid,
                expected_memory_dim=config.memory_dim,
                expected_codec_version=config.codec_version,
            )
            if smem.shape[0] != (end - start):
                raise RecoveryError(
                    f"Shard {sid} node count mismatch: {smem.shape[0]} != {end - start}"
                )
            memories[start:end] = smem
            timestamps[start:end] = sts

        return memories, timestamps, bytes_loaded

    def load_shard_from_manifest(
        self,
        manifest_id: int,
        shard_id: int,
        config: ServiceConfig,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Load one shard slice (memories, timestamps, bytes_loaded) from a manifest."""
        row = self.conn.execute(
            """
            SELECT f.state_bytes, f.byte_length
            FROM manifest_fragments mf
            JOIN fragments f ON mf.fragment_id = f.fragment_id
            WHERE mf.manifest_id = ? AND mf.shard_id = ?
            """,
            (manifest_id, shard_id),
        ).fetchone()
        if row is None:
            raise RecoveryError(f"Missing shard {shard_id} in manifest {manifest_id}")
        blob = bytes(row["state_bytes"])
        smem, sts = decode_shard(
            blob,
            expected_shard_id=shard_id,
            expected_memory_dim=config.memory_dim,
            expected_codec_version=config.codec_version,
        )
        return smem, sts, int(row["byte_length"])

    def list_valid_manifests(self, *, kind: str | None = None) -> list[ManifestInfo]:
        if kind is not None:
            rows = self.conn.execute(
                """
                SELECT manifest_id, cut, epoch, kind, valid, created_epoch, byte_length
                FROM manifests
                WHERE valid = 1 AND kind = ?
                ORDER BY cut ASC, epoch DESC
                """,
                (kind,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT manifest_id, cut, epoch, kind, valid, created_epoch, byte_length
                FROM manifests
                WHERE valid = 1
                ORDER BY cut ASC, epoch DESC
                """
            ).fetchall()
        return [
            ManifestInfo(
                manifest_id=int(r["manifest_id"]),
                cut=int(r["cut"]),
                epoch=int(r["epoch"]),
                kind=str(r["kind"]),
                valid=bool(r["valid"]),
                created_epoch=int(r["created_epoch"]),
                byte_length=int(r["byte_length"]),
            )
            for r in rows
        ]

    def retire_manifests_from_cut(self, earliest_cut: int, *, keep_anchor_id: int | None) -> int:
        """Delete non-anchor manifests with cut >= earliest_cut."""
        if keep_anchor_id is not None:
            cur = self.conn.execute(
                """
                DELETE FROM manifests
                WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?
                """,
                (earliest_cut, keep_anchor_id),
            )
        else:
            cur = self.conn.execute(
                "DELETE FROM manifests WHERE kind != 'anchor' AND cut >= ?",
                (earliest_cut,),
            )
        return cur.rowcount

    def retire_manifests_before_cut(self, min_cut: int, *, keep_anchor_id: int | None) -> int:
        """Delete non-anchor checkpoint manifests strictly older than new anchor cut."""
        if keep_anchor_id is not None:
            cur = self.conn.execute(
                """
                DELETE FROM manifests
                WHERE kind = 'checkpoint' AND cut <= ? AND manifest_id != ?
                """,
                (min_cut, keep_anchor_id),
            )
        else:
            cur = self.conn.execute(
                "DELETE FROM manifests WHERE kind = 'checkpoint' AND cut <= ?",
                (min_cut,),
            )
        return cur.rowcount

    def delete_manifest(self, manifest_id: int) -> None:
        self.conn.execute("DELETE FROM manifests WHERE manifest_id = ?", (manifest_id,))

    def gc_orphan_fragments(self) -> int:
        """Delete immutable fragments no longer referenced by any manifest."""
        cur = self.conn.execute(
            """
            DELETE FROM fragments
            WHERE NOT EXISTS (
                SELECT 1 FROM manifest_fragments mf WHERE mf.fragment_id = fragments.fragment_id
            )
            """
        )
        return cur.rowcount

    def delete_manifest_for_test(self, manifest_id: int) -> None:
        """Test helper to simulate missing optional checkpoint/head fragment."""
        self.begin()
        try:
            state = self.get_service_state()
            if state.head_manifest_id == manifest_id:
                self.conn.execute(
                    "UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1"
                )
            self.conn.execute("DELETE FROM manifests WHERE manifest_id = ?", (manifest_id,))
            self.gc_orphan_fragments()
            self.commit()
        except Exception:
            self.rollback()
            raise

    # ------------------------------------------------------------------
    # Event store & incidence queries
    # ------------------------------------------------------------------

    def insert_event(self, event: Event) -> None:
        blob = event.feature_bytes()
        self.conn.execute(
            """
            INSERT INTO events (position, event_id, timestamp, source, destination, feature_blob, is_post_deploy, edge_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.position,
                event.event_id,
                float(event.timestamp),
                int(event.source),
                int(event.destination),
                blob,
                1 if event.is_post_deploy else 0,
                str(event.edge_type or "all"),
            ),
        )
        self.conn.execute(
            "INSERT INTO incidence (node_id, position, event_id) VALUES (?, ?, ?)",
            (int(event.source), event.position, event.event_id),
        )
        self.conn.execute(
            "INSERT INTO incidence (node_id, position, event_id) VALUES (?, ?, ?)",
            (int(event.destination), event.position, event.event_id),
        )

    def delete_event_rows(self, positions: list[int]) -> None:
        for pos in positions:
            self.conn.execute("DELETE FROM events WHERE position = ?", (pos,))
            self.conn.execute("DELETE FROM incidence WHERE position = ?", (pos,))

    def write_tombstone(self, position: int, deletion_epoch: int) -> None:
        """Persist minimal payload-free tombstone without overwriting an existing epoch."""
        self.conn.execute(
            "INSERT OR IGNORE INTO tombstones (position, deletion_epoch) VALUES (?, ?)",
            (int(position), int(deletion_epoch)),
        )

    def get_tombstone_epoch(self, position: int) -> int | None:
        row = self.conn.execute(
            "SELECT deletion_epoch FROM tombstones WHERE position = ?",
            (int(position),),
        ).fetchone()
        return int(row["deletion_epoch"]) if row is not None else None

    def tombstone_positions(self) -> frozenset[int]:
        rows = self.conn.execute("SELECT position FROM tombstones").fetchall()
        return frozenset(int(r["position"]) for r in rows)

    def tombstone_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM tombstones").fetchone()[0])

    def find_receipt_for_deleted_event_id(self, event_id: str) -> int | None:
        """Return original deletion epoch if any retained receipt already deleted event_id."""
        rows = self.conn.execute(
            "SELECT target_event_ids_json, epoch FROM deletion_receipts "
            "WHERE status IN ('deleted', 'committed') ORDER BY epoch ASC"
        ).fetchall()
        for r in rows:
            if event_id in json.loads(r["target_event_ids_json"]):
                return int(r["epoch"])
        return None

    def delete_receipt(self, request_id: str) -> None:
        """Evict one receipt row (tombstones retain erasure truth)."""
        self.conn.execute("DELETE FROM deletion_receipts WHERE request_id = ?", (request_id,))

    def evict_oldest_receipts_for_budget(self, budget_b: int, *, keep_request_id: str | None = None) -> int:
        """Evict oldest retained receipts FIFO until committed bytes fit in budget_b.

        Payload-free tombstones are never evicted, preserving erasure truth (I6).
        """
        evicted = 0
        while self.measure_budget(budget_b, include_common_bytes=False, include_file_sizes=False).total_repair_bytes > budget_b:
            if keep_request_id is None:
                row = self.conn.execute(
                    "SELECT request_id FROM deletion_receipts ORDER BY epoch ASC, created_at_epoch ASC LIMIT 1"
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT request_id FROM deletion_receipts WHERE request_id != ? "
                    "ORDER BY epoch ASC, created_at_epoch ASC LIMIT 1",
                    (keep_request_id,),
                ).fetchone()
            if row is None:
                break
            self.delete_receipt(str(row["request_id"]))
            evicted += 1
        return evicted

    def audit_containment_tables(self) -> dict[str, object]:
        """Invariant I9: confirm tombstoned positions appear in zero active/repair tables."""
        tombs = set(self.tombstone_positions())
        if not tombs:
            return {
                "tombstone_count": 0,
                "leaked_in_events": [],
                "leaked_in_incidence": [],
                "leaked_in_journal": [],
                "leaked_in_journal_index": [],
                "orphan_fragments": 0,
                "clean": True,
            }
        ev_pos = {int(r[0]) for r in self.conn.execute("SELECT position FROM events").fetchall()}
        inc_pos = {int(r[0]) for r in self.conn.execute("SELECT position FROM incidence").fetchall()}
        j_pos = {int(r[0]) for r in self.conn.execute("SELECT position FROM journal_entries").fetchall()}
        ji_pos = {int(r[0]) for r in self.conn.execute("SELECT position FROM journal_index").fetchall()}
        orphans = int(
            self.conn.execute(
                """
                SELECT COUNT(*) FROM fragments f
                WHERE NOT EXISTS (
                    SELECT 1 FROM manifest_fragments mf WHERE mf.fragment_id = f.fragment_id
                )
                """
            ).fetchone()[0]
        )
        le_ev = sorted(tombs & ev_pos)
        le_inc = sorted(tombs & inc_pos)
        le_j = sorted(tombs & j_pos)
        le_ji = sorted(tombs & ji_pos)
        return {
            "tombstone_count": len(tombs),
            "leaked_in_events": le_ev,
            "leaked_in_incidence": le_inc,
            "leaked_in_journal": le_j,
            "leaked_in_journal_index": le_ji,
            "orphan_fragments": orphans,
            "clean": not (le_ev or le_inc or le_j or le_ji or orphans > 0),
        }

    def _row_to_event(self, row: sqlite3.Row) -> Event:
        feat = np.frombuffer(bytes(row["feature_blob"]), dtype=np.float32)
        keys = row.keys()
        et = str(row["edge_type"]) if "edge_type" in keys and row["edge_type"] is not None else "all"
        return Event(
            position=int(row["position"]),
            event_id=str(row["event_id"]),
            timestamp=float(row["timestamp"]),
            source=int(row["source"]),
            destination=int(row["destination"]),
            features=np.array(feat, dtype=np.float32, copy=True),
            is_post_deploy=bool(row["is_post_deploy"]),
            edge_type=et,
        )

    def get_event_by_id(self, event_id: str) -> Event | None:
        row = self.conn.execute(
            "SELECT * FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        return self._row_to_event(row) if row is not None else None

    def get_event_by_position(self, position: int) -> Event | None:
        row = self.conn.execute(
            "SELECT * FROM events WHERE position = ?",
            (position,),
        ).fetchone()
        return self._row_to_event(row) if row is not None else None

    def read_range(self, first: int, last: int) -> list[Event]:
        """Read surviving events with first <= position <= last in position order."""
        if last < first:
            return []
        rows = self.conn.execute(
            """
            SELECT * FROM events
            WHERE position >= ? AND position <= ?
            ORDER BY position ASC
            """,
            (first, last),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def last_before(self, node_id: int, cut: int, *, min_position: int = 1) -> int | None:
        """Return the latest surviving event position for node_id with min_position <= pos <= cut."""
        row = self.conn.execute(
            """
            SELECT position FROM incidence
            WHERE node_id = ? AND position <= ? AND position >= ?
            ORDER BY position DESC
            LIMIT 1
            """,
            (node_id, cut, min_position),
        ).fetchone()
        return int(row["position"]) if row is not None else None

    def recent_neighbors(self, node_id: int, cut: int, k: int, *, edge_type: str = "all") -> list[NeighborEntry]:
        """Return top-k newest surviving temporal neighbors for node_id up to cut."""
        if k <= 0:
            return []
        if edge_type != "all":
            rows = self.conn.execute(
                """
                SELECT e.position, e.event_id, e.timestamp, e.source, e.destination, e.feature_blob, e.edge_type
                FROM incidence i
                JOIN events e ON i.position = e.position
                WHERE i.node_id = ? AND i.position <= ? AND e.edge_type = ?
                ORDER BY i.position DESC
                LIMIT ?
                """,
                (node_id, cut, edge_type, k),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT e.position, e.event_id, e.timestamp, e.source, e.destination, e.feature_blob, e.edge_type
                FROM incidence i
                JOIN events e ON i.position = e.position
                WHERE i.node_id = ? AND i.position <= ?
                ORDER BY i.position DESC
                LIMIT ?
                """,
                (node_id, cut, k),
            ).fetchall()
        out: list[NeighborEntry] = []
        for r in rows:
            src = int(r["source"])
            dst = int(r["destination"])
            nbr = dst if src == node_id else src
            feat = np.frombuffer(bytes(r["feature_blob"]), dtype=np.float32)
            out.append(
                NeighborEntry(
                    position=int(r["position"]),
                    event_id=str(r["event_id"]),
                    timestamp=float(r["timestamp"]),
                    neighbor_id=nbr,
                    features=np.array(feat, dtype=np.float32, copy=True),
                    edge_type=str(r["edge_type"] or "all"),
                )
            )
        return out

    def all_recent_neighbors(
        self, num_nodes: int, cut: int, k: int, *, edge_type: str = "all"
    ) -> dict[int, list[NeighborEntry]]:
        return {n: self.recent_neighbors(n, cut, k, edge_type=edge_type) for n in range(num_nodes)}

    # ------------------------------------------------------------------
    # Dense rolling journal operations (LateGraph-style baseline)
    # ------------------------------------------------------------------

    def upsert_journal_entry(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
        post_src: NodeState,
        post_dst: NodeState,
        epoch: int,
        *,
        index_enabled: bool = True,
    ) -> int:
        b_pre_src = encode_node_state(pre_src)
        b_pre_dst = encode_node_state(pre_dst)
        b_post_src = encode_node_state(post_src)
        b_post_dst = encode_node_state(post_dst)
        blen = (
            JOURNAL_ROW_FIXED_BYTES
            + len(event.event_id.encode("utf-8"))
            + len(b_pre_src)
            + len(b_pre_dst)
            + len(b_post_src)
            + len(b_post_dst)
        )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO journal_entries
                (position, event_id, source, destination, pre_src, pre_dst, post_src, post_dst, epoch, byte_length)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.position,
                event.event_id,
                event.source,
                event.destination,
                b_pre_src,
                b_pre_dst,
                b_post_src,
                b_post_dst,
                epoch,
                blen,
            ),
        )
        if index_enabled:
            self.conn.execute(
                "INSERT OR REPLACE INTO journal_index (node_id, position) VALUES (?, ?)",
                (event.source, event.position),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO journal_index (node_id, position) VALUES (?, ?)",
                (event.destination, event.position),
            )
        return blen

    def delete_journal_positions(self, positions: list[int]) -> None:
        for pos in positions:
            self.conn.execute("DELETE FROM journal_entries WHERE position = ?", (pos,))
            self.conn.execute("DELETE FROM journal_index WHERE position = ?", (pos,))

    def get_journal_entry(self, position: int, memory_dim: int) -> JournalRecord | None:
        row = self.conn.execute(
            "SELECT * FROM journal_entries WHERE position = ?",
            (position,),
        ).fetchone()
        if row is None:
            return None
        return JournalRecord(
            position=int(row["position"]),
            event_id=str(row["event_id"]),
            source=int(row["source"]),
            destination=int(row["destination"]),
            pre_src=decode_node_state(bytes(row["pre_src"]), memory_dim),
            pre_dst=decode_node_state(bytes(row["pre_dst"]), memory_dim),
            post_src=decode_node_state(bytes(row["post_src"]), memory_dim),
            post_dst=decode_node_state(bytes(row["post_dst"]), memory_dim),
            epoch=int(row["epoch"]),
        )

    def read_journal_range(self, first: int, last: int, memory_dim: int) -> dict[int, JournalRecord]:
        if last < first:
            return {}
        rows = self.conn.execute(
            """
            SELECT * FROM journal_entries
            WHERE position >= ? AND position <= ?
            ORDER BY position ASC
            """,
            (first, last),
        ).fetchall()
        out: dict[int, JournalRecord] = {}
        for row in rows:
            pos = int(row["position"])
            out[pos] = JournalRecord(
                position=pos,
                event_id=str(row["event_id"]),
                source=int(row["source"]),
                destination=int(row["destination"]),
                pre_src=decode_node_state(bytes(row["pre_src"]), memory_dim),
                pre_dst=decode_node_state(bytes(row["pre_dst"]), memory_dim),
                post_src=decode_node_state(bytes(row["post_src"]), memory_dim),
                post_dst=decode_node_state(bytes(row["post_dst"]), memory_dim),
                epoch=int(row["epoch"]),
            )
        return out

    def get_journal_min_pos(self) -> int | None:
        row = self.conn.execute("SELECT MIN(position) AS m FROM journal_entries").fetchone()
        if row is None or row["m"] is None:
            return None
        return int(row["m"])

    def evict_oldest_journal_entry(self) -> int | None:
        row = self.conn.execute(
            "SELECT position FROM journal_entries ORDER BY position ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        pos = int(row["position"])
        self.delete_journal_positions([pos])
        return pos

    def prune_journal_below(self, min_pos: int) -> int:
        cur = self.conn.execute("DELETE FROM journal_entries WHERE position < ?", (min_pos,))
        self.conn.execute("DELETE FROM journal_index WHERE position < ?", (min_pos,))
        return cur.rowcount

    def prune_journal_from(self, min_pos: int) -> int:
        """Delete all journal entries and index rows with position >= min_pos."""
        cur = self.conn.execute("DELETE FROM journal_entries WHERE position >= ?", (min_pos,))
        self.conn.execute("DELETE FROM journal_index WHERE position >= ?", (min_pos,))
        return cur.rowcount

    # ------------------------------------------------------------------
    # Receipts
    # ------------------------------------------------------------------

    def get_receipt(self, request_id: str) -> tuple[Receipt, str, int] | None:
        """Return (Receipt, target_fingerprint, expires_at_epoch) or None."""
        row = self.conn.execute(
            "SELECT * FROM deletion_receipts WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if row is None:
            return None
        receipt = Receipt(
            request_id=str(row["request_id"]),
            status=str(row["status"]),
            event_ids=json.loads(row["target_event_ids_json"]),
            positions=json.loads(row["target_positions_json"]),
            epoch=int(row["epoch"]),
            head=int(row["head_position"]),
            fallback_reason=str(row["fallback_reason"]) if row["fallback_reason"] is not None else None,
        )
        return receipt, str(row["target_fingerprint"]), int(row["expires_at_epoch"])

    def write_receipt(self, receipt: Receipt, *, current_epoch: int, retry_ttl_epochs: int) -> int:
        fp = fingerprint_targets(receipt.event_ids)
        pos_json = json.dumps(receipt.positions, separators=(",", ":"))
        eids_json = json.dumps(receipt.event_ids, separators=(",", ":"))
        blen = receipt_logical_bytes(
            receipt.request_id, fp, pos_json, eids_json, receipt.status, receipt.fallback_reason
        )
        expires = current_epoch + retry_ttl_epochs
        self.conn.execute(
            """
            INSERT OR REPLACE INTO deletion_receipts
                (request_id, target_fingerprint, target_positions_json, target_event_ids_json,
                 status, epoch, head_position, fallback_reason, created_at_epoch, expires_at_epoch, byte_length)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.request_id,
                fp,
                pos_json,
                eids_json,
                receipt.status,
                receipt.epoch,
                receipt.head,
                receipt.fallback_reason,
                current_epoch,
                expires,
                blen,
            ),
        )
        return blen

    def prune_expired_receipts(self, current_epoch: int) -> int:
        cur = self.conn.execute(
            "DELETE FROM deletion_receipts WHERE expires_at_epoch < ?",
            (current_epoch,),
        )
        return cur.rowcount

    # ------------------------------------------------------------------
    # Budget enforcement & measurement
    # ------------------------------------------------------------------

    def physical_file_sizes(self) -> tuple[int, int, int]:
        db_b = self.db_path.stat().st_size if self.db_path.exists() else 0
        wal_path = Path(str(self.db_path) + "-wal")
        shm_path = Path(str(self.db_path) + "-shm")
        wal_b = wal_path.stat().st_size if wal_path.exists() else 0
        shm_b = shm_path.stat().st_size if shm_path.exists() else 0
        return db_b, wal_b, shm_b

    def measure_budget(
        self,
        budget_b: int | None = None,
        *,
        include_common_bytes: bool = True,
        include_file_sizes: bool = True,
    ) -> BudgetBreakdown:
        if budget_b is None:
            budget_b = self.get_service_state().budget_b

        # O(1) single-row lookup maintained atomically by SQLite triggers.
        cnt = self.conn.execute("SELECT * FROM budget_counters WHERE id = 1").fetchone()
        if cnt is None:
            self._ensure_budget_counters()
            cnt = self.conn.execute("SELECT * FROM budget_counters WHERE id = 1").fetchone()
        assert cnt is not None
        if include_common_bytes:
            ev_row = self.conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(LENGTH(feature_blob) + LENGTH(event_id) + 40), 0) AS s FROM events"
            ).fetchone()
            inc_row = self.conn.execute("SELECT COUNT(*) AS c FROM incidence").fetchone()
            common_ev_b = int(ev_row["s"])
            common_inc_b = int(inc_row["c"]) * 24
        else:
            common_ev_b = 0
            common_inc_b = 0

        unique_frag_b = int(cnt["frag_bytes"])
        manifest_b = int(cnt["man_bytes"])
        receipt_b = int(cnt["rec_bytes"])
        journal_b = int(cnt["j_bytes"])
        journal_idx_b = int(cnt["ji_count"]) * JOURNAL_INDEX_ENTRY_BYTES

        total_repair = (
            SERVICE_STATE_FIXED_BYTES
            + unique_frag_b
            + manifest_b
            + receipt_b
            + journal_b
            + journal_idx_b
        )
        if include_file_sizes:
            db_b, wal_b, shm_b = self.physical_file_sizes()
        else:
            db_b, wal_b, shm_b = 0, 0, 0
        return BudgetBreakdown(
            budget_b=budget_b,
            total_repair_bytes=total_repair,
            unique_fragment_bytes=unique_frag_b,
            manifest_bytes=manifest_b,
            service_state_bytes=SERVICE_STATE_FIXED_BYTES,
            receipt_bytes=receipt_b,
            journal_bytes=journal_b,
            journal_index_bytes=journal_idx_b,
            common_event_bytes=common_ev_b,
            common_incidence_bytes=common_inc_b,
            num_unique_fragments=int(cnt["frag_count"]),
            num_manifests=int(cnt["man_count"]),
            num_journal_entries=int(cnt["j_count"]),
            num_receipts=int(cnt["rec_count"]),
            db_file_bytes=db_b,
            wal_file_bytes=wal_b,
            shm_file_bytes=shm_b,
        )

    def verify_budget_accounting(self, budget_b: int | None = None) -> dict[str, object]:
        """Independent full-accounting verifier recomputing every byte from raw SQLite rows.

        Never trusts cached ``byte_length`` columns; detects any undercount or drift
        between stored metadata and actual serialized payload sizes.
        """
        reported = self.measure_budget(budget_b, include_common_bytes=False, include_file_sizes=False)
        eff_b = reported.budget_b

        raw_frag_b = 0
        frag_mismatches = 0
        for row in self.conn.execute("SELECT fragment_id, state_bytes, byte_length FROM fragments").fetchall():
            actual = len(bytes(row["state_bytes"]))
            raw_frag_b += actual
            if actual != int(row["byte_length"]):
                frag_mismatches += 1

        raw_man_b = 0
        man_mismatches = 0
        for row in self.conn.execute("SELECT manifest_id, byte_length FROM manifests WHERE valid = 1").fetchall():
            n_entries = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM manifest_fragments WHERE manifest_id = ?",
                    (int(row["manifest_id"]),),
                ).fetchone()[0]
            )
            actual = MANIFEST_ROW_FIXED_BYTES + n_entries * MANIFEST_ENTRY_FIXED_BYTES
            raw_man_b += actual
            if actual != int(row["byte_length"]):
                man_mismatches += 1

        raw_rec_b = 0
        rec_mismatches = 0
        for row in self.conn.execute(
            "SELECT request_id, target_fingerprint, target_positions_json, target_event_ids_json, "
            "status, fallback_reason, byte_length FROM deletion_receipts"
        ).fetchall():
            actual = receipt_logical_bytes(
                str(row["request_id"]),
                str(row["target_fingerprint"]),
                str(row["target_positions_json"]),
                str(row["target_event_ids_json"]),
                str(row["status"]),
                str(row["fallback_reason"]) if row["fallback_reason"] is not None else None,
            )
            raw_rec_b += actual
            if actual != int(row["byte_length"]):
                rec_mismatches += 1

        raw_j_b = 0
        j_mismatches = 0
        for row in self.conn.execute(
            "SELECT event_id, pre_src, pre_dst, post_src, post_dst, byte_length FROM journal_entries"
        ).fetchall():
            actual = (
                JOURNAL_ROW_FIXED_BYTES
                + len(str(row["event_id"]).encode("utf-8"))
                + len(bytes(row["pre_src"]))
                + len(bytes(row["pre_dst"]))
                + len(bytes(row["post_src"]))
                + len(bytes(row["post_dst"]))
            )
            raw_j_b += actual
            if actual != int(row["byte_length"]):
                j_mismatches += 1

        raw_ji_b = int(self.conn.execute("SELECT COUNT(*) FROM journal_index").fetchone()[0]) * JOURNAL_INDEX_ENTRY_BYTES
        raw_total = SERVICE_STATE_FIXED_BYTES + raw_frag_b + raw_man_b + raw_rec_b + raw_j_b + raw_ji_b
        cnt = self.conn.execute("SELECT * FROM budget_counters WHERE id = 1").fetchone()
        counter_drift = cnt is None or (
            int(cnt["frag_count"]) != int(self.conn.execute("SELECT COUNT(*) FROM fragments").fetchone()[0])
            or int(cnt["frag_bytes"]) != int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM fragments").fetchone()[0])
            or int(cnt["man_count"]) != int(self.conn.execute("SELECT COUNT(*) FROM manifests WHERE valid = 1").fetchone()[0])
            or int(cnt["man_bytes"]) != int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM manifests WHERE valid = 1").fetchone()[0])
            or int(cnt["rec_count"]) != int(self.conn.execute("SELECT COUNT(*) FROM deletion_receipts").fetchone()[0])
            or int(cnt["rec_bytes"]) != int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM deletion_receipts").fetchone()[0])
            or int(cnt["j_count"]) != int(self.conn.execute("SELECT COUNT(*) FROM journal_entries").fetchone()[0])
            or int(cnt["j_bytes"]) != int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM journal_entries").fetchone()[0])
            or int(cnt["ji_count"]) != int(self.conn.execute("SELECT COUNT(*) FROM journal_index").fetchone()[0])
        )
        undercount = raw_total > reported.total_repair_bytes
        exact_match = (
            raw_total == reported.total_repair_bytes
            and raw_frag_b == reported.unique_fragment_bytes
            and raw_man_b == reported.manifest_bytes
            and raw_rec_b == reported.receipt_bytes
            and raw_j_b == reported.journal_bytes
            and raw_ji_b == reported.journal_index_bytes
            and frag_mismatches == 0
            and man_mismatches == 0
            and rec_mismatches == 0
            and j_mismatches == 0
            and not counter_drift
        )
        return {
            "budget_b": eff_b,
            "reported_total_bytes": reported.total_repair_bytes,
            "raw_total_bytes": raw_total,
            "exact_match": exact_match,
            "undercount_detected": undercount,
            "counter_drift_detected": counter_drift,
            "within_budget_raw": raw_total <= eff_b,
            "row_mismatches": {
                "fragments": frag_mismatches,
                "manifests": man_mismatches,
                "receipts": rec_mismatches,
                "journal_entries": j_mismatches,
            },
        }

    def _select_checkpoint_to_evict(
        self,
        *,
        anchor_manifest_id: int,
        anchor_cut: int,
        head_position: int,
        protect_head_id: int | None,
        eviction_strategy: str,
        cached_surviving_positions: list[int] | None = None,
        cached_mf_map: dict[int, list[tuple[int, int]]] | None = None,
        cached_frag_refcounts: dict[int, int] | None = None,
    ) -> int | None:
        """Select one optional intermediate checkpoint manifest_id to evict.

        Uses O(C + F) batched refcount accounting (no O(C^2) correlated NOT EXISTS)
        and counts actual surviving events between cuts (ignoring deletion holes).
        """
        rows = self.conn.execute(
            """
            SELECT manifest_id, cut, byte_length
            FROM manifests
            WHERE kind = 'checkpoint' AND manifest_id != ? AND (? IS NULL OR manifest_id != ?)
            ORDER BY cut ASC, epoch ASC
            """,
            (anchor_manifest_id, protect_head_id, protect_head_id),
        ).fetchall()
        if not rows:
            return None
        if eviction_strategy != "value":
            return int(rows[0]["manifest_id"])

        if cached_surviving_positions is None:
            cached_surviving_positions = [
                int(r[0])
                for r in self.conn.execute(
                    "SELECT position FROM events WHERE position > ? AND position <= ? ORDER BY position ASC",
                    (anchor_cut, head_position),
                ).fetchall()
            ]
        if cached_mf_map is None or cached_frag_refcounts is None:
            all_mf = self.conn.execute(
                """
                SELECT mf.manifest_id, mf.fragment_id, f.byte_length
                FROM manifest_fragments mf
                JOIN fragments f ON mf.fragment_id = f.fragment_id
                """
            ).fetchall()
            cached_mf_map = {}
            cached_frag_refcounts = {}
            for mr in all_mf:
                mid_i = int(mr["manifest_id"])
                fid_i = int(mr["fragment_id"])
                bl_i = int(mr["byte_length"])
                cached_mf_map.setdefault(mid_i, []).append((fid_i, bl_i))
                cached_frag_refcounts[fid_i] = cached_frag_refcounts.get(fid_i, 0) + 1

        def _surv_count(lo_excl: int, hi_incl: int) -> int:
            return max(
                1,
                bisect.bisect_right(cached_surviving_positions, hi_incl)
                - bisect.bisect_right(cached_surviving_positions, lo_excl),
            )

        best_mid: int | None = None
        best_score = float("inf")
        cuts = [int(r["cut"]) for r in rows]
        for idx, r in enumerate(rows):
            mid = int(r["manifest_id"])
            cut = cuts[idx]
            prev_cut = anchor_cut if idx == 0 else cuts[idx - 1]
            next_cut = head_position if idx == len(rows) - 1 else cuts[idx + 1]
            work_saved = float(_surv_count(prev_cut, cut) * _surv_count(cut, next_cut))
            uniq_bytes = sum(
                bl_i for fid_i, bl_i in cached_mf_map.get(mid, ())
                if cached_frag_refcounts.get(fid_i, 0) == 1
            )
            freed_bytes = max(1.0, float(int(r["byte_length"]) + uniq_bytes))
            score = work_saved / freed_bytes
            if score < best_score:
                best_score = score
                best_mid = mid
        return best_mid

    def enforce_budget(
        self,
        *,
        budget_b: int,
        anchor_manifest_id: int,
        protect_head_id: int | None,
        current_epoch: int,
        eviction_strategy: str = "fifo",
    ) -> tuple[bool, int]:
        """Evict optional artifacts within an open transaction to stay <= budget_b.

        Order:
          1. Garbage-collect orphan fragments.
          2. Prune expired receipts.
          3. Evict optional intermediate 'checkpoint' manifests ('fifo' oldest or 'value' min work/byte).
          4. Evict oldest dense journal entries (advancing journal_min_cut).
          5. If still over budget, caller decides whether to drop optional head manifest.

        Returns (within_budget, evicted_count).
        """
        evicted = 0
        self.gc_orphan_fragments()
        evicted += self.prune_expired_receipts(current_epoch)

        if self.measure_budget(budget_b, include_common_bytes=False, include_file_sizes=False).total_repair_bytes <= budget_b:
            return True, evicted

        st_row = self.conn.execute(
            "SELECT anchor_cut, head_position FROM service_state WHERE id = 1"
        ).fetchone()
        anchor_cut = int(st_row["anchor_cut"]) if st_row else 0
        head_pos = int(st_row["head_position"]) if st_row else 0

        # Preload surviving positions and fragment refcounts once for O(C + F) value eviction
        surv_pos: list[int] | None = None
        mf_map: dict[int, list[tuple[int, int]]] | None = None
        frag_rc: dict[int, int] | None = None
        if eviction_strategy == "value":
            surv_pos = [
                int(r[0])
                for r in self.conn.execute(
                    "SELECT position FROM events WHERE position > ? AND position <= ? ORDER BY position ASC",
                    (anchor_cut, head_pos),
                ).fetchall()
            ]
            all_mf = self.conn.execute(
                """
                SELECT mf.manifest_id, mf.fragment_id, f.byte_length
                FROM manifest_fragments mf
                JOIN fragments f ON mf.fragment_id = f.fragment_id
                """
            ).fetchall()
            mf_map = {}
            frag_rc = {}
            for mr in all_mf:
                mid_i = int(mr["manifest_id"])
                fid_i = int(mr["fragment_id"])
                bl_i = int(mr["byte_length"])
                mf_map.setdefault(mid_i, []).append((fid_i, bl_i))
                frag_rc[fid_i] = frag_rc.get(fid_i, 0) + 1

        # Evict optional intermediate checkpoint manifests
        while self.measure_budget(budget_b, include_common_bytes=False, include_file_sizes=False).total_repair_bytes > budget_b:
            victim_mid = self._select_checkpoint_to_evict(
                anchor_manifest_id=anchor_manifest_id,
                anchor_cut=anchor_cut,
                head_position=head_pos,
                protect_head_id=protect_head_id,
                eviction_strategy=eviction_strategy,
                cached_surviving_positions=surv_pos,
                cached_mf_map=mf_map,
                cached_frag_refcounts=frag_rc,
            )
            if victim_mid is None:
                break
            if mf_map is not None and frag_rc is not None:
                for fid_i, _ in mf_map.pop(victim_mid, ()):
                    frag_rc[fid_i] = max(0, frag_rc.get(fid_i, 0) - 1)
            self.conn.execute("DELETE FROM manifests WHERE manifest_id = ?", (victim_mid,))
            self.gc_orphan_fragments()
            evicted += 1

        # Evict oldest rolling journal entries (LateGraph-style policy)
        while self.measure_budget(budget_b, include_common_bytes=False, include_file_sizes=False).total_repair_bytes > budget_b:
            pos = self.evict_oldest_journal_entry()
            if pos is None:
                break
            evicted += 1

        # Sync journal_min_cut
        jmin = self.get_journal_min_pos()
        self.conn.execute("UPDATE service_state SET journal_min_cut = ? WHERE id = 1", (jmin,))

        return self.measure_budget(budget_b, include_common_bytes=False, include_file_sizes=False).total_repair_bytes <= budget_b, evicted

    def initialize_store(
        self,
        *,
        config: ServiceConfig,
        prefix_events: list[Event],
        anchor_memories: np.ndarray,
        anchor_timestamps: np.ndarray,
        model_weights_bytes: bytes = b"",
        model_config_dict: dict | None = None,
    ) -> BudgetBreakdown:
        """Initialize schema, prefix events, anchor manifest at cut=0, and verify budget B."""
        if self.is_initialized():
            raise ErasureError("Store is already initialized")
        if config.budget_b < 0:
            raise ValueError(f"budget_b must be non-negative, got {config.budget_b}")
        if config.num_nodes <= 0:
            raise ValueError(f"num_nodes must be positive, got {config.num_nodes}")
        if config.feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {config.feature_dim}")
        self.begin()
        try:
            if model_weights_bytes or model_config_dict:
                self.store_model_blob(config.model_id, model_weights_bytes, model_config_dict or {})

            # Store pre-deployment prefix events (position <= 0) for top-k neighbor backfill.
            prev_ts: float | None = None
            prev_eid: str | None = None
            for ev in prefix_events:
                if ev.position > 0:
                    raise ValueError(
                        f"Prefix event must have position <= 0, got {ev.position} for {ev.event_id}"
                    )
                if ev.source == ev.destination:
                    raise ValueError(
                        f"Self-loop not allowed in prefix event {ev.event_id}: node={ev.source}"
                    )
                if not (0 <= ev.source < config.num_nodes and 0 <= ev.destination < config.num_nodes):
                    raise ValueError(
                        f"Node id out of bounds in prefix event {ev.event_id}: ({ev.source}, {ev.destination})"
                    )
                if int(ev.features.reshape(-1).shape[0]) != config.feature_dim:
                    raise ValueError(
                        f"Feature dim mismatch in prefix event {ev.event_id}: "
                        f"got {int(ev.features.reshape(-1).shape[0])}, expected {config.feature_dim}"
                    )
                if prev_ts is not None and (
                    ev.timestamp < prev_ts
                    or (ev.timestamp == prev_ts and prev_eid is not None and ev.event_id <= prev_eid)
                ):
                    raise ValueError(
                        f"Prefix event order violation at {ev.event_id}: "
                        f"({ev.timestamp}, {ev.event_id}) must follow ({prev_ts}, {prev_eid})"
                    )
                prev_ts = ev.timestamp
                prev_eid = ev.event_id
                self.insert_event(ev)

            # Write clean anchor at cut=0, epoch=0
            anchor_mid, _, _, _, _ = self.write_snapshot_manifest(
                cut=0,
                epoch=0,
                kind="anchor",
                memories=anchor_memories,
                timestamps=anchor_timestamps,
                config=config,
            )
            # Initially head manifest == anchor manifest (or separate head manifest referencing same fragments!)
            head_reuse = self.get_manifest_fragment_map(anchor_mid)
            head_mid, _, _, _, _ = self.write_snapshot_manifest(
                cut=0,
                epoch=0,
                kind="head",
                memories=anchor_memories,
                timestamps=anchor_timestamps,
                config=config,
                reuse_fragment_map=head_reuse,
            )

            self.conn.execute(
                """
                INSERT INTO service_state (
                    id, active_epoch, head_position, next_position,
                    last_timestamp, last_event_id,
                    anchor_cut, anchor_manifest_id, head_manifest_id,
                    model_id, config_hash, policy, horizon_h, budget_b,
                    shard_size, num_nodes, memory_dim, codec_version,
                    replay_on_restart, retry_ttl_epochs, journal_min_cut,
                    feature_dim, checkpoint_interval, anchor_rollover_chunk,
                    top_k, work_limit, journal_index_enabled
                ) VALUES (1, 0, 0, 1, NULL, NULL, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    anchor_mid,
                    head_mid,
                    config.model_id,
                    config.config_hash(),
                    config.policy,
                    config.horizon_h,
                    config.budget_b,
                    config.shard_size,
                    config.num_nodes,
                    config.memory_dim,
                    config.codec_version,
                    config.retry_ttl_epochs,
                    config.feature_dim,
                    config.checkpoint_interval,
                    config.anchor_rollover_chunk,
                    config.top_k,
                    config.work_limit,
                    1 if config.journal_index_enabled else 0,
                ),
            )

            breakdown = self.measure_budget(config.budget_b)
            if breakdown.total_repair_bytes > config.budget_b:
                # Drop optional head manifest; keep required anchor + service_state only.
                self.conn.execute(
                    "UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1"
                )
                self.delete_manifest(head_mid)
                self.gc_orphan_fragments()
                breakdown = self.measure_budget(config.budget_b)
                if breakdown.total_repair_bytes > config.budget_b:
                    raise BudgetInfeasibleError(
                        f"Budget B={config.budget_b} cannot fit required anchor+metadata "
                        f"({breakdown.total_repair_bytes} bytes needed)"
                    )

            self.commit()
            return breakdown
        except Exception:
            self.rollback()
            raise


# Re-export helper for tests
from erasure.types import ErasureError  # noqa: E402

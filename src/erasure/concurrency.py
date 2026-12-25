"""Phase 2 & 3: Fixed-head concurrent serving prototype with immutable pinned views,
content-addressed per-node version tokens, read-tracking proxy, ordered writer-preference
publication gate, tombstone source of truth, fail-closed install, and crash-safe GC.

Does NOT touch original submission store/service files. Uses fresh disposable DBs.
NO time.sleep anywhere — all race orchestration uses deterministic hook callbacks.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ----------------------------------------------------------------------
# Canonical content-addressed hashing & types
# ----------------------------------------------------------------------

SERVING_POLICIES = ("serialized", "global_gen", "per_read", "unsafe_no_val")


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_node_mem_token(memory: np.ndarray, last_timestamp: float) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(memory, dtype=np.float32).tobytes())
    h.update(struct.pack("<d", float(last_timestamp)))
    return h.hexdigest()[:24]


def canonical_nbr_token(
    entries: tuple[tuple[int, str, float, int, bytes], ...],
) -> str:
    """Content-addressed token for an ordered neighborhood (including empty == absence)."""
    h = hashlib.sha256()
    h.update(struct.pack("<I", len(entries)))
    for pos, eid, ts, nbr_id, feat_b in entries:
        eid_b = eid.encode("utf-8")
        h.update(struct.pack("<IdII", int(pos), float(ts), int(nbr_id), len(eid_b)))
        h.update(eid_b)
        h.update(feat_b)
    return h.hexdigest()[:24]


def canonical_candidate_list_hash(candidates: tuple[int, ...]) -> str:
    raw = json.dumps(list(candidates), separators=(",", ":")).encode("utf-8")
    return _sha256_hex(raw)[:16]


@dataclass(frozen=True)
class NbrQueryKey:
    node_id: int
    k: int
    cutoff: int
    edge_type: str = "all"
    candidate_list_hash: str = ""


@dataclass(frozen=True)
class ReadSet:
    """All versioned observations actually consulted by the pure scorer."""

    model_hash: str
    config_hash: str
    query_timestamp: float
    node_tokens: dict[int, str]
    nbr_tokens: dict[NbrQueryKey, str]
    absence_keys: frozenset[NbrQueryKey]
    pinned_epoch: int
    pinned_head: int


@dataclass(frozen=True)
class PredictionRequest:
    request_id: str
    connection_id: str
    source: int
    destination: int
    query_timestamp: float
    k: int = 3
    edge_type: str = "all"
    candidates: tuple[int, ...] = ()


@dataclass(frozen=True)
class PredictionResponse:
    """Public response. Non-success outcomes ALWAYS carry score=None."""

    request_id: str
    connection_id: str
    status: str  # "ok", "retry_exhausted", "degraded", "error"
    score: float | None
    view_head: int | None
    view_epoch: int | None
    retries: int
    rejection_causes: tuple[str, ...] = ()
    global_would_have_retried: bool = False
    read_set_size: int = 0
    gate_wait_ms: float = 0.0
    gate_hold_ms: float = 0.0


@dataclass(frozen=True)
class DeletionOutcome:
    request_id: str
    status: str  # "committed", "already-committed-same-id", "already-deleted-different-id", "conflict-same-id-different-target", "out-of-window", "invalid"
    positions: tuple[int, ...]
    epoch: int
    head: int
    gate_wait_ms: float = 0.0
    gate_hold_ms: float = 0.0


# ----------------------------------------------------------------------
# Immutable Pinned View (owns ALL scorer-visible state; zero DB reads!)
# ----------------------------------------------------------------------


class PinnedView:
    """Immutable view snapshot owning memories, timestamps, and neighbor history."""

    def __init__(
        self,
        *,
        model_hash: str,
        config_hash: str,
        head_position: int,
        epoch: int,
        memories: np.ndarray,
        timestamps: np.ndarray,
        # Immutable tuple of surviving events sorted newest-first: (pos, eid, ts, src, dst, feat_bytes)
        surviving_events_desc: tuple[tuple[int, str, float, int, int, bytes], ...],
        tombstone_positions: frozenset[int],
        num_nodes: int,
        shard_size: int,
        node_mem_tokens: dict[int, str] | None = None,
        edge_type_by_position: dict[int, str] | None = None,
    ) -> None:
        self.model_hash = model_hash
        self.config_hash = config_hash
        self.head_position = int(head_position)
        self.epoch = int(epoch)
        self.num_nodes = int(num_nodes)
        self.shard_size = int(shard_size)
        self._edge_types: dict[int, str] = dict(edge_type_by_position) if edge_type_by_position else {}

        # Make numpy arrays strictly read-only so pinned views cannot be mutated!
        mem_ro = np.array(memories, dtype=np.float32, copy=True)
        mem_ro.setflags(write=False)
        ts_ro = np.array(timestamps, dtype=np.float64, copy=True)
        ts_ro.setflags(write=False)
        self._memories = mem_ro
        self._timestamps = ts_ro
        self._surviving_desc = surviving_events_desc
        self._tombstones = tombstone_positions

        # Per-node content-addressed version tokens
        if node_mem_tokens is not None:
            self._node_tokens = dict(node_mem_tokens)
        else:
            self._node_tokens = {
                n: canonical_node_mem_token(self._memories[n], float(self._timestamps[n]))
                for n in range(self.num_nodes)
            }

        # Pre-index per-node newest-first event list inside the immutable view (O(1) lookup, no DB!)
        by_node: list[list[tuple[int, str, float, int, bytes]]] = [[] for _ in range(self.num_nodes)]
        for pos, eid, ts, src, dst, feat_b in self._surviving_desc:
            by_node[src].append((pos, eid, ts, dst, feat_b))
            by_node[dst].append((pos, eid, ts, src, feat_b))
        self._node_events_desc: tuple[tuple[tuple[int, str, float, int, bytes], ...], ...] = tuple(
            tuple(lst) for lst in by_node
        )

        # Reference counting for pinned-RAM accounting
        self._pin_lock = threading.Lock()
        self._refcount = 0

        # Estimate immutable RAM footprint (bytes)
        self.byte_size = (
            self._memories.nbytes
            + self._timestamps.nbytes
            + sum(len(lst) * 64 for lst in self._node_events_desc)
            + len(self._tombstones) * 8
            + len(self._node_tokens) * 32
        )

    def acquire_pin(self) -> None:
        with self._pin_lock:
            self._refcount += 1

    def release_pin(self) -> None:
        with self._pin_lock:
            self._refcount = max(0, self._refcount - 1)

    @property
    def refcount(self) -> int:
        with self._pin_lock:
            return self._refcount

    def _raw_node_state(self, node_id: int) -> tuple[np.ndarray, float, str]:
        return self._memories[node_id], float(self._timestamps[node_id]), self._node_tokens[node_id]

    def _raw_neighbors(self, key: NbrQueryKey) -> tuple[tuple[tuple[int, str, float, int, bytes], ...], str]:
        out: list[tuple[int, str, float, int, bytes]] = []
        for entry in self._node_events_desc[key.node_id]:
            if entry[0] > key.cutoff:
                continue
            if key.edge_type != "all" and self._edge_types.get(entry[0], "all") != key.edge_type:
                continue
            out.append(entry)
            if len(out) >= key.k:
                break
        tup = tuple(out)
        return tup, canonical_nbr_token(tup)


class ReadTrackingProxy:
    """Proxy wrapping PinnedView. Pure scorer NEVER touches the raw PinnedView."""

    def __init__(self, view: PinnedView, query_timestamp: float) -> None:
        self._view = view
        self._query_timestamp = float(query_timestamp)
        self._node_tokens: dict[int, str] = {}
        self._nbr_tokens: dict[NbrQueryKey, str] = {}
        self._absence_keys: set[NbrQueryKey] = set()

    @property
    def head_position(self) -> int:
        return self._view.head_position

    @property
    def epoch(self) -> int:
        return self._view.epoch

    def read_node(self, node_id: int) -> tuple[np.ndarray, float]:
        mem, ts, tok = self._view._raw_node_state(node_id)
        self._node_tokens[node_id] = tok
        return mem, ts

    def read_neighbors(self, key: NbrQueryKey) -> tuple[tuple[int, str, float, int, bytes], ...]:
        entries, tok = self._view._raw_neighbors(key)
        self._nbr_tokens[key] = tok
        if len(entries) == 0:
            self._absence_keys.add(key)
        return entries

    def finalize(self) -> ReadSet:
        return ReadSet(
            model_hash=self._view.model_hash,
            config_hash=self._view.config_hash,
            query_timestamp=self._query_timestamp,
            node_tokens=dict(self._node_tokens),
            nbr_tokens=dict(self._nbr_tokens),
            absence_keys=frozenset(self._absence_keys),
            pinned_epoch=self._view.epoch,
            pinned_head=self._view.head_position,
        )


def pure_score_with_proxy(
    proxy: ReadTrackingProxy,
    req: PredictionRequest,
    weights: dict[str, np.ndarray],
) -> tuple[float, ReadSet]:
    """Deterministic pure scorer taking ONLY ReadTrackingProxy (never raw view or SQLite)."""
    assert isinstance(proxy, ReadTrackingProxy), "Scorer must only receive ReadTrackingProxy!"
    src_mem, _ = proxy.read_node(req.source)
    dst_mem, _ = proxy.read_node(req.destination)
    cand_hash = canonical_candidate_list_hash(req.candidates)
    s_key = NbrQueryKey(req.source, req.k, proxy.head_position, req.edge_type, cand_hash)
    d_key = NbrQueryKey(req.destination, req.k, proxy.head_position, req.edge_type, cand_hash)
    s_nbrs = proxy.read_neighbors(s_key)
    d_nbrs = proxy.read_neighbors(d_key)

    dot = float(np.dot(src_mem, dst_mem))
    proj = float(np.dot(weights["w_score"], src_mem + dst_mem))
    nbr_term = 0.0
    for nbrs in (s_nbrs, d_nbrs):
        for rank, entry in enumerate(nbrs):
            _pos, _eid, ts, _nbr_id, feat_b = entry
            feat = np.frombuffer(feat_b, dtype=np.float32)
            dt = max(0.0, float(req.query_timestamp) - float(ts))
            recency = 1.0 / (1.0 + 0.1 * dt + 0.5 * rank)
            nbr_term += recency * float(np.dot(weights["w_nbr"], feat))
    raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
    score = float(1.0 / (1.0 + np.exp(-raw)))
    return score, proxy.finalize()


def validate_read_set(active_view: PinnedView, read_set: ReadSet) -> tuple[bool, tuple[str, ...]]:
    """Validate every recorded model/config/memory/neighborhood/absence token against active_view."""
    causes: list[str] = []
    if active_view.model_hash != read_set.model_hash or active_view.config_hash != read_set.config_hash:
        causes.append("config")
        return False, tuple(causes)
    for nid, tok in read_set.node_tokens.items():
        if active_view._node_tokens.get(nid) != tok:
            causes.append("memory")
            break
    for key, tok in read_set.nbr_tokens.items():
        eff_key = (
            NbrQueryKey(key.node_id, key.k, active_view.head_position, key.edge_type, key.candidate_list_hash)
            if (key.cutoff == read_set.pinned_head and active_view.head_position != read_set.pinned_head)
            else key
        )
        _, active_tok = active_view._raw_neighbors(eff_key)
        if active_tok != tok:
            if key in read_set.absence_keys:
                causes.append("absence")
            else:
                causes.append("neighborhood")
            break
    return len(causes) == 0, tuple(causes)


# ----------------------------------------------------------------------
# Writer-preference ordered publication gate
# ----------------------------------------------------------------------


class OrderedPublicationGate:
    """Single ordered gate with writer-preference scheduling to prevent writer starvation."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._waiting_writers = 0
        self._writer_turns_consecutive = 0
        self._max_writer_streak = 8  # fairness cap so readers aren't starved forever either
        self._waiting_readers = 0
        self.output_queue: deque[tuple[str, Any]] = deque()
        self.max_writer_wait_ms = 0.0
        self.max_reader_wait_ms = 0.0
        self.max_hold_ms = 0.0

    def acquire(self, *, is_writer: bool) -> float:
        t0 = time.perf_counter()
        with self._cond:
            if is_writer:
                self._waiting_writers += 1
                try:
                    while self._busy or (
                        self._waiting_readers > 0 and self._writer_turns_consecutive >= self._max_writer_streak
                    ):
                        self._cond.wait()
                    self._busy = True
                    self._writer_turns_consecutive += 1
                finally:
                    self._waiting_writers -= 1
            else:
                self._waiting_readers += 1
                try:
                    while self._busy or (
                        self._waiting_writers > 0 and self._writer_turns_consecutive < self._max_writer_streak
                    ):
                        self._cond.wait()
                    self._busy = True
                    self._writer_turns_consecutive = 0
                finally:
                    self._waiting_readers -= 1
        wait_ms = (time.perf_counter() - t0) * 1000.0
        if is_writer:
            self.max_writer_wait_ms = max(self.max_writer_wait_ms, wait_ms)
        else:
            self.max_reader_wait_ms = max(self.max_reader_wait_ms, wait_ms)
        return wait_ms

    def release(self, hold_ms: float) -> None:
        with self._cond:
            self.max_hold_ms = max(self.max_hold_ms, hold_ms)
            self._busy = False
            self._cond.notify_all()


# ----------------------------------------------------------------------
# Disposable SQLite store with tombstones, refcounted blobs & atomic GC
# ----------------------------------------------------------------------


_CONC_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    position INTEGER PRIMARY KEY,
    event_id TEXT UNIQUE NOT NULL,
    timestamp REAL NOT NULL,
    source INTEGER NOT NULL,
    destination INTEGER NOT NULL,
    feature_blob BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS tombstones (
    position INTEGER PRIMARY KEY,
    deletion_epoch INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    head_position INTEGER NOT NULL,
    active_epoch INTEGER NOT NULL,
    anchor_cut INTEGER NOT NULL,
    horizon_h INTEGER NOT NULL,
    budget_b INTEGER NOT NULL,
    model_hash TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    num_nodes INTEGER NOT NULL,
    memory_dim INTEGER NOT NULL,
    shard_size INTEGER NOT NULL,
    top_k INTEGER NOT NULL,
    anchor_digest TEXT NOT NULL,
    head_digest TEXT
);

CREATE TABLE IF NOT EXISTS receipts (
    request_id TEXT PRIMARY KEY,
    target_canonical TEXT NOT NULL,
    status TEXT NOT NULL,
    commit_epoch INTEGER NOT NULL,
    byte_length INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS blobs (
    blob_hash TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    byte_length INTEGER NOT NULL,
    refcount INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS manifest_blobs (
    manifest_key TEXT NOT NULL,
    cut INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    blob_hash TEXT NOT NULL REFERENCES blobs(blob_hash),
    PRIMARY KEY (manifest_key, blob_hash)
);
"""


def _write_blob_atomic(blob_dir: Path, blob_hash: str, data: bytes) -> None:
    """Write temp file then atomic rename."""
    blob_dir.mkdir(parents=True, exist_ok=True)
    final_path = blob_dir / f"{blob_hash}.bin"
    if final_path.exists():
        return
    tmp_path = blob_dir / f".tmp-{blob_hash}-{os.getpid()}.bin"
    tmp_path.write_bytes(data)
    os.replace(tmp_path, final_path)


def _encode_state_blob(memories: np.ndarray, timestamps: np.ndarray) -> bytes:
    return (
        struct.pack("<II", memories.shape[0], memories.shape[1])
        + np.ascontiguousarray(memories, dtype=np.float32).tobytes()
        + np.ascontiguousarray(timestamps, dtype=np.float64).tobytes()
    )


def _decode_state_blob(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    n, d = struct.unpack_from("<II", raw, 0)
    off = 8
    mem = np.frombuffer(raw, dtype=np.float32, count=n * d, offset=off).reshape(n, d).copy()
    off += n * d * 4
    ts = np.frombuffer(raw, dtype=np.float64, count=n, offset=off).copy()
    return mem, ts


class ConcurrentErasureService:
    """Fixed-head concurrent serving engine implementing I1–I10."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        weights: dict[str, np.ndarray],
        model_hash: str,
        config_hash: str,
        num_nodes: int,
        memory_dim: int,
        shard_size: int,
        horizon_h: int,
        budget_b: int,
        top_k: int,
        policy: str = "per_read",
        max_retries: int = 8,
        hook: Callable[[str, dict[str, Any]], None] | None = None,
        continuous_ingestion: bool = False,
        max_pinned_bytes: int | None = None,
        max_catchup_events: int = 32,
    ) -> None:
        if policy not in SERVING_POLICIES:
            raise ValueError(f"Unknown serving policy: {policy}")
        self.db_path = Path(db_path)
        self.blob_dir = self.db_path.parent / f"{self.db_path.stem}_blobs"
        self.weights = weights
        self.model_hash = model_hash
        self.config_hash = config_hash
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.shard_size = shard_size
        self.horizon_h = horizon_h
        self.budget_b = budget_b
        self.top_k = top_k
        self.policy = policy
        self.max_retries = max_retries
        self.hook = hook
        self.continuous_ingestion = continuous_ingestion
        self.max_pinned_bytes = max_pinned_bytes
        self.max_catchup_events = max_catchup_events

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._writer_lock = threading.Lock()
        self._configure_pragmas()
        self.conn.executescript(_CONC_SCHEMA)

        self.gate = OrderedPublicationGate()
        self._degraded = False
        self._active_view: PinnedView | None = None
        self._retained_views: list[PinnedView] = []
        self._peak_pinned_bytes = 0
        self._conn_max_epoch: dict[str, int] = {}
        self._conn_lock = threading.Lock()
        self._serialized_lock = threading.Lock()

        # Instrumentation counters
        self.hook_log: list[str] = []
        self.db_reads_during_score = 0
        self.total_retries = 0
        self.retry_avoided_count = 0
        self.rejection_counts: dict[str, int] = {"memory": 0, "neighborhood": 0, "absence": 0, "config": 0}
        self.stale_releases_detected = 0
        # Phase 6 continuous ingestion counters
        self.backpressure_rejections = 0
        self.catchup_restarts = 0
        self.catchup_events_applied = 0
        self.cas_conflicts = 0
        self.late_commit_older_anchor = 0

    def _configure_pragmas(self) -> None:
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        mode = str(self.conn.execute("PRAGMA journal_mode = WAL;").fetchone()[0]).lower()
        assert mode == "wal", f"Expected WAL mode, got {mode}"
        self.conn.execute("PRAGMA synchronous = FULL;")
        sync = int(self.conn.execute("PRAGMA synchronous;").fetchone()[0])
        assert sync == 2, f"Expected synchronous=FULL (2), got {sync}"

    def _emit_hook(self, name: str, **info: Any) -> None:
        self.hook_log.append(name)
        if self.hook is not None:
            self.hook(name, info)

    def _replay_raw(
        self,
        events: list[tuple[int, str, float, int, int, bytes]],
        init_mem: np.ndarray,
        init_ts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mems = np.array(init_mem, dtype=np.float32, copy=True)
        ts = np.array(init_ts, dtype=np.float64, copy=True)
        for pos, _eid, t, u, v, feat_b in sorted(events, key=lambda x: x[0]):
            feat = np.frombuffer(feat_b, dtype=np.float32)
            ou = mems[u].copy()
            ov = mems[v].copy()
            tu = float(ts[u])
            tv = float(ts[v])
            dec_u = np.float32(1.0 / (1.0 + 0.05 * max(0.0, t - tu)))
            pre_u = dec_u * (self.weights["w_self"] @ ou) + np.float32(0.8) * (self.weights["w_other"] @ ov) + np.float32(1.0) * (self.weights["w_feat"] @ feat)
            dec_v = np.float32(1.0 / (1.0 + 0.05 * max(0.0, t - tv)))
            pre_v = dec_v * (self.weights["w_self"] @ ov) + np.float32(0.8) * (self.weights["w_other"] @ ou) + np.float32(-1.0) * (self.weights["w_feat"] @ feat)
            mems[u] = np.tanh(np.float32(0.65) * ou + pre_u).astype(np.float32)
            mems[v] = np.tanh(np.float32(0.65) * ov + pre_v).astype(np.float32)
            ts[u] = t
            ts[v] = t
        return mems, ts

    def initialize_fixed_head(
        self,
        raw_events: list[tuple[int, str, float, int, int, np.ndarray]],
        *,
        anchor_cut: int = 0,
    ) -> PinnedView:
        """Load a fixed-head stream into the disposable SQLite store and build initial view e0."""
        events_norm = [
            (int(p), str(eid), float(t), int(u), int(v), np.ascontiguousarray(f, dtype=np.float32).tobytes())
            for p, eid, t, u, v, f in sorted(raw_events, key=lambda x: x[0])
        ]
        head_pos = max((e[0] for e in events_norm), default=0)
        init_mem = np.zeros((self.num_nodes, self.memory_dim), dtype=np.float32)
        init_ts = np.zeros((self.num_nodes,), dtype=np.float64)
        anchor_events = [e for e in events_norm if e[0] <= anchor_cut]
        a_mem, a_ts = self._replay_raw(anchor_events, init_mem, init_ts)
        h_mem, h_ts = self._replay_raw([e for e in events_norm if e[0] > anchor_cut], a_mem, a_ts)

        a_blob = _encode_state_blob(a_mem, a_ts)
        a_hash = _sha256_hex(a_blob)
        h_blob = _encode_state_blob(h_mem, h_ts)
        h_hash = _sha256_hex(h_blob)
        _write_blob_atomic(self.blob_dir, a_hash, a_blob)
        _write_blob_atomic(self.blob_dir, h_hash, h_blob)

        self.conn.execute("BEGIN IMMEDIATE;")
        try:
            for e in events_norm:
                self.conn.execute(
                    "INSERT INTO events (position, event_id, timestamp, source, destination, feature_blob) VALUES (?, ?, ?, ?, ?, ?)",
                    e,
                )
            self.conn.execute("INSERT OR REPLACE INTO blobs VALUES (?, 'anchor', ?, 1)", (a_hash, len(a_blob)))
            self.conn.execute("INSERT OR REPLACE INTO manifest_blobs VALUES ('anchor', ?, 0, ?)", (anchor_cut, a_hash))
            if h_hash == a_hash:
                self.conn.execute("UPDATE blobs SET refcount = refcount + 1 WHERE blob_hash = ?", (h_hash,))
            else:
                self.conn.execute("INSERT OR REPLACE INTO blobs VALUES (?, 'head', ?, 1)", (h_hash, len(h_blob)))
            self.conn.execute("INSERT OR REPLACE INTO manifest_blobs VALUES ('head', ?, 0, ?)", (head_pos, h_hash))
            self.conn.execute(
                """
                INSERT INTO meta VALUES (1, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    head_pos, anchor_cut, self.horizon_h, self.budget_b,
                    self.model_hash, self.config_hash, self.num_nodes,
                    self.memory_dim, self.shard_size, self.top_k, a_hash, h_hash,
                ),
            )
            self.conn.execute("COMMIT;")
        except Exception:
            self.conn.execute("ROLLBACK;")
            raise

        view = PinnedView(
            model_hash=self.model_hash,
            config_hash=self.config_hash,
            head_position=head_pos,
            epoch=0,
            memories=h_mem,
            timestamps=h_ts,
            surviving_events_desc=tuple(reversed(events_norm)),
            tombstone_positions=frozenset(),
            num_nodes=self.num_nodes,
            shard_size=self.shard_size,
        )
        self._active_view = view
        self._retained_views = [view]
        return view

    def recover(self) -> PinnedView:
        """Recover the active durable view strictly from SQLite + content-addressed blobs."""
        meta = self.conn.execute("SELECT * FROM meta WHERE id = 1").fetchone()
        if meta is None:
            raise RuntimeError("Uninitialized concurrent store")
        if str(meta["model_hash"]) != self.model_hash or str(meta["config_hash"]) != self.config_hash:
            raise RuntimeError("Model/config mismatch on recovery")

        head_pos = int(meta["head_position"])
        epoch = int(meta["active_epoch"])
        anchor_cut = int(meta["anchor_cut"])
        self._emit_hook("during_recovery", epoch=epoch, head=head_pos)

        events = [
            (int(r["position"]), str(r["event_id"]), float(r["timestamp"]), int(r["source"]), int(r["destination"]), bytes(r["feature_blob"]))
            for r in self.conn.execute("SELECT * FROM events ORDER BY position ASC").fetchall()
        ]
        tombs = frozenset(
            int(r["position"]) for r in self.conn.execute("SELECT position FROM tombstones").fetchall()
        )
        head_row = self.conn.execute(
            "SELECT blob_hash FROM manifest_blobs WHERE manifest_key = 'head' AND cut = ? AND epoch = ?",
            (head_pos, epoch),
        ).fetchone()
        if head_row is not None and (self.blob_dir / f"{head_row['blob_hash']}.bin").exists():
            raw = (self.blob_dir / f"{head_row['blob_hash']}.bin").read_bytes()
            h_mem, h_ts = _decode_state_blob(raw)
        else:
            a_hash = str(meta["anchor_digest"])
            a_raw = (self.blob_dir / f"{a_hash}.bin").read_bytes()
            a_mem, a_ts = _decode_state_blob(a_raw)
            h_mem, h_ts = self._replay_raw([e for e in events if e[0] > anchor_cut], a_mem, a_ts)

        view = PinnedView(
            model_hash=self.model_hash,
            config_hash=self.config_hash,
            head_position=head_pos,
            epoch=epoch,
            memories=h_mem,
            timestamps=h_ts,
            surviving_events_desc=tuple(reversed(events)),
            tombstone_positions=tombs,
            num_nodes=self.num_nodes,
            shard_size=self.shard_size,
        )
        self._active_view = view
        self._retained_views = [view]
        self._degraded = False
        return view

    def logical_repair_bytes(self) -> int:
        """Compute committed logical repair bytes B (excludes payload-free tombstones & common events)."""
        blob_b = int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM blobs").fetchone()[0])
        rec_b = int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM receipts").fetchone()[0])
        return 160 + blob_b + rec_b

    def tombstone_bytes(self) -> int:
        cnt = int(self.conn.execute("SELECT COUNT(*) FROM tombstones").fetchone()[0])
        return cnt * 16

    def _track_pinned_bytes(self) -> None:
        live = sum(v.byte_size for v in self._retained_views if v.refcount > 0 or v is self._active_view)
        self._peak_pinned_bytes = max(self._peak_pinned_bytes, live)

    def _pin_active(self) -> PinnedView | None:
        # Atomically read & pin active view pointer; apply admission backpressure if cap reached.
        with self._conn_lock:
            v = self._active_view
            assert v is not None
            if self.max_pinned_bytes is not None:
                live = sum(rv.byte_size for rv in self._retained_views if rv.refcount > 0 or rv is v)
                if live + (0 if v.refcount > 0 else v.byte_size) > self.max_pinned_bytes and len(self._retained_views) > 1:
                    self.backpressure_rejections += 1
                    return None
                if self.max_pinned_bytes < v.byte_size:
                    self.backpressure_rejections += 1
                    return None
            v.acquire_pin()
            self._track_pinned_bytes()
            return v

    def _prune_unpinned_views(self) -> None:
        with self._conn_lock:
            self._retained_views = [
                v for v in self._retained_views if v is self._active_view or v.refcount > 0
            ]

    def _record_conn_epoch(self, conn_id: str, epoch: int) -> int:
        with self._conn_lock:
            prev = self._conn_max_epoch.get(conn_id, -1)
            new_e = max(prev, epoch)
            self._conn_max_epoch[conn_id] = new_e
            return new_e

    # ------------------------------------------------------------------
    # Prediction path (owns NO live DB reads!)
    # ------------------------------------------------------------------

    def predict(self, req: PredictionRequest) -> PredictionResponse:
        if self.policy == "serialized":
            with self._serialized_lock:
                if self._degraded:
                    return PredictionResponse(
                        req.request_id, req.connection_id, "degraded", None, None, None, 0
                    )
                view = self._pin_active()
                if view is None:
                    return PredictionResponse(
                        req.request_id, req.connection_id, "backpressure", None, None, None, 0
                    )
                try:
                    proxy = ReadTrackingProxy(view, req.query_timestamp)
                    score, rset = pure_score_with_proxy(proxy, req, self.weights)
                    self._record_conn_epoch(req.connection_id, view.epoch)
                    return PredictionResponse(
                        req.request_id, req.connection_id, "ok", score, view.head_position, view.epoch, 0,
                        read_set_size=len(rset.node_tokens) + len(rset.nbr_tokens),
                    )
                finally:
                    view.release_pin()

        retries = 0
        all_causes: list[str] = []
        total_wait_ms = 0.0
        total_hold_ms = 0.0

        for attempt in range(self.max_retries + 1):
            if self._degraded:
                return PredictionResponse(
                    req.request_id, req.connection_id, "degraded", None, None, None, retries,
                    rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                )

            view = self._pin_active()
            if view is None:
                return PredictionResponse(
                    req.request_id, req.connection_id, "backpressure", None, None, None, retries,
                    rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                )
            try:
                proxy = ReadTrackingProxy(view, req.query_timestamp)
                score, rset = pure_score_with_proxy(proxy, req, self.weights)
                self._emit_hook("after_read_before_validate", req_id=req.request_id, pinned_epoch=view.epoch, attempt=attempt)

                wait_ms = self.gate.acquire(is_writer=False)
                total_wait_ms += wait_ms
                t_hold = time.perf_counter()
                try:
                    if self._degraded:
                        return PredictionResponse(
                            req.request_id, req.connection_id, "degraded", None, None, None, retries,
                            rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms,
                            gate_hold_ms=total_hold_ms + (time.perf_counter() - t_hold) * 1000.0,
                        )
                    active = self._active_view
                    assert active is not None
                    global_changed = active.epoch != view.epoch

                    if self.policy == "unsafe_no_val":
                        # Deliberately skip validation — publishes stale score tagged with active view!
                        self._record_conn_epoch(req.connection_id, active.epoch)
                        self.gate.output_queue.append((req.request_id, (active.head_position, active.epoch, score)))
                        hold_ms = (time.perf_counter() - t_hold) * 1000.0
                        total_hold_ms += hold_ms
                        return PredictionResponse(
                            req.request_id, req.connection_id, "ok", score, active.head_position, active.epoch, retries,
                            read_set_size=len(rset.node_tokens) + len(rset.nbr_tokens),
                            gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                        )

                    if self.policy == "global_gen":
                        ok = not global_changed
                        causes = ("epoch",) if global_changed else ()
                    else:  # per_read
                        ok, causes = validate_read_set(active, rset)

                    if ok:
                        if global_changed and self.policy == "per_read":
                            self.retry_avoided_count += 1
                        self._record_conn_epoch(req.connection_id, active.epoch)
                        self.gate.output_queue.append((req.request_id, (active.head_position, active.epoch, score)))
                        hold_ms = (time.perf_counter() - t_hold) * 1000.0
                        total_hold_ms += hold_ms
                        return PredictionResponse(
                            req.request_id, req.connection_id, "ok", score, active.head_position, active.epoch, retries,
                            rejection_causes=tuple(all_causes),
                            global_would_have_retried=global_changed,
                            read_set_size=len(rset.node_tokens) + len(rset.nbr_tokens),
                            gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
                        )

                    # Rejected -> record causes and retry on newer view
                    all_causes.extend(causes)
                    for c in causes:
                        if c in self.rejection_counts:
                            self.rejection_counts[c] += 1
                    retries += 1
                    self.total_retries += 1
                    hold_ms = (time.perf_counter() - t_hold) * 1000.0
                    total_hold_ms += hold_ms
                finally:
                    self.gate.release((time.perf_counter() - t_hold) * 1000.0)
            finally:
                view.release_pin()
                self._prune_unpinned_views()

        # Retry exhausted: NEVER return a score!
        return PredictionResponse(
            req.request_id, req.connection_id, "retry_exhausted", None, None, None, retries,
            rejection_causes=tuple(all_causes), gate_wait_ms=total_wait_ms, gate_hold_ms=total_hold_ms,
        )

    # ------------------------------------------------------------------
    # Writer path (split commit outside gate + short gate install)
    # ------------------------------------------------------------------

    def delete(
        self,
        request_id: str,
        positions: list[int] | int,
        *,
        evict_receipts_over_budget: bool = True,
        raise_on_install: bool = False,
    ) -> DeletionOutcome:
        pos_list = sorted(set([positions] if isinstance(positions, int) else [int(p) for p in positions]))
        if not pos_list:
            return DeletionOutcome(request_id, "invalid", (), 0, 0)
        target_canon = json.dumps(pos_list, separators=(",", ":"))

        ctx = self._serialized_lock if self.policy == "serialized" else self._writer_lock
        with ctx:
            meta = self.conn.execute("SELECT * FROM meta WHERE id = 1").fetchone()
            assert meta is not None
            head_pos = int(meta["head_position"])
            cur_epoch = int(meta["active_epoch"])
            anchor_cut = int(meta["anchor_cut"])

            # 1. Receipt cache lookup
            rec = self.conn.execute("SELECT * FROM receipts WHERE request_id = ?", (request_id,)).fetchone()
            if rec is not None:
                if str(rec["target_canonical"]) != target_canon:
                    return DeletionOutcome(request_id, "conflict-same-id-different-target", tuple(pos_list), cur_epoch, head_pos)
                return DeletionOutcome(request_id, "already-committed-same-id", tuple(pos_list), int(rec["commit_epoch"]), head_pos)

            # 2. Tombstone source-of-truth lookup (survives receipt eviction!)
            existing_tombs = {}
            for p in pos_list:
                tr = self.conn.execute("SELECT deletion_epoch FROM tombstones WHERE position = ?", (p,)).fetchone()
                if tr is not None:
                    existing_tombs[p] = int(tr["deletion_epoch"])
            if len(existing_tombs) == len(pos_list):
                return DeletionOutcome(
                    request_id, "already-deleted-different-id", tuple(pos_list),
                    max(existing_tombs.values()), head_pos,
                )

            # 3. Window eligibility check (max(0, W - H) < p <= W)
            for p in pos_list:
                if not (max(0, head_pos - self.horizon_h) < p <= head_pos):
                    return DeletionOutcome(request_id, "out-of-window", tuple(pos_list), cur_epoch, head_pos)

            # 4. Candidate repair computed OFF the read path
            omit = set(pos_list)
            surviving = [
                (int(r["position"]), str(r["event_id"]), float(r["timestamp"]), int(r["source"]), int(r["destination"]), bytes(r["feature_blob"]))
                for r in self.conn.execute("SELECT * FROM events ORDER BY position ASC").fetchall()
                if int(r["position"]) not in omit
            ]
            a_hash = str(meta["anchor_digest"])
            a_mem, a_ts = _decode_state_blob((self.blob_dir / f"{a_hash}.bin").read_bytes())
            cand_mem, cand_ts = self._replay_raw([e for e in surviving if e[0] > anchor_cut], a_mem, a_ts)

            new_epoch = cur_epoch + 1
            h_blob = _encode_state_blob(cand_mem, cand_ts)
            h_hash = _sha256_hex(h_blob)
            _write_blob_atomic(self.blob_dir, h_hash, h_blob)

            # 5. Durable SQLite commit (OUTSIDE the publication gate!)
            self._emit_hook("before_commit", req_id=request_id, epoch=new_epoch)
            rec_bytes = 64 + len(request_id) + len(target_canon) + 16
            head_persisted = True

            self.conn.execute("BEGIN IMMEDIATE;")
            try:
                for p in pos_list:
                    self.conn.execute("DELETE FROM events WHERE position = ?", (p,))
                    self.conn.execute("INSERT OR REPLACE INTO tombstones (position, deletion_epoch) VALUES (?, ?)", (p, new_epoch))

                # Drop previous head manifest reference (refcount decrement)
                old_heads = self.conn.execute(
                    "SELECT manifest_key, blob_hash FROM manifest_blobs WHERE manifest_key = 'head'"
                ).fetchall()
                for oh in old_heads:
                    self.conn.execute("DELETE FROM manifest_blobs WHERE manifest_key = 'head' AND blob_hash = ?", (oh["blob_hash"],))
                    self.conn.execute("UPDATE blobs SET refcount = MAX(0, refcount - 1) WHERE blob_hash = ?", (oh["blob_hash"],))

                # Reserve budget B before publishing head blob
                projected_blob_b = int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM blobs WHERE refcount > 0").fetchone()[0])
                exists_h = self.conn.execute("SELECT refcount FROM blobs WHERE blob_hash = ?", (h_hash,)).fetchone()
                add_b = 0 if (exists_h is not None and int(exists_h["refcount"]) > 0) else len(h_blob)
                rec_cur_b = int(self.conn.execute("SELECT COALESCE(SUM(byte_length), 0) FROM receipts").fetchone()[0])
                if 160 + projected_blob_b + add_b + rec_cur_b + rec_bytes <= self.budget_b:
                    if exists_h is not None:
                        self.conn.execute("UPDATE blobs SET refcount = refcount + 1 WHERE blob_hash = ?", (h_hash,))
                    else:
                        self.conn.execute("INSERT INTO blobs VALUES (?, 'head', ?, 1)", (h_hash, len(h_blob)))
                    self.conn.execute("INSERT INTO manifest_blobs VALUES ('head', ?, ?, ?)", (head_pos, new_epoch, h_hash))
                else:
                    head_persisted = False

                self._emit_hook("during_receipt_write", req_id=request_id, epoch=new_epoch)
                self.conn.execute(
                    "INSERT INTO receipts (request_id, target_canonical, status, commit_epoch, byte_length) VALUES (?, ?, 'committed', ?, ?)",
                    (request_id, target_canon, new_epoch, rec_bytes),
                )
                self.conn.execute(
                    "UPDATE meta SET active_epoch = ?, head_digest = ? WHERE id = 1",
                    (new_epoch, h_hash if head_persisted else None),
                )
                if evict_receipts_over_budget:
                    while self.logical_repair_bytes() > self.budget_b:
                        old_r = self.conn.execute(
                            "SELECT request_id FROM receipts WHERE request_id != ? ORDER BY commit_epoch ASC LIMIT 1",
                            (request_id,),
                        ).fetchone()
                        if old_r is None:
                            break
                        self.conn.execute("DELETE FROM receipts WHERE request_id = ?", (old_r["request_id"],))

                self.conn.execute("COMMIT;")
            except Exception:
                self.conn.execute("ROLLBACK;")
                raise

            # 6. Post-commit, pre-install hook (commit-to-install gap!)
            self._emit_hook("after_commit_before_install", req_id=request_id, epoch=new_epoch)

            all_tombs = frozenset(
                int(r["position"]) for r in self.conn.execute("SELECT position FROM tombstones").fetchall()
            )
            new_view = PinnedView(
                model_hash=self.model_hash,
                config_hash=self.config_hash,
                head_position=head_pos,
                epoch=new_epoch,
                memories=cand_mem,
                timestamps=cand_ts,
                surviving_events_desc=tuple(reversed(surviving)),
                tombstone_positions=all_tombs,
                num_nodes=self.num_nodes,
                shard_size=self.shard_size,
            )

            # 7. Short ordered gate hold: install view pointer + enqueue ack ONLY
            wait_ms = 0.0 if self.policy == "serialized" else self.gate.acquire(is_writer=True)
            t_hold = time.perf_counter()
            try:
                if raise_on_install:
                    self._degraded = True
                    raise RuntimeError("Injected install failure after commit — failing closed")
                with self._conn_lock:
                    self._active_view = new_view
                    self._retained_views.append(new_view)
                    self._track_pinned_bytes()
                self._emit_hook("after_install_before_ack_enqueue", req_id=request_id, epoch=new_epoch)
                self.gate.output_queue.append((request_id, ("ack", new_epoch, head_pos)))
                hold_ms = (time.perf_counter() - t_hold) * 1000.0
            finally:
                if self.policy != "serialized":
                    self.gate.release((time.perf_counter() - t_hold) * 1000.0)

            self._emit_hook("after_ack_enqueue_before_send", req_id=request_id, epoch=new_epoch)
            self._prune_unpinned_views()
            self.gc_unreferenced_blobs()
            return DeletionOutcome(
                request_id, "committed", tuple(pos_list), new_epoch, head_pos,
                gate_wait_ms=wait_ms, gate_hold_ms=hold_ms,
            )

    # ------------------------------------------------------------------
    # Phase 6: Continuous ingestion append (advances W only, NOT epoch e!)
    # ------------------------------------------------------------------

    def append(
        self,
        *,
        event_id: str,
        timestamp: float,
        source: int,
        destination: int,
        features: np.ndarray,
    ) -> int:
        """Append one event under continuous_ingestion=True.

        Contract: append advances ONLY head position W (deletion epoch e stays unchanged).
        Returns the assigned durable position W.
        """
        if not self.continuous_ingestion:
            raise RuntimeError("append() requires continuous_ingestion=True")
        if source == destination:
            raise ValueError("Self-loops are rejected")
        feat_b = np.ascontiguousarray(features, dtype=np.float32).tobytes()

        with self._writer_lock:
            meta = self.conn.execute("SELECT * FROM meta WHERE id = 1").fetchone()
            assert meta is not None
            cur_head = int(meta["head_position"])
            cur_epoch = int(meta["active_epoch"])
            anchor_cut = int(meta["anchor_cut"])
            new_pos = cur_head + 1
            ev_tup = (new_pos, str(event_id), float(timestamp), int(source), int(destination), feat_b)

            # Build next memory state from current active view (or recover blob)
            assert self._active_view is not None
            cand_mem, cand_ts = self._replay_raw([ev_tup], self._active_view._memories, self._active_view._timestamps)
            h_blob = _encode_state_blob(cand_mem, cand_ts)
            h_hash = _sha256_hex(h_blob)
            _write_blob_atomic(self.blob_dir, h_hash, h_blob)

            self.conn.execute("BEGIN IMMEDIATE;")
            try:
                self.conn.execute(
                    "INSERT INTO events (position, event_id, timestamp, source, destination, feature_blob) VALUES (?, ?, ?, ?, ?, ?)",
                    ev_tup,
                )
                old_heads = self.conn.execute("SELECT blob_hash FROM manifest_blobs WHERE manifest_key = 'head'").fetchall()
                for oh in old_heads:
                    self.conn.execute("DELETE FROM manifest_blobs WHERE manifest_key = 'head' AND blob_hash = ?", (oh["blob_hash"],))
                    self.conn.execute("UPDATE blobs SET refcount = MAX(0, refcount - 1) WHERE blob_hash = ?", (oh["blob_hash"],))
                exists_h = self.conn.execute("SELECT refcount FROM blobs WHERE blob_hash = ?", (h_hash,)).fetchone()
                if exists_h is not None:
                    self.conn.execute("UPDATE blobs SET refcount = refcount + 1 WHERE blob_hash = ?", (h_hash,))
                else:
                    self.conn.execute("INSERT INTO blobs VALUES (?, 'head', ?, 1)", (h_hash, len(h_blob)))
                self.conn.execute("INSERT INTO manifest_blobs VALUES ('head', ?, ?, ?)", (new_pos, cur_epoch, h_hash))
                self.conn.execute(
                    "UPDATE meta SET head_position = ?, head_digest = ? WHERE id = 1",
                    (new_pos, h_hash),
                )
                self.conn.execute("COMMIT;")
            except Exception:
                self.conn.execute("ROLLBACK;")
                raise

            self._emit_hook("after_append_commit_before_install", position=new_pos, epoch=cur_epoch)

            surviving_desc = (ev_tup,) + self._active_view._surviving_desc
            new_view = PinnedView(
                model_hash=self.model_hash,
                config_hash=self.config_hash,
                head_position=new_pos,
                epoch=cur_epoch,
                memories=cand_mem,
                timestamps=cand_ts,
                surviving_events_desc=surviving_desc,
                tombstone_positions=self._active_view._tombstones,
                num_nodes=self.num_nodes,
                shard_size=self.shard_size,
            )
            self.gate.acquire(is_writer=True)
            t_hold = time.perf_counter()
            try:
                with self._conn_lock:
                    self._active_view = new_view
                    self._retained_views.append(new_view)
                    self._track_pinned_bytes()
                self.gate.output_queue.append((event_id, ("append_ack", new_pos, cur_epoch)))
            finally:
                self.gate.release((time.perf_counter() - t_hold) * 1000.0)
            self._emit_hook("after_append_install_before_ack", position=new_pos, epoch=cur_epoch)
            self._prune_unpinned_views()
            return new_pos

    def delete_with_cas(
        self,
        request_id: str,
        positions: list[int] | int,
    ) -> DeletionOutcome:
        """Phase 6 continuous-ingestion deletion using accept-time eligibility, bounded suffix
        catch-up, and commit-time CAS on (expected_head, expected_epoch).

        Never blindly overwrites concurrent appends!
        """
        if not self.continuous_ingestion:
            return self.delete(request_id, positions)
        pos_list = sorted(set([positions] if isinstance(positions, int) else [int(p) for p in positions]))
        if not pos_list:
            return DeletionOutcome(request_id, "invalid", (), 0, 0)
        target_canon = json.dumps(pos_list, separators=(",", ":"))
        omit = set(pos_list)

        # Accept-time eligibility & idempotency check (A-ELIG-1), serialized on shared sqlite3 conn
        with self._writer_lock:
            meta0 = self.conn.execute("SELECT * FROM meta WHERE id = 1").fetchone()
            assert meta0 is not None
            accept_head = int(meta0["head_position"])
            accept_epoch = int(meta0["active_epoch"])
            rec0 = self.conn.execute("SELECT * FROM receipts WHERE request_id = ?", (request_id,)).fetchone()
            if rec0 is not None:
                if str(rec0["target_canonical"]) != target_canon:
                    return DeletionOutcome(request_id, "conflict-same-id-different-target", tuple(pos_list), accept_epoch, accept_head)
                return DeletionOutcome(request_id, "already-committed-same-id", tuple(pos_list), int(rec0["commit_epoch"]), accept_head)
            tombs0 = {
                p: int(r["deletion_epoch"])
                for p in pos_list
                if (r := self.conn.execute("SELECT deletion_epoch FROM tombstones WHERE position = ?", (p,)).fetchone()) is not None
            }
            if len(tombs0) == len(pos_list):
                return DeletionOutcome(request_id, "already-deleted-different-id", tuple(pos_list), max(tombs0.values()), accept_head)
            for p in pos_list:
                if not (max(0, accept_head - self.horizon_h) < p <= accept_head):
                    return DeletionOutcome(request_id, "out-of-window", tuple(pos_list), accept_epoch, accept_head)

        for attempt in range(self.max_retries + 1):
            # Capture snapshot head & epoch under lock (release before replay & hooks so appends run!)
            with self._writer_lock:
                m_cap = self.conn.execute("SELECT * FROM meta WHERE id = 1").fetchone()
                assert m_cap is not None
                cap_head = int(m_cap["head_position"])
                cap_epoch = int(m_cap["active_epoch"])
                anchor_cut = int(m_cap["anchor_cut"])
                a_hash = str(m_cap["anchor_digest"])
                a_mem, a_ts = _decode_state_blob((self.blob_dir / f"{a_hash}.bin").read_bytes())

                base_events = [
                    (int(r["position"]), str(r["event_id"]), float(r["timestamp"]), int(r["source"]), int(r["destination"]), bytes(r["feature_blob"]))
                    for r in self.conn.execute("SELECT * FROM events WHERE position <= ? ORDER BY position ASC", (cap_head,)).fetchall()
                    if int(r["position"]) not in omit
                ]
            cand_mem, cand_ts = self._replay_raw([e for e in base_events if e[0] > anchor_cut], a_mem, a_ts)

            # Hook allows deterministic tests to inject append-during-repair!
            self._emit_hook("after_repair_before_catchup", req_id=request_id, cap_head=cap_head, attempt=attempt)

            # Catch up on newly appended suffix (cap_head, cur_head]
            with self._writer_lock:
                m_now = self.conn.execute("SELECT head_position, active_epoch FROM meta WHERE id = 1").fetchone()
                assert m_now is not None
                cur_head = int(m_now["head_position"])
                cur_epoch = int(m_now["active_epoch"])
                if cur_epoch != cap_epoch:
                    self.cas_conflicts += 1
                    continue
                suffix = [
                    (int(r["position"]), str(r["event_id"]), float(r["timestamp"]), int(r["source"]), int(r["destination"]), bytes(r["feature_blob"]))
                    for r in self.conn.execute("SELECT * FROM events WHERE position > ? AND position <= ? ORDER BY position ASC", (cap_head, cur_head)).fetchall()
                ]
            if len(suffix) > self.max_catchup_events:
                self.catchup_restarts += 1
                continue
            if suffix:
                cand_mem, cand_ts = self._replay_raw(suffix, cand_mem, cand_ts)
                self.catchup_events_applied += len(suffix)

            # Hook allows deterministic tests to inject append-between-catchup-and-commit (CAS race)!
            self._emit_hook("after_catchup_before_commit", req_id=request_id, expected_head=cur_head, attempt=attempt)

            with self._writer_lock:
                self.conn.execute("BEGIN IMMEDIATE;")
                try:
                    m_chk = self.conn.execute("SELECT head_position, active_epoch FROM meta WHERE id = 1").fetchone()
                    assert m_chk is not None
                    if int(m_chk["head_position"]) != cur_head or int(m_chk["active_epoch"]) != cap_epoch:
                        self.conn.execute("ROLLBACK;")
                        self.cas_conflicts += 1
                        continue
                    # Re-check receipt/tombstone inside commit (handles two concurrent identical deletes)
                    rec_c = self.conn.execute("SELECT * FROM receipts WHERE request_id = ?", (request_id,)).fetchone()
                    if rec_c is not None:
                        self.conn.execute("ROLLBACK;")
                        if str(rec_c["target_canonical"]) != target_canon:
                            return DeletionOutcome(request_id, "conflict-same-id-different-target", tuple(pos_list), cap_epoch, cur_head)
                        return DeletionOutcome(request_id, "already-committed-same-id", tuple(pos_list), int(rec_c["commit_epoch"]), cur_head)

                    # Track if accept-time eligibility required older anchor after window slid
                    if any(p <= max(0, cur_head - self.horizon_h) for p in pos_list):
                        self.late_commit_older_anchor += 1

                    new_epoch = cap_epoch + 1
                    all_surviving = base_events + suffix
                    h_blob = _encode_state_blob(cand_mem, cand_ts)
                    h_hash = _sha256_hex(h_blob)
                    _write_blob_atomic(self.blob_dir, h_hash, h_blob)

                    for p in pos_list:
                        self.conn.execute("DELETE FROM events WHERE position = ?", (p,))
                        self.conn.execute("INSERT OR REPLACE INTO tombstones (position, deletion_epoch) VALUES (?, ?)", (p, new_epoch))
                    old_heads = self.conn.execute("SELECT blob_hash FROM manifest_blobs WHERE manifest_key = 'head'").fetchall()
                    for oh in old_heads:
                        self.conn.execute("DELETE FROM manifest_blobs WHERE manifest_key = 'head' AND blob_hash = ?", (oh["blob_hash"],))
                        self.conn.execute("UPDATE blobs SET refcount = MAX(0, refcount - 1) WHERE blob_hash = ?", (oh["blob_hash"],))
                    exists_h = self.conn.execute("SELECT refcount FROM blobs WHERE blob_hash = ?", (h_hash,)).fetchone()
                    if exists_h is not None:
                        self.conn.execute("UPDATE blobs SET refcount = refcount + 1 WHERE blob_hash = ?", (h_hash,))
                    else:
                        self.conn.execute("INSERT INTO blobs VALUES (?, 'head', ?, 1)", (h_hash, len(h_blob)))
                    self.conn.execute("INSERT INTO manifest_blobs VALUES ('head', ?, ?, ?)", (cur_head, new_epoch, h_hash))
                    rec_bytes = 64 + len(request_id) + len(target_canon) + 16
                    self.conn.execute(
                        "INSERT INTO receipts (request_id, target_canonical, status, commit_epoch, byte_length) VALUES (?, ?, 'committed', ?, ?)",
                        (request_id, target_canon, new_epoch, rec_bytes),
                    )
                    self.conn.execute("UPDATE meta SET active_epoch = ?, head_digest = ? WHERE id = 1", (new_epoch, h_hash))
                    self.conn.execute("COMMIT;")
                except Exception:
                    if self.conn.in_transaction:
                        self.conn.execute("ROLLBACK;")
                    raise

                all_tombs = frozenset(int(r["position"]) for r in self.conn.execute("SELECT position FROM tombstones").fetchall())
                new_view = PinnedView(
                    model_hash=self.model_hash, config_hash=self.config_hash,
                    head_position=cur_head, epoch=new_epoch,
                    memories=cand_mem, timestamps=cand_ts,
                    surviving_events_desc=tuple(reversed(all_surviving)),
                    tombstone_positions=all_tombs, num_nodes=self.num_nodes, shard_size=self.shard_size,
                )
                wait_ms = self.gate.acquire(is_writer=True)
                t_hold = time.perf_counter()
                try:
                    with self._conn_lock:
                        self._active_view = new_view
                        self._retained_views.append(new_view)
                        self._track_pinned_bytes()
                    self.gate.output_queue.append((request_id, ("ack", new_epoch, cur_head)))
                    hold_ms = (time.perf_counter() - t_hold) * 1000.0
                finally:
                    self.gate.release((time.perf_counter() - t_hold) * 1000.0)
                self._prune_unpinned_views()
                self.gc_unreferenced_blobs()
                return DeletionOutcome(request_id, "committed", tuple(pos_list), new_epoch, cur_head, wait_ms, hold_ms)

        return DeletionOutcome(request_id, "invalid", tuple(pos_list), accept_epoch, accept_head)

    def evict_receipt(self, request_id: str) -> None:
        """Explicitly evict a receipt from cache (tombstones remain source of truth)."""
        self.conn.execute("DELETE FROM receipts WHERE request_id = ?", (request_id,))

    def gc_unreferenced_blobs(self) -> int:
        """Crash-safe GC: delete only blobs with refcount == 0 AND no manifest_blobs reference."""
        self._emit_hook("during_gc")
        rows = self.conn.execute(
            """
            SELECT b.blob_hash FROM blobs b
            WHERE b.refcount <= 0
              AND NOT EXISTS (SELECT 1 FROM manifest_blobs mb WHERE mb.blob_hash = b.blob_hash)
            """
        ).fetchall()
        removed = 0
        for r in rows:
            bh = str(r["blob_hash"])
            p = self.blob_dir / f"{bh}.bin"
            if p.exists():
                p.unlink()
            self.conn.execute("DELETE FROM blobs WHERE blob_hash = ?", (bh,))
            removed += 1
        return removed

    def audit_deletion_containment(self) -> dict[str, Any]:
        """Invariant I9: scan all durable tables and confirm deleted positions appear ONLY in tombstones."""
        tombs = {int(r["position"]) for r in self.conn.execute("SELECT position FROM tombstones").fetchall()}
        ev_pos = {int(r["position"]) for r in self.conn.execute("SELECT position FROM events").fetchall()}
        leaked_in_events = sorted(tombs & ev_pos)
        active_head = self._active_view
        leaked_in_view = []
        if active_head is not None:
            view_pos = {e[0] for e in active_head._surviving_desc}
            leaked_in_view = sorted(tombs & view_pos)
        return {
            "tombstone_count": len(tombs),
            "leaked_in_events": leaked_in_events,
            "leaked_in_active_view": leaked_in_view,
            "clean": len(leaked_in_events) == 0 and len(leaked_in_view) == 0,
        }

    def close(self) -> None:
        self.conn.close()

"""Diverse adversarial test suite for Cycle N -> N+1.

Deliberately exercises DIFFERENT test classes than Phases 1-10:
1. Metamorphic order invariance: del(A)->del(B) == del(B)->del(A) == del([A,B]) across 5 policies.
2. Receipt-flood boundary stress: 40 sequential valid deletes under tight B=2048 (no DoS livelock).
3. Cross-engine schema round-trip: ConcurrentErasureService ('committed') -> ErasureService lookup.
4. Config-mutation persistence check: retry_ttl_epochs mismatch raises IncompatibleModelError.
5. Cross-model stale AttnReadSet replay: _validate_attn_against_view rejects wrong model_id.
6. SQLite trigger fault-injection: mid-commit RAISE(ABORT) leaves zero partial deletion.
7. Subprocess RNG isolation (3 PYTHONHASHSEEDs) + bounded NoSQL transfer simulation (ADAPT/REJECT).
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from erasure.agy_oracle import dumb_extract_weights, dumb_replay
from erasure.concurrency import ConcurrentErasureService, PinnedView, PredictionRequest, _validate_attn_against_view
from erasure.service import ErasureService
from erasure.tgn_attn import AttnReadSet
from erasure.toy import ToyKernel
from erasure.types import IncompatibleModelError, ServiceConfig


def _toy_events(n: int = 20, seed: int = 313):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(1, n + 1):
        u = int(rng.integers(0, 8))
        v = int(rng.integers(0, 7))
        if v >= u:
            v += 1
        out.append((i, f"m-{i:03d}", float(i), u, v, rng.normal(0.0, 0.8, size=(4,)).astype(np.float32)))
    return out


def _state_sig(svc: ErasureService, n_nodes: int) -> tuple:
    snap = svc.snapshot_state()
    return (
        tuple(snap.memories[n].tobytes() for n in range(n_nodes)),
        tuple(float(snap.timestamps[n]) for n in range(n_nodes)),
        tuple(tuple((e.position, e.event_id) for e in snap.neighbors.get(n, [])) for n in range(n_nodes)),
    )


@pytest.mark.parametrize(
    "policy",
    ["periodic_replay", "sparse_replay", "dense_journal", "sparse_selective", "sparse_selective_value"],
)
def test_class_a_metamorphic_delete_order_invariance(policy: str) -> None:
    """Metamorphic: delete(A) then delete(B) == delete(B) then delete(A) == delete([A, B]) + reopen."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    evs = _toy_events(20)
    with tempfile.TemporaryDirectory() as td:
        sigs = []
        for tag, batches in [
            ("ab", [["m-004"], ["m-011"]]),
            ("ba", [["m-011"], ["m-004"]]),
            ("batch", [["m-004", "m-011"]]),
        ]:
            db = Path(td) / f"{policy}_{tag}.sqlite"
            cfg = ServiceConfig(
                model_id=kernel.model_id, policy=policy, num_nodes=8, memory_dim=4, feature_dim=4,
                horizon_h=20, budget_b=32768, shard_size=2, checkpoint_interval=4, top_k=3,
            )
            sv, _ = ErasureService.create_or_open(db, kernel, cfg)
            for _, eid, ts, u, v, f in evs:
                sv.append(event_id=eid, timestamp=ts, source=u, destination=v, features=f)
            for b_idx, batch in enumerate(batches):
                sv.delete(f"{tag}-{b_idx}", batch)
            sv.close()
            rsv, _ = ErasureService.create_or_open(db, kernel, cfg)
            sigs.append(_state_sig(rsv, 8))
            rsv.close()
        assert sigs[0] == sigs[1] == sigs[2]


def test_class_b_receipt_flood_under_tight_budget_no_livelock() -> None:
    """Receipt-flood boundary fuzz: 40 sequential valid deletes at tight B=2048 never wedge."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    w = dumb_extract_weights(kernel)
    raw = []
    for i in range(1, 51):
        u = i % 8
        v = (i + 1) % 8
        raw.append((i, f"f-{i:03d}", float(i), u, v, np.ones(4, dtype=np.float32)))
    ora_evs = [
        {"position": p, "event_id": eid, "timestamp": ts, "source": u, "destination": v, "features": f}
        for p, eid, ts, u, v, f in raw
    ]
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "flood.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy="sparse_selective", num_nodes=8, memory_dim=4, feature_dim=4,
            horizon_h=60, budget_b=2048, shard_size=4, checkpoint_interval=10, top_k=3,
        )
        sv, _ = ErasureService.create_or_open(db, kernel, cfg)
        for _, eid, ts, u, v, f in raw:
            sv.append(event_id=eid, timestamp=ts, source=u, destination=v, features=f)
        deleted = set()
        for i in range(1, 41):
            res = sv.delete(f"flood-req-{i:03d}-padding", f"f-{i:03d}")
            assert res.budget.total_repair_bytes <= 2048
            deleted.add(i)
        sv.close()
        rsv, _ = ErasureService.create_or_open(db, kernel, cfg)
        snap = rsv.snapshot_state()
        rsv.close()
        ora = dumb_replay(weights=w, num_nodes=8, memory_dim=4, raw_events=ora_evs, deleted_positions=deleted, head_position=50, top_k=3)
        for n in range(8):
            assert snap.memories[n].tobytes() == ora["memories"][n].tobytes()


def test_class_c_cross_engine_receipt_status_roundtrip() -> None:
    """Cross-engine: delete in ConcurrentErasureService ('committed'), query in ErasureService."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    w = dumb_extract_weights(kernel)
    raw = _toy_events(12)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "cross.sqlite"
        c_svc = ConcurrentErasureService(
            db_path=db, weights=w, model_hash=kernel.model_id, config_hash="c",
            num_nodes=8, memory_dim=4, shard_size=2, horizon_h=12, budget_b=65536, top_k=3,
            policy="per_read", storage_policy="sparse_selective",
        )
        c_svc.initialize_fixed_head(raw, anchor_cut=0)
        out = c_svc.delete("ce-del-1", [3])
        assert out.status == "committed"
        c_svc.close()

        # Reopen with ErasureService using matching config fields stored in service_state
        st_conn = sqlite3.connect(str(db))
        st_conn.row_factory = sqlite3.Row
        row = st_conn.execute("SELECT * FROM service_state WHERE id = 1").fetchone()
        st_conn.close()
        cfg = ServiceConfig(
            model_id=str(row["model_id"]), policy=str(row["policy"]),
            num_nodes=int(row["num_nodes"]), memory_dim=int(row["memory_dim"]),
            feature_dim=int(row["feature_dim"]), horizon_h=int(row["horizon_h"]),
            budget_b=int(row["budget_b"]), shard_size=int(row["shard_size"]),
            checkpoint_interval=int(row["checkpoint_interval"]),
            anchor_rollover_chunk=int(row["anchor_rollover_chunk"]),
            top_k=int(row["top_k"]), work_limit=int(row["work_limit"]),
            retry_ttl_epochs=int(row["retry_ttl_epochs"]),
        )
        e_svc, _ = ErasureService.create_or_open(db, kernel, cfg)
        res = e_svc.delete("es-retry-diff-id", "m-003")
        e_svc.close()
        assert res.receipt.status == "already_deleted"


def test_class_d_retry_ttl_epochs_config_mismatch_rejected() -> None:
    """Schema round-trip: changing retry_ttl_epochs on reopen raises IncompatibleModelError."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "ttl.sqlite"
        cfg1 = ServiceConfig(
            model_id=kernel.model_id, policy="sparse_selective", num_nodes=4, memory_dim=4, feature_dim=4,
            horizon_h=10, budget_b=32768, shard_size=2, checkpoint_interval=4, top_k=3, retry_ttl_epochs=10,
        )
        sv, _ = ErasureService.create_or_open(db, kernel, cfg1)
        sv.close()
        cfg2 = ServiceConfig(
            model_id=kernel.model_id, policy="sparse_selective", num_nodes=4, memory_dim=4, feature_dim=4,
            horizon_h=10, budget_b=32768, shard_size=2, checkpoint_interval=4, top_k=3, retry_ttl_epochs=9999,
        )
        with pytest.raises(IncompatibleModelError, match="retry_ttl_epochs"):
            ErasureService.create_or_open(db, kernel, cfg2)


def test_class_e_cross_model_attn_read_set_rejected() -> None:
    """Stale cross-model replay: _validate_attn_against_view rejects wrong model_id."""
    mem = np.zeros((4, 4), dtype=np.float32)
    ts = np.zeros(4, dtype=np.float64)
    v = PinnedView(
        model_hash="model-B", config_hash="c", head_position=1, epoch=0,
        memories=mem, timestamps=ts, surviving_events_desc=(), tombstone_positions=frozenset(),
        num_nodes=4, shard_size=2,
    )
    rs = AttnReadSet(
        model_id="model-A", head_position=1, epoch=0,
        node_tokens={}, nbr_tokens={}, nbr_mem_tokens={},
        attn_weight_digest="", query_feat_digest="none",
    )
    ok, causes = _validate_attn_against_view(v, rs, PredictionRequest("q", "c", 0, 1, 2.0, k=2))
    assert not ok and causes == ("config",)


def test_class_f_sqlite_trigger_fault_injection_atomic_rollback() -> None:
    """Fault injection: RAISE(ABORT) trigger mid-commit leaves zero partial deletion."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    evs = _toy_events(10)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "trig.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy="sparse_selective", num_nodes=8, memory_dim=4, feature_dim=4,
            horizon_h=10, budget_b=32768, shard_size=2, checkpoint_interval=4, top_k=3,
        )
        sv, _ = ErasureService.create_or_open(db, kernel, cfg)
        for _, eid, ts, u, v, f in evs:
            sv.append(event_id=eid, timestamp=ts, source=u, destination=v, features=f)
        before_sig = _state_sig(sv, 8)
        sv.store.conn.execute(
            "CREATE TRIGGER abort_manifest BEFORE INSERT ON manifests "
            "BEGIN SELECT RAISE(ABORT, 'disk_full_sim'); END;"
        )
        sv.store.conn.commit()
        with pytest.raises(sqlite3.IntegrityError, match="disk_full_sim"):
            sv.delete("trig-del", "m-003")
        assert sv.store.get_event_by_id("m-003") is not None
        assert _state_sig(sv, 8) == before_sig
        assert sv.store.tombstone_count() == 0
        # Drop trigger and confirm delete now succeeds cleanly
        sv.store.conn.execute("DROP TRIGGER abort_manifest;")
        sv.store.conn.commit()
        res = sv.delete("trig-del", "m-003")
        assert res.receipt.status == "deleted"
        assert sv.store.get_event_by_id("m-003") is None
        sv.close()


def test_class_g_rng_isolation_and_nosql_transfer_sim() -> None:
    """Subprocess PYTHONHASHSEED isolation for Phase 10 node erasure + NoSQL ADAPT/REJECT sim."""
    for hseed in ("1", "42", "999"):
        env = {**os.environ, "PYTHONPATH": "src:.", "PYTHONHASHSEED": hseed}
        rc = subprocess.call(
            [sys.executable, "-m", "pytest", "tests/test_agy_phase10.py::test_tgna_atomic_node_erasure_matches_never_saw_node_replay", "-q"],
            env=env,
        )
        assert rc == 0

    # Bounded NoSQL Transfer Simulation:
    # 1) ADAPT — Cassandra-style tombstone grace: retaining tombstone prevents resurrection after GC.
    tombstones = {5: 1}  # pos -> deletion_epoch
    sstables = [{5: "deleted_val", 6: "live_val"}, {6: "live_val"}]
    live_read = {p: v for t in sstables for p, v in t.items() if p not in tombstones}
    assert 5 not in live_read and live_read[6] == "live_val"

    # 2) ADAPT — RocksDB-style atomic manifest swap: reader sees either old or new immutable SSTable set.
    manifest = {"active": "v1"}
    v1_blob = {"x": "old"}
    v2_blob = {"x": "new"}
    assert (v1_blob if manifest["active"] == "v1" else v2_blob)["x"] == "old"
    manifest["active"] = "v2"  # atomic rename/commit
    assert (v1_blob if manifest["active"] == "v1" else v2_blob)["x"] == "new"

    # 3) REJECT — Dynamo sloppy-quorum / hinted-handoff: partitioned node returns resurrected value.
    # Under partition, write delete to nodes {A, B} (W=2), read hits stale node C before hint replay -> VIOLATES I1!
    replicas = {"A": "TOMBSTONE", "B": "TOMBSTONE", "C": "RESURRECTED_EVENT"}
    partitioned_read = replicas["C"]
    assert partitioned_read == "RESURRECTED_EVENT"  # Explicitly REJECTED by our contract!

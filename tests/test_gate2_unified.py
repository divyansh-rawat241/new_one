"""Gate 2 comprehensive tests for the unified single-store SQLite ConcurrentErasureService."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import pytest

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import (
    ConcurrentErasureService,
    PredictionRequest,
)
from erasure.store import SQLiteStore
from erasure.tgn import configure_deterministic_cpu, generate_synthetic_dataset, train_and_freeze_tgn
from erasure.tgn_attn import ProperFrozenTGNKernel, ProperTGNModule
from erasure.toy import ToyKernel, make_kt_demo_stream, make_random_stream
from erasure.types import (
    BudgetInfeasibleError,
    DURABLE_POLICIES,
    IncompatibleModelError,
    OutOfOrderEventError,
    RecoveryError,
    ServiceConfig,
)


def _toy_raw(events):
    return [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]


def _toy_ora(events):
    return [
        {
            "position": e.position,
            "event_id": e.event_id,
            "timestamp": e.timestamp,
            "source": e.source,
            "destination": e.destination,
            "features": e.features,
        }
        for e in events
    ]


@pytest.mark.parametrize("storage_policy", DURABLE_POLICIES)
def test_unified_engine_all_5_durable_policies_match_oracle(tmp_path, storage_policy: str) -> None:
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=11)
    evs = make_random_stream(num_nodes=8, num_events=20, feature_dim=4, seed=31, allow_ties=False)
    svc = ConcurrentErasureService(
        db_path=tmp_path / f"uni_{storage_policy}.sqlite",
        kernel=k,
        model_hash=k.model_id,
        config_hash="c",
        num_nodes=8,
        memory_dim=4,
        shard_size=4,
        horizon_h=20,
        budget_b=262144,
        top_k=5,
        policy="per_read",
        storage_policy=storage_policy,
        checkpoint_interval=5,
    )
    svc.initialize_fixed_head(_toy_raw(evs), anchor_cut=0)
    d1 = svc.delete("d1", [evs[3].position])
    d2 = svc.delete("d2", [evs[12].position])
    assert d1.status == "committed" and d2.status == "committed"

    ora = dumb_replay(
        weights=dumb_extract_weights(k), num_nodes=8, memory_dim=4,
        raw_events=_toy_ora(evs), deleted_positions={evs[3].position, evs[12].position},
        head_position=20, top_k=5,
    )
    resp = svc.predict(PredictionRequest("p1", "conn1", 0, 1, 50.0, k=5))
    assert resp.status == "ok"
    assert resp.score == dumb_score(dumb_extract_weights(k), ora, 0, 1, 50.0, k=5)
    assert svc.audit_deletion_containment()["clean"]
    svc.close()


def test_unified_engine_tgna_concurrent_neighbor_memory_and_zero_sql_reads(tmp_path) -> None:
    """End-to-end TGN-A inside ConcurrentErasureService catches neighbor_memory race with 0 SQL reads."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = ProperTGNModule(
        raw_feature_dim=8, proj_feat_dim=8, memory_dim=8, time_dim=4,
        msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, dropout=0.0, use_attention=True,
    )
    k = ProperFrozenTGNKernel(mod, model_id="tgna-uni")
    # ProperFrozenTGNKernel.score() must NEVER silently fall back to zero neighbor memories!
    with pytest.raises(NotImplementedError):
        k.score(None, None, [], [], 1.0)  # type: ignore[arg-type]

    # Natural unpatched graph: ev1=(D=2, A=0), ev2=(A=0, B=1). Delete ev2 -> A's mem changes, D & E unchanged!
    raw = [
        (1, "da", 1.0, 2, 0, np.full(8, 0.5, dtype=np.float32)),
        (2, "ab", 2.0, 0, 1, np.ones(8, dtype=np.float32)),
    ]
    paused = threading.Event()
    go = threading.Event()
    once = {"done": False}

    def hook(name: str, info: dict) -> None:
        if name == "after_read_before_validate" and not once["done"]:
            once["done"] = True
            paused.set()
            assert go.wait(timeout=5.0)

    svc = ConcurrentErasureService(
        db_path=tmp_path / "tgna_uni.sqlite",
        kernel=k,
        model_hash=k.model_id,
        config_hash="c",
        num_nodes=4,
        memory_dim=8,
        shard_size=2,
        horizon_h=4,
        budget_b=262144,
        top_k=5,
        policy="per_read",
        hook=hook,
        attn_tau=1.0,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)

    # Trace SQLite: predict() must execute ZERO raw SQL statements
    sql_log: list[str] = []
    once["done"] = True  # skip pause for sql trace
    svc.conn.set_trace_callback(sql_log.append)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r0 = svc.predict(PredictionRequest("q0", "c1", 2, 3, 3.0, k=5))
    svc.conn.set_trace_callback(None)
    assert r0.status == "ok" and sql_log == []
    assert [w for w in caught if "not writable" in str(w.message)] == []

    # Now race reader (2, 3) against deleting ev2 (0, 1)
    once["done"] = False
    holder = {}
    def reader():
        holder["r"] = svc.predict(PredictionRequest("q1", "c1", 2, 3, 3.0, k=5))

    t = threading.Thread(target=reader)
    t.start()
    assert paused.wait(timeout=5.0)
    assert svc.delete("del-ab", [2]).status == "committed"
    go.set()
    t.join(timeout=5.0)

    r1 = holder["r"]
    assert r1.status == "ok" and r1.view_epoch == 1
    assert r1.retries >= 1
    assert "neighbor_memory" in r1.rejection_causes
    assert r1.score != r0.score
    svc.close()


def test_persisted_edge_type_survives_recover_append_and_delete(tmp_path) -> None:
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=29)
    raw = [
        (1, "h-1", 1.0, 0, 2, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), "follow"),
        (2, "h-2", 2.0, 0, 3, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), "mention"),
        (3, "h-3", 3.0, 0, 4, np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), "follow"),
    ]
    db = tmp_path / "et_persist.sqlite"
    svc = ConcurrentErasureService(
        db_path=db, kernel=k, model_hash=k.model_id, config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=3, horizon_h=10, budget_b=262144,
        top_k=1, policy="per_read", continuous_ingestion=True,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    svc.append(event_id="h-4", timestamp=4.0, source=4, destination=5, features=np.full(4, 0.25, dtype=np.float32), edge_type="reply")
    svc.close()

    # Reopen and recover from SQLite — edge_type must survive!
    svc2 = ConcurrentErasureService(
        db_path=db, kernel=k, model_hash=k.model_id, config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=3, horizon_h=10, budget_b=262144,
        top_k=1, policy="per_read", continuous_ingestion=True,
    )
    v = svc2.recover()
    assert v.neighbor_entries(0, 1, edge_type="follow")[0].position == 3
    assert v.neighbor_entries(0, 1, edge_type="mention")[0].position == 2
    assert v.neighbor_entries(0, 1, edge_type="reply") == []

    # Delete follow event 3 -> refill strictly returns follow event 1 (skipping mention event 2)
    assert svc2.delete_with_cas("del-f3", [3]).status == "committed"
    assert svc2._active_view.neighbor_entries(0, 1, edge_type="follow")[0].position == 1
    assert svc2._active_view.neighbor_entries(0, 1, edge_type="mention")[0].position == 2
    assert svc2.audit_deletion_containment()["clean"]
    svc2.close()


def test_mixed_tombstone_preserves_epoch_and_gap_rejected(tmp_path) -> None:
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    # Gap at position 2 (raw positions: 1, 3, 4)
    raw = [
        (1, "e1", 1.0, 0, 1, np.ones(4, dtype=np.float32)),
        (3, "e3", 3.0, 1, 2, np.ones(4, dtype=np.float32)),
        (4, "e4", 4.0, 2, 3, np.ones(4, dtype=np.float32)),
    ]
    svc = ConcurrentErasureService(
        db_path=tmp_path / "gap.sqlite", kernel=k, model_hash=k.model_id, config_hash="c",
        num_nodes=4, memory_dim=4, shard_size=2, horizon_h=4, budget_b=262144, top_k=3,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    # Nonexistent gap position 2 must NOT fabricate tombstone or bump epoch
    g = svc.delete("del-gap", [2])
    assert g.status == "not-found"
    assert svc.store.get_tombstone_epoch(2) is None
    assert svc.store.get_service_state().active_epoch == 0

    # Delete 1 at epoch 1
    d1 = svc.delete("d1", [1])
    assert d1.status == "committed" and d1.epoch == 1
    # Mixed batch [1, 3]: must delete 3 at epoch 2 AND preserve 1's original tombstone epoch 1!
    d2 = svc.delete("d2", [1, 3])
    assert d2.status == "committed" and d2.epoch == 2
    assert svc.store.get_tombstone_epoch(1) == 1
    assert svc.store.get_tombstone_epoch(3) == 2
    assert svc.audit_deletion_containment()["clean"]
    svc.close()


def test_degraded_blocks_all_mutations_until_recover(tmp_path) -> None:
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    evs = make_kt_demo_stream_raw()
    svc = ConcurrentErasureService(
        db_path=tmp_path / "deg.sqlite", kernel=k, model_hash=k.model_id, config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=262144, top_k=3,
        continuous_ingestion=True,
    )
    svc.initialize_fixed_head(evs, anchor_cut=0)
    with pytest.raises(RuntimeError, match="failing closed"):
        svc.delete("d1", [1], raise_on_install=True)
    with pytest.raises(RecoveryError):
        svc.delete("d2", [2])
    with pytest.raises(RecoveryError):
        svc.delete_with_cas("d3", [3])
    with pytest.raises(RecoveryError):
        svc.append(event_id="e5", timestamp=5.0, source=0, destination=2, features=np.ones(4, dtype=np.float32))
    assert svc.predict(PredictionRequest("p", "c", 0, 1, 5.0)).status == "degraded"
    # Recovery clears degraded cleanly
    v = svc.recover()
    assert v.epoch == 1
    assert svc.predict(PredictionRequest("p2", "c", 0, 1, 5.0)).status == "ok"
    svc.close()


def make_kt_demo_stream_raw():
    from erasure.toy import make_kt_demo_stream
    evs, _, _ = make_kt_demo_stream(4)
    return _toy_raw(evs)


def test_append_ordering_budget_and_cas_retry_exhausted(tmp_path) -> None:
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    evs = make_kt_demo_stream_raw()
    svc = ConcurrentErasureService(
        db_path=tmp_path / "ord.sqlite", kernel=k, model_hash=k.model_id, config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=6, budget_b=262144, top_k=3,
        continuous_ingestion=True, max_retries=1,
    )
    svc.initialize_fixed_head(evs, anchor_cut=0)
    with pytest.raises(OutOfOrderEventError):
        svc.append(event_id="bad-ts", timestamp=2.0, source=0, destination=2, features=np.ones(4, dtype=np.float32))
    svc.close()

    # CAS retry exhaustion returns retry_exhausted (not invalid)
    holder = {}
    seq = {"n": 0}
    def hook(name: str, info: dict) -> None:
        if name == "after_catchup_before_commit":
            seq["n"] += 1
            holder["s"].append(event_id=f"race-{seq['n']}", timestamp=10.0 + seq["n"], source=4, destination=5, features=np.ones(4, dtype=np.float32))
    svc2 = ConcurrentErasureService(
        db_path=tmp_path / "cas_ex.sqlite", kernel=k, model_hash=k.model_id, config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=10, budget_b=262144, top_k=3,
        continuous_ingestion=True, max_retries=1, hook=hook,
    )
    holder["s"] = svc2
    svc2.initialize_fixed_head(evs, anchor_cut=0)
    out = svc2.delete_with_cas("d-ex", [1])
    assert out.status == "retry_exhausted"
    svc2.close()


def test_pinned_view_byte_size_tracks_actual_feature_dim_and_bounded_conn_lru(tmp_path) -> None:
    k_small = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    k_big = ToyKernel(memory_dim=4, feature_dim=172, seed=7)
    s_small = ConcurrentErasureService(
        db_path=tmp_path / "sz_s.sqlite", kernel=k_small, model_hash="ms", config_hash="c",
        num_nodes=4, memory_dim=4, shard_size=2, horizon_h=4, budget_b=262144, top_k=3,
    )
    s_big = ConcurrentErasureService(
        db_path=tmp_path / "sz_b.sqlite", kernel=k_big, model_hash="mb", config_hash="c",
        num_nodes=4, memory_dim=4, shard_size=2, horizon_h=4, budget_b=262144, top_k=3,
        max_conn_epoch_entries=4,
    )
    v_s = s_small.initialize_fixed_head([(1, "e1", 1.0, 0, 1, np.zeros(4, dtype=np.float32))])
    v_b = s_big.initialize_fixed_head([(1, "e1", 1.0, 0, 1, np.zeros(172, dtype=np.float32))])
    # 2 endpoints * (172 - 4) * 4 bytes = 1344 bytes exact difference
    assert (v_b.byte_size - v_s.byte_size) == 2 * (172 - 4) * 4
    # Bounded LRU eviction
    for i in range(10):
        s_big._record_conn_epoch(f"conn-{i}", 0)
    assert len(s_big._conn_max_epoch) == 4
    s_small.close()
    s_big.close()


def test_verify_compatibility_and_cli_persist_full_config(tmp_path) -> None:
    import os
    db = tmp_path / "cli_cfg.sqlite"
    env = {**os.environ, "PYTHONPATH": f"src{os.pathsep}."}
    r_init = subprocess.run(
        [sys.executable, "-m", "erasure.cli", "init", "--db", str(db), "--policy", "sparse_selective_value",
         "--num-nodes", "6", "--horizon", "12", "--budget", "65536",
         "--shard-size", "3", "--checkpoint-interval", "7", "--anchor-chunk", "5", "--top-k", "2", "--work-limit", "321"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert json.loads(r_init.stdout)["policy"] == "sparse_selective_value"
    # Reopen via CLI status/ingest — must NOT reset custom fields
    r_ing = subprocess.run(
        [sys.executable, "-m", "erasure.cli", "ingest", "--db", str(db), "--event-id", "e1",
         "--timestamp", "1.0", "--source", "0", "--destination", "1", "--features", "1,0,0,0"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert json.loads(r_ing.stdout)["head"] == 1

    st_store = SQLiteStore(db)
    st = st_store.get_service_state()
    assert st.top_k == 2 and st.checkpoint_interval == 7 and st.anchor_rollover_chunk == 5 and st.work_limit == 321
    bad_cfg = ServiceConfig(
        model_id=st.model_id, policy=st.policy, num_nodes=st.num_nodes, memory_dim=st.memory_dim,
        feature_dim=4, horizon_h=st.horizon_h, budget_b=st.budget_b, shard_size=st.shard_size,
        checkpoint_interval=st.checkpoint_interval, anchor_rollover_chunk=st.anchor_rollover_chunk,
        top_k=99, work_limit=st.work_limit,
    )
    with pytest.raises(IncompatibleModelError):
        st_store.verify_compatibility(bad_cfg)
    st_store.close()


def test_cow_pinned_view_append_is_sublinear_in_history(tmp_path) -> None:
    """Micro-benchmark: PinnedView.with_appended_event() time must not grow linearly with |E|."""
    from erasure.concurrency import PinnedView
    from erasure.types import NodeState

    num_nodes = 200
    feat_b = np.zeros(8, dtype=np.float32).tobytes()
    mems = np.zeros((num_nodes, 16), dtype=np.float32)
    ts = np.zeros(num_nodes, dtype=np.float64)
    v = PinnedView(
        model_hash="m", config_hash="c", head_position=0, epoch=0,
        memories=mems, timestamps=ts, num_nodes=num_nodes, shard_size=8,
    )
    ns = NodeState(np.ones(16, dtype=np.float32), 1.0)
    rng = np.random.default_rng(7)

    early_times = []
    late_times = []
    total = 2500
    for pos in range(1, total + 1):
        u = int(rng.integers(0, num_nodes))
        w = int(rng.integers(0, num_nodes - 1))
        if w >= u:
            w += 1
        t0 = time.perf_counter()
        v = v.with_appended_event(
            position=pos, event_id=f"e-{pos}", timestamp=float(pos),
            source=u, destination=w, feat_bytes=feat_b,
            new_src_state=ns, new_dst_state=ns,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        if 50 <= pos < 250:
            early_times.append(dt)
        elif total - 200 <= pos <= total:
            late_times.append(dt)

    med_early = float(np.median(early_times))
    med_late = float(np.median(late_times))
    # 12x more history must NOT cause >3x slowdown (old O(|E|) rebuild grew ~12x!)
    assert med_late < max(med_early * 3.0, med_early + 0.05), (
        f"Expected flat COW append time: early={med_early:.4f}ms, late={med_late:.4f}ms"
    )


def test_canonical_nbr_token_handles_negative_predeploy_positions() -> None:
    from erasure.concurrency import canonical_nbr_token
    tok = canonical_nbr_token(((-12, "pre-0012", 0.5, 3, b"\x00" * 16),))
    assert isinstance(tok, str) and len(tok) == 24

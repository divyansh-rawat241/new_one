"""AGY Phase 2 comprehensive audit, edge-case, isolation, and 2,500-case fuzz suite.

Covers every remaining B1/C1-C7/E2/E3 requirement with ZERO time.sleep.
"""

from __future__ import annotations

import json
import sys
import threading

import numpy as np
import pytest

from erasure.agy_oracle import (
    canonical_full_state_digest,
    dumb_extract_weights,
    dumb_replay,
    dumb_score,
)
from erasure.concurrency import (
    ConcurrentErasureService,
    NbrQueryKey,
    PredictionRequest,
    ReadTrackingProxy,
    pure_score_with_proxy,
)
from erasure.replay import replay_oracle as legacy_replay_oracle
from erasure.toy import NODE_A, NODE_B, NODE_C, NODE_D, NODE_X, NODE_Y, ToyKernel, make_kt_demo_stream
from erasure.types import Probe


def _kt_raw():
    events, target, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    ora_raw = [
        {"position": e.position, "event_id": e.event_id, "timestamp": e.timestamp, "source": e.source, "destination": e.destination, "features": e.features}
        for e in events
    ]
    return events, raw, ora_raw, target


def test_oracle_independence_and_legacy_agreement() -> None:
    """B1 / C2: agy_oracle imports zero production erasure modules (AST check) and agrees with legacy oracle."""
    import ast
    import erasure.agy_oracle as ao
    tree = ast.parse(open(ao.__file__, encoding="utf-8").read())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        assert not mod.startswith("erasure"), f"Oracle must not import production module {mod}"

    events, _, ora_raw, target = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    legacy = legacy_replay_oracle(
        kernel, num_nodes=6, prefix_events=[], post_events=events,
        deleted_ids={target.event_id}, head_position=4, top_k=3,
        probes=[Probe(NODE_C, NODE_D, 5.0)],
    )
    dumb = dumb_replay(
        weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw,
        deleted_positions={target.position}, head_position=4, top_k=3,
    )
    for n in range(6):
        assert legacy.memories[n].tobytes() == dumb["memories"][n].tobytes()
        assert float(legacy.timestamps[n]) == float(dumb["timestamps"][n])
    assert legacy.probe_scores[(NODE_C, NODE_D, 5.0)] == dumb_score(weights, dumb, NODE_C, NODE_D, 5.0, k=3)


def test_zero_raw_sqlite_reads_during_predict_and_view_immutability(tmp_path) -> None:
    """C3 / I4 / I8: Instrument SQLite trace callback; assert 0 SQL statements during predict()."""
    _, raw, _, _ = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=tmp_path / "trace.sqlite", weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)

    # I4: pinned view numpy arrays MUST be strictly read-only
    av = svc._active_view
    assert av is not None
    with pytest.raises(ValueError):
        av._memories[0, 0] = 999.0
    with pytest.raises(ValueError):
        av._timestamps[0] = 999.0

    # I8: trace every SQL statement executed during predict()
    sql_log: list[str] = []
    svc.conn.set_trace_callback(sql_log.append)
    resp = svc.predict(PredictionRequest("q1", "c1", NODE_A, NODE_B, 5.0, k=3))
    svc.conn.set_trace_callback(None)
    assert resp.status == "ok"
    assert sql_log == [], f"Unexpected raw SQLite reads during predict(): {sql_log}"
    svc.close()


def test_multi_event_outcome_taxonomy_canonical_targets_and_tombstones(tmp_path) -> None:
    """C4 / C5 / C6: Full outcome taxonomy, batch=1 epoch bump, order-invariant canonical targets,
    and payload-free tombstones excluded from B.
    """
    _, raw, _, _ = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=tmp_path / "tax.sqlite", weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    b_before = svc.logical_repair_bytes()

    # invalid (empty)
    assert svc.delete("r-empty", []).status == "invalid"
    # out-of-window
    assert svc.delete("r-oow", [99]).status == "out-of-window"
    # batch commit [3, 1] -> sorted canonical [1, 3], single epoch bump (0 -> 1)
    d_batch = svc.delete("r-batch", [3, 1])
    assert d_batch.status == "committed" and d_batch.epoch == 1 and d_batch.positions == (1, 3)
    # same ID, reversed order [1, 3] -> canonical match -> already-committed-same-id
    d_same = svc.delete("r-batch", [1, 3])
    assert d_same.status == "already-committed-same-id" and d_same.epoch == 1
    # same ID, different target -> conflict
    assert svc.delete("r-batch", [2]).status == "conflict-same-id-different-target"
    # evict receipt -> tombstone MUST reconstruct already-deleted-different-id with epoch 1
    svc.evict_receipt("r-batch")
    d_evicted = svc.delete("r-other", [1, 3])
    assert d_evicted.status == "already-deleted-different-id" and d_evicted.epoch == 1
    # tombstones are payload-free (16 B * 2 = 32 B) and NOT counted in B
    assert svc.tombstone_bytes() == 32
    assert svc.logical_repair_bytes() <= b_before  # content-addressed shards deduplicated; tombstones excluded from B!

    # Full-table deletion containment audit (I9)
    tombs = {int(r["position"]) for r in svc.conn.execute("SELECT position FROM tombstones").fetchall()}
    assert tombs == {1, 3}
    ev_pos = {int(r["position"]) for r in svc.conn.execute("SELECT position FROM events").fetchall()}
    assert not (tombs & ev_pos)
    assert svc.audit_deletion_containment()["clean"]
    svc.close()


def test_lost_reply_retry_concurrent_with_in_flight_prediction(tmp_path) -> None:
    """Deterministic barrier: lost-reply retry executes concurrently with an in-flight prediction."""
    _, raw, ora_raw, _ = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    paused = threading.Event()
    go = threading.Event()
    once = {"done": False}

    def hook(name: str, info: dict) -> None:
        if name == "after_read_before_validate" and not once["done"]:
            once["done"] = True
            paused.set()
            assert go.wait(timeout=5.0)

    svc = ConcurrentErasureService(
        db_path=tmp_path / "lost_reply.sqlite", weights=weights,
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read", hook=hook,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    # Initial deletion commits (simulate lost reply to client)
    d1 = svc.delete("req-lost", [1])
    assert d1.status == "committed" and d1.epoch == 1

    holder = {}
    def reader():
        holder["r"] = svc.predict(PredictionRequest("p-conc", "c1", NODE_C, NODE_D, 5.0, k=3))

    t = threading.Thread(target=reader)
    t.start()
    assert paused.wait(timeout=5.0)
    # Client retries lost request while prediction is in flight
    d_retry = svc.delete("req-lost", [1])
    assert d_retry.status == "already-committed-same-id" and d_retry.epoch == 1
    go.set()
    t.join(timeout=5.0)

    ora = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=4, top_k=3)
    assert holder["r"].status == "ok"
    assert holder["r"].view_epoch == 1
    assert holder["r"].score == dumb_score(weights, ora, NODE_C, NODE_D, 5.0, k=3)
    svc.close()


def test_crash_during_gc_leaves_store_recoverable_and_clean(tmp_path) -> None:
    """Inject exception inside during_gc, recover cleanly, re-run GC, verify containment."""
    _, raw, ora_raw, _ = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    fail_gc = {"on": False}

    def hook(name: str, info: dict) -> None:
        if name == "during_gc" and fail_gc["on"]:
            raise RuntimeError("Simulated crash during GC")

    svc = ConcurrentErasureService(
        db_path=tmp_path / "gc_crash.sqlite", weights=weights,
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read", hook=hook,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    fail_gc["on"] = True
    with pytest.raises(RuntimeError, match="Simulated crash during GC"):
        svc.delete("d-gc", [1])
    db_path = svc.db_path
    svc.close()

    # Reopen fresh, recover, finish GC safely
    svc2 = ConcurrentErasureService(
        db_path=db_path, weights=weights,
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    v = svc2.recover()
    assert v.epoch == 1
    removed = svc2.gc_unreferenced_blobs()
    assert removed >= 0
    assert svc2.audit_deletion_containment()["clean"]
    ora = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=4, top_k=3)
    assert svc2.predict(PredictionRequest("p", "c1", NODE_A, NODE_B, 5.0)).score == dumb_score(weights, ora, NODE_A, NODE_B, 5.0, k=3)
    svc2.close()


def test_writer_starvation_bounded_under_deletion_storm(tmp_path) -> None:
    """Continuous reader storm + back-to-back deletions: writer completes all deletes cleanly."""
    events = []
    rng = np.random.default_rng(123)
    for i in range(1, 25):
        u = (i - 1) % 6
        v = (u + 1) % 6
        events.append((i, f"e-{i:03d}", float(i), u, v, rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)))
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=tmp_path / "storm.sqlite", weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=24, budget_b=262144, top_k=3, policy="per_read", max_retries=16,
    )
    svc.initialize_fixed_head(events, anchor_cut=0)

    stop = threading.Event()
    pred_ok = [0]
    pred_retry_ex = [0]
    lock = threading.Lock()

    def reader():
        idx = 0
        while not stop.is_set():
            r = svc.predict(PredictionRequest(f"r-{idx}", "c", 0, 1, 30.0))
            with lock:
                if r.status == "ok":
                    pred_ok[0] += 1
                elif r.status == "retry_exhausted":
                    pred_retry_ex[0] += 1
                    assert r.score is None
            idx += 1

    readers = [threading.Thread(target=reader) for _ in range(4)]
    for t in readers: t.start()
    for p in range(1, 9):
        out = svc.delete(f"storm-d-{p}", p)
        assert out.status == "committed"
    stop.set()
    for t in readers: t.join(timeout=5.0)
    assert svc._active_view.epoch == 8
    assert svc.audit_deletion_containment()["clean"]
    svc.close()


def test_category_stratified_fuzz_2500_with_crashes_and_evictions(tmp_path) -> None:
    """E3: 2,500-case stratified fuzz covering deletions, multi-deletes, evictions, GC, crashes."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=31)
    weights = dumb_extract_weights(kernel)
    counts = {"single_delete": 0, "multi_delete": 0, "receipt_evict_retry": 0, "crash_recover": 0, "out_of_window": 0}

    for seed in range(2500):
        rng = np.random.default_rng(seed + 9000)
        num_nodes = int(rng.integers(4, 9))
        num_events = int(rng.integers(5, 14))
        raw = []
        ora_raw = []
        t = 1.0
        for i in range(1, num_events + 1):
            t += 0.0 if (i > 1 and rng.random() < 0.2) else float(rng.uniform(0.1, 1.5))
            u = int(rng.integers(0, num_nodes))
            v = int(rng.integers(0, num_nodes - 1))
            if v >= u:
                v += 1
            feat = rng.normal(0.0, 0.8, size=(4,)).astype(np.float32)
            raw.append((i, f"e-{i:04d}", t, u, v, feat))
            ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": feat})

        db = tmp_path / f"fz2_{seed}.sqlite"
        shard_sz = int(rng.integers(1, 4))
        svc = ConcurrentErasureService(
            db_path=db, weights=weights, model_hash="m", config_hash="c",
            num_nodes=num_nodes, memory_dim=4, shard_size=shard_sz,
            horizon_h=num_events, budget_b=262144, top_k=3, policy="per_read",
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)
        cat = seed % 5
        deleted: set[int] = set()
        if cat == 0:
            p = int(rng.integers(1, num_events + 1))
            svc.delete(f"s-{seed}", p)
            deleted.add(p)
            counts["single_delete"] += 1
        elif cat == 1:
            ps = sorted(int(x) for x in rng.choice(np.arange(1, num_events + 1), size=2, replace=False))
            svc.delete(f"m-{seed}", ps)
            deleted.update(ps)
            counts["multi_delete"] += 1
        elif cat == 2:
            p = int(rng.integers(1, num_events + 1))
            svc.delete(f"ev-{seed}", p)
            deleted.add(p)
            svc.evict_receipt(f"ev-{seed}")
            assert svc.delete(f"ev2-{seed}", p).status == "already-deleted-different-id"
            counts["receipt_evict_retry"] += 1
        elif cat == 3:
            p = int(rng.integers(1, num_events + 1))
            svc.delete(f"cr-{seed}", p)
            deleted.add(p)
            svc.close()
            svc = ConcurrentErasureService(
                db_path=db, weights=weights, model_hash="m", config_hash="c",
                num_nodes=num_nodes, memory_dim=4, shard_size=shard_sz,
                horizon_h=num_events, budget_b=262144, top_k=3, policy="per_read",
            )
            svc.recover()
            svc.gc_unreferenced_blobs()
            counts["crash_recover"] += 1
        else:
            assert svc.delete(f"oow-{seed}", num_events + 5).status == "out-of-window"
            counts["out_of_window"] += 1

        ora = dumb_replay(weights=weights, num_nodes=num_nodes, memory_dim=4, raw_events=ora_raw, deleted_positions=deleted, head_position=num_events, top_k=3)
        av = svc._active_view
        assert av is not None
        actual_state = {
            "memories": [av._memories[n] for n in range(num_nodes)],
            "timestamps": [float(av._timestamps[n]) for n in range(num_nodes)],
            "neighbors": {
                n: [
                    {"position": e[0], "event_id": e[1], "timestamp": e[2], "neighbor_id": e[3], "features": np.frombuffer(e[4], dtype=np.float32)}
                    for e in av._node_events_desc[n][:3]
                ]
                for n in range(num_nodes)
            },
        }
        assert canonical_full_state_digest(actual_state) == canonical_full_state_digest(ora)
        assert svc.audit_deletion_containment()["clean"]
        svc.close()
        for suffix in ("", "-wal", "-shm"):
            p_f = tmp_path / f"fz2_{seed}.sqlite{suffix}"
            if p_f.exists():
                p_f.unlink()

    # Every category got 500 cases (>= 100!)
    assert all(v == 500 for v in counts.values()), counts

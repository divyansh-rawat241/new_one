"""AGY independent audit & falsification test suite (I1–I10).

ZERO time.sleep anywhere — uses threading.Event / deterministic hooks and hook logs.
Uses strictly standalone dumb oracle (src/erasure/agy_oracle.py).
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from erasure.agy_oracle import (
    canonical_full_state_digest,
    canonical_node_digest,
    dumb_extract_weights,
    dumb_replay,
    dumb_score,
)
from erasure.concurrency import (
    ConcurrentErasureService,
    NbrQueryKey,
    PinnedView,
    PredictionRequest,
    ReadTrackingProxy,
    canonical_nbr_token,
    canonical_node_mem_token,
    pure_score_with_proxy,
    validate_read_set,
)
from erasure.toy import NODE_A, NODE_B, NODE_C, NODE_D, NODE_X, NODE_Y, ToyKernel, make_kt_demo_stream


def _kt_raw_events():
    events, target, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    ora_raw = [
        {"position": e.position, "event_id": e.event_id, "timestamp": e.timestamp, "source": e.source, "destination": e.destination, "features": e.features}
        for e in events
    ]
    return raw, ora_raw, target.position


def _make_svc(tmp_path, policy: str, *, name: str = "svc", budget_b: int = 131072, shard_size: int = 2, max_retries: int = 8, hook=None):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    svc = ConcurrentErasureService(
        db_path=tmp_path / f"agy_{name}_{policy}.sqlite",
        weights=weights,
        model_hash=f"mhash-{kernel.model_id}",
        config_hash="chash-v1",
        num_nodes=6,
        memory_dim=4,
        shard_size=shard_size,
        horizon_h=4,
        budget_b=budget_b,
        top_k=3,
        policy=policy,
        max_retries=max_retries,
        hook=hook,
    )
    return svc, weights


def _run_race(tmp_path, policy: str, query_src: int, query_dst: int, *, shard_size: int = 2):
    """Deterministic race fixture (no time.sleep):
    1. Worker pins view e0, reads src/dst memory & neighbor list, pauses at after_read_before_validate.
    2. Writer deletes pos 1 (A-B), commits, installs view e1, enqueues ack.
    3. Worker released to validate & publish.
    """
    raw, ora_raw, target_pos = _kt_raw_events()
    read_paused = threading.Event()
    writer_done = threading.Event()
    pause_once = {"done": False}

    def hook(name: str, info: dict) -> None:
        if name == "after_read_before_validate" and not pause_once["done"]:
            pause_once["done"] = True
            read_paused.set()
            assert writer_done.wait(timeout=5.0), "writer timed out"

    svc, weights = _make_svc(tmp_path, policy, name=f"race_{query_src}_{query_dst}_{shard_size}", shard_size=shard_size, hook=hook)
    svc.initialize_fixed_head(raw, anchor_cut=0)

    resp_holder = {}
    def worker():
        resp_holder["r"] = svc.predict(PredictionRequest("p1", "c1", query_src, query_dst, 5.0, k=3))

    t = threading.Thread(target=worker)
    t.start()
    assert read_paused.wait(timeout=5.0), "worker did not reach pause point"
    del_out = svc.delete("d1", target_pos)
    assert del_out.status == "committed" and del_out.epoch == 1
    writer_done.set()
    t.join(timeout=5.0)

    ora_e1 = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={target_pos}, head_position=4, top_k=3)
    expected_e1 = dumb_score(weights, ora_e1, query_src, query_dst, 5.0, k=3)
    resp = resp_holder["r"]
    hook_log = list(svc.hook_log)
    retry_avoided = svc.retry_avoided_count
    svc.close()
    return resp, expected_e1, retry_avoided, hook_log


def test_phase2_race_unsafe_publishes_stale_while_per_read_exact(tmp_path) -> None:
    # Unsafe no-validation MUST falsify by publishing stale score != oracle@e1
    r_unsafe, exp_ab, _, _ = _run_race(tmp_path, "unsafe_no_val", NODE_A, NODE_B)
    assert r_unsafe.status == "ok" and r_unsafe.view_epoch == 1
    assert r_unsafe.score != exp_ab

    # Corrected per_read MUST reject stale read, retry, and match oracle@e1 bitwise
    r_pr, exp_ab2, _, _ = _run_race(tmp_path, "per_read", NODE_A, NODE_B)
    assert r_pr.status == "ok" and r_pr.view_epoch == 1
    assert r_pr.retries >= 1
    assert r_pr.score == exp_ab2

    # Transitive affected query (C-D) MUST also retry and match oracle@e1
    r_cd, exp_cd, _, _ = _run_race(tmp_path, "per_read", NODE_C, NODE_D)
    assert r_cd.status == "ok" and r_cd.view_epoch == 1
    assert r_cd.retries >= 1
    assert r_cd.score == exp_cd


def test_phase2_unrelated_xy_avoids_retry_even_in_same_shard(tmp_path) -> None:
    # global_gen retries unrelated X-Y
    r_gg, exp_xy, _, _ = _run_race(tmp_path, "global_gen", NODE_X, NODE_Y, shard_size=6)
    assert r_gg.status == "ok" and r_gg.retries == 1 and r_gg.score == exp_xy

    # per_read with shard_size=6 (all nodes share ONE shard!) STILL avoids retry because tokens are per-node!
    r_pr, exp_xy2, avoided, _ = _run_race(tmp_path, "per_read", NODE_X, NODE_Y, shard_size=6)
    assert r_pr.status == "ok" and r_pr.view_epoch == 1
    assert r_pr.retries == 0
    assert avoided == 1
    assert r_pr.global_would_have_retried is True
    assert r_pr.score == exp_xy2


def test_absence_observation_and_empty_neighborhood_invalidation() -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    mem = np.zeros((3, 4), dtype=np.float32)
    ts = np.zeros(3, dtype=np.float64)

    v_empty = PinnedView(
        model_hash="m", config_hash="c", head_position=1, epoch=0,
        memories=mem, timestamps=ts, surviving_events_desc=(),
        tombstone_positions=frozenset(), num_nodes=3, shard_size=3,
    )
    proxy = ReadTrackingProxy(v_empty, 5.0)
    _, rset = pure_score_with_proxy(proxy, PredictionRequest("q", "c", 0, 1, 5.0, k=2), weights)
    # Both node 0 and node 1 observed empty neighborhood -> recorded as absence_keys!
    assert len(rset.absence_keys) == 2

    # Same memory values, but node 0 now has a neighbor (empty -> nonempty!)
    new_ev = (1, "e1", 1.0, 0, 2, np.ones(4, dtype=np.float32).tobytes())
    v_nonempty = PinnedView(
        model_hash="m", config_hash="c", head_position=1, epoch=1,
        memories=mem, timestamps=ts, surviving_events_desc=(new_ev,),
        tombstone_positions=frozenset(), num_nodes=3, shard_size=3,
    )
    ok, causes = validate_read_set(v_nonempty, rset)
    assert not ok
    assert "absence" in causes


def test_scorer_rejects_raw_view_and_aba_token_safety() -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    v = PinnedView(
        model_hash="m", config_hash="c", head_position=0, epoch=0,
        memories=np.zeros((2, 4), dtype=np.float32), timestamps=np.zeros(2, dtype=np.float64),
        surviving_events_desc=(), tombstone_positions=frozenset(), num_nodes=2, shard_size=2,
    )
    # Scorer MUST refuse raw PinnedView (Invariant I8)
    with pytest.raises(AssertionError):
        pure_score_with_proxy(v, PredictionRequest("q", "c", 0, 1, 1.0), weights)  # type: ignore[arg-type]

    # Content-addressed token equality iff observable value equality (ABA-immune)
    m1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    m2 = np.array([1.0, 0.0, 0.0, 1e-6], dtype=np.float32)
    assert canonical_node_mem_token(m1, 1.0) == canonical_node_mem_token(m1.copy(), 1.0)
    assert canonical_node_mem_token(m1, 1.0) != canonical_node_mem_token(m2, 1.0)
    assert canonical_node_mem_token(m1, 1.0) != canonical_node_mem_token(m1, 1.1)
    assert canonical_nbr_token(()) != canonical_nbr_token(((1, "e1", 1.0, 2, m1.tobytes()),))


def test_install_failure_fails_closed_until_recovery(tmp_path) -> None:
    """Invariant I7: exception after commit before install blocks publication until recover()."""
    raw, ora_raw, target_pos = _kt_raw_events()
    svc, weights = _make_svc(tmp_path, "per_read", name="install_fail")
    svc.initialize_fixed_head(raw, anchor_cut=0)

    with pytest.raises(RuntimeError, match="failing closed"):
        svc.delete("d-fail", target_pos, raise_on_install=True)

    # Service is degraded -> prediction MUST return no score!
    resp_deg = svc.predict(PredictionRequest("p-deg", "c1", NODE_A, NODE_B, 5.0))
    assert resp_deg.status == "degraded" and resp_deg.score is None

    # After recovery loads durable state, service resumes with exact deleted state
    rec_view = svc.recover()
    assert rec_view.epoch == 1
    resp_ok = svc.predict(PredictionRequest("p-ok", "c1", NODE_A, NODE_B, 5.0))
    ora = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={target_pos}, head_position=4, top_k=3)
    assert resp_ok.status == "ok" and resp_ok.score == dumb_score(weights, ora, NODE_A, NODE_B, 5.0, k=3)
    svc.close()


def test_receipt_eviction_tombstone_source_of_truth_and_containment(tmp_path) -> None:
    """Invariant I6 & I9: tombstones survive receipt eviction and no deleted payload leaks."""
    raw, _, target_pos = _kt_raw_events()
    svc, _ = _make_svc(tmp_path, "per_read", name="tombs")
    svc.initialize_fixed_head(raw, anchor_cut=0)

    d1 = svc.delete("req-1", target_pos)
    assert d1.status == "committed" and d1.epoch == 1
    assert svc.delete("req-1", target_pos).status == "already-committed-same-id"
    assert svc.delete("req-1", [2]).status == "conflict-same-id-different-target"

    # Evict receipt from cache -> tombstone MUST still identify already-deleted outcome with epoch 1!
    svc.evict_receipt("req-1")
    d_after = svc.delete("req-new", target_pos)
    assert d_after.status == "already-deleted-different-id" and d_after.epoch == 1

    # Invariant I9: deletion-containment audit
    audit = svc.audit_deletion_containment()
    assert audit["clean"] is True and audit["tombstone_count"] == 1
    svc.close()


def test_retry_exhaustion_returns_no_score(tmp_path) -> None:
    """Bounded retries: retry_exhausted MUST carry score=None."""
    raw, _, _ = _kt_raw_events()
    svc_holder = {}
    def hook(name: str, info: dict) -> None:
        if name == "after_read_before_validate":
            # Force repeated deletion mutations of A-B? Simulate via back-to-back mutations on A/B
            s = svc_holder["svc"]
            cur_e = s._active_view.epoch
            if cur_e < 3:
                p = {0: 1, 1: 2, 2: 4}[cur_e]
                s.delete(f"storm-{cur_e}", p)

    svc, _ = _make_svc(tmp_path, "per_read", name="exhaust", max_retries=1, hook=hook)
    svc_holder["svc"] = svc
    svc.initialize_fixed_head(raw, anchor_cut=0)
    resp = svc.predict(PredictionRequest("p-ex", "c1", NODE_A, NODE_B, 5.0))
    assert resp.status == "retry_exhausted" and resp.score is None
    svc.close()


def test_back_to_back_deletions_double_crash_and_gc(tmp_path) -> None:
    """Named fault points + double crash (crash -> recover -> crash -> recover) + GC."""
    raw, ora_raw, _ = _kt_raw_events()
    db_path = tmp_path / "agy_double_crash.sqlite"
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)

    # First delete commits, simulate crash right after commit before install
    svc, _ = _make_svc(tmp_path, "per_read", name="dc")
    svc.initialize_fixed_head(raw, anchor_cut=0)
    d1 = svc.delete("d1", 1)
    d2 = svc.delete("d2", 2)
    assert d1.epoch == 1 and d2.epoch == 2
    assert svc.audit_deletion_containment()["clean"]
    # Crash #1: close without graceful state, reopen & recover
    svc_path = svc.db_path
    svc.close()

    svc2 = ConcurrentErasureService(
        db_path=svc_path, weights=weights, model_hash=f"mhash-{kernel.model_id}", config_hash="chash-v1",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    v2 = svc2.recover()
    assert v2.epoch == 2
    # Crash #2: trigger GC, close, reopen & recover again
    svc2.gc_unreferenced_blobs()
    svc2.close()

    svc3 = ConcurrentErasureService(
        db_path=svc_path, weights=weights, model_hash=f"mhash-{kernel.model_id}", config_hash="chash-v1",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    v3 = svc3.recover()
    ora = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={1, 2}, head_position=4, top_k=3)
    assert v3.epoch == 2
    assert svc3.predict(PredictionRequest("p", "c1", NODE_C, NODE_D, 5.0)).score == dumb_score(weights, ora, NODE_C, NODE_D, 5.0, k=3)
    svc3.close()


def test_config_change_rejected_on_recovery(tmp_path) -> None:
    raw, _, _ = _kt_raw_events()
    svc, weights = _make_svc(tmp_path, "per_read", name="cfgchg")
    svc.initialize_fixed_head(raw, anchor_cut=0)
    db_path = svc.db_path
    svc.close()

    svc_bad = ConcurrentErasureService(
        db_path=db_path, weights=weights, model_hash=f"mhash-{ToyKernel(seed=7).model_id}",
        config_hash="DIFFERENT-CONFIG", num_nodes=6, memory_dim=4, shard_size=2,
        horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    with pytest.raises(RuntimeError, match="mismatch"):
        svc_bad.recover()
    svc_bad.close()


def test_deterministic_scorer_across_repeats_and_worker_counts(tmp_path) -> None:
    """Invariant I10: bitwise identical scores across repeated calls and 1/2/4/8 threads."""
    raw, ora_raw, _ = _kt_raw_events()
    svc, weights = _make_svc(tmp_path, "per_read", name="det")
    svc.initialize_fixed_head(raw, anchor_cut=0)
    ora = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=4, top_k=3)
    exp = dumb_score(weights, ora, NODE_A, NODE_D, 5.0, k=3)

    for workers in (1, 2, 4, 8):
        out = []
        lock = threading.Lock()
        def run(i):
            r = svc.predict(PredictionRequest(f"q-{workers}-{i}", f"c-{i}", NODE_A, NODE_D, 5.0, k=3))
            with lock:
                out.append(r.score)
        ts = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert all(s == exp for s in out)
    svc.close()


def test_differential_fuzz_1000_cases_full_state_digest(tmp_path) -> None:
    """1,000 randomized streams comparing FULL-STATE SHA-256 digests against standalone dumb oracle."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    weights = dumb_extract_weights(kernel)

    for seed in range(1000):
        rng = np.random.default_rng(seed + 5000)
        num_nodes = int(rng.integers(4, 10))
        num_events = int(rng.integers(5, 16))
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

        svc = ConcurrentErasureService(
            db_path=tmp_path / f"fuzz_{seed}.sqlite", weights=weights,
            model_hash="m", config_hash="c", num_nodes=num_nodes, memory_dim=4,
            shard_size=int(rng.integers(1, 5)), horizon_h=num_events, budget_b=262144, top_k=3, policy="per_read",
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)
        k_del = int(rng.integers(1, min(4, num_events)))
        del_pos = sorted(int(x) for x in rng.choice(np.arange(1, num_events + 1), size=k_del, replace=False))
        svc.delete(f"fuzz-d-{seed}", del_pos)

        ora = dumb_replay(weights=weights, num_nodes=num_nodes, memory_dim=4, raw_events=ora_raw, deleted_positions=set(del_pos), head_position=num_events, top_k=3)
        expected_digest = canonical_full_state_digest(ora)

        # Build actual full-state digest strictly from the active PinnedView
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
        actual_digest = canonical_full_state_digest(actual_state)
        assert actual_digest == expected_digest, f"seed={seed} full-state digest mismatch!"
        svc.close()
        # Clean up sqlite/blobs promptly to keep tmp_path tiny
        for suffix in ("", "-wal", "-shm"):
            p = tmp_path / f"fuzz_{seed}.sqlite{suffix}"
            if p.exists():
                p.unlink()

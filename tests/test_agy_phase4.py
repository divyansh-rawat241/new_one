"""AGY Phase 4 test suite:
- Cross-process view cache key immunity (head, epoch, model_hash, config_hash) & read-only immutability
- Stale cached worker view cannot publish past coordinator gate
- Deletion-containment & anchor-safety audit under continuous_ingestion=True
- 5,000-case stratified fuzz suite (10 categories x 500 cases) with crash injection & double crash!
"""

from __future__ import annotations

import numpy as np
import pytest

from erasure.agy_oracle import (
    canonical_full_state_digest,
    dumb_extract_weights,
    dumb_replay,
    dumb_score,
)
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.toy import NODE_A, NODE_B, NODE_X, NODE_Y, ToyKernel, make_kt_demo_stream
from experiments.agy_phase4_process import _build_payload, _init_worker, _worker_fn


def _view_digest(svc: ConcurrentErasureService) -> str:
    av = svc._active_view
    assert av is not None
    state = {
        "memories": [av._memories[n] for n in range(svc.num_nodes)],
        "timestamps": [float(av._timestamps[n]) for n in range(svc.num_nodes)],
        "neighbors": {
            n: [
                {"position": e[0], "event_id": e[1], "timestamp": e[2], "neighbor_id": e[3], "features": np.frombuffer(e[4], dtype=np.float32)}
                for e in av._node_events_desc[n][: svc.top_k]
            ]
            for n in range(svc.num_nodes)
        },
    }
    return canonical_full_state_digest(state)


def test_cross_process_cache_key_immutability_and_stale_rejection() -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    ora_raw = [
        {"position": e.position, "event_id": e.event_id, "timestamp": e.timestamp, "source": e.source, "destination": e.destination, "features": e.features}
        for e in events
    ]
    ora0 = dumb_replay(weights=w, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=4, top_k=3)
    ora1 = dumb_replay(weights=w, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=4, top_k=3)
    v0, _, _, _ = _build_payload(ora0, 3)
    v1, ntok1, btok1, _ = _build_payload(ora1, 3)

    key_a = (4, 0, "modelA", "cfg1")
    key_b = (4, 0, "modelB", "cfg1")  # same (head, epoch), DIFFERENT model_hash -> distinct key!
    key_1 = (4, 1, "modelA", "cfg1")
    _init_worker(w, {key_a: v0, key_b: v1, key_1: v1})

    # Verify read-only immutability inside worker cache
    import experiments.agy_phase4_process as p4p
    with pytest.raises(ValueError):
        p4p._W_CACHE[key_a]["memories"][0][0] = 123.0

    # Same (head, epoch) with different model_hash does NOT alias!
    ra = _worker_fn({"req_id": "a", "head": 4, "epoch": 0, "model_hash": "modelA", "config_hash": "cfg1", "src": NODE_A, "dst": NODE_B, "k": 3, "qts": 5.0})
    rb = _worker_fn({"req_id": "b", "head": 4, "epoch": 0, "model_hash": "modelB", "config_hash": "cfg1", "src": NODE_A, "dst": NODE_B, "k": 3, "qts": 5.0})
    assert ra["score"] != rb["score"]

    # Worker has stale warm cache (key_a), coordinator active view is key_1 -> MUST reject!
    mem_ok = all(ntok1[nid] == tok for nid, tok in ra["node_tokens"].items())
    nbr_ok = all(btok1[nid] == tok for nid, tok in ra["nbr_tokens"].items())
    assert not (mem_ok and nbr_ok)


def test_anchor_safety_and_full_artifact_containment_under_ci(tmp_path) -> None:
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=tmp_path / "ci_anchor.sqlite", weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4, shard_size=2,
        horizon_h=4, budget_b=262144, top_k=3, continuous_ingestion=True,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    a_before = svc.conn.execute("SELECT anchor_digest FROM meta WHERE id = 1").fetchone()[0]
    svc.append(event_id="e5", timestamp=5.0, source=NODE_X, destination=NODE_Y, features=np.ones(4, dtype=np.float32))
    svc.delete_with_cas("d1", [2])
    a_after = svc.conn.execute("SELECT anchor_digest FROM meta WHERE id = 1").fetchone()[0]
    assert a_before == a_after  # anchor before window NEVER invalidated by appends or deletes!
    audit = svc.audit_deletion_containment()
    assert audit["clean"] and audit["tombstone_count"] == 1
    svc.close()


def test_scaled_fuzz_5000_cases_with_crash_injection(tmp_path) -> None:
    """E1 & E2: 5,000 stratified cases (10 categories x 500) comparing full-state SHA-256 digests."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=53)
    w = dumb_extract_weights(kernel)
    cats = [
        "single_delete", "multi_delete", "receipt_evict_retry", "crash_recover_gc",
        "out_of_window", "invalid_target", "append_only", "append_delete",
        "append_delete_crash_recover", "double_crash",
    ]
    counts = {c: 0 for c in cats}

    for seed in range(5000):
        rng = np.random.default_rng(seed + 20000)
        num_nodes = int(rng.integers(4, 8))
        init_len = int(rng.integers(4, 9))
        raw, ora_raw = [], []
        t = 1.0
        for i in range(1, init_len + 1):
            t += float(rng.uniform(0.1, 1.0))
            u = int(rng.integers(0, num_nodes))
            v = int(rng.integers(0, num_nodes - 1))
            if v >= u:
                v += 1
            f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            raw.append((i, f"e-{i:04d}", t, u, v, f))
            ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": f})

        cat = cats[seed % len(cats)]
        use_ci = cat in ("append_only", "append_delete", "append_delete_crash_recover")
        db = tmp_path / f"f4_{seed}.sqlite"
        svc = ConcurrentErasureService(
            db_path=db, weights=w, model_hash="m", config_hash="c",
            num_nodes=num_nodes, memory_dim=4, shard_size=2,
            horizon_h=20, budget_b=262144, top_k=3, continuous_ingestion=use_ci,
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)
        deleted: set[int] = set()
        head = init_len

        if cat == "single_delete":
            p = int(rng.integers(1, head + 1))
            assert svc.delete(f"sd-{seed}", p).status == "committed"
            deleted.add(p)
        elif cat == "multi_delete":
            ps = sorted(int(x) for x in rng.choice(np.arange(1, head + 1), size=2, replace=False))
            assert svc.delete(f"md-{seed}", ps).status == "committed"
            deleted.update(ps)
        elif cat == "receipt_evict_retry":
            p = int(rng.integers(1, head + 1))
            svc.delete(f"re-{seed}", p)
            deleted.add(p)
            svc.evict_receipt(f"re-{seed}")
            assert svc.delete(f"re2-{seed}", p).status == "already-deleted-different-id"
        elif cat == "crash_recover_gc":
            p = int(rng.integers(1, head + 1))
            svc.delete(f"cg-{seed}", p)
            deleted.add(p)
            svc.close()
            svc = ConcurrentErasureService(db_path=db, weights=w, model_hash="m", config_hash="c", num_nodes=num_nodes, memory_dim=4, shard_size=2, horizon_h=20, budget_b=262144, top_k=3)
            svc.recover()
            svc.gc_unreferenced_blobs()
        elif cat == "out_of_window":
            assert svc.delete(f"ow-{seed}", head + 10).status == "out-of-window"
        elif cat == "invalid_target":
            assert svc.delete(f"inv-{seed}", []).status == "invalid"
        elif cat == "append_only":
            f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            pos = svc.append(event_id=f"ao-{seed}", timestamp=t + 1.0, source=0, destination=1, features=f)
            ora_raw.append({"position": pos, "event_id": f"ao-{seed}", "timestamp": t + 1.0, "source": 0, "destination": 1, "features": f})
            head = pos
        elif cat == "append_delete":
            f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            pos = svc.append(event_id=f"ad-{seed}", timestamp=t + 1.0, source=0, destination=1, features=f)
            ora_raw.append({"position": pos, "event_id": f"ad-{seed}", "timestamp": t + 1.0, "source": 0, "destination": 1, "features": f})
            head = pos
            p = int(rng.integers(1, head))
            assert svc.delete_with_cas(f"add-{seed}", p).status == "committed"
            deleted.add(p)
        elif cat == "append_delete_crash_recover":
            f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            pos = svc.append(event_id=f"adc-{seed}", timestamp=t + 1.0, source=0, destination=1, features=f)
            ora_raw.append({"position": pos, "event_id": f"adc-{seed}", "timestamp": t + 1.0, "source": 0, "destination": 1, "features": f})
            head = pos
            p = int(rng.integers(1, head))
            assert svc.delete_with_cas(f"adcd-{seed}", p).status == "committed"
            deleted.add(p)
            svc.close()
            svc = ConcurrentErasureService(db_path=db, weights=w, model_hash="m", config_hash="c", num_nodes=num_nodes, memory_dim=4, shard_size=2, horizon_h=20, budget_b=262144, top_k=3, continuous_ingestion=True)
            svc.recover()
        elif cat == "double_crash":
            p = int(rng.integers(1, head + 1))
            svc.delete(f"dc-{seed}", p)
            deleted.add(p)
            svc.close()
            svc = ConcurrentErasureService(db_path=db, weights=w, model_hash="m", config_hash="c", num_nodes=num_nodes, memory_dim=4, shard_size=2, horizon_h=20, budget_b=262144, top_k=3)
            svc.recover()
            svc.close()
            svc = ConcurrentErasureService(db_path=db, weights=w, model_hash="m", config_hash="c", num_nodes=num_nodes, memory_dim=4, shard_size=2, horizon_h=20, budget_b=262144, top_k=3)
            svc.recover()

        counts[cat] += 1
        ora = dumb_replay(weights=w, num_nodes=num_nodes, memory_dim=4, raw_events=ora_raw, deleted_positions=deleted, head_position=head, top_k=3)
        assert _view_digest(svc) == canonical_full_state_digest(ora), f"cat={cat} seed={seed} mismatch"
        assert svc.audit_deletion_containment()["clean"]
        svc.close()
        for suf in ("", "-wal", "-shm"):
            pf = tmp_path / f"f4_{seed}.sqlite{suf}"
            if pf.exists():
                pf.unlink()

    assert all(v == 500 for v in counts.values()), counts

"""Part C2: Phase 6 continuous ingestion deterministic tests + 500-case append+delete fuzzing.

ZERO time.sleep anywhere — uses deterministic hooks only!
All correctness assertions compare full-state SHA-256 digests against standalone agy_oracle!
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
from erasure.toy import NODE_A, NODE_B, NODE_C, NODE_D, NODE_X, NODE_Y, ToyKernel, make_kt_demo_stream


def _kt_raw():
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    ora_raw = [
        {"position": e.position, "event_id": e.event_id, "timestamp": e.timestamp, "source": e.source, "destination": e.destination, "features": e.features}
        for e in events
    ]
    return raw, ora_raw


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


def test_append_advances_W_only_and_flag_off_rejects_append(tmp_path) -> None:
    raw, _ = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)

    # Flag off: append rejected (default fixed-head contract unchanged!)
    svc_off = ConcurrentErasureService(
        db_path=tmp_path / "off.sqlite", weights=w, model_hash="m", config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=131072, top_k=3,
    )
    svc_off.initialize_fixed_head(raw, anchor_cut=0)
    with pytest.raises(RuntimeError, match="continuous_ingestion=True"):
        svc_off.append(event_id="e5", timestamp=5.0, source=0, destination=2, features=np.ones(4, dtype=np.float32))
    svc_off.close()

    # Flag on: append advances W (4->5) and leaves epoch e=0 unchanged!
    svc = ConcurrentErasureService(
        db_path=tmp_path / "on.sqlite", weights=w, model_hash="m", config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=131072, top_k=3,
        continuous_ingestion=True,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    pos = svc.append(event_id="e5", timestamp=5.0, source=0, destination=2, features=np.ones(4, dtype=np.float32))
    assert pos == 5
    assert svc._active_view.head_position == 5
    assert svc._active_view.epoch == 0
    svc.close()


def test_append_during_repair_and_cas_catchup_preserve_append(tmp_path) -> None:
    """Inject append at BOTH after_repair_before_catchup AND after_catchup_before_commit (CAS race!)."""
    raw, ora_raw = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    feat5 = np.array([0.4, -0.3, 0.2, 0.9], dtype=np.float32)
    feat6 = np.array([-0.1, 0.8, -0.5, 0.3], dtype=np.float32)

    svc_holder = {}
    fired = {"during": False, "cas": False}

    def hook(name: str, info: dict) -> None:
        s = svc_holder["svc"]
        if name == "after_repair_before_catchup" and not fired["during"]:
            fired["during"] = True
            s.append(event_id="e5-during", timestamp=5.0, source=NODE_X, destination=NODE_Y, features=feat5)
        elif name == "after_catchup_before_commit" and not fired["cas"]:
            fired["cas"] = True
            # Triggers CAS conflict -> delete retries and catches up e6 too!
            s.append(event_id="e6-cas", timestamp=6.0, source=NODE_C, destination=NODE_D, features=feat6)

    svc = ConcurrentErasureService(
        db_path=tmp_path / "cas.sqlite", weights=w, model_hash="m", config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=6, budget_b=262144, top_k=3,
        continuous_ingestion=True, max_retries=4, hook=hook,
    )
    svc_holder["svc"] = svc
    svc.initialize_fixed_head(raw, anchor_cut=0)

    out = svc.delete_with_cas("del-cas-1", [1])
    assert out.status == "committed" and out.epoch == 1 and out.head == 6
    assert svc.cas_conflicts >= 1
    assert svc.catchup_events_applied >= 1

    ora_all = ora_raw + [
        {"position": 5, "event_id": "e5-during", "timestamp": 5.0, "source": NODE_X, "destination": NODE_Y, "features": feat5},
        {"position": 6, "event_id": "e6-cas", "timestamp": 6.0, "source": NODE_C, "destination": NODE_D, "features": feat6},
    ]
    ora = dumb_replay(weights=w, num_nodes=6, memory_dim=4, raw_events=ora_all, deleted_positions={1}, head_position=6, top_k=3)
    assert _view_digest(svc) == canonical_full_state_digest(ora)
    assert svc.audit_deletion_containment()["clean"]
    svc.close()


def test_catchup_backlog_exceeded_restarts_and_preserves_all_appends(tmp_path) -> None:
    raw, ora_raw = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    svc_holder = {}
    injected = {"done": False}
    extra_ora = []

    def hook(name: str, info: dict) -> None:
        if name == "after_repair_before_catchup" and not injected["done"]:
            injected["done"] = True
            s = svc_holder["svc"]
            for j in range(4):
                f = np.full(4, 0.1 * (j + 1), dtype=np.float32)
                pos = s.append(event_id=f"burst-{j}", timestamp=5.0 + j, source=NODE_X, destination=NODE_Y, features=f)
                extra_ora.append({"position": pos, "event_id": f"burst-{j}", "timestamp": 5.0 + j, "source": NODE_X, "destination": NODE_Y, "features": f})

    svc = ConcurrentErasureService(
        db_path=tmp_path / "backlog.sqlite", weights=w, model_hash="m", config_hash="c",
        num_nodes=6, memory_dim=4, shard_size=2, horizon_h=10, budget_b=262144, top_k=3,
        continuous_ingestion=True, max_catchup_events=2, hook=hook,
    )
    svc_holder["svc"] = svc
    svc.initialize_fixed_head(raw, anchor_cut=0)
    out = svc.delete_with_cas("del-burst", [1])
    assert out.status == "committed" and out.head == 8
    assert svc.catchup_restarts >= 1
    ora = dumb_replay(weights=w, num_nodes=6, memory_dim=4, raw_events=ora_raw + extra_ora, deleted_positions={1}, head_position=8, top_k=3)
    assert _view_digest(svc) == canonical_full_state_digest(ora)
    svc.close()


def test_backpressure_admission_cap_never_evicts_pinned_view(tmp_path) -> None:
    raw, _ = _kt_raw()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=tmp_path / "bp.sqlite", weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4, shard_size=2,
        horizon_h=8, budget_b=262144, top_k=3, continuous_ingestion=True,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)
    v0 = svc._pin_active()
    assert v0 is not None
    # Cap slightly above 1 view so retaining v0 + v1 triggers backpressure without evicting v0
    svc.max_pinned_bytes = int(v0.byte_size * 1.5)
    # Advance head while v0 is pinned -> creates a second retained view
    svc.append(event_id="e5", timestamp=5.0, source=NODE_X, destination=NODE_Y, features=np.ones(4, dtype=np.float32))
    # New prediction MUST be rejected with backpressure and score=None (NEVER evicting v0!)
    resp = svc.predict(PredictionRequest("q-bp", "c1", NODE_A, NODE_B, 6.0))
    assert resp.status == "backpressure" and resp.score is None
    assert svc.backpressure_rejections >= 1
    assert v0.refcount == 1  # pinned view intact!
    v0.release_pin()
    svc._prune_unpinned_views()
    svc.close()


def test_continuous_ingestion_500_case_fuzz_full_state_digest(tmp_path) -> None:
    """500 randomized append + delete + crash/recover schedules vs standalone agy_oracle."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=41)
    w = dumb_extract_weights(kernel)

    for seed in range(500):
        rng = np.random.default_rng(seed + 15000)
        num_nodes = int(rng.integers(4, 9))
        init_len = int(rng.integers(4, 8))
        raw = []
        ora_raw = []
        t = 1.0
        for i in range(1, init_len + 1):
            t += float(rng.uniform(0.1, 1.0))
            u = int(rng.integers(0, num_nodes))
            v = int(rng.integers(0, num_nodes - 1))
            if v >= u:
                v += 1
            feat = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            raw.append((i, f"e-{i:04d}", t, u, v, feat))
            ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": feat})

        db = tmp_path / f"ci_fz_{seed}.sqlite"
        svc = ConcurrentErasureService(
            db_path=db, weights=w, model_hash="m", config_hash="c",
            num_nodes=num_nodes, memory_dim=4, shard_size=2,
            horizon_h=20, budget_b=262144, top_k=3, continuous_ingestion=True,
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)
        deleted: set[int] = set()
        head = init_len
        for step in range(4):
            if rng.random() < 0.55:
                t += float(rng.uniform(0.1, 1.0))
                u = int(rng.integers(0, num_nodes))
                v = int(rng.integers(0, num_nodes - 1))
                if v >= u:
                    v += 1
                feat = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
                pos = svc.append(event_id=f"app-{seed}-{step}", timestamp=t, source=u, destination=v, features=feat)
                ora_raw.append({"position": pos, "event_id": f"app-{seed}-{step}", "timestamp": t, "source": u, "destination": v, "features": feat})
                head = pos
            else:
                avail = [p for p in range(1, head + 1) if p not in deleted]
                if avail:
                    p = int(rng.choice(avail))
                    out = svc.delete_with_cas(f"del-{seed}-{step}", p)
                    assert out.status == "committed"
                    deleted.add(p)

        ora = dumb_replay(weights=w, num_nodes=num_nodes, memory_dim=4, raw_events=ora_raw, deleted_positions=deleted, head_position=head, top_k=3)
        assert _view_digest(svc) == canonical_full_state_digest(ora)
        assert svc.audit_deletion_containment()["clean"]
        # Recover fresh and verify again
        svc.close()
        svc2 = ConcurrentErasureService(
            db_path=db, weights=w, model_hash="m", config_hash="c",
            num_nodes=num_nodes, memory_dim=4, shard_size=2,
            horizon_h=20, budget_b=262144, top_k=3, continuous_ingestion=True,
        )
        svc2.recover()
        assert _view_digest(svc2) == canonical_full_state_digest(ora)
        svc2.close()
        for suffix in ("", "-wal", "-shm"):
            pf = tmp_path / f"ci_fz_{seed}.sqlite{suffix}"
            if pf.exists():
                pf.unlink()

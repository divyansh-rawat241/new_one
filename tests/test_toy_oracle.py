"""Randomized oracle parity tests, tie-breaking, validation, and neighbor refill tests."""

from __future__ import annotations

import numpy as np
import pytest

from erasure.events import canonicalize_events, validate_append_event
from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_kt_demo_stream, make_random_stream
from erasure.types import (
    DURABLE_POLICIES,
    Event,
    OutOfOrderEventError,
    Probe,
    SelfLoopEventError,
    ServiceConfig,
)


def test_kt_demo_chain_and_unaffected_shard() -> None:
    events, target, probes = make_kt_demo_stream()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    ora_no_ab = replay_oracle(
        kernel, num_nodes=6, prefix_events=[], post_events=events,
        deleted_ids={target.event_id}, head_position=4, top_k=3, probes=probes,
    )
    ora_full = replay_oracle(
        kernel, num_nodes=6, prefix_events=[], post_events=events,
        deleted_ids=set(), head_position=4, top_k=3, probes=probes,
    )
    # A, B, C, D change; X (4) and Y (5) stay bitwise identical
    for n in (0, 1, 2, 3):
        assert ora_no_ab.memories[n].tobytes() != ora_full.memories[n].tobytes()
    for n in (4, 5):
        assert ora_no_ab.memories[n].tobytes() == ora_full.memories[n].tobytes()


def test_equal_timestamp_tiebreak_and_validation() -> None:
    raw = [
        (5.0, "ev-b", 0, 1, np.array([1, 0, 0, 0], dtype=np.float32)),
        (5.0, "ev-a", 1, 2, np.array([0, 1, 0, 0], dtype=np.float32)),
        (5.0, "ev-self", 2, 2, np.array([0, 0, 1, 0], dtype=np.float32)),
        (2.0, "ev-0", 0, 2, np.array([0, 0, 0, 1], dtype=np.float32)),
    ]
    prep = canonicalize_events(raw, reject_self_loops=True)
    assert prep.excluded_self_loops == 1
    assert [e.event_id for e in prep.events] == ["ev-0", "ev-a", "ev-b"]

    with pytest.raises(SelfLoopEventError):
        validate_append_event(
            Event(1, "s", 1.0, 2, 2, np.zeros(4, dtype=np.float32)),
            None,
            None,
        )
    with pytest.raises(OutOfOrderEventError):
        validate_append_event(
            Event(2, "ev-z", 4.0, 0, 1, np.zeros(4, dtype=np.float32)),
            5.0,
            "ev-a",
        )
    with pytest.raises(OutOfOrderEventError):
        validate_append_event(
            Event(2, "ev-a", 5.0, 0, 1, np.zeros(4, dtype=np.float32)),
            5.0,
            "ev-b",
        )


def test_neighbor_refill_changes_score_and_backfills_prefix(tmp_path) -> None:
    """Deleting a top-k post-deploy event reveals an older pre-deployment neighbor and shifts score."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=19)
    prefix = [
        Event(0, "pre-0", 1.0, 0, 3, np.array([2.0, -2.0, 2.0, -2.0], dtype=np.float32), is_post_deploy=False),
    ]
    post = [
        Event(1, "ev-1", 2.0, 0, 1, np.array([-2.0, 2.0, -2.0, 2.0], dtype=np.float32)),
        Event(2, "ev-2", 3.0, 0, 2, np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32)),
    ]
    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy="sparse_selective",
        num_nodes=4,
        memory_dim=4,
        feature_dim=4,
        horizon_h=10,
        budget_b=65536,
        shard_size=2,
        checkpoint_interval=1,
        top_k=2,
    )
    db = tmp_path / "refill.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=prefix)
    for ev in post:
        svc.append(
            event_id=ev.event_id,
            timestamp=ev.timestamp,
            source=ev.source,
            destination=ev.destination,
            features=ev.features,
        )
    # Before deletion, node 0's top-2 neighbors are [ev-2 (node 2), ev-1 (node 1)]
    before_nbrs = [e.neighbor_id for e in svc.store.recent_neighbors(0, 2, 2)]
    assert before_nbrs == [2, 1]
    score_before = svc.predict(0, 3, 5.0)

    svc.delete("req-refill", "ev-1")
    after_nbrs = [e.neighbor_id for e in svc.store.recent_neighbors(0, 2, 2)]
    # pre-0 (node 3) is refilled into top-2!
    assert after_nbrs == [2, 3]
    score_after = svc.predict(0, 3, 5.0)
    assert score_before != score_after

    ora = replay_oracle(
        kernel, num_nodes=4, prefix_events=prefix, post_events=post,
        deleted_ids={"ev-1"}, head_position=2, top_k=2,
        probes=[Probe(0, 3, 5.0)],
    )
    cmp = compare_states(svc.snapshot_state([Probe(0, 3, 5.0)]), ora)
    assert cmp.exact_match, cmp.details
    svc.close()


@pytest.mark.parametrize("policy", DURABLE_POLICIES)
def test_randomized_traces_match_oracle_bitwise(tmp_path, policy: str) -> None:
    """50 randomized traces per policy (200 total) including ties, repeats, and multi-deletes."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=3)
    for seed in range(50):
        rng = np.random.default_rng(seed + 1000)
        num_nodes = int(rng.integers(5, 14))
        num_events = int(rng.integers(10, 32))
        events = make_random_stream(
            num_nodes=num_nodes, num_events=num_events, feature_dim=4, seed=seed, allow_ties=True
        )
        cfg = ServiceConfig(
            model_id=kernel.model_id,
            policy=policy,
            num_nodes=num_nodes,
            memory_dim=4,
            feature_dim=4,
            horizon_h=num_events,
            budget_b=262144,
            shard_size=int(rng.integers(1, 5)),
            checkpoint_interval=int(rng.integers(2, 8)),
            anchor_rollover_chunk=num_events + 10,
            top_k=3,
        )
        db = tmp_path / f"{policy}_s{seed}.sqlite"
        svc, _ = ErasureService.create_or_open(db, kernel, cfg)
        for ev in events:
            svc.append(
                event_id=ev.event_id,
                timestamp=ev.timestamp,
                source=ev.source,
                destination=ev.destination,
                features=ev.features,
            )

        # Delete 1 to 3 targets cumulatively (including single and batched all-or-nothing)
        k_del = int(rng.integers(1, min(4, num_events)))
        chosen = [events[int(i)].event_id for i in rng.choice(num_events, size=k_del, replace=False)]
        deleted_so_far: set[str] = set()
        if seed % 4 == 0 and len(chosen) >= 2:
            # Batch delete first two atomically
            svc.delete(f"req-batch-{seed}", chosen[:2])
            deleted_so_far.update(chosen[:2])
            rem = chosen[2:]
        else:
            rem = chosen
        for idx, eid in enumerate(rem):
            svc.delete(f"req-{seed}-{idx}", eid)
            deleted_so_far.add(eid)

        probes = [Probe(0, 1, 200.0), Probe(num_nodes - 2, num_nodes - 1, 200.0)]
        ora = replay_oracle(
            kernel,
            num_nodes=num_nodes,
            prefix_events=[],
            post_events=events,
            deleted_ids=deleted_so_far,
            head_position=num_events,
            top_k=3,
            probes=probes,
        )
        cmp_live = compare_states(svc.snapshot_state(probes), ora)
        assert cmp_live.exact_match, f"{policy} seed={seed} live: {cmp_live.details}"
        svc.close()

        # Reopen fresh & check recovered state too
        rsvc, _ = ErasureService.create_or_open(db, kernel, cfg)
        cmp_rec = compare_states(rsvc.snapshot_state(probes), ora)
        assert cmp_rec.exact_match, f"{policy} seed={seed} recovered: {cmp_rec.details}"
        rsvc.close()

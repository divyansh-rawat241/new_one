"""Tests for idempotency, conflicts, horizon boundaries, anchor rollover, and work-limit fallback."""

from __future__ import annotations

import pytest

from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_random_stream
from erasure.types import Event, Probe, RequestConflictError, ServiceConfig


def test_idempotency_conflict_and_already_deleted(tmp_path) -> None:
    kernel = ToyKernel()
    events = make_random_stream(num_nodes=6, num_events=8, seed=12)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=6, memory_dim=4, feature_dim=4, horizon_h=8, budget_b=65536,
    )
    db = tmp_path / "idem.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)

    r1 = svc.delete("req-1", events[2].event_id)
    assert r1.receipt.status == "deleted"
    assert not r1.replayed_receipt

    # Repeating identical request_id + target returns saved receipt idempotently
    r2 = svc.delete("req-1", events[2].event_id)
    assert r2.replayed_receipt
    assert r2.receipt.to_dict() == r1.receipt.to_dict()

    # Reusing request_id with DIFFERENT target raises RequestConflictError
    with pytest.raises(RequestConflictError):
        svc.delete("req-1", events[3].event_id)

    # Deleting already-removed event with a NEW request_id returns already_deleted (from retained receipt)
    r3 = svc.delete("req-2", events[2].event_id)
    assert r3.receipt.status == "already_deleted"
    svc.close()


def test_horizon_boundaries_and_pre_deployment_rejection(tmp_path) -> None:
    kernel = ToyKernel()
    prefix = [
        Event(0, "pre-0", 0.5, 0, 1, make_random_stream(6, 1)[0].features, is_post_deploy=False),
    ]
    post = make_random_stream(num_nodes=6, num_events=10, seed=15, start_time=2.0)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="periodic_replay",
        num_nodes=6, memory_dim=4, feature_dim=4, horizon_h=4, budget_b=65536,
        anchor_rollover_chunk=2, checkpoint_interval=3,
    )
    db = tmp_path / "horizon.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=prefix)
    for ev in post:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)

    # W=10, H=4 -> eligible positions are {7, 8, 9, 10}
    assert svc.delete("r-pre", "pre-0").receipt.status == "out_of_window"
    assert svc.delete("r-6", post[5].event_id).receipt.status == "out_of_window"  # pos 6
    assert svc.delete("r-7", post[6].event_id).receipt.status == "deleted"        # pos 7
    assert svc.delete("r-10", post[9].event_id).receipt.status == "deleted"       # pos 10

    # Anchor must have rolled forward safely while staying <= W - H = 6
    assert 0 < svc.anchor_cut <= 6

    ora = replay_oracle(
        kernel, num_nodes=6, prefix_events=prefix, post_events=post,
        deleted_ids={post[6].event_id, post[9].event_id}, head_position=10, top_k=5,
        probes=[Probe(0, 1, 50.0)],
    )
    cmp = compare_states(svc.snapshot_state([Probe(0, 1, 50.0)]), ora)
    assert cmp.exact_match, cmp.details
    svc.close()


def test_work_limit_fallback_preserves_exactness(tmp_path) -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = make_random_stream(num_nodes=10, num_events=25, feature_dim=4, seed=99)
    for policy in ("sparse_selective", "dense_journal"):
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy=policy,
            num_nodes=10, memory_dim=4, feature_dim=4,
            horizon_h=25, budget_b=262144, shard_size=2,
            checkpoint_interval=5, work_limit=3,  # intentionally tiny to force fallback
        )
        db = tmp_path / f"wl_{policy}.sqlite"
        svc, _ = ErasureService.create_or_open(db, kernel, cfg)
        for ev in events:
            svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        res = svc.delete("del-wl", events[2].event_id)
        assert res.receipt.fallback_reason == "work_limit"
        assert res.metrics.work_limit_exceeded is True
        assert res.metrics.events_scanned > 0
        ora = replay_oracle(
            kernel, num_nodes=10, prefix_events=[], post_events=events,
            deleted_ids={events[2].event_id}, head_position=25, top_k=5,
        )
        cmp = compare_states(svc.snapshot_state(), ora)
        assert cmp.exact_match, cmp.details
        svc.close()


def test_expired_receipt_returns_expired_status(tmp_path) -> None:
    kernel = ToyKernel()
    events = make_random_stream(num_nodes=6, num_events=6, seed=8)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="periodic_replay",
        num_nodes=6, memory_dim=4, feature_dim=4, horizon_h=6, budget_b=65536,
        retry_ttl_epochs=1,
    )
    db = tmp_path / "expire.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("req-old", events[0].event_id)  # epoch 1, expires_at = 2
    svc.delete("req-b", events[1].event_id)    # epoch 2
    svc.delete("req-c", events[2].event_id)    # epoch 3 (now req-old is expired & pruned!)
    retry = svc.delete("req-old", events[0].event_id)
    assert retry.receipt.status in ("expired", "not_found")
    svc.close()

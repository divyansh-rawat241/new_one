"""Tests for SQLite durability pragmas, shard deduplication, budget enforcement, and fallbacks."""

from __future__ import annotations

import pytest

from erasure.checkpoints import estimate_full_snapshot_bytes
from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_random_stream
from erasure.types import BudgetInfeasibleError, IncompatibleModelError, Probe, ServiceConfig


def test_sqlite_wal_and_synchronous_full(tmp_path) -> None:
    kernel = ToyKernel()
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=6, memory_dim=4, feature_dim=4, horizon_h=10, budget_b=65536,
    )
    db = tmp_path / "pragmas.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    assert svc.store.journal_mode == "wal"
    assert svc.store.synchronous_level == 2  # FULL
    fk = svc.store.conn.execute("PRAGMA foreign_keys;").fetchone()
    assert int(fk[0]) == 1
    svc.close()


def test_budget_infeasible_rejected(tmp_path) -> None:
    kernel = ToyKernel()
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=8, memory_dim=4, feature_dim=4, horizon_h=10, budget_b=100,
    )
    with pytest.raises(BudgetInfeasibleError):
        ErasureService.create_or_open(tmp_path / "tiny.sqlite", kernel, cfg)


def test_shared_fragment_counted_once_and_clean_shards_reused(tmp_path) -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=5)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=12, memory_dim=4, feature_dim=4, horizon_h=20, budget_b=131072,
        shard_size=2, checkpoint_interval=10,
    )
    db = tmp_path / "dedup.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    # Initial anchor and head reference the exact same 6 fragments -> unique_fragments == 6 (not 12!)
    b0 = svc.budget_breakdown()
    assert b0.num_manifests == 2
    assert b0.num_unique_fragments == 6

    # Append one event touching only nodes 0 and 1 (shard 0); shards 1..5 stay clean and reused
    svc.append(event_id="e1", timestamp=1.0, source=0, destination=1, features=make_random_stream(12, 1)[0].features)
    b1 = svc.budget_breakdown()
    assert b1.num_unique_fragments == 7  # 6 anchor shards + 1 new dirty shard

    res = svc.delete("del-e1", "e1")
    # 5 clean shards reused directly + shard 0 reverts to anchor bytes & content-hash deduplicates!
    assert res.metrics.fragments_reused == 6
    assert svc.budget_breakdown().num_unique_fragments == 6
    svc.close()


def test_tight_budget_drops_head_snapshot_and_replays_on_restart(tmp_path) -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=9)
    num_nodes = 8
    frag_b, man_b, snap_b = estimate_full_snapshot_bytes(num_nodes, 4, shard_size=4)
    # Enough for 1 anchor + service_state + receipt, NOT enough for 2 full snapshots
    tight_b = snap_b + 380
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=num_nodes, memory_dim=4, feature_dim=4,
        horizon_h=12, budget_b=tight_b, shard_size=4, checkpoint_interval=3,
        anchor_rollover_chunk=50, top_k=3,
    )
    events = make_random_stream(num_nodes=num_nodes, num_events=10, feature_dim=4, seed=21)
    db = tmp_path / "tight.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    res = svc.delete("del-tight", events[4].event_id)
    assert res.budget.within_budget
    assert not res.metrics.repaired_head_persisted
    assert res.receipt.fallback_reason is not None
    svc.close()

    rsvc, rec = ErasureService.create_or_open(db, kernel, cfg)
    assert rec.used_replay_fallback is True
    ora = replay_oracle(
        kernel, num_nodes=num_nodes, prefix_events=[], post_events=events,
        deleted_ids={events[4].event_id}, head_position=len(events), top_k=3,
        probes=[Probe(0, 1, 50.0)],
    )
    cmp = compare_states(rsvc.snapshot_state([Probe(0, 1, 50.0)]), ora)
    assert cmp.exact_match, cmp.details
    rsvc.close()


def test_missing_optional_fragment_recovers_from_anchor(tmp_path) -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=13)
    events = make_random_stream(num_nodes=8, num_events=12, feature_dim=4, seed=31)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=8, memory_dim=4, feature_dim=4,
        horizon_h=12, budget_b=131072, shard_size=2, checkpoint_interval=4,
    )
    db = tmp_path / "missing_frag.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("d1", events[5].event_id)
    # Delete head manifest to simulate missing optional snapshot while anchor stays intact
    hm_id = svc.store.get_service_state().head_manifest_id
    assert hm_id is not None
    svc.store.delete_manifest_for_test(hm_id)
    svc.close()

    rsvc, rec = ErasureService.create_or_open(db, kernel, cfg)
    assert rec.used_replay_fallback is True
    ora = replay_oracle(
        kernel, num_nodes=8, prefix_events=[], post_events=events,
        deleted_ids={events[5].event_id}, head_position=len(events), top_k=5,
        probes=[Probe(0, 1, 50.0)],
    )
    cmp = compare_states(rsvc.snapshot_state([Probe(0, 1, 50.0)]), ora)
    assert cmp.exact_match, cmp.details
    rsvc.close()


def test_journal_eviction_falls_back_to_replay_exact(tmp_path) -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=17)
    num_nodes = 8
    _, _, snap_b = estimate_full_snapshot_bytes(num_nodes, 4, shard_size=4)
    # Enough for anchor + head + a couple of journal entries, NOT the whole stream
    budget = snap_b * 2 + 800
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="dense_journal",
        num_nodes=num_nodes, memory_dim=4, feature_dim=4,
        horizon_h=20, budget_b=budget, shard_size=4, checkpoint_interval=20,
        anchor_rollover_chunk=50,
    )
    events = make_random_stream(num_nodes=num_nodes, num_events=16, feature_dim=4, seed=41)
    db = tmp_path / "journal_evict.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    res = svc.delete("del-old-j", events[0].event_id)
    assert res.budget.within_budget
    assert res.receipt.fallback_reason in ("journal_evicted", "budget_replay_on_restart")
    ora = replay_oracle(
        kernel, num_nodes=num_nodes, prefix_events=[], post_events=events,
        deleted_ids={events[0].event_id}, head_position=len(events), top_k=5,
    )
    cmp = compare_states(svc.snapshot_state(), ora)
    assert cmp.exact_match, cmp.details
    svc.close()


def test_incompatible_model_rejected_on_restart(tmp_path) -> None:
    k1 = ToyKernel(seed=1)
    k2 = ToyKernel(seed=2)
    db = tmp_path / "compat.sqlite"
    cfg1 = ServiceConfig(
        model_id=k1.model_id, policy="periodic_replay",
        num_nodes=6, memory_dim=4, feature_dim=4, horizon_h=10, budget_b=65536,
    )
    svc, _ = ErasureService.create_or_open(db, k1, cfg1)
    svc.close()
    cfg2 = ServiceConfig(
        model_id=k2.model_id, policy="periodic_replay",
        num_nodes=6, memory_dim=4, feature_dim=4, horizon_h=10, budget_b=65536,
    )
    with pytest.raises(IncompatibleModelError):
        ErasureService.create_or_open(db, k2, cfg2)


def test_value_aware_checkpoint_eviction_exact_and_within_budget(tmp_path) -> None:
    """Verify sparse_selective_value evicts lowest work-per-byte checkpoints and stays exact."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=23)
    num_nodes = 12
    _, _, snap_b = estimate_full_snapshot_bytes(num_nodes, 4, shard_size=4)
    budget = int(snap_b * 3.8)
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective_value",
        num_nodes=num_nodes, memory_dim=4, feature_dim=4,
        horizon_h=30, budget_b=budget, shard_size=4, checkpoint_interval=4,
        anchor_rollover_chunk=50, top_k=3,
    )
    events = make_random_stream(num_nodes=num_nodes, num_events=28, feature_dim=4, seed=55)
    db = tmp_path / "value_evict.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(
            event_id=ev.event_id,
            timestamp=ev.timestamp,
            source=ev.source,
            destination=ev.destination,
            features=ev.features,
        )
    assert svc.budget_breakdown().within_budget
    res = svc.delete("del-val-1", events[10].event_id)
    assert res.budget.within_budget
    ora = replay_oracle(
        kernel, num_nodes=num_nodes, prefix_events=[], post_events=events,
        deleted_ids={events[10].event_id}, head_position=len(events), top_k=3,
        probes=[Probe(0, 1, 100.0)],
    )
    cmp = compare_states(svc.snapshot_state([Probe(0, 1, 100.0)]), ora)
    assert cmp.exact_match, cmp.details
    svc.close()

    rsvc, _ = ErasureService.create_or_open(db, kernel, cfg)
    cmp_rec = compare_states(rsvc.snapshot_state([Probe(0, 1, 100.0)]), ora)
    assert cmp_rec.exact_match, cmp_rec.details
    rsvc.close()

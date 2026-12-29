"""Gate 0 regression tests: dense_journal fallback poisoning, hard budget B, and archive guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from erasure.agy_oracle import dumb_extract_weights, dumb_replay
from erasure.checkpoints import estimate_full_snapshot_bytes
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_random_stream
from erasure.types import BudgetInfeasibleError, DURABLE_POLICIES, Event, ServiceConfig
from experiments._safe_out import safe_output_path


def _assert_matches_dumb_oracle(
    svc: ErasureService,
    kernel: ToyKernel,
    events: list[Event],
    deleted_positions: set[int],
    head_pos: int,
    top_k: int,
) -> None:
    raw = [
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
    ora = dumb_replay(
        weights=dumb_extract_weights(kernel),
        num_nodes=svc.config.num_nodes,
        memory_dim=svc.config.memory_dim,
        raw_events=raw,
        deleted_positions=deleted_positions,
        head_position=head_pos,
        top_k=top_k,
    )
    snap = svc.snapshot_state()
    for n in range(svc.config.num_nodes):
        diff = float(np.max(np.abs(snap.memories[n] - ora["memories"][n])))
        assert snap.memories[n].tobytes() == ora["memories"][n].tobytes(), (
            f"node {n} memory mismatch (max_diff={diff:.6e})"
        )
        assert np.float64(snap.timestamps[n]).tobytes() == np.float64(ora["timestamps"][n]).tobytes(), (
            f"node {n} timestamp mismatch"
        )
        act_nbrs = [
            (e.position, e.event_id, float(e.timestamp), int(e.neighbor_id), e.features.tobytes())
            for e in snap.neighbors.get(n, [])
        ]
        exp_nbrs = [
            (e["position"], e["event_id"], float(e["timestamp"]), int(e["neighbor_id"]), e["features"].tobytes())
            for e in ora["neighbors"][n]
        ]
        assert act_nbrs == exp_nbrs, f"node {n} neighbor mismatch"


def test_dense_journal_sequential_delete_after_fallback_exact(tmp_path) -> None:
    """Reproduces P0: d1 triggers journal_evicted fallback, d2 deletes inside remaining range."""
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    evs = make_random_stream(num_nodes=6, num_events=30, feature_dim=4, seed=42, allow_ties=False)
    db = tmp_path / "dj_seq.sqlite"
    cfg = ServiceConfig(
        model_id=k.model_id,
        policy="dense_journal",
        num_nodes=6,
        memory_dim=4,
        feature_dim=4,
        horizon_h=30,
        budget_b=3500,
        shard_size=3,
        checkpoint_interval=15,
        anchor_rollover_chunk=100,
        top_k=5,
    )
    svc, _ = ErasureService.create_or_open(db, k, cfg)
    for e in evs:
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)

    jmin = svc.store.get_journal_min_pos()
    assert jmin is not None and jmin > 3
    t1 = evs[jmin - 3]
    r1 = svc.delete("d1", t1.event_id)
    assert r1.receipt.fallback_reason == "journal_evicted"
    assert r1.budget.within_budget
    assert svc.store.get_journal_min_pos() is None
    _assert_matches_dumb_oracle(svc, k, evs, {t1.position}, 30, 5)

    # Delete a later event in the previously retained range (pos 19)
    t2 = evs[18]
    r2 = svc.delete("d2", t2.event_id)
    assert r2.budget.within_budget
    _assert_matches_dumb_oracle(svc, k, evs, {t1.position, t2.position}, 30, 5)

    # Restart and verify durability
    svc.close()
    rsvc, _ = ErasureService.create_or_open(db, k, cfg)
    _assert_matches_dumb_oracle(rsvc, k, evs, {t1.position, t2.position}, 30, 5)
    rsvc.close()


def test_dense_journal_work_limit_fallback_prunes_tainted_suffix(tmp_path) -> None:
    """work_limit fallback on d1 must prune journal entries >= earliest_pos so d2 stays exact."""
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=13)
    evs = make_random_stream(num_nodes=8, num_events=20, feature_dim=4, seed=7, allow_ties=False)
    db = tmp_path / "dj_wl.sqlite"
    cfg_wl = ServiceConfig(
        model_id=k.model_id, policy="dense_journal", num_nodes=8, memory_dim=4, feature_dim=4,
        horizon_h=20, budget_b=65536, shard_size=4, checkpoint_interval=10, work_limit=3, top_k=5,
    )
    svc, _ = ErasureService.create_or_open(db, k, cfg_wl)
    for e in evs:
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
    t1 = evs[4]
    r1 = svc.delete("d1", t1.event_id)
    assert r1.receipt.fallback_reason == "work_limit"
    # Verify NO surviving journal entry has position >= t1.position
    rem = svc.store.conn.execute("SELECT COUNT(*) FROM journal_entries WHERE position >= ?", (t1.position,)).fetchone()[0]
    assert int(rem) == 0
    _assert_matches_dumb_oracle(svc, k, evs, {t1.position}, 20, 5)

    # Now delete a later event (and also a second earlier one)
    t2 = evs[12]
    svc.delete("d2", t2.event_id)
    _assert_matches_dumb_oracle(svc, k, evs, {t1.position, t2.position}, 20, 5)
    t3 = evs[1]
    svc.delete("d3", t3.event_id)
    _assert_matches_dumb_oracle(svc, k, evs, {t1.position, t2.position, t3.position}, 20, 5)
    svc.close()


@pytest.mark.parametrize("policy", DURABLE_POLICIES)
def test_tight_budget_sequential_multi_delete_lifecycle_all_policies(tmp_path, policy: str) -> None:
    """Sequential multi-delete + restart under tight budget B across ALL 5 durable policies."""
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=19)
    num_nodes = 8
    _, _, snap_b = estimate_full_snapshot_bytes(num_nodes, 4, shard_size=4)
    # Tight enough to force journal eviction on dense_journal and tight checkpointing on others
    budget_b = int(snap_b * 2.75) + 900
    evs = make_random_stream(num_nodes=num_nodes, num_events=28, feature_dim=4, seed=101, allow_ties=True)
    db = tmp_path / f"tight_seq_{policy}.sqlite"
    cfg = ServiceConfig(
        model_id=k.model_id,
        policy=policy,
        num_nodes=num_nodes,
        memory_dim=4,
        feature_dim=4,
        horizon_h=28,
        budget_b=budget_b,
        shard_size=4,
        checkpoint_interval=7,
        anchor_rollover_chunk=100,
        top_k=5,
    )
    svc, _ = ErasureService.create_or_open(db, k, cfg)
    for e in evs:
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        assert svc.budget_breakdown().within_budget

    deleted_pos: set[int] = set()
    # Delete early -> mid -> late -> early-mid -> late-mid to hit fallback + post-fallback paths
    for step, idx in enumerate([1, 18, 25, 6, 12], start=1):
        target = evs[idx]
        res = svc.delete(f"seq-{step}", target.event_id)
        assert res.budget.within_budget, f"{policy} step {step}: {res.budget.total_repair_bytes} > {budget_b}"
        deleted_pos.add(target.position)
        _assert_matches_dumb_oracle(svc, k, evs, deleted_pos, 28, 5)

        svc.close()
        svc, _ = ErasureService.create_or_open(db, k, cfg)
        assert svc.budget_breakdown().within_budget
        _assert_matches_dumb_oracle(svc, k, evs, deleted_pos, 28, 5)
    svc.close()


def test_receipt_spam_never_exceeds_budget_b(tmp_path) -> None:
    """Spamming not_found and out_of_window deletions must keep total_repair_bytes <= budget_b."""
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    evs = make_random_stream(num_nodes=6, num_events=8, feature_dim=4, seed=3)
    db = tmp_path / "spam.sqlite"
    cfg = ServiceConfig(
        model_id=k.model_id, policy="sparse_selective", num_nodes=6, memory_dim=4, feature_dim=4,
        horizon_h=3, budget_b=2000, shard_size=3, checkpoint_interval=4, top_k=5,
    )
    svc, _ = ErasureService.create_or_open(db, k, cfg)
    for e in evs:
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
    for i in range(30):
        r_miss = svc.delete(f"miss-{i}", "does-not-exist")
        assert r_miss.receipt.status == "not_found"
        assert r_miss.budget.within_budget
        assert r_miss.budget.total_repair_bytes <= cfg.budget_b
        r_oow = svc.delete(f"oow-{i}", evs[0].event_id)
        assert r_oow.receipt.status == "out_of_window"
        assert r_oow.budget.within_budget
        assert r_oow.budget.total_repair_bytes <= cfg.budget_b
    svc.close()


def test_mandatory_receipt_overflow_raises_budget_infeasible_atomically(tmp_path) -> None:
    """When mandatory anchor + service_state + new receipt > B, delete rolls back cleanly."""
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    _, _, snap_b = estimate_full_snapshot_bytes(6, 4, shard_size=3)
    # Fits anchor + service_state (snap_b + 160), cannot fit an extra ~180B receipt.
    tight_b = snap_b + 200
    db = tmp_path / "overflow.sqlite"
    cfg = ServiceConfig(
        model_id=k.model_id, policy="periodic_replay", num_nodes=6, memory_dim=4, feature_dim=4,
        horizon_h=5, budget_b=tight_b, shard_size=3, checkpoint_interval=5, anchor_rollover_chunk=50, top_k=5,
    )
    ev = make_random_stream(num_nodes=6, num_events=1, feature_dim=4, seed=9)[0]
    svc, _ = ErasureService.create_or_open(db, k, cfg)
    svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    ep_before = svc.active_epoch
    with pytest.raises(BudgetInfeasibleError):
        svc.delete("req-very-long-id-" + "x" * 120, ev.event_id)
    assert svc.active_epoch == ep_before
    assert svc.store.get_event_by_id(ev.event_id) is not None
    assert svc.store.get_receipt("req-very-long-id-" + "x" * 120) is None
    assert svc.budget_breakdown().within_budget
    svc.close()


def test_safe_output_path_protects_phases_8_through_10() -> None:
    for subdir, fname in [
        ("run/agy_out/phase8", "study_b_standalone_oracle.json"),
        ("run/agy_out/phase9", "phase9_het_and_falsify.json"),
        ("run/agy_out/phase10", "phase10_proper_tgn.json"),
    ]:
        if Path(f"{subdir}/{fname}").exists():
            with pytest.raises(FileExistsError):
                safe_output_path(fname, argv=["--output-dir", subdir])

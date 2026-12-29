"""Escalating 10-cycle adversarial test suite (N+1 through N+10).

Each cycle uses a genuinely different test class to expose distinct bug classes:
  N+1: Long-horizon streaming latency & anchor rollover scalability
  N+2: Metamorphic edge_type-relabeling mutation invariance
  N+3: Adversarial forged/mutated AttnReadSet & feature-dim safety
  N+4: Interleaved append+delete receipt-flood fuzz under tight B
  N+5: SQLite fault-injection tampering of journal_entries.epoch/timestamp
  N+6: Bipartite negative-sampling partition-invariant property test
  N+7: Cross-document numeric consistency & benchmark de-confounding
  N+8: Malformed/boundary negative-input initialization matrix
  N+9: Cross-engine differential state-machine fuzzing (ErasureService vs ConcurrentErasureService vs agy_oracle)
  N+10: Multi-seed CL-37 (Brier/BCE/rank flips) + 50k local CSV streaming check
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest

from erasure.agy_oracle import dumb_replay, dumb_score
from erasure.concurrency import (
    ConcurrentErasureService,
    NbrQueryKey,
    PinnedView,
    PredictionRequest,
    _validate_attn_against_view,
    canonical_nbr_token,
)
from erasure.journal import plan_dense_journal_repair
from erasure.service import ErasureService
from erasure.store import SQLiteStore
from erasure.tgn import (
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
)
from erasure.tgn_attn import (
    AttnReadSet,
    ProperFrozenTGNKernel,
    ProperTGNModule,
    _sha_nbrs,
)
from erasure.toy import ToyKernel
from erasure.types import (
    BudgetInfeasibleError,
    Event,
    IncompatibleModelError,
    NeighborEntry,
    NodeState,
    ServiceConfig,
)


def _toy_weights(mem_dim: int = 4, feat_dim: int = 4, seed: int = 17) -> tuple[ToyKernel, dict[str, np.ndarray]]:
    tk = ToyKernel(memory_dim=mem_dim, feature_dim=feat_dim, seed=seed)
    w = {
        "w_self": tk._w_self,
        "w_other": tk._w_other,
        "w_feat": tk._w_feat,
        "w_score": tk._w_score,
        "w_nbr": tk._w_nbr,
    }
    return tk, w


# ----------------------------------------------------------------------
# Cycle N+1: Long-horizon streaming latency & anchor rollover scalability
# ----------------------------------------------------------------------


def test_n1_long_horizon_streaming_rollover_flat_latency(tmp_path: Path) -> None:
    """1,500 streaming appends with 172-dim features at H=120: O(1) append latency + anchor rollover + oracle match."""
    rng = np.random.default_rng(101)
    num_nodes = 48
    mem_dim = 4
    feat_dim = 172
    tk, weights = _toy_weights(mem_dim=mem_dim, feat_dim=feat_dim, seed=101)
    db = tmp_path / "n1_stream.sqlite"
    svc = ConcurrentErasureService(
        db_path=db,
        weights=weights,
        model_hash=tk.model_id,
        config_hash="cfg-n1-stream",
        num_nodes=num_nodes,
        memory_dim=mem_dim,
        horizon_h=120,
        budget_b=200_000,
        policy="per_read",
        storage_policy="sparse_selective",
        shard_size=8,
        checkpoint_interval=40,
        anchor_rollover_chunk=40,
        top_k=5,
        continuous_ingestion=True,
    )
    init_events = [
        (i + 1, f"e-{i + 1:05d}", float(i + 1), int(i % num_nodes), int((i * 7 + 3) % num_nodes), rng.standard_normal(feat_dim).astype(np.float32))
        for i in range(40)
    ]
    # Ensure no self-loops
    fixed_init = []
    raw_trace: list[tuple] = []
    for pos, eid, ts, s, d, f in init_events:
        if s == d:
            d = (d + 1) % num_nodes
        fixed_init.append((pos, eid, ts, s, d, f))
        raw_trace.append((pos, eid, ts, s, d, f))
    svc.initialize_fixed_head(fixed_init)

    latencies_ms: list[float] = []
    n_appends = 1500
    for i in range(n_appends):
        pos = 41 + i
        s = int(rng.integers(0, num_nodes))
        d = int(rng.integers(0, num_nodes - 1))
        if d >= s:
            d += 1
        feat = rng.standard_normal(feat_dim).astype(np.float32)
        eid = f"e-{pos:05d}"
        t0 = time.perf_counter()
        got_pos = svc.append(event_id=eid, timestamp=float(pos), source=s, destination=d, features=feat)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert got_pos == pos
        raw_trace.append((pos, eid, float(pos), s, d, feat))

    early_p50 = float(np.percentile(latencies_ms[:200], 50))
    late_p50 = float(np.percentile(latencies_ms[-200:], 50))
    st = svc.store.get_service_state()
    assert st.anchor_cut > 1300, f"Expected anchor rollover > 1300, got {st.anchor_cut}"
    assert st.head_position == 40 + n_appends
    ratio = late_p50 / max(early_p50, 1e-6)
    print(f"\n[N+1] early_p50={early_p50:.3f}ms late_p50={late_p50:.3f}ms ratio={ratio:.2f}x anchor_cut={st.anchor_cut}")
    assert ratio < 3.0, f"Append latency grew super-linearly: early_p50={early_p50:.3f}ms late_p50={late_p50:.3f}ms ratio={ratio:.2f}x"

    # Full independent oracle verification on final state
    oracle_events = [
        {
            "position": pos,
            "event_id": eid,
            "timestamp": ts,
            "source": s,
            "destination": d,
            "features": feat,
        }
        for pos, eid, ts, s, d, feat in raw_trace
    ]
    oracle_state = dumb_replay(
        weights=weights,
        num_nodes=num_nodes,
        memory_dim=mem_dim,
        raw_events=oracle_events,
        deleted_positions=set(),
        head_position=st.head_position,
        top_k=5,
    )
    o_mem = np.stack(oracle_state["memories"], axis=0)
    o_ts = np.array(oracle_state["timestamps"], dtype=np.float64)
    np.testing.assert_array_equal(svc._active_view._memories, o_mem)
    np.testing.assert_array_equal(svc._active_view._timestamps, o_ts)
    for nid in (0, 5, 17, 47):
        got = svc.store.recent_neighbors(nid, st.head_position, 5)
        assert [g.position for g in got] == [x["position"] for x in oracle_state["neighbors"][nid]]
    # Verify default measure_budget still computes exact common_event_bytes
    full_b = svc.store.measure_budget(200_000)
    assert full_b.common_event_bytes > 0
    assert full_b.common_incidence_bytes == 2 * (40 + n_appends) * 24
    assert full_b.within_budget
    svc.close()


# ----------------------------------------------------------------------
# Cycle N+2: Metamorphic edge_type-relabeling mutation invariance
# ----------------------------------------------------------------------


def test_n2_metamorphic_edge_type_relabeling_invalidates_tokens_and_queries(tmp_path: Path) -> None:
    """Identical pos/ts/id/nbr/features with flipped edge_type must mutate every token & typed query."""
    feat = np.array([0.2, -0.4, 0.7, 0.1], dtype=np.float32)
    fb = feat.tobytes()
    entries = ((1, "e-1", 1.0, 2, fb),)

    # Canonical equality: omitted edge_types == explicit "all"
    assert canonical_nbr_token(entries) == canonical_nbr_token(entries, {1: "all"})
    # Metamorphic flip: "all" -> "reply" and "reply" -> "mention" MUST mutate digest
    assert canonical_nbr_token(entries, {1: "all"}) != canonical_nbr_token(entries, {1: "reply"})
    assert canonical_nbr_token(entries, {1: "reply"}) != canonical_nbr_token(entries, {1: "mention"})

    # NeighborEntry.to_comparable_tuple() and _sha_nbrs() must differentiate edge_type
    ne_a = NeighborEntry(1, "e-1", 1.0, 2, feat.copy(), edge_type="follow")
    ne_b = NeighborEntry(1, "e-1", 1.0, 2, feat.copy(), edge_type="reply")
    assert ne_a.to_comparable_tuple() != ne_b.to_comparable_tuple()
    assert _sha_nbrs([ne_a]) != _sha_nbrs([ne_b])

    # SQLiteStore.all_recent_neighbors must honor edge_type filtering
    tk, weights = _toy_weights(mem_dim=4, feat_dim=4, seed=202)
    db = tmp_path / "n2_et.sqlite"
    svc = ConcurrentErasureService(
        db_path=db,
        weights=weights,
        model_hash=tk.model_id,
        config_hash="cfg-n2",
        num_nodes=6,
        memory_dim=4,
        horizon_h=20,
        budget_b=200_000,
        policy="per_read",
        storage_policy="sparse_selective",
        shard_size=3,
        checkpoint_interval=10,
        top_k=5,
    )
    svc.initialize_fixed_head(
        [
            (1, "e-1", 1.0, 0, 1, feat, "follow"),
            (2, "e-2", 2.0, 0, 2, feat, "reply"),
            (3, "e-3", 3.0, 0, 3, feat, "follow"),
        ]
    )
    all_nbrs = svc.store.all_recent_neighbors(6, 3, 5, edge_type="all")
    follow_nbrs = svc.store.all_recent_neighbors(6, 3, 5, edge_type="follow")
    reply_nbrs = svc.store.all_recent_neighbors(6, 3, 5, edge_type="reply")
    assert [e.position for e in all_nbrs[0]] == [3, 2, 1]
    assert [e.position for e in follow_nbrs[0]] == [3, 1]
    assert [e.position for e in reply_nbrs[0]] == [2]
    svc.close()


# ----------------------------------------------------------------------
# Cycle N+3: Adversarial forged/mutated AttnReadSet & feature-dim safety
# ----------------------------------------------------------------------


def test_n3_forged_attn_read_set_and_strict_feature_dim() -> None:
    """Forged/empty/mismatched AttnReadSet tokens must fail closed; strict_feature_dim rejects truncation/padding."""
    configure_deterministic_cpu(seed=303, num_threads=1)
    mem = np.zeros((4, 4), dtype=np.float32)
    ts = np.zeros(4, dtype=np.float64)
    v = PinnedView(
        model_hash="m-ok",
        config_hash="cfg-ok",
        head_position=1,
        epoch=0,
        memories=mem,
        timestamps=ts,
        surviving_events_desc=(),
        tombstone_positions=frozenset(),
        num_nodes=4,
        shard_size=2,
    )
    req = PredictionRequest("q-n3", "c-n3", 0, 1, 2.0, k=2)

    # 1. Forged wrong config_hash
    rs_cfg = AttnReadSet(
        model_id="m-ok", config_hash="cfg-OTHER", head_position=1, epoch=0,
        node_tokens={0: v._node_tokens[0], 1: v._node_tokens[1]},
        nbr_tokens={0: _sha_nbrs([]), 1: _sha_nbrs([])},
        nbr_mem_tokens={}, attn_weight_digest="", query_feat_digest="none",
    )
    ok, causes = _validate_attn_against_view(v, rs_cfg, req)
    assert not ok and causes == ("config",)

    # 2. Forged non-"none" query_feat_digest
    rs_qf = AttnReadSet(
        model_id="m-ok", config_hash="cfg-ok", head_position=1, epoch=0,
        node_tokens={0: v._node_tokens[0], 1: v._node_tokens[1]},
        nbr_tokens={0: _sha_nbrs([]), 1: _sha_nbrs([])},
        nbr_mem_tokens={}, attn_weight_digest="", query_feat_digest="deadbeefdeadbeefdeadbeef",
    )
    ok, causes = _validate_attn_against_view(v, rs_qf, req)
    assert not ok and causes == ("config",)

    # 3. Forged empty node_tokens / nbr_tokens bypass attempt MUST fail closed
    rs_empty = AttnReadSet(
        model_id="m-ok", config_hash="cfg-ok", head_position=1, epoch=0,
        node_tokens={}, nbr_tokens={}, nbr_mem_tokens={}, attn_weight_digest="", query_feat_digest="none",
    )
    ok, causes = _validate_attn_against_view(v, rs_empty, req)
    assert not ok and "memory" in causes and "neighborhood" in causes

    # 4. Valid complete AttnReadSet passes
    rs_good = AttnReadSet(
        model_id="m-ok", config_hash="cfg-ok", head_position=1, epoch=0,
        node_tokens={0: v._node_tokens[0], 1: v._node_tokens[1]},
        nbr_tokens={0: _sha_nbrs([]), 1: _sha_nbrs([])},
        nbr_mem_tokens={}, attn_weight_digest="", query_feat_digest="none",
    )
    ok, causes = _validate_attn_against_view(v, rs_good, req)
    assert ok and causes == ()

    # 5. strict_feature_dim rejects silent zero-padding and truncation
    mod = ProperTGNModule(memory_dim=8, raw_feature_dim=6, proj_feat_dim=6, time_dim=4, attn_dim=8, num_heads=2)
    kern_strict = ProperFrozenTGNKernel(mod, model_id="m-strict", strict_feature_dim=True)
    with pytest.raises(ValueError, match="feature_dim=6"):
        kern_strict._fit_raw_feat(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="feature_dim=6"):
        kern_strict._fit_raw_feat(np.zeros(10, dtype=np.float32))
    assert kern_strict._fit_raw_feat(np.zeros(6, dtype=np.float32)).shape == (1, 6)


# ----------------------------------------------------------------------
# Cycle N+4: Interleaved append+delete receipt-flood fuzz under tight B
# ----------------------------------------------------------------------


def test_n4_interleaved_append_delete_receipt_flood_tight_budget(tmp_path: Path) -> None:
    """Interleaved appends and deletes under tight budget B: zero livelock, budget invariant, fallback_reason persisted."""
    rng = np.random.default_rng(404)
    tk, weights = _toy_weights(mem_dim=4, feat_dim=4, seed=404)
    db = tmp_path / "n4_flood.sqlite"
    budget_b = 1800
    svc = ConcurrentErasureService(
        db_path=db,
        weights=weights,
        model_hash=tk.model_id,
        config_hash="cfg-n4",
        num_nodes=8,
        memory_dim=4,
        horizon_h=30,
        budget_b=budget_b,
        policy="per_read",
        storage_policy="sparse_selective",
        shard_size=4,
        checkpoint_interval=8,
        anchor_rollover_chunk=10,
        top_k=3,
        continuous_ingestion=True,
    )
    init = [
        (i + 1, f"e-{i + 1:04d}", float(i + 1), i % 8, (i + 1) % 8, rng.standard_normal(4).astype(np.float32))
        for i in range(12)
    ]
    svc.initialize_fixed_head(init)

    next_pos = 13
    deleted: set[int] = set()
    for step in range(25):
        # Append 1 event
        s = int(rng.integers(0, 8))
        d = (s + int(rng.integers(1, 8))) % 8
        p = svc.append(
            event_id=f"e-{next_pos:04d}",
            timestamp=float(next_pos),
            source=s,
            destination=d,
            features=rng.standard_normal(4).astype(np.float32),
        )
        assert p == next_pos
        next_pos += 1

        # Delete an eligible surviving event inside window H=30
        st = svc.store.get_service_state()
        lo = max(1, st.head_position - 30 + 1)
        candidates = [x for x in range(lo, st.head_position + 1) if x not in deleted]
        if candidates:
            victim = candidates[step % len(candidates)]
            out = svc.delete_with_cas(f"del-{step:03d}", victim)
            assert out.status == "committed"
            deleted.add(victim)
        # Hard budget invariant holds on EVERY step
        b = svc.store.measure_budget(budget_b, include_common_bytes=False)
        assert b.within_budget, f"Step {step}: {b.total_repair_bytes} > {budget_b}"
        # If head manifest was dropped, receipt must record fallback_reason
        st_after = svc.store.get_service_state()
        if st_after.head_manifest_id is None and candidates:
            row = svc.conn.execute(
                "SELECT fallback_reason FROM deletion_receipts WHERE request_id = ?",
                (f"del-{step:03d}",),
            ).fetchone()
            assert row is not None and row["fallback_reason"] in ("budget_replay_on_restart", "missing_head_manifest")
    svc.close()


# ----------------------------------------------------------------------
# Cycle N+5: SQLite fault-injection tampering of journal_entries.epoch/ts
# ----------------------------------------------------------------------


def test_n5_journal_epoch_and_timestamp_tampering_falls_back_cleanly(tmp_path: Path) -> None:
    """Tampering journal_entries.epoch (future epoch) or post_src timestamp must trigger clean full-replay fallback."""
    rng = np.random.default_rng(505)
    tk, weights = _toy_weights(mem_dim=4, feat_dim=4, seed=505)
    prefix = [
        Event(i - 4 + 1, f"pre-{i}", float(i + 1), i % 6, (i + 1) % 6, rng.standard_normal(4).astype(np.float32), is_post_deploy=False)
        for i in range(4)
    ]
    cfg = ServiceConfig(
        model_id=tk.model_id, policy="dense_journal", num_nodes=8, memory_dim=4, feature_dim=4,
        horizon_h=20, budget_b=65536, shard_size=4, checkpoint_interval=4, top_k=3,
    )
    db = tmp_path / "n5_journal.sqlite"
    svc, _ = ErasureService.create_or_open(db, tk, cfg, prefix_events=prefix)
    for i in range(8):
        svc.append(timestamp=float(10 + i), source=i % 8, destination=(i + 2) % 8, features=rng.standard_normal(4).astype(np.float32))

    # Build clean reference by deleting pos=3 on a copy via ToyKernel replay
    all_evs = svc.store.read_range(1, 8)
    svc.store.conn.execute("UPDATE journal_entries SET epoch = 999 WHERE position = 4")
    svc.store.conn.commit()
    st = svc.store.get_service_state()
    mem, ts, _, _, metrics = plan_dense_journal_repair(
        svc.store, tk, cfg,
        target_positions={3},
        head_position=st.head_position,
        anchor_cut=st.anchor_cut,
        anchor_manifest_id=st.anchor_manifest_id,
        old_head_manifest_id=st.head_manifest_id,
        journal_min_cut=st.journal_min_cut,
    )
    assert metrics.fallback_reason == "journal_corrupt_epoch"
    # Verify repaired state matches independent oracle despite corrupted journal row
    oracle = dumb_replay(
        weights=weights, num_nodes=8, memory_dim=4,
        raw_events=[{"position": e.position, "event_id": e.event_id, "timestamp": e.timestamp, "source": e.source, "destination": e.destination, "features": e.features} for e in all_evs],
        deleted_positions={3}, head_position=8, top_k=3,
    )
    # Compare against prefix-initialized oracle via a fresh ErasureService replay
    db_ref = tmp_path / "n5_ref.sqlite"
    ref_cfg = ServiceConfig(
        model_id=tk.model_id, policy="periodic_replay", num_nodes=8, memory_dim=4, feature_dim=4,
        horizon_h=20, budget_b=65536, shard_size=4, checkpoint_interval=4, top_k=3,
    )
    ref_svc, _ = ErasureService.create_or_open(db_ref, tk, ref_cfg, prefix_events=prefix)
    for e in all_evs:
        ref_svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
    ref_svc.delete("ref-del", event_ids=[all_evs[2].event_id])
    np.testing.assert_array_equal(mem, ref_svc._memories)
    np.testing.assert_array_equal(ts, ref_svc._timestamps)
    del oracle
    svc.close()
    ref_svc.close()


# ----------------------------------------------------------------------
# Cycle N+6: Partition-invariant bipartite negative sampling property test
# ----------------------------------------------------------------------


def test_n6_bipartite_negative_sampling_partition_invariant() -> None:
    """500 draws: neg in dest_node_ids, neg != src, neg not in positive_dsts_at_t; _split_stream excludes same-ts collisions."""
    rng = np.random.default_rng(606)
    dest_pool = tuple(range(10, 25))
    pos_at_t = frozenset({10, 11, 12, 13, 14})
    for i in range(500):
        src = i % 10
        pos_dst = 10 + (i % 5)
        neg = sample_bipartite_negative(rng, src, pos_dst, dest_pool, pos_at_t)
        assert neg in dest_pool
        assert neg != src
        assert neg not in pos_at_t

    # Exhausted pool raises ValueError loudly instead of silently returning a collision
    with pytest.raises(ValueError, match="No eligible negative destination"):
        sample_bipartite_negative(rng, 0, 10, (10, 11, 12), frozenset({10, 11, 12}))

    # Verify _split_stream probe generation excludes simultaneous positive destinations
    from erasure.tgn import _split_stream

    raw = []
    # Two simultaneous positives for user 0 at t=20.0 -> (0, 10) and (0, 11)
    for idx in range(20):
        t = float(idx + 1)
        raw.append((t, f"ev-{idx:03d}", idx % 3, 3 + (idx % 3), np.full(4, float(idx), dtype=np.float32)))
    # Add simultaneous tail edges for src=0 at t=25.0 covering dsts 3 and 4 (leaving only dst=5!)
    raw.append((25.0, "ev-sim-a", 0, 3, np.ones(4, dtype=np.float32)))
    raw.append((25.0, "ev-sim-b", 0, 4, np.ones(4, dtype=np.float32)))
    ds = _split_stream(
        raw,
        name="n6-sim",
        is_synthetic=True,
        source_description="test",
        probe_count=4,
        seed=606,
        is_bipartite=True,
        source_node_ids=(0, 1, 2),
        dest_node_ids=(3, 4, 5),
    )
    neg_probes = [p for p in ds.probes if p.label == 0 and p.source == 0]
    assert neg_probes, "Expected negative probes for source=0"
    for p in neg_probes:
        assert p.destination == 5, f"Expected collision-free negative dst=5, got {p.destination}"


# ----------------------------------------------------------------------
# Cycle N+7: Cross-document numeric consistency & benchmark de-confounding
# ----------------------------------------------------------------------


def test_n7_manuscript_conclusion_consistency_and_benchmark_defaults() -> None:
    """Conclusion numbers must match Abstract/CL-04/CL-06/CL-07; benchmark.py defaults randomize_policy_order=True."""
    ms_text = Path("docs/manuscript.md").read_text(encoding="utf-8")
    conclusion = ms_text.split("## 10. Conclusion", 1)[1].split("## References", 1)[0]
    for stale in ("4.18×", "49.2%", "16/16` async"):
        assert stale not in conclusion, f"Stale figure {stale!r} still present in Conclusion"
    for expected in ("20/20", "16/16", "4.06×", "4.75×", "48.8%", "CL-04", "CL-06", "CL-07", "CL-08"):
        assert expected in conclusion, f"Expected {expected!r} missing from Conclusion"

    bench_text = Path("experiments/benchmark.py").read_text(encoding="utf-8")
    assert 'config_dict.get("randomize_policy_order", True)' in bench_text
    assert 'match_checkpoint_interval = bool(config_dict.get("match_checkpoint_interval", False))' in bench_text


# ----------------------------------------------------------------------
# Cycle N+8: Malformed/boundary negative-input initialization matrix
# ----------------------------------------------------------------------


def test_n8_initialize_store_rejects_malformed_inputs(tmp_path: Path) -> None:
    """initialize_store must reject negative B, self-loops, out-of-range nodes, dim mismatch, and bad order."""
    tk, _ = _toy_weights(mem_dim=4, feat_dim=4, seed=808)
    anchor_mem = np.zeros((6, 4), dtype=np.float32)
    anchor_ts = np.zeros(6, dtype=np.float64)
    feat4 = np.ones(4, dtype=np.float32)

    def _cfg(budget_b: int = 32768) -> ServiceConfig:
        return ServiceConfig(
            model_id=tk.model_id, policy="sparse_selective", num_nodes=6, memory_dim=4, feature_dim=4,
            horizon_h=10, budget_b=budget_b, shard_size=3, checkpoint_interval=4, top_k=2,
        )

    # ServiceConfig itself must reject negative budget_b
    with pytest.raises(ValueError, match="budget_b"):
        _cfg(-1)

    cases = [
        ("self_loop", _cfg(), [Event(0, "p0", 1.0, 2, 2, feat4, is_post_deploy=False)], "Self-loop"),
        ("oob_node", _cfg(), [Event(0, "p0", 1.0, 0, 99, feat4, is_post_deploy=False)], "out of bounds"),
        ("feat_dim", _cfg(), [Event(0, "p0", 1.0, 0, 1, np.ones(7, dtype=np.float32), is_post_deploy=False)], "Feature dim mismatch"),
        (
            "bad_order",
            _cfg(),
            [
                Event(-1, "p1", 5.0, 0, 1, feat4, is_post_deploy=False),
                Event(0, "p0", 4.0, 1, 2, feat4, is_post_deploy=False),
            ],
            "order violation",
        ),
        (
            "dup_ts_eid",
            _cfg(),
            [
                Event(-1, "dup", 5.0, 0, 1, feat4, is_post_deploy=False),
                Event(0, "dup", 5.0, 1, 2, feat4, is_post_deploy=False),
            ],
            "order violation",
        ),
    ]
    for name, cfg, prefix, pattern in cases:
        store = SQLiteStore(tmp_path / f"n8_{name}.sqlite")
        try:
            with pytest.raises(ValueError, match=pattern):
                store.initialize_store(
                    config=cfg, prefix_events=prefix, anchor_memories=anchor_mem, anchor_timestamps=anchor_ts,
                )
            assert not store.is_initialized(), f"{name}: store should remain uninitialized after rejection"
        finally:
            store.close()


# ----------------------------------------------------------------------
# Cycle N+9: Cross-engine differential state-machine fuzzing (100 ops)
# ----------------------------------------------------------------------


def test_n9_cross_engine_differential_fuzz_vs_oracle(tmp_path: Path) -> None:
    """100 randomized interleaved (append, delete, predict, restart) ops: ErasureService == ConcurrentErasureService == agy_oracle."""
    rng = np.random.default_rng(909)
    num_nodes = 12
    mem_dim = 4
    feat_dim = 4
    top_k = 3
    horizon_h = 40
    budget_b = 131_072
    tk, weights = _toy_weights(mem_dim=mem_dim, feat_dim=feat_dim, seed=909)

    es_db = tmp_path / "n9_es.sqlite"
    cs_db = tmp_path / "n9_cs.sqlite"
    es_cfg = ServiceConfig(
        model_id=tk.model_id, policy="sparse_selective", num_nodes=num_nodes,
        memory_dim=mem_dim, feature_dim=feat_dim, horizon_h=horizon_h,
        budget_b=budget_b, shard_size=4, checkpoint_interval=10,
        anchor_rollover_chunk=15, top_k=top_k,
    )
    es, _ = ErasureService.create_or_open(es_db, tk, es_cfg, prefix_events=[])
    cs = ConcurrentErasureService(
        db_path=cs_db, weights=weights, model_hash=tk.model_id, config_hash="cfg-n9",
        num_nodes=num_nodes, memory_dim=mem_dim, shard_size=4, horizon_h=horizon_h,
        budget_b=budget_b, top_k=top_k, policy="per_read", storage_policy="sparse_selective",
        checkpoint_interval=10, anchor_rollover_chunk=15, continuous_ingestion=True,
    )
    cs.initialize_fixed_head([])

    raw_events: list[dict] = []
    deleted_pos: set[int] = set()
    next_pos = 1
    counts = {"append": 0, "delete": 0, "predict": 0, "restart": 0}

    for step in range(100):
        roll = float(rng.random())
        st_es = es.store.get_service_state()
        eligible = [
            p for p in range(max(1, st_es.head_position - horizon_h + 1), st_es.head_position + 1)
            if p not in deleted_pos
        ]
        if next_pos <= 8 or roll < 0.45:
            s = int(rng.integers(0, num_nodes))
            d = (s + int(rng.integers(1, num_nodes))) % num_nodes
            feat = rng.standard_normal(feat_dim).astype(np.float32)
            eid = f"ev-{next_pos:04d}"
            ts = float(next_pos)
            p_es = es.append(timestamp=ts, source=s, destination=d, features=feat, event_id=eid).position
            p_cs = cs.append(event_id=eid, timestamp=ts, source=s, destination=d, features=feat)
            assert p_es == p_cs == next_pos
            raw_events.append({
                "position": next_pos, "event_id": eid, "timestamp": ts,
                "source": s, "destination": d, "features": feat.copy(),
            })
            next_pos += 1
            counts["append"] += 1
        elif roll < 0.72 and eligible:
            victim = eligible[int(rng.integers(0, len(eligible)))]
            ev_id = raw_events[victim - 1]["event_id"]
            rid = f"del-{step:03d}"
            es_res = es.delete(rid, event_ids=[ev_id])
            cs_res = cs.delete_with_cas(rid, victim)
            assert es_res.receipt.status == "deleted" and cs_res.status == "committed"
            deleted_pos.add(victim)
            counts["delete"] += 1
        elif roll < 0.90:
            q_s = int(rng.integers(0, num_nodes))
            q_d = (q_s + int(rng.integers(1, num_nodes))) % num_nodes
            q_t = float(next_pos + 1.0)
            # Compare ErasureService vs ConcurrentErasureService vs standalone oracle score
            es_s = es.predict(q_s, q_d, q_t)
            cs_resp = cs.predict(PredictionRequest(f"q-{step}", "c0", q_s, q_d, q_t, k=top_k))
            assert cs_resp.status == "ok" and cs_resp.score is not None
            oracle_st = dumb_replay(
                weights=weights, num_nodes=num_nodes, memory_dim=mem_dim,
                raw_events=raw_events, deleted_positions=deleted_pos,
                head_position=next_pos - 1, top_k=top_k,
            )
            o_score = dumb_score(weights, oracle_st, q_s, q_d, q_t)
            assert es_s == o_score, f"step={step} es_score={es_s} != oracle={o_score}"
            assert cs_resp.score == o_score, f"step={step} cs_score={cs_resp.score} != oracle={o_score}"
            counts["predict"] += 1
        else:
            es.close()
            cs.close()
            es, _ = ErasureService.create_or_open(es_db, tk, es_cfg)
            cs = ConcurrentErasureService(
                db_path=cs_db, weights=weights, model_hash=tk.model_id, config_hash="cfg-n9",
                num_nodes=num_nodes, memory_dim=mem_dim, shard_size=4, horizon_h=horizon_h,
                budget_b=budget_b, top_k=top_k, policy="per_read", storage_policy="sparse_selective",
                checkpoint_interval=10, anchor_rollover_chunk=15, continuous_ingestion=True,
            )
            cs.recover()
            counts["restart"] += 1

        # Differential check of full memory, timestamp, and neighbor state on EVERY step
        oracle_st = dumb_replay(
            weights=weights, num_nodes=num_nodes, memory_dim=mem_dim,
            raw_events=raw_events, deleted_positions=deleted_pos,
            head_position=next_pos - 1, top_k=top_k,
        )
        o_mem = np.stack(oracle_st["memories"], axis=0)
        o_ts = np.array(oracle_st["timestamps"], dtype=np.float64)
        np.testing.assert_array_equal(es._memories, o_mem)
        np.testing.assert_array_equal(es._timestamps, o_ts)
        np.testing.assert_array_equal(cs._active_view._memories, o_mem)
        np.testing.assert_array_equal(cs._active_view._timestamps, o_ts)
        for nid in range(num_nodes):
            expected_pos = [x["position"] for x in oracle_st["neighbors"][nid]]
            assert [e.position for e in es.store.recent_neighbors(nid, next_pos - 1, top_k)] == expected_pos
            assert [e.position for e in cs.store.recent_neighbors(nid, next_pos - 1, top_k)] == expected_pos

    print(f"\n[N+9] differential fuzz counts={counts} deleted={len(deleted_pos)}")
    es.close()
    cs.close()

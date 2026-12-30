"""Regression tests for core-engine fundamentals:
- O(1) trigger-maintained budget_counters (exact across mutations, rollbacks, valid flips, tamper detection)
- Legacy backfill migration when budget_counters row is missing
- Lazy O(k^L) _ViewMemLookup / _ViewTsLookup bitwise equivalence for L=1 & L=2 attention
- Physical storage_health() & compact() WAL truncation
- Model weight digest binding & tamper detection (verify_model_digest)
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from erasure.concurrency import ConcurrentErasureService, PredictionRequest, _ViewMemLookup, _ViewTsLookup
from erasure.service import ErasureService
from erasure.store import SQLiteStore
from erasure.tgn_attn import ProperFrozenTGNKernel, ProperTGNModule
from erasure.tgn_multihop import MultiHopFrozenTGNKernel, MultiHopTGNModule
from erasure.toy import ToyKernel, make_kt_demo_stream
from erasure.types import ServiceConfig


def test_budget_counters_exact_across_lifecycle_and_detects_tamper(tmp_path) -> None:
    events, target, _ = make_kt_demo_stream(feature_dim=4)
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    db = tmp_path / "counters.sqlite"
    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy="dense_journal",
        num_nodes=6,
        memory_dim=4,
        feature_dim=4,
        horizon_h=4,
        budget_b=65536,
        shard_size=2,
        checkpoint_interval=2,
        top_k=3,
    )
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(
            event_id=ev.event_id,
            timestamp=ev.timestamp,
            source=ev.source,
            destination=ev.destination,
            features=ev.features,
        )
    assert svc.store.verify_budget_accounting()["exact_match"] is True

    # Deletion mutates events, fragments, manifests, journal_entries, journal_index, receipts
    svc.delete("d1", target.event_id)
    audit = svc.store.verify_budget_accounting()
    assert audit["exact_match"] is True
    assert audit["counter_drift_detected"] is False

    # Rolled-back transaction must also roll back trigger updates on budget_counters
    before = svc.store.measure_budget(include_common_bytes=False, include_file_sizes=False)
    svc.store.begin()
    svc.store.conn.execute("UPDATE manifests SET valid = 0 WHERE kind = 'head'")
    during = svc.store.measure_budget(include_common_bytes=False, include_file_sizes=False)
    assert during.num_manifests < before.num_manifests
    svc.store.rollback()
    after_rb = svc.store.measure_budget(include_common_bytes=False, include_file_sizes=False)
    assert after_rb.total_repair_bytes == before.total_repair_bytes
    assert after_rb.num_manifests == before.num_manifests

    # Direct tampering of budget_counters must be caught by verify_budget_accounting()
    svc.store.begin()
    svc.store.conn.execute("UPDATE budget_counters SET frag_bytes = frag_bytes - 7 WHERE id = 1")
    svc.store.commit()
    tampered = svc.store.verify_budget_accounting()
    assert tampered["exact_match"] is False
    assert tampered["counter_drift_detected"] is True

    # rebuild_budget_counters() restores exactness
    svc.store.begin()
    svc.store.rebuild_budget_counters()
    svc.store.commit()
    assert svc.store.verify_budget_accounting()["exact_match"] is True
    svc.close()


def test_budget_counters_backfill_when_missing(tmp_path) -> None:
    db = tmp_path / "legacy.sqlite"
    store = SQLiteStore(db)
    cfg = ServiceConfig(
        model_id="m", policy="sparse_selective", num_nodes=4, memory_dim=4,
        feature_dim=4, horizon_h=4, budget_b=65536, shard_size=2,
    )
    store.begin()
    store.write_snapshot_manifest(
        cut=0, epoch=0, kind="anchor",
        memories=np.zeros((4, 4), dtype=np.float32),
        timestamps=np.zeros(4, dtype=np.float64),
        config=cfg,
    )
    store.conn.execute("DELETE FROM budget_counters")
    store.commit()
    store.close()

    reopened = SQLiteStore(db)
    audit = reopened.verify_budget_accounting(65536)
    assert audit["exact_match"] is True
    assert audit["counter_drift_detected"] is False
    reopened.close()


def test_lazy_view_lookup_matches_full_list_bitwise_for_l1_and_l2(tmp_path) -> None:
    raw = [
        (1, "e1", 1.0, 0, 1, np.array([1, 0, 0, 0], dtype=np.float32)),
        (2, "e2", 2.0, 1, 2, np.array([0, 1, 0, 0], dtype=np.float32)),
        (3, "e3", 3.0, 2, 3, np.array([0, 0, 1, 0], dtype=np.float32)),
    ]

    # L=1 TGN-A
    mod1 = ProperTGNModule(
        raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
        msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, dropout=0.0,
    )
    k1 = ProperFrozenTGNKernel(mod1, model_id="l1-lazy")
    svc1 = ConcurrentErasureService(
        db_path=tmp_path / "l1.sqlite", weights=None, kernel=k1,
        model_hash=k1.model_id, config_hash="c", num_nodes=200, memory_dim=8,
        shard_size=8, horizon_h=20, budget_b=500_000, top_k=3,
    )
    try:
        svc1.initialize_fixed_head(raw, anchor_cut=0)
        view1 = svc1._active_view
        assert view1 is not None
        req1 = PredictionRequest(request_id="q1", connection_id="c1", source=0, destination=3, query_timestamp=4.0, k=3)
        sc_lazy, rs_lazy, _ = svc1._score_view(view1, req1)
        nbrs1 = {0: view1.neighbor_entries(0, 3), 3: view1.neighbor_entries(3, 3)}
        sc_full, _, _, rs_full = k1.score_with_attn(
            src_id=0, dst_id=3,
            all_memories=view1._all_memories_list(),
            all_timestamps=view1._all_timestamps_list(),
            all_neighbors=nbrs1, query_timestamp=4.0,
            head_position=view1.head_position, epoch=view1.epoch, top_k=3,
            config_hash=view1.config_hash,
        )
        assert sc_lazy == sc_full
        assert rs_lazy == rs_full
        assert svc1._validate_view_read_set(view1, rs_lazy, req1) == (True, ())
    finally:
        svc1.close()

    # L=2 Multi-hop TGN-A
    mod2 = MultiHopTGNModule(
        raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
        msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, num_layers=2, dropout=0.0,
    )
    k2 = MultiHopFrozenTGNKernel(mod2, model_id="l2-lazy")
    svc2 = ConcurrentErasureService(
        db_path=tmp_path / "l2.sqlite", weights=None, kernel=k2,
        model_hash=k2.model_id, config_hash="c", num_nodes=200, memory_dim=8,
        shard_size=8, horizon_h=20, budget_b=500_000, top_k=3,
    )
    try:
        svc2.initialize_fixed_head(raw, anchor_cut=0)
        view2 = svc2._active_view
        assert view2 is not None
        req2 = PredictionRequest(request_id="q2", connection_id="c1", source=0, destination=3, query_timestamp=4.0, k=3)
        sc_lazy2, rs_lazy2, _ = svc2._score_view(view2, req2)
        nbrs2 = {n: view2.neighbor_entries(n, 3) for n in (0, 1, 2, 3)}
        sc_full2, _, _, rs_full2 = k2.score_with_multihop_attn(
            src_id=0, dst_id=3,
            all_memories=view2._all_memories_list(),
            all_timestamps=view2._all_timestamps_list(),
            all_neighbors=nbrs2, query_timestamp=4.0,
            head_position=view2.head_position, epoch=view2.epoch, top_k=3,
            config_hash=view2.config_hash,
        )
        assert sc_lazy2 == sc_full2
        assert rs_lazy2 == rs_full2
        assert svc2._validate_view_read_set(view2, rs_lazy2, req2) == (True, ())
        # Omitting the query's source endpoint from the read set must fail closed.
        rs_lazy2_missing = replace(
            rs_lazy2,
            endpoint_tokens={n: t for n, t in rs_lazy2.endpoint_tokens.items() if n != req2.source},
        )
        assert svc2._validate_view_read_set(view2, rs_lazy2_missing, req2) == (False, ("memory",))
        # Verify lookup adapter itself never triggers full array concatenation
        assert isinstance(_ViewMemLookup(view2)[0], np.ndarray)
        assert isinstance(_ViewTsLookup(view2)[0], float)
    finally:
        svc2.close()


def test_storage_health_compact_and_model_digest_binding(tmp_path) -> None:
    events, target, _ = make_kt_demo_stream(feature_dim=4)
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    db = tmp_path / "health.sqlite"
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective", num_nodes=6,
        memory_dim=4, feature_dim=4, horizon_h=4, budget_b=65536, shard_size=2,
    )
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    for ev in events:
        svc.append(
            event_id=ev.event_id, timestamp=ev.timestamp,
            source=ev.source, destination=ev.destination, features=ev.features,
        )
    svc.delete("d1", target.event_id)

    # Unbound legacy model passes with bound=False
    unbound = svc.store.verify_model_digest(kernel.model_id, b"weights-v1")
    assert unbound["bound"] is False and unbound["match"] is True

    # Bound model detects silent tampering even when model_id string matches
    svc.store.begin()
    svc.store.store_model_blob(kernel.model_id, b"weights-v1", {"kind": "toy"})
    svc.store.commit()
    ok = svc.store.verify_model_digest(kernel.model_id, b"weights-v1")
    bad = svc.store.verify_model_digest(kernel.model_id, b"weights-v2-tampered")
    assert ok["bound"] is True and ok["match"] is True
    assert bad["bound"] is True and bad["match"] is False

    # WAL truncation & health reporting
    comp = svc.store.compact(full_vacuum=True)
    assert comp["after"]["wal_file_bytes"] == 0
    assert comp["after"]["freelist_count"] == 0
    assert comp["after"]["page_size"] > 0
    svc.close()

"""Next-phase regression tests: L=2 multi-hop TGN-A read-set soundness,
independent raw-row budget accounting verification, hardened standalone oracle,
and concurrent L=2 serving inside ConcurrentErasureService.
"""

from __future__ import annotations

import ast
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from erasure.agy_oracle import canonical_node_digest
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.service import ErasureService
from erasure.tgn import DatasetUnavailableError, configure_deterministic_cpu
from erasure.tgn_attn import load_full_feature_dataset
from erasure.tgn_multihop import (
    MultiHopAttnReadSet,
    MultiHopFrozenTGNKernel,
    MultiHopTGNModule,
    validate_multihop_read_set,
)
from erasure.toy import ToyKernel, make_random_stream
from erasure.types import DURABLE_POLICIES, Event, NeighborEntry, NodeState, ServiceConfig


def _replay_mh(
    kernel: MultiHopFrozenTGNKernel,
    num_nodes: int,
    events: list[Event],
    deleted_ids: set[str],
    top_k: int = 4,
) -> tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]:
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0] * num_nodes
    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
    for ev in sorted(events, key=lambda e: e.position):
        if ev.event_id in deleted_ids:
            continue
        ns, nd = kernel.transition(
            ev,
            NodeState(mems[ev.source].copy(), ts[ev.source]),
            NodeState(mems[ev.destination].copy(), ts[ev.destination]),
        )
        mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
        mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy()))
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy()))
        del nbrs[ev.source][top_k:]
        del nbrs[ev.destination][top_k:]
    return mems, ts, nbrs


def test_multihop_l2_natural_2hop_leak_breaks_1hop_validator() -> None:
    """CRITICAL: On natural unpatched L=2 TGN-A, BOTH endpoint-only AND 1-hop AttnReadSet
    validators FALSELY APPROVE a stale score caused by a 2-hop neighbor memory change!
    Exact L=2 MultiHopAttnReadSet catches it with 'hop2_neighbor_memory'.
    """
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = MultiHopTGNModule(
        raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
        msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, num_layers=2, dropout=0.0,
    )
    k = MultiHopFrozenTGNKernel(mod, model_id="mh-l2-test")

    # Chain: U=0 --ev1--> K=1 --ev2--> J=2 --ev3--> Z=3. Query pair: (U=0, V=4).
    # Deleting ev3 leaves M_U, M_V, N(U), N(V), M_K, AND N(K) ALL BITWISE UNCHANGED!
    # Only 2-hop neighbor J=2's memory M_J changes!
    evs = [
        Event(1, "uk", 1.0, 0, 1, np.array([0.8, -0.3, 0.5, 0.2], dtype=np.float32)),
        Event(2, "kj", 2.0, 1, 2, np.array([-0.4, 0.7, 0.1, 0.6], dtype=np.float32)),
        Event(3, "jz", 3.0, 2, 3, np.array([2.5, 2.5, -2.5, 2.5], dtype=np.float32)),
    ]
    m0, t0, n0 = _replay_mh(k, 5, evs, set(), top_k=4)
    m1, t1, n1 = _replay_mh(k, 5, evs, {"jz"}, top_k=4)

    # Confirm zero manual patching: endpoints AND 1-hop neighbor K are bitwise identical!
    for untouched in (0, 1, 4):
        assert m0[untouched].tobytes() == m1[untouched].tobytes(), f"node {untouched} should be unchanged"
        assert t0[untouched] == t1[untouched]
        assert [(e.position, e.event_id) for e in n0[untouched]] == [(e.position, e.event_id) for e in n1[untouched]]
    assert m0[2].tobytes() != m1[2].tobytes(), "2-hop neighbor J=2 memory must change"

    s0, _, _, rs0 = k.score_with_multihop_attn(
        src_id=0, dst_id=4, all_memories=m0, all_timestamps=t0, all_neighbors=n0,
        query_timestamp=4.0, head_position=3, epoch=0, top_k=4,
    )
    s1, _, _, _ = k.score_with_multihop_attn(
        src_id=0, dst_id=4, all_memories=m1, all_timestamps=t1, all_neighbors=n1,
        query_timestamp=4.0, head_position=3, epoch=1, top_k=4,
    )
    assert s0 != s1, f"Expected 2-hop memory change to shift L=2 score: {s0} vs {s1}"
    assert 2 in rs0.hop_mem_tokens[2], "J=2 must be recorded in hop-2 memory read set"

    # Hop-0 (endpoint-only) FALSELY PASSES!
    ok_h0, _ = validate_multihop_read_set(
        active_model_id=k.model_id, active_memories=m1, active_timestamps=t1,
        active_neighbors=n1, read_set=rs0, top_k=4, max_validated_hop=0,
    )
    assert ok_h0 is True, "Endpoint-only must miss 2-hop leak"

    # Hop-1 (1-hop AttnReadSet) FALSELY PASSES!
    ok_h1, _ = validate_multihop_read_set(
        active_model_id=k.model_id, active_memories=m1, active_timestamps=t1,
        active_neighbors=n1, read_set=rs0, top_k=4, max_validated_hop=1,
    )
    assert ok_h1 is True, "1-hop AttnReadSet must miss 2-hop leak"

    # Exact default (max_validated_hop=None, attn_tau=1.0) CATCHES the 2-hop leak!
    ok_exact, causes = validate_multihop_read_set(
        active_model_id=k.model_id, active_memories=m1, active_timestamps=t1,
        active_neighbors=n1, read_set=rs0, top_k=4,
    )
    assert ok_exact is False and "hop2_neighbor_memory" in causes

    # A read set that silently omits a required query endpoint must fail closed.
    rs_missing_src = replace(
        rs0,
        endpoint_tokens={nid: tok for nid, tok in rs0.endpoint_tokens.items() if nid != 0},
    )
    ok_missing, causes_missing = validate_multihop_read_set(
        active_model_id=k.model_id, active_memories=m0, active_timestamps=t0,
        active_neighbors=n0, read_set=rs_missing_src, top_k=4,
        required_endpoints=(0, 4),
    )
    assert ok_missing is False and causes_missing == ("memory",)


def test_multihop_concurrent_service_race_zero_sql_and_exact_retry(tmp_path: Path) -> None:
    """End-to-end L=2 race inside ConcurrentErasureService: zero SQL reads, catches hop2_neighbor_memory."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = MultiHopTGNModule(
        raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
        msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, num_layers=2, dropout=0.0,
    )
    k = MultiHopFrozenTGNKernel(mod, model_id="mh-l2-conc")
    # Refuse silent non-multihop fallback
    with pytest.raises(NotImplementedError):
        k.score(None, None, [], [], 1.0)  # type: ignore[arg-type]

    # Round-trip serialization
    k2 = MultiHopFrozenTGNKernel.from_bytes(k.state_bytes())
    assert k2.num_layers == 2 and k2.model_id == k.model_id

    raw = [
        (1, "uk", 1.0, 0, 1, np.array([0.8, -0.3, 0.5, 0.2], dtype=np.float32)),
        (2, "kj", 2.0, 1, 2, np.array([-0.4, 0.7, 0.1, 0.6], dtype=np.float32)),
        (3, "jz", 3.0, 2, 3, np.array([2.5, 2.5, -2.5, 2.5], dtype=np.float32)),
    ]
    paused = threading.Event()
    go = threading.Event()
    gate_flag = {"pause": False}

    def hook(name: str, info: dict) -> None:
        if name == "after_read_before_validate" and gate_flag["pause"]:
            gate_flag["pause"] = False
            paused.set()
            assert go.wait(timeout=5.0)

    svc = ConcurrentErasureService(
        db_path=tmp_path / "mh_conc.sqlite", kernel=k, model_hash=k.model_id, config_hash="c-mh",
        num_nodes=5, memory_dim=8, shard_size=3, horizon_h=10, budget_b=262144, top_k=4,
        policy="per_read", hook=hook,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)

    # Zero raw SQL reads during L=2 predict()
    sql_log: list[str] = []
    svc.conn.set_trace_callback(sql_log.append)
    r0 = svc.predict(PredictionRequest("q0", "c1", 0, 4, 4.0, k=4))
    svc.conn.set_trace_callback(None)
    assert r0.status == "ok" and sql_log == []

    # Concurrent race: reader pinned on epoch 0 while writer deletes 2-hop edge ev3
    gate_flag["pause"] = True
    holder: dict = {}

    def _reader() -> None:
        holder["r"] = svc.predict(PredictionRequest("q1", "c1", 0, 4, 4.0, k=4))

    t = threading.Thread(target=_reader)
    t.start()
    assert paused.wait(timeout=5.0)
    assert svc.delete("del-jz", [3]).status == "committed"
    go.set()
    t.join(timeout=5.0)

    r1 = holder["r"]
    assert r1.status == "ok" and r1.view_epoch == 1
    assert r1.retries >= 1 and "hop2_neighbor_memory" in r1.rejection_causes
    assert r1.score != r0.score

    # Verify r1 matches independent replay exactly
    evs = [Event(p, eid, ts, u, v, f) for p, eid, ts, u, v, f in raw]
    m1, t1, n1 = _replay_mh(k, 5, evs, {"jz"}, top_k=4)
    exp_s1, _, _, _ = k.score_with_multihop_attn(
        src_id=0, dst_id=4, all_memories=m1, all_timestamps=t1, all_neighbors=n1,
        query_timestamp=4.0, head_position=3, epoch=1, top_k=4,
    )
    assert r1.score == exp_s1
    assert svc.audit_deletion_containment()["clean"]
    svc.close()


def test_multihop_read_set_fail_closed_and_strict_dim() -> None:
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = MultiHopTGNModule(
        raw_feature_dim=6, proj_feat_dim=6, memory_dim=4, time_dim=4,
        msg_dim=4, attn_dim=4, hidden_dim=8, num_heads=2, num_layers=2, dropout=0.0,
    )
    k = MultiHopFrozenTGNKernel(mod, model_id="mh-fc", strict_feature_dim=True)
    with pytest.raises(ValueError, match="feature_dim=6"):
        k._fit_raw_feat(np.zeros(4, dtype=np.float32))
    rs_empty = MultiHopAttnReadSet(
        model_id="mh-fc", head_position=1, epoch=0, num_layers=2,
        endpoint_tokens={}, hop_nbr_tokens={}, hop_mem_tokens={},
    )
    ok, causes = validate_multihop_read_set(
        active_model_id="mh-fc", active_memories=[np.zeros(4, dtype=np.float32)],
        active_timestamps=[0.0], active_neighbors={}, read_set=rs_empty,
    )
    assert not ok and causes == ("memory",)


@pytest.mark.parametrize("policy", DURABLE_POLICIES)
def test_independent_budget_verifier_all_policies_and_tamper_detection(tmp_path: Path, policy: str) -> None:
    """verify_budget_accounting() matches measure_budget() exactly across all mutations
    and detects tampered/undercounted byte_length columns.
    """
    k = ToyKernel(memory_dim=4, feature_dim=4, seed=23)
    evs = make_random_stream(num_nodes=8, num_events=24, feature_dim=4, seed=55, allow_ties=False)
    db = tmp_path / f"bv_{policy}.sqlite"
    cfg = ServiceConfig(
        model_id=k.model_id, policy=policy, num_nodes=8, memory_dim=4, feature_dim=4,
        horizon_h=12, budget_b=32768, shard_size=4, checkpoint_interval=6,
        anchor_rollover_chunk=6, top_k=4,
    )
    svc, _ = ErasureService.create_or_open(db, k, cfg)
    for e in evs:
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        chk = svc.store.verify_budget_accounting(cfg.budget_b)
        assert chk["exact_match"] is True and chk["within_budget_raw"] is True, f"{policy} append pos={e.position}: {chk}"

    for idx in (16, 20, 22):
        svc.delete(f"d-{idx}", evs[idx].event_id)
        chk = svc.store.verify_budget_accounting(cfg.budget_b)
        assert chk["exact_match"] is True and chk["within_budget_raw"] is True, f"{policy} del idx={idx}: {chk}"

    # Tamper one fragment's cached byte_length downward -> verifier MUST catch undercount!
    svc.store.conn.execute("UPDATE fragments SET byte_length = MAX(0, byte_length - 100) WHERE fragment_id = (SELECT MIN(fragment_id) FROM fragments)")
    svc.store.conn.commit()
    bad = svc.store.verify_budget_accounting(cfg.budget_b)
    assert bad["exact_match"] is False and bad["undercount_detected"] is True
    assert bad["row_mismatches"]["fragments"] >= 1
    svc.close()


def test_hardened_agy_oracle_zero_imports_negative_pos_and_edge_type() -> None:
    src_path = Path("src/erasure/agy_oracle.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(m.startswith("erasure") for m in imported), f"Forbidden import in agy_oracle: {imported}"

    mem = np.zeros(4, dtype=np.float32)
    f = np.ones(4, dtype=np.float32)
    d_follow = canonical_node_digest(mem, 1.0, [{"position": -5, "event_id": "pre-5", "timestamp": 0.5, "neighbor_id": 1, "features": f, "edge_type": "follow"}])
    d_reply = canonical_node_digest(mem, 1.0, [{"position": -5, "event_id": "pre-5", "timestamp": 0.5, "neighbor_id": 1, "features": f, "edge_type": "reply"}])
    assert d_follow != d_reply


def test_load_full_feature_dataset_missing_raises_dataset_unavailable() -> None:
    with pytest.raises(DatasetUnavailableError):
        load_full_feature_dataset("definitely_nonexistent_dataset_xyz", data_dir="data", max_events=10)


def test_query_feat_digest_fail_closed_and_expected_match() -> None:
    """Non-'none' query_feat_digest must fail closed unless the exact expected digest
    is supplied, across both AttnReadSet and MultiHopAttnReadSet validators."""
    from erasure.tgn_attn import (
        ProperFrozenTGNKernel,
        ProperTGNModule,
        _sha_bytes,
        validate_attn_read_set,
    )

    configure_deterministic_cpu(seed=17, num_threads=1)
    evs = [
        Event(1, "e1", 1.0, 0, 1, np.array([0.5, -0.2, 0.3, 0.1], dtype=np.float32)),
        Event(2, "e2", 2.0, 1, 2, np.array([-0.3, 0.4, 0.2, 0.6], dtype=np.float32)),
    ]

    # --- L=1 Attn kernel ---
    amod = ProperTGNModule(
        raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
        attn_dim=8, hidden_dim=16, num_heads=2, dropout=0.0,
    )
    ak = ProperFrozenTGNKernel(amod, model_id="attn-qf")
    mems = [np.zeros(8, dtype=np.float32) for _ in range(3)]
    ts = [0.0] * 3
    nbrs: dict[int, list[NeighborEntry]] = {0: [], 1: [], 2: []}
    for ev in evs:
        ns, nd = ak.transition(
            ev,
            NodeState(mems[ev.source].copy(), ts[ev.source]),
            NodeState(mems[ev.destination].copy(), ts[ev.destination]),
        )
        mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
        mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy()))
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy()))
    qfeat = np.array([1.25, -0.75, 0.5, 0.25], dtype=np.float32)
    qf_digest = _sha_bytes(qfeat)
    _, _, _, ars = ak.score_with_attn(
        src_id=0, dst_id=2, all_memories=mems, all_timestamps=ts, all_neighbors=nbrs,
        query_timestamp=3.0, head_position=2, epoch=0, top_k=4, query_edge_feat=qfeat,
    )
    assert ars.query_feat_digest == qf_digest and qf_digest != "none"
    ok, causes = validate_attn_read_set(
        active_model_id=ak.model_id, active_memories=mems, active_timestamps=ts,
        active_neighbors=nbrs, read_set=ars,
    )
    assert not ok and causes == ("config",)
    ok, causes = validate_attn_read_set(
        active_model_id=ak.model_id, active_memories=mems, active_timestamps=ts,
        active_neighbors=nbrs, read_set=ars, expected_query_feat_digest=qf_digest,
    )
    assert ok and causes == ()
    ok, causes = validate_attn_read_set(
        active_model_id=ak.model_id, active_memories=mems, active_timestamps=ts,
        active_neighbors=nbrs, read_set=ars, expected_query_feat_digest="0" * 24,
    )
    assert not ok and causes == ("config",)

    # --- L=2 MultiHop kernel ---
    mmod = MultiHopTGNModule(
        raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
        msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, num_layers=2, dropout=0.0,
    )
    mk = MultiHopFrozenTGNKernel(mmod, model_id="mh-qf")
    m_mems, m_ts, m_nbrs = _replay_mh(mk, 3, evs, set(), top_k=4)
    _, _, _, mrs = mk.score_with_multihop_attn(
        src_id=0, dst_id=2, all_memories=m_mems, all_timestamps=m_ts, all_neighbors=m_nbrs,
        query_timestamp=3.0, head_position=2, epoch=0, top_k=4, query_edge_feat=qfeat,
    )
    assert mrs.query_feat_digest == qf_digest
    ok, causes = validate_multihop_read_set(
        active_model_id=mk.model_id, active_memories=m_mems, active_timestamps=m_ts,
        active_neighbors=m_nbrs, read_set=mrs, top_k=4,
    )
    assert not ok and causes == ("config",)
    ok, causes = validate_multihop_read_set(
        active_model_id=mk.model_id, active_memories=m_mems, active_timestamps=m_ts,
        active_neighbors=m_nbrs, read_set=mrs, top_k=4,
        expected_query_feat_digest=qf_digest,
    )
    assert ok and causes == ()
    ok, causes = validate_multihop_read_set(
        active_model_id=mk.model_id, active_memories=m_mems, active_timestamps=m_ts,
        active_neighbors=m_nbrs, read_set=mrs, top_k=4,
        expected_query_feat_digest="0" * 24,
    )
    assert not ok and causes == ("config",)

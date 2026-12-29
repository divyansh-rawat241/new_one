"""Phase 10 regression tests: TGN-A neighbor-memory attention read-set soundness & node erasure."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from erasure.service import ErasureService
from erasure.tgn import configure_deterministic_cpu
from erasure.tgn_attn import (
    ProperFrozenTGNKernel,
    ProperTGNModule,
    validate_attn_read_set,
)
from erasure.types import Event, NeighborEntry, NodeState, ServiceConfig


def _replay(kernel: ProperFrozenTGNKernel, num_nodes: int, prefix: list[Event], post: list[Event], del_eids: set[str], del_node: int | None = None):
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0] * num_nodes
    surv = []
    for ev in list(prefix) + sorted(post, key=lambda e: (e.timestamp, e.event_id)):
        if ev.event_id in del_eids or (del_node is not None and (ev.source == del_node or ev.destination == del_node)):
            continue
        surv.append(ev)
        ns, nd = kernel.transition(ev, NodeState(mems[ev.source].copy(), ts[ev.source]), NodeState(mems[ev.destination].copy(), ts[ev.destination]))
        mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
        mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
    for ev in reversed(surv):
        if len(nbrs[ev.source]) < 5:
            nbrs[ev.source].append(NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy()))
        if len(nbrs[ev.destination]) < 5:
            nbrs[ev.destination].append(NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy()))
    return mems, ts, nbrs


def test_tgna_endpoint_only_misses_neighbor_memory_and_extended_catches_it() -> None:
    """Proves B3: endpoint-only validation approves stale TGN-A read; nbr_mem_tokens blocks it."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = ProperTGNModule(raw_feature_dim=8, proj_feat_dim=8, memory_dim=8, time_dim=4, msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, dropout=0.0)
    k = ProperFrozenTGNKernel(mod, model_id="tgna-unit")
    # Build minimal graph: ev1=(A=0,B=1), ev2=(D=2,A=0). Delete ev1 -> D's own mem & edge unchanged, A's mem changes!
    ev1 = Event(1, "ab", 1.0, 0, 1, np.ones(8, dtype=np.float32))
    ev2 = Event(2, "da", 2.0, 2, 0, np.full(8, 0.5, dtype=np.float32))
    m0, t0, n0 = _replay(k, 4, [], [ev1, ev2], set())
    m1, t1, n1 = _replay(k, 4, [], [ev1, ev2], {"ab"})
    # Keep D=2's own memory identical in v1 to isolate pure neighbor-memory attention invalidation!
    m1[2] = m0[2].copy()
    t1[2] = t0[2]
    assert not np.array_equal(m0[0], m1[0]), "Expected neighbor A=0 memory to change when ev1 deleted"
    assert np.array_equal(m0[2], m1[2]), "Expected endpoint D=2 memory to stay identical"
    s0, _, _, rs0 = k.score_with_attn(src_id=2, dst_id=3, all_memories=m0, all_timestamps=t0, all_neighbors=n0, query_timestamp=3.0, head_position=2, epoch=0, top_k=5)
    s1, _, _, _ = k.score_with_attn(src_id=2, dst_id=3, all_memories=m1, all_timestamps=t1, all_neighbors=n1, query_timestamp=3.0, head_position=2, epoch=1, top_k=5)
    assert s0 != s1
    ok_old, _ = validate_attn_read_set(active_model_id=k.model_id, active_memories=m1, active_timestamps=t1, active_neighbors=n1, read_set=rs0, include_neighbor_memories=False)
    ok_new, causes = validate_attn_read_set(active_model_id=k.model_id, active_memories=m1, active_timestamps=t1, active_neighbors=n1, read_set=rs0, include_neighbor_memories=True)
    assert ok_old is True, "Expected endpoint-only validator to miss neighbor-memory mutation"
    assert ok_new is False and "neighbor_memory" in causes


def test_tgna_natural_unpatched_neighbor_memory_invalidation() -> None:
    """Non-synthetic unpatched graph: D interacts with A BEFORE ev1=(A,B) arrives.

    Deleting ev1 leaves D's memory and D's top-k neighborhood identical naturally
    (zero manual array patching!), yet A's memory changes and leaks into D's score.
    """
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = ProperTGNModule(raw_feature_dim=8, proj_feat_dim=8, memory_dim=8, time_dim=4, msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, dropout=0.0)
    k = ProperFrozenTGNKernel(mod, model_id="tgna-nat")
    ev1 = Event(1, "da", 1.0, 2, 0, np.full(8, 0.5, dtype=np.float32))
    ev2 = Event(2, "ab", 2.0, 0, 1, np.ones(8, dtype=np.float32))
    m0, t0, n0 = _replay(k, 4, [], [ev1, ev2], set())
    m1, t1, n1 = _replay(k, 4, [], [ev1, ev2], {"ab"})
    assert not np.array_equal(m0[0], m1[0])
    assert np.array_equal(m0[2], m1[2]) and t0[2] == t1[2]
    assert np.array_equal(m0[3], m1[3]) and t0[3] == t1[3]
    s0, _, _, rs0 = k.score_with_attn(src_id=2, dst_id=3, all_memories=m0, all_timestamps=t0, all_neighbors=n0, query_timestamp=3.0, head_position=2, epoch=0, top_k=5)
    s1, _, _, _ = k.score_with_attn(src_id=2, dst_id=3, all_memories=m1, all_timestamps=t1, all_neighbors=n1, query_timestamp=3.0, head_position=2, epoch=1, top_k=5)
    assert s0 != s1
    ok_old, _ = validate_attn_read_set(active_model_id=k.model_id, active_memories=m1, active_timestamps=t1, active_neighbors=n1, read_set=rs0, include_neighbor_memories=False)
    ok_new, causes = validate_attn_read_set(active_model_id=k.model_id, active_memories=m1, active_timestamps=t1, active_neighbors=n1, read_set=rs0, include_neighbor_memories=True)
    assert ok_old is True
    assert ok_new is False and "neighbor_memory" in causes


def test_tgna_atomic_node_erasure_matches_never_saw_node_replay() -> None:
    """Proves Part E: erasing a node and all incident edges within H matches replay without that node."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    mod = ProperTGNModule(raw_feature_dim=4, proj_feat_dim=4, memory_dim=4, time_dim=4, msg_dim=4, attn_dim=4, hidden_dim=8, num_heads=2, dropout=0.0)
    k = ProperFrozenTGNKernel(mod, model_id="tgna-nd")
    evs = [
        Event(1, "e1", 1.0, 0, 1, np.ones(4, dtype=np.float32)),
        Event(2, "e2", 2.0, 1, 2, np.full(4, 0.5, dtype=np.float32)),
        Event(3, "e3", 3.0, 0, 2, np.full(4, -0.5, dtype=np.float32)),
        Event(4, "e4", 4.0, 2, 3, np.full(4, 0.25, dtype=np.float32)),
    ]
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "nd.sqlite"
        cfg = ServiceConfig(model_id=k.model_id, policy="sparse_selective", num_nodes=4, memory_dim=4, feature_dim=4, horizon_h=10, budget_b=65536, shard_size=2, checkpoint_interval=2, top_k=5)
        sv, _ = ErasureService.create_or_open(db, k, cfg)
        for e in evs:
            sv.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        sv.delete("erase-node-0", ["e1", "e3"])
        sv.close()
        rsv, _ = ErasureService.create_or_open(db, k, cfg)
        snap = rsv.snapshot_state()
        rsv.close()
    m_ora, t_ora, n_ora = _replay(k, 4, [], evs, set(), del_node=0)
    assert np.all(snap.memories[0] == 0.0)
    for n in range(4):
        assert snap.memories[n].tobytes() == m_ora[n].tobytes()
        assert float(snap.timestamps[n]) == float(t_ora[n])
        assert [(e.position, e.event_id) for e in snap.neighbors.get(n, [])] == [(e.position, e.event_id) for e in n_ora.get(n, [])]

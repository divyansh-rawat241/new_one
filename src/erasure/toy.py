"""Deterministic toy transition kernel and canonical four-edge demo stream.

The toy model uses a clean nonlinear float32 update so that:
- Deleting A-B changes B's memory, which propagates to C via B-C and to D via C-D.
- The unrelated X-Y interaction is unaffected and its checkpoint shard can be reused.
- A recognizable synthetic event feature produces a clear score shift when resurrected.
"""

from __future__ import annotations

import numpy as np

from erasure.types import Event, NeighborEntry, NodeState, Probe

# Node indices for the KT example (A=0, B=1, C=2, D=3, X=4, Y=5)
NODE_A, NODE_B, NODE_C, NODE_D, NODE_X, NODE_Y = 0, 1, 2, 3, 4, 5
NODE_NAMES = {
    NODE_A: "A",
    NODE_B: "B",
    NODE_C: "C",
    NODE_D: "D",
    NODE_X: "X",
    NODE_Y: "Y",
}


class ToyKernel:
    """Fast deterministic float32 transition kernel for unit, oracle, and crash tests."""

    def __init__(self, memory_dim: int = 4, feature_dim: int = 4, seed: int = 7) -> None:
        self.memory_dim = memory_dim
        self.feature_dim = feature_dim
        self.seed = seed
        self.model_id = f"toy-v1-m{memory_dim}-f{feature_dim}-s{seed}"
        rng = np.random.default_rng(seed)
        self._w_self = rng.normal(0.0, 0.35, size=(memory_dim, memory_dim)).astype(np.float32)
        self._w_other = rng.normal(0.0, 0.35, size=(memory_dim, memory_dim)).astype(np.float32)
        self._w_feat = rng.normal(0.0, 0.50, size=(memory_dim, feature_dim)).astype(np.float32)
        self._w_score = rng.normal(0.0, 0.40, size=(memory_dim,)).astype(np.float32)
        self._w_nbr = rng.normal(0.0, 0.30, size=(feature_dim,)).astype(np.float32)

    def _update_endpoint(
        self,
        self_state: NodeState,
        other_state: NodeState,
        event: Event,
        direction: float,
    ) -> NodeState:
        dt = float(max(0.0, event.timestamp - self_state.last_timestamp))
        decay = np.float32(1.0 / (1.0 + 0.05 * dt))
        pre = (
            decay * (self._w_self @ self_state.memory)
            + np.float32(0.8) * (self._w_other @ other_state.memory)
            + np.float32(direction) * (self._w_feat @ event.features)
        )
        new_mem = np.tanh(np.float32(0.65) * self_state.memory + pre).astype(np.float32)
        return NodeState(memory=new_mem, last_timestamp=float(event.timestamp))

    def transition(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
    ) -> tuple[NodeState, NodeState]:
        # Both endpoints strictly read pre-event states before writing either.
        new_src = self._update_endpoint(pre_src, pre_dst, event, direction=1.0)
        new_dst = self._update_endpoint(pre_dst, pre_src, event, direction=-1.0)
        return new_src, new_dst

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        dot = float(np.dot(src_state.memory, dst_state.memory))
        proj = float(np.dot(self._w_score, src_state.memory + dst_state.memory))
        nbr_term = 0.0
        for weight, nbrs in ((1.0, src_neighbors), (1.0, dst_neighbors)):
            for rank, entry in enumerate(nbrs):
                dt = max(0.0, query_timestamp - entry.timestamp)
                recency = 1.0 / (1.0 + 0.1 * dt + 0.5 * rank)
                nbr_term += weight * recency * float(np.dot(self._w_nbr, entry.features))
        raw = dot + 0.5 * proj + 0.35 * nbr_term
        # Clamp to avoid overflow in exp
        raw = max(-30.0, min(30.0, raw))
        return float(1.0 / (1.0 + np.exp(-raw)))


def make_kt_demo_stream(feature_dim: int = 4) -> tuple[list[Event], Event, list[Probe]]:
    """Build the canonical A-B, B-C, X-Y, C-D stream with a strong target feature.

    Returns (all_events, target_event, probes).
    """
    target_feat = np.full(feature_dim, 2.5, dtype=np.float32)  # unmistakable signal
    normal_bc = np.array([0.3, -0.2, 0.4, 0.1][:feature_dim], dtype=np.float32)
    normal_xy = np.array([-0.5, 0.6, -0.1, 0.2][:feature_dim], dtype=np.float32)
    normal_cd = np.array([0.2, 0.3, -0.3, 0.5][:feature_dim], dtype=np.float32)

    if feature_dim > 4:
        normal_bc = np.pad(normal_bc, (0, feature_dim - 4))
        normal_xy = np.pad(normal_xy, (0, feature_dim - 4))
        normal_cd = np.pad(normal_cd, (0, feature_dim - 4))

    events = [
        Event(1, "ev-0001-AB", 1.0, NODE_A, NODE_B, target_feat, is_post_deploy=True),
        Event(2, "ev-0002-BC", 2.0, NODE_B, NODE_C, normal_bc, is_post_deploy=True),
        Event(3, "ev-0003-XY", 3.0, NODE_X, NODE_Y, normal_xy, is_post_deploy=True),
        Event(4, "ev-0004-CD", 4.0, NODE_C, NODE_D, normal_cd, is_post_deploy=True),
    ]
    probes = [
        Probe(NODE_A, NODE_B, 5.0),
        Probe(NODE_B, NODE_C, 5.0),
        Probe(NODE_C, NODE_D, 5.0),
        Probe(NODE_X, NODE_Y, 5.0),
    ]
    return events, events[0], probes


def make_random_stream(
    num_nodes: int = 12,
    num_events: int = 40,
    feature_dim: int = 4,
    seed: int = 0,
    *,
    start_position: int = 1,
    is_post_deploy: bool = True,
    allow_ties: bool = True,
    start_time: float = 1.0,
) -> list[Event]:
    """Generate a deterministic synthetic event stream with optional timestamp ties."""
    rng = np.random.default_rng(seed)
    events: list[Event] = []
    t = start_time
    for i in range(num_events):
        if allow_ties and i > 0 and rng.random() < 0.2:
            pass  # keep same timestamp to test tie-breaking
        else:
            t += float(rng.uniform(0.1, 2.0))
        src = int(rng.integers(0, num_nodes))
        dst = int(rng.integers(0, num_nodes - 1))
        if dst >= src:
            dst += 1
        feat = rng.normal(0.0, 0.8, size=(feature_dim,)).astype(np.float32)
        pos = start_position + i
        eid = f"ev-{pos:06d}" if pos > 0 else f"pre-{abs(pos):06d}"
        events.append(Event(pos, eid, t, src, dst, feat, is_post_deploy=is_post_deploy))
    return events

"""Independent chronological replay oracle, state comparator, and full-replay planner."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from erasure.events import build_neighbors_from_events
from erasure.store import FaultHook, SQLiteStore
from erasure.types import (
    Event,
    NodeState,
    Probe,
    RepairMetrics,
    ServiceConfig,
    StateSnapshot,
    TransitionKernel,
)


def replay_oracle(
    kernel: TransitionKernel,
    *,
    num_nodes: int,
    prefix_events: list[Event],
    post_events: list[Event],
    deleted_ids: set[str] | frozenset[str],
    head_position: int,
    top_k: int,
    probes: list[Probe] | None = None,
    epoch: int = 0,
    initial_memories: np.ndarray | None = None,
    initial_timestamps: np.ndarray | None = None,
) -> StateSnapshot:
    """Independent reference interpreter over immutable event traces.

    Deliberately does NOT touch SQLiteStore, checkpoints, manifests, or repair planners.
    """
    memories = (
        np.array(initial_memories, dtype=np.float32, copy=True)
        if initial_memories is not None
        else np.zeros((num_nodes, kernel.memory_dim), dtype=np.float32)
    )
    timestamps = (
        np.array(initial_timestamps, dtype=np.float64, copy=True)
        if initial_timestamps is not None
        else np.zeros((num_nodes,), dtype=np.float64)
    )

    ordered_prefix = sorted(prefix_events, key=lambda e: (e.timestamp, e.event_id))
    ordered_post = sorted(
        (e for e in post_events if e.position <= head_position),
        key=lambda e: e.position,
    )

    for ev in ordered_prefix:
        pre_src = NodeState(memory=memories[ev.source].copy(), last_timestamp=float(timestamps[ev.source]))
        pre_dst = NodeState(
            memory=memories[ev.destination].copy(), last_timestamp=float(timestamps[ev.destination])
        )
        new_src, new_dst = kernel.transition(ev, pre_src, pre_dst)
        memories[ev.source] = new_src.memory
        timestamps[ev.source] = new_src.last_timestamp
        memories[ev.destination] = new_dst.memory
        timestamps[ev.destination] = new_dst.last_timestamp

    for ev in ordered_post:
        if ev.event_id in deleted_ids:
            continue
        pre_src = NodeState(memory=memories[ev.source].copy(), last_timestamp=float(timestamps[ev.source]))
        pre_dst = NodeState(
            memory=memories[ev.destination].copy(), last_timestamp=float(timestamps[ev.destination])
        )
        new_src, new_dst = kernel.transition(ev, pre_src, pre_dst)
        memories[ev.source] = new_src.memory
        timestamps[ev.source] = new_src.last_timestamp
        memories[ev.destination] = new_dst.memory
        timestamps[ev.destination] = new_dst.last_timestamp

    combined = ordered_prefix + [e for e in ordered_post if e.event_id not in deleted_ids]
    neighbors = build_neighbors_from_events(
        combined,
        num_nodes=num_nodes,
        cut=head_position,
        top_k=top_k,
    )

    scores: dict[tuple[int, int, float], float] = {}
    if probes:
        for p in probes:
            s_state = NodeState(memory=memories[p.source].copy(), last_timestamp=float(timestamps[p.source]))
            d_state = NodeState(
                memory=memories[p.destination].copy(), last_timestamp=float(timestamps[p.destination])
            )
            val = kernel.score(
                s_state,
                d_state,
                neighbors.get(p.source, []),
                neighbors.get(p.destination, []),
                p.timestamp,
            )
            scores[(p.source, p.destination, p.timestamp)] = val

    return StateSnapshot(
        memories=memories,
        timestamps=timestamps,
        neighbors=neighbors,
        probe_scores=scores,
        head_position=head_position,
        epoch=epoch,
    )


@dataclass
class ComparisonResult:
    """Exactness diff between a candidate serving state and the replay oracle."""

    exact_match: bool
    memory_byte_mismatches: int
    timestamp_mismatches: int
    neighbor_mismatches: int
    max_memory_abs_diff: float
    max_score_abs_diff: float
    details: list[str] = field(default_factory=list)


def compare_states(
    actual: StateSnapshot,
    expected: StateSnapshot,
    *,
    score_tol: float = 0.0,
) -> ComparisonResult:
    """Compare memory bytes, timestamps, ordered neighbor IDs/features, and probe scores."""
    details: list[str] = []

    if actual.memories.shape != expected.memories.shape or actual.timestamps.shape != expected.timestamps.shape:
        return ComparisonResult(
            exact_match=False,
            memory_byte_mismatches=actual.memories.size,
            timestamp_mismatches=actual.timestamps.size,
            neighbor_mismatches=len(expected.neighbors),
            max_memory_abs_diff=float("inf"),
            max_score_abs_diff=float("inf"),
            details=["Memory or timestamp shape differs from the reference"],
        )

    mem_mismatches = 0
    for n in range(actual.memories.shape[0]):
        if actual.memories[n].tobytes() != expected.memories[n].tobytes():
            mem_mismatches += 1
            if len(details) < 5:
                diff = float(np.max(np.abs(actual.memories[n] - expected.memories[n])))
                details.append(f"node {n} memory byte mismatch (max_diff={diff:.3e})")

    max_mem_diff = float(np.max(np.abs(actual.memories - expected.memories))) if actual.memories.size else 0.0

    ts_mismatches = 0
    for n in range(actual.timestamps.shape[0]):
        if np.float64(actual.timestamps[n]).tobytes() != np.float64(expected.timestamps[n]).tobytes():
            ts_mismatches += 1
            if len(details) < 5:
                details.append(
                    f"node {n} timestamp mismatch: {actual.timestamps[n]} != {expected.timestamps[n]}"
                )

    nbr_mismatches = 0
    all_nodes = sorted(set(actual.neighbors.keys()) | set(expected.neighbors.keys()))
    for n in all_nodes:
        a_list = [e.to_comparable_tuple() for e in actual.neighbors.get(n, [])]
        e_list = [e.to_comparable_tuple() for e in expected.neighbors.get(n, [])]
        if a_list != e_list:
            nbr_mismatches += 1
            if len(details) < 5:
                details.append(
                    f"node {n} neighbor mismatch: "
                    f"actual={[(t[0], t[3]) for t in a_list]} != expected={[(t[0], t[3]) for t in e_list]}"
                )

    actual_probes, expected_probes = set(actual.probe_scores), set(expected.probe_scores)
    score_mismatches = len(actual_probes ^ expected_probes)
    max_score_diff = float("inf") if score_mismatches else 0.0
    if score_mismatches and len(details) < 5:
        details.append(f"Probe key mismatch: {score_mismatches} missing or unexpected scores")
    common_probes = actual_probes & expected_probes
    for key in sorted(common_probes):
        d = abs(actual.probe_scores[key] - expected.probe_scores[key])
        if not np.isfinite(d):
            d = float("inf")
        if d > max_score_diff:
            max_score_diff = d
        if d > score_tol:
            score_mismatches += 1
            if len(details) < 5:
                details.append(
                    f"probe {key} score mismatch: {actual.probe_scores[key]:.8f} != {expected.probe_scores[key]:.8f}"
                )

    if actual.head_position != expected.head_position and len(details) < 5:
        details.append(f"Head mismatch: {actual.head_position} != {expected.head_position}")
    exact = (
        actual.head_position == expected.head_position
        and mem_mismatches == 0
        and ts_mismatches == 0
        and nbr_mismatches == 0
        and score_mismatches == 0
    )
    return ComparisonResult(
        exact_match=exact,
        memory_byte_mismatches=mem_mismatches,
        timestamp_mismatches=ts_mismatches,
        neighbor_mismatches=nbr_mismatches,
        max_memory_abs_diff=max_mem_diff,
        max_score_abs_diff=max_score_diff,
        details=details,
    )


def replay_events_in_memory(
    kernel: TransitionKernel,
    start_memories: np.ndarray,
    start_timestamps: np.ndarray,
    events: list[Event],
    *,
    omit_positions: set[int] | None = None,
    fault_hook: FaultHook | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deterministic sequential replay helper returning (memories, timestamps, neural_updates)."""
    memories = np.array(start_memories, dtype=np.float32, copy=True)
    timestamps = np.array(start_timestamps, dtype=np.float64, copy=True)
    omit = omit_positions or set()
    updates = 0
    mid = max(1, len(events) // 2)

    for idx, ev in enumerate(events):
        if fault_hook is not None and idx == mid:
            fault_hook("during_prepare")
        if ev.position in omit:
            continue
        pre_src = NodeState(memory=memories[ev.source].copy(), last_timestamp=float(timestamps[ev.source]))
        pre_dst = NodeState(
            memory=memories[ev.destination].copy(), last_timestamp=float(timestamps[ev.destination])
        )
        new_src, new_dst = kernel.transition(ev, pre_src, pre_dst)
        memories[ev.source] = new_src.memory
        timestamps[ev.source] = new_src.last_timestamp
        memories[ev.destination] = new_dst.memory
        timestamps[ev.destination] = new_dst.last_timestamp
        updates += 1

    return memories, timestamps, updates


def select_best_checkpoint_before(
    store: SQLiteStore,
    target_pos: int,
    anchor_cut: int,
    anchor_manifest_id: int | None,
) -> tuple[int, int]:
    """Return (manifest_id, cut) for the newest valid checkpoint strictly before target_pos."""
    best_id = anchor_manifest_id
    best_cut = anchor_cut
    for m in store.list_valid_manifests(kind="checkpoint"):
        if anchor_cut < m.cut < target_pos and m.cut >= best_cut:
            best_id = m.manifest_id
            best_cut = m.cut
    if best_id is None:
        raise RuntimeError("No valid anchor manifest available for replay")
    return best_id, best_cut


def plan_full_replay(
    store: SQLiteStore,
    kernel: TransitionKernel,
    config: ServiceConfig,
    *,
    target_positions: set[int],
    head_position: int,
    anchor_cut: int,
    anchor_manifest_id: int,
    fault_hook: FaultHook | None = None,
    fallback_reason: str | None = None,
    reuse_unchanged_shards: bool = False,
    old_head_manifest_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], RepairMetrics]:
    """Compute repaired state at head_position via full replay from closest safe checkpoint."""
    earliest = min(target_positions)
    ckpt_id, ckpt_cut = select_best_checkpoint_before(
        store, earliest, anchor_cut, anchor_manifest_id
    )
    start_mem, start_ts, bytes_loaded = store.load_manifest_state(ckpt_id, config)
    events = store.read_range(ckpt_cut + 1, head_position)
    repaired_mem, repaired_ts, updates = replay_events_in_memory(
        kernel,
        start_mem,
        start_ts,
        events,
        omit_positions=target_positions,
        fault_hook=fault_hook,
    )

    reuse_map: dict[int, int] = {}
    if reuse_unchanged_shards and old_head_manifest_id is not None:
        # Compare bytes per shard against old head for exact deduplication (ablation).
        old_frag_map = store.get_manifest_fragment_map(old_head_manifest_id)
        for sid, fid in old_frag_map.items():
            start, end = config.shard_bounds(sid)
            om, ots, blen = store.load_shard_from_manifest(old_head_manifest_id, sid, config)
            bytes_loaded += blen
            if (
                repaired_mem[start:end].tobytes() == om.tobytes()
                and repaired_ts[start:end].tobytes() == ots.tobytes()
            ):
                reuse_map[sid] = fid

    peak_transient = repaired_mem.nbytes + repaired_ts.nbytes + start_mem.nbytes + start_ts.nbytes
    metrics = RepairMetrics(
        policy=config.policy,
        neural_updates=updates,
        events_scanned=len(events),
        affected_nodes=config.num_nodes,
        states_reused=0,
        states_recomputed=updates * 2,
        bytes_loaded=bytes_loaded,
        peak_transient_bytes=peak_transient,
        fallback_reason=fallback_reason,
    )
    return repaired_mem, repaired_ts, reuse_map, metrics

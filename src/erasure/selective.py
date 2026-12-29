"""Sparse node-shard selective checkpoint repair with iterative resolution and replay fallback."""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass

import numpy as np

from erasure.replay import plan_full_replay
from erasure.store import FaultHook, SQLiteStore
from erasure.types import (
    Event,
    NodeState,
    RepairMetrics,
    ServiceConfig,
    TransitionKernel,
)


@dataclass
class _LazySnapshotReader:
    """Lazily loads and caches shard fragments from a single manifest."""

    store: SQLiteStore
    manifest_id: int
    cut: int
    config: ServiceConfig
    _shards: dict[int, tuple[np.ndarray, np.ndarray]]
    bytes_loaded: int = 0

    def get_node(self, node_id: int) -> NodeState:
        sid = self.config.shard_of(node_id)
        if sid not in self._shards:
            smem, sts, blen = self.store.load_shard_from_manifest(
                self.manifest_id, sid, self.config
            )
            self._shards[sid] = (smem, sts)
            self.bytes_loaded += blen
        start, _ = self.config.shard_bounds(sid)
        offset = node_id - start
        smem, sts = self._shards[sid]
        return NodeState(memory=smem[offset].copy(), last_timestamp=float(sts[offset]))

    def get_shard_arrays(self, shard_id: int) -> tuple[np.ndarray, np.ndarray]:
        if shard_id not in self._shards:
            smem, sts, blen = self.store.load_shard_from_manifest(
                self.manifest_id, shard_id, self.config
            )
            self._shards[shard_id] = (smem, sts)
            self.bytes_loaded += blen
        return self._shards[shard_id]


def compute_forward_affected_set(
    events: list[Event],
    target_positions: set[int],
) -> tuple[dict[int, int], int]:
    """Scan events in ascending position order and compute first affected position per node.

    Returns (first_affected_pos_map, events_scanned).
    """
    first_affected: dict[int, int] = {}
    scanned = 0
    for ev in events:
        scanned += 1
        if ev.position in target_positions:
            first_affected.setdefault(ev.source, ev.position)
            first_affected.setdefault(ev.destination, ev.position)
        elif ev.source in first_affected or ev.destination in first_affected:
            first_affected.setdefault(ev.source, ev.position)
            first_affected.setdefault(ev.destination, ev.position)
    return first_affected, scanned


def plan_selective_repair(
    store: SQLiteStore,
    kernel: TransitionKernel,
    config: ServiceConfig,
    *,
    target_positions: set[int],
    head_position: int,
    anchor_cut: int,
    anchor_manifest_id: int,
    old_head_manifest_id: int | None,
    fault_hook: FaultHook | None = None,
    base_memories: np.ndarray | None = None,
    base_timestamps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], RepairMetrics]:
    """Repair head state using dependency-aware sparse checkpoint reuse.

    Falls back to full replay (charging all work already spent) if:
    - old_head_manifest_id is unavailable (tight budget omitted previous head snapshot), or
    - work_limit is exceeded during forward scan or dependency resolution.
    """
    if old_head_manifest_id is None:
        return plan_full_replay(
            store,
            kernel,
            config,
            target_positions=target_positions,
            head_position=head_position,
            anchor_cut=anchor_cut,
            anchor_manifest_id=anchor_manifest_id,
            fault_hook=fault_hook,
            fallback_reason="missing_head_manifest",
            reuse_unchanged_shards=False,
        )

    earliest = min(target_positions)
    t_scan0 = time.perf_counter()
    forward_events = store.read_range(earliest, head_position)
    first_affected, scanned = compute_forward_affected_set(forward_events, target_positions)
    forward_scan_ms = (time.perf_counter() - t_scan0) * 1000.0

    if fault_hook is not None:
        fault_hook("during_prepare")

    # Early work-limit check after forward scan
    if scanned > config.work_limit:
        mem, ts, reuse, fb_metrics = plan_full_replay(
            store,
            kernel,
            config,
            target_positions=target_positions,
            head_position=head_position,
            anchor_cut=anchor_cut,
            anchor_manifest_id=anchor_manifest_id,
            fault_hook=None,
            fallback_reason="work_limit",
            reuse_unchanged_shards=True,
            old_head_manifest_id=old_head_manifest_id,
        )
        return mem, ts, reuse, RepairMetrics(
            policy=config.policy,
            neural_updates=fb_metrics.neural_updates,
            events_scanned=scanned + fb_metrics.events_scanned,
            affected_nodes=len(first_affected),
            states_reused=fb_metrics.states_reused,
            states_recomputed=fb_metrics.states_recomputed,
            bytes_loaded=fb_metrics.bytes_loaded,
            peak_transient_bytes=fb_metrics.peak_transient_bytes,
            fallback_reason="work_limit",
            work_limit_exceeded=True,
        )

    # Set up lazy readers for anchor, old head, and valid intermediate checkpoints
    anchor_reader = _LazySnapshotReader(store, anchor_manifest_id, anchor_cut, config, {})
    old_head_reader = _LazySnapshotReader(store, old_head_manifest_id, head_position, config, {})
    old_head_frag_map = store.get_manifest_fragment_map(old_head_manifest_id)

    ckpt_infos = [
        m for m in store.list_valid_manifests(kind="checkpoint")
        if anchor_cut < m.cut < head_position
    ]
    ckpt_infos.sort(key=lambda m: m.cut)
    ckpt_cuts = [m.cut for m in ckpt_infos]
    ckpt_readers = [
        _LazySnapshotReader(store, m.manifest_id, m.cut, config, {})
        for m in ckpt_infos
    ]

    # Caches
    last_surviving_cache: dict[tuple[int, int], int | None] = {}
    event_cache: dict[int, Event] = {}
    for ev in forward_events:
        if ev.position not in target_positions:
            event_cache[ev.position] = ev
    computed_event: dict[int, tuple[NodeState, NodeState]] = {}
    resolved_node_at_p: dict[tuple[int, int], NodeState] = {}

    neural_updates = 0
    states_reused = 0
    states_recomputed = 0
    work_steps = scanned

    def _last_surviving(node_id: int, cut: int) -> int | None:
        if cut <= anchor_cut:
            return None
        key = (node_id, cut)
        if key in last_surviving_cache:
            return last_surviving_cache[key]
        # Note: target_positions are still in SQLite until commit, so step backward past any deleted target.
        cur_cut = cut
        while cur_cut > anchor_cut:
            pos = store.last_before(node_id, cur_cut, min_position=anchor_cut + 1)
            if pos is None:
                last_surviving_cache[key] = None
                return None
            if pos in target_positions:
                cur_cut = pos - 1
                continue
            last_surviving_cache[key] = pos
            return pos
        last_surviving_cache[key] = None
        return None

    def _get_event(pos: int) -> Event:
        ev = event_cache.get(pos)
        if ev is None:
            loaded = store.get_event_by_position(pos)
            if loaded is None:
                raise RuntimeError(f"Expected surviving event at position {pos} missing from store")
            event_cache[pos] = loaded
            ev = loaded
        return ev

    def _try_safe_checkpoint(node_id: int, latest_p: int, cut: int) -> NodeState | None:
        """Return safe old-generation state if a valid cut q in [latest_p, cut] precedes first_affected[node_id]."""
        aff_pos = first_affected.get(node_id)
        # If node is completely unaffected, old_head answers directly whenever latest_p is also its latest event at head.
        if aff_pos is None:
            if cut == head_position or _last_surviving(node_id, head_position) == latest_p:
                return old_head_reader.get_node(node_id)
        # Find newest checkpoint cut q <= cut strictly before first_affected[node_id]
        upper_cut = cut
        if aff_pos is not None and upper_cut >= aff_pos:
            upper_cut = aff_pos - 1
        if upper_cut < latest_p or not ckpt_cuts:
            return None
        idx = bisect.bisect_right(ckpt_cuts, upper_cut) - 1
        if idx >= 0 and ckpt_cuts[idx] >= latest_p:
            return ckpt_readers[idx].get_node(node_id)
        return None

    def _resolve_iterative(root_node: int, root_cut: int) -> NodeState | None:
        """Two-phase iterative topological DAG resolution (strictly O(needed), zero recursion).

        Phase 1 discovers all required surviving event positions using a visited set.
        Phase 2 evaluates them in strictly ascending position order so every dependency
        is guaranteed to be ready before its consumer, and each event is computed once.
        """
        nonlocal neural_updates, states_reused, states_recomputed, work_steps

        root_p = _last_surviving(root_node, root_cut)
        if root_p is None:
            states_reused += 1
            return anchor_reader.get_node(root_node)

        cached = resolved_node_at_p.get((root_node, root_p))
        if cached is not None:
            states_reused += 1
            return cached

        safe = _try_safe_checkpoint(root_node, root_p, root_cut)
        if safe is not None:
            resolved_node_at_p[(root_node, root_p)] = safe
            states_reused += 1
            return safe

        # Phase 1: discover required event positions (DAG traversal stopped at safe ckpts/anchor/cache)
        needed: set[int] = set()
        frontier: list[int] = [root_p]
        needed.add(root_p)

        while frontier:
            work_steps += 1
            if work_steps > config.work_limit:
                return None

            pos = frontier.pop()
            if pos in computed_event:
                continue

            ev = _get_event(pos)
            pre_cut = pos - 1
            for nid in (ev.source, ev.destination):
                dep_p = _last_surviving(nid, pre_cut)
                if dep_p is None:
                    continue
                if (nid, dep_p) in resolved_node_at_p:
                    continue
                safe_dep = _try_safe_checkpoint(nid, dep_p, pre_cut)
                if safe_dep is not None:
                    resolved_node_at_p[(nid, dep_p)] = safe_dep
                    states_reused += 1
                    continue
                if dep_p not in computed_event and dep_p not in needed:
                    needed.add(dep_p)
                    frontier.append(dep_p)

        # Phase 2: evaluate in ascending position order (exact topological order)
        for pos in sorted(needed):
            if pos in computed_event:
                continue
            work_steps += 1
            if work_steps > config.work_limit:
                return None

            ev = _get_event(pos)
            pre_cut = pos - 1
            pre_states: list[NodeState] = []
            for nid in (ev.source, ev.destination):
                dep_p = _last_surviving(nid, pre_cut)
                if dep_p is None:
                    pre_states.append(anchor_reader.get_node(nid))
                    states_reused += 1
                elif (nid, dep_p) in resolved_node_at_p:
                    pre_states.append(resolved_node_at_p[(nid, dep_p)])
                else:
                    # Guaranteed computed in an earlier iteration of sorted(needed)
                    dep_ev = _get_event(dep_p)
                    out_s, out_d = computed_event[dep_p]
                    st_val = out_s if dep_ev.source == nid else out_d
                    resolved_node_at_p[(nid, dep_p)] = st_val
                    pre_states.append(st_val)

            new_src, new_dst = kernel.transition(ev, pre_states[0], pre_states[1])
            computed_event[pos] = (new_src, new_dst)
            resolved_node_at_p[(ev.source, pos)] = new_src
            resolved_node_at_p[(ev.destination, pos)] = new_dst
            neural_updates += 1
            states_recomputed += 2

        root_ev = _get_event(root_p)
        out_src, out_dst = computed_event[root_p]
        result = out_src if root_ev.source == root_node else out_dst
        resolved_node_at_p[(root_node, root_p)] = result
        return result

    # Group affected nodes by shard
    affected_by_shard: dict[int, list[int]] = {}
    for nid in first_affected:
        affected_by_shard.setdefault(config.shard_of(nid), []).append(nid)

    repaired_mem = (
        np.array(base_memories, dtype=np.float32, copy=True)
        if base_memories is not None
        else np.zeros((config.num_nodes, config.memory_dim), dtype=np.float32)
    )
    repaired_ts = (
        np.array(base_timestamps, dtype=np.float64, copy=True)
        if base_timestamps is not None
        else np.zeros((config.num_nodes,), dtype=np.float64)
    )
    reuse_map: dict[int, int] = {}
    t_recon0 = time.perf_counter()

    for sid in range(config.num_shards()):
        start, end = config.shard_bounds(sid)
        if sid not in affected_by_shard:
            # Clean shard: reuse exact fragment ID from old head without rewriting or decoding!
            if sid in old_head_frag_map:
                reuse_map[sid] = old_head_frag_map[sid]
            if base_memories is None or base_timestamps is None:
                smem, sts = old_head_reader.get_shard_arrays(sid)
                repaired_mem[start:end] = smem
                repaired_ts[start:end] = sts
            states_reused += end - start
        else:
            # Mixed shard: copy unaffected rows from live base (or old head), reconstruct affected rows
            if base_memories is None or base_timestamps is None:
                smem, sts = old_head_reader.get_shard_arrays(sid)
                repaired_mem[start:end] = smem
                repaired_ts[start:end] = sts
            affected_set = set(affected_by_shard[sid])
            for nid in range(start, end):
                if nid not in affected_set:
                    states_reused += 1
                    continue
                new_state = _resolve_iterative(nid, head_position)
                if new_state is None:
                    # Work limit exceeded: fall back to full replay and charge prior work
                    total_bytes_so_far = (
                        anchor_reader.bytes_loaded
                        + old_head_reader.bytes_loaded
                        + sum(r.bytes_loaded for r in ckpt_readers)
                    )
                    fb_mem, fb_ts, fb_reuse, fb_metrics = plan_full_replay(
                        store,
                        kernel,
                        config,
                        target_positions=target_positions,
                        head_position=head_position,
                        anchor_cut=anchor_cut,
                        anchor_manifest_id=anchor_manifest_id,
                        fault_hook=None,
                        fallback_reason="work_limit",
                        reuse_unchanged_shards=True,
                        old_head_manifest_id=old_head_manifest_id,
                    )
                    return fb_mem, fb_ts, fb_reuse, RepairMetrics(
                        policy=config.policy,
                        neural_updates=neural_updates + fb_metrics.neural_updates,
                        events_scanned=scanned + fb_metrics.events_scanned,
                        affected_nodes=len(first_affected),
                        states_reused=states_reused + fb_metrics.states_reused,
                        states_recomputed=states_recomputed + fb_metrics.states_recomputed,
                        bytes_loaded=total_bytes_so_far + fb_metrics.bytes_loaded,
                        peak_transient_bytes=max(
                            fb_metrics.peak_transient_bytes,
                            repaired_mem.nbytes + repaired_ts.nbytes + len(computed_event) * (config.memory_dim * 8 + 16),
                        ),
                        fallback_reason="work_limit",
                        work_limit_exceeded=True,
                    )
                repaired_mem[nid] = new_state.memory
                repaired_ts[nid] = new_state.last_timestamp

    reconstruct_ms = (time.perf_counter() - t_recon0) * 1000.0
    total_bytes_loaded = (
        anchor_reader.bytes_loaded
        + old_head_reader.bytes_loaded
        + sum(r.bytes_loaded for r in ckpt_readers)
    )
    peak_transient = (
        repaired_mem.nbytes
        + repaired_ts.nbytes
        + len(computed_event) * (config.memory_dim * 8 + 16)
        + len(resolved_node_at_p) * (config.memory_dim * 4 + 8)
    )
    metrics = RepairMetrics(
        policy=config.policy,
        neural_updates=neural_updates,
        events_scanned=scanned,
        affected_nodes=len(first_affected),
        states_reused=states_reused,
        states_recomputed=states_recomputed,
        fragments_reused=len(reuse_map),
        fragments_written=config.num_shards() - len(reuse_map),
        bytes_loaded=total_bytes_loaded,
        peak_transient_bytes=peak_transient,
        fallback_reason=None,
        forward_scan_ms=forward_scan_ms,
        reconstruct_ms=reconstruct_ms,
    )
    return repaired_mem, repaired_ts, reuse_map, metrics

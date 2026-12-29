"""LateGraph-style dense rolling journal adaptation under matched durability and budget B.

Stores explicit (pre_src, pre_dst, post_src, post_dst) node state records for each admitted
post-deployment event inside the same SQLite database and counts all journal + index bytes
against B.

On deletion:
- If the earliest target is covered by the retained rolling journal (and no entry is missing),
  scan forward from the earliest target, propagate affected nodes, and recompute ONLY events
  touching at least one affected node (reading unaffected partners' pre-states directly from
  the journal). Update affected journal entries atomically inside the commit transaction.
- Otherwise (journal evicted under tight B, or work limit exceeded), fall back to full replay
  from the closest valid checkpoint/anchor and record the fallback reason.
"""

from __future__ import annotations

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


@dataclass(frozen=True)
class JournalUpdate:
    event: Event
    pre_src: NodeState
    pre_dst: NodeState
    post_src: NodeState
    post_dst: NodeState


def plan_dense_journal_repair(
    store: SQLiteStore,
    kernel: TransitionKernel,
    config: ServiceConfig,
    *,
    target_positions: set[int],
    head_position: int,
    anchor_cut: int,
    anchor_manifest_id: int,
    old_head_manifest_id: int | None,
    journal_min_cut: int | None,
    fault_hook: FaultHook | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], list[JournalUpdate], RepairMetrics]:
    """Repair using persisted dense pre/post-state rolling journal.

    Returns (repaired_mem, repaired_ts, reuse_map, journal_updates_to_commit, metrics).
    """
    earliest = min(target_positions)

    # Check if journal covers [earliest, head_position]
    if journal_min_cut is None or earliest < journal_min_cut:
        mem, ts, reuse, fb_metrics = plan_full_replay(
            store,
            kernel,
            config,
            target_positions=target_positions,
            head_position=head_position,
            anchor_cut=anchor_cut,
            anchor_manifest_id=anchor_manifest_id,
            fault_hook=fault_hook,
            fallback_reason="journal_evicted",
            reuse_unchanged_shards=False,
        )
        return mem, ts, reuse, [], fb_metrics

    if old_head_manifest_id is None:
        mem, ts, reuse, fb_metrics = plan_full_replay(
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
        return mem, ts, reuse, [], fb_metrics

    events = store.read_range(earliest, head_position)
    journal_records = store.read_journal_range(earliest, head_position, config.memory_dim)
    active_epoch = store.get_service_state().active_epoch

    # Verify journal completeness and epoch/timestamp integrity over the repair span
    bytes_loaded = 0
    for ev in events:
        record = journal_records.get(ev.position)
        fb_corrupt: str | None = None
        if record is None or (record.event_id, record.source, record.destination) != (
            ev.event_id, ev.source, ev.destination,
        ):
            fb_corrupt = "journal_gap"
        elif record.epoch < 0 or record.epoch > active_epoch:
            fb_corrupt = "journal_corrupt_epoch"
        elif float(record.post_src.last_timestamp) != float(ev.timestamp) or float(record.post_dst.last_timestamp) != float(ev.timestamp):
            fb_corrupt = "journal_corrupt_timestamp"
        if fb_corrupt is not None:
            mem, ts, reuse, fb_metrics = plan_full_replay(
                store,
                kernel,
                config,
                target_positions=target_positions,
                head_position=head_position,
                anchor_cut=anchor_cut,
                anchor_manifest_id=anchor_manifest_id,
                fault_hook=fault_hook,
                fallback_reason=fb_corrupt,
                reuse_unchanged_shards=False,
            )
            return mem, ts, reuse, [], fb_metrics
        # Charge 4 encoded NodeStates per journal record scanned
        bytes_loaded += 4 * (8 + config.memory_dim * 4) + 48

    # Start from old head state for unaffected nodes
    repaired_mem, repaired_ts, head_bytes = store.load_manifest_state(old_head_manifest_id, config)
    bytes_loaded += head_bytes

    affected_state: dict[int, NodeState] = {}
    affected_nodes: set[int] = set()
    journal_updates: list[JournalUpdate] = []
    neural_updates = 0
    states_reused = 0
    states_recomputed = 0
    events_scanned = 0
    mid = max(1, len(events) // 2)

    for idx, ev in enumerate(events):
        if fault_hook is not None and idx == mid:
            fault_hook("during_prepare")
        events_scanned += 1
        rec = journal_records[ev.position]

        if ev.position in target_positions:
            # Target event removed: revert endpoints to their pre-event states (if not already overridden).
            if ev.source not in affected_state:
                affected_state[ev.source] = rec.pre_src.copy()
                states_reused += 1
            if ev.destination not in affected_state:
                affected_state[ev.destination] = rec.pre_dst.copy()
                states_reused += 1
            affected_nodes.add(ev.source)
            affected_nodes.add(ev.destination)
            continue

        src_aff = ev.source in affected_state
        dst_aff = ev.destination in affected_state
        if not src_aff and not dst_aff:
            continue

        # Check work limit
        if events_scanned + neural_updates > config.work_limit:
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
                reuse_unchanged_shards=False,
            )
            return mem, ts, reuse, [], RepairMetrics(
                policy=config.policy,
                neural_updates=neural_updates + fb_metrics.neural_updates,
                events_scanned=events_scanned + fb_metrics.events_scanned,
                affected_nodes=len(affected_nodes),
                states_reused=states_reused + fb_metrics.states_reused,
                states_recomputed=states_recomputed + fb_metrics.states_recomputed,
                bytes_loaded=bytes_loaded + fb_metrics.bytes_loaded,
                peak_transient_bytes=fb_metrics.peak_transient_bytes,
                fallback_reason="work_limit",
                work_limit_exceeded=True,
            )

        pre_src = affected_state[ev.source] if src_aff else rec.pre_src
        pre_dst = affected_state[ev.destination] if dst_aff else rec.pre_dst
        if not src_aff:
            states_reused += 1
        if not dst_aff:
            states_reused += 1

        new_src, new_dst = kernel.transition(ev, pre_src, pre_dst)
        affected_state[ev.source] = new_src
        affected_state[ev.destination] = new_dst
        affected_nodes.add(ev.source)
        affected_nodes.add(ev.destination)
        journal_updates.append(
            JournalUpdate(
                event=ev,
                pre_src=pre_src.copy(),
                pre_dst=pre_dst.copy(),
                post_src=new_src.copy(),
                post_dst=new_dst.copy(),
            )
        )
        neural_updates += 1
        states_recomputed += 2

    # Apply repaired affected node states onto old head array
    for nid, nstate in affected_state.items():
        repaired_mem[nid] = nstate.memory
        repaired_ts[nid] = nstate.last_timestamp

    # Reuse clean shards from old head manifest when possible
    reuse_map: dict[int, int] = {}
    old_frag_map = store.get_manifest_fragment_map(old_head_manifest_id)
    affected_shards = {config.shard_of(nid) for nid in affected_nodes}
    for sid, fid in old_frag_map.items():
        if sid not in affected_shards:
            reuse_map[sid] = fid

    peak_transient = (
        repaired_mem.nbytes
        + repaired_ts.nbytes
        + len(journal_updates) * 4 * (8 + config.memory_dim * 4)
        + len(affected_state) * (8 + config.memory_dim * 4)
    )
    metrics = RepairMetrics(
        policy=config.policy,
        neural_updates=neural_updates,
        events_scanned=events_scanned,
        affected_nodes=len(affected_nodes),
        states_reused=states_reused,
        states_recomputed=states_recomputed,
        fragments_reused=len(reuse_map),
        fragments_written=config.num_shards() - len(reuse_map),
        bytes_loaded=bytes_loaded,
        peak_transient_bytes=peak_transient,
        fallback_reason=None,
    )
    return repaired_mem, repaired_ts, reuse_map, journal_updates, metrics

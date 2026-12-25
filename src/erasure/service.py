"""Serialized serving operations, atomic deletion protocol, recovery, and unsafe demo control."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from erasure.events import is_position_eligible, validate_append_event
from erasure.journal import JournalUpdate, plan_dense_journal_repair
from erasure.replay import plan_full_replay, replay_events_in_memory, select_best_checkpoint_before
from erasure.selective import plan_selective_repair
from erasure.store import BudgetBreakdown, FaultHook, SQLiteStore
from erasure.types import (
    Event,
    NodeState,
    Probe,
    Receipt,
    RecoveryError,
    RepairMetrics,
    RequestConflictError,
    ServiceConfig,
    StateSnapshot,
    TransitionKernel,
    fingerprint_targets,
)


@dataclass(frozen=True)
class DeleteResult:
    receipt: Receipt
    metrics: RepairMetrics
    latency_ms: float
    budget: BudgetBreakdown
    replayed_receipt: bool = False


@dataclass(frozen=True)
class RecoveryReport:
    head_position: int
    active_epoch: int
    anchor_cut: int
    loaded_manifest_id: int
    loaded_cut: int
    replayed_events: int
    bytes_loaded: int
    recovery_latency_ms: float
    used_replay_fallback: bool
    policy: str


class ErasureService:
    """Single-writer serialized serving layer enforcing transactional exact event erasure."""

    def __init__(
        self,
        store: SQLiteStore,
        kernel: TransitionKernel,
        config: ServiceConfig,
        *,
        fault_hook: FaultHook | None = None,
    ) -> None:
        self.store = store
        self.kernel = kernel
        self.config = config
        self.fault_hook = fault_hook
        self._gate = threading.Lock()

        # Live serving state (always consistent with durable DB state after recovery/commit)
        self._memories = np.zeros((config.num_nodes, config.memory_dim), dtype=np.float32)
        self._timestamps = np.zeros((config.num_nodes,), dtype=np.float64)
        self._head_position = 0
        self._active_epoch = 0
        self._last_timestamp: float | None = None
        self._last_event_id: str | None = None
        self._anchor_cut = 0
        self._anchor_manifest_id: int | None = None
        self._head_manifest_id: int | None = None
        self._journal_min_cut: int | None = None
        self._last_recovery: RecoveryReport | None = None

    @property
    def head_position(self) -> int:
        return self._head_position

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def anchor_cut(self) -> int:
        return self._anchor_cut

    @property
    def last_recovery(self) -> RecoveryReport | None:
        return self._last_recovery

    def close(self) -> None:
        self.store.close()

    @classmethod
    def create_or_open(
        cls,
        db_path: str | Path,
        kernel: TransitionKernel,
        config: ServiceConfig,
        *,
        prefix_events: list[Event] | None = None,
        initial_memories: np.ndarray | None = None,
        initial_timestamps: np.ndarray | None = None,
        model_weights_bytes: bytes = b"",
        model_config_dict: dict | None = None,
        fault_hook: FaultHook | None = None,
    ) -> tuple[ErasureService, RecoveryReport]:
        """Initialize a fresh store or recover an existing persistent SQLite store."""
        store = SQLiteStore(db_path)
        svc = cls(store, kernel, config, fault_hook=fault_hook)
        if not store.is_initialized():
            pref = sorted(prefix_events or [], key=lambda e: (e.timestamp, e.event_id))
            init_mem = (
                np.array(initial_memories, dtype=np.float32, copy=True)
                if initial_memories is not None
                else np.zeros((config.num_nodes, config.memory_dim), dtype=np.float32)
            )
            init_ts = (
                np.array(initial_timestamps, dtype=np.float64, copy=True)
                if initial_timestamps is not None
                else np.zeros((config.num_nodes,), dtype=np.float64)
            )
            # Build deployment start anchor at cut=0 using frozen weights over prefix_events
            anchor_mem, anchor_ts, _ = replay_events_in_memory(kernel, init_mem, init_ts, pref)
            store.initialize_store(
                config=config,
                prefix_events=pref,
                anchor_memories=anchor_mem,
                anchor_timestamps=anchor_ts,
                model_weights_bytes=model_weights_bytes,
                model_config_dict=model_config_dict,
            )
        report = svc.recover()
        return svc, report

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    def recover(self) -> RecoveryReport:
        """Load the latest valid generation for the active epoch, replaying if required."""
        t0 = time.perf_counter()
        with self._gate:
            self.store.verify_compatibility(self.config)
            st = self.store.get_service_state()

            if st.anchor_manifest_id is None:
                raise RecoveryError("Active anchor manifest is missing; refusing service")

            loaded_mid: int | None = None
            loaded_cut = st.anchor_cut
            used_replay_fallback = False

            # Prefer the durable head manifest only if it matches active_epoch and head_position
            if not st.replay_on_restart and st.head_manifest_id is not None:
                try:
                    hm_row = self.store.conn.execute(
                        "SELECT manifest_id, cut, epoch, valid FROM manifests WHERE manifest_id = ?",
                        (st.head_manifest_id,),
                    ).fetchone()
                    if (
                        hm_row is not None
                        and int(hm_row["valid"]) == 1
                        and int(hm_row["cut"]) == st.head_position
                        and int(hm_row["epoch"]) == st.active_epoch
                    ):
                        mem, ts, bytes_loaded = self.store.load_manifest_state(
                            st.head_manifest_id, self.config
                        )
                        loaded_mid = st.head_manifest_id
                        loaded_cut = st.head_position
                        replayed = 0
                except RecoveryError:
                    loaded_mid = None

            if loaded_mid is None:
                # Fallback: pick newest valid checkpoint <= head_position (or anchor), then replay tail.
                used_replay_fallback = True
                best_id = st.anchor_manifest_id
                best_cut = st.anchor_cut
                for m in self.store.list_valid_manifests(kind="checkpoint"):
                    if st.anchor_cut < m.cut <= st.head_position and m.cut >= best_cut:
                        # Ensure checkpoint is not newer than active_epoch? All checkpoints from
                        # invalidated cuts were already retired atomically on deletion commit.
                        best_id = m.manifest_id
                        best_cut = m.cut
                try:
                    mem, ts, bytes_loaded = self.store.load_manifest_state(best_id, self.config)
                    loaded_mid = best_id
                    loaded_cut = best_cut
                except RecoveryError:
                    if best_id == st.anchor_manifest_id:
                        raise
                    mem, ts, bytes_loaded = self.store.load_manifest_state(
                        st.anchor_manifest_id, self.config
                    )
                    loaded_mid = st.anchor_manifest_id
                    loaded_cut = st.anchor_cut

                if self.fault_hook is not None:
                    self.fault_hook("during_recovery")

                tail = self.store.read_range(loaded_cut + 1, st.head_position)
                mem, ts, replayed = replay_events_in_memory(self.kernel, mem, ts, tail)
            elif self.fault_hook is not None:
                self.fault_hook("during_recovery")

            self._memories = mem
            self._timestamps = ts
            self._head_position = st.head_position
            self._active_epoch = st.active_epoch
            self._last_timestamp = st.last_timestamp
            self._last_event_id = st.last_event_id
            self._anchor_cut = st.anchor_cut
            self._anchor_manifest_id = st.anchor_manifest_id
            self._head_manifest_id = st.head_manifest_id
            self._journal_min_cut = st.journal_min_cut

            latency_ms = (time.perf_counter() - t0) * 1000.0
            report = RecoveryReport(
                head_position=st.head_position,
                active_epoch=st.active_epoch,
                anchor_cut=st.anchor_cut,
                loaded_manifest_id=loaded_mid,
                loaded_cut=loaded_cut,
                replayed_events=replayed,
                bytes_loaded=bytes_loaded,
                recovery_latency_ms=latency_ms,
                used_replay_fallback=used_replay_fallback,
                policy=st.policy,
            )
            self._last_recovery = report

            if self.fault_hook is not None:
                self.fault_hook("after_recovery_reopen")
            return report

    # ------------------------------------------------------------------
    # Ingestion (append)
    # ------------------------------------------------------------------

    def append(
        self,
        *,
        event_id: str | None = None,
        timestamp: float,
        source: int,
        destination: int,
        features: np.ndarray,
    ) -> Event:
        """Append one post-deployment event with monotonic position assignment."""
        with self._gate:
            st = self.store.get_service_state()
            pos = st.next_position
            eid = event_id if event_id is not None else f"ev-{pos:06d}"
            ev = Event(
                position=pos,
                event_id=eid,
                timestamp=float(timestamp),
                source=int(source),
                destination=int(destination),
                features=np.ascontiguousarray(features, dtype=np.float32).reshape(-1),
                is_post_deploy=True,
            )
            validate_append_event(ev, st.last_timestamp, st.last_event_id)

            pre_src = NodeState(
                memory=self._memories[ev.source].copy(),
                last_timestamp=float(self._timestamps[ev.source]),
            )
            pre_dst = NodeState(
                memory=self._memories[ev.destination].copy(),
                last_timestamp=float(self._timestamps[ev.destination]),
            )
            new_src, new_dst = self.kernel.transition(ev, pre_src, pre_dst)

            cand_mem = self._memories.copy()
            cand_ts = self._timestamps.copy()
            cand_mem[ev.source] = new_src.memory
            cand_ts[ev.source] = new_src.last_timestamp
            cand_mem[ev.destination] = new_dst.memory
            cand_ts[ev.destination] = new_dst.last_timestamp

            # Check if anchor rollover is due: keep anchor_cut <= max(0, W - H)
            target_anchor = max(0, pos - self.config.horizon_h)
            rollover_anchor = (target_anchor - st.anchor_cut) >= self.config.anchor_rollover_chunk
            new_anchor_cut = st.anchor_cut
            new_anchor_mem: np.ndarray | None = None
            new_anchor_ts: np.ndarray | None = None
            if rollover_anchor and st.anchor_manifest_id is not None:
                a_mem, a_ts, _ = self.store.load_manifest_state(st.anchor_manifest_id, self.config)
                span = self.store.read_range(st.anchor_cut + 1, target_anchor)
                new_anchor_mem, new_anchor_ts, _ = replay_events_in_memory(
                    self.kernel, a_mem, a_ts, span
                )
                new_anchor_cut = target_anchor

            self.store.begin()
            try:
                self.store.insert_event(ev)

                # Journal entry for LateGraph-style dense rolling journal policy
                new_journal_min = st.journal_min_cut
                if self.config.policy == "dense_journal":
                    self.store.upsert_journal_entry(
                        ev,
                        pre_src,
                        pre_dst,
                        new_src,
                        new_dst,
                        st.active_epoch,
                        index_enabled=self.config.journal_index_enabled,
                    )
                    if new_journal_min is None:
                        new_journal_min = pos

                # Anchor rollover update
                new_anchor_mid = st.anchor_manifest_id
                if rollover_anchor and new_anchor_mem is not None and new_anchor_ts is not None:
                    old_anchor_mid = st.anchor_manifest_id
                    new_anchor_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=new_anchor_cut,
                        epoch=st.active_epoch,
                        kind="anchor",
                        memories=new_anchor_mem,
                        timestamps=new_anchor_ts,
                        config=self.config,
                    )
                    # Prune old anchor and superseded checkpoints
                    self.store.retire_manifests_before_cut(new_anchor_cut, keep_anchor_id=new_anchor_mid)
                    if old_anchor_mid is not None and old_anchor_mid != new_anchor_mid:
                        self.store.conn.execute(
                            "UPDATE service_state SET anchor_manifest_id = ? WHERE id = 1",
                            (new_anchor_mid,),
                        )
                        self.store.delete_manifest(old_anchor_mid)
                    if self.config.policy == "dense_journal":
                        self.store.prune_journal_below(new_anchor_cut + 1)
                        new_journal_min = self.store.get_journal_min_pos()

                # Periodic checkpoint snapshot (for all durable policies except unsafe_live)
                old_head_mid = st.head_manifest_id
                reuse_map: dict[int, int] = {}
                if old_head_mid is not None and self.config.policy in (
                    "sparse_selective",
                    "sparse_selective_value",
                    "sparse_replay",
                    "dense_journal",
                ):
                    old_frag_map = self.store.get_manifest_fragment_map(old_head_mid)
                    dirty_shards = {
                        self.config.shard_of(ev.source),
                        self.config.shard_of(ev.destination),
                    }
                    reuse_map = {
                        sid: fid for sid, fid in old_frag_map.items() if sid not in dirty_shards
                    }

                if (
                    self.config.policy != "unsafe_live"
                    and self.config.checkpoint_interval > 0
                    and pos % self.config.checkpoint_interval == 0
                ):
                    ckpt_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=pos,
                        epoch=st.active_epoch,
                        kind="checkpoint",
                        memories=cand_mem,
                        timestamps=cand_ts,
                        config=self.config,
                        reuse_fragment_map=reuse_map,
                    )
                else:
                    ckpt_mid = None

                # Publish updated head manifest (in unsafe_live mode, intentionally freeze old checkpoint
                # after the first checkpoint so deletion resurrection can be demonstrated cleanly!)
                if self.config.policy == "unsafe_live":
                    new_head_mid = old_head_mid
                    if new_head_mid is None:
                        new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                            cut=pos,
                            epoch=st.active_epoch,
                            kind="head",
                            memories=cand_mem,
                            timestamps=cand_ts,
                            config=self.config,
                        )
                    else:
                        # Update head manifest during normal ingest (BEFORE deletion)
                        new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                            cut=pos,
                            epoch=st.active_epoch,
                            kind="head",
                            memories=cand_mem,
                            timestamps=cand_ts,
                            config=self.config,
                        )
                        if old_head_mid != new_head_mid:
                            self.store.conn.execute(
                                "UPDATE service_state SET head_manifest_id = ? WHERE id = 1",
                                (new_head_mid,),
                            )
                            self.store.delete_manifest(old_head_mid)
                    replay_on_restart = 0
                else:
                    # For durable policies, reuse checkpoint fragments if we just wrote one at pos
                    head_reuse = (
                        self.store.get_manifest_fragment_map(ckpt_mid)
                        if ckpt_mid is not None
                        else reuse_map
                    )
                    new_head_mid, _, _, _, _ = self.store.write_snapshot_manifest(
                        cut=pos,
                        epoch=st.active_epoch,
                        kind="head",
                        memories=cand_mem,
                        timestamps=cand_ts,
                        config=self.config,
                        reuse_fragment_map=head_reuse,
                    )
                    if old_head_mid is not None and old_head_mid != new_head_mid:
                        self.store.conn.execute(
                            "UPDATE service_state SET head_manifest_id = ? WHERE id = 1",
                            (new_head_mid,),
                        )
                        self.store.delete_manifest(old_head_mid)
                    replay_on_restart = 0

                self.store.conn.execute(
                    """
                    UPDATE service_state
                    SET head_position = ?, next_position = ?,
                        last_timestamp = ?, last_event_id = ?,
                        anchor_cut = ?, anchor_manifest_id = ?, head_manifest_id = ?,
                        replay_on_restart = ?, journal_min_cut = ?
                    WHERE id = 1
                    """,
                    (
                        pos,
                        pos + 1,
                        float(ev.timestamp),
                        ev.event_id,
                        new_anchor_cut,
                        new_anchor_mid,
                        new_head_mid,
                        replay_on_restart,
                        new_journal_min,
                    ),
                )

                # Enforce budget B (evict oldest optional checkpoints or min work/byte for value policy)
                eviction_strategy = "value" if self.config.policy == "sparse_selective_value" else "fifo"
                within, _ = self.store.enforce_budget(
                    budget_b=self.config.budget_b,
                    anchor_manifest_id=new_anchor_mid,
                    protect_head_id=new_head_mid,
                    current_epoch=st.active_epoch,
                    eviction_strategy=eviction_strategy,
                )
                if not within and new_head_mid is not None and self.config.policy != "unsafe_live":
                    self.store.conn.execute(
                        "UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1"
                    )
                    self.store.delete_manifest(new_head_mid)
                    self.store.gc_orphan_fragments()
                    new_head_mid = None

                self.store.commit()
            except Exception:
                self.store.rollback()
                raise

            self._memories = cand_mem
            self._timestamps = cand_ts
            self._head_position = pos
            self._last_timestamp = ev.timestamp
            self._last_event_id = ev.event_id
            self._anchor_cut = new_anchor_cut
            self._anchor_manifest_id = new_anchor_mid
            self._head_manifest_id = new_head_mid
            self._journal_min_cut = self.store.get_journal_min_pos() if self.config.policy == "dense_journal" else None
            return ev

    # ------------------------------------------------------------------
    # Deletion (atomic transactional repair + unsafe demo control)
    # ------------------------------------------------------------------

    def delete(self, request_id: str, event_ids: list[str] | str) -> DeleteResult:
        """Delete one or more post-deployment events with idempotent durable receipt."""
        t0 = time.perf_counter()
        if isinstance(event_ids, str):
            targets = [event_ids]
        else:
            targets = list(event_ids)
        if not targets:
            raise ValueError("event_ids must be non-empty")
        canonical_ids = sorted(set(str(eid) for eid in targets))
        fp = fingerprint_targets(canonical_ids)

        with self._gate:
            st = self.store.get_service_state()

            # 1. Idempotency lookup
            existing = self.store.get_receipt(request_id)
            if existing is not None:
                receipt, stored_fp, expires_at = existing
                if stored_fp != fp:
                    raise RequestConflictError(
                        f"request_id={request_id!r} already committed for different targets"
                    )
                if st.active_epoch > expires_at:
                    expired = Receipt(
                        request_id=request_id,
                        status="expired",
                        event_ids=canonical_ids,
                        positions=[],
                        epoch=st.active_epoch,
                        head=st.head_position,
                    )
                    return DeleteResult(
                        receipt=expired,
                        metrics=RepairMetrics(policy=self.config.policy),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        budget=self.store.measure_budget(self.config.budget_b),
                        replayed_receipt=True,
                    )
                return DeleteResult(
                    receipt=receipt,
                    metrics=RepairMetrics(policy=self.config.policy),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    budget=self.store.measure_budget(self.config.budget_b),
                    replayed_receipt=True,
                )

            # 2. Validate targets and deletion window H
            resolved_events: list[Event] = []
            missing_ids: list[str] = []
            out_of_window_ids: list[str] = []
            for eid in canonical_ids:
                ev = self.store.get_event_by_id(eid)
                if ev is None:
                    missing_ids.append(eid)
                    continue
                if not ev.is_post_deploy or not is_position_eligible(
                    ev.position, st.head_position, self.config.horizon_h
                ):
                    out_of_window_ids.append(eid)
                    continue
                resolved_events.append(ev)

            if missing_ids or out_of_window_ids:
                status = "out_of_window" if out_of_window_ids else "not_found"
                if missing_ids and not out_of_window_ids:
                    # Check if an earlier receipt already deleted these events (distinct request_id)
                    status = "not_found"
                rec = Receipt(
                    request_id=request_id,
                    status=status,
                    event_ids=canonical_ids,
                    positions=[e.position for e in resolved_events],
                    epoch=st.active_epoch,
                    head=st.head_position,
                )
                self.store.begin()
                try:
                    self.store.write_receipt(
                        rec, current_epoch=st.active_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                    )
                    self.store.commit()
                except Exception:
                    self.store.rollback()
                    raise
                return DeleteResult(
                    receipt=rec,
                    metrics=RepairMetrics(policy=self.config.policy),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    budget=self.store.measure_budget(self.config.budget_b),
                )

            target_positions = {e.position for e in resolved_events}
            target_pos_sorted = sorted(target_positions)
            earliest_pos = target_pos_sorted[0]
            new_epoch = st.active_epoch + 1

            if self.fault_hook is not None:
                self.fault_hook("before_prepare")

            # 3. Prepare candidate state using active policy (events still intact in DB until commit!)
            journal_updates: list[JournalUpdate] = []
            if self.config.policy == "unsafe_live":
                # Deliberate bug for demo control: repair live memory via replay, remove row,
                # DO NOT update or retire the stale checkpoint manifest!
                cand_mem, cand_ts, reuse_map, metrics = plan_full_replay(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    fault_hook=self.fault_hook,
                )
                rec = Receipt(
                    request_id=request_id,
                    status="deleted",
                    event_ids=canonical_ids,
                    positions=target_pos_sorted,
                    epoch=new_epoch,
                    head=st.head_position,
                    fallback_reason="unsafe_live_no_checkpoint_update",
                )
                self.store.begin()
                try:
                    self.store.delete_event_rows(target_pos_sorted)
                    self.store.write_receipt(
                        rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                    )
                    # Intentionally leave active_epoch and stale head_manifest_id unchanged!
                    self.store.commit()
                except Exception:
                    self.store.rollback()
                    raise
                self._memories = cand_mem
                self._timestamps = cand_ts
                return DeleteResult(
                    receipt=rec,
                    metrics=metrics,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    budget=self.store.measure_budget(self.config.budget_b),
                )

            if self.config.policy == "periodic_replay":
                cand_mem, cand_ts, reuse_map, metrics = plan_full_replay(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    fault_hook=self.fault_hook,
                    reuse_unchanged_shards=False,
                )
            elif self.config.policy == "sparse_replay":
                cand_mem, cand_ts, reuse_map, metrics = plan_full_replay(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    fault_hook=self.fault_hook,
                    reuse_unchanged_shards=True,
                    old_head_manifest_id=st.head_manifest_id,
                )
            elif self.config.policy in ("sparse_selective", "sparse_selective_value"):
                cand_mem, cand_ts, reuse_map, metrics = plan_selective_repair(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    old_head_manifest_id=st.head_manifest_id,
                    fault_hook=self.fault_hook,
                )
            elif self.config.policy == "dense_journal":
                cand_mem, cand_ts, reuse_map, journal_updates, metrics = plan_dense_journal_repair(
                    self.store,
                    self.kernel,
                    self.config,
                    target_positions=target_positions,
                    head_position=st.head_position,
                    anchor_cut=st.anchor_cut,
                    anchor_manifest_id=st.anchor_manifest_id,
                    old_head_manifest_id=st.head_manifest_id,
                    journal_min_cut=st.journal_min_cut,
                    fault_hook=self.fault_hook,
                )
            else:
                raise ValueError(f"Unsupported policy: {self.config.policy}")

            rec = Receipt(
                request_id=request_id,
                status="deleted",
                event_ids=canonical_ids,
                positions=target_pos_sorted,
                epoch=new_epoch,
                head=st.head_position,
                fallback_reason=metrics.fallback_reason,
            )

            # 4. Atomic SQLite commit: remove rows, retire stale snapshots, write new head, publish epoch + receipt
            t_commit_total0 = time.perf_counter()
            checkpoint_io_ms = 0.0
            self.store.begin()
            repaired_head_persisted = True
            bytes_written = 0
            frags_reused = 0
            frags_written = 0
            new_head_mid: int | None = None
            try:
                self.store.delete_event_rows(target_pos_sorted)

                if self.config.policy == "dense_journal":
                    self.store.delete_journal_positions(target_pos_sorted)
                    for ju in journal_updates:
                        bytes_written += self.store.upsert_journal_entry(
                            ju.event,
                            ju.pre_src,
                            ju.pre_dst,
                            ju.post_src,
                            ju.post_dst,
                            new_epoch,
                            index_enabled=self.config.journal_index_enabled,
                        )

                # Null out head_manifest_id before retiring old manifests so FK constraints hold cleanly
                self.store.conn.execute(
                    "UPDATE service_state SET head_manifest_id = NULL WHERE id = 1"
                )

                # Write new head manifest first (so clean shards reused from old head are still referenced!)
                t_io0 = time.perf_counter()
                new_head_mid, frags_reused, frags_written, snap_bw, _ = self.store.write_snapshot_manifest(
                    cut=st.head_position,
                    epoch=new_epoch,
                    kind="head",
                    memories=cand_mem,
                    timestamps=cand_ts,
                    config=self.config,
                    reuse_fragment_map=reuse_map,
                )
                bytes_written += snap_bw

                # Retire ALL older non-anchor manifests with cut >= earliest_pos (never touch new_head_mid!)
                self.store.conn.execute(
                    """
                    DELETE FROM manifests
                    WHERE kind != 'anchor' AND cut >= ? AND manifest_id != ?
                    """,
                    (earliest_pos, new_head_mid),
                )
                self.store.gc_orphan_fragments()
                checkpoint_io_ms = (time.perf_counter() - t_io0) * 1000.0

                self.store.write_receipt(
                    rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                )

                new_jmin = (
                    self.store.get_journal_min_pos()
                    if self.config.policy == "dense_journal"
                    else None
                )
                self.store.conn.execute(
                    """
                    UPDATE service_state
                    SET active_epoch = ?, head_manifest_id = ?, replay_on_restart = 0, journal_min_cut = ?
                    WHERE id = 1
                    """,
                    (new_epoch, new_head_mid, new_jmin),
                )

                # Enforce budget B
                eviction_strategy = "value" if self.config.policy == "sparse_selective_value" else "fifo"
                within, _ = self.store.enforce_budget(
                    budget_b=self.config.budget_b,
                    anchor_manifest_id=st.anchor_manifest_id,
                    protect_head_id=new_head_mid,
                    current_epoch=new_epoch,
                    eviction_strategy=eviction_strategy,
                )
                if not within:
                    # Drop optional head snapshot and publish exact replay-on-restart path
                    repaired_head_persisted = False
                    fb_reason = metrics.fallback_reason or "budget_replay_on_restart"
                    rec = Receipt(
                        request_id=request_id,
                        status="deleted",
                        event_ids=canonical_ids,
                        positions=target_pos_sorted,
                        epoch=new_epoch,
                        head=st.head_position,
                        fallback_reason=fb_reason,
                    )
                    self.store.write_receipt(
                        rec, current_epoch=new_epoch, retry_ttl_epochs=self.config.retry_ttl_epochs
                    )
                    self.store.conn.execute(
                        "UPDATE service_state SET head_manifest_id = NULL, replay_on_restart = 1 WHERE id = 1"
                    )
                    self.store.delete_manifest(new_head_mid)
                    self.store.gc_orphan_fragments()
                    new_head_mid = None

                if self.fault_hook is not None:
                    self.fault_hook("after_sql_staged")
                if self.fault_hook is not None:
                    self.fault_hook("during_commit")

                self.store.commit()
            except Exception:
                self.store.rollback()
                raise
            commit_ms = (time.perf_counter() - t_commit_total0) * 1000.0

            if self.fault_hook is not None:
                self.fault_hook("after_commit_before_install")

            # 5. Install committed state into live memory under the same gate
            self._memories = cand_mem
            self._timestamps = cand_ts
            self._active_epoch = new_epoch
            self._head_manifest_id = new_head_mid
            self._journal_min_cut = (
                self.store.get_journal_min_pos() if self.config.policy == "dense_journal" else None
            )

            if self.fault_hook is not None:
                self.fault_hook("after_commit_before_reply")

            final_metrics = RepairMetrics(
                policy=metrics.policy,
                neural_updates=metrics.neural_updates,
                events_scanned=metrics.events_scanned,
                affected_nodes=metrics.affected_nodes,
                states_reused=metrics.states_reused,
                states_recomputed=metrics.states_recomputed,
                fragments_reused=frags_reused if repaired_head_persisted else 0,
                fragments_written=frags_written if repaired_head_persisted else 0,
                bytes_loaded=metrics.bytes_loaded,
                bytes_written=bytes_written if repaired_head_persisted else 0,
                peak_transient_bytes=metrics.peak_transient_bytes,
                fallback_reason=rec.fallback_reason,
                work_limit_exceeded=metrics.work_limit_exceeded,
                repaired_head_persisted=repaired_head_persisted,
                forward_scan_ms=metrics.forward_scan_ms,
                reconstruct_ms=metrics.reconstruct_ms,
                checkpoint_io_ms=checkpoint_io_ms,
                commit_ms=commit_ms,
            )
            budget = self.store.measure_budget(self.config.budget_b)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return DeleteResult(
                receipt=rec,
                metrics=final_metrics,
                latency_ms=latency_ms,
                budget=budget,
            )

    # ------------------------------------------------------------------
    # Scoring & inspection
    # ------------------------------------------------------------------

    def predict(self, source: int, destination: int, query_timestamp: float) -> float:
        with self._gate:
            s_state = NodeState(
                memory=self._memories[source].copy(),
                last_timestamp=float(self._timestamps[source]),
            )
            d_state = NodeState(
                memory=self._memories[destination].copy(),
                last_timestamp=float(self._timestamps[destination]),
            )
            s_nbrs = self.store.recent_neighbors(source, self._head_position, self.config.top_k)
            d_nbrs = self.store.recent_neighbors(destination, self._head_position, self.config.top_k)
            return self.kernel.score(s_state, d_state, s_nbrs, d_nbrs, float(query_timestamp))

    def snapshot_state(self, probes: list[Probe] | None = None) -> StateSnapshot:
        with self._gate:
            nbrs = self.store.all_recent_neighbors(
                self.config.num_nodes, self._head_position, self.config.top_k
            )
            scores: dict[tuple[int, int, float], float] = {}
            if probes:
                for p in probes:
                    s_state = NodeState(
                        memory=self._memories[p.source].copy(),
                        last_timestamp=float(self._timestamps[p.source]),
                    )
                    d_state = NodeState(
                        memory=self._memories[p.destination].copy(),
                        last_timestamp=float(self._timestamps[p.destination]),
                    )
                    scores[(p.source, p.destination, p.timestamp)] = self.kernel.score(
                        s_state,
                        d_state,
                        nbrs.get(p.source, []),
                        nbrs.get(p.destination, []),
                        float(p.timestamp),
                    )
            return StateSnapshot(
                memories=np.array(self._memories, dtype=np.float32, copy=True),
                timestamps=np.array(self._timestamps, dtype=np.float64, copy=True),
                neighbors=nbrs,
                probe_scores=scores,
                head_position=self._head_position,
                epoch=self._active_epoch,
            )

    def budget_breakdown(self) -> BudgetBreakdown:
        return self.store.measure_budget(self.config.budget_b)

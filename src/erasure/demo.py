"""Faculty demo & vertical slice:
1. Toy stream A-B, B-C, X-Y, C-D with strong signal on A-B.
2. Unsafe live-only control: erases live, then RESURRECTS A-B on restart.
3. Transactional durable policy: SIGKILL after SQLite commit before reply,
   fresh restart on the same DB, idempotent retry returns saved receipt,
   and state matches the independent replay oracle bitwise.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from erasure._proc import KILL_MECHANISM, is_hard_killed
from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import NODE_A, NODE_B, NODE_C, NODE_D, NODE_X, NODE_Y, ToyKernel, make_kt_demo_stream
from erasure.types import ServiceConfig


def _run_crash_worker(args: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    cmd = [sys.executable, "-m", "experiments.crash_worker", json.dumps(args)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    messages: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            messages.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return proc.returncode, messages


def run_demo(db_path: str | Path | None = None, *, policy: str = "periodic_replay") -> dict[str, Any]:
    """Run the full resurrection -> crash-safe recovery demo and return structured results."""
    events, target, probes = make_kt_demo_stream(feature_dim=4)
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    num_nodes = 6

    oracle_with_ab = replay_oracle(
        kernel,
        num_nodes=num_nodes,
        prefix_events=[],
        post_events=events,
        deleted_ids=set(),
        head_position=len(events),
        top_k=3,
        probes=probes,
    )
    oracle_without_ab = replay_oracle(
        kernel,
        num_nodes=num_nodes,
        prefix_events=[],
        post_events=events,
        deleted_ids={target.event_id},
        head_position=len(events),
        top_k=3,
        probes=probes,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = Path(db_path).parent if db_path else Path(tmpdir)
        base_dir.mkdir(parents=True, exist_ok=True)
        unsafe_db = base_dir / "unsafe_demo.sqlite"
        safe_db = Path(db_path) if db_path else (base_dir / "safe_demo.sqlite")
        for p in (unsafe_db, safe_db):
            for suffix in ("", "-wal", "-shm"):
                cand = Path(str(p) + suffix)
                if cand.exists():
                    cand.unlink()

        # ---- Part 1: Unsafe live-only control (demonstrates resurrection) ----
        unsafe_cfg = ServiceConfig(
            model_id=kernel.model_id,
            policy="unsafe_live",
            num_nodes=num_nodes,
            memory_dim=4,
            feature_dim=4,
            horizon_h=4,
            budget_b=65536,
            shard_size=2,
            checkpoint_interval=2,
            anchor_rollover_chunk=10,
            top_k=3,
        )
        unsafe_svc, _ = ErasureService.create_or_open(unsafe_db, kernel, unsafe_cfg)
        for ev in events:
            unsafe_svc.append(
                event_id=ev.event_id,
                timestamp=ev.timestamp,
                source=ev.source,
                destination=ev.destination,
                features=ev.features,
            )
        unsafe_del = unsafe_svc.delete("demo-unsafe-1", target.event_id)
        unsafe_live_snap = unsafe_svc.snapshot_state(probes)
        unsafe_live_cmp = compare_states(unsafe_live_snap, oracle_without_ab)
        unsafe_svc.close()

        # Restart unsafe service -> stale checkpoint resurrects A-B!
        unsafe_restarted, _ = ErasureService.create_or_open(unsafe_db, kernel, unsafe_cfg)
        unsafe_restart_snap = unsafe_restarted.snapshot_state(probes)
        unsafe_restart_cmp = compare_states(unsafe_restart_snap, oracle_without_ab)
        unsafe_restarted.close()

        # ---- Part 2: Durable transactional policy + SIGKILL after commit before reply ----
        safe_cfg = ServiceConfig(
            model_id=kernel.model_id,
            policy=policy,
            num_nodes=num_nodes,
            memory_dim=4,
            feature_dim=4,
            horizon_h=4,
            budget_b=65536,
            shard_size=2,
            checkpoint_interval=2,
            anchor_rollover_chunk=10,
            top_k=3,
        )
        safe_svc, _ = ErasureService.create_or_open(safe_db, kernel, safe_cfg)
        for ev in events:
            safe_svc.append(
                event_id=ev.event_id,
                timestamp=ev.timestamp,
                source=ev.source,
                destination=ev.destination,
                features=ev.features,
            )
        safe_svc.close()

        # Kill child with SIGKILL immediately AFTER SQLite commit, BEFORE reply reaches parent
        rc, msgs = _run_crash_worker(
            {
                "action": "delete",
                "db_path": str(safe_db),
                "policy": policy,
                "request_id": "demo-delete-1",
                "event_ids": [target.event_id],
                "horizon_h": 4,
                "budget_b": 65536,
                "shard_size": 2,
                "checkpoint_interval": 2,
                "top_k": 3,
                "fault_point": "after_commit_before_reply",
            }
        )
        killed_after_commit = is_hard_killed(rc)

        # Restart fresh child on the same persistent DB, retry the same request_id
        rc_retry, msgs_retry = _run_crash_worker(
            {
                "action": "delete",
                "db_path": str(safe_db),
                "policy": policy,
                "request_id": "demo-delete-1",
                "event_ids": [target.event_id],
                "horizon_h": 4,
                "budget_b": 65536,
                "shard_size": 2,
                "checkpoint_interval": 2,
                "top_k": 3,
                "fault_point": None,
            }
        )
        retry_receipt = next((m["receipt"] for m in msgs_retry if m.get("event") == "reply"), None)

        # Verify recovered state against independent replay oracle
        safe_restarted, rec_report = ErasureService.create_or_open(safe_db, kernel, safe_cfg)
        safe_restart_snap = safe_restarted.snapshot_state(probes)
        safe_cmp = compare_states(safe_restart_snap, oracle_without_ab)
        safe_restarted.close()

        probe_ab = (NODE_A, NODE_B, 5.0)
        probe_cd = (NODE_C, NODE_D, 5.0)
        probe_xy = (NODE_X, NODE_Y, 5.0)

        summary = {
            "target_event": target.event_id,
            "policy": policy,
            "scores_before_delete": {
                "A-B": round(oracle_with_ab.probe_scores[probe_ab], 6),
                "C-D": round(oracle_with_ab.probe_scores[probe_cd], 6),
                "X-Y": round(oracle_with_ab.probe_scores[probe_xy], 6),
            },
            "oracle_without_AB": {
                "A-B": round(oracle_without_ab.probe_scores[probe_ab], 6),
                "C-D": round(oracle_without_ab.probe_scores[probe_cd], 6),
                "X-Y": round(oracle_without_ab.probe_scores[probe_xy], 6),
            },
            "unsafe_control": {
                "live_receipt": unsafe_del.receipt.to_dict(),
                "live_exact_match_oracle": unsafe_live_cmp.exact_match,
                "after_restart_exact_match_oracle": unsafe_restart_cmp.exact_match,
                "after_restart_memory_mismatches": unsafe_restart_cmp.memory_byte_mismatches,
                "after_restart_score_AB": round(unsafe_restart_snap.probe_scores[probe_ab], 6),
                "after_restart_score_CD": round(unsafe_restart_snap.probe_scores[probe_cd], 6),
                "after_restart_score_XY": round(unsafe_restart_snap.probe_scores[probe_xy], 6),
                "resurrected": not unsafe_restart_cmp.exact_match,
            },
            "transactional_recovery": {
                "killed_after_commit_before_reply": killed_after_commit,
                "kill_mechanism": KILL_MECHANISM,
                "worker_returncode": rc,
                "retry_returncode": rc_retry,
                "retry_receipt": retry_receipt,
                "recovery_epoch": rec_report.active_epoch,
                "recovery_head": rec_report.head_position,
                "after_restart_exact_match_oracle": safe_cmp.exact_match,
                "after_restart_memory_mismatches": safe_cmp.memory_byte_mismatches,
                "after_restart_timestamp_mismatches": safe_cmp.timestamp_mismatches,
                "after_restart_neighbor_mismatches": safe_cmp.neighbor_mismatches,
                "after_restart_max_score_diff": safe_cmp.max_score_abs_diff,
                "after_restart_score_AB": round(safe_restart_snap.probe_scores[probe_ab], 6),
                "after_restart_score_CD": round(safe_restart_snap.probe_scores[probe_cd], 6),
                "after_restart_score_XY": round(safe_restart_snap.probe_scores[probe_xy], 6),
            },
        }
        return summary


def format_demo_output(summary: dict[str, Any]) -> str:
    lines = [
        "=== The Deletion That Survives a Crash: Vertical Slice Demo ===",
        f"Stream: A-B ({summary['target_event']}), B-C, X-Y, C-D  |  Durable policy: {summary['policy']}",
        "",
        "Reference scores (A-B, C-D, X-Y):",
        f"  With A-B present : {summary['scores_before_delete']}",
        f"  Oracle (no A-B)  : {summary['oracle_without_AB']}",
        "",
        "[1] UNSAFE live-only repair control:",
        f"  Live matches oracle?          {summary['unsafe_control']['live_exact_match_oracle']}",
        f"  After restart matches oracle? {summary['unsafe_control']['after_restart_exact_match_oracle']}  "
        f"(memory mismatches: {summary['unsafe_control']['after_restart_memory_mismatches']}/6)",
        f"  Score after restart (A-B)   : {summary['unsafe_control']['after_restart_score_AB']} "
        f"(expected {summary['oracle_without_AB']['A-B']})",
        f"  Score after restart (C-D)   : {summary['unsafe_control']['after_restart_score_CD']} "
        f"(expected {summary['oracle_without_AB']['C-D']})",
        f"  Score after restart (X-Y)   : {summary['unsafe_control']['after_restart_score_XY']} "
        f"(expected {summary['oracle_without_AB']['X-Y']}, unaffected!)",
        f"  >>> RESURRECTION REPRODUCED : {summary['unsafe_control']['resurrected']}",
        "",
        f"[2] TRANSACTIONAL durable repair + {summary['transactional_recovery'].get('kill_mechanism', 'SIGKILL')} after commit before reply:",
        f"  Child hard-killed?            {summary['transactional_recovery']['killed_after_commit_before_reply']} "
        f"(rc={summary['transactional_recovery']['worker_returncode']})",
        f"  Retry receipt (idempotent)  : {json.dumps(summary['transactional_recovery']['retry_receipt'])}",
        f"  After restart matches oracle? {summary['transactional_recovery']['after_restart_exact_match_oracle']} "
        f"(mem={summary['transactional_recovery']['after_restart_memory_mismatches']}, "
        f"ts={summary['transactional_recovery']['after_restart_timestamp_mismatches']}, "
        f"nbr={summary['transactional_recovery']['after_restart_neighbor_mismatches']}, "
        f"max_score_diff={summary['transactional_recovery']['after_restart_max_score_diff']})",
        f"  Score after restart (A-B)   : {summary['transactional_recovery']['after_restart_score_AB']}",
        f"  Score after restart (C-D)   : {summary['transactional_recovery']['after_restart_score_CD']}",
        f"  Score after restart (X-Y)   : {summary['transactional_recovery']['after_restart_score_XY']}",
    ]
    return "\n".join(lines)

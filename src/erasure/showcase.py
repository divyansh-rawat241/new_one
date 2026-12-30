"""Unified deterministic showcase running the full erase -> recover -> verify lifecycle."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from erasure.dashboard_data import compare_all_policies
from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import (
    NODE_A,
    NODE_B,
    NODE_C,
    NODE_D,
    NODE_X,
    NODE_Y,
    ToyKernel,
    make_kt_demo_stream,
)
from erasure.types import DURABLE_POLICIES, ServiceConfig


def run_showcase(
    *,
    policy: str = "sparse_selective",
    budget_b: int = 65536,
    compare_policies: bool = False,
) -> dict[str, Any]:
    """Execute an isolated end-to-end showcase against real ErasureService & SQLiteStore.

    Steps:
      1. Create an isolated temp SQLite database.
      2. Initialize the chosen durable policy.
      3. Ingest the canonical 4-edge chain (A-B, B-C, X-Y, C-D).
      4. Score probes before deletion.
      5. Atomically delete A-B and capture receipt + repair metrics.
      6. Close and reopen a fresh connection to trigger durable recovery.
      7. Verify bitwise equality against the independent replay oracle.
      8. Run PRAGMA integrity_check, raw-row budget audit, and containment audit.
    """
    if policy not in DURABLE_POLICIES:
        raise ValueError(f"Showcase requires a durable policy in {DURABLE_POLICIES}, got {policy!r}")

    events, target, probes = make_kt_demo_stream(feature_dim=4)
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy=policy,
        num_nodes=6,
        memory_dim=4,
        feature_dim=4,
        horizon_h=4,
        budget_b=int(budget_b),
        shard_size=2,
        checkpoint_interval=2,
        anchor_rollover_chunk=10,
        top_k=3,
    )

    oracle_before = replay_oracle(
        kernel,
        num_nodes=cfg.num_nodes,
        prefix_events=[],
        post_events=events,
        deleted_ids=set(),
        head_position=len(events),
        top_k=cfg.top_k,
        probes=probes,
    )
    oracle_after = replay_oracle(
        kernel,
        num_nodes=cfg.num_nodes,
        prefix_events=[],
        post_events=events,
        deleted_ids={target.event_id},
        head_position=len(events),
        top_k=cfg.top_k,
        probes=probes,
    )

    probe_map = {
        "A-B": (NODE_A, NODE_B, 5.0),
        "C-D": (NODE_C, NODE_D, 5.0),
        "X-Y": (NODE_X, NODE_Y, 5.0),
    }

    with tempfile.TemporaryDirectory(prefix="tgn_erasure_showcase_") as tmpdir:
        db_path = Path(tmpdir) / "showcase.sqlite"
        svc, _ = ErasureService.create_or_open(db_path, kernel, cfg)
        for ev in events:
            svc.append(
                event_id=ev.event_id,
                timestamp=ev.timestamp,
                source=ev.source,
                destination=ev.destination,
                features=ev.features,
                edge_type=ev.edge_type,
            )

        scores_before = {
            label: round(svc.predict(u, v, ts), 6) for label, (u, v, ts) in probe_map.items()
        }
        del_result = svc.delete("showcase-delete-1", target.event_id)
        svc.close()

        # Reopen fresh connection to force real durable recovery from SQLite.
        rec_svc, rec_report = ErasureService.create_or_open(db_path, kernel, cfg)
        recovered_snap = rec_svc.snapshot_state(probes)
        cmp_after = compare_states(recovered_snap, oracle_after)
        integrity = rec_svc.verify_integrity()
        budget_info = rec_svc.budget_breakdown().to_dict()
        rec_svc.close()

    scores_after = {
        label: round(recovered_snap.probe_scores[key], 6) for label, key in probe_map.items()
    }
    oracle_after_scores = {
        label: round(oracle_after.probe_scores[key], 6) for label, key in probe_map.items()
    }
    oracle_before_scores = {
        label: round(oracle_before.probe_scores[key], 6) for label, key in probe_map.items()
    }

    report: dict[str, Any] = {
        "config": {
            "policy": cfg.policy,
            "num_nodes": cfg.num_nodes,
            "memory_dim": cfg.memory_dim,
            "feature_dim": cfg.feature_dim,
            "horizon_h": cfg.horizon_h,
            "budget_b": cfg.budget_b,
            "shard_size": cfg.shard_size,
            "checkpoint_interval": cfg.checkpoint_interval,
            "top_k": cfg.top_k,
            "dataset": "synthetic_kt_chain_4_edges",
        },
        "target_event": {
            "event_id": target.event_id,
            "position": target.position,
            "edge": "A-B",
        },
        "scores": {
            "before_delete": scores_before,
            "oracle_before": oracle_before_scores,
            "after_recover": scores_after,
            "oracle_after": oracle_after_scores,
        },
        "receipt": del_result.receipt.to_dict(),
        "repair_metrics": {
            "neural_updates": del_result.metrics.neural_updates,
            "events_scanned": del_result.metrics.events_scanned,
            "affected_nodes": del_result.metrics.affected_nodes,
            "fragments_reused": del_result.metrics.fragments_reused,
            "fragments_written": del_result.metrics.fragments_written,
            "delete_latency_ms": round(del_result.latency_ms, 3),
            "fallback_reason": del_result.metrics.fallback_reason,
        },
        "recovery": {
            "head_position": rec_report.head_position,
            "active_epoch": rec_report.active_epoch,
            "anchor_cut": rec_report.anchor_cut,
            "loaded_cut": rec_report.loaded_cut,
            "replayed_events": rec_report.replayed_events,
            "used_replay_fallback": rec_report.used_replay_fallback,
            "recovery_latency_ms": round(rec_report.recovery_latency_ms, 3),
            "exact_match_oracle": cmp_after.exact_match,
            "memory_mismatches": cmp_after.memory_byte_mismatches,
            "timestamp_mismatches": cmp_after.timestamp_mismatches,
            "neighbor_mismatches": cmp_after.neighbor_mismatches,
            "max_score_abs_diff": cmp_after.max_score_abs_diff,
        },
        "budget": budget_info,
        "integrity": integrity,
        "all_checks_passed": bool(
            cmp_after.exact_match
            and integrity["all_ok"]
            and del_result.receipt.status == "deleted"
        ),
    }

    if compare_policies:
        report["policy_comparison"] = compare_all_policies(
            target_event_id=target.event_id,
            budget_b=cfg.budget_b,
        )

    return report


def format_showcase_output(report: dict[str, Any]) -> str:
    cfg = report["config"]
    rec = report["recovery"]
    met = report["repair_metrics"]
    bud = report["budget"]
    integ = report["integrity"]

    lines = [
        "=== TGN Crash-Durable Erasure Showcase ===",
        f"Policy: {cfg['policy']}  |  Budget: {cfg['budget_b']} B  |  Stream: A-B, B-C, X-Y, C-D (synthetic)",
        "",
        "1. Link scores (A-B deleted, C-D downstream, X-Y unrelated):",
        f"   Before delete : {report['scores']['before_delete']}",
        f"   After recover : {report['scores']['after_recover']}",
        f"   Oracle target : {report['scores']['oracle_after']}",
        "",
        "2. Deletion receipt & repair work:",
        f"   Receipt       : {json.dumps(report['receipt'])}",
        f"   Repair        : updates={met['neural_updates']}, scanned={met['events_scanned']}, "
        f"affected_nodes={met['affected_nodes']}, reused_frags={met['fragments_reused']}, "
        f"written_frags={met['fragments_written']}, delete_ms={met['delete_latency_ms']}",
        "",
        "3. Recovery & exactness check (fresh SQLite reopen):",
        f"   State         : head={rec['head_position']}, epoch={rec['active_epoch']}, "
        f"loaded_cut={rec['loaded_cut']}, replayed={rec['replayed_events']}, "
        f"recovery_ms={rec['recovery_latency_ms']}",
        f"   Exact match   : {rec['exact_match_oracle']} "
        f"(mem={rec['memory_mismatches']}, ts={rec['timestamp_mismatches']}, "
        f"nbr={rec['neighbor_mismatches']}, max_diff={rec['max_score_abs_diff']})",
        "",
        "4. Budget & integrity audit:",
        f"   Repair bytes  : {bud['total_repair_bytes']} / {bud['budget_b']} B "
        f"(within_budget={bud['within_budget']})",
        f"   SQLite check  : {integ['sqlite_integrity']}",
        f"   Raw-row audit : exact_match={integ['budget_audit']['exact_match']}, "
        f"within_budget_raw={integ['budget_audit']['within_budget_raw']}",
        f"   Containment   : clean={integ['containment_audit']['clean']}, "
        f"tombstones={integ['containment_audit']['tombstone_count']}",
        "",
        f"RESULT: {'PASS' if report['all_checks_passed'] else 'FAIL'}",
    ]

    if "policy_comparison" in report:
        lines.extend(["", "5. Durable policy comparison (same scenario & budget):"])
        lines.append(
            f"   {'policy':24s} {'upd':>4s} {'aff':>4s} {'reuse':>5s} {'bytes':>7s} {'del_ms':>7s} {'rec_ms':>7s} {'exact':>6s}"
        )
        for row in report["policy_comparison"]:
            lines.append(
                f"   {row['policy']:24s} {row['neural_updates']:4d} {row['affected_nodes']:4d} "
                f"{row['fragments_reused']:5d} {row['total_repair_bytes']:7d} "
                f"{row['delete_latency_ms']:7.2f} {row['recovery_latency_ms']:7.2f} "
                f"{str(row['exact_match']):>6s}"
            )

    return "\n".join(lines)


def write_showcase_report(report: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path

"""Pure-Python backend helpers for the optional Streamlit dashboard and showcase.

All outputs come directly from real ``ErasureService``, ``SQLiteStore``,
``replay_oracle``, and Matplotlib calls — no Streamlit import is required here so
every function is directly unit-testable with pytest.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from erasure.replay import compare_states, replay_oracle  # noqa: E402
from erasure.service import ErasureService  # noqa: E402
from erasure.toy import (  # noqa: E402
    NODE_A,
    NODE_B,
    NODE_C,
    NODE_D,
    NODE_X,
    NODE_Y,
    ToyKernel,
    make_kt_demo_stream,
)
from erasure.types import DURABLE_POLICIES, Event, ServiceConfig  # noqa: E402

NODE_LABELS: dict[int, str] = {
    NODE_A: "A",
    NODE_B: "B",
    NODE_C: "C",
    NODE_D: "D",
    NODE_X: "X",
    NODE_Y: "Y",
}

NODE_POSITIONS: dict[int, tuple[float, float]] = {
    NODE_A: (0.0, 1.0),
    NODE_B: (1.5, 1.0),
    NODE_C: (3.0, 1.0),
    NODE_D: (4.5, 1.0),
    NODE_X: (1.5, -0.35),
    NODE_Y: (3.0, -0.35),
}


def compute_forward_dependency_region(
    events: list[Event],
    target_event_id: str,
) -> dict[str, Any]:
    """Trace exact causal forward propagation from ``target_event_id`` along the stream."""
    target = next((e for e in events if e.event_id == target_event_id), None)
    if target is None:
        raise ValueError(f"Unknown event_id: {target_event_id!r}")

    affected_nodes: set[int] = {target.source, target.destination}
    affected_edge_ids: set[str] = {target.event_id}
    recomputed_edge_ids: set[str] = set()

    for ev in sorted(events, key=lambda e: e.position):
        if ev.position <= target.position:
            continue
        if ev.source in affected_nodes or ev.destination in affected_nodes:
            affected_nodes.add(ev.source)
            affected_nodes.add(ev.destination)
            affected_edge_ids.add(ev.event_id)
            recomputed_edge_ids.add(ev.event_id)

    reusable_nodes = sorted({n for e in events for n in (e.source, e.destination)} - affected_nodes)
    reusable_edge_ids = sorted(e.event_id for e in events if e.event_id not in affected_edge_ids)
    return {
        "target_event_id": target.event_id,
        "target_position": target.position,
        "affected_nodes": sorted(affected_nodes),
        "reusable_nodes": reusable_nodes,
        "recomputed_edge_ids": sorted(recomputed_edge_ids),
        "reusable_edge_ids": reusable_edge_ids,
    }


def list_demo_events() -> list[dict[str, Any]]:
    """Return metadata for the canonical 4-edge demo stream."""
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    return [
        {
            "position": ev.position,
            "event_id": ev.event_id,
            "label": f"{ev.position}: {NODE_LABELS[ev.source]}-{NODE_LABELS[ev.destination]} ({ev.event_id})",
            "source": ev.source,
            "destination": ev.destination,
            "source_label": NODE_LABELS[ev.source],
            "destination_label": NODE_LABELS[ev.destination],
            "timestamp": ev.timestamp,
        }
        for ev in events
    ]


def run_dashboard_scenario(
    *,
    policy: str = "sparse_selective",
    target_event_id: str | None = None,
    budget_b: int = 65536,
) -> dict[str, Any]:
    """Run an isolated real ingest -> delete -> recover -> verify lifecycle for the dashboard."""
    if policy not in DURABLE_POLICIES:
        raise ValueError(f"Expected a durable policy in {DURABLE_POLICIES}, got {policy!r}")

    events, default_target, probes = make_kt_demo_stream(feature_dim=4)
    chosen_id = target_event_id or default_target.event_id
    target = next((e for e in events if e.event_id == chosen_id), None)
    if target is None:
        raise ValueError(f"Unknown target_event_id: {chosen_id!r}")

    dep = compute_forward_dependency_region(events, target.event_id)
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

    with tempfile.TemporaryDirectory(prefix="tgn_dashboard_") as td:
        db_path = Path(td) / "demo.sqlite"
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
            name: round(svc.predict(u, v, ts), 6) for name, (u, v, ts) in probe_map.items()
        }
        del_res = svc.delete("dash-del-1", target.event_id)
        svc.close()

        rec_svc, rec_report = ErasureService.create_or_open(db_path, kernel, cfg)
        snap = rec_svc.snapshot_state(probes)
        cmp_after = compare_states(snap, oracle_after)
        integrity = rec_svc.verify_integrity()
        budget = rec_svc.budget_breakdown().to_dict()
        remaining_events = rec_svc.store.event_count()
        rec_svc.close()

    scores_after = {name: round(snap.probe_scores[k], 6) for name, k in probe_map.items()}
    affected_node_labels = [NODE_LABELS[n] for n in dep["affected_nodes"]]
    reusable_node_labels = [NODE_LABELS[n] for n in dep["reusable_nodes"]]

    # Shard coloring based strictly on actual config shard assignment (shard_size=2).
    affected_shards = sorted({cfg.shard_of(n) for n in dep["affected_nodes"]})
    reusable_shards = sorted(set(range(cfg.num_shards())) - set(affected_shards))

    lifecycle = [
        {
            "stage": "Ingest interaction",
            "status": "done",
            "detail": f"Appended {len(events)} ordered events into SQLite WAL store.",
        },
        {
            "stage": "Update temporal memories",
            "status": "done",
            "detail": f"Computed endpoint GRU memories for {cfg.num_nodes} nodes (shard_size={cfg.shard_size}).",
        },
        {
            "stage": "Request deletion",
            "status": "done",
            "detail": f"Submitted request_id='dash-del-1' targeting {target.event_id} (pos={target.position}).",
        },
        {
            "stage": "Identify affected state",
            "status": "done",
            "detail": (
                f"Forward causal cone touches nodes {affected_node_labels}; "
                f"engine reported affected_nodes={del_res.metrics.affected_nodes}."
            ),
        },
        {
            "stage": "Repair persistent state",
            "status": "done",
            "detail": (
                f"Policy '{policy}': neural_updates={del_res.metrics.neural_updates}, "
                f"reused_frags={del_res.metrics.fragments_reused}, "
                f"written_frags={del_res.metrics.fragments_written}."
            ),
        },
        {
            "stage": "Commit deletion",
            "status": "done" if del_res.receipt.status == "deleted" else "warning",
            "detail": (
                f"status={del_res.receipt.status}, epoch={del_res.receipt.epoch}, "
                f"bytes={budget['total_repair_bytes']}/{budget['budget_b']} B."
            ),
        },
        {
            "stage": "Recover / reopen",
            "status": "done",
            "detail": (
                f"Reopened fresh DB: loaded_cut={rec_report.loaded_cut}, "
                f"replayed={rec_report.replayed_events}, latency={rec_report.recovery_latency_ms:.3f} ms."
            ),
        },
        {
            "stage": "Verify exactness",
            "status": "done" if (cmp_after.exact_match and integrity["all_ok"]) else "error",
            "detail": (
                f"oracle_exact={cmp_after.exact_match} (max_diff={cmp_after.max_score_abs_diff}), "
                f"integrity_all_ok={integrity['all_ok']}."
            ),
        },
    ]

    return {
        "overview": {
            "policy": cfg.policy,
            "epoch": rec_report.active_epoch,
            "event_count": remaining_events,
            "initial_event_count": len(events),
            "active_nodes": cfg.num_nodes,
            "budget_b": cfg.budget_b,
            "used_bytes": budget["total_repair_bytes"],
            "remaining_bytes": max(0, cfg.budget_b - budget["total_repair_bytes"]),
            "utilization": round(budget["total_repair_bytes"] / cfg.budget_b, 4) if cfg.budget_b else 0.0,
            "within_budget": bool(budget["within_budget"]),
            "integrity_ok": bool(integrity["all_ok"]),
        },
        "events": list_demo_events(),
        "dependency": {
            **dep,
            "affected_node_labels": affected_node_labels,
            "reusable_node_labels": reusable_node_labels,
            "affected_shards": affected_shards,
            "reusable_shards": reusable_shards,
        },
        "scores": {
            "before_delete": scores_before,
            "after_recover": scores_after,
            "oracle_after": {name: round(oracle_after.probe_scores[k], 6) for name, k in probe_map.items()},
        },
        "receipt": del_res.receipt.to_dict(),
        "metrics": {
            "neural_updates": del_res.metrics.neural_updates,
            "events_scanned": del_res.metrics.events_scanned,
            "affected_nodes": del_res.metrics.affected_nodes,
            "fragments_reused": del_res.metrics.fragments_reused,
            "fragments_written": del_res.metrics.fragments_written,
            "delete_latency_ms": round(del_res.latency_ms, 3),
            "recovery_latency_ms": round(rec_report.recovery_latency_ms, 3),
            "replayed_events": rec_report.replayed_events,
            "fallback_reason": del_res.metrics.fallback_reason,
            "exact_match": cmp_after.exact_match,
        },
        "lifecycle": lifecycle,
        "budget": budget,
        "integrity": integrity,
        "raw_events": events,
    }


def compare_all_policies(
    *,
    target_event_id: str | None = None,
    budget_b: int = 65536,
) -> list[dict[str, Any]]:
    """Compare all 5 durable policies on the exact same deterministic scenario."""
    rows: list[dict[str, Any]] = []
    for policy in DURABLE_POLICIES:
        res = run_dashboard_scenario(
            policy=policy,
            target_event_id=target_event_id,
            budget_b=budget_b,
        )
        m = res["metrics"]
        ov = res["overview"]
        rows.append(
            {
                "policy": policy,
                "neural_updates": m["neural_updates"],
                "events_scanned": m["events_scanned"],
                "affected_nodes": m["affected_nodes"],
                "fragments_reused": m["fragments_reused"],
                "fragments_written": m["fragments_written"],
                "total_repair_bytes": ov["used_bytes"],
                "budget_utilization": ov["utilization"],
                "delete_latency_ms": m["delete_latency_ms"],
                "recovery_latency_ms": m["recovery_latency_ms"],
                "exact_match": m["exact_match"],
                "integrity_ok": ov["integrity_ok"],
                "fallback_reason": m["fallback_reason"] or "none",
            }
        )
    return rows


def render_temporal_graph_figure(scenario: dict[str, Any]) -> plt.Figure:
    """Render the interactive temporal chain highlighting deleted, affected, and reused state."""
    dep = scenario["dependency"]
    events: list[Event] = scenario["raw_events"]
    target_id = dep["target_event_id"]
    affected_nodes = set(dep["affected_nodes"])
    recomputed_edges = set(dep["recomputed_edge_ids"])

    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    for ev in events:
        x1, y1 = NODE_POSITIONS[ev.source]
        x2, y2 = NODE_POSITIONS[ev.destination]
        if ev.event_id == target_id:
            color, style, lw, tag = "#dc2626", "--", 3.0, f"{ev.position}: {ev.event_id} (DELETED)"
        elif ev.event_id in recomputed_edges:
            color, style, lw, tag = "#d97706", "-", 2.6, f"{ev.position}: {ev.event_id} (recomputed)"
        else:
            color, style, lw, tag = "#16a34a", "-", 2.4, f"{ev.position}: {ev.event_id} (reused)"

        ax.plot([x1, x2], [y1, y2], color=color, linestyle=style, linewidth=lw, zorder=1)
        ax.text(
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0 + 0.16,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=color,
            fontweight="bold",
        )

    for nid, (x, y) in NODE_POSITIONS.items():
        is_aff = nid in affected_nodes
        face = "#fef3c7" if is_aff else "#dcfce7"
        edge = "#d97706" if is_aff else "#16a34a"
        ax.scatter([x], [y], s=780, facecolor=face, edgecolor=edge, linewidth=2.2, zorder=2)
        ax.text(x, y, NODE_LABELS[nid], ha="center", va="center", fontsize=12, fontweight="bold", color="#0f172a", zorder=3)
        state_lbl = "affected" if is_aff else "reusable"
        ax.text(x, y - 0.25, state_lbl, ha="center", va="top", fontsize=7.5, color="#475569")

    # Small inline legend matching actual colors
    legend_handles = [
        plt.Line2D([0], [0], color="#dc2626", lw=2.8, ls="--", label="Deleted target"),
        plt.Line2D([0], [0], color="#d97706", lw=2.6, label="Affected / recomputed"),
        plt.Line2D([0], [0], color="#16a34a", lw=2.4, label="Clean / reusable"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=7.8, frameon=True, facecolor="white")
    ax.set_xlim(-0.55, 5.05)
    ax.set_ylim(-0.85, 1.55)
    ax.axis("off")
    ax.set_title(
        f"Causal Dependency Region After Deleting {target_id}  "
        f"(affected shards: {dep['affected_shards']}, reusable shards: {dep['reusable_shards']})",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    return fig

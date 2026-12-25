"""Summarize raw benchmark JSONL rows into Markdown tables and Matplotlib figures."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# Ensure writable Matplotlib cache dir inside sandboxes
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["budget_label"], r["policy"], int(r["budget_b"]))
        groups[key].append(r)

    summary: list[dict[str, Any]] = []
    for (dataset, blabel, policy, budget_b), items in sorted(groups.items()):
        del_lats = [float(x["delete_latency_ms"]) for x in items]
        rec_lats = [float(x["recovery_latency_ms"]) for x in items]
        updates = [float(x["neural_updates"]) for x in items]
        scanned = [float(x["events_scanned"]) for x in items]
        rep_bytes = [float(x["committed_repair_bytes_after"]) for x in items]
        aff_frac = [float(x["affected_fraction"]) for x in items]
        fb_count = sum(1 for x in items if x["fallback_reason"] is not None)
        mismatches = sum(
            int(x["memory_mismatches"]) + int(x["timestamp_mismatches"]) + int(x["neighbor_mismatches"])
            for x in items
        )
        max_score_diff = max(float(x["max_score_diff"]) for x in items)
        summary.append(
            {
                "dataset": dataset,
                "budget_label": blabel,
                "budget_b": budget_b,
                "policy": policy,
                "n": len(items),
                "del_p50_ms": float(np.percentile(del_lats, 50)),
                "del_p95_ms": float(np.percentile(del_lats, 95)),
                "rec_p50_ms": float(np.percentile(rec_lats, 50)),
                "rec_p95_ms": float(np.percentile(rec_lats, 95)),
                "mean_neural_updates": float(np.mean(updates)),
                "mean_events_scanned": float(np.mean(scanned)),
                "mean_repair_bytes": float(np.mean(rep_bytes)),
                "mean_affected_frac": float(np.mean(aff_frac)),
                "fallback_rate": fb_count / max(1, len(items)),
                "mismatches": mismatches,
                "max_score_diff": max_score_diff,
            }
        )
    return summary


def format_markdown_table(summary: list[dict[str, Any]]) -> str:
    header = (
        "| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | "
        "Rec p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for s in summary:
        lines.append(
            f"| {s['dataset']} | {s['budget_label']} ({s['budget_b']} B) | `{s['policy']}` | "
            f"{s['n']} | {s['del_p50_ms']:.2f} | {s['del_p95_ms']:.2f} | "
            f"{s['rec_p50_ms']:.2f} | {s['mean_neural_updates']:.1f} | "
            f"{s['mean_repair_bytes']:.0f} | {s['fallback_rate']*100:.0f}% | {s['mismatches']} |"
        )
    return "\n".join(lines)


def generate_figures(rows: list[dict[str, Any]], summary: list[dict[str, Any]], fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    policies = sorted({s["policy"] for s in summary})
    palette = {
        "periodic_replay": "#6b7280",
        "sparse_replay": "#0284c7",
        "dense_journal": "#d97706",
        "sparse_selective": "#059669",
        "sparse_selective_value": "#7c3aed",
    }
    markers = {
        "periodic_replay": "s",
        "sparse_replay": "^",
        "dense_journal": "D",
        "sparse_selective": "o",
        "sparse_selective_value": "*",
    }

    # Figure 1 (DECISIVE FIGURE):
    # Top row: p95 deletion latency vs committed repair storage (one panel per dataset)
    # Bottom row: p95 cold recovery latency vs committed repair storage (same x-axis!)
    datasets = sorted({s["dataset"] for s in summary})
    ncols = max(1, len(datasets))
    fig, axes = plt.subplots(2, ncols, figsize=(6.2 * ncols, 7.6), sharex="col", squeeze=False)
    for col, ds in enumerate(datasets):
        ax_del = axes[0, col]
        ax_rec = axes[1, col]
        for pol in policies:
            pts = [s for s in summary if s["dataset"] == ds and s["policy"] == pol]
            pts.sort(key=lambda x: x["budget_b"])
            if not pts:
                continue
            xs = [p["mean_repair_bytes"] / 1024.0 for p in pts]
            ys_del = [p["del_p95_ms"] for p in pts]
            ys_rec = [p["rec_p95_ms"] for p in pts]
            ax_del.plot(
                xs, ys_del, marker=markers.get(pol, "o"), linewidth=2, markersize=6,
                label=pol, color=palette.get(pol),
            )
            ax_rec.plot(
                xs, ys_rec, marker=markers.get(pol, "o"), linewidth=2, markersize=6,
                label=pol, color=palette.get(pol),
            )
        ax_del.set_title(f"{ds}: Deletion p95 vs Repair Storage")
        ax_del.set_ylabel("Delete p95 latency (ms)")
        ax_del.grid(True, linestyle="--", alpha=0.4)
        ax_del.legend(fontsize=8)

        ax_rec.set_title(f"{ds}: Cold Recovery p95 vs Repair Storage")
        ax_rec.set_xlabel("Committed repair artifacts (KiB)")
        ax_rec.set_ylabel("Recovery p95 latency (ms)")
        ax_rec.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = fig_dir / "storage_vs_latency.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: Stage-level latency profile for sparse_selective (if timing columns present)
    prof_rows = [
        r for r in rows
        if r.get("policy") in ("sparse_selective", "sparse_selective_value")
        and r.get("budget_label") in ("medium", "generous")
        and "forward_scan_ms" in r
    ]
    if prof_rows:
        fig, ax = plt.subplots(figsize=(9.0, 4.4))
        prof_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in prof_rows:
            short_pol = "sel_value" if r["policy"] == "sparse_selective_value" else "selective"
            prof_groups[f"{r['dataset']}\n{short_pol}\n({r['budget_label']})"].append(r)
        keys = sorted(prof_groups.keys())
        x = np.arange(len(keys))
        scan = np.array([np.mean([float(i.get("forward_scan_ms", 0.0)) for i in prof_groups[k]]) for k in keys])
        recon = np.array([np.mean([float(i.get("reconstruct_ms", 0.0)) for i in prof_groups[k]]) for k in keys])
        cio = np.array([np.mean([float(i.get("checkpoint_io_ms", 0.0)) for i in prof_groups[k]]) for k in keys])
        com = np.array([max(0.0, np.mean([float(i.get("commit_ms", 0.0)) - float(i.get("checkpoint_io_ms", 0.0)) for i in prof_groups[k]])) for k in keys])
        ax.bar(x, scan, label="forward_scan", color="#0284c7")
        ax.bar(x, recon, bottom=scan, label="reconstruct", color="#059669")
        ax.bar(x, cio, bottom=scan + recon, label="checkpoint_io", color="#d97706")
        ax.bar(x, com, bottom=scan + recon + cio, label="commit_other", color="#6b7280")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, fontsize=8)
        ax.set_ylabel("Mean time (ms)")
        ax.set_title("Stage-Level Profile of Selective Repair")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p_prof = fig_dir / "repair_profile.png"
        fig.savefig(p_prof, dpi=150)
        plt.close(fig)
        saved.append(str(p_prof))

    # Figure 2: Affected node fraction vs neural updates (shows when selective beats replay)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for pol in policies:
        pts = [r for r in rows if r["policy"] == pol and r["budget_label"] == "medium"]
        if not pts:
            pts = [r for r in rows if r["policy"] == pol]
        if not pts:
            continue
        xs = [float(p["affected_fraction"]) for p in pts]
        ys = [float(p["neural_updates"]) for p in pts]
        ax.scatter(xs, ys, alpha=0.7, s=28, label=pol, color=palette.get(pol))
    ax.set_title("Affected Node Fraction vs Neural Transitions (medium budget)")
    ax.set_xlabel("Affected node fraction")
    ax.set_ylabel("Neural transition updates")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    p2 = fig_dir / "affected_vs_updates.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # Figure 3: Recovery latency p50 by budget and policy
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = sorted({s["budget_label"] for s in summary}, key=lambda b: next(s["budget_b"] for s in summary if s["budget_label"] == b))
    x = np.arange(len(labels))
    width = 0.8 / max(1, len(policies))
    for idx, pol in enumerate(policies):
        vals = []
        for bl in labels:
            matches = [s["rec_p50_ms"] for s in summary if s["policy"] == pol and s["budget_label"] == bl]
            vals.append(float(np.mean(matches)) if matches else 0.0)
        ax.bar(x + idx * width, vals, width=width, label=pol, color=palette.get(pol))
    ax.set_xticks(x + width * (len(policies) - 1) / 2.0)
    ax.set_xticklabels(labels)
    ax.set_title("Cold Recovery Latency (p50) Across Storage Budgets")
    ax.set_ylabel("Recovery p50 latency (ms)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    p3 = fig_dir / "recovery_latency.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def summarize_stratified(rows: list[dict[str, Any]], stratum_field: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("budget_label") != "medium":
            continue
        key = (r["dataset"], r["policy"], stratum_field, str(r[stratum_field]))
        groups[key].append(r)
    out: list[dict[str, Any]] = []
    for (dataset, policy, field_name, field_val), items in sorted(groups.items()):
        lats = [float(x["delete_latency_ms"]) for x in items]
        updates = [float(x["neural_updates"]) for x in items]
        aff = [float(x["affected_fraction"]) for x in items]
        out.append(
            {
                "dataset": dataset,
                "policy": policy,
                "stratum": f"{field_name}={field_val}",
                "n": len(items),
                "del_p50_ms": float(np.percentile(lats, 50)),
                "del_p95_ms": float(np.percentile(lats, 95)),
                "mean_neural_updates": float(np.mean(updates)),
                "mean_affected_frac": float(np.mean(aff)),
            }
        )
    return out


def format_stratified_table(items: list[dict[str, Any]]) -> str:
    header = (
        "| Dataset | Policy | Stratum (medium B) | N | Del p50 (ms) | Del p95 (ms) | "
        "Neural Updates | Affected Frac |\n"
        "|---|---|---|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for s in items:
        lines.append(
            f"| {s['dataset']} | `{s['policy']}` | {s['stratum']} | {s['n']} | "
            f"{s['del_p50_ms']:.2f} | {s['del_p95_ms']:.2f} | "
            f"{s['mean_neural_updates']:.1f} | {s['mean_affected_frac']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.report")
    parser.add_argument("--input", required=True, help="Input JSONL file from benchmark")
    parser.add_argument("--figures-dir", default="run/figures")
    parser.add_argument("--output-md", default="run/summary.md")
    args = parser.parse_args(argv)

    inp = Path(args.input)
    rows = load_jsonl(inp)
    if not rows:
        print("No rows found.")
        return 1
    summary = summarize_groups(rows)
    table = format_markdown_table(summary)
    strat_age = summarize_stratified(rows, "age_bucket")
    strat_act = summarize_stratified(rows, "activity_bucket")
    strat_table = format_stratified_table(strat_age + strat_act)
    figs = generate_figures(rows, summary, Path(args.figures_dir))

    md_lines = [
        "# Benchmark Summary",
        "",
        f"Source: `{inp}` ({len(rows)} rows)",
        "",
        "## Overall (by dataset, budget, policy)",
        "",
        table,
        "",
        "## Stratified Breakdown (medium budget: recent vs old, low vs high endpoint activity)",
        "",
        strat_table,
        "",
        "Figures:",
        *[f"- `{f}`" for f in figs],
    ]
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(table)
    print("\n" + strat_table)
    print("\nGenerated figures:", ", ".join(figs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

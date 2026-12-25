"""Controlled 600-vs-1200 confound sweep on real MOOC (and Wikipedia):
Fixes stream_length=1200 while varying H in {120, 240} (ckpt_interval=40 fixed),
and fixes H=120 while varying stream_length in {600, 1200} (ckpt_interval=40 fixed),
to cleanly isolate whether the MOOC shift came from H or from stream length/node count.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.benchmark import run_benchmark


def _summarize(path: Path) -> dict[str, dict[str, float]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {}
    for pol in sorted({r["policy"] for r in rows}):
        items = [r for r in rows if r["policy"] == pol and r["budget_label"] == "medium"]
        lats = [float(x["delete_latency_ms"]) for x in items]
        out[pol] = {
            "n": len(items),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "mean_updates": float(np.mean([x["neural_updates"] for x in items])),
            "mean_repair_bytes": float(np.mean([x["committed_repair_bytes_after"] for x in items])),
            "mismatches": sum(int(x["memory_mismatches"]) + int(x["timestamp_mismatches"]) + int(x["neighbor_mismatches"]) for x in items),
        }
    return out


def main() -> int:
    out_dir = Path("run/agy_out/confound")
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        ("mooc_len600_H120", {"dataset": "mooc", "data_dir": "data", "max_events": 600, "horizon_h": 120}),
        ("mooc_len1200_H120", {"dataset": "mooc", "data_dir": "data", "max_events": 1200, "horizon_h": 120}),
        ("mooc_len1200_H240", {"dataset": "mooc", "data_dir": "data", "max_events": 1200, "horizon_h": 240}),
    ]
    summary = {}
    for name, overrides in configs:
        cfg = {
            "model_seed": 17,
            "workload_seed": 2025,
            "feature_dim": 8,
            "memory_dim": 16,
            "train_epochs": 2,
            "shard_size": 8,
            "checkpoint_interval": 40,
            "value_candidate_interval": 20,
            "top_k": 5,
            "work_limit": 5000,
            "num_requests": 40,
            "policies": ["periodic_replay", "sparse_selective", "sparse_selective_value"],
            "budget_multipliers": {"medium": 2.5},
            "verify_oracle": True,
            **overrides,
        }
        out_jsonl = out_dir / f"{name}.jsonl"
        meta = run_benchmark(cfg, output_path=out_jsonl)
        summary[name] = {
            "num_nodes_budget": meta["resolved_budgets"]["medium"],
            "stats": _summarize(out_jsonl),
        }

    (out_dir / "confound_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("| Cell (MOOC, ckpt=40, medium=2.5x) | Policy | N | p50 (ms) | p95 (ms) | Mean Updates | Mismatches |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for name, data in summary.items():
        for pol, s in data["stats"].items():
            print(f"| {name} | `{pol}` | {s['n']} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | {s['mean_updates']:.1f} | {s['mismatches']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

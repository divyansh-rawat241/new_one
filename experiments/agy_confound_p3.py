"""Part D: Scaled controlled MOOC confound sweep (N=100/cell, max possible inside H=120,
with 2,000-resample bootstrap 95% CIs on p50, p95, and mean neural updates).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.benchmark import run_benchmark


def _boot_ci(vals: list[float], stat_fn, n_boot: int = 2000, seed: int = 0) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    pt = float(stat_fn(arr))
    rng = np.random.default_rng(seed)
    bs = [stat_fn(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return [pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main() -> int:
    from experiments._safe_out import safe_output_path
    out_dir = safe_output_path("confound_scaled.json", default_dir="run/agy_out/reruns/confound_scaled").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use N=100 per cell (83% of H=120 window; deterministic uniform without replacement)
    cells = [
        ("mooc_len600_H120", {"dataset": "mooc", "data_dir": "data", "max_events": 600, "horizon_h": 120}),
        ("mooc_len1200_H120", {"dataset": "mooc", "data_dir": "data", "max_events": 1200, "horizon_h": 120}),
        ("mooc_len1200_H240", {"dataset": "mooc", "data_dir": "data", "max_events": 1200, "horizon_h": 240}),
    ]
    summary = {}
    for name, ov in cells:
        cfg = {
            "model_seed": 17, "workload_seed": 3030, "feature_dim": 8, "memory_dim": 16,
            "train_epochs": 2, "shard_size": 8, "checkpoint_interval": 40,
            "value_candidate_interval": 20, "top_k": 5, "work_limit": 5000,
            "num_requests": 100,
            "policies": ["periodic_replay", "sparse_selective", "sparse_selective_value"],
            "budget_multipliers": {"medium": 2.5},
            "verify_oracle": True,
            **ov,
        }
        jsonl = out_dir / f"{name}.jsonl"
        run_benchmark(cfg, output_path=jsonl)
        rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        cell_out = {}
        for pol in ("periodic_replay", "sparse_selective", "sparse_selective_value"):
            items = [r for r in rows if r["policy"] == pol]
            lats = [float(x["delete_latency_ms"]) for x in items]
            ups = [float(x["neural_updates"]) for x in items]
            cell_out[pol] = {
                "n": len(items),
                "p50_ci_ms": _boot_ci(lats, lambda a: np.percentile(a, 50)),
                "p95_ci_ms": _boot_ci(lats, lambda a: np.percentile(a, 95)),
                "updates_mean_ci": _boot_ci(ups, np.mean),
                "mismatches": sum(int(x["memory_mismatches"]) + int(x["timestamp_mismatches"]) + int(x["neighbor_mismatches"]) for x in items),
            }
        summary[name] = cell_out

    (out_dir / "confound_scaled.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== Scaled Controlled MOOC Confound Sweep (ckpt=40, medium=2.5x, N=100/cell) ===")
    print("| Cell | Policy | N | p50 [95% CI] (ms) | p95 [95% CI] (ms) | Updates [95% CI] | MM |")
    print("|---|---|---:|---|---|---|---:|")
    for name, cdata in summary.items():
        for pol, s in cdata.items():
            print(
                f"| {name} | `{pol}` | {s['n']} | "
                f"{s['p50_ci_ms'][0]:.2f} [{s['p50_ci_ms'][1]:.2f},{s['p50_ci_ms'][2]:.2f}] | "
                f"{s['p95_ci_ms'][0]:.2f} [{s['p95_ci_ms'][1]:.2f},{s['p95_ci_ms'][2]:.2f}] | "
                f"{s['updates_mean_ci'][0]:.1f} [{s['updates_mean_ci'][1]:.1f},{s['updates_mean_ci'][2]:.1f}] | {s['mismatches']} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Gate 3.1: Unconfounded matched-interval policy & budget benchmark, density vs eviction
ablation, and live-DB sequential multi-delete stress test.

Writes strictly to run/agy_out/phase11_remediation/storage/ (never overwrites archives).
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from erasure.types import DURABLE_POLICIES
from experiments.audit_fairness import audit_jsonl
from experiments.benchmark import run_benchmark

OUT_DIR = Path("run/agy_out/phase11_remediation/storage")


def _summarize_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["budget_label"], r["policy"], int(r["checkpoint_interval"]))].append(r)
    summary = []
    for (ds, bl, pol, ci), rs in sorted(groups.items()):
        lats = sorted(float(r["delete_latency_ms"]) for r in rs)
        p50 = lats[len(lats) // 2]
        p95 = lats[int(0.95 * (len(lats) - 1))]
        summary.append({
            "dataset": ds,
            "budget_label": bl,
            "budget_b": int(rs[0]["budget_b"]),
            "policy": pol,
            "checkpoint_interval": ci,
            "n": len(rs),
            "p50_ms": p50,
            "p95_ms": p95,
            "mean_updates": float(statistics.mean(r["neural_updates"] for r in rs)),
            "mean_repair_bytes": float(statistics.mean(r["committed_repair_bytes_after"] for r in rs)),
            "fallback_counts": dict(Counter(str(r["fallback_reason"]) for r in rs if r["fallback_reason"] is not None)),
            "fallback_rate": sum(1 for r in rs if r["fallback_reason"] is not None) / len(rs),
            "mismatches": sum(int(r["memory_mismatches"]) + int(r["timestamp_mismatches"]) + int(r["neighbor_mismatches"]) for r in rs),
        })
    return {"file": str(path), "total_rows": len(rows), "cells": summary}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audits: dict[str, Any] = {}
    summaries: dict[str, Any] = {}

    jobs = [
        # 1) Full matched checkpoint_interval=40 across ALL 5 policies and ALL 3 budgets
        (
            "matched_wiki_1200",
            {
                "dataset": "wikipedia", "data_dir": "data", "model_seed": 17, "workload_seed": 1201,
                "max_events": 1200, "feature_dim": 8, "memory_dim": 16, "train_epochs": 2,
                "horizon_h": 240, "shard_size": 8, "checkpoint_interval": 40, "top_k": 5,
                "work_limit": 5000, "num_requests": 100, "policies": list(DURABLE_POLICIES),
                "budget_multipliers": {"tight": 1.25, "medium": 2.5, "generous": 6.0},
                "randomize_policy_order": True, "sequential_multi_delete": False, "verify_oracle": True,
            },
        ),
        (
            "matched_mooc_1200",
            {
                "dataset": "mooc", "data_dir": "data", "model_seed": 17, "workload_seed": 1202,
                "max_events": 1200, "feature_dim": 8, "memory_dim": 16, "train_epochs": 2,
                "horizon_h": 240, "shard_size": 8, "checkpoint_interval": 40, "top_k": 5,
                "work_limit": 5000, "num_requests": 100, "policies": list(DURABLE_POLICIES),
                "budget_multipliers": {"tight": 1.25, "medium": 2.5, "generous": 6.0},
                "randomize_policy_order": True, "sequential_multi_delete": False, "verify_oracle": True,
            },
        ),
        # 2) Isolated density vs eviction ablation: BOTH sparse_selective & sparse_selective_value at ckpt=20!
        (
            "density_ablation_wiki_ckpt20",
            {
                "dataset": "wikipedia", "data_dir": "data", "model_seed": 17, "workload_seed": 1201,
                "max_events": 1200, "feature_dim": 8, "memory_dim": 16, "train_epochs": 2,
                "horizon_h": 240, "shard_size": 8, "checkpoint_interval": 20, "top_k": 5,
                "work_limit": 5000, "num_requests": 100,
                "policies": ["sparse_selective", "sparse_selective_value"],
                "budget_multipliers": {"medium": 2.5, "generous": 6.0},
                "randomize_policy_order": True, "sequential_multi_delete": False, "verify_oracle": True,
            },
        ),
        (
            "density_ablation_mooc_ckpt20",
            {
                "dataset": "mooc", "data_dir": "data", "model_seed": 17, "workload_seed": 1202,
                "max_events": 1200, "feature_dim": 8, "memory_dim": 16, "train_epochs": 2,
                "horizon_h": 240, "shard_size": 8, "checkpoint_interval": 20, "top_k": 5,
                "work_limit": 5000, "num_requests": 100,
                "policies": ["sparse_selective", "sparse_selective_value"],
                "budget_multipliers": {"medium": 2.5, "generous": 6.0},
                "randomize_policy_order": True, "sequential_multi_delete": False, "verify_oracle": True,
            },
        ),
        # 3) Sequential cumulative multi-delete live-DB stress test (no reset to base_db!)
        (
            "sequential_wiki_med",
            {
                "dataset": "wikipedia", "data_dir": "data", "model_seed": 17, "workload_seed": 1203,
                "max_events": 1200, "feature_dim": 8, "memory_dim": 16, "train_epochs": 2,
                "horizon_h": 240, "shard_size": 8, "checkpoint_interval": 40, "top_k": 5,
                "work_limit": 5000, "num_requests": 30, "policies": list(DURABLE_POLICIES),
                "budget_multipliers": {"medium": 2.5},
                "randomize_policy_order": True, "sequential_multi_delete": True, "verify_oracle": True,
            },
        ),
        (
            "sequential_mooc_med",
            {
                "dataset": "mooc", "data_dir": "data", "model_seed": 17, "workload_seed": 1204,
                "max_events": 1200, "feature_dim": 8, "memory_dim": 16, "train_epochs": 2,
                "horizon_h": 240, "shard_size": 8, "checkpoint_interval": 40, "top_k": 5,
                "work_limit": 5000, "num_requests": 30, "policies": list(DURABLE_POLICIES),
                "budget_multipliers": {"medium": 2.5},
                "randomize_policy_order": True, "sequential_multi_delete": True, "verify_oracle": True,
            },
        ),
    ]

    all_ok = True
    for name, cfg in jobs:
        cfg.setdefault("anchor_rollover_chunk", 40)
        out_path = OUT_DIR / f"{name}.jsonl"
        print(f"=== Running {name} ===", flush=True)
        meta = run_benchmark(cfg, output_path=out_path)
        aud = audit_jsonl(out_path, require_checkpoint_interval=True, expected_matrix=meta["expected_matrix"])
        audits[name] = aud
        summaries[name] = _summarize_jsonl(out_path)
        print(f"  rows={meta['total_rows']} mismatches={meta['total_mismatches']} audit_passed={aud['passed']}", flush=True)
        if not aud["passed"] or meta["total_mismatches"] != 0:
            all_ok = False
            print("  AUDIT ISSUES:", aud["issues"][:5], flush=True)

    (OUT_DIR / "gate3_storage_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (OUT_DIR / "gate3_storage_audits.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

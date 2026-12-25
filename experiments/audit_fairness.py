"""Programmatic fairness & exactness audit over benchmark JSONL output."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def audit_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    issues: list[str] = []

    by_ds_budget: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    budget_violations = 0
    total_mismatches = 0
    max_score_diff = 0.0

    for r in rows:
        if int(r["committed_repair_bytes_after"]) > int(r["budget_b"]):
            budget_violations += 1
            issues.append(
                f"budget violation: {r['dataset']} {r['budget_label']} {r['policy']} "
                f"{r['request_id']} bytes={r['committed_repair_bytes_after']} > B={r['budget_b']}"
            )
        mm = int(r["memory_mismatches"]) + int(r["timestamp_mismatches"]) + int(r["neighbor_mismatches"])
        total_mismatches += mm
        if mm > 0:
            issues.append(
                f"exactness mismatch: {r['dataset']} {r['budget_label']} {r['policy']} {r['request_id']} mm={mm}"
            )
        max_score_diff = max(max_score_diff, float(r["max_score_diff"]))
        by_ds_budget[(r["dataset"], r["budget_label"])][r["policy"]].append(r)

    for (ds, bl), pol_map in sorted(by_ds_budget.items()):
        pols = sorted(pol_map.keys())
        ref_pol = pols[0]
        ref_rows = pol_map[ref_pol]
        ref_model = {r["model_id"] for r in ref_rows}
        ref_head = {int(r["head_position"]) for r in ref_rows}
        ref_h = {int(r["horizon_h"]) for r in ref_rows}
        ref_b = {int(r["budget_b"]) for r in ref_rows}
        ref_reqs = sorted((r["request_id"], r["target_event_id"], int(r["target_position"])) for r in ref_rows)
        ref_common = sorted(int(r["common_event_bytes"]) for r in ref_rows)

        for pol in pols[1:]:
            cur = pol_map[pol]
            if {r["model_id"] for r in cur} != ref_model:
                issues.append(f"{ds}/{bl}/{pol}: model_id differs from {ref_pol}")
            if {int(r["head_position"]) for r in cur} != ref_head:
                issues.append(f"{ds}/{bl}/{pol}: head_position differs from {ref_pol}")
            if {int(r["horizon_h"]) for r in cur} != ref_h:
                issues.append(f"{ds}/{bl}/{pol}: horizon_h differs from {ref_pol}")
            if {int(r["budget_b"]) for r in cur} != ref_b:
                issues.append(f"{ds}/{bl}/{pol}: budget_b differs from {ref_pol}")
            cur_reqs = sorted((r["request_id"], r["target_event_id"], int(r["target_position"])) for r in cur)
            if cur_reqs != ref_reqs:
                issues.append(f"{ds}/{bl}/{pol}: request schedule differs from {ref_pol}")
            cur_common = sorted(int(r["common_event_bytes"]) for r in cur)
            if cur_common != ref_common:
                issues.append(f"{ds}/{bl}/{pol}: common_event_bytes differs from {ref_pol}")

    return {
        "file": str(path),
        "total_rows": len(rows),
        "budget_violations": budget_violations,
        "total_mismatches": total_mismatches,
        "max_score_diff": max_score_diff,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.audit_fairness")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    report = audit_jsonl(Path(args.input))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Programmatic fairness and exactness audit over benchmark JSONL output."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _request_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return row["request_id"], row["target_event_id"], int(row["target_position"])


def audit_jsonl(
    path: Path, *, require_checkpoint_interval: bool = False, expected_matrix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    issues: list[str] = []
    cells: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    checked = budget_violations = total_mismatches = 0
    max_score_diff = 0.0

    if not rows:
        issues.append("empty benchmark")
    for row in rows:
        dataset, budget, policy = row["dataset"], row["budget_label"], row["policy"]
        label = f"{dataset}/{budget}/{policy}/{row['request_id']}"
        if require_checkpoint_interval and "checkpoint_interval" not in row:
            issues.append(f"{label}: missing checkpoint_interval")
        if expected_matrix is not None and "anchor_rollover_chunk" not in row:
            issues.append(f"{label}: missing anchor_rollover_chunk")

        oracle_checked = row.get("oracle_checked") is True
        checked += int(oracle_checked)
        if (expected_matrix is not None or "oracle_checked" in row) and (
            not oracle_checked or row.get("oracle_exact_match") is not True
        ):
            issues.append(f"{label}: missing or failed oracle comparison")
        if row.get("durable_outcome", "deleted") != "deleted":
            issues.append(f"{label}: unexpected delete outcome {row['durable_outcome']}")
        if int(row["committed_repair_bytes_after"]) > int(row["budget_b"]):
            budget_violations += 1
            issues.append(f"{label}: repair bytes exceed B")
        mismatches = [int(row[key]) for key in ("memory_mismatches", "timestamp_mismatches", "neighbor_mismatches")]
        total_mismatches += sum(mismatches)
        diff = float(row["max_score_diff"])
        if not math.isfinite(diff) or diff != 0.0 or any(mismatches):
            issues.append(f"{label}: exactness mismatch (state={mismatches}, score={diff})")
        if math.isfinite(diff):
            max_score_diff = max(max_score_diff, abs(diff))
        cells[dataset, budget][policy].append(row)

    if expected_matrix is not None:
        expected_cells = {
            (expected_matrix["dataset"], budget, policy)
            for budget in expected_matrix["budgets"] for policy in expected_matrix["policies"]
        }
        observed_cells = {(dataset, budget, policy) for (dataset, budget), policies in cells.items() for policy in policies}
        if expected_cells != observed_cells:
            issues.append(f"matrix differs: missing={sorted(expected_cells - observed_cells)}, extra={sorted(observed_cells - expected_cells)}")
        expected_requests = {tuple(request) for request in expected_matrix["requests"]}

    paired_fields = (
        "model_id", "head_position", "horizon_h", "budget_b", "common_event_bytes",
        "checkpoint_interval", "anchor_rollover_chunk", "sequential_mode",
    )
    for (dataset, budget), policies in sorted(cells.items()):
        baseline = None
        baseline_requests = None
        for policy, policy_rows in sorted(policies.items()):
            label = f"{dataset}/{budget}/{policy}"
            requests = [_request_key(row) for row in policy_rows]
            if len(requests) != len({key[0] for key in requests}):
                issues.append(f"{label}: duplicate request ID")
            by_request = dict(zip(requests, policy_rows))
            if expected_matrix is not None and by_request.keys() != expected_requests:
                issues.append(f"{label}: request roster differs from the planned schedule")
            if baseline is None:
                baseline, baseline_requests = by_request, requests
                continue
            if by_request.keys() != baseline.keys() or (
                policy_rows[0].get("sequential_mode", False) and requests != baseline_requests
            ):
                issues.append(f"{label}: request schedule differs across policies")
                continue
            for key, row in by_request.items():
                fields = [field for field in paired_fields if row.get(field) != baseline[key].get(field)]
                if fields:
                    issues.append(f"{label}/{key[0]}: paired fields differ: {', '.join(fields)}")

    return {
        "file": str(path),
        "total_rows": len(rows),
        "oracle_checked_rows": checked,
        "matrix_checked": expected_matrix is not None,
        "budget_violations": budget_violations,
        "total_mismatches": total_mismatches,
        "max_score_diff": max_score_diff,
        "passed": not issues,
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.audit_fairness")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--require-checkpoint-interval", action="store_true")
    parser.add_argument("--expected-meta", type=Path)
    args = parser.parse_args(argv)
    matrix = json.loads(args.expected_meta.read_text())["expected_matrix"] if args.expected_meta else None
    report = audit_jsonl(Path(args.input), require_checkpoint_interval=args.require_checkpoint_interval, expected_matrix=matrix)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

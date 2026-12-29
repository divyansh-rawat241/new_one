"""Matched-policy benchmark harness writing per-request JSONL rows and environment metadata."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from erasure.checkpoints import estimate_full_snapshot_bytes
from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.tgn import (
    DatasetUnavailableError,
    FrozenTGNKernel,
    average_precision_score_simple,
    configure_deterministic_cpu,
    generate_synthetic_dataset,
    load_real_dataset,
    train_and_freeze_tgn,
)
from erasure.types import BudgetInfeasibleError, DURABLE_POLICIES, ServiceConfig
from experiments.workloads import generate_deletion_schedule


def _env_metadata() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
    }


def _copy_sqlite_files(src_db: Path, dst_db: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        s = Path(str(src_db) + suffix)
        d = Path(str(dst_db) + suffix)
        if d.exists():
            d.unlink()
        if s.exists():
            shutil.copy2(s, d)


def _compute_probe_ap(probe_scores: dict[tuple[int, int, float], float], probes: list) -> float:
    y_true: list[int] = []
    y_score: list[float] = []
    for p in probes:
        if p.label is None:
            continue
        key = (p.source, p.destination, p.timestamp)
        if key in probe_scores:
            y_true.append(int(p.label))
            y_score.append(float(probe_scores[key]))
    return average_precision_score_simple(y_true, y_score)


def _minimum_required_budget(num_nodes: int, memory_dim: int, shard_size: int) -> int:
    _, _, snap_b = estimate_full_snapshot_bytes(num_nodes, memory_dim, shard_size)
    # anchor snapshot + service_state + headroom for one receipt
    return snap_b + 512


def run_benchmark(config_dict: dict[str, Any], *, output_path: Path) -> dict[str, Any]:
    """Execute matched-policy benchmark and append one JSONL row per measured request."""
    seed = int(config_dict.get("model_seed", 17))
    workload_seed = int(config_dict.get("workload_seed", 101))
    configure_deterministic_cpu(seed=seed, num_threads=1)

    dataset_name = str(config_dict.get("dataset", "sparse_components"))
    num_nodes = int(config_dict.get("num_nodes", 48))
    max_events = int(config_dict.get("max_events", 320))
    feature_dim = int(config_dict.get("feature_dim", 8))
    memory_dim = int(config_dict.get("memory_dim", 16))
    epochs = int(config_dict.get("train_epochs", 2))
    horizon_h = int(config_dict.get("horizon_h", 80))
    shard_size = int(config_dict.get("shard_size", 4))
    ckpt_interval = int(config_dict.get("checkpoint_interval", 20))
    anchor_rollover_chunk = int(config_dict.get("anchor_rollover_chunk", max(1, ckpt_interval)))
    top_k = int(config_dict.get("top_k", 5))
    work_limit = int(config_dict.get("work_limit", 5000))
    num_requests = int(config_dict.get("num_requests", 25))
    policies = list(config_dict.get("policies", DURABLE_POLICIES))
    budget_multipliers = dict(
        config_dict.get("budget_multipliers", {"tight": 1.35, "medium": 4.0, "generous": 16.0})
    )
    verify_oracle = bool(config_dict.get("verify_oracle", True))

    if dataset_name in ("wikipedia", "mooc"):
        ds = load_real_dataset(
            dataset_name,
            data_dir=config_dict.get("data_dir", "data"),
            max_events=max_events,
            feature_dim=feature_dim,
            seed=seed,
        )
    else:
        ds = generate_synthetic_dataset(
            kind=dataset_name,
            num_nodes=num_nodes,
            num_events=max_events,
            feature_dim=feature_dim,
            seed=seed,
        )

    kernel, train_summary = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=memory_dim,
        epochs=epochs,
        top_k=top_k,
        seed=seed,
        dest_node_ids=ds.dest_node_ids if (ds.is_bipartite and ds.dest_node_ids) else None,
    )

    head_pos = len(ds.post_events)
    schedule = generate_deletion_schedule(
        ds.post_events,
        head_position=head_pos,
        horizon_h=horizon_h,
        count=num_requests,
        seed=workload_seed,
        prefix=f"bm-{ds.name}",
    )

    min_req_b = _minimum_required_budget(ds.num_nodes, memory_dim, shard_size)
    budgets = {
        label: int(round(min_req_b * float(mult)))
        for label, mult in budget_multipliers.items()
    }
    expected_matrix = {
        "dataset": ds.name,
        "budgets": list(budgets),
        "policies": policies,
        "requests": [[req.request_id, req.event_id, req.position] for req in schedule],
    }

    # Precompute oracle reference states for exactness verification (OUTSIDE latency timer!)
    oracle_undeleted = replay_oracle(
        kernel,
        num_nodes=ds.num_nodes,
        prefix_events=ds.prefix_events,
        post_events=ds.post_events,
        deleted_ids=set(),
        head_position=head_pos,
        top_k=top_k,
        probes=ds.probes,
    )
    undeleted_ap = _compute_probe_ap(oracle_undeleted.probe_scores, ds.probes)

    oracle_cache: dict[str, Any] = {}
    if verify_oracle:
        for req in schedule:
            oracle_cache[req.event_id] = replay_oracle(
                kernel,
                num_nodes=ds.num_nodes,
                prefix_events=ds.prefix_events,
                post_events=ds.post_events,
                deleted_ids={req.event_id},
                head_position=head_pos,
                top_k=top_k,
                probes=ds.probes,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output_path.with_suffix(".meta.json")
    env = _env_metadata()
    rows: list[dict[str, Any]] = []
    infeasible_configs: list[dict[str, Any]] = []

    sequential_multi_delete = bool(config_dict.get("sequential_multi_delete", False))
    randomize_policy_order = bool(config_dict.get("randomize_policy_order", True))
    match_checkpoint_interval = bool(config_dict.get("match_checkpoint_interval", False))
    has_explicit_value_interval = (not match_checkpoint_interval) and ("value_candidate_interval" in config_dict)
    order_rng = np.random.default_rng(workload_seed + 555)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for budget_label, budget_b in budgets.items():
            pol_order = list(policies)
            if randomize_policy_order:
                order_rng.shuffle(pol_order)
            for policy in pol_order:
                base_db = tmp / f"base_{policy}_{budget_label}.sqlite"
                pol_ckpt_interval = (
                    int(config_dict["value_candidate_interval"])
                    if (policy == "sparse_selective_value" and has_explicit_value_interval)
                    else ckpt_interval
                )
                cfg = ServiceConfig(
                    model_id=kernel.model_id,
                    policy=policy,
                    num_nodes=ds.num_nodes,
                    memory_dim=memory_dim,
                    feature_dim=ds.feature_dim,
                    horizon_h=horizon_h,
                    budget_b=budget_b,
                    shard_size=shard_size,
                    checkpoint_interval=pol_ckpt_interval,
                    anchor_rollover_chunk=anchor_rollover_chunk,
                    top_k=top_k,
                    work_limit=work_limit,
                )
                try:
                    svc, _ = ErasureService.create_or_open(
                        base_db,
                        kernel,
                        cfg,
                        prefix_events=ds.prefix_events,
                    )
                except BudgetInfeasibleError as exc:
                    infeasible_configs.append(
                        {"policy": policy, "budget_label": budget_label, "budget_b": budget_b, "error": str(exc)}
                    )
                    continue

                for ev in ds.post_events:
                    svc.append(
                        event_id=ev.event_id,
                        timestamp=ev.timestamp,
                        source=ev.source,
                        destination=ev.destination,
                        features=ev.features,
                    )
                # Controlled WAL checkpoint before isolated deletion trials
                svc.store.wal_checkpoint_truncate()
                base_budget = svc.budget_breakdown()
                svc.close()

                # Run either isolated single deletions or sequential cumulative deletions on one live DB
                seq_db = tmp / f"seq_{policy}_{budget_label}.sqlite"
                seq_deleted_ids: set[str] = set()
                if sequential_multi_delete:
                    _copy_sqlite_files(base_db, seq_db)

                for req in schedule:
                    if sequential_multi_delete:
                        trial_db = seq_db
                    else:
                        trial_db = tmp / f"trial_{policy}_{budget_label}_{req.request_id}.sqlite"
                        _copy_sqlite_files(base_db, trial_db)

                    tsvc, _ = ErasureService.create_or_open(trial_db, kernel, cfg)
                    del_res = tsvc.delete(req.request_id, req.event_id)
                    live_snap = tsvc.snapshot_state(ds.probes) if verify_oracle else None
                    tsvc.close()

                    # Measure cold recovery latency on fresh open
                    rsvc, rec_rep = ErasureService.create_or_open(trial_db, kernel, cfg)
                    rec_snap = rsvc.snapshot_state(ds.probes) if verify_oracle else None
                    post_budget = rsvc.budget_breakdown()
                    rsvc.close()

                    mem_mm = ts_mm = nbr_mm = 0
                    max_score_diff = 0.0
                    oracle_ap = 0.0
                    oracle_checked = False
                    oracle_exact_match = None
                    if verify_oracle and rec_snap is not None and live_snap is not None:
                        if sequential_multi_delete:
                            seq_deleted_ids.add(req.event_id)
                            ora = replay_oracle(
                                kernel,
                                num_nodes=ds.num_nodes,
                                prefix_events=ds.prefix_events,
                                post_events=ds.post_events,
                                deleted_ids=seq_deleted_ids,
                                head_position=head_pos,
                                top_k=top_k,
                                probes=ds.probes,
                            )
                        else:
                            ora = oracle_cache[req.event_id]
                        cmp_live = compare_states(live_snap, ora)
                        cmp_rec = compare_states(rec_snap, ora)
                        oracle_checked = True
                        oracle_exact_match = cmp_live.exact_match and cmp_rec.exact_match
                        mem_mm = cmp_live.memory_byte_mismatches + cmp_rec.memory_byte_mismatches
                        ts_mm = cmp_live.timestamp_mismatches + cmp_rec.timestamp_mismatches
                        nbr_mm = cmp_live.neighbor_mismatches + cmp_rec.neighbor_mismatches
                        max_score_diff = max(cmp_live.max_score_abs_diff, cmp_rec.max_score_abs_diff)
                        oracle_ap = _compute_probe_ap(ora.probe_scores, ds.probes)

                    row = {
                        "dataset": ds.name,
                        "is_synthetic": ds.is_synthetic,
                        "model_id": kernel.model_id,
                        "model_seed": seed,
                        "workload_seed": workload_seed,
                        "policy": policy,
                        "checkpoint_interval": pol_ckpt_interval,
                        "anchor_rollover_chunk": anchor_rollover_chunk,
                        "sequential_mode": sequential_multi_delete,
                        "budget_label": budget_label,
                        "budget_b": budget_b,
                        "horizon_h": horizon_h,
                        "head_position": head_pos,
                        "num_nodes": ds.num_nodes,
                        "request_id": req.request_id,
                        "target_event_id": req.event_id,
                        "target_position": req.position,
                        "target_age": req.age,
                        "age_bucket": req.age_bucket,
                        "endpoint_activity": req.endpoint_activity,
                        "activity_bucket": req.activity_bucket,
                        "affected_nodes": del_res.metrics.affected_nodes,
                        "affected_fraction": del_res.metrics.affected_nodes / max(1, ds.num_nodes),
                        "neural_updates": del_res.metrics.neural_updates,
                        "events_scanned": del_res.metrics.events_scanned,
                        "states_reused": del_res.metrics.states_reused,
                        "states_recomputed": del_res.metrics.states_recomputed,
                        "fragments_reused": del_res.metrics.fragments_reused,
                        "fragments_written": del_res.metrics.fragments_written,
                        "bytes_loaded": del_res.metrics.bytes_loaded,
                        "bytes_written": del_res.metrics.bytes_written,
                        "peak_transient_bytes": del_res.metrics.peak_transient_bytes,
                        "delete_latency_ms": del_res.latency_ms,
                        "forward_scan_ms": del_res.metrics.forward_scan_ms,
                        "reconstruct_ms": del_res.metrics.reconstruct_ms,
                        "checkpoint_io_ms": del_res.metrics.checkpoint_io_ms,
                        "commit_ms": del_res.metrics.commit_ms,
                        "recovery_latency_ms": rec_rep.recovery_latency_ms,
                        "recovery_replayed_events": rec_rep.replayed_events,
                        "recovery_used_fallback": rec_rep.used_replay_fallback,
                        "durable_outcome": del_res.receipt.status,
                        "fallback_reason": del_res.receipt.fallback_reason,
                        "repaired_head_persisted": del_res.metrics.repaired_head_persisted,
                        "committed_repair_bytes_before": base_budget.total_repair_bytes,
                        "committed_repair_bytes_after": post_budget.total_repair_bytes,
                        "common_event_bytes": post_budget.common_event_bytes,
                        "common_incidence_bytes": post_budget.common_incidence_bytes,
                        "db_file_bytes": post_budget.db_file_bytes,
                        "wal_file_bytes": post_budget.wal_file_bytes,
                        "memory_mismatches": mem_mm,
                        "timestamp_mismatches": ts_mm,
                        "neighbor_mismatches": nbr_mm,
                        "max_score_diff": max_score_diff,
                        "oracle_checked": oracle_checked,
                        "oracle_exact_match": oracle_exact_match,
                        "probe_ap_counterfactual": oracle_ap,
                        "probe_ap_undeleted": undeleted_ap,
                    }
                    rows.append(row)

                    # Clean up isolated trial DB promptly to keep temp disk tiny
                    if not sequential_multi_delete:
                        for suffix in ("", "-wal", "-shm"):
                            p = Path(str(trial_db) + suffix)
                            if p.exists():
                                p.unlink()
                if sequential_multi_delete:
                    for suffix in ("", "-wal", "-shm"):
                        p = Path(str(seq_db) + suffix)
                        if p.exists():
                            p.unlink()

    with output_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    meta = {
        "env": env,
        "dataset": ds.name,
        "is_synthetic": ds.is_synthetic,
        "source_description": ds.source_description,
        "excluded_self_loops": ds.excluded_self_loops,
        "train_summary": {
            "model_id": train_summary.model_id,
            "train_events": train_summary.train_events,
            "val_events": train_summary.val_events,
            "final_train_loss": train_summary.final_train_loss,
            "val_ap": train_summary.val_ap,
        },
        "config": config_dict,
        "expected_matrix": expected_matrix,
        "minimum_required_budget_b": min_req_b,
        "resolved_budgets": budgets,
        "infeasible_configs": infeasible_configs,
        "total_rows": len(rows),
        "total_mismatches": sum(
            r["memory_mismatches"] + r["timestamp_mismatches"] + r["neighbor_mismatches"]
            for r in rows
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.benchmark")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    with Path(args.config).open("rb") as fh:
        cfg = tomllib.load(fh)
    out = Path(args.output or cfg.get("output", "run/results.jsonl"))
    try:
        meta = run_benchmark(cfg, output_path=out)
    except DatasetUnavailableError as exc:
        print(json.dumps({"status": "dataset_unavailable", "error": str(exc)}, indent=2))
        return 2

    print(
        f"Benchmark finished: {meta['total_rows']} rows written to {out} "
        f"| total_mismatches={meta['total_mismatches']} "
        f"| dataset={meta['dataset']} (synthetic={meta['is_synthetic']})"
    )
    return 0 if meta["total_mismatches"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

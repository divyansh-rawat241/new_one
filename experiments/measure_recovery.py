"""Measure both distinct recovery metrics:
1. state_restore_ms: in-process SQLite open + manifest load / tail replay inside recover().
2. fresh_process_first_prediction_ms: wall-clock time from spawning a fresh Python child
   process until it opens the DB, recovers state, computes predict(), and verifies the oracle score.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from erasure.checkpoints import estimate_full_snapshot_bytes
from erasure.replay import replay_oracle
from erasure.service import ErasureService
from erasure.tgn import configure_deterministic_cpu, load_real_dataset, train_and_freeze_tgn
from erasure.types import ServiceConfig
from experiments.workloads import generate_deletion_schedule


def _run_fresh_child_predict(
    *,
    db_path: Path,
    model_path: Path,
    policy: str,
    num_nodes: int,
    memory_dim: int,
    feature_dim: int,
    horizon_h: int,
    budget_b: int,
    shard_size: int,
    top_k: int,
    src: int,
    dst: int,
    query_ts: float,
) -> tuple[float, float, float]:
    """Return (fresh_process_first_prediction_ms, inner_state_restore_ms, score)."""
    code = (
        "import json, sys, time\n"
        "from erasure.service import ErasureService\n"
        "from erasure.tgn import FrozenTGNKernel\n"
        "from erasure.types import ServiceConfig\n"
        "spec = json.loads(sys.argv[1])\n"
        "kernel = FrozenTGNKernel.load(spec['model_path'])\n"
        "cfg = ServiceConfig(\n"
        "    model_id=kernel.model_id, policy=spec['policy'],\n"
        "    num_nodes=spec['num_nodes'], memory_dim=spec['memory_dim'],\n"
        "    feature_dim=spec['feature_dim'], horizon_h=spec['horizon_h'],\n"
        "    budget_b=spec['budget_b'], shard_size=spec['shard_size'], top_k=spec['top_k'],\n"
        ")\n"
        "svc, rep = ErasureService.create_or_open(spec['db_path'], kernel, cfg)\n"
        "score = svc.predict(spec['src'], spec['dst'], spec['query_ts'])\n"
        "svc.close()\n"
        "print(json.dumps({'state_restore_ms': rep.recovery_latency_ms, 'score': score}))\n"
    )
    payload = json.dumps(
        {
            "db_path": str(db_path),
            "model_path": str(model_path),
            "policy": policy,
            "num_nodes": num_nodes,
            "memory_dim": memory_dim,
            "feature_dim": feature_dim,
            "horizon_h": horizon_h,
            "budget_b": budget_b,
            "shard_size": shard_size,
            "top_k": top_k,
            "src": src,
            "dst": dst,
            "query_ts": query_ts,
        }
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code, payload],
        capture_output=True,
        text=True,
        check=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return wall_ms, float(out["state_restore_ms"]), float(out["score"])


def measure_for_config(cfg_path: Path, *, repeats: int = 3) -> list[dict[str, Any]]:
    with cfg_path.open("rb") as fh:
        c = tomllib.load(fh)
    seed = int(c.get("model_seed", 17))
    configure_deterministic_cpu(seed=seed, num_threads=1)
    ds = load_real_dataset(
        c["dataset"],
        data_dir=c.get("data_dir", "data"),
        max_events=int(c["max_events"]),
        feature_dim=int(c["feature_dim"]),
        seed=seed,
    )
    kernel, _ = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=int(c["memory_dim"]),
        epochs=int(c["train_epochs"]),
        top_k=int(c["top_k"]),
        seed=seed,
    )
    head_pos = len(ds.post_events)
    horizon_h = int(c["horizon_h"])
    shard_size = int(c["shard_size"])
    ckpt_interval = int(c["checkpoint_interval"])
    top_k = int(c["top_k"])
    _, _, snap_b = estimate_full_snapshot_bytes(ds.num_nodes, int(c["memory_dim"]), shard_size)
    min_req_b = snap_b + 512

    sched = generate_deletion_schedule(
        ds.post_events,
        head_position=head_pos,
        horizon_h=horizon_h,
        count=1,
        seed=int(c["workload_seed"]),
        prefix="rec",
    )
    target = sched[0]
    probe = ds.probes[0]
    ora = replay_oracle(
        kernel,
        num_nodes=ds.num_nodes,
        prefix_events=ds.prefix_events,
        post_events=ds.post_events,
        deleted_ids={target.event_id},
        head_position=head_pos,
        top_k=top_k,
        probes=[probe],
    )
    expected_score = ora.probe_scores[(probe.source, probe.destination, probe.timestamp)]

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        model_path = tmp / "frozen_tgn.pt"
        kernel.save(model_path)

        for blabel, mult in c["budget_multipliers"].items():
            budget_b = int(round(min_req_b * float(mult)))
            for policy in c["policies"]:
                pol_ckpt = (
                    int(c.get("value_candidate_interval", max(1, ckpt_interval // 2)))
                    if policy == "sparse_selective_value"
                    else ckpt_interval
                )
                svc_cfg = ServiceConfig(
                    model_id=kernel.model_id,
                    policy=policy,
                    num_nodes=ds.num_nodes,
                    memory_dim=int(c["memory_dim"]),
                    feature_dim=ds.feature_dim,
                    horizon_h=horizon_h,
                    budget_b=budget_b,
                    shard_size=shard_size,
                    checkpoint_interval=pol_ckpt,
                    anchor_rollover_chunk=max(1, ckpt_interval),
                    top_k=top_k,
                )
                db = tmp / f"rec_{ds.name}_{blabel}_{policy}.sqlite"
                svc, _ = ErasureService.create_or_open(
                    db, kernel, svc_cfg, prefix_events=ds.prefix_events
                )
                for ev in ds.post_events:
                    svc.append(
                        event_id=ev.event_id,
                        timestamp=ev.timestamp,
                        source=ev.source,
                        destination=ev.destination,
                        features=ev.features,
                    )
                svc.delete(target.request_id, target.event_id)
                svc.store.wal_checkpoint_truncate()
                svc.close()

                fresh_ms_list: list[float] = []
                restore_ms_list: list[float] = []
                max_diff = 0.0
                for _ in range(repeats):
                    wall_ms, rest_ms, score = _run_fresh_child_predict(
                        db_path=db,
                        model_path=model_path,
                        policy=policy,
                        num_nodes=ds.num_nodes,
                        memory_dim=int(c["memory_dim"]),
                        feature_dim=ds.feature_dim,
                        horizon_h=horizon_h,
                        budget_b=budget_b,
                        shard_size=shard_size,
                        top_k=top_k,
                        src=probe.source,
                        dst=probe.destination,
                        query_ts=probe.timestamp,
                    )
                    fresh_ms_list.append(wall_ms)
                    restore_ms_list.append(rest_ms)
                    max_diff = max(max_diff, abs(score - expected_score))

                results.append(
                    {
                        "dataset": ds.name,
                        "max_events": int(c["max_events"]),
                        "budget_label": blabel,
                        "budget_b": budget_b,
                        "policy": policy,
                        "repeats": repeats,
                        "state_restore_p50_ms": float(np.percentile(restore_ms_list, 50)),
                        "fresh_process_first_pred_p50_ms": float(np.percentile(fresh_ms_list, 50)),
                        "fresh_process_first_pred_p95_ms": float(np.percentile(fresh_ms_list, 95)),
                        "max_score_diff": max_diff,
                    }
                )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.measure_recovery")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="run/submission_recovery_timers.json")
    args = parser.parse_args(argv)

    all_rows: list[dict[str, Any]] = []
    for cfg in args.configs:
        all_rows.extend(measure_for_config(Path(cfg), repeats=args.repeats))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    print(
        "| Dataset | Budget | Policy | Repeats | State Restore p50 (ms) | Fresh-Process 1st Pred p50 (ms) | Max Score Diff |\n"
        "|---|---|---|---:|---:|---:|---:|"
    )
    for r in all_rows:
        print(
            f"| {r['dataset']} | {r['budget_label']} ({r['budget_b']} B) | `{r['policy']}` | "
            f"{r['repeats']} | {r['state_restore_p50_ms']:.2f} | "
            f"{r['fresh_process_first_pred_p50_ms']:.1f} | {r['max_score_diff']:.1e} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

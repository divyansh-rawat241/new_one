"""Phase 5: Fixed-head concurrent serving study (serialized, global_gen, per_read, unsafe_no_val).

GIL CAVEAT: Uses Python threads strictly to evaluate ordering correctness, stale-release
prevention, retry avoidance, and operation counts — NOT parallel CPU throughput speedup.
NO time.sleep anywhere — uses deterministic threading.Barrier synchronization.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import (
    ConcurrentErasureService,
    PredictionRequest,
    SERVING_POLICIES,
)
from erasure.toy import ToyKernel


def _boot_ci(vals: list[float], pct: float, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    p = float(np.percentile(arr, pct))
    rng = np.random.default_rng(seed)
    stats = [np.percentile(rng.choice(arr, size=len(arr), replace=True), pct) for _ in range(500)]
    return p, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _build_fixture_stream(num_nodes: int = 16, num_events: int = 32, seed: int = 91):
    """Build a 2-component graph: component 0 (nodes 0..7, mutated by deletions),
    component 1 (nodes 8..15, completely unrelated to component 0).
    """
    rng = np.random.default_rng(seed)
    raw = []
    ora_raw = []
    t = 1.0
    for i in range(1, num_events + 1):
        t += float(rng.uniform(0.2, 1.0))
        if i % 2 == 1:
            # Component 0 chain/cluster
            u = int((i // 2) % 7)
            v = u + 1
        else:
            # Component 1 completely disconnected
            u = 8 + int((i // 2) % 7)
            v = u + 1
        feat = rng.normal(0.0, 0.9, size=(4,)).astype(np.float32)
        raw.append((i, f"e-{i:04d}", t, u, v, feat))
        ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": feat})
    return raw, ora_raw


def run_cell(
    tmp: Path,
    *,
    policy: str,
    workers: int,
    workload: str,
    rounds: int = 15,
) -> dict[str, Any]:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    raw, ora_raw = _build_fixture_stream(num_nodes=16, num_events=32, seed=91)

    latencies: list[float] = []
    retries_total = 0
    retry_avoided = 0
    stale_releases = 0
    non_ok = 0
    total_preds = 0
    max_writer_wait = 0.0
    max_reader_wait = 0.0
    max_hold = 0.0
    peak_pinned = 0
    logical_b = 0
    tomb_b = 0
    rej_counts: dict[str, int] = {"memory": 0, "neighborhood": 0, "absence": 0, "config": 0}

    # Precompute oracle@e0 and oracle@e1 (deleting pos 1 in component 0)
    ora_e0 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=32, top_k=3)
    ora_e1 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=32, top_k=3)
    ora_by_epoch = {0: ora_e0, 1: ora_e1}

    for rnd in range(rounds):
        use_barrier = (workload != "no_deletion") and (policy != "serialized")
        barrier_ready = threading.Barrier(workers + 1) if use_barrier else None
        barrier_release = threading.Barrier(workers + 1) if use_barrier else None
        paused_once = [False] * workers
        pause_lock = threading.Lock()

        def hook(name: str, info: dict) -> None:
            if name == "after_read_before_validate" and use_barrier and int(info.get("attempt", 0)) == 0:
                rid = int(info["req_id"].split("-")[-1])
                with pause_lock:
                    if not paused_once[rid]:
                        paused_once[rid] = True
                        do_wait = True
                    else:
                        do_wait = False
                if do_wait:
                    assert barrier_ready is not None and barrier_release is not None
                    barrier_ready.wait(timeout=5.0)
                    barrier_release.wait(timeout=5.0)

        svc = ConcurrentErasureService(
            db_path=tmp / f"study_{policy}_{workers}_{workload}_{rnd}.sqlite",
            weights=weights, model_hash="m", config_hash="c",
            num_nodes=16, memory_dim=4, shard_size=16,  # all nodes share 1 shard -> tests per-node vs shard!
            horizon_h=32, budget_b=262144, top_k=3, policy=policy, max_retries=8, hook=hook,
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)

        res_list: list[Any] = [None] * workers

        def pred_worker(wi: int) -> None:
            if workload == "unrelated":
                src, dst = 8, 9
            elif workload == "affected":
                src, dst = 0, 1
            else:  # alternating
                src, dst = (0, 1) if wi % 2 == 0 else (8, 9)
            t0 = time.perf_counter()
            r = svc.predict(PredictionRequest(f"p-{rnd}-{wi}", f"c-{wi}", src, dst, 40.0, k=3))
            dt = (time.perf_counter() - t0) * 1000.0
            res_list[wi] = (r, src, dst, dt)

        threads = [threading.Thread(target=pred_worker, args=(wi,)) for wi in range(workers)]
        for t in threads:
            t.start()

        if use_barrier:
            assert barrier_ready is not None and barrier_release is not None
            barrier_ready.wait(timeout=5.0)
            svc.delete(f"del-{rnd}", 1)
            barrier_release.wait(timeout=5.0)
        elif workload != "no_deletion":
            svc.delete(f"del-{rnd}", 1)

        for t in threads:
            t.join(timeout=5.0)

        for r, src, dst, dt in res_list:
            total_preds += 1
            latencies.append(dt)
            retries_total += r.retries
            if r.status != "ok":
                non_ok += 1
            else:
                exp = dumb_score(weights, ora_by_epoch[r.view_epoch], src, dst, 40.0, k=3)
                if r.score != exp:
                    stale_releases += 1

        retry_avoided += svc.retry_avoided_count
        max_writer_wait = max(max_writer_wait, svc.gate.max_writer_wait_ms)
        max_reader_wait = max(max_reader_wait, svc.gate.max_reader_wait_ms)
        max_hold = max(max_hold, svc.gate.max_hold_ms)
        peak_pinned = max(peak_pinned, svc._peak_pinned_bytes)
        logical_b = svc.logical_repair_bytes()
        tomb_b = svc.tombstone_bytes()
        for k_rc, v_rc in svc.rejection_counts.items():
            rej_counts[k_rc] += v_rc
        svc.close()

    p50, _, _ = _boot_ci(latencies, 50)
    p95, p95_lo, p95_hi = _boot_ci(latencies, 95)
    p99, _, _ = _boot_ci(latencies, 99)
    return {
        "policy": policy,
        "workers": workers,
        "workload": workload,
        "n_preds": total_preds,
        "p50_ms": p50,
        "p95_ms": p95,
        "p95_ci": [p95_lo, p95_hi],
        "p99_ms": p99,
        "retries_per_pred": retries_total / max(1, total_preds),
        "retry_avoided": retry_avoided,
        "stale_releases": stale_releases,
        "non_ok_rate": non_ok / max(1, total_preds),
        "rejection_counts": rej_counts,
        "max_writer_wait_ms": max_writer_wait,
        "max_reader_wait_ms": max_reader_wait,
        "max_hold_ms": max_hold,
        "peak_pinned_bytes": peak_pinned,
        "logical_repair_bytes": logical_b,
        "tombstone_bytes": tomb_b,
    }


def main() -> int:
    out_dir = Path("run/agy_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for workload in ("unrelated", "affected", "alternating", "no_deletion"):
            for workers in (1, 2, 4, 8):
                for policy in ("serialized", "global_gen", "per_read", "unsafe_no_val"):
                    row = run_cell(tmp, policy=policy, workers=workers, workload=workload, rounds=10)
                    rows.append(row)

    out_path = out_dir / "concurrency_study.json"
    out_path.write_text(json.dumps({"gil_caveat": "Python threads evaluate ordering correctness and retry avoidance, NOT parallel CPU speedup.", "rows": rows}, indent=2), encoding="utf-8")

    # Print concise summary for workers=4 across all workloads
    print("=== Fixed-Head Concurrency Study (workers=4, n=40 preds/cell; GIL caveat applies) ===")
    print("| Workload | Policy | N | Retries/Pred | Retry Avoided | Stale Releases | Non-OK | Max Hold (ms) | Rejections |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        if r["workers"] == 4:
            print(
                f"| {r['workload']:11s} | `{r['policy']:13s}` | {r['n_preds']} | "
                f"{r['retries_per_pred']:.2f} | {r['retry_avoided']} | {r['stale_releases']} | "
                f"{r['non_ok_rate']*100:.0f}% | {r['max_hold_ms']:.3f} | {r['rejection_counts']} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

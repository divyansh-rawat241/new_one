"""Phase 2 scaled experiment runner (Part D):
- n=1,000 predictions/cell for fixed-head concurrency comparison with bootstrap 95% CIs on p50/p95/p99
- All missing D3 metrics: no_deletion overhead, unsafe stale-release rate, retryable-outcome rate,
  gate hold & wait (reader vs writer), pinned RAM under paused prediction, WAL physical bytes,
  budget utilization time series, read-set size distribution, rejection causes
- Fresh-process recovery phase breakdown (process_start, model_load, db_open, recover, first_pred)
  with min/median/max across 5 repeats on real Wikipedia/MOOC configs
- macOS multiprocessing ('spawn') worker probe measuring process cold-start & IPC overhead
"""

from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.toy import ToyKernel


def _boot_ci(vals: list[float], pct: float, n_boot: int = 1000, seed: int = 0) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return [0.0, 0.0, 0.0]
    p = float(np.percentile(arr, pct))
    rng = np.random.default_rng(seed)
    stats = [np.percentile(rng.choice(arr, size=len(arr), replace=True), pct) for _ in range(n_boot)]
    return [p, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def _build_stream(num_nodes: int = 16, num_events: int = 32, seed: int = 91):
    rng = np.random.default_rng(seed)
    raw = []
    ora_raw = []
    t = 1.0
    for i in range(1, num_events + 1):
        t += float(rng.uniform(0.2, 1.0))
        if i % 2 == 1:
            u = int((i // 2) % 7)
            v = u + 1
        else:
            u = 8 + int((i // 2) % 7)
            v = u + 1
        feat = rng.normal(0.0, 0.9, size=(4,)).astype(np.float32)
        raw.append((i, f"e-{i:04d}", t, u, v, feat))
        ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": feat})
    return raw, ora_raw


def run_scaled_fixed_head(tmp: Path, *, workers: int = 4, rounds: int = 250) -> list[dict[str, Any]]:
    """n = workers * rounds = 1,000 predictions per cell!"""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    raw, ora_raw = _build_stream()
    ora_e0 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=32, top_k=3)
    ora_e1 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=32, top_k=3)
    ora_by_epoch = {0: ora_e0, 1: ora_e1}

    out: list[dict[str, Any]] = []
    for workload in ("alternating", "no_deletion"):
        for policy in ("serialized", "global_gen", "per_read", "unsafe_no_val"):
            lats: list[float] = []
            read_set_hist: Counter[int] = Counter()
            retries = 0
            avoided = 0
            stale = 0
            non_ok = 0
            total = 0
            rej = {"memory": 0, "neighborhood": 0, "absence": 0, "config": 0}
            w_wait_max = r_wait_max = hold_max = 0.0
            peak_pinned = 0
            wal_max = 0
            logical_b = 0
            tomb_b = 0

            # Reuse 1 DB per round with clean delete reset
            for rnd in range(rounds):
                use_barrier = (workload != "no_deletion") and (policy != "serialized")
                b_ready = threading.Barrier(workers + 1) if use_barrier else None
                b_go = threading.Barrier(workers + 1) if use_barrier else None
                paused = [False] * workers
                plock = threading.Lock()

                def hook(name: str, info: dict) -> None:
                    if name == "after_read_before_validate" and use_barrier and int(info.get("attempt", 0)) == 0:
                        wi = int(info["req_id"].split("-")[-1])
                        with plock:
                            do_w = not paused[wi]
                            paused[wi] = True
                        if do_w:
                            b_ready.wait(timeout=5.0)
                            b_go.wait(timeout=5.0)

                db = tmp / f"sc_{workload}_{policy}_{rnd % 4}.sqlite"
                for suf in ("", "-wal", "-shm"):
                    p = Path(str(db) + suf)
                    if p.exists():
                        p.unlink()
                svc = ConcurrentErasureService(
                    db_path=db, weights=weights, model_hash="m", config_hash="c",
                    num_nodes=16, memory_dim=4, shard_size=16, horizon_h=32,
                    budget_b=262144, top_k=3, policy=policy, max_retries=8, hook=hook,
                )
                svc.initialize_fixed_head(raw, anchor_cut=0)
                res_list: list[Any] = [None] * workers

                def worker(wi: int) -> None:
                    src, dst = (0, 1) if wi % 2 == 0 else (8, 9)
                    t0 = time.perf_counter()
                    r = svc.predict(PredictionRequest(f"p-{rnd}-{wi}", f"c-{wi}", src, dst, 40.0, k=3))
                    dt = (time.perf_counter() - t0) * 1000.0
                    res_list[wi] = (r, src, dst, dt)

                ts = [threading.Thread(target=worker, args=(wi,)) for wi in range(workers)]
                for t in ts:
                    t.start()
                if use_barrier:
                    b_ready.wait(timeout=5.0)
                    svc.delete(f"d-{rnd}", 1)
                    b_go.wait(timeout=5.0)
                for t in ts:
                    t.join(timeout=5.0)

                for r, src, dst, dt in res_list:
                    total += 1
                    lats.append(dt)
                    retries += r.retries
                    read_set_hist[r.read_set_size] += 1
                    if r.status != "ok":
                        non_ok += 1
                    elif r.score != dumb_score(weights, ora_by_epoch[r.view_epoch], src, dst, 40.0, k=3):
                        stale += 1

                avoided += svc.retry_avoided_count
                w_wait_max = max(w_wait_max, svc.gate.max_writer_wait_ms)
                r_wait_max = max(r_wait_max, svc.gate.max_reader_wait_ms)
                hold_max = max(hold_max, svc.gate.max_hold_ms)
                peak_pinned = max(peak_pinned, svc._peak_pinned_bytes)
                wal_p = Path(str(db) + "-wal")
                if wal_p.exists():
                    wal_max = max(wal_max, wal_p.stat().st_size)
                logical_b = svc.logical_repair_bytes()
                tomb_b = svc.tombstone_bytes()
                for k_rc, v_rc in svc.rejection_counts.items():
                    rej[k_rc] += v_rc
                svc.close()

            out.append({
                "workload": workload,
                "policy": policy,
                "workers": workers,
                "n_preds": total,
                "p50_ci_ms": _boot_ci(lats, 50),
                "p95_ci_ms": _boot_ci(lats, 95),
                "p99_ci_ms": _boot_ci(lats, 99),
                "retries_per_pred": retries / max(1, total),
                "retry_avoided": avoided,
                "stale_releases": stale,
                "retryable_outcome_rate": non_ok / max(1, total),
                "rejection_counts": rej,
                "read_set_hist": dict(sorted(read_set_hist.items())),
                "max_writer_wait_ms": w_wait_max,
                "max_reader_wait_ms": r_wait_max,
                "max_gate_hold_ms": hold_max,
                "peak_pinned_bytes": peak_pinned,
                "max_wal_bytes": wal_max,
                "logical_repair_bytes": logical_b,
                "tombstone_bytes": tomb_b,
            })
    return out


def run_budget_timeseries_and_pinned_ram(tmp: Path) -> dict[str, Any]:
    """D3: Cumulative deletion budget utilization time series + pinned RAM under paused long reader."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    raw, _ = _build_stream(num_nodes=16, num_events=32, seed=91)
    db = tmp / "ts_pinned.sqlite"
    svc = ConcurrentErasureService(
        db_path=db, weights=weights, model_hash="m", config_hash="c",
        num_nodes=16, memory_dim=4, shard_size=4, horizon_h=32,
        budget_b=262144, top_k=3, policy="per_read",
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)

    # Pin e0 with a paused reader while writer advances e0 -> e1 -> e2 -> e3 -> e4
    v0 = svc._pin_active()
    series = []
    for p in (1, 3, 5, 7):
        svc.delete(f"ts-{p}", p)
        wal_p = Path(str(db) + "-wal")
        series.append({
            "epoch": svc._active_view.epoch,
            "logical_repair_bytes": svc.logical_repair_bytes(),
            "tombstone_bytes": svc.tombstone_bytes(),
            "pinned_bytes_while_e0_held": svc._peak_pinned_bytes,
            "wal_bytes": wal_p.stat().st_size if wal_p.exists() else 0,
            "retained_views": len(svc._retained_views),
        })
    v0.release_pin()
    svc._prune_unpinned_views()
    retained_after_release = len(svc._retained_views)
    svc.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    wal_after_ckpt = Path(str(db) + "-wal").stat().st_size if Path(str(db) + "-wal").exists() else 0
    svc.close()
    return {
        "series": series,
        "retained_views_after_release": retained_after_release,
        "wal_bytes_after_checkpoint": wal_after_ckpt,
    }


def _mp_worker_score(args):
    weights, mems, ts, events, src, dst, qts = args
    # Standalone pure scoring inside spawned child process
    sm = mems[src]
    dm = mems[dst]
    dot = float(np.dot(sm, dm))
    proj = float(np.dot(weights["w_score"], sm + dm))
    raw = max(-30.0, min(30.0, dot + 0.5 * proj))
    return float(1.0 / (1.0 + np.exp(-raw)))


def run_process_worker_probe() -> dict[str, Any]:
    """D1: macOS multiprocessing 'spawn' worker probe (reports IPC/spawn cost honestly)."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    mems = np.zeros((16, 4), dtype=np.float32)
    ts = np.zeros(16, dtype=np.float64)
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=2) as pool:
        tasks = [(weights, mems, ts, [], 0, 1, 10.0) for _ in range(8)]
        scores = pool.map(_mp_worker_score, tasks)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "start_method": "spawn",
        "processes": 2,
        "tasks": len(tasks),
        "wall_ms_including_spawn": wall_ms,
        "all_scores_equal": len(set(scores)) == 1,
    }


def run_recovery_phase_breakdown(tmp: Path, *, repeats: int = 5) -> list[dict[str, Any]]:
    """D3: Phase breakdown of fresh-process recovery (min/median/max across repeats)."""
    from erasure.service import ErasureService
    from erasure.tgn import FrozenTGNKernel, configure_deterministic_cpu, load_real_dataset, train_and_freeze_tgn
    from erasure.types import ServiceConfig

    configure_deterministic_cpu(seed=17, num_threads=1)
    ds = load_real_dataset("wikipedia", data_dir="data", max_events=600, feature_dim=8, seed=17)
    kernel, _ = train_and_freeze_tgn(
        dataset_name=ds.name, train_events=ds.train_events, val_events=ds.val_events,
        num_nodes=ds.num_nodes, feature_dim=ds.feature_dim, memory_dim=16, epochs=1, top_k=5, seed=17,
    )
    model_path = tmp / "wiki_p2.pt"
    kernel.save(model_path)
    db = tmp / "wiki_p2.sqlite"
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective",
        num_nodes=ds.num_nodes, memory_dim=16, feature_dim=8,
        horizon_h=120, budget_b=200000, shard_size=8, checkpoint_interval=30, top_k=5,
    )
    svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=ds.prefix_events)
    for ev in ds.post_events:
        svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
    svc.delete("d-p2", ds.post_events[-20].event_id)
    svc.store.wal_checkpoint_truncate()
    svc.close()

    code = (
        "import json, sys, time\n"
        "t_start = time.perf_counter()\n"
        "from erasure.service import ErasureService\n"
        "from erasure.tgn import FrozenTGNKernel\n"
        "from erasure.types import ServiceConfig\n"
        "t_imp = time.perf_counter()\n"
        "spec = json.loads(sys.argv[1])\n"
        "k = FrozenTGNKernel.load(spec['model'])\n"
        "t_mod = time.perf_counter()\n"
        "cfg = ServiceConfig(model_id=k.model_id, policy='sparse_selective', num_nodes=spec['n'], memory_dim=16, feature_dim=8, horizon_h=120, budget_b=200000, shard_size=8, checkpoint_interval=30, top_k=5)\n"
        "svc, rep = ErasureService.create_or_open(spec['db'], k, cfg)\n"
        "t_rec = time.perf_counter()\n"
        "sc = svc.predict(spec['s'], spec['d'], spec['qt'])\n"
        "t_pred = time.perf_counter()\n"
        "svc.close()\n"
        "print(json.dumps({\n"
        "  'import_ms': (t_imp - t_start)*1000,\n"
        "  'model_load_ms': (t_mod - t_imp)*1000,\n"
        "  'db_open_and_recover_ms': (t_rec - t_mod)*1000,\n"
        "  'inner_recover_ms': rep.recovery_latency_ms,\n"
        "  'first_pred_ms': (t_pred - t_rec)*1000,\n"
        "  'score': sc\n"
        "}))\n"
    )
    payload = json.dumps({"model": str(model_path), "db": str(db), "n": ds.num_nodes, "s": ds.probes[0].source, "d": ds.probes[0].destination, "qt": ds.probes[0].timestamp})
    phases = {k: [] for k in ("total_wall_ms", "import_ms", "model_load_ms", "db_open_and_recover_ms", "inner_recover_ms", "first_pred_ms")}
    for _ in range(repeats):
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-c", code, payload], capture_output=True, text=True, check=True)
        wall = (time.perf_counter() - t0) * 1000.0
        d = json.loads(proc.stdout.strip().splitlines()[-1])
        phases["total_wall_ms"].append(wall)
        for k in ("import_ms", "model_load_ms", "db_open_and_recover_ms", "inner_recover_ms", "first_pred_ms"):
            phases[k].append(float(d[k]))

    summary = []
    for k, vals in phases.items():
        summary.append({
            "phase": k,
            "repeats": repeats,
            "min_ms": float(np.min(vals)),
            "median_ms": float(np.median(vals)),
            "max_ms": float(np.max(vals)),
        })
    return summary


def main() -> int:
    out_dir = Path("run/agy_out/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        scaled = run_scaled_fixed_head(tmp, workers=4, rounds=250)  # n=1,000 preds/cell!
        ts_pin = run_budget_timeseries_and_pinned_ram(tmp)
        rec_phases = run_recovery_phase_breakdown(tmp, repeats=5)
    mp_probe = run_process_worker_probe()

    report = {
        "gil_caveat": "Thread benchmark evaluates ordering correctness & retry avoidance; macOS 'spawn' multiprocessing probe shows real process-spawn overhead.",
        "scaled_fixed_head_n1000": scaled,
        "budget_and_pinned_ram_series": ts_pin,
        "recovery_phase_breakdown": rec_phases,
        "process_worker_probe": mp_probe,
    }
    (out_dir / "scaled_study.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Scaled Fixed-Head Study (n=1,000 preds/cell, workers=4) ===")
    print("| Workload | Policy | N | p50 (ms) | p95 [95% CI] | p99 | Retries/Pred | Avoided | Stale | Non-OK | Max Hold (ms) |")
    print("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in scaled:
        print(
            f"| {r['workload']:11s} | `{r['policy']:13s}` | {r['n_preds']} | {r['p50_ci_ms'][0]:.3f} | "
            f"{r['p95_ci_ms'][0]:.3f} [{r['p95_ci_ms'][1]:.3f},{r['p95_ci_ms'][2]:.3f}] | {r['p99_ci_ms'][0]:.3f} | "
            f"{r['retries_per_pred']:.2f} | {r['retry_avoided']} | {r['stale_releases']} | "
            f"{r['retryable_outcome_rate']*100:.0f}% | {r['max_gate_hold_ms']:.3f} |"
        )
    print("\n=== Fresh-Process Recovery Phase Breakdown (repeats=5) ===")
    for p in rec_phases:
        print(f"  {p['phase']:24s}: min={p['min_ms']:.2f}ms med={p['median_ms']:.2f}ms max={p['max_ms']:.2f}ms")
    print("\n=== Process Worker ('spawn') Probe ===")
    print(" ", json.dumps(mp_probe))
    print("\n=== Budget / Pinned RAM Time Series ===")
    for s in ts_pin["series"]:
        print(" ", s)
    print("  retained_after_release=", ts_pin["retained_views_after_release"], "wal_after_ckpt=", ts_pin["wal_bytes_after_checkpoint"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""AGY Phase 8 Substantive Response-to-Review Experiments.

All outputs go strictly to run/agy_out/phase8/ (never overwrites prior phases).

1. C2: MOOC len600_H120 vs len1200_H120 vs len1200_H240 event-level reversal analysis
   (unique active nodes, mean/max degree, causal-cone affected node fraction, updates).
2. C3: global_gen vs global_gen_batched vs per_read vs unsafe_no_val across 1/2/4/8/16
   spawned workers on real frozen PyTorch TGN (Wikipedia 600, 224 nodes), warmed, 3 trials/cell,
   n=1,000/trial, reporting retries/pred, stale releases, spawn cost, and per-call timing CIs.
3. C4: Real-TGN coordinator vs worker compute breakdown at 4, 8, and 16 workers
   (worker PyTorch scoring ms, coordinator validation ms, IPC/pickle/scheduling overhead ms).
4. C5: Affected-fraction breakeven sweep (0%, 25%, 50%, 75%, 100%) on real PyTorch TGN
   (4 workers, warmed, 3 trials/cell, n=1,000/trial) comparing global_gen_batched vs per_read.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from erasure.tgn import FrozenTGNKernel, configure_deterministic_cpu, load_real_dataset, train_and_freeze_tgn
from erasure.types import NeighborEntry, NodeState
from experiments.agy_phase5_real_tgn import (
    _independent_tgn_replay,
    _init_tgn_worker,
    _tgn_worker_score,
)


def _timed_worker_score(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _tgn_worker_score(task)
    res["worker_score_ms"] = (time.perf_counter() - t0) * 1000.0
    return res


def _boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 11) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    med = float(np.median(arr))
    rng = np.random.default_rng(seed)
    bs = [float(np.median(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return [med, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def analyze_mooc_reversal() -> dict[str, Any]:
    """C2: Explain why mooc_len600_H120 favored periodic_replay while mooc_len1200_H120 favored sv."""
    results: dict[str, Any] = {}
    for label, max_ev, h_win in [
        ("mooc_len600_H120", 600, 120),
        ("mooc_len1200_H120", 1200, 120),
        ("mooc_len1200_H240", 1200, 240),
    ]:
        ds = load_real_dataset("mooc", data_dir="data", max_events=max_ev, feature_dim=8, seed=17)
        post = ds.post_events
        w = len(post)
        elig = [e for e in post if e.position > max(0, w - h_win)]
        # Compute causal-cone affected node fraction for every eligible single deletion
        affected_fracs: list[float] = []
        replay_updates: list[int] = []
        deg = Counter()
        for e in elig:
            deg[e.source] += 1
            deg[e.destination] += 1
        win_nodes = set(deg.keys())
        pos_to_idx = {e.position: i for i, e in enumerate(elig)}
        # Use every eligible position (120 or 240 — tiny, exact!)
        for idx, target in enumerate(elig):
            tainted = {target.source, target.destination}
            upd = 0
            for later in elig[idx + 1 :]:
                if later.source in tainted or later.destination in tainted:
                    tainted.add(later.source)
                    tainted.add(later.destination)
                    upd += 1
            affected_fracs.append(len(tainted) / max(1, len(win_nodes)))
            replay_updates.append(upd)

        results[label] = {
            "max_events": max_ev,
            "horizon_h": h_win,
            "post_events": w,
            "window_events": len(elig),
            "total_nodes": ds.num_nodes,
            "window_active_nodes": len(win_nodes),
            "max_degree_in_window": max(deg.values()),
            "mean_degree_in_window": float(np.mean(list(deg.values()))),
            "top1_node_event_share": max(deg.values()) / max(1, len(elig)),
            "affected_node_frac_mean": float(np.mean(affected_fracs)),
            "affected_node_frac_median": float(np.median(affected_fracs)),
            "affected_node_frac_p90": float(np.percentile(affected_fracs, 90)),
            "causal_updates_mean": float(np.mean(replay_updates)),
            "causal_updates_median": float(np.median(replay_updates)),
            "causal_updates_ratio_to_window": float(np.mean(replay_updates)) / max(1, len(elig)),
        }
    return results


def _run_batch_policy(
    pool: mp.pool.Pool,
    tasks: list[dict[str, Any]],
    pol: str,
    key1: tuple[int, int, str, str],
    ntok1: dict[int, str],
    btok1: dict[int, str],
    exp_map: dict[tuple[int, int], float],
) -> dict[str, Any]:
    n_total = len(tasks)
    mhash, chash, qts = key1[2], key1[3], tasks[0]["qts"]
    t0 = time.perf_counter()
    first = pool.map(_timed_worker_score, tasks, chunksize=max(1, n_total // 16))
    t_after_first = time.perf_counter()

    published: list[dict[str, Any]] = []
    retry_tasks: list[dict[str, Any]] = []
    avoided = 0
    if pol == "unsafe_no_val":
        published = first
    elif pol == "global_gen_batched":
        if any(r["vkey"] != key1 for r in first):
            retry_tasks = [
                {
                    "req_id": r["req_id"], "head": key1[0], "epoch": key1[1],
                    "model_hash": mhash, "config_hash": chash,
                    "src": r["src"], "dst": r["dst"], "k": 5, "qts": qts,
                }
                for r in first
            ]
        else:
            published = first
    elif pol == "global_gen":
        for r in first:
            if r["vkey"] == key1:
                published.append(r)
            else:
                retry_tasks.append(
                    {
                        "req_id": r["req_id"], "head": key1[0], "epoch": key1[1],
                        "model_hash": mhash, "config_hash": chash,
                        "src": r["src"], "dst": r["dst"], "k": 5, "qts": qts,
                    }
                )
    else:  # per_read
        for r in first:
            changed = r["vkey"] != key1
            ok = (
                all(ntok1[nid] == tok for nid, tok in r["node_tokens"].items())
                and all(btok1[nid] == tok for nid, tok in r["nbr_tokens"].items())
            )
            if ok:
                if changed:
                    avoided += 1
                published.append(r)
            else:
                retry_tasks.append(
                    {
                        "req_id": r["req_id"], "head": key1[0], "epoch": key1[1],
                        "model_hash": mhash, "config_hash": chash,
                        "src": r["src"], "dst": r["dst"], "k": 5, "qts": qts,
                    }
                )
    t_after_val = time.perf_counter()

    retry_res: list[dict[str, Any]] = []
    if retry_tasks:
        retry_res = pool.map(_timed_worker_score, retry_tasks, chunksize=max(1, len(retry_tasks) // 8))
        published.extend(retry_res)
    t_end = time.perf_counter()

    total_ms = (t_end - t0) * 1000.0
    first_wall_ms = (t_after_first - t0) * 1000.0
    coord_val_ms = (t_after_val - t_after_first) * 1000.0
    retry_wall_ms = (t_end - t_after_val) * 1000.0
    sum_worker_ms = sum(r["worker_score_ms"] for r in first) + sum(r["worker_score_ms"] for r in retry_res)
    stale = sum(1 for r in published if r["score"] != exp_map[(r["src"], r["dst"])])

    return {
        "n_preds": n_total,
        "goodput_pred_s": n_total / (total_ms / 1000.0),
        "total_ms": total_ms,
        "first_wave_wall_ms": first_wall_ms,
        "coord_validate_ms": coord_val_ms,
        "retry_wave_wall_ms": retry_wall_ms,
        "sum_worker_score_ms": sum_worker_ms,
        "retries_per_pred": len(retry_tasks) / n_total,
        "retry_avoided": avoided,
        "stale_releases": stale,
    }


def run_scaling_and_breakeven() -> dict[str, Any]:
    """C3 + C4 (1/2/4/8/16 workers incl. global_gen_batched + breakdown) & C5 (breakeven sweep)."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    ds = load_real_dataset("wikipedia", data_dir="data", max_events=600, feature_dim=8, seed=17)
    kernel, _ = train_and_freeze_tgn(
        dataset_name=ds.name, train_events=ds.train_events, val_events=ds.val_events,
        num_nodes=ds.num_nodes, feature_dim=ds.feature_dim, memory_dim=16, epochs=1, top_k=5, seed=17,
    )
    model_bytes = kernel.state_bytes()
    all_ev = ds.prefix_events + ds.post_events
    target_ev = ds.post_events[-5]
    aff_src, aff_dst = target_ev.source, target_ev.destination
    v0, ntok0, btok0, _ = _independent_tgn_replay(kernel, ds.num_nodes, all_ev, set(), 5)
    v1, ntok1, btok1, _ = _independent_tgn_replay(kernel, ds.num_nodes, all_ev, {target_ev.event_id}, 5)
    unrel_nodes = [n for n in range(ds.num_nodes) if ntok0[n] == ntok1[n] and btok0[n] == btok1[n]]
    unrel_src, unrel_dst = unrel_nodes[0], unrel_nodes[1]
    mhash, chash = kernel.model_id, "tgn-p8-v1"
    key0 = (len(ds.post_events), 0, mhash, chash)
    key1 = (len(ds.post_events), 1, mhash, chash)
    qts = float(ds.post_events[-1].timestamp + 1.0)

    exp_map = {
        (aff_src, aff_dst): kernel.score(
            NodeState(v1["memories"][aff_src], v1["timestamps"][aff_src]),
            NodeState(v1["memories"][aff_dst], v1["timestamps"][aff_dst]),
            [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][aff_src]],
            [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][aff_dst]],
            qts,
        ),
        (unrel_src, unrel_dst): kernel.score(
            NodeState(v1["memories"][unrel_src], v1["timestamps"][unrel_src]),
            NodeState(v1["memories"][unrel_dst], v1["timestamps"][unrel_dst]),
            [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][unrel_src]],
            [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][unrel_dst]],
            qts,
        ),
    }

    def _make_tasks(n_preds: int, aff_frac: float) -> list[dict[str, Any]]:
        n_aff = int(round(n_preds * aff_frac))
        out = []
        for i in range(n_preds):
            # Interleave deterministically so chunking sees uniform mix
            is_aff = ((i * n_aff) // n_preds) < (((i + 1) * n_aff) // n_preds) if n_aff > 0 else False
            if aff_frac == 1.0:
                is_aff = True
            elif aff_frac == 0.0:
                is_aff = False
            elif aff_frac == 0.5:
                is_aff = (i % 2 == 0)
            out.append({
                "req_id": f"t-{i}", "head": key0[0], "epoch": 0,
                "model_hash": mhash, "config_hash": chash,
                "src": aff_src if is_aff else unrel_src,
                "dst": aff_dst if is_aff else unrel_dst,
                "k": 5, "qts": qts,
            })
        return out

    ctx = mp.get_context("spawn")
    init_views = {key0: v0, key1: v1}
    n_preds = 1000
    n_trials = 3
    alt_tasks = _make_tasks(n_preds, 0.5)
    scaling_rows: list[dict[str, Any]] = []
    breakeven_rows: list[dict[str, Any]] = []

    for workers in (1, 2, 4, 8, 16):
        ts0 = time.perf_counter()
        with ctx.Pool(processes=workers, initializer=_init_tgn_worker, initargs=(model_bytes, init_views)) as pool:
            # Explicit warmup on BOTH views so lazy PyTorch/OpenMP init doesn't distort first policy
            _ = pool.map(_timed_worker_score, alt_tasks[:64], chunksize=max(1, 64 // workers))
            warm1 = [{**t, "epoch": 1} for t in alt_tasks[:64]]
            _ = pool.map(_timed_worker_score, warm1, chunksize=max(1, 64 // workers))
            spawn_ms = (time.perf_counter() - ts0) * 1000.0

            for pol in ("global_gen", "global_gen_batched", "per_read", "unsafe_no_val"):
                trials = [
                    _run_batch_policy(pool, alt_tasks, pol, key1, ntok1, btok1, exp_map)
                    for _ in range(n_trials)
                ]
                gp_list = [r["goodput_pred_s"] for r in trials]
                tot_list = [r["total_ms"] for r in trials]
                ideal_worker_ms = float(np.median([r["sum_worker_score_ms"] for r in trials])) / workers
                med_total_ms = float(np.median(tot_list))
                med_coord_val = float(np.median([r["coord_validate_ms"] for r in trials]))
                est_ipc_sched_ms = max(0.0, med_total_ms - ideal_worker_ms - med_coord_val)
                scaling_rows.append({
                    "workers": workers,
                    "policy": pol,
                    "n_preds": n_preds,
                    "n_trials": n_trials,
                    "spawn_and_warmup_ms": spawn_ms,
                    "goodput_med_pred_s": float(np.median(gp_list)),
                    "goodput_min_pred_s": float(np.min(gp_list)),
                    "goodput_max_pred_s": float(np.max(gp_list)),
                    "total_ms_med": med_total_ms,
                    "coord_validate_ms_med": med_coord_val,
                    "ideal_parallel_worker_ms": ideal_worker_ms,
                    "est_ipc_and_sched_ms": est_ipc_sched_ms,
                    "worker_compute_share": ideal_worker_ms / max(1e-6, med_total_ms),
                    "coord_ipc_share": (med_coord_val + est_ipc_sched_ms) / max(1e-6, med_total_ms),
                    "retries_per_pred": trials[0]["retries_per_pred"],
                    "retry_avoided": trials[0]["retry_avoided"],
                    "stale_releases_total": sum(r["stale_releases"] for r in trials),
                })

            if workers == 4:
                for aff_frac in (0.0, 0.25, 0.50, 0.75, 1.0):
                    btasks = _make_tasks(n_preds, aff_frac)
                    for pol in ("global_gen_batched", "per_read"):
                        trials = [
                            _run_batch_policy(pool, btasks, pol, key1, ntok1, btok1, exp_map)
                            for _ in range(5)
                        ]
                        gp_list = [r["goodput_pred_s"] for r in trials]
                        breakeven_rows.append({
                            "affected_fraction": aff_frac,
                            "policy": pol,
                            "n_preds": n_preds,
                            "n_trials": 5,
                            "goodput_med_ci": _boot_ci(gp_list),
                            "retries_per_pred": trials[0]["retries_per_pred"],
                            "retry_avoided": trials[0]["retry_avoided"],
                            "stale_releases_total": sum(r["stale_releases"] for r in trials),
                        })

    return {
        "dataset": "wikipedia",
        "max_events": 600,
        "num_nodes": ds.num_nodes,
        "target_event": target_ev.event_id,
        "scaling_1_2_4_8_16": scaling_rows,
        "breakeven_4w": breakeven_rows,
    }


def main() -> int:
    mooc = analyze_mooc_reversal()
    scaling = run_scaling_and_breakeven()
    out = {"mooc_reversal_analysis": mooc, **scaling}
    out_dir = Path("run/agy_out/phase8")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase8_substantive.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== MOOC REVERSAL ANALYSIS ===")
    for k, v in mooc.items():
        print(k, {m: round(val, 3) if isinstance(val, float) else val for m, val in v.items()})

    print("\n=== REAL TGN SCALING (1/2/4/8/16, 3 warmed trials, n=1000) ===")
    for r in scaling["scaling_1_2_4_8_16"]:
        if r["policy"] != "unsafe_no_val":
            print(
                f"w={r['workers']:2d} {r['policy']:18s} gp={r['goodput_med_pred_s']:8,.0f} "
                f"[{r['goodput_min_pred_s']:,.0f},{r['goodput_max_pred_s']:,.0f}] "
                f"rpp={r['retries_per_pred']:.2f} wShare={r['worker_compute_share']:.2f} "
                f"cVal={r['coord_validate_ms_med']:.2f}ms stale={r['stale_releases_total']}"
            )

    print("\n=== BREAKEVEN SWEEP (4w, 5 warmed trials, n=1000) ===")
    for r in scaling["breakeven_4w"]:
        ci = r["goodput_med_ci"]
        print(
            f"aff={r['affected_fraction']:.2f} {r['policy']:18s} "
            f"gp={ci[0]:8,.0f} [{ci[1]:,.0f},{ci[2]:,.0f}] "
            f"rpp={r['retries_per_pred']:.2f} avoided={r['retry_avoided']:4d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

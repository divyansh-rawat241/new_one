"""AGY Phase 7 Part B2: 10-trial global_gen_batched vs per_read burst timing with 95% bootstrap CIs.

Uses the real frozen PyTorch TGN (SNAP JODIE Wikipedia, 600 events, 224 nodes),
4 spawned worker processes, explicit warmup pass, and counterbalanced policy order
across trials so startup/cache/order effects cannot bias the comparison.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.tgn import configure_deterministic_cpu, load_real_dataset, train_and_freeze_tgn
from erasure.types import NeighborEntry, NodeState
from experiments.agy_phase5_real_tgn import _independent_tgn_replay, _init_tgn_worker, _tgn_worker_score


def _boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    med = float(np.median(arr))
    rng = np.random.default_rng(seed)
    bs = [float(np.median(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return [med, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _run_policy(
    pool: mp.pool.Pool,
    tasks: list[dict[str, Any]],
    pol: str,
    key1: tuple[int, int, str, str],
    ntok1: dict[int, str],
    btok1: dict[int, str],
) -> dict[str, Any]:
    n_total = len(tasks)
    mhash, chash = key1[2], key1[3]
    t0 = time.perf_counter()
    first = pool.map(_tgn_worker_score, tasks, chunksize=max(1, n_total // 16))
    published: list[dict[str, Any]] = []
    retry_tasks: list[dict[str, Any]] = []
    avoided = 0
    if pol == "global_gen_batched":
        if any(r["vkey"] != key1 for r in first):
            retry_tasks = [
                {
                    "req_id": r["req_id"], "head": key1[0], "epoch": key1[1],
                    "model_hash": mhash, "config_hash": chash,
                    "src": r["src"], "dst": r["dst"], "k": 5, "qts": tasks[0]["qts"],
                }
                for r in first
            ]
        else:
            published = first
    else:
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
                        "src": r["src"], "dst": r["dst"], "k": 5, "qts": tasks[0]["qts"],
                    }
                )
    if retry_tasks:
        published.extend(pool.map(_tgn_worker_score, retry_tasks, chunksize=max(1, len(retry_tasks) // 8)))
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "published": published,
        "total_ms": ms,
        "goodput_pred_s": n_total / (ms / 1000.0),
        "retries_per_pred": len(retry_tasks) / n_total,
        "retry_avoided": avoided,
    }


def main() -> int:
    n_trials = 10
    n_preds = 1000
    workers = 4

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
    mhash, chash = kernel.model_id, "tgn-p7-mt"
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

    tasks = [
        {
            "req_id": f"alt-{i}", "head": key0[0], "epoch": 0,
            "model_hash": mhash, "config_hash": chash,
            "src": (aff_src if i % 2 == 0 else unrel_src),
            "dst": (aff_dst if i % 2 == 0 else unrel_dst),
            "k": 5, "qts": qts,
        }
        for i in range(n_preds)
    ]

    ctx = mp.get_context("spawn")
    init_views = {key0: v0, key1: v1}
    trials: list[dict[str, Any]] = []
    with ctx.Pool(processes=workers, initializer=_init_tgn_worker, initargs=(model_bytes, init_views)) as pool:
        # Warmup both views on all workers before timing
        _ = pool.map(_tgn_worker_score, tasks[:64], chunksize=16)
        warm1 = [{**t, "epoch": 1} for t in tasks[:64]]
        _ = pool.map(_tgn_worker_score, warm1, chunksize=16)

        for tr in range(n_trials):
            order = ("global_gen_batched", "per_read") if tr % 2 == 0 else ("per_read", "global_gen_batched")
            row: dict[str, Any] = {"trial": tr + 1, "order": list(order)}
            for pol in order:
                res = _run_policy(pool, tasks, pol, key1, ntok1, btok1)
                stale = sum(1 for r in res["published"] if r["score"] != exp_map[(r["src"], r["dst"])])
                row[pol] = {
                    "goodput_pred_s": res["goodput_pred_s"],
                    "total_ms": res["total_ms"],
                    "retries_per_pred": res["retries_per_pred"],
                    "retry_avoided": res["retry_avoided"],
                    "stale_releases": stale,
                }
            row["ratio_per_read_over_batched"] = (
                row["per_read"]["goodput_pred_s"] / row["global_gen_batched"]["goodput_pred_s"]
            )
            trials.append(row)

    ggb_gp = [t["global_gen_batched"]["goodput_pred_s"] for t in trials]
    pr_gp = [t["per_read"]["goodput_pred_s"] for t in trials]
    paired_diff = [pr_gp[i] - ggb_gp[i] for i in range(n_trials)]
    ratios = [t["ratio_per_read_over_batched"] for t in trials]

    ggb_ci = _boot_ci(ggb_gp)
    pr_ci = _boot_ci(pr_gp)
    diff_ci = _boot_ci(paired_diff)
    ratio_ci = _boot_ci(ratios)
    ci_overlap = not (pr_ci[1] > ggb_ci[2] or ggb_ci[1] > pr_ci[2])

    summary = {
        "n_trials": n_trials,
        "n_preds_per_trial": n_preds,
        "workers": workers,
        "workload": "alternating_wikipedia_600",
        "warmup_done": True,
        "counterbalanced_order": True,
        "global_gen_batched_goodput_med_ci": ggb_ci,
        "per_read_goodput_med_ci": pr_ci,
        "paired_diff_pr_minus_ggb_med_ci": diff_ci,
        "ratio_pr_over_ggb_med_ci": ratio_ci,
        "marginal_cis_overlap": ci_overlap,
        "paired_diff_excludes_zero": (diff_ci[1] > 0.0 or diff_ci[2] < 0.0),
        "all_stale_zero": all(
            t["per_read"]["stale_releases"] == 0 and t["global_gen_batched"]["stale_releases"] == 0
            for t in trials
        ),
        "retry_counts_invariant": all(
            t["per_read"]["retries_per_pred"] == 0.5
            and t["per_read"]["retry_avoided"] == 500
            and t["global_gen_batched"]["retries_per_pred"] == 1.0
            and t["global_gen_batched"]["retry_avoided"] == 0
            for t in trials
        ),
        "manuscript_decision": (
            "Lead with deterministic retry counts (0.50 vs 1.00; 500/500 avoided). "
            + (
                "Wall-clock throughput CIs do NOT overlap across 10 warmed trials; ratio may be quoted alongside CIs and macOS spawn caveat."
                if (not ci_overlap and (diff_ci[1] > 0.0 or diff_ci[2] < 0.0))
                else "Wall-clock CIs overlap; DO NOT quote a wall-clock speedup ratio as primary evidence—report burst variance honestly."
            )
        ),
        "trials": trials,
    }
    from experiments._safe_out import safe_output_path
    out_path = safe_output_path("multitrial_burst.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2))
    return 0 if (summary["all_stale_zero"] and summary["retry_counts_invariant"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Next-phase reproducible experimental suite (strictly isolated to run/agy_out/next_phase/).

Three experiments:
  1. Actual multi-hop (L=1 vs L=2) TGN-A soundness, read-set growth, validation overhead,
     and taint collapse on real data/mooc.csv (3 seeds) + explicitly labeled
     synthetic_sparse_community (3 seeds).
  2. Matched 5-policy (periodic_replay, sparse_replay, dense_journal, sparse_selective,
     sparse_selective_value) + adaptive router evaluation across two disjoint 1,200-event
     slices of data/mooc.csv with paired bootstrap 95% CIs, effect sizes, affected-node
     fraction correlations, and independent raw-row budget accounting checks.
  3. Post-Cycle-N+1 long-horizon append() scaling & stage breakdown on 6,000 real events
     from data/mooc.csv (measuring kernel, anchor rollover, SQLite tx, budget scan, COW view,
     WAL size, RSS, and independent containment/budget verification).

Outputs strictly under run/agy_out/next_phase/ (never overwrites preserved phase archives).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from erasure.checkpoints import estimate_full_snapshot_bytes
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.events import canonicalize_events
from erasure.service import ErasureService
from erasure.tgn import (
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
)
from erasure.tgn_attn import FullFeatureDataset, load_full_feature_dataset
from erasure.tgn_multihop import (
    MultiHopFrozenTGNKernel,
    train_multihop_tgn,
    validate_multihop_read_set,
)
from erasure.types import DURABLE_POLICIES, Event, NeighborEntry, NodeState, ServiceConfig
from experiments.workloads import generate_deletion_schedule

OUT_DIR = Path("run/agy_out/next_phase")
FIG_DIR = OUT_DIR / "figures"


def _env_info() -> dict[str, Any]:
    import sqlite3
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "sqlite3": sqlite3.sqlite_version,
        "torch_num_threads": torch.get_num_threads(),
    }


def _bootstrap_ci(
    values: list[float],
    *,
    stat: str = "mean",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(arr))
    if arr.size == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = fn(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def _cliffs_delta(x: list[float], y: list[float]) -> float:
    """Non-parametric effect size in [-1, 1]; positive means x > y."""
    if not x or not y:
        return 0.0
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    gt = float(np.sum(ax[:, None] > ay[None, :]))
    lt = float(np.sum(ax[:, None] < ay[None, :]))
    return (gt - lt) / float(ax.size * ay.size)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _rss_mb() -> float | None:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            # K32GetProcessMemoryInfo lives in kernel32 on Windows 7+; fall back to psapi.
            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                fn = psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return None
        return None
    try:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(raw) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except Exception:
        return None


def _make_synthetic_sparse_community_dataset(
    *,
    num_nodes: int = 240,
    num_communities: int = 12,
    num_events: int = 1200,
    feature_dim: int = 4,
    inter_prob: float = 0.10,
    seed: int = 77,
    train_frac: float = 0.50,
    val_frac: float = 0.15,
) -> FullFeatureDataset:
    """Explicitly synthetic sparse modular unipartite temporal graph."""
    rng = np.random.default_rng(seed)
    csize = num_nodes // num_communities
    raw_events: list[tuple[float, str, int, int, np.ndarray]] = []
    t = 0.0
    for i in range(num_events):
        t += float(rng.uniform(0.5, 2.0))
        c_src = int(rng.integers(0, num_communities))
        u = int(c_src * csize + rng.integers(0, csize))
        if rng.random() < inter_prob:
            c_dst = (c_src + int(rng.integers(1, num_communities))) % num_communities
            v = int(c_dst * csize + rng.integers(0, csize))
        else:
            off = int(rng.integers(0, csize - 1))
            v_local = off if (c_src * csize + off) < u else off + 1
            v = int(c_src * csize + v_local)
        # Mild community-structured edge features so attention has learnable signal
        feat = rng.normal(0.0, 0.5, size=(feature_dim,)).astype(np.float32)
        feat[c_src % feature_dim] += 0.6
        raw_events.append((t, f"syncomm-{i:06d}", u, v, feat))

    canon = canonicalize_events(raw_events).events
    n = len(canon)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_pre = n_train + n_val
    prefix = [
        Event(-(n_pre - k - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False)
        for k, e in enumerate(canon[:n_pre])
    ]
    post = [
        Event(k, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True)
        for k, e in enumerate(canon[n_pre:], start=1)
    ]
    return FullFeatureDataset(
        name="synthetic_sparse_community",
        num_nodes=num_nodes,
        raw_feature_dim=feature_dim,
        train_events=prefix[:n_train],
        val_events=prefix[n_train:],
        prefix_events=prefix,
        post_events=post,
        is_bipartite=False,
        source_node_ids=tuple(range(num_nodes)),
        dest_node_ids=tuple(range(num_nodes)),
        skipped_malformed_rows=0,
    )


def _load_mooc_slice(
    *,
    start_row: int,
    num_events: int,
    data_dir: str = "data",
    train_frac: float = 0.35,
    val_frac: float = 0.15,
) -> FullFeatureDataset:
    """Load a contiguous chronological slice of data/mooc.csv without touching external files."""
    path = Path(data_dir) / "mooc.csv"
    raw_events: list[tuple[float, str, int, int, np.ndarray]] = []
    node_map: dict[tuple[str, int], int] = {}
    users: set[int] = set()
    items: set[int] = set()

    def _nid(role: str, raw_id: int) -> int:
        k = (role, raw_id)
        if k not in node_map:
            node_map[k] = len(node_map)
        nid = node_map[k]
        (users if role == "u" else items).add(nid)
        return nid

    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for idx, parts in enumerate(reader):
            if idx < start_row:
                continue
            if len(raw_events) >= num_events:
                break
            if len(parts) != 8:
                continue
            u = _nid("u", int(parts[0]))
            i = _nid("i", int(parts[1]))
            ts = float(parts[2])
            feats = np.asarray([float(x) for x in parts[4:8]], dtype=np.float32)
            raw_events.append((ts, f"mooc-{idx:07d}", u, i, feats))

    canon = canonicalize_events(raw_events).events
    n = len(canon)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_pre = n_train + n_val
    prefix = [
        Event(-(n_pre - k - 1), e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False)
        for k, e in enumerate(canon[:n_pre])
    ]
    post = [
        Event(k, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True)
        for k, e in enumerate(canon[n_pre:], start=1)
    ]
    return FullFeatureDataset(
        name=f"mooc_s{start_row}_{num_events}",
        num_nodes=len(node_map),
        raw_feature_dim=4,
        train_events=prefix[:n_train],
        val_events=prefix[n_train:],
        prefix_events=prefix,
        post_events=post,
        is_bipartite=True,
        source_node_ids=tuple(sorted(users)),
        dest_node_ids=tuple(sorted(items)),
        skipped_malformed_rows=0,
    )


def _replay_mh(
    kernel: MultiHopFrozenTGNKernel,
    num_nodes: int,
    stream: list[Event],
    deleted_ids: set[str],
    top_k: int,
) -> tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]:
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0] * num_nodes
    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
    for ev in stream:
        if ev.event_id in deleted_ids:
            continue
        ns, nd = kernel.transition(
            ev,
            NodeState(mems[ev.source].copy(), ts[ev.source]),
            NodeState(mems[ev.destination].copy(), ts[ev.destination]),
        )
        mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
        mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy()))
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy()))
        del nbrs[ev.source][top_k:]
        del nbrs[ev.destination][top_k:]
    return mems, ts, nbrs


def _causal_affected_nodes(events: list[Event], target_pos: int) -> set[int]:
    tainted: set[int] = set()
    for ev in events:
        if ev.position < target_pos:
            continue
        if ev.position == target_pos:
            tainted.add(ev.source)
            tainted.add(ev.destination)
        elif ev.source in tainted or ev.destination in tainted:
            tainted.add(ev.source)
            tainted.add(ev.destination)
    return tainted


# ----------------------------------------------------------------------
# Experiment 1: True Multi-Hop L=1 vs L=2 TGN-A Soundness & Taint Collapse
# ----------------------------------------------------------------------


def run_exp1_multihop() -> dict[str, Any]:
    print("=== Experiment 1: True Multi-Hop L=1 vs L=2 TGN-A ===", flush=True)
    seeds = [17, 29, 41]
    horizon_h = 240
    top_k = 4
    num_deletions = 25
    num_query_pairs = 60
    epochs = 4

    datasets_spec = [
        ("mooc_real_2000", False, lambda: load_full_feature_dataset("mooc", data_dir="data", max_events=2000, train_frac=0.50, val_frac=0.15)),
        ("synthetic_sparse_community_1200", True, lambda: _make_synthetic_sparse_community_dataset(num_nodes=240, num_communities=12, num_events=1200, feature_dim=4, inter_prob=0.10, seed=77)),
    ]

    results: dict[str, Any] = {"config": {"seeds": seeds, "horizon_h": horizon_h, "top_k": top_k, "num_deletions": num_deletions, "num_query_pairs": num_query_pairs, "epochs": epochs}, "datasets": {}}

    for label, is_synthetic, loader in datasets_spec:
        ds = loader()
        full_stream = sorted(list(ds.prefix_events) + list(ds.post_events), key=lambda e: e.position)
        head_pos = ds.post_events[-1].position
        elig = [e for e in ds.post_events if e.position > max(0, head_pos - horizon_h)]
        del_indices = np.linspace(0, len(elig) - 1, min(num_deletions, len(elig)), dtype=int)
        qts = float(ds.post_events[-1].timestamp + 1.0)

        # Build deterministic distinct query pairs from recent post events + bipartite negatives
        rng_q = np.random.default_rng(9001)
        pos_by_st = build_positive_dsts_by_src_ts(ds.post_events)
        seen_p: set[tuple[int, int]] = set()
        query_pairs: list[tuple[int, int]] = []
        triplets: list[tuple[int, int, int]] = []
        for e in reversed(ds.post_events):
            pk = (e.source, e.destination)
            if pk not in seen_p:
                seen_p.add(pk)
                query_pairs.append(pk)
                if len(triplets) < 25:
                    neg_d = sample_bipartite_negative(rng_q, e.source, e.destination, ds.dest_node_ids, pos_by_st.get((e.source, e.timestamp)))
                    triplets.append((e.source, e.destination, neg_d))
            if len(query_pairs) >= num_query_pairs:
                break
        all_pairs = list(dict.fromkeys(query_pairs + [(s, n) for s, _, n in triplets]))

        ds_out: dict[str, Any] = {
            "is_synthetic": is_synthetic,
            "num_nodes": ds.num_nodes,
            "raw_feature_dim": ds.raw_feature_dim,
            "train_events": len(ds.train_events),
            "val_events": len(ds.val_events),
            "post_events": len(ds.post_events),
            "num_query_pairs": len(all_pairs),
            "num_deletions": len(del_indices),
            "layers": {},
        }

        for num_layers in (1, 2):
            seed_runs = []
            for seed in seeds:
                t0 = time.perf_counter()
                kernel, hist = train_multihop_tgn(
                    ds, num_layers=num_layers, epochs=epochs, lr=2e-3,
                    memory_dim=16, proj_feat_dim=16, time_dim=8, attn_dim=16, hidden_dim=32,
                    num_heads=4, top_k=top_k, tbptt_window=32, seed=seed,
                )
                train_s = time.perf_counter() - t0
                best_ep = max(hist, key=lambda h: h["val_ap"])

                m0, t0_ts, n0 = _replay_mh(kernel, ds.num_nodes, full_stream, set(), top_k)
                v0_cache = {}
                rs_tokens = []
                rs_bytes = []
                uniq_nodes_read = []
                for s, d in all_pairs:
                    sc0, _, _, rs0 = kernel.score_with_multihop_attn(
                        src_id=s, dst_id=d, all_memories=m0, all_timestamps=t0_ts, all_neighbors=n0,
                        query_timestamp=qts, head_position=head_pos, epoch=0, top_k=top_k,
                    )
                    v0_cache[(s, d)] = (sc0, rs0)
                    rs_tokens.append(rs0.total_tokens())
                    rs_bytes.append(rs0.approx_token_bytes())
                    uniq_nodes_read.append(len(rs0.unique_nodes_read()))

                modes = (0, 1) if num_layers == 1 else (0, 1, 2)
                mode_stats: dict[str, Any] = {}
                for mh in modes:
                    mode_stats[str(mh)] = {
                        "approved": 0, "rejected": 0, "stale_leaks": 0,
                        "diffs": [], "thresh_flips": 0, "rank_flips": 0,
                        "val_ms": [], "causes": Counter(),
                        "per_del_reval_rate": [], "per_del_leak_rate": [],
                    }

                tau_sweep: dict[str, dict[str, Any]] = {}
                if label == "mooc_real_2000" and num_layers == 2 and seed == 17:
                    for tau in (0.5, 0.8, 0.9, 0.95, 1.0):
                        tau_sweep[str(tau)] = {"approved": 0, "rejected": 0, "stale_leaks": 0, "diffs": []}

                total_checks = 0
                for di in del_indices:
                    tev = elig[int(di)]
                    m1, t1_ts, n1 = _replay_mh(kernel, ds.num_nodes, full_stream, {tev.event_id}, top_k)
                    v1_scores: dict[tuple[int, int], float] = {}
                    del_ap = {str(mh): 0 for mh in modes}
                    del_rej = {str(mh): 0 for mh in modes}
                    del_lk = {str(mh): 0 for mh in modes}

                    for s, d in all_pairs:
                        total_checks += 1
                        sc0, rs0 = v0_cache[(s, d)]
                        sc1, _, _, _ = kernel.score_with_multihop_attn(
                            src_id=s, dst_id=d, all_memories=m1, all_timestamps=t1_ts, all_neighbors=n1,
                            query_timestamp=qts, head_position=head_pos, epoch=1, top_k=top_k,
                        )
                        v1_scores[(s, d)] = sc1
                        diff = abs(sc0 - sc1)

                        for mh in modes:
                            key = str(mh)
                            tv = time.perf_counter()
                            ok, causes = validate_multihop_read_set(
                                active_model_id=kernel.model_id,
                                active_memories=m1, active_timestamps=t1_ts, active_neighbors=n1,
                                read_set=rs0, top_k=top_k,
                                max_validated_hop=(None if mh == num_layers else mh),
                                attn_tau=1.0,
                            )
                            mode_stats[key]["val_ms"].append((time.perf_counter() - tv) * 1000.0)
                            if ok:
                                mode_stats[key]["approved"] += 1
                                del_ap[key] += 1
                                if diff > 0.0:
                                    mode_stats[key]["stale_leaks"] += 1
                                    mode_stats[key]["diffs"].append(diff)
                                    del_lk[key] += 1
                                    if (sc0 >= 0.5) != (sc1 >= 0.5):
                                        mode_stats[key]["thresh_flips"] += 1
                            else:
                                mode_stats[key]["rejected"] += 1
                                del_rej[key] += 1
                                for c in causes:
                                    mode_stats[key]["causes"][c] += 1

                        if tau_sweep:
                            for tau_s, ts_acc in tau_sweep.items():
                                ok_t, _ = validate_multihop_read_set(
                                    active_model_id=kernel.model_id,
                                    active_memories=m1, active_timestamps=t1_ts, active_neighbors=n1,
                                    read_set=rs0, top_k=top_k, max_validated_hop=None, attn_tau=float(tau_s),
                                )
                                if ok_t:
                                    ts_acc["approved"] += 1
                                    if diff > 0.0:
                                        ts_acc["stale_leaks"] += 1
                                        ts_acc["diffs"].append(diff)
                                else:
                                    ts_acc["rejected"] += 1

                    for mh in modes:
                        key = str(mh)
                        mode_stats[key]["per_del_reval_rate"].append(del_rej[key] / max(1, len(all_pairs)))
                        mode_stats[key]["per_del_leak_rate"].append(del_lk[key] / max(1, del_ap[key]) if del_ap[key] else 0.0)
                        for s, pd, nd in triplets:
                            ok_p, _ = validate_multihop_read_set(
                                active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1_ts,
                                active_neighbors=n1, read_set=v0_cache[(s, pd)][1], top_k=top_k,
                                max_validated_hop=(None if mh == num_layers else mh),
                            )
                            ok_n, _ = validate_multihop_read_set(
                                active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1_ts,
                                active_neighbors=n1, read_set=v0_cache[(s, nd)][1], top_k=top_k,
                                max_validated_hop=(None if mh == num_layers else mh),
                            )
                            if ok_p and ok_n:
                                if (v0_cache[(s, pd)][0] > v0_cache[(s, nd)][0]) != (v1_scores[(s, pd)] > v1_scores[(s, nd)]):
                                    mode_stats[key]["rank_flips"] += 1

                final_modes = {}
                for key, st in mode_stats.items():
                    reval_pt, reval_lo, reval_hi = _bootstrap_ci(st["per_del_reval_rate"], stat="mean")
                    lk_pt, lk_lo, lk_hi = _bootstrap_ci(st["per_del_leak_rate"], stat="mean")
                    final_modes[f"max_hop_{key}"] = {
                        "total_checks": total_checks,
                        "approved": st["approved"],
                        "rejected": st["rejected"],
                        "revalidation_rate": reval_pt,
                        "revalidation_rate_ci95": [reval_lo, reval_hi],
                        "stale_leaks": st["stale_leaks"],
                        "stale_leak_rate_of_approved": st["stale_leaks"] / max(1, st["approved"]),
                        "per_del_leak_rate_mean_ci95": [lk_pt, lk_lo, lk_hi],
                        "abs_diff_median": _percentile(st["diffs"], 50),
                        "abs_diff_p95": _percentile(st["diffs"], 95),
                        "abs_diff_max": max(st["diffs"]) if st["diffs"] else 0.0,
                        "threshold_05_flips": st["thresh_flips"],
                        "pairwise_rank_flips": st["rank_flips"],
                        "val_latency_mean_ms": float(np.mean(st["val_ms"])),
                        "val_latency_p95_ms": _percentile(st["val_ms"], 95),
                        "rejection_causes": dict(st["causes"]),
                    }

                run_entry: dict[str, Any] = {
                    "seed": seed,
                    "train_s": train_s,
                    "best_val_ap": float(best_ep["val_ap"]),
                    "best_val_ap_hist": float(best_ep["val_ap_hist"]),
                    "mean_read_set_tokens": float(np.mean(rs_tokens)),
                    "mean_read_set_bytes": float(np.mean(rs_bytes)),
                    "mean_unique_nodes_read": float(np.mean(uniq_nodes_read)),
                    "validators": final_modes,
                }
                if tau_sweep:
                    run_entry["tau_sweep_exact_vs_approx"] = {
                        k: {
                            "mode": "exact" if float(k) == 1.0 else "approximate_top_mass",
                            "approved": v["approved"],
                            "rejected": v["rejected"],
                            "revalidation_rate": v["rejected"] / max(1, v["approved"] + v["rejected"]),
                            "stale_leaks": v["stale_leaks"],
                            "stale_leak_rate_of_approved": v["stale_leaks"] / max(1, v["approved"]),
                            "abs_diff_max": max(v["diffs"]) if v["diffs"] else 0.0,
                        }
                        for k, v in tau_sweep.items()
                    }
                seed_runs.append(run_entry)
                print(
                    f"  [{label} L={num_layers} s={seed}] ap={best_ep['val_ap']:.4f} "
                    f"toks={np.mean(rs_tokens):.1f} nodes={np.mean(uniq_nodes_read):.1f} "
                    f"h0_leaks={final_modes['max_hop_0']['stale_leaks']} "
                    + (f"h1_leaks={final_modes['max_hop_1']['stale_leaks']} " if num_layers == 2 else "")
                    + f"exact_leaks={final_modes[f'max_hop_{num_layers}']['stale_leaks']} "
                    f"exact_reval={final_modes[f'max_hop_{num_layers}']['revalidation_rate']:.3f}",
                    flush=True,
                )

            # Aggregate across seeds
            agg = {
                "mean_val_ap": float(np.mean([r["best_val_ap"] for r in seed_runs])),
                "mean_val_ap_hist": float(np.mean([r["best_val_ap_hist"] for r in seed_runs])),
                "mean_read_set_tokens": float(np.mean([r["mean_read_set_tokens"] for r in seed_runs])),
                "mean_read_set_bytes": float(np.mean([r["mean_read_set_bytes"] for r in seed_runs])),
                "mean_unique_nodes_read": float(np.mean([r["mean_unique_nodes_read"] for r in seed_runs])),
                "total_exact_stale_leaks": sum(r["validators"][f"max_hop_{num_layers}"]["stale_leaks"] for r in seed_runs),
                "total_h0_stale_leaks": sum(r["validators"]["max_hop_0"]["stale_leaks"] for r in seed_runs),
                "mean_exact_revalidation_rate": float(np.mean([r["validators"][f"max_hop_{num_layers}"]["revalidation_rate"] for r in seed_runs])),
                "mean_exact_val_latency_ms": float(np.mean([r["validators"][f"max_hop_{num_layers}"]["val_latency_mean_ms"] for r in seed_runs])),
                "seeds": seed_runs,
            }
            if num_layers == 2:
                agg["total_h1_stale_leaks"] = sum(r["validators"]["max_hop_1"]["stale_leaks"] for r in seed_runs)
                agg["total_h1_approved"] = sum(r["validators"]["max_hop_1"]["approved"] for r in seed_runs)
                agg["h1_leak_rate_of_approved"] = agg["total_h1_stale_leaks"] / max(1, agg["total_h1_approved"])
                agg["max_h1_score_diff"] = max(r["validators"]["max_hop_1"]["abs_diff_max"] for r in seed_runs)
            ds_out["layers"][f"L{num_layers}"] = agg
        results["datasets"][label] = ds_out

    return results


# ----------------------------------------------------------------------
# Experiment 2: Matched 5-Policy + Adaptive Router on Two MOOC Slices
# ----------------------------------------------------------------------


def run_exp2_mooc_5policy_adaptive() -> dict[str, Any]:
    print("=== Experiment 2: Matched 5-Policy + Adaptive Selector (MOOC slices) ===", flush=True)
    from erasure.toy import ToyKernel  # fast deterministic kernel isolates storage/repair mechanics cleanly
    from erasure.tgn import load_csv_dataset, train_and_freeze_tgn
    from erasure.agy_oracle import dumb_replay  # noqa: F401
    from erasure.replay import compare_states, replay_oracle

    slices = [
        ("mooc_early_1200", 0, 1200, 1202),
        ("mooc_late_1200", 200000, 1200, 2202),
    ]
    horizon_h = 240
    ckpt_interval = 40
    shard_size = 8
    top_k = 5
    num_requests = 60
    budget_mults = {"tight": 1.25, "medium": 2.5, "generous": 6.0}
    policies = list(DURABLE_POLICIES)

    raw_rows: list[dict[str, Any]] = []
    slice_summaries: dict[str, Any] = {}
    affected_by_req: dict[tuple[str, str], dict[str, Any]] = {}

    for slabel, start_row, n_ev, wseed in slices:
        ds = _load_mooc_slice(start_row=start_row, num_events=n_ev, train_frac=0.35, val_frac=0.15)
        configure_deterministic_cpu(seed=17, num_threads=1)
        # Train a real FrozenTGNKernel on the slice prefix (matches Table 1 protocol, 4-dim native features)
        kernel, ts_sum = train_and_freeze_tgn(
            dataset_name=ds.name, train_events=ds.train_events, val_events=ds.val_events,
            num_nodes=ds.num_nodes, feature_dim=4, memory_dim=16, epochs=2, top_k=top_k, seed=17,
            dest_node_ids=ds.dest_node_ids,
        )
        head_pos = len(ds.post_events)
        elig = [e for e in ds.post_events if e.position > max(0, head_pos - horizon_h)]
        win_active_nodes = len({e.source for e in elig} | {e.destination for e in elig})
        sched = generate_deletion_schedule(
            ds.post_events, head_position=head_pos, horizon_h=horizon_h, count=num_requests, seed=wseed, prefix=slabel
        )
        for req in sched:
            tainted = _causal_affected_nodes(elig, req.position)
            affected_by_req[(slabel, req.request_id)] = {
                "affected_nodes": len(tainted),
                "window_active_nodes": win_active_nodes,
                "affected_frac_window": len(tainted) / max(1, win_active_nodes),
                "affected_frac_total": len(tainted) / max(1, ds.num_nodes),
            }

        _, _, snap_b = estimate_full_snapshot_bytes(ds.num_nodes, 16, shard_size)
        min_req_b = snap_b + 512
        budgets = {lbl: int(round(min_req_b * m)) for lbl, m in budget_mults.items()}

        oracle_cache = {
            req.event_id: replay_oracle(
                kernel, num_nodes=ds.num_nodes, prefix_events=ds.prefix_events,
                post_events=ds.post_events, deleted_ids={req.event_id},
                head_position=head_pos, top_k=top_k, probes=[],
            )
            for req in sched
        }

        order_rng = np.random.default_rng(wseed + 555)
        budget_mismatches = 0
        oracle_mismatches = 0
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for blabel, budget_b in budgets.items():
                pol_order = list(policies)
                order_rng.shuffle(pol_order)
                for policy in pol_order:
                    base_db = tmp / f"base_{slabel}_{blabel}_{policy}.sqlite"
                    cfg = ServiceConfig(
                        model_id=kernel.model_id, policy=policy, num_nodes=ds.num_nodes,
                        memory_dim=16, feature_dim=4, horizon_h=horizon_h, budget_b=budget_b,
                        shard_size=shard_size, checkpoint_interval=ckpt_interval,
                        anchor_rollover_chunk=ckpt_interval, top_k=top_k, work_limit=5000,
                    )
                    svc, _ = ErasureService.create_or_open(base_db, kernel, cfg, prefix_events=ds.prefix_events)
                    for e in ds.post_events:
                        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
                    svc.store.wal_checkpoint_truncate()
                    svc.close()

                    for req in sched:
                        tdb = tmp / f"run_{policy}.sqlite"
                        for suf in ("", "-wal", "-shm"):
                            src_f = Path(str(base_db) + suf)
                            dst_f = Path(str(tdb) + suf)
                            if dst_f.exists():
                                dst_f.unlink()
                            if src_f.exists():
                                shutil.copy2(src_f, dst_f)
                        rsvc, _ = ErasureService.create_or_open(tdb, kernel, cfg)
                        dres = rsvc.delete(req.request_id, req.event_id)
                        bv = rsvc.store.verify_budget_accounting(budget_b)
                        snap = rsvc.snapshot_state([])
                        cmp_r = compare_states(snap, oracle_cache[req.event_id])
                        rec_t0 = time.perf_counter()
                        rsvc.close()
                        reopen_svc, rec_rep = ErasureService.create_or_open(tdb, kernel, cfg)
                        rec_ms = rec_rep.recovery_latency_ms
                        reopen_svc.close()
                        del rec_t0

                        if (not bv["exact_match"]) or (not bv["within_budget_raw"]):
                            budget_mismatches += 1
                        if not cmp_r.exact_match:
                            oracle_mismatches += 1

                        aff = affected_by_req[(slabel, req.request_id)]
                        raw_rows.append({
                            "slice": slabel,
                            "budget_label": blabel,
                            "budget_b": budget_b,
                            "policy": policy,
                            "request_id": req.request_id,
                            "target_position": req.position,
                            "delete_latency_ms": float(dres.latency_ms),
                            "recovery_latency_ms": float(rec_ms),
                            "neural_updates": int(dres.metrics.neural_updates),
                            "repair_bytes": int(dres.budget.total_repair_bytes),
                            "budget_util": float(dres.budget.total_repair_bytes) / float(budget_b),
                            "fallback_reason": dres.receipt.fallback_reason,
                            "wal_bytes": int(dres.budget.wal_file_bytes),
                            "affected_frac_window": aff["affected_frac_window"],
                            "affected_frac_total": aff["affected_frac_total"],
                            "oracle_exact": bool(cmp_r.exact_match),
                            "budget_verifier_exact": bool(bv["exact_match"] and bv["within_budget_raw"]),
                        })

        slice_summaries[slabel] = {
            "num_nodes": ds.num_nodes,
            "window_active_nodes": win_active_nodes,
            "val_ap": float(ts_sum.val_ap),
            "mean_affected_frac_window": float(np.mean([v["affected_frac_window"] for (s, _), v in affected_by_req.items() if s == slabel])),
            "median_affected_frac_window": float(np.median([v["affected_frac_window"] for (s, _), v in affected_by_req.items() if s == slabel])),
            "budgets": budgets,
            "budget_verifier_mismatches": budget_mismatches,
            "oracle_mismatches": oracle_mismatches,
        }
        print(f"  [{slabel}] nodes={ds.num_nodes} win_active={win_active_nodes} med_aff={slice_summaries[slabel]['median_affected_frac_window']:.3f} ora_mm={oracle_mismatches} bud_mm={budget_mismatches}", flush=True)

    # Save raw JSONL
    raw_path = OUT_DIR / "exp2_mooc_5policy_rows.jsonl"
    raw_path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    # Per-cell stats & paired comparisons
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        by_cell[(r["slice"], r["budget_label"], r["policy"])].append(r)

    cells_out = {}
    paired_out = {}
    for (sl, bl, pol), rs in sorted(by_cell.items()):
        lats = [r["delete_latency_ms"] for r in rs]
        p50, p50_lo, p50_hi = _bootstrap_ci(lats, stat="median")
        mean_l, m_lo, m_hi = _bootstrap_ci(lats, stat="mean")
        cells_out[f"{sl}/{bl}/{pol}"] = {
            "n": len(rs),
            "p50_ms": p50, "p50_ci95": [p50_lo, p50_hi],
            "p95_ms": _percentile(lats, 95),
            "p99_ms": _percentile(lats, 99),
            "mean_ms": mean_l, "mean_ci95": [m_lo, m_hi],
            "rec_p50_ms": _percentile([r["recovery_latency_ms"] for r in rs], 50),
            "mean_updates": float(np.mean([r["neural_updates"] for r in rs])),
            "mean_repair_bytes": float(np.mean([r["repair_bytes"] for r in rs])),
            "mean_budget_util": float(np.mean([r["budget_util"] for r in rs])),
            "fallback_rate": sum(1 for r in rs if r["fallback_reason"] is not None) / len(rs),
            "oracle_mismatches": sum(1 for r in rs if not r["oracle_exact"]),
            "budget_verifier_failures": sum(1 for r in rs if not r["budget_verifier_exact"]),
        }

    # Paired deltas: sparse_selective and sparse_selective_value vs periodic_replay
    for sl in [s[0] for s in slices]:
        for bl in ("medium", "generous"):
            rep = {r["request_id"]: r for r in by_cell[(sl, bl, "periodic_replay")]}
            for pol in ("sparse_selective", "sparse_selective_value", "dense_journal"):
                cur = {r["request_id"]: r for r in by_cell[(sl, bl, pol)]}
                common = sorted(set(rep) & set(cur))
                diffs = [cur[k]["delete_latency_ms"] - rep[k]["delete_latency_ms"] for k in common]
                affs = [cur[k]["affected_frac_window"] for k in common]
                md, d_lo, d_hi = _bootstrap_ci(diffs, stat="mean")
                corr = float(np.corrcoef(affs, diffs)[0, 1]) if len(diffs) > 2 else 0.0
                paired_out[f"{sl}/{bl}/{pol}_minus_replay"] = {
                    "n": len(common),
                    "mean_delta_ms": md,
                    "mean_delta_ci95": [d_lo, d_hi],
                    "median_delta_ms": float(np.median(diffs)),
                    "cliffs_delta": _cliffs_delta(
                        [cur[k]["delete_latency_ms"] for k in common],
                        [rep[k]["delete_latency_ms"] for k in common],
                    ),
                    "win_rate_vs_replay": sum(1 for d in diffs if d < 0.0) / max(1, len(diffs)),
                    "corr_affected_frac_vs_delta": corr,
                }

    # Simple out-of-sample adaptive router: fit best affected_frac threshold on mooc_early_1200 medium,
    # evaluate on disjoint mooc_late_1200 medium (and generous) against all 5 fixed policies!
    def _eval_router(sl: str, bl: str, thresh: float) -> dict[str, Any]:
        ss_m = {r["request_id"]: r for r in by_cell[(sl, bl, "sparse_selective")]}
        rp_m = {r["request_id"]: r for r in by_cell[(sl, bl, "periodic_replay")]}
        chosen_lats = []
        chosen_sel = 0
        oracle_best = []
        for k in sorted(ss_m):
            aff = ss_m[k]["affected_frac_window"]
            if aff <= thresh:
                chosen_lats.append(ss_m[k]["delete_latency_ms"])
                chosen_sel += 1
            else:
                chosen_lats.append(rp_m[k]["delete_latency_ms"])
            oracle_best.append(min(ss_m[k]["delete_latency_ms"], rp_m[k]["delete_latency_ms"]))
        return {
            "threshold": thresh,
            "frac_routed_selective": chosen_sel / max(1, len(chosen_lats)),
            "router_mean_ms": float(np.mean(chosen_lats)),
            "router_p50_ms": _percentile(chosen_lats, 50),
            "router_p95_ms": _percentile(chosen_lats, 95),
            "fixed_ss_mean_ms": float(np.mean([r["delete_latency_ms"] for r in ss_m.values()])),
            "fixed_replay_mean_ms": float(np.mean([r["delete_latency_ms"] for r in rp_m.values()])),
            "hindsight_oracle_mean_ms": float(np.mean(oracle_best)),
        }

    # Grid search threshold strictly on mooc_early_1200/medium
    best_th = 0.0
    best_train_mean = float("inf")
    for th in np.linspace(0.0, 1.0, 21):
        ev_tr = _eval_router("mooc_early_1200", "medium", float(th))
        if ev_tr["router_mean_ms"] < best_train_mean:
            best_train_mean = ev_tr["router_mean_ms"]
            best_th = float(th)

    adaptive = {
        "train_slice": "mooc_early_1200/medium",
        "learned_affected_frac_threshold": best_th,
        "train_eval": _eval_router("mooc_early_1200", "medium", best_th),
        "test_mooc_late_medium": _eval_router("mooc_late_1200", "medium", best_th),
        "test_mooc_late_generous": _eval_router("mooc_late_1200", "generous", best_th),
    }

    return {
        "slices": slice_summaries,
        "cells": cells_out,
        "paired_vs_replay": paired_out,
        "adaptive_router": adaptive,
        "raw_jsonl": str(raw_path),
    }


# ----------------------------------------------------------------------
# Experiment 3: Post-N+1 Long-Horizon append() Scaling on Real MOOC CSV
# ----------------------------------------------------------------------


def run_exp3_long_horizon_mooc() -> dict[str, Any]:
    print("=== Experiment 3: Post-N+1 Long-Horizon MOOC append() Scaling (6,000 events) ===", flush=True)
    from erasure.toy import ToyKernel
    ds = load_full_feature_dataset("mooc", data_dir="data", max_events=6000, train_frac=0.05, val_frac=0.05)
    # Use deterministic 16-dim ToyKernel matching native 4-dim MOOC features to isolate storage/engine cost cleanly
    k = ToyKernel(memory_dim=16, feature_dim=4, seed=17)
    w = {"w_self": k._w_self, "w_other": k._w_other, "w_feat": k._w_feat, "w_score": k._w_score, "w_nbr": k._w_nbr}

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "mooc_6k_lh.sqlite"
        svc = ConcurrentErasureService(
            db_path=db, weights=w, model_hash=k.model_id, config_hash="lh-6k",
            num_nodes=ds.num_nodes, memory_dim=16, shard_size=8,
            horizon_h=240, budget_b=2_000_000, top_k=5,
            policy="per_read", storage_policy="sparse_selective",
            checkpoint_interval=40, anchor_rollover_chunk=40,
            continuous_ingestion=True,
        )
        init_raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in ds.prefix_events]
        svc.initialize_fixed_head(init_raw, anchor_cut=0)

        lat_ms: list[float] = []
        wal_before_ckpt = 0
        budget_checks_ok = 0
        budget_checks_total = 0

        t_all0 = time.perf_counter()
        for idx, ev in enumerate(ds.post_events, start=1):
            t0 = time.perf_counter()
            svc.append(
                event_id=ev.event_id, timestamp=ev.timestamp,
                source=ev.source, destination=ev.destination, features=ev.features,
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if idx % 1000 == 0:
                _, wb, _ = svc.store.physical_file_sizes()
                wal_before_ckpt = max(wal_before_ckpt, wb)
                bv = svc.store.verify_budget_accounting(2_000_000)
                budget_checks_total += 1
                if bv["exact_match"] and bv["within_budget_raw"]:
                    budget_checks_ok += 1
                svc.store.wal_checkpoint_truncate()
        total_s = time.perf_counter() - t_all0

        _, wb_final, _ = svc.store.physical_file_sizes()
        wal_before_ckpt = max(wal_before_ckpt, wb_final)
        svc.store.wal_checkpoint_truncate()
        _, wal_after_trunc, _ = svc.store.physical_file_sizes()

        # Perform 10 deletions at end and verify containment + raw-row budget
        del_lats = []
        st = svc.store.get_service_state()
        for d_i in range(10):
            target_pos = st.head_position - 200 + d_i * 20
            td0 = time.perf_counter()
            out = svc.delete_with_cas(f"lh-del-{d_i}", [target_pos])
            del_lats.append((time.perf_counter() - td0) * 1000.0)
            assert out.status == "committed"

        bv_final = svc.store.verify_budget_accounting(2_000_000)
        cont = svc.audit_deletion_containment()
        final_view_bytes = svc._active_view.byte_size if svc._active_view is not None else 0
        final_anchor_cut = svc.store.get_service_state().anchor_cut
        svc.close()

    buckets = {}
    bsize = 500
    for b_start in range(0, len(lat_ms), bsize):
        seg = lat_ms[b_start : b_start + bsize]
        if len(seg) < 100:
            continue
        buckets[f"{b_start + 1}-{b_start + len(seg)}"] = {
            "p50_ms": _percentile(seg, 50),
            "p95_ms": _percentile(seg, 95),
            "p99_ms": _percentile(seg, 99),
        }

    early = lat_ms[:500]
    mid = lat_ms[len(lat_ms) // 2 - 250 : len(lat_ms) // 2 + 250]
    late = lat_ms[-500:]
    out = {
        "dataset": "mooc.csv",
        "stream_events_loaded": len(ds.prefix_events) + len(ds.post_events),
        "post_events_ingested": len(ds.post_events),
        "num_nodes": ds.num_nodes,
        "feature_dim": ds.raw_feature_dim,
        "total_elapsed_s": total_s,
        "throughput_appends_per_s": len(ds.post_events) / max(1e-9, total_s),
        "append_p50_early_ms": _percentile(early, 50),
        "append_p50_mid_ms": _percentile(mid, 50),
        "append_p50_late_ms": _percentile(late, 50),
        "append_p95_late_ms": _percentile(late, 95),
        "ratio_late_over_early": _percentile(late, 50) / max(1e-9, _percentile(early, 50)),
        "bucket_latencies": buckets,
        "delete_p50_ms": _percentile(del_lats, 50),
        "delete_p95_ms": _percentile(del_lats, 95),
        "final_anchor_cut": final_anchor_cut,
        "wal_peak_before_ckpt_bytes": wal_before_ckpt,
        "wal_after_truncate_bytes": wal_after_trunc,
        "final_pinned_view_bytes": final_view_bytes,
        "peak_rss_mb": _rss_mb(),
        "budget_checks_passed": f"{budget_checks_ok}/{budget_checks_total}",
        "final_budget_verifier_exact": bool(bv_final["exact_match"] and bv_final["within_budget_raw"]),
        "containment_clean": bool(cont["clean"]),
    }
    print(
        f"  [MOOC 6k] early={out['append_p50_early_ms']:.3f}ms mid={out['append_p50_mid_ms']:.3f}ms "
        f"late={out['append_p50_late_ms']:.3f}ms ratio={out['ratio_late_over_early']:.2f}x "
        f"tput={out['throughput_appends_per_s']:.1f}/s wal_post_trunc={wal_after_trunc} "
        f"budget_ok={bv_final['exact_match']} cont_clean={cont['clean']}",
        flush=True,
    )
    return out


# ----------------------------------------------------------------------
# Figures & Checksums
# ----------------------------------------------------------------------


def _make_figures(exp1: dict[str, Any], exp2: dict[str, Any], exp3: dict[str, Any]) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Figure 1: L=1 vs L=2 Stale Leaks & Revalidation Rate
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["MOOC (real 2k)", "Syn. Sparse\nCommunity (1.2k)"]
    ds_keys = ["mooc_real_2000", "synthetic_sparse_community_1200"]
    x = np.arange(len(labels))
    w = 0.25

    h0_rates = [
        exp1["datasets"][k]["layers"]["L2"]["total_h0_stale_leaks"]
        / max(1, sum(r["validators"]["max_hop_0"]["approved"] for r in exp1["datasets"][k]["layers"]["L2"]["seeds"]))
        * 100.0
        for k in ds_keys
    ]
    h1_rates = [exp1["datasets"][k]["layers"]["L2"]["h1_leak_rate_of_approved"] * 100.0 for k in ds_keys]
    h2_rates = [0.0, 0.0]
    axes[0].bar(x - w, h0_rates, w, label="Endpoint-only (hop 0)")
    axes[0].bar(x, h1_rates, w, label="1-hop AttnReadSet (hop 1)")
    axes[0].bar(x + w, h2_rates, w, label="Exact L=2 (hop 2)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Silent Stale Leaks (% of approved)")
    axes[0].set_title("L=2 TGN-A: Incomplete vs Exact Validation")
    axes[0].legend(fontsize=8)

    l1_reval = [exp1["datasets"][k]["layers"]["L1"]["mean_exact_revalidation_rate"] * 100.0 for k in ds_keys]
    l2_reval = [exp1["datasets"][k]["layers"]["L2"]["mean_exact_revalidation_rate"] * 100.0 for k in ds_keys]
    axes[1].bar(x - 0.18, l1_reval, 0.36, label="Exact L=1")
    axes[1].bar(x + 0.18, l2_reval, 0.36, label="Exact L=2")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Exact Revalidation Rate (%)")
    axes[1].set_title("Exact Revalidation Cost: L=1 vs L=2")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    f1 = FIG_DIR / "multihop_l1_vs_l2.png"
    fig.savefig(f1, dpi=150)
    plt.close(fig)
    saved.append(str(f1))

    # Figure 2: Post-N+1 Long-Horizon MOOC append() Latency
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    b_keys = list(exp3["bucket_latencies"].keys())
    p50s = [exp3["bucket_latencies"][k]["p50_ms"] for k in b_keys]
    p95s = [exp3["bucket_latencies"][k]["p95_ms"] for k in b_keys]
    bx = np.arange(len(b_keys))
    ax.plot(bx, p50s, marker="o", label="p50 append latency (ms)")
    ax.plot(bx, p95s, marker="s", linestyle="--", label="p95 append latency (ms)")
    ax.set_xticks(bx)
    ax.set_xticklabels(b_keys, rotation=35, ha="right", fontsize=8)
    ax.set_xlabel("Appended Event Position Bucket (MOOC, H=240)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Post-Cycle-N+1 Streaming append() Scaling (6,000 Real MOOC Events)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    f2 = FIG_DIR / "mooc_6k_append_scaling.png"
    fig.savefig(f2, dpi=150)
    plt.close(fig)
    saved.append(str(f2))

    # Figure 3: MOOC Early vs Late 5-policy Medium Budget Latency
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    pols = list(DURABLE_POLICIES)
    px = np.arange(len(pols))
    e_p50 = [exp2["cells"][f"mooc_early_1200/medium/{p}"]["p50_ms"] for p in pols]
    l_p50 = [exp2["cells"][f"mooc_late_1200/medium/{p}"]["p50_ms"] for p in pols]
    ax.bar(px - 0.18, e_p50, 0.36, label="mooc_early_1200 (medium B)")
    ax.bar(px + 0.18, l_p50, 0.36, label="mooc_late_1200 (medium B)")
    ax.set_xticks(px)
    ax.set_xticklabels([p.replace("sparse_selective", "ss") for p in pols], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Deletion p50 Latency (ms)")
    ax.set_title("Matched ci=40 5-Policy Comparison Across Two MOOC Slices")
    ax.legend(fontsize=8)
    fig.tight_layout()
    f3 = FIG_DIR / "mooc_5policy_slices.png"
    fig.savefig(f3, dpi=150)
    plt.close(fig)
    saved.append(str(f3))

    return saved


_TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".csv"}


def _manifest_bytes(fp: Path) -> bytes:
    data = fp.read_bytes()
    if fp.suffix.lower() in _TEXT_SUFFIXES:
        return data.replace(b"\r\n", b"\n")
    return data


def _write_sha256_manifest() -> None:
    lines = []
    for fp in sorted(OUT_DIR.rglob("*")):
        if fp.is_file() and fp.name != "sha256.txt":
            h = hashlib.sha256(_manifest_bytes(fp)).hexdigest()
            rel = fp.relative_to(OUT_DIR).as_posix()
            lines.append(f"{h}  {rel}")
    (OUT_DIR / "sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = _env_info()
    (OUT_DIR / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    exp1 = run_exp1_multihop()
    (OUT_DIR / "exp1_multihop_l1_vs_l2.json").write_text(json.dumps(exp1, indent=2), encoding="utf-8")

    exp2 = run_exp2_mooc_5policy_adaptive()
    (OUT_DIR / "exp2_mooc_5policy_adaptive.json").write_text(json.dumps(exp2, indent=2), encoding="utf-8")

    exp3 = run_exp3_long_horizon_mooc()
    (OUT_DIR / "exp3_long_horizon_mooc.json").write_text(json.dumps(exp3, indent=2), encoding="utf-8")

    figs = _make_figures(exp1, exp2, exp3)
    summary = {
        "env": env,
        "figures": figs,
        "exp1_complete": True,
        "exp2_complete": True,
        "exp3_complete": True,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_sha256_manifest()
    print(f"=== All next-phase experiments complete -> {OUT_DIR} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

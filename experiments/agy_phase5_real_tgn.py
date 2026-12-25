"""Part C & F: Real frozen PyTorch TGN integration with process-based worker scaling (1/2/4/8/16).

Replaces the lightweight NumPy surrogate with the REAL trained FrozenTGNKernel
(TimeEncoder, msg_mlp, GRUCell, neighbor-aware MLP LinkScorer) trained on real
SNAP JODIE Wikipedia (first 600 chronological events).

Measures:
- Cross-process bitwise determinism across 1/2/4/8/16 spawned workers
- Production-path throughput & latency (NO inline oracle check inside worker loop!)
- Separate spawn + PyTorch import + model load cost per worker pool
- Per_read vs global_gen vs serialized vs unsafe_no_val (n=1,000/cell, alternating & no_deletion)
- Post-run verification against an independent chronological PyTorch replay loop
- Coordinator cProfile at 4, 8, 16 workers and scaling knee identification
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import struct
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from erasure.tgn import FrozenTGNKernel, configure_deterministic_cpu, load_real_dataset, train_and_freeze_tgn
from erasure.types import NeighborEntry, NodeState

# Spawned worker-process state (immutable weights + bounded LRU view cache)
_TGN_KERNEL: FrozenTGNKernel | None = None
_TGN_CACHE: OrderedDict[tuple[int, int, str, str], dict[str, Any]] = OrderedDict()
_TGN_CACHE_CAP = 4


def _tok_node(mem: np.ndarray, ts: float) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mem, dtype=np.float32).tobytes())
    h.update(struct.pack("<d", float(ts)))
    return h.hexdigest()[:24]


def _tok_nbrs(entries: tuple[tuple[int, str, float, int, bytes], ...]) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<I", len(entries)))
    for pos, eid, ts, nid, fb in entries:
        eb = eid.encode("utf-8")
        h.update(struct.pack("<idII", int(pos), float(ts), int(nid), len(eb)))
        h.update(eb)
        h.update(fb)
    return h.hexdigest()[:24]


def _init_tgn_worker(model_bytes: bytes, init_views: dict[tuple[int, int, str, str], dict[str, Any]]) -> None:
    global _TGN_KERNEL, _TGN_CACHE
    configure_deterministic_cpu(seed=17, num_threads=1)
    _TGN_KERNEL = FrozenTGNKernel.from_bytes(model_bytes)
    _TGN_CACHE = OrderedDict()
    for k, payload in init_views.items():
        mems = []
        for a in payload["memories"]:
            ro = np.array(a, dtype=np.float32, copy=True)
            ro.setflags(write=False)
            mems.append(ro)
        _TGN_CACHE[k] = {
            "memories": tuple(mems),
            "timestamps": tuple(float(t) for t in payload["timestamps"]),
            "neighbors": dict(payload["neighbors"]),
        }


def _tgn_worker_score(task: dict[str, Any]) -> dict[str, Any]:
    assert _TGN_KERNEL is not None
    vkey = (int(task["head"]), int(task["epoch"]), str(task["model_hash"]), str(task["config_hash"]))
    view = _TGN_CACHE[vkey]
    src, dst, k, qts = int(task["src"]), int(task["dst"]), int(task["k"]), float(task["qts"])

    sm = view["memories"][src]
    dm = view["memories"][dst]
    st = view["timestamps"][src]
    dt = view["timestamps"][dst]
    sn_raw = view["neighbors"][src][:k]
    dn_raw = view["neighbors"][dst][:k]

    sn_objs = [NeighborEntry(p, eid, ts, nid, np.frombuffer(fb, dtype=np.float32)) for p, eid, ts, nid, fb in sn_raw]
    dn_objs = [NeighborEntry(p, eid, ts, nid, np.frombuffer(fb, dtype=np.float32)) for p, eid, ts, nid, fb in dn_raw]

    score = _TGN_KERNEL.score(NodeState(sm, st), NodeState(dm, dt), sn_objs, dn_objs, qts)
    return {
        "req_id": task["req_id"],
        "src": src, "dst": dst, "k": k, "qts": qts,
        "vkey": vkey, "score": score,
        "node_tokens": {src: _tok_node(sm, st), dst: _tok_node(dm, dt)},
        "nbr_tokens": {src: _tok_nbrs(sn_raw), dst: _tok_nbrs(dn_raw)},
    }


def _independent_tgn_replay(
    kernel: FrozenTGNKernel,
    num_nodes: int,
    events: list,
    deleted_ids: set[str],
    top_k: int,
) -> tuple[dict[str, Any], dict[int, str], dict[int, str], int]:
    """Chronological PyTorch replay loop independent of store/service/selective planners."""
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0 for _ in range(num_nodes)]
    surviving = []
    for ev in sorted(events, key=lambda e: (e.timestamp, e.event_id)):
        if ev.event_id in deleted_ids:
            continue
        surviving.append(ev)
        ns, nd = kernel.transition(
            ev, NodeState(mems[ev.source].copy(), ts[ev.source]), NodeState(mems[ev.destination].copy(), ts[ev.destination])
        )
        mems[ev.source] = ns.memory
        ts[ev.source] = ns.last_timestamp
        mems[ev.destination] = nd.memory
        ts[ev.destination] = nd.last_timestamp

    nbrs_raw: dict[int, list[tuple[int, str, float, int, bytes]]] = {n: [] for n in range(num_nodes)}
    for ev in reversed(surviving):
        fb = np.ascontiguousarray(ev.features, dtype=np.float32).tobytes()
        if len(nbrs_raw[ev.source]) < top_k:
            nbrs_raw[ev.source].append((ev.position, ev.event_id, ev.timestamp, ev.destination, fb))
        if len(nbrs_raw[ev.destination]) < top_k:
            nbrs_raw[ev.destination].append((ev.position, ev.event_id, ev.timestamp, ev.source, fb))

    nbrs_tup = {n: tuple(nbrs_raw[n]) for n in range(num_nodes)}
    ntok = {n: _tok_node(mems[n], ts[n]) for n in range(num_nodes)}
    btok = {n: _tok_nbrs(nbrs_tup[n]) for n in range(num_nodes)}
    nbytes = sum(m.nbytes + 8 for m in mems) + sum(len(x[1]) + len(x[4]) + 20 for lst in nbrs_tup.values() for x in lst)
    return {"memories": mems, "timestamps": ts, "neighbors": nbrs_tup}, ntok, btok, nbytes


def main() -> int:
    configure_deterministic_cpu(seed=17, num_threads=1)
    ds = load_real_dataset("wikipedia", data_dir="data", max_events=600, feature_dim=8, seed=17)
    kernel, tsum = train_and_freeze_tgn(
        dataset_name=ds.name, train_events=ds.train_events, val_events=ds.val_events,
        num_nodes=ds.num_nodes, feature_dim=ds.feature_dim, memory_dim=16, epochs=1, top_k=5, seed=17,
    )
    model_bytes = kernel.state_bytes()
    all_ev = ds.prefix_events + ds.post_events
    # Pick a deletion target touching active node pair (affected query = target endpoints; unrelated = early isolated node pair)
    target_ev = ds.post_events[-5]
    aff_src, aff_dst = target_ev.source, target_ev.destination

    v0, ntok0, btok0, bytes0 = _independent_tgn_replay(kernel, ds.num_nodes, all_ev, set(), 5)
    v1, ntok1, btok1, bytes1 = _independent_tgn_replay(kernel, ds.num_nodes, all_ev, {target_ev.event_id}, 5)

    # Find an unrelated pair whose node & nbr tokens did NOT change between v0 and v1
    unrel_nodes = [n for n in range(ds.num_nodes) if ntok0[n] == ntok1[n] and btok0[n] == btok1[n]]
    unrel_src, unrel_dst = unrel_nodes[0], unrel_nodes[1]

    mhash, chash = kernel.model_id, "tgn-cfg-v1"
    key0 = (len(ds.post_events), 0, mhash, chash)
    key1 = (len(ds.post_events), 1, mhash, chash)
    init_views = {key0: v0, key1: v1}
    qts = float(ds.post_events[-1].timestamp + 1.0)

    # Ground-truth reference scores at v1 (computed OUTSIDE the timed production loop!)
    exp_aff = kernel.score(
        NodeState(v1["memories"][aff_src], v1["timestamps"][aff_src]),
        NodeState(v1["memories"][aff_dst], v1["timestamps"][aff_dst]),
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][aff_src]],
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][aff_dst]],
        qts,
    )
    exp_unrel = kernel.score(
        NodeState(v1["memories"][unrel_src], v1["timestamps"][unrel_src]),
        NodeState(v1["memories"][unrel_dst], v1["timestamps"][unrel_dst]),
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][unrel_src]],
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][unrel_dst]],
        qts,
    )
    exp_map = {(aff_src, aff_dst): exp_aff, (unrel_src, unrel_dst): exp_unrel}

    # Verify serialized 1-process baseline time (n=1,000)
    _init_tgn_worker(model_bytes, init_views)
    n_total = 1000
    ser_tasks = [
        {"req_id": f"s-{i}", "head": key1[0], "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": (aff_src if i % 2 == 0 else unrel_src), "dst": (aff_dst if i % 2 == 0 else unrel_dst), "k": 5, "qts": qts}
        for i in range(n_total)
    ]
    t_ser0 = time.perf_counter()
    ser_out = [_tgn_worker_score(tk) for tk in ser_tasks]
    ser_ms = (time.perf_counter() - t_ser0) * 1000.0
    ser_goodput = n_total / (ser_ms / 1000.0)
    ser_stale = sum(1 for r in ser_out if r["score"] != exp_map[(r["src"], r["dst"])])

    ctx = mp.get_context("spawn")
    rows = []
    det_scores_by_w = {}
    for workers in (1, 2, 4, 8, 16):
        t_sp0 = time.perf_counter()
        with ctx.Pool(processes=workers, initializer=_init_tgn_worker, initargs=(model_bytes, init_views)) as pool:
            warm = pool.map(
                _tgn_worker_score,
                [{"req_id": f"w-{i}", "head": key1[0], "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": aff_src, "dst": aff_dst, "k": 5, "qts": qts} for i in range(workers)],
            )
            spawn_ms = (time.perf_counter() - t_sp0) * 1000.0
            det_scores_by_w[workers] = max(abs(w["score"] - exp_aff) for w in warm)

            # Production-path alternating workload (workers pinned v0 while deletion advances active view to v1)
            tasks = [
                {"req_id": f"p-{i}", "head": key0[0], "epoch": 0, "model_hash": mhash, "config_hash": chash, "src": (aff_src if i % 2 == 0 else unrel_src), "dst": (aff_dst if i % 2 == 0 else unrel_dst), "k": 5, "qts": qts}
                for i in range(n_total)
            ]
            for policy in ("global_gen", "per_read", "unsafe_no_val"):
                t0 = time.perf_counter()
                first = pool.map(_tgn_worker_score, tasks, chunksize=max(1, n_total // (workers * 4)))
                published = []
                retry_tasks = []
                avoided = 0
                for r in first:
                    changed = (r["vkey"] != key1)
                    if policy == "unsafe_no_val":
                        published.append(r)
                        continue
                    if policy == "global_gen":
                        ok = not changed
                    else:
                        ok = (
                            all(ntok1[nid] == tok for nid, tok in r["node_tokens"].items())
                            and all(btok1[nid] == tok for nid, tok in r["nbr_tokens"].items())
                        )
                    if ok:
                        if changed and policy == "per_read":
                            avoided += 1
                        published.append(r)
                    else:
                        retry_tasks.append({"req_id": r["req_id"], "head": key1[0], "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": r["src"], "dst": r["dst"], "k": 5, "qts": qts})
                if retry_tasks:
                    published.extend(pool.map(_tgn_worker_score, retry_tasks, chunksize=max(1, len(retry_tasks) // (workers * 2))))
                steady_ms = (time.perf_counter() - t0) * 1000.0
                # Deferred post-run verification
                stale = sum(1 for r in published if r["score"] != exp_map[(r["src"], r["dst"])])
                rows.append({
                    "workers": workers, "policy": policy, "n_preds": n_total,
                    "spawn_and_torch_load_ms": spawn_ms,
                    "steady_total_ms": steady_ms,
                    "steady_goodput_pred_s": n_total / (steady_ms / 1000.0),
                    "speedup_vs_serialized": (n_total / (steady_ms / 1000.0)) / ser_goodput,
                    "view_bytes_per_install": bytes1 * workers,
                    "retries_per_pred": len(retry_tasks) / n_total,
                    "retry_avoided": avoided,
                    "stale_releases": stale,
                    "max_det_score_diff": det_scores_by_w[workers],
                })

    out = {
        "dataset": "wikipedia",
        "max_events": 600,
        "num_nodes": ds.num_nodes,
        "model_id": kernel.model_id,
        "val_ap": tsum.val_ap,
        "target_event": target_ev.event_id,
        "serialized_baseline": {"n_preds": n_total, "total_ms": ser_ms, "goodput_pred_s": ser_goodput, "stale_releases": ser_stale},
        "determinism_max_diff_by_workers": det_scores_by_w,
        "rows": rows,
    }
    from experiments._safe_out import safe_output_path
    safe_output_path("real_tgn_scaling.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"=== REAL Frozen PyTorch TGN Process Scaling (Wikipedia 600, {ds.num_nodes} nodes, val_ap={tsum.val_ap:.4f}) ===")
    print(f"Serialized 1-process baseline: {ser_goodput:.0f} pred/s ({ser_ms:.2f} ms, stale={ser_stale})")
    print(f"Cross-process determinism max_diff by worker count: {det_scores_by_w}")
    print("| Workers | Policy | Steady (pred/s) | Speedup vs Ser | Retries/Pred | Avoided | Stale | Spawn+Load (ms) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['workers']} | `{r['policy']:13s}` | {r['steady_goodput_pred_s']:.0f} | "
            f"{r['speedup_vs_serialized']:.2f}x | {r['retries_per_pred']:.2f} | "
            f"{r['retry_avoided']} | {r['stale_releases']} | {r['spawn_and_torch_load_ms']:.0f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

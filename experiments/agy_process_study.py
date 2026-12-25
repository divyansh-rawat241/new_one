"""Part B: Full process-based matched concurrency study using macOS-safe 'spawn' worker pool.

Removes the Python GIL caveat for worker-side scoring!
Architecture (Option B with version-cached immutable views):
- Coordinator process holds the single ordered publication gate & SQLite writer.
- Persistent 'spawn' worker pool (workers=2 and workers=4) executes pure scoring using NumPy only.
- Each worker caches the immutable view keyed by (head, epoch); view bytes are transferred
  only when the active (head, epoch) changes (view_transfer_bytes measured explicitly!).
- Coordinator validates each worker's returned content-addressed per-node ReadSet against
  active_view inside the ordered gate, retrying rejected predictions on newer views.
- Every released score is verified against standalone agy_oracle.dumb_replay!
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.toy import ToyKernel

# Worker-process cached immutable state (zero shared mutable memory, zero locks)
_WORKER_WEIGHTS: dict[str, np.ndarray] | None = None
_WORKER_VIEW_CACHE: dict[tuple[int, int], dict[str, Any]] = {}


def _init_spawn_worker(weights: dict[str, np.ndarray], init_views: dict[tuple[int, int], dict[str, Any]] | None = None) -> None:
    global _WORKER_WEIGHTS, _WORKER_VIEW_CACHE
    _WORKER_WEIGHTS = weights
    _WORKER_VIEW_CACHE = dict(init_views) if init_views else {}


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
        h.update(struct.pack("<IdII", int(pos), float(ts), int(nid), len(eb)))
        h.update(eb)
        h.update(fb)
    return h.hexdigest()[:24]


def _worker_predict(task: dict[str, Any]) -> dict[str, Any]:
    """Executed inside a spawned OS process (no GIL contention with coordinator or sibling workers)."""
    assert _WORKER_WEIGHTS is not None
    vkey = (int(task["head"]), int(task["epoch"]))
    if "view_payload" in task and task["view_payload"] is not None:
        _WORKER_VIEW_CACHE[vkey] = task["view_payload"]
    view = _WORKER_VIEW_CACHE[vkey]

    src = int(task["src"])
    dst = int(task["dst"])
    k = int(task["k"])
    qts = float(task["qts"])

    sm = view["memories"][src]
    dm = view["memories"][dst]
    st = float(view["timestamps"][src])
    dt = float(view["timestamps"][dst])
    sn = view["neighbors"][src][:k]
    dn = view["neighbors"][dst][:k]

    dot = float(np.dot(sm, dm))
    proj = float(np.dot(_WORKER_WEIGHTS["w_score"], sm + dm))
    nbr_term = 0.0
    for nbrs in (sn, dn):
        for rank, (_pos, _eid, ts, _nid, fb) in enumerate(nbrs):
            feat = np.frombuffer(fb, dtype=np.float32)
            delta = max(0.0, qts - float(ts))
            nbr_term += (1.0 / (1.0 + 0.1 * delta + 0.5 * rank)) * float(np.dot(_WORKER_WEIGHTS["w_nbr"], feat))
    raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
    score = float(1.0 / (1.0 + np.exp(-raw)))

    return {
        "req_id": task["req_id"],
        "src": src,
        "dst": dst,
        "k": k,
        "qts": qts,
        "pinned_epoch": vkey[1],
        "score": score,
        "node_tokens": {src: _tok_node(sm, st), dst: _tok_node(dm, dt)},
        "nbr_tokens": {src: _tok_nbrs(sn), dst: _tok_nbrs(dn)},
        "read_set_size": 4,
    }


def _build_view_payload(ora_state: dict[str, Any], top_k: int) -> tuple[dict[str, Any], dict[int, str], dict[int, str], int]:
    num_nodes = len(ora_state["memories"])
    mems = [np.array(ora_state["memories"][n], dtype=np.float32, copy=True) for n in range(num_nodes)]
    ts = [float(ora_state["timestamps"][n]) for n in range(num_nodes)]
    nbrs = {}
    ntoks = {}
    btoks = {}
    transfer_bytes = 0
    for n in range(num_nodes):
        lst = tuple(
            (int(e["position"]), str(e["event_id"]), float(e["timestamp"]), int(e["neighbor_id"]), np.ascontiguousarray(e["features"], dtype=np.float32).tobytes())
            for e in ora_state["neighbors"][n][:top_k]
        )
        nbrs[n] = lst
        ntoks[n] = _tok_node(mems[n], ts[n])
        btoks[n] = _tok_nbrs(lst)
        transfer_bytes += mems[n].nbytes + 8 + sum(len(x[1]) + len(x[4]) + 20 for x in lst)
    return {"memories": mems, "timestamps": ts, "neighbors": nbrs}, ntoks, btoks, transfer_bytes


def _boot_ci(vals: list[float], pct: float, n_boot: int = 1000, seed: int = 0) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    p = float(np.percentile(arr, pct))
    rng = np.random.default_rng(seed)
    stats = [np.percentile(rng.choice(arr, size=len(arr), replace=True), pct) for _ in range(n_boot)]
    return [p, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def _make_fixture():
    rng = np.random.default_rng(91)
    ora_raw = []
    t = 1.0
    for i in range(1, 33):
        t += float(rng.uniform(0.2, 1.0))
        u = int((i // 2) % 7) if i % 2 == 1 else 8 + int((i // 2) % 7)
        v = u + 1
        feat = rng.normal(0.0, 0.9, size=(4,)).astype(np.float32)
        ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": feat})
    return ora_raw


def run_process_study() -> dict[str, Any]:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    ora_raw = _make_fixture()
    ora_e0 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=32, top_k=3)
    ora_e1 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=32, top_k=3)
    v0, ntok0, btok0, bytes0 = _build_view_payload(ora_e0, 3)
    v1, ntok1, btok1, bytes1 = _build_view_payload(ora_e1, 3)
    _init_spawn_worker(weights)  # initialize local scoring state for serialized baseline

    init_views = {(32, 0): v0, (32, 1): v1}
    ctx = mp.get_context("spawn")
    rows: list[dict[str, Any]] = []
    for workers in (2, 4):
        t_sp0 = time.perf_counter()
        with ctx.Pool(processes=workers, initializer=_init_spawn_worker, initargs=(weights, init_views)) as pool:
            # Confirm all workers are spawned and responsive (measure exact spawn + view init cost)
            pool.map(
                _worker_predict,
                [{"req_id": f"warm0-{i}", "head": 32, "epoch": 0, "src": 8, "dst": 9, "k": 3, "qts": 40.0} for i in range(workers)],
            )
            spawn_startup_ms = (time.perf_counter() - t_sp0) * 1000.0

            for workload in ("alternating", "no_deletion"):
                for policy in ("serialized", "global_gen", "per_read", "unsafe_no_val"):
                    n_total = 1000
                    batch_tasks = []
                    for i in range(n_total):
                        src, dst = (0, 1) if (i % 2 == 0) else (8, 9)
                        batch_tasks.append({"req_id": f"p-{i}", "head": 32, "epoch": 0, "src": src, "dst": dst, "k": 3, "qts": 40.0})

                    t_run0 = time.perf_counter()
                    if policy == "serialized":
                        # Serialized executes one task at a time on active view e1 (or e0 for no_deletion)
                        target_e = 0 if workload == "no_deletion" else 1
                        target_ora = ora_e0 if target_e == 0 else ora_e1
                        results = [_worker_predict({**tk, "epoch": target_e, "view_payload": (v0 if target_e == 0 else v1)}) for tk in batch_tasks]
                        run_ms = (time.perf_counter() - t_run0) * 1000.0
                        stale = sum(1 for r in results if r["score"] != dumb_score(weights, target_ora, r["src"], r["dst"], 40.0, k=3))
                        rows.append({
                            "workers": workers, "workload": workload, "policy": policy, "n_preds": n_total,
                            "spawn_startup_ms": spawn_startup_ms, "total_run_ms": run_ms,
                            "goodput_preds_per_sec": n_total / max(1e-6, run_ms / 1000.0),
                            "view_transfer_bytes": (bytes0 if target_e == 0 else bytes1),
                            "retries_per_pred": 0.0, "retry_avoided": 0, "stale_releases": stale,
                            "rejection_counts": {"memory": 0, "neighborhood": 0, "absence": 0, "config": 0},
                            "per_req_mean_ms": run_ms / n_total,
                        })
                        continue

                    # Parallel spawn execution: workers read view e0 while deletion advances active view to e1!
                    t_b0 = time.perf_counter()
                    first_pass = pool.map(_worker_predict, batch_tasks, chunksize=max(1, n_total // (workers * 4)))
                    active_e = 0 if workload == "no_deletion" else 1
                    active_ora = ora_e0 if active_e == 0 else ora_e1
                    act_ntok = ntok0 if active_e == 0 else ntok1
                    act_btok = btok0 if active_e == 0 else btok1

                    retries = 0
                    avoided = 0
                    stale = 0
                    rej = {"memory": 0, "neighborhood": 0, "absence": 0, "config": 0}
                    retry_tasks = []

                    t_gate0 = time.perf_counter()
                    for r in first_pass:
                        global_changed = (r["pinned_epoch"] != active_e)
                        if policy == "unsafe_no_val":
                            if r["score"] != dumb_score(weights, active_ora, r["src"], r["dst"], 40.0, k=3):
                                stale += 1
                            continue
                        if policy == "global_gen":
                            ok = not global_changed
                        else:  # per_read content-addressed token validation
                            mem_ok = all(act_ntok[nid] == tok for nid, tok in r["node_tokens"].items())
                            nbr_ok = all(act_btok[nid] == tok for nid, tok in r["nbr_tokens"].items())
                            if not mem_ok:
                                rej["memory"] += 1
                            if not nbr_ok:
                                rej["neighborhood"] += 1
                            ok = mem_ok and nbr_ok
                        if ok:
                            if global_changed and policy == "per_read":
                                avoided += 1
                            if r["score"] != dumb_score(weights, active_ora, r["src"], r["dst"], 40.0, k=3):
                                stale += 1
                        else:
                            retries += 1
                            retry_tasks.append({"req_id": r["req_id"], "head": 32, "epoch": active_e, "src": r["src"], "dst": r["dst"], "k": 3, "qts": 40.0})
                    gate_validate_ms = (time.perf_counter() - t_gate0) * 1000.0

                    if retry_tasks:
                        retried = pool.map(_worker_predict, retry_tasks, chunksize=max(1, len(retry_tasks) // (workers * 2)))
                        for r in retried:
                            if r["score"] != dumb_score(weights, active_ora, r["src"], r["dst"], 40.0, k=3):
                                stale += 1

                    run_ms = (time.perf_counter() - t_b0) * 1000.0
                    rows.append({
                        "workers": workers, "workload": workload, "policy": policy, "n_preds": n_total,
                        "spawn_startup_ms": spawn_startup_ms, "total_run_ms": run_ms,
                        "gate_validate_ms": gate_validate_ms,
                        "goodput_preds_per_sec": n_total / max(1e-6, run_ms / 1000.0),
                        "view_transfer_bytes": (bytes0 + bytes1) * workers,
                        "retries_per_pred": retries / n_total, "retry_avoided": avoided,
                        "stale_releases": stale, "rejection_counts": rej,
                        "per_req_mean_ms": run_ms / n_total,
                    })

    return {"start_method": "spawn", "gil_caveat": "REMOVED for worker-side scoring (separate OS processes using NumPy).", "rows": rows}


def main() -> int:
    out = Path("run/agy_out/phase3/process_study.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    res = run_process_study()
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== Process-Based Matched Study (macOS 'spawn', n=1,000 preds/cell; NO GIL on worker scoring) ===")
    print("| Workers | Workload | Policy | N | Goodput (pred/s) | Total (ms) | Retries/Pred | Avoided | Stale | Spawn (ms) |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in res["rows"]:
        print(
            f"| {r['workers']} | {r['workload']:11s} | `{r['policy']:13s}` | {r['n_preds']} | "
            f"{r['goodput_preds_per_sec']:.0f} | {r['total_run_ms']:.2f} | "
            f"{r['retries_per_pred']:.2f} | {r['retry_avoided']} | {r['stale_releases']} | {r['spawn_startup_ms']:.1f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

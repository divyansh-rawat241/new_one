"""Part B: Hardened process-based worker scaling (1/2/4/8), full cache key
(head, epoch, model_hash, config_hash), cross-process read-only immutability,
view transfer byte accounting, and coordinator cProfile bottleneck breakdown.
"""

from __future__ import annotations

import cProfile
import hashlib
import io
import json
import multiprocessing as mp
import pstats
import struct
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.toy import ToyKernel

# Bounded worker-side immutable view cache keyed by (head, epoch, model_hash, config_hash)
_W_WEIGHTS: dict[str, np.ndarray] | None = None
_W_CACHE: OrderedDict[tuple[int, int, str, str], dict[str, Any]] = OrderedDict()
_W_CACHE_CAP = 4


def _make_ro_view(payload: dict[str, Any]) -> dict[str, Any]:
    mems = []
    for arr in payload["memories"]:
        a = np.array(arr, dtype=np.float32, copy=True)
        a.setflags(write=False)
        mems.append(a)
    return {
        "memories": tuple(mems),
        "timestamps": tuple(float(t) for t in payload["timestamps"]),
        "neighbors": dict(payload["neighbors"]),
    }


def _init_worker(weights: dict[str, np.ndarray], init_views: dict[tuple[int, int, str, str], dict[str, Any]]) -> None:
    global _W_WEIGHTS, _W_CACHE
    _W_WEIGHTS = weights
    _W_CACHE = OrderedDict()
    for k, v in init_views.items():
        _W_CACHE[k] = _make_ro_view(v)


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


def _worker_fn(task: dict[str, Any]) -> dict[str, Any]:
    assert _W_WEIGHTS is not None
    vkey = (int(task["head"]), int(task["epoch"]), str(task["model_hash"]), str(task["config_hash"]))
    if task.get("view_payload") is not None:
        _W_CACHE[vkey] = _make_ro_view(task["view_payload"])
        _W_CACHE.move_to_end(vkey)
        while len(_W_CACHE) > _W_CACHE_CAP:
            _W_CACHE.popitem(last=False)
    view = _W_CACHE[vkey]
    _W_CACHE.move_to_end(vkey)

    src, dst, k, qts = int(task["src"]), int(task["dst"]), int(task["k"]), float(task["qts"])
    sm, dm = view["memories"][src], view["memories"][dst]
    st, dt = view["timestamps"][src], view["timestamps"][dst]
    sn, dn = view["neighbors"][src][:k], view["neighbors"][dst][:k]

    dot = float(np.dot(sm, dm))
    proj = float(np.dot(_W_WEIGHTS["w_score"], sm + dm))
    nbr_term = 0.0
    for nbrs in (sn, dn):
        for rank, (_pos, _eid, ts, _nid, fb) in enumerate(nbrs):
            feat = np.frombuffer(fb, dtype=np.float32)
            delta = max(0.0, qts - float(ts))
            nbr_term += (1.0 / (1.0 + 0.1 * delta + 0.5 * rank)) * float(np.dot(_W_WEIGHTS["w_nbr"], feat))
    raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
    score = float(1.0 / (1.0 + np.exp(-raw)))
    return {
        "req_id": task["req_id"], "src": src, "dst": dst, "k": k, "qts": qts,
        "vkey": vkey, "score": score,
        "node_tokens": {src: _tok_node(sm, st), dst: _tok_node(dm, dt)},
        "nbr_tokens": {src: _tok_nbrs(sn), dst: _tok_nbrs(dn)},
    }


def _build_payload(ora: dict[str, Any], top_k: int) -> tuple[dict[str, Any], dict[int, str], dict[int, str], int]:
    n_nodes = len(ora["memories"])
    mems = [np.array(ora["memories"][n], dtype=np.float32, copy=True) for n in range(n_nodes)]
    ts = [float(ora["timestamps"][n]) for n in range(n_nodes)]
    nbrs, ntok, btok, nbytes = {}, {}, {}, 0
    for n in range(n_nodes):
        lst = tuple(
            (int(e["position"]), str(e["event_id"]), float(e["timestamp"]), int(e["neighbor_id"]), np.ascontiguousarray(e["features"], dtype=np.float32).tobytes())
            for e in ora["neighbors"][n][:top_k]
        )
        nbrs[n] = lst
        ntok[n] = _tok_node(mems[n], ts[n])
        btok[n] = _tok_nbrs(lst)
        nbytes += mems[n].nbytes + 8 + sum(len(x[1]) + len(x[4]) + 20 for x in lst)
    return {"memories": mems, "timestamps": ts, "neighbors": nbrs}, ntok, btok, nbytes


def main() -> int:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    rng = np.random.default_rng(91)
    ora_raw = []
    t = 1.0
    for i in range(1, 33):
        t += float(rng.uniform(0.2, 1.0))
        u = int((i // 2) % 7) if i % 2 == 1 else 8 + int((i // 2) % 7)
        v = u + 1
        ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": rng.normal(0.0, 0.9, size=(4,)).astype(np.float32)})

    ora0 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=32, top_k=3)
    ora1 = dumb_replay(weights=weights, num_nodes=16, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=32, top_k=3)
    v0, ntok0, btok0, bytes0 = _build_payload(ora0, 3)
    v1, ntok1, btok1, bytes1 = _build_payload(ora1, 3)
    mhash, chash = f"m-{kernel.model_id}", "cfg-v1"
    key0 = (32, 0, mhash, chash)
    key1 = (32, 1, mhash, chash)
    init_views = {key0: v0, key1: v1}

    ctx = mp.get_context("spawn")
    rows = []
    coord_profile_text = ""

    for workers in (1, 2, 4, 8):
        t_sp = time.perf_counter()
        with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(weights, init_views)) as pool:
            pool.map(_worker_fn, [{"req_id": f"w-{i}", "head": 32, "epoch": 0, "model_hash": mhash, "config_hash": chash, "src": 8, "dst": 9, "k": 3, "qts": 40.0} for i in range(workers)])
            spawn_ms = (time.perf_counter() - t_sp) * 1000.0
            n_total = 2000
            tasks = [
                {"req_id": f"p-{i}", "head": 32, "epoch": 0, "model_hash": mhash, "config_hash": chash, "src": (0 if i % 2 == 0 else 8), "dst": (1 if i % 2 == 0 else 9), "k": 3, "qts": 40.0}
                for i in range(n_total)
            ]

            for policy in ("global_gen", "per_read"):
                prof = cProfile.Profile() if (workers == 4 and policy == "per_read") else None
                t0 = time.perf_counter()
                if prof:
                    prof.enable()
                first_pass = pool.map(_worker_fn, tasks, chunksize=max(1, n_total // (workers * 4)))
                retries = 0
                avoided = 0
                stale = 0
                retry_tasks = []
                t_val0 = time.perf_counter()
                for r in first_pass:
                    changed = (r["vkey"] != key1)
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
                        if r["score"] != dumb_score(weights, ora1, r["src"], r["dst"], 40.0, k=3):
                            stale += 1
                    else:
                        retries += 1
                        retry_tasks.append({"req_id": r["req_id"], "head": 32, "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": r["src"], "dst": r["dst"], "k": 3, "qts": 40.0})
                val_ms = (time.perf_counter() - t_val0) * 1000.0
                if retry_tasks:
                    retried = pool.map(_worker_fn, retry_tasks, chunksize=max(1, len(retry_tasks) // (workers * 2)))
                    for r in retried:
                        if r["score"] != dumb_score(weights, ora1, r["src"], r["dst"], 40.0, k=3):
                            stale += 1
                if prof:
                    prof.disable()
                    sio = io.StringIO()
                    pstats.Stats(prof, stream=sio).sort_stats("tottime").print_stats(10)
                    coord_profile_text = sio.getvalue()

                steady_ms = (time.perf_counter() - t0) * 1000.0
                cold_ms = steady_ms + spawn_ms
                rows.append({
                    "workers": workers,
                    "policy": policy,
                    "n_preds": n_total,
                    "spawn_ms": spawn_ms,
                    "steady_total_ms": steady_ms,
                    "cold_total_ms": cold_ms,
                    "coordinator_validate_ms": val_ms,
                    "steady_goodput_pred_s": n_total / max(1e-6, steady_ms / 1000.0),
                    "cold_goodput_pred_s": n_total / max(1e-6, cold_ms / 1000.0),
                    "view_bytes_per_install": bytes1 * workers,
                    "view_bytes_per_pred_cache_hit": 0,
                    "retries_per_pred": retries / n_total,
                    "retry_avoided": avoided,
                    "stale_releases": stale,
                    "estimated_pinned_ram_bytes": (bytes0 + bytes1) * workers,
                })

    out_dir = Path("run/agy_out/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "cache_key": "(head, epoch, model_hash, config_hash)",
        "cache_cap_per_worker": _W_CACHE_CAP,
        "rows": rows,
        "coordinator_cprofile_top10": coord_profile_text,
    }
    (out_dir / "process_scaling.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("=== Hardened Process Scaling Study (spawn, n=2,000 preds/cell, alternating) ===")
    print("| Workers | Policy | Steady (pred/s) | Cold (pred/s) | Val (ms) | Retries/Pred | Avoided | Stale | Spawn (ms) | View Install (B) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['workers']} | `{r['policy']:10s}` | {r['steady_goodput_pred_s']:.0f} | "
            f"{r['cold_goodput_pred_s']:.0f} | {r['coordinator_validate_ms']:.2f} | "
            f"{r['retries_per_pred']:.2f} | {r['retry_avoided']} | {r['stale_releases']} | "
            f"{r['spawn_ms']:.1f} | {r['view_bytes_per_install']} |"
        )
    print("\n=== Coordinator cProfile (4 workers, per_read) ===")
    print("\n".join(coord_profile_text.splitlines()[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

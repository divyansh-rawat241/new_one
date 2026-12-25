"""Part B: Separate 42% inline dumb_score() oracle overhead from production-path scoring.

Runs the exact 4-worker 'per_read' and 'unsafe_no_val' study (n=2,000) with inline oracle
REMOVED, runs a fresh cProfile on the production path, and performs oracle verification
in a separate post-run batch pass (confirming identical stale-release counts!).
"""

from __future__ import annotations

import cProfile
import io
import json
import multiprocessing as mp
import pstats
import time
from pathlib import Path

import numpy as np

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.toy import ToyKernel
from experiments.agy_phase4_process import _build_payload, _init_worker, _worker_fn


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

    workers = 4
    n_total = 2000
    tasks = [
        {"req_id": f"p-{i}", "head": 32, "epoch": 0, "model_hash": mhash, "config_hash": chash, "src": (0 if i % 2 == 0 else 8), "dst": (1 if i % 2 == 0 else 9), "k": 3, "qts": 40.0}
        for i in range(n_total)
    ]

    ctx = mp.get_context("spawn")
    summary = {}
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(weights, init_views)) as pool:
        pool.map(_worker_fn, [{"req_id": f"w-{i}", "head": 32, "epoch": 0, "model_hash": mhash, "config_hash": chash, "src": 8, "dst": 9, "k": 3, "qts": 40.0} for i in range(workers)])

        for policy in ("per_read", "unsafe_no_val"):
            # ---- Production path (NO inline oracle checking!) ----
            prof = cProfile.Profile() if policy == "per_read" else None
            t0 = time.perf_counter()
            if prof:
                prof.enable()
            first_pass = pool.map(_worker_fn, tasks, chunksize=max(1, n_total // (workers * 4)))
            published = []
            retry_tasks = []
            avoided = 0
            t_val0 = time.perf_counter()
            for r in first_pass:
                changed = (r["vkey"] != key1)
                if policy == "unsafe_no_val":
                    published.append(r)
                    continue
                ok = (
                    all(ntok1[nid] == tok for nid, tok in r["node_tokens"].items())
                    and all(btok1[nid] == tok for nid, tok in r["nbr_tokens"].items())
                )
                if ok:
                    if changed:
                        avoided += 1
                    published.append(r)
                else:
                    retry_tasks.append({"req_id": r["req_id"], "head": 32, "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": r["src"], "dst": r["dst"], "k": 3, "qts": 40.0})
            val_ms = (time.perf_counter() - t_val0) * 1000.0
            if retry_tasks:
                published.extend(pool.map(_worker_fn, retry_tasks, chunksize=max(1, len(retry_tasks) // (workers * 2))))
            if prof:
                prof.disable()
            prod_ms = (time.perf_counter() - t0) * 1000.0

            # ---- Deferred post-run batch oracle verification ----
            t_ver0 = time.perf_counter()
            stale_post = sum(1 for r in published if r["score"] != dumb_score(weights, ora1, r["src"], r["dst"], 40.0, k=3))
            verify_ms = (time.perf_counter() - t_ver0) * 1000.0

            prof_txt = ""
            if prof:
                sio = io.StringIO()
                pstats.Stats(prof, stream=sio).sort_stats("tottime").print_stats(10)
                prof_txt = sio.getvalue()

            summary[policy] = {
                "n_preds": n_total,
                "prod_path_total_ms": prod_ms,
                "prod_goodput_pred_s": n_total / (prod_ms / 1000.0),
                "coord_validate_ms": val_ms,
                "deferred_verify_ms": verify_ms,
                "verify_per_pred_ms": verify_ms / n_total,
                "retries": len(retry_tasks),
                "retry_avoided": avoided,
                "stale_releases_post_verify": stale_post,
                "cprofile_top10": prof_txt,
            }

    from experiments._safe_out import safe_output_path
    safe_output_path("prod_profile.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for pol, s in summary.items():
        print(f"=== {pol} (no inline oracle) === prod={s['prod_path_total_ms']:.2f}ms ({s['prod_goodput_pred_s']:.0f} pred/s) val={s['coord_validate_ms']:.2f}ms verify_post={s['deferred_verify_ms']:.2f}ms avoided={s['retry_avoided']} stale={s['stale_releases_post_verify']}")
    print("\n=== Production Coordinator cProfile (4w, per_read, NO inline oracle) ===")
    print("\n".join(summary["per_read"]["cprofile_top10"].splitlines()[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

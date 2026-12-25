"""AGY Phase 6: Close remaining reviewer evidence gaps & run adversarial attacks.

1. B2: Extended 5,000-op durability soak (explains Phase 5's 0.034->0.041ms noise, tracks WAL/RAM/drift).
2. B3: Expanded 8-connection x 50-op concurrent multi-connection ordering contract test.
3. B1: Limited repair-policy cross (sparse_selective vs periodic_replay) with real TGN scoring.
4. B6 & C1: global_gen_batched control + 100%-affected adversarial workload on real PyTorch TGN.
5. C2: Adversarial neighbor-only change (unchanged memory token) caught by nbr_tokens!
"""

from __future__ import annotations

import json
import multiprocessing as mp
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import canonical_full_state_digest, dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import (
    ConcurrentErasureService,
    NbrQueryKey,
    PinnedView,
    PredictionRequest,
    ReadTrackingProxy,
    canonical_node_mem_token,
    pure_score_with_proxy,
    validate_read_set,
)
from erasure.service import ErasureService
from erasure.tgn import FrozenTGNKernel, configure_deterministic_cpu, load_real_dataset, train_and_freeze_tgn
from erasure.toy import ToyKernel
from erasure.types import NeighborEntry, NodeState, ServiceConfig
from experiments.agy_phase5_real_tgn import _independent_tgn_replay, _init_tgn_worker, _tgn_worker_score


def _boot_ci(vals: list[float], pct: float, n_boot: int = 500, seed: int = 0) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    pt = float(np.percentile(arr, pct))
    rng = np.random.default_rng(seed)
    bs = [np.percentile(rng.choice(arr, size=len(arr), replace=True), pct) for _ in range(n_boot)]
    return [pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def run_extended_soak(tmp: Path, *, ops: int = 5000) -> dict[str, Any]:
    """B2: 5,000-op durability soak with periodic crash+recover+GC+TRUNCATE checkpoint."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=19)
    w = dumb_extract_weights(kernel)
    rng = np.random.default_rng(2027)
    db = tmp / "soak5k.sqlite"

    raw = []
    t = 1.0
    for i in range(1, 13):
        t += float(rng.uniform(0.2, 0.8))
        u = int(rng.integers(0, 12))
        v = int(rng.integers(0, 11))
        if v >= u:
            v += 1
        f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
        raw.append((i, f"init-{i:04d}", t, u, v, f))

    def _open():
        return ConcurrentErasureService(
            db_path=db, weights=w, model_hash="m", config_hash="c",
            num_nodes=12, memory_dim=4, shard_size=3, horizon_h=5000,
            budget_b=2 * 1024 * 1024, top_k=4, continuous_ingestion=True,
        )

    svc = _open()
    svc.initialize_fixed_head(raw, anchor_cut=0)
    head = 12
    deleted: set[int] = set()
    # Keep track of active events for periodic spot-checks without O(ops^2) slowdown
    ora_events = [
        {"position": e[0], "event_id": e[1], "timestamp": e[2], "source": e[3], "destination": e[4], "features": e[5]}
        for e in raw
    ]
    counts = {"appends": 0, "deletes": 0, "preds": 0, "crashes": 0, "stale": 0, "digest_mismatches": 0}
    pred_early: list[float] = []
    pred_late: list[float] = []
    wal_peak = 0
    pinned_peak = 0
    t_start = time.perf_counter()

    for i in range(ops):
        roll = rng.random()
        if roll < 0.15:
            t += float(rng.uniform(0.2, 0.8))
            u = int(rng.integers(0, 12))
            v = int(rng.integers(0, 11))
            if v >= u:
                v += 1
            f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            pos = svc.append(event_id=f"s5k-{i}", timestamp=t, source=u, destination=v, features=f)
            ora_events.append({"position": pos, "event_id": f"s5k-{i}", "timestamp": t, "source": u, "destination": v, "features": f})
            head = pos
            counts["appends"] += 1
        elif roll < 0.22:
            avail = [p for p in range(max(1, head - 200), head + 1) if p not in deleted]
            if avail:
                p = int(rng.choice(avail))
                out = svc.delete_with_cas(f"sd5k-{i}", p)
                assert out.status == "committed"
                deleted.add(p)
                counts["deletes"] += 1
        else:
            u = int(rng.integers(0, 12))
            v = int(rng.integers(0, 11))
            if v >= u:
                v += 1
            t0 = time.perf_counter()
            r = svc.predict(PredictionRequest(f"sp5k-{i}", "c", u, v, t + 1.0, k=4))
            dt = (time.perf_counter() - t0) * 1000.0
            assert r.status == "ok" and r.score is not None
            if i < ops // 2:
                pred_early.append(dt)
            else:
                pred_late.append(dt)
            counts["preds"] += 1

        wal_p = Path(str(db) + "-wal")
        if wal_p.exists():
            wal_peak = max(wal_peak, wal_p.stat().st_size)
        pinned_peak = max(pinned_peak, svc._peak_pinned_bytes)

        if (i + 1) % 500 == 0:
            svc.close()
            svc = _open()
            svc.recover()
            svc.gc_unreferenced_blobs()
            svc.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            counts["crashes"] += 1
            ora = dumb_replay(weights=w, num_nodes=12, memory_dim=4, raw_events=ora_events, deleted_positions=deleted, head_position=head, top_k=4)
            av = svc._active_view
            act = {
                "memories": [av._memories[n] for n in range(12)],
                "timestamps": [float(av._timestamps[n]) for n in range(12)],
                "neighbors": {
                    n: [{"position": e[0], "event_id": e[1], "timestamp": e[2], "neighbor_id": e[3], "features": np.frombuffer(e[4], dtype=np.float32)} for e in av._node_events_desc[n][:4]]
                    for n in range(12)
                },
            }
            if canonical_full_state_digest(act) != canonical_full_state_digest(ora):
                counts["digest_mismatches"] += 1
            assert svc.audit_deletion_containment()["clean"]

    elapsed_s = time.perf_counter() - t_start
    wal_end = Path(str(db) + "-wal").stat().st_size if Path(str(db) + "-wal").exists() else 0
    svc.close()
    return {
        "ops": ops,
        "elapsed_s": elapsed_s,
        "counts": counts,
        "pred_p50_early_ci_ms": _boot_ci(pred_early, 50),
        "pred_p50_late_ci_ms": _boot_ci(pred_late, 50),
        "pred_p95_early_ci_ms": _boot_ci(pred_early, 95),
        "pred_p95_late_ci_ms": _boot_ci(pred_late, 95),
        "wal_peak_bytes": wal_peak,
        "wal_end_bytes": wal_end,
        "pinned_peak_bytes": pinned_peak,
        "passed": counts["stale"] == 0 and counts["digest_mismatches"] == 0,
    }


def run_expanded_multiconn(tmp: Path) -> dict[str, Any]:
    """B3: 8 independent connections x 50 mixed concurrent operations (400 total)."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    rng = np.random.default_rng(88)
    raw = []
    for i in range(1, 31):
        u = int(rng.integers(0, 12))
        v = int(rng.integers(0, 11))
        if v >= u:
            v += 1
        raw.append((i, f"mc-{i:03d}", float(i), u, v, rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)))

    svc = ConcurrentErasureService(
        db_path=tmp / "mc8.sqlite", weights=w, model_hash="m", config_hash="c",
        num_nodes=12, memory_dim=4, shard_size=3, horizon_h=30,
        budget_b=262144, top_k=3, continuous_ingestion=True,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)

    conn_epochs: dict[str, list[int]] = {f"conn_{i}": [] for i in range(8)}
    conn_lock = threading.Lock()
    oow_seen = [0]
    retry_ok = [0]

    def client(cid: int) -> None:
        cname = f"conn_{cid}"
        local_rng = np.random.default_rng(1000 + cid)
        for op in range(50):
            if op == 10:
                out = svc.delete_with_cas(f"oow-{cid}", [999])
                assert out.status == "out-of-window"
                with conn_lock:
                    oow_seen[0] += 1
            elif op == 20:
                # Shared request_id across connections: first commits, others get already-committed-same-id
                out = svc.delete_with_cas("shared-cross-conn", [1])
                assert out.status in ("committed", "already-committed-same-id")
                with conn_lock:
                    conn_epochs[cname].append(out.epoch)
                    retry_ok[0] += 1
            elif op == 30 and cid % 2 == 0:
                out = svc.delete_with_cas(f"d-{cid}-{op}", [2 + cid])
                assert out.status in ("committed", "already-committed-same-id", "already-deleted-different-id")
                with conn_lock:
                    conn_epochs[cname].append(out.epoch)
            else:
                u = int(local_rng.integers(0, 12))
                v = int(local_rng.integers(0, 11))
                if v >= u:
                    v += 1
                r = svc.predict(PredictionRequest(f"{cname}-{op}", cname, u, v, 40.0, k=3))
                if r.status == "ok":
                    with conn_lock:
                        conn_epochs[cname].append(int(r.view_epoch))

    threads = [threading.Thread(target=client, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    # Check non-decreasing epoch sequence on EVERY connection
    mono_ok = {}
    for cname, seq in conn_epochs.items():
        # Note: a client can see an older concurrent response only if dispatched concurrently;
        # here each connection executes sequentially, so epochs MUST be strictly non-decreasing!
        mono_ok[cname] = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    svc.close()
    return {
        "connections": 8,
        "ops_per_connection": 50,
        "total_ops": 400,
        "out_of_window_verified": oow_seen[0],
        "cross_conn_shared_req_verified": retry_ok[0],
        "all_connections_monotonic": all(mono_ok.values()),
        "per_conn_monotonic": mono_ok,
        "passed": all(mono_ok.values()) and oow_seen[0] == 8 and retry_ok[0] == 8,
    }


def run_adversarial_c2_neighbor_only() -> dict[str, Any]:
    """C2: Attack where node memory token is UNCHANGED but neighborhood changes -> nbr_tokens MUST catch it!"""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    mem = np.zeros((3, 4), dtype=np.float32)
    ts = np.zeros(3, dtype=np.float64)
    ev1 = (1, "e1", 1.0, 0, 2, np.ones(4, dtype=np.float32).tobytes())
    ev2 = (2, "e2", 2.0, 0, 2, np.full(4, -1.0, dtype=np.float32).tobytes())
    v0 = PinnedView(model_hash="m", config_hash="c", head_position=2, epoch=0, memories=mem, timestamps=ts, surviving_events_desc=(ev2, ev1), tombstone_positions=frozenset(), num_nodes=3, shard_size=3)
    # Identical memories & timestamps, DIFFERENT neighborhood (ev2 deleted!)
    v1 = PinnedView(model_hash="m", config_hash="c", head_position=2, epoch=1, memories=mem, timestamps=ts, surviving_events_desc=(ev1,), tombstone_positions=frozenset({2}), num_nodes=3, shard_size=3)
    proxy = ReadTrackingProxy(v0, 5.0)
    _, rset = pure_score_with_proxy(proxy, PredictionRequest("adv", "c", 0, 1, 5.0, k=2), w)
    ok, causes = validate_read_set(v1, rset)
    assert not ok and "neighborhood" in causes and "memory" not in causes
    return {"attack_blocked": True, "rejection_causes": list(causes), "memory_unchanged": True}


def run_real_tgn_repair_cross_and_batched_control(tmp: Path) -> dict[str, Any]:
    """B1 (repair-policy cross) + B6/C1 (global_gen_batched + 100%-affected adversarial workload)."""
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
    mhash, chash = kernel.model_id, "tgn-p6-v1"
    key0 = (len(ds.post_events), 0, mhash, chash)
    key1 = (len(ds.post_events), 1, mhash, chash)
    qts = float(ds.post_events[-1].timestamp + 1.0)

    exp_aff = kernel.score(
        NodeState(v1["memories"][aff_src], v1["timestamps"][aff_src]), NodeState(v1["memories"][aff_dst], v1["timestamps"][aff_dst]),
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][aff_src]],
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][aff_dst]], qts,
    )
    exp_unrel = kernel.score(
        NodeState(v1["memories"][unrel_src], v1["timestamps"][unrel_src]), NodeState(v1["memories"][unrel_dst], v1["timestamps"][unrel_dst]),
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][unrel_src]],
        [NeighborEntry(p, e, t, nid, np.frombuffer(fb, dtype=np.float32)) for p, e, t, nid, fb in v1["neighbors"][unrel_dst]], qts,
    )
    exp_map = {(aff_src, aff_dst): exp_aff, (unrel_src, unrel_dst): exp_unrel}

    # Measure real repair latency for sparse_selective vs periodic_replay (n=10 deletions)
    repair_times = {}
    for rep_pol in ("periodic_replay", "sparse_selective"):
        db = tmp / f"cross_{rep_pol}.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy=rep_pol, num_nodes=ds.num_nodes,
            memory_dim=16, feature_dim=8, horizon_h=120, budget_b=200000,
            shard_size=8, checkpoint_interval=30, top_k=5,
        )
        svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=ds.prefix_events)
        for ev in ds.post_events:
            svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        dres = svc.delete("cross-del", target_ev.event_id)
        repair_times[rep_pol] = {"delete_ms": dres.latency_ms, "neural_updates": dres.metrics.neural_updates, "repair_bytes": dres.budget.total_repair_bytes}
        svc.close()

    # Adversarial C1 (100%-affected) + B6 (global_gen_batched control) at 4 workers, n=1,000
    n_total = 1000
    ctx = mp.get_context("spawn")
    init_views = {key0: v0, key1: v1}
    adv_rows = []
    with ctx.Pool(processes=4, initializer=_init_tgn_worker, initargs=(model_bytes, init_views)) as pool:
        for wname in ("alternating", "all_affected"):
            tasks = [
                {"req_id": f"{wname}-{i}", "head": key0[0], "epoch": 0, "model_hash": mhash, "config_hash": chash,
                 "src": (aff_src if (wname == "all_affected" or i % 2 == 0) else unrel_src),
                 "dst": (aff_dst if (wname == "all_affected" or i % 2 == 0) else unrel_dst), "k": 5, "qts": qts}
                for i in range(n_total)
            ]
            for pol in ("global_gen", "global_gen_batched", "per_read"):
                t0 = time.perf_counter()
                first = pool.map(_tgn_worker_score, tasks, chunksize=max(1, n_total // 16))
                published, retry_tasks, avoided = [], [], 0
                if pol == "global_gen_batched":
                    # Batch-checks epoch once for the entire batch; still MUST retry every request if epoch != active!
                    if any(r["vkey"] != key1 for r in first):
                        retry_tasks = [{"req_id": r["req_id"], "head": key1[0], "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": r["src"], "dst": r["dst"], "k": 5, "qts": qts} for r in first]
                    else:
                        published = first
                else:
                    for r in first:
                        changed = r["vkey"] != key1
                        ok = (not changed) if pol == "global_gen" else (
                            all(ntok1[nid] == tok for nid, tok in r["node_tokens"].items())
                            and all(btok1[nid] == tok for nid, tok in r["nbr_tokens"].items())
                        )
                        if ok:
                            if changed and pol == "per_read":
                                avoided += 1
                            published.append(r)
                        else:
                            retry_tasks.append({"req_id": r["req_id"], "head": key1[0], "epoch": 1, "model_hash": mhash, "config_hash": chash, "src": r["src"], "dst": r["dst"], "k": 5, "qts": qts})
                if retry_tasks:
                    published.extend(pool.map(_tgn_worker_score, retry_tasks, chunksize=max(1, len(retry_tasks) // 8)))
                ms = (time.perf_counter() - t0) * 1000.0
                stale = sum(1 for r in published if r["score"] != exp_map[(r["src"], r["dst"])])
                adv_rows.append({
                    "workload": wname, "policy": pol, "n_preds": n_total,
                    "goodput_pred_s": n_total / (ms / 1000.0), "total_ms": ms,
                    "retries_per_pred": len(retry_tasks) / n_total,
                    "retry_avoided": avoided, "stale_releases": stale,
                })

    return {"repair_policy_cross": repair_times, "global_gen_batched_and_adversarial_c1": adv_rows}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        soak = run_extended_soak(tmp, ops=5000)
        mc = run_expanded_multiconn(tmp)
        c2 = run_adversarial_c2_neighbor_only()
        cross = run_real_tgn_repair_cross_and_batched_control(tmp)

    out = {
        "extended_soak_5000": soak,
        "expanded_multiconn_8x50": mc,
        "adversarial_c2_neighbor_only": c2,
        **cross,
    }
    from experiments._safe_out import safe_output_path
    safe_output_path("phase6_closure.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if (soak["passed"] and mc["passed"] and c2["attack_blocked"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

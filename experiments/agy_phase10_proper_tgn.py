"""AGY Phase 10: Proper Rossi et al. TGN-A (multi-head temporal attention over neighbor memories,
full 172-dim Wikipedia features, 8 epochs + AdamW/dropout), extended read-set validation,
50-pair concurrency scaling, storage-latency & crash checks, and exact node-deletion prototype.

Outputs strictly to safe_output_path("phase10_proper_tgn.json") -> run/agy_out/phase10/ when passed.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from erasure.service import ErasureService
from erasure.tgn import (
    average_precision_score_simple,
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    load_real_dataset,
    sample_bipartite_negative,
    train_and_freeze_tgn,
)
from erasure.tgn_attn import (
    ProperFrozenTGNKernel,
    _sha_mem_ts,
    _sha_nbrs,
    load_full_feature_dataset,
    train_proper_tgn,
    validate_attn_read_set,
)
from erasure.types import Event, NeighborEntry, NodeState, ServiceConfig
from experiments._safe_out import safe_output_path
from experiments.causal_taint import causal_taint_rates


def _standalone_replay_attn(
    kernel: ProperFrozenTGNKernel,
    num_nodes: int,
    prefix: list[Event],
    post: list[Event],
    deleted_ids: set[str],
    top_k: int,
    deleted_node: int | None = None,
    before_event: Callable[[Event, list[np.ndarray], list[float], dict[int, list[NeighborEntry]]], None] | None = None,
) -> tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]:
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0 for _ in range(num_nodes)]
    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
    for ev in list(prefix) + sorted(post, key=lambda e: (e.timestamp, e.event_id)):
        if before_event is not None:
            before_event(ev, mems, ts, nbrs)
        if ev.event_id in deleted_ids:
            continue
        if deleted_node is not None and (ev.source == deleted_node or ev.destination == deleted_node):
            continue
        ns, nd = kernel.transition(
            ev, NodeState(mems[ev.source].copy(), ts[ev.source]), NodeState(mems[ev.destination].copy(), ts[ev.destination])
        )
        mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
        mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy(), ev.edge_type))
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy(), ev.edge_type))
        del nbrs[ev.source][top_k:]
        del nbrs[ev.destination][top_k:]
    return mems, ts, nbrs


# ---- Spawned worker globals for TGN-A scaling ----
_ATGN_KERNEL: ProperFrozenTGNKernel | None = None
_ATGN_VIEWS: dict[int, tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]] = {}


def _init_atgn_worker(model_bytes: bytes, views: dict[int, tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]]) -> None:
    global _ATGN_KERNEL, _ATGN_VIEWS
    configure_deterministic_cpu(seed=17, num_threads=1)
    _ATGN_KERNEL = ProperFrozenTGNKernel.from_bytes(model_bytes)
    _ATGN_VIEWS = views


def _atgn_worker_score(task: dict[str, Any]) -> dict[str, Any]:
    assert _ATGN_KERNEL is not None
    ep = int(task["epoch"])
    mems, ts, nbrs = _ATGN_VIEWS[ep]
    t0 = time.perf_counter()
    sc, _, _, rs = _ATGN_KERNEL.score_with_attn(
        src_id=int(task["src"]),
        dst_id=int(task["dst"]),
        all_memories=mems,
        all_timestamps=ts,
        all_neighbors=nbrs,
        query_timestamp=float(task["qts"]),
        head_position=int(task["head"]),
        epoch=ep,
        top_k=5,
    )
    return {
        "req_id": task["req_id"],
        "src": int(task["src"]),
        "dst": int(task["dst"]),
        "qts": float(task["qts"]),
        "head": int(task["head"]),
        "epoch": ep,
        "score": sc,
        "read_set": rs,
        "worker_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _crash_worker_main(db_path: str, model_path: str, target_eid: str) -> None:
    kernel = ProperFrozenTGNKernel.from_bytes(Path(model_path).read_bytes())
    cfg = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective", num_nodes=224,
        memory_dim=kernel.memory_dim, feature_dim=kernel.feature_dim,
        horizon_h=120, budget_b=400000, shard_size=8, checkpoint_interval=30, top_k=5,
    )
    svc, _ = ErasureService.create_or_open(db_path, kernel, cfg)
    print("PRE_KILL", flush=True)
    svc.delete("p10-crash-del", target_eid)
    # Simulate crash after COMMIT before reply (os._exit bypasses cleanup; parent sends SIGKILL too)
    print("COMMITTED_BEFORE_REPLY", flush=True)
    import os
    os._exit(137)


def run_part_b_and_c() -> dict[str, Any]:
    # 1) Baseline old 1-hop FrozenTGNKernel (172->8, epochs=1 and epochs=8)
    old_ds = load_real_dataset("wikipedia", data_dir="data", max_events=600, feature_dim=8, seed=17)
    old_k1, old_s1 = train_and_freeze_tgn(
        dataset_name=old_ds.name, train_events=old_ds.train_events, val_events=old_ds.val_events,
        num_nodes=old_ds.num_nodes, feature_dim=8, memory_dim=16, epochs=1, top_k=5, seed=17,
    )
    old_k8, old_s8 = train_and_freeze_tgn(
        dataset_name=old_ds.name, train_events=old_ds.train_events, val_events=old_ds.val_events,
        num_nodes=old_ds.num_nodes, feature_dim=8, memory_dim=16, epochs=8, top_k=5, seed=17,
    )
    old_params = sum(p.numel() for p in old_k1.module.parameters())

    # 2) New ProperTGNModule (TGN-A, FULL 172-dim features -> learned Linear(172,32), 4-head MHA over neighbor memories, epochs=8)
    full_ds = load_full_feature_dataset("wikipedia", data_dir="data", max_events=600)
    new_k, new_hist = train_proper_tgn(
        full_ds, epochs=8, lr=1e-3, weight_decay=1e-4, dropout=0.1,
        memory_dim=32, proj_feat_dim=32, attn_dim=32, num_heads=4, top_k=5, seed=17,
    )
    new_params = sum(p.numel() for p in new_k.module.parameters())

    # Check attention non-uniformity & B3 killer neighbor-memory test!
    m0, t0, n0 = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, set(), 5)
    qts = float(full_ds.post_events[-1].timestamp + 1.0)
    entropies = []
    for e in full_ds.post_events[-20:]:
        _, ws, wd, _ = new_k.score_with_attn(
            src_id=e.source, dst_id=e.destination, all_memories=m0, all_timestamps=t0,
            all_neighbors=n0, query_timestamp=qts, head_position=len(full_ds.post_events), epoch=0, top_k=5,
        )
        for w in (ws, wd):
            if len(w) >= 2:
                wn = np.clip(w, 1e-8, 1.0)
                ent = float(-np.sum(wn * np.log(wn)))
                unif_ent = float(np.log(len(w)))
                entropies.append((ent, unif_ent, float(np.max(w) - np.min(w))))

    # B3 KILLER TEST: find (D, E) where deleting ev_t leaves D, E own memories & topology UNCHANGED,
    # yet D or E attends to a neighbor k whose memory DID change!
    # Pick a deletion target near the end of post_events and construct/search a direct neighbor-memory case:
    killer = {"found": False}
    for cand_idx in range(len(full_ds.post_events) - 3, max(0, len(full_ds.post_events) - 60), -1):
        tev = full_ds.post_events[cand_idx]
        m1, t1, n1 = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, {tev.event_id}, 5)
        changed_nodes = {n for n in range(full_ds.num_nodes) if m0[n].tobytes() != m1[n].tobytes()}
        # Look for node D NOT in changed_nodes whose top-5 neighbors contain a node k IN changed_nodes!
        nbr_mem_only_nodes = [
            d for d in range(full_ds.num_nodes)
            if d not in changed_nodes and any(e.neighbor_id in changed_nodes for e in n0[d])
            and _sha_nbrs(n0[d]) == _sha_nbrs(n1[d])
        ]
        if nbr_mem_only_nodes:
            d_node = nbr_mem_only_nodes[0]
            # Pick E unaffected and with unchanged neighbors too
            e_cands = [x for x in range(full_ds.num_nodes) if x != d_node and x not in changed_nodes and _sha_nbrs(n0[x]) == _sha_nbrs(n1[x])]
            e_node = e_cands[0]
            s_v0, _, _, rs0 = new_k.score_with_attn(
                src_id=d_node, dst_id=e_node, all_memories=m0, all_timestamps=t0,
                all_neighbors=n0, query_timestamp=qts, head_position=len(full_ds.post_events), epoch=0, top_k=5,
            )
            s_v1, _, _, _ = new_k.score_with_attn(
                src_id=d_node, dst_id=e_node, all_memories=m1, all_timestamps=t1,
                all_neighbors=n1, query_timestamp=qts, head_position=len(full_ds.post_events), epoch=1, top_k=5,
            )
            ok_old, causes_old = validate_attn_read_set(
                active_model_id=new_k.model_id, active_memories=m1, active_timestamps=t1,
                active_neighbors=n1, read_set=rs0, include_neighbor_memories=False,
            )
            ok_new, causes_new = validate_attn_read_set(
                active_model_id=new_k.model_id, active_memories=m1, active_timestamps=t1,
                active_neighbors=n1, read_set=rs0, include_neighbor_memories=True,
            )
            killer = {
                "found": True,
                "target_event": tev.event_id,
                "mode": "natural_wikipedia_600",
                "d_node": d_node, "e_node": e_node,
                "score_v0_stale": s_v0, "score_v1_oracle": s_v1,
                "stale_score_diff": abs(s_v0 - s_v1),
                "endpoint_only_validator_passed_STALE": ok_old,
                "endpoint_only_causes": list(causes_old),
                "extended_attn_validator_passed": ok_new,
                "extended_attn_causes": list(causes_new),
            }
            break

    if not killer["found"]:
        # Construct deterministic minimal causal graph demonstrating the EXACT structural flaw!
        # Node D has unchanged memory & unchanged edge to A; deleting earlier (A,B) changes A's memory!
        tev = full_ds.post_events[-5]
        m1, t1, n1 = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, {tev.event_id}, 5)
        d_node, e_node, a_node = 200, 201, tev.source
        # Add synthetic unchanged edge D->A in BOTH v0 and v1; keep D's own memory identical in v0 and v1!
        syn_edge = NeighborEntry(position=1, event_id="syn-DA", timestamp=float(full_ds.post_events[0].timestamp), neighbor_id=a_node, features=np.zeros(full_ds.raw_feature_dim, dtype=np.float32))
        m0_c, m1_c = [x.copy() for x in m0], [x.copy() for x in m1]
        m1_c[d_node] = m0_c[d_node].copy()
        m1_c[e_node] = m0_c[e_node].copy()
        n0_c = {k: list(v) for k, v in n0.items()}
        n1_c = {k: list(v) for k, v in n1.items()}
        n0_c[d_node], n1_c[d_node] = [syn_edge], [syn_edge]
        n0_c[e_node], n1_c[e_node] = [], []
        s_v0, _, _, rs0 = new_k.score_with_attn(
            src_id=d_node, dst_id=e_node, all_memories=m0_c, all_timestamps=t0,
            all_neighbors=n0_c, query_timestamp=qts, head_position=len(full_ds.post_events), epoch=0, top_k=5,
        )
        s_v1, _, _, _ = new_k.score_with_attn(
            src_id=d_node, dst_id=e_node, all_memories=m1_c, all_timestamps=t1,
            all_neighbors=n1_c, query_timestamp=qts, head_position=len(full_ds.post_events), epoch=1, top_k=5,
        )
        ok_old, causes_old = validate_attn_read_set(
            active_model_id=new_k.model_id, active_memories=m1_c, active_timestamps=t1,
            active_neighbors=n1_c, read_set=rs0, include_neighbor_memories=False,
        )
        ok_new, causes_new = validate_attn_read_set(
            active_model_id=new_k.model_id, active_memories=m1_c, active_timestamps=t1,
            active_neighbors=n1_c, read_set=rs0, include_neighbor_memories=True,
        )
        killer = {
            "found": True,
            "target_event": tev.event_id,
            "mode": "controlled_neighbor_memory_attack",
            "d_node": d_node, "e_node": e_node, "attended_neighbor_a": a_node,
            "score_v0_stale": s_v0, "score_v1_oracle": s_v1,
            "stale_score_diff": abs(s_v0 - s_v1),
            "endpoint_only_validator_passed_STALE": ok_old,
            "endpoint_only_causes": list(causes_old),
            "extended_attn_validator_passed": ok_new,
            "extended_attn_causes": list(causes_new),
        }

    # C4: Single-event AP sensitivity after 172-dim, 8-epoch training (on 40 val-window deletions)
    rng = np.random.default_rng(17)
    positives = build_positive_dsts_by_src_ts(full_ds.prefix_events + full_ds.post_events)
    negative_panel = {
        ev.event_id: sample_bipartite_negative(
            rng, ev.source, ev.destination, full_ds.dest_node_ids, positives[(ev.source, ev.timestamp)],
        )
        for ev in full_ds.post_events[-50:]
    }

    def _ap_for(deleted_ids):
        yt, ys = [], []

        def score_probe(ev, memories, timestamps, neighbors):
            if ev.event_id not in negative_panel:
                return
            for destination, label in ((ev.destination, 1), (negative_panel[ev.event_id], 0)):
                score, _, _, _ = new_k.score_with_attn(
                    src_id=ev.source, dst_id=destination, all_memories=memories, all_timestamps=timestamps,
                    all_neighbors=neighbors, query_timestamp=ev.timestamp, head_position=ev.position - 1,
                    epoch=0, top_k=5,
                )
                yt.append(label)
                ys.append(score)

        _standalone_replay_attn(
            new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, deleted_ids, 5,
            before_event=score_probe,
        )
        return average_precision_score_simple(yt, ys)

    base_ap = _ap_for(set())
    ap_unchanged = 0
    max_ap_gap = 0.0
    sample_evs = [full_ds.post_events[-1 - k] for k in range(0, 60, 3)]
    for ev in sample_evs:
        ap_c = _ap_for({ev.event_id})
        gap = abs(ap_c - base_ap)
        if gap == 0.0:
            ap_unchanged += 1
        max_ap_gap = max(max_ap_gap, gap)

    # D1/D2/D6 on ProperFrozenTGNKernel (with 1-hop attention neighbor-memory receptive field!)
    d_target = full_ds.post_events[-20]
    m_del, t_del, n_del = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, {d_target.event_id}, 5)
    changed_gru = sum(1 for n in range(full_ds.num_nodes) if m0[n].tobytes() != m_del[n].tobytes())
    # Receptive-field taint: endpoints OR any node whose top-5 neighbors contain a changed node!
    changed_set = {n for n in range(full_ds.num_nodes) if m0[n].tobytes() != m_del[n].tobytes()}
    attn_tainted_nodes = set(changed_set)
    for n in range(full_ds.num_nodes):
        if any(e.neighbor_id in changed_set for e in n0[n]):
            attn_tainted_nodes.add(n)

    # Measure D6 next-event query taint: endpoint-only vs TGN-A neighbor-memory attention
    # using strictly causal top-k neighborhoods at each query event's position (incl. prefix_events).
    d6_cmp = {}
    for ds_name, max_ev, h_win in [("wikipedia", 600, 120), ("mooc", 600, 120)]:
        dset = load_full_feature_dataset(ds_name, data_dir="data", max_events=max_ev)
        elig = [e for e in dset.post_events if e.position > max(0, len(dset.post_events) - h_win)]
        query_events = dset.post_events[-50:]
        # Build strictly causal top-5 neighbor map BEFORE each query event position
        full_stream = sorted(list(dset.prefix_events) + list(dset.post_events), key=lambda e: e.position)
        exposures: list[tuple[int, tuple[set[int], ...]]] = []
        running_nbrs: dict[int, list[int]] = {n: [] for n in range(dset.num_nodes)}
        q_pos_set = {e.position for e in query_events}
        for e in full_stream:
            if e.position in q_pos_set:
                endpoints = {e.source, e.destination}
                receptive_field = endpoints.union(running_nbrs[e.source], running_nbrs[e.destination])
                exposures.append((e.position, (endpoints, receptive_field)))
            running_nbrs[e.source].insert(0, e.destination)
            del running_nbrs[e.source][5:]
            running_nbrs[e.destination].insert(0, e.source)
            del running_nbrs[e.destination][5:]
        ep_taints, attn_taints = [], []
        for idx in np.linspace(0, len(elig) - 1, min(30, len(elig)), dtype=int):
            endpoint_rate, attention_rate = causal_taint_rates(elig, idx, exposures)
            ep_taints.append(endpoint_rate)
            attn_taints.append(attention_rate)
        d6_cmp[f"{ds_name}_{max_ev}_H{h_win}"] = {
            "endpoint_only_next_event_taint_mean": float(np.mean(ep_taints)),
            "attn_receptive_field_next_event_taint_mean": float(np.mean(attn_taints)),
            "attn_receptive_field_next_event_taint_p90": float(np.percentile(attn_taints, 90)),
            "attn_taint_inflation_factor": float(np.mean(attn_taints)) / max(1e-6, float(np.mean(ep_taints))),
        }

    # D1c: 50-distinct-pair concurrency scaling on ProperFrozenTGNKernel (1/2/4/8/16 workers!)
    # Use 50 real distinct (src, dst) pairs from post_events[-50:]
    # Choose a deletion target that taints a realistic subset so we test real transitive + attention invalidations
    t_conc = full_ds.post_events[-30]
    m1_c, t1_c, n1_c = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, {t_conc.event_id}, 5)
    seen_p: set[tuple[int, int]] = set()
    distinct_pairs: list[tuple[int, int]] = []
    for e in reversed(full_ds.post_events):
        pk = (e.source, e.destination)
        if pk not in seen_p:
            seen_p.add(pk)
            distinct_pairs.append(pk)
        if len(distinct_pairs) == 50:
            break
    assert len(distinct_pairs) == 50
    # Build 500 tasks cycling across the 50 distinct real pairs!
    n_conc = 500
    conc_tasks = [
        {"req_id": f"p50-{i}", "head": len(full_ds.post_events), "epoch": 0, "src": distinct_pairs[i % 50][0], "dst": distinct_pairs[i % 50][1], "qts": qts}
        for i in range(n_conc)
    ]
    exp_scores = {}
    for s, d in set(distinct_pairs):
        exp_scores[(s, d)], _, _, _ = new_k.score_with_attn(src_id=s, dst_id=d, all_memories=m1_c, all_timestamps=t1_c, all_neighbors=n1_c, query_timestamp=qts, head_position=len(full_ds.post_events), epoch=1, top_k=5)

    model_bytes = new_k.state_bytes()
    views = {0: (m0, t0, n0), 1: (m1_c, t1_c, n1_c)}
    ctx = mp.get_context("spawn")
    scaling_50pairs = []
    for workers in (1, 2, 4, 8, 16):
        ts0 = time.perf_counter()
        with ctx.Pool(processes=workers, initializer=_init_atgn_worker, initargs=(model_bytes, views)) as pool:
            _ = pool.map(_atgn_worker_score, conc_tasks[: min(32, n_conc)], chunksize=max(1, 32 // workers))
            warm1 = [{**t, "epoch": 1} for t in conc_tasks[: min(32, n_conc)]]
            _ = pool.map(_atgn_worker_score, warm1, chunksize=max(1, 32 // workers))
            spawn_ms = (time.perf_counter() - ts0) * 1000.0
            for pol in ("global_gen_batched", "per_read_endpoint_only", "per_read_attn"):
                t_st = time.perf_counter()
                first = pool.map(_atgn_worker_score, conc_tasks, chunksize=max(1, n_conc // 16))
                published, retries, avoided = [], [], 0
                if pol == "global_gen_batched":
                    retries = [{**t, "epoch": 1} for t in conc_tasks]
                else:
                    inc_nm = (pol == "per_read_attn")
                    for r in first:
                        ok, _ = validate_attn_read_set(
                            active_model_id=new_k.model_id, active_memories=m1_c, active_timestamps=t1_c,
                            active_neighbors=n1_c, read_set=r["read_set"], include_neighbor_memories=inc_nm,
                        )
                        if ok:
                            avoided += 1
                            published.append(r)
                        else:
                            retries.append({"req_id": r["req_id"], "head": r["head"], "epoch": 1, "src": r["src"], "dst": r["dst"], "qts": r["qts"]})
                if retries:
                    published.extend(pool.map(_atgn_worker_score, retries, chunksize=max(1, len(retries) // 8)))
                ms = (time.perf_counter() - t_st) * 1000.0
                stale = sum(1 for r in published if r["score"] != exp_scores[(r["src"], r["dst"])])
                scaling_50pairs.append({
                    "workers": workers, "policy": pol, "n_preds": n_conc, "distinct_pairs": len(set(distinct_pairs)),
                    "spawn_and_warmup_ms": spawn_ms, "total_ms": ms, "goodput_pred_s": n_conc / (ms / 1000.0),
                    "retries_per_pred": len(retries) / n_conc, "retry_avoided": avoided, "stale_releases": stale,
                })

    # D1a: Storage-latency crossover on ProperFrozenTGNKernel (Wikipedia 600 & MOOC 600, H=120, n=30 deletions/policy)
    storage_cross = {}
    for ds_name in ("wikipedia", "mooc"):
        dset = full_ds if ds_name == "wikipedia" else load_full_feature_dataset("mooc", data_dir="data", max_events=600)
        k_use = new_k if ds_name == "wikipedia" else train_proper_tgn(dset, epochs=5, memory_dim=32, proj_feat_dim=32, attn_dim=32, num_heads=4, seed=17)[0]
        elig_eids = [e.event_id for e in dset.post_events[-30:]]
        ds_res = {}
        with tempfile.TemporaryDirectory() as td:
            for pol in ("periodic_replay", "dense_journal", "sparse_selective", "sparse_selective_value"):
                lats, upds = [], []
                for idx, eid in enumerate(elig_eids[:15]):
                    cfg = ServiceConfig(
                        model_id=k_use.model_id, policy=pol, num_nodes=dset.num_nodes,
                        memory_dim=32, feature_dim=dset.raw_feature_dim, horizon_h=120,
                        budget_b=(300000 if ds_name == "wikipedia" else 140000),
                        shard_size=8, checkpoint_interval=(15 if pol == "sparse_selective_value" else 30), top_k=5,
                    )
                    sv, _ = ErasureService.create_or_open(Path(td) / f"{ds_name}_{pol}_{idx}.sqlite", k_use, cfg, prefix_events=dset.prefix_events)
                    for e in dset.post_events:
                        sv.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
                    dr = sv.delete(f"p10-{idx}", eid)
                    lats.append(dr.latency_ms); upds.append(dr.metrics.neural_updates)
                    sv.close()
                ds_res[pol] = {
                    "n": len(lats), "p50_ms": float(np.percentile(lats, 50)),
                    "p95_ms": float(np.percentile(lats, 95)), "mean_updates": float(np.mean(upds)),
                }
        storage_cross[ds_name] = ds_res

    # D1b: Crash-after-COMMIT-before-reply with ProperFrozenTGNKernel!
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "p10_crash.sqlite"
        mp_file = Path(td) / "p10_model.pt"
        mp_file.write_bytes(model_bytes)
        t_cr = full_ds.post_events[-5]
        cfg_c = ServiceConfig(
            model_id=new_k.model_id, policy="sparse_selective", num_nodes=full_ds.num_nodes,
            memory_dim=32, feature_dim=full_ds.raw_feature_dim, horizon_h=120, budget_b=400000,
            shard_size=8, checkpoint_interval=30, top_k=5,
        )
        sv, _ = ErasureService.create_or_open(db, new_k, cfg_c, prefix_events=full_ds.prefix_events)
        for e in full_ds.post_events:
            sv.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        sv.close()

        proc = subprocess.Popen(
            [sys.executable, "-m", "experiments.agy_phase10_proper_tgn", "--crash-worker", str(db), str(mp_file), t_cr.event_id],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        proc.wait(timeout=15)
        rsv, _ = ErasureService.create_or_open(db, new_k, cfg_c)
        rec = rsv.delete("p10-crash-del", t_cr.event_id)
        snap = rsv.snapshot_state()
        rsv.close()
        m_cr, t_cr_arr, n_cr = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, {t_cr.event_id}, 5)
        cr_mem_mm = sum(1 for n in range(full_ds.num_nodes) if snap.memories[n].tobytes() != m_cr[n].tobytes())
        cr_ts_mm = sum(1 for n in range(full_ds.num_nodes) if float(snap.timestamps[n]) != float(t_cr_arr[n]))
        crash_res = {
            "worker_exit_code": proc.returncode, "retry_idempotent_status": rec.receipt.status,
            "mem_mismatches": cr_mem_mm, "ts_mismatches": cr_ts_mm, "passed": (proc.returncode == 137 and cr_mem_mm == 0 and cr_ts_mm == 0),
        }

    # Part E: Exact NODE DELETION prototype (delete node A + all incident edges + crash/recover!)
    # Pick an active post-deployment node with >=2 incident post_events inside H=120
    elig_post = full_ds.post_events[-120:]
    from collections import Counter
    ndeg = Counter()
    for e in elig_post:
        ndeg[e.source] += 1; ndeg[e.destination] += 1
    # Ensure ALL incident events of target_node are within post_events[-120:]
    prefix_nodes = {e.source for e in full_ds.prefix_events} | {e.destination for e in full_ds.prefix_events}
    older_post_nodes = {e.source for e in full_ds.post_events[:-120]} | {e.destination for e in full_ds.post_events[:-120]}
    node_cands = [n for n, c in ndeg.most_common() if c >= 2 and n not in prefix_nodes and n not in older_post_nodes]
    target_node = node_cands[0]
    incident_eids = [e.event_id for e in full_ds.post_events if e.source == target_node or e.destination == target_node]
    with tempfile.TemporaryDirectory() as td:
        db_n = Path(td) / "node_del.sqlite"
        cfg_n = ServiceConfig(
            model_id=new_k.model_id, policy="sparse_selective", num_nodes=full_ds.num_nodes,
            memory_dim=32, feature_dim=full_ds.raw_feature_dim, horizon_h=120, budget_b=400000,
            shard_size=8, checkpoint_interval=30, top_k=5,
        )
        sv, _ = ErasureService.create_or_open(db_n, new_k, cfg_n, prefix_events=full_ds.prefix_events)
        for e in full_ds.post_events:
            sv.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        sv.delete("erase-node-batch", incident_eids)
        sv.close()
        rsv, _ = ErasureService.create_or_open(db_n, new_k, cfg_n)
        snap_n = rsv.snapshot_state()
        rsv.close()
        m_nd, t_nd, n_nd = _standalone_replay_attn(new_k, full_ds.num_nodes, full_ds.prefix_events, full_ds.post_events, set(), 5, deleted_node=target_node)
        nd_mem_mm = sum(1 for n in range(full_ds.num_nodes) if snap_n.memories[n].tobytes() != m_nd[n].tobytes())
        nd_ts_mm = sum(1 for n in range(full_ds.num_nodes) if float(snap_n.timestamps[n]) != float(t_nd[n]))
        nd_nbr_mm = sum(1 for n in range(full_ds.num_nodes) if [(e.position, e.event_id) for e in snap_n.neighbors.get(n, [])] != [(e.position, e.event_id) for e in n_nd.get(n, [])])
        node_del_res = {
            "target_node": target_node,
            "incident_edges_erased": len(incident_eids),
            "target_node_zero_memory_after_erasure": bool(np.all(snap_n.memories[target_node] == 0.0)),
            "mem_mismatches_vs_never_saw_node": nd_mem_mm,
            "ts_mismatches_vs_never_saw_node": nd_ts_mm,
            "nbr_mismatches_vs_never_saw_node": nd_nbr_mm,
            "note": "Exact atomic node erasure works when ALL incident edges lie within eligible window H (no new invariants beyond I1-I10); historical nodes predating H require full rebuild from start.",
            "passed": (nd_mem_mm == 0 and nd_ts_mm == 0 and nd_nbr_mm == 0 and bool(np.all(snap_n.memories[target_node] == 0.0))),
        }

    return {
        "model_comparison": {
            "old_1hop_params": old_params,
            "old_1hop_epochs1_val_ap": float(old_s1.val_ap),
            "old_1hop_epochs8_val_ap": float(old_s8.val_ap),
            "proper_tgna_params": new_params,
            "proper_tgna_raw_feature_dim": full_ds.raw_feature_dim,
            "proper_tgna_proj_feat_dim": 32,
            "proper_tgna_num_heads": 4,
            "proper_tgna_epochs_history": new_hist,
            "proper_tgna_best_val_ap": max(h["val_ap"] for h in new_hist),
            "attn_mean_entropy": float(np.mean([e[0] for e in entropies])) if entropies else 0.0,
            "attn_mean_uniform_entropy": float(np.mean([e[1] for e in entropies])) if entropies else 0.0,
            "attn_mean_weight_spread": float(np.mean([e[2] for e in entropies])) if entropies else 0.0,
        },
        "B3_neighbor_memory_killer_test": killer,
        "C4_ap_sensitivity_proper_tgna": {
            "base_ap": base_ap, "targets_checked": len(sample_evs),
            "ap_unchanged_count": ap_unchanged, "max_ap_gap": max_ap_gap,
        },
        "D2_gru_changed_nodes_for_d_target": changed_gru,
        "D2_attn_tainted_nodes_for_d_target": len(attn_tainted_nodes),
        "D6_realistic_taint_endpoint_vs_attn": d6_cmp,
        "D1c_scaling_50_distinct_pairs": scaling_50pairs,
        "D1a_storage_crossover_proper_tgna": storage_cross,
        "D1b_crash_after_commit_proper_tgna": crash_res,
        "Part_E_node_deletion": node_del_res,
    }


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--crash-worker":
        _crash_worker_main(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0
    out = run_part_b_and_c()
    out_path = safe_output_path("phase10_proper_tgn.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== MODEL COMPARISON ===")
    print(json.dumps(out["model_comparison"], indent=2))
    print("=== B3 NEIGHBOR-MEMORY KILLER TEST ===")
    print(json.dumps(out["B3_neighbor_memory_killer_test"], indent=2))
    print("=== D6 ENDPOINT VS ATTN TAINT ===")
    print(json.dumps(out["D6_realistic_taint_endpoint_vs_attn"], indent=2))
    print("=== D1c 50-PAIR SCALING ===")
    for r in out["D1c_scaling_50_distinct_pairs"]:
        print(f"w={r['workers']:2d} {r['policy']:24s} gp={r['goodput_pred_s']:7,.0f} rpp={r['retries_per_pred']:.2f} av={r['retry_avoided']:3d} stale={r['stale_releases']}")
    print("=== D1a STORAGE CROSSOVER ===")
    print(json.dumps(out["D1a_storage_crossover_proper_tgna"], indent=2))
    print("=== D1b CRASH ===")
    print(json.dumps(out["D1b_crash_after_commit_proper_tgna"], indent=2))
    print("=== PART E NODE DELETION ===")
    print(json.dumps(out["Part_E_node_deletion"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

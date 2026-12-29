"""Cycle N+10 evaluation: multi-seed CL-37 (Brier/BCE/rank flips) + 50k local CSV audit."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from erasure.concurrency import ConcurrentErasureService
from erasure.tgn import (
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
)
from erasure.tgn_attn import (
    load_full_feature_dataset,
    train_proper_tgn,
    validate_attn_read_set,
)
from erasure.toy import ToyKernel
from erasure.types import NeighborEntry, NodeState


def _bce(y: int, p: float) -> float:
    pc = min(1.0 - 1e-7, max(1e-7, p))
    return -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))


def _brier(y: int, p: float) -> float:
    return (p - y) ** 2


def _eval_multiseed_cl37(dataset_name: str = "wikipedia", seeds: tuple[int, ...] = (17, 29, 41)) -> list[dict]:
    ds = load_full_feature_dataset(dataset_name, data_dir="data", max_events=600)
    positives = build_positive_dsts_by_src_ts(ds.prefix_events + ds.post_events)
    out: list[dict] = []

    for seed in seeds:
        t0 = time.perf_counter()
        kern, hist = train_proper_tgn(
            ds,
            epochs=3,
            memory_dim=16,
            proj_feat_dim=16,
            time_dim=8,
            hidden_dim=32,
            attn_dim=16,
            num_heads=4,
            top_k=5,
            tbptt_window=16,
            seed=seed,
            use_attention=True,
        )
        train_s = time.perf_counter() - t0
        val_ap = hist[-1]["val_ap"] if hist else 0.0

        # Replay prefix + first 60 post events to build v0; delete 12 recent events one-by-one for v1
        def _replay(events, skip_pos: int | None = None):
            mems = [np.zeros(kern.memory_dim, dtype=np.float32) for _ in range(ds.num_nodes)]
            tss = [0.0 for _ in range(ds.num_nodes)]
            nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(ds.num_nodes)}
            for e in events:
                if skip_pos is not None and e.position == skip_pos:
                    continue
                ps = NodeState(mems[e.source].copy(), tss[e.source])
                pd = NodeState(mems[e.destination].copy(), tss[e.destination])
                ns, nd = kern.transition(e, ps, pd)
                mems[e.source], tss[e.source] = ns.memory, ns.last_timestamp
                mems[e.destination], tss[e.destination] = nd.memory, nd.last_timestamp
                nbrs[e.source].insert(0, NeighborEntry(e.position, e.event_id, e.timestamp, e.destination, e.features.copy(), e.edge_type))
                nbrs[e.source] = nbrs[e.source][:5]
                nbrs[e.destination].insert(0, NeighborEntry(e.position, e.event_id, e.timestamp, e.source, e.features.copy(), e.edge_type))
                nbrs[e.destination] = nbrs[e.destination][:5]
            return mems, tss, nbrs

        sub_post = ds.post_events[:120]
        full_seq = ds.prefix_events + sub_post
        m0, t0_ts, n0 = _replay(full_seq)
        rng = np.random.default_rng(seed + 1000)

        # Evaluate probes: 20 positive/negative pairs at post tail
        probe_evs = ds.post_events[120:140]
        probes = []
        for pe in probe_evs:
            neg = sample_bipartite_negative(
                rng, pe.source, pe.destination, ds.dest_node_ids, positives.get((pe.source, pe.timestamp))
            )
            probes.append((pe.source, pe.destination, pe.timestamp, 1))
            probes.append((pe.source, neg, pe.timestamp, 0))

        # Test 15 deletions spread across sub_post
        targets = [sub_post[i].position for i in range(10, 115, 7)]
        checks = 0
        ep_approved = 0
        ep_stale = 0
        ext_stale = 0
        max_diff = 0.0
        brier_ep_sum = 0.0
        brier_ora_sum = 0.0
        bce_ep_sum = 0.0
        bce_ora_sum = 0.0
        rank_flips = 0
        rank_pairs = 0

        for tp in targets:
            m1, t1_ts, n1 = _replay(full_seq, skip_pos=tp)
            pair_scores_ep = []
            pair_scores_ora = []
            for s, d, qts, y in probes:
                sc0, _, _, rs0 = kern.score_with_attn(
                    src_id=s, dst_id=d, all_memories=m0, all_timestamps=t0_ts,
                    all_neighbors=n0, query_timestamp=qts, head_position=sub_post[-1].position, epoch=0, top_k=5,
                )
                sc1, _, _, _ = kern.score_with_attn(
                    src_id=s, dst_id=d, all_memories=m1, all_timestamps=t1_ts,
                    all_neighbors=n1, query_timestamp=qts, head_position=sub_post[-1].position, epoch=1, top_k=5,
                )
                ok_ep, _ = validate_attn_read_set(
                    active_model_id=kern.model_id, active_memories=m1, active_timestamps=t1_ts,
                    active_neighbors=n1, read_set=rs0, include_neighbor_memories=False,
                )
                ok_ext, _ = validate_attn_read_set(
                    active_model_id=kern.model_id, active_memories=m1, active_timestamps=t1_ts,
                    active_neighbors=n1, read_set=rs0, include_neighbor_memories=True, attn_tau=1.0,
                )
                checks += 1
                diff = abs(sc0 - sc1)
                if ok_ep:
                    ep_approved += 1
                    brier_ep_sum += _brier(y, sc0)
                    bce_ep_sum += _bce(y, sc0)
                    brier_ora_sum += _brier(y, sc1)
                    bce_ora_sum += _bce(y, sc1)
                    if diff > 0.0:
                        ep_stale += 1
                        max_diff = max(max_diff, diff)
                    pair_scores_ep.append((y, sc0))
                    pair_scores_ora.append((y, sc1))
                if ok_ext and diff > 0.0:
                    ext_stale += 1
            # Pairwise ranking flip count among endpoint-approved probes
            for i in range(len(pair_scores_ep)):
                for j in range(i + 1, len(pair_scores_ep)):
                    yi, si_ep = pair_scores_ep[i]
                    yj, sj_ep = pair_scores_ep[j]
                    if yi == yj:
                        continue
                    _, si_ora = pair_scores_ora[i]
                    _, sj_ora = pair_scores_ora[j]
                    rank_pairs += 1
                    if (si_ep > sj_ep) != (si_ora > sj_ora):
                        rank_flips += 1

        n_app = max(1, ep_approved)
        out.append({
            "dataset": dataset_name,
            "seed": seed,
            "train_s": round(train_s, 2),
            "val_ap": round(val_ap, 4),
            "checks": checks,
            "endpoint_approved": ep_approved,
            "endpoint_stale": ep_stale,
            "endpoint_stale_rate": round(ep_stale / n_app, 4),
            "extended_attn_stale": ext_stale,
            "max_score_diff": float(f"{max_diff:.6e}"),
            "brier_endpoint_approved": round(brier_ep_sum / n_app, 6),
            "brier_oracle_on_approved": round(brier_ora_sum / n_app, 6),
            "brier_delta": float(f"{(brier_ep_sum - brier_ora_sum) / n_app:.6e}"),
            "bce_endpoint_approved": round(bce_ep_sum / n_app, 6),
            "bce_oracle_on_approved": round(bce_ora_sum / n_app, 6),
            "bce_delta": float(f"{(bce_ep_sum - bce_ora_sum) / n_app:.6e}"),
            "rank_flips": rank_flips,
            "rank_pairs": rank_pairs,
        })
    return out


def _eval_50k_csv_streaming() -> dict:
    t0 = time.perf_counter()
    ds50 = load_full_feature_dataset("wikipedia", data_dir="data", max_events=50_000)
    load_s = time.perf_counter() - t0
    all50 = ds50.prefix_events + ds50.post_events

    # Verify ordering & zero self-loops over full 50,000 rows
    self_loops = sum(1 for e in all50 if e.source == e.destination)
    order_violations = 0
    for i in range(1, len(all50)):
        if all50[i].timestamp < all50[i - 1].timestamp or (
            all50[i].timestamp == all50[i - 1].timestamp and all50[i].event_id <= all50[i - 1].event_id
        ):
            order_violations += 1

    # Also verify full wikipedia.csv audit (complete vs malformed rows)
    ds_all = load_full_feature_dataset("wikipedia", data_dir="data", max_events=100_000)

    # Stream 2,000 real 172-dim Wikipedia events through ConcurrentErasureService
    tk = ToyKernel(memory_dim=4, feature_dim=ds50.raw_feature_dim, seed=1010)
    weights = {
        "w_self": tk._w_self, "w_other": tk._w_other, "w_feat": tk._w_feat,
        "w_score": tk._w_score, "w_nbr": tk._w_nbr,
    }
    out_dir = Path("run/agy_out/cycles_n10")
    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "wiki_real_stream_2k.sqlite"
    if db.exists():
        db.unlink()
    stream_evs = all50[:2000]
    n_nodes = max(max(e.source, e.destination) for e in stream_evs) + 1
    svc = ConcurrentErasureService(
        db_path=db, weights=weights, model_hash=tk.model_id, config_hash="cfg-wiki-2k",
        num_nodes=n_nodes, memory_dim=4, horizon_h=120, budget_b=500_000,
        policy="per_read", storage_policy="sparse_selective", shard_size=16,
        checkpoint_interval=80, anchor_rollover_chunk=80, top_k=5, continuous_ingestion=True,
    )
    svc.initialize_fixed_head([])
    lats = []
    for e in stream_evs:
        ts0 = time.perf_counter()
        svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
        lats.append((time.perf_counter() - ts0) * 1000.0)
    st = svc.store.get_service_state()
    svc.close()

    early_p50 = float(np.percentile(lats[:250], 50))
    late_p50 = float(np.percentile(lats[-250:], 50))
    return {
        "loaded_50k_count": len(all50),
        "raw_feature_dim": ds50.raw_feature_dim,
        "num_nodes_50k": ds50.num_nodes,
        "load_50k_seconds": round(load_s, 2),
        "self_loops_50k": self_loops,
        "order_violations_50k": order_violations,
        "full_csv_complete_rows": len(ds_all.prefix_events) + len(ds_all.post_events),
        "full_csv_skipped_malformed_rows": ds_all.skipped_malformed_rows,
        "stream_2k_num_nodes": n_nodes,
        "stream_2k_anchor_cut": st.anchor_cut,
        "stream_2k_early_p50_ms": round(early_p50, 3),
        "stream_2k_late_p50_ms": round(late_p50, 3),
        "stream_2k_ratio_late_over_early": round(late_p50 / max(early_p50, 1e-6), 2),
    }


def main() -> None:
    out_dir = Path("run/agy_out/cycles_n10")
    out_dir.mkdir(parents=True, exist_ok=True)
    multiseed_wiki = _eval_multiseed_cl37("wikipedia", (17, 29, 41))
    multiseed_mooc = _eval_multiseed_cl37("mooc", (17, 29, 41))
    csv50k = _eval_50k_csv_streaming()
    res = {
        "multiseed_cl37_wikipedia": multiseed_wiki,
        "multiseed_cl37_mooc": multiseed_mooc,
        "csv_50k_and_stream": csv50k,
    }
    out_path = out_dir / "n10_eval.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""Gate 1: Credible Graph ML substrate — CSV audit, controlled TGN vs TGN-A ablations,
attention specialization metrics, causal temporal neighbor taint, and soundness check
on properly trained frozen TGN-A checkpoints.

Writes strictly to run/agy_out/phase11_remediation/ (never overwrites prior phases).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from erasure.tgn import (
    _to_writable_f32_tensor,
    audit_jodie_csv,
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
)
from erasure.tgn_attn import (
    FullFeatureDataset,
    ProperFrozenTGNKernel,
    _sha_nbrs,
    load_full_feature_dataset,
    train_proper_tgn,
    validate_attn_read_set,
)
from erasure.types import Event, NeighborEntry, NodeState
from experiments.causal_taint import causal_taint_rates


OUT_DIR = Path("run/agy_out/phase11_remediation")
MODEL_DIR = OUT_DIR / "models"


def _independent_replay(
    kernel: ProperFrozenTGNKernel,
    num_nodes: int,
    stream: list[Event],
    deleted_ids: set[str],
    top_k: int,
) -> tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]:
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0 for _ in range(num_nodes)]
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


def _measure_attention_stats(
    kernel: ProperFrozenTGNKernel,
    ds: FullFeatureDataset,
    *,
    top_k: int = 5,
    max_queries: int = 300,
) -> dict[str, Any]:
    if not kernel.module.use_attention:
        return {"use_attention": False}
    stream = sorted(list(ds.prefix_events) + list(ds.post_events[:max_queries]), key=lambda e: e.position)
    n_pre = len(ds.prefix_events)
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(ds.num_nodes)]
    ts = [0.0 for _ in range(ds.num_nodes)]
    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(ds.num_nodes)}

    per_head_ent: list[list[float]] = [[] for _ in range(kernel.module.num_heads)]
    mean_ent: list[float] = []
    unif_ent: list[float] = []
    max_w_all: list[float] = []
    top1_over_unif: list[float] = []
    spread_all: list[float] = []

    with torch.no_grad():
        for idx, ev in enumerate(stream):
            if idx >= n_pre:
                for nid in (ev.source, ev.destination):
                    nl = nbrs[nid][:top_k]
                    if len(nl) < 2:
                        continue
                    sm = _to_writable_f32_tensor(mems[nid]).unsqueeze(0)
                    st = torch.tensor([[max(0.0, ev.timestamp - ts[nid])]], dtype=torch.float32)
                    st_enc = kernel.module.time_enc(torch.log1p(st))
                    nm = torch.stack([_to_writable_f32_tensor(mems[e.neighbor_id]) for e in nl], dim=0)
                    ndt = torch.tensor([[max(0.0, ev.timestamp - e.timestamp)] for e in nl], dtype=torch.float32)
                    nt_enc = kernel.module.time_enc(torch.log1p(ndt))
                    nf = kernel.module.project_feat(torch.stack([_to_writable_f32_tensor(e.features) for e in nl], dim=0))
                    assert kernel.module.attn is not None
                    _, w_ph = kernel.module.attn(sm, st_enc, nm, nt_enc, nf, return_per_head=True)
                    w_ph_np = w_ph.detach().cpu().numpy()
                    u_e = float(np.log(len(nl)))
                    unif_ent.append(u_e)
                    for h in range(w_ph_np.shape[0]):
                        wh = np.clip(w_ph_np[h], 1e-8, 1.0)
                        per_head_ent[h].append(float(-np.sum(wh * np.log(wh))))
                    w_avg = np.clip(w_ph_np.mean(axis=0), 1e-8, 1.0)
                    mean_ent.append(float(-np.sum(w_avg * np.log(w_avg))))
                    max_w_all.append(float(np.max(w_ph_np)))
                    top1_over_unif.append(float(np.max(w_avg)) * len(nl))
                    spread_all.append(float(np.max(w_avg) - np.min(w_avg)))

            ns, nd = kernel.transition(
                ev,
                NodeState(mems[ev.source].copy(), ts[ev.source]),
                NodeState(mems[ev.destination].copy(), ts[ev.destination]),
            )
            mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
            mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
            nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features))
            nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features))
            del nbrs[ev.source][top_k:]
            del nbrs[ev.destination][top_k:]

    u_mean = float(np.mean(unif_ent)) if unif_ent else 0.0
    m_mean = float(np.mean(mean_ent)) if mean_ent else 0.0
    ph_means = [float(np.mean(xs)) if xs else 0.0 for xs in per_head_ent]
    return {
        "use_attention": True,
        "samples_deg_ge_2": len(unif_ent),
        "uniform_entropy_mean": u_mean,
        "head_avg_entropy_mean": m_mean,
        "head_avg_entropy_ratio_to_uniform": m_mean / max(1e-9, u_mean),
        "per_head_entropy_mean": ph_means,
        "per_head_entropy_ratio_to_uniform": [v / max(1e-9, u_mean) for v in ph_means],
        "per_head_max_weight_p50": float(np.percentile(max_w_all, 50)) if max_w_all else 0.0,
        "per_head_max_weight_p90": float(np.percentile(max_w_all, 90)) if max_w_all else 0.0,
        "per_head_max_weight_max": float(np.max(max_w_all)) if max_w_all else 0.0,
        "top1_avg_weight_concentration_over_uniform": float(np.mean(top1_over_unif)) if top1_over_unif else 0.0,
        "avg_weight_spread_mean": float(np.mean(spread_all)) if spread_all else 0.0,
        "avg_weight_spread_p90": float(np.percentile(spread_all, 90)) if spread_all else 0.0,
    }


def _run_soundness_and_causal_taint(
    kernel: ProperFrozenTGNKernel,
    ds: FullFeatureDataset,
    *,
    horizon_h: int = 240,
    num_deletions: int = 20,
    num_query_events: int = 50,
    top_k: int = 5,
    seed: int = 31,
) -> dict[str, Any]:
    """Check endpoint-only vs AttnReadSet soundness & causal taint on a trained frozen TGN-A."""
    rng = np.random.default_rng(seed)
    full_stream = sorted(list(ds.prefix_events) + list(ds.post_events), key=lambda e: e.position)
    head_pos = ds.post_events[-1].position
    elig = [e for e in ds.post_events if e.position > max(0, head_pos - horizon_h)]
    query_events = ds.post_events[-num_query_events:]
    pos_by_src_ts = build_positive_dsts_by_src_ts(ds.post_events)

    # Precompute strictly causal pre-query snapshots (head = q.position - 1) for every query event
    # (so taint and neighborhoods NEVER leak future post-query events!)
    causal_q_pairs: list[tuple[Event, int, set[int], set[int]]] = []
    running_nbrs: dict[int, list[int]] = {n: [] for n in range(ds.num_nodes)}
    q_pos_set = {e.position for e in query_events}
    for e in full_stream:
        if e.position in q_pos_set:
            neg_dst = sample_bipartite_negative(
                rng, e.source, e.destination, ds.dest_node_ids, pos_by_src_ts.get((e.source, e.timestamp))
            )
            causal_q_pairs.append((e, neg_dst, set(running_nbrs[e.source]), set(running_nbrs[e.destination])))
        running_nbrs[e.source].insert(0, e.destination)
        del running_nbrs[e.source][top_k:]
        running_nbrs[e.destination].insert(0, e.source)
        del running_nbrs[e.destination][top_k:]

    # 1) Measure causal receptive-field taint across 30 evenly spaced deletions in H
    exposures = [(e.position, ({e.source, e.destination}, {e.source, e.destination} | un | vn))
                 for e, _, un, vn in causal_q_pairs]
    ep_taints, attn_taints = [], []
    for idx in np.linspace(0, len(elig) - 1, min(30, len(elig)), dtype=int):
        endpoint_rate, attention_rate = causal_taint_rates(elig, idx, exposures)
        ep_taints.append(endpoint_rate)
        attn_taints.append(attention_rate)

    # 2) Run actual stale-read simulation at head_pos across num_deletions sampled targets
    #    using exact post-window memories & neighborhoods (v0 = undeleted, v1 = deleted).
    m0, t0, n0 = _independent_replay(kernel, ds.num_nodes, full_stream, set(), top_k)
    qts = float(ds.post_events[-1].timestamp + 1.0)
    # Build distinct real query pairs from the dataset + bipartite negative pairs
    seen_pairs: set[tuple[int, int]] = set()
    real_pairs: list[tuple[int, int, int]] = []  # (src, pos_dst, neg_dst)
    for e, neg_dst, _, _ in reversed(causal_q_pairs):
        pk = (e.source, e.destination)
        if pk not in seen_pairs:
            seen_pairs.add(pk)
            real_pairs.append((e.source, e.destination, neg_dst))
    # Also add random active-window pairs so we measure neighbor-memory-only leaks broadly
    elig_nodes = sorted({e.source for e in elig} | {e.destination for e in elig})
    extra_pairs: list[tuple[int, int]] = []
    for _ in range(80):
        u = int(rng.choice([x for x in elig_nodes if x in set(ds.source_node_ids)] or ds.source_node_ids))
        v = int(rng.choice([x for x in elig_nodes if x in set(ds.dest_node_ids)] or ds.dest_node_ids))
        extra_pairs.append((u, v))
    all_query_pairs = list({(s, d) for s, d, _ in real_pairs} | {(s, n) for s, _, n in real_pairs} | set(extra_pairs))

    # Precompute v0 read sets once for all query pairs
    v0_cache: dict[tuple[int, int], tuple[float, Any]] = {}
    for s, d in all_query_pairs:
        sc0, _, _, rs0 = kernel.score_with_attn(
            src_id=s, dst_id=d, all_memories=m0, all_timestamps=t0, all_neighbors=n0,
            query_timestamp=qts, head_position=head_pos, epoch=0, top_k=top_k,
        )
        v0_cache[(s, d)] = (sc0, rs0)

    del_indices = np.linspace(0, len(elig) - 1, min(num_deletions, len(elig)), dtype=int)
    total_checks = 0
    ep_only_approved_pairs = 0
    ep_only_stale_leaks = 0
    ep_only_leak_diffs: list[float] = []
    ep_only_threshold_flips = 0
    ep_only_rank_flips = 0
    ext_stale_leaks = 0
    ext_reject_nbr_mem_only = 0
    sample_leaks: list[dict[str, Any]] = []

    for di in del_indices:
        tev = elig[int(di)]
        m1, t1, n1 = _independent_replay(kernel, ds.num_nodes, full_stream, {tev.event_id}, top_k)
        v1_scores: dict[tuple[int, int], float] = {}
        for s, d in all_query_pairs:
            sc0, rs0 = v0_cache[(s, d)]
            ok_ep, _ = validate_attn_read_set(
                active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1,
                active_neighbors=n1, read_set=rs0, include_neighbor_memories=False,
            )
            ok_ext, causes_ext = validate_attn_read_set(
                active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1,
                active_neighbors=n1, read_set=rs0, include_neighbor_memories=True,
            )
            total_checks += 1
            if ok_ep or ok_ext:
                sc1, _, _, _ = kernel.score_with_attn(
                    src_id=s, dst_id=d, all_memories=m1, all_timestamps=t1, all_neighbors=n1,
                    query_timestamp=qts, head_position=head_pos, epoch=1, top_k=top_k,
                )
                v1_scores[(s, d)] = sc1
                diff = abs(sc0 - sc1)
                if ok_ep:
                    ep_only_approved_pairs += 1
                    if diff > 0.0:
                        ep_only_stale_leaks += 1
                        ep_only_leak_diffs.append(diff)
                        if (sc0 >= 0.5) != (sc1 >= 0.5):
                            ep_only_threshold_flips += 1
                        if len(sample_leaks) < 5:
                            sample_leaks.append({
                                "target_event": tev.event_id,
                                "src": s, "dst": d,
                                "score_stale": sc0, "score_true": sc1, "abs_diff": diff,
                            })
                if ok_ext and diff > 0.0:
                    ext_stale_leaks += 1
            if ok_ep and (not ok_ext) and "neighbor_memory" in causes_ext:
                ext_reject_nbr_mem_only += 1

        # Pairwise rank flips among (src, pos_dst, neg_dst) where endpoint-only approved both!
        for s, pd, nd in real_pairs:
            if (s, pd) in v1_scores and (s, nd) in v1_scores:
                ok_p, _ = validate_attn_read_set(
                    active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1,
                    active_neighbors=n1, read_set=v0_cache[(s, pd)][1], include_neighbor_memories=False,
                )
                ok_n, _ = validate_attn_read_set(
                    active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1,
                    active_neighbors=n1, read_set=v0_cache[(s, nd)][1], include_neighbor_memories=False,
                )
                if ok_p and ok_n:
                    stale_ord = v0_cache[(s, pd)][0] > v0_cache[(s, nd)][0]
                    true_ord = v1_scores[(s, pd)] > v1_scores[(s, nd)]
                    if stale_ord != true_ord:
                        ep_only_rank_flips += 1

    return {
        "horizon_h": horizon_h,
        "num_deletions": len(del_indices),
        "num_query_pairs": len(all_query_pairs),
        "total_pair_deletion_checks": total_checks,
        "causal_next_event_taint": {
            "queries_per_target": len(exposures),
            "targets": len(ep_taints),
            "endpoint_only_mean": float(np.mean(ep_taints)),
            "endpoint_only_p90": float(np.percentile(ep_taints, 90)),
            "attn_receptive_field_mean": float(np.mean(attn_taints)),
            "attn_receptive_field_p90": float(np.percentile(attn_taints, 90)),
            "attn_taint_inflation_factor": float(np.mean(attn_taints)) / max(1e-9, float(np.mean(ep_taints))),
        },
        "endpoint_only_validator": {
            "approved_checks": ep_only_approved_pairs,
            "silent_stale_leaks": ep_only_stale_leaks,
            "stale_leak_rate_of_total": ep_only_stale_leaks / max(1, total_checks),
            "stale_leak_rate_of_approved": ep_only_stale_leaks / max(1, ep_only_approved_pairs),
            "abs_diff_median": float(np.median(ep_only_leak_diffs)) if ep_only_leak_diffs else 0.0,
            "abs_diff_p95": float(np.percentile(ep_only_leak_diffs, 95)) if ep_only_leak_diffs else 0.0,
            "abs_diff_max": float(np.max(ep_only_leak_diffs)) if ep_only_leak_diffs else 0.0,
            "threshold_05_flips": ep_only_threshold_flips,
            "pairwise_rank_flips": ep_only_rank_flips,
            "sample_leaks": sample_leaks,
        },
        "extended_attn_validator": {
            "silent_stale_leaks": ext_stale_leaks,
            "rejected_pure_neighbor_memory_checks": ext_reject_nbr_mem_only,
        },
    }


def _train_variant(
    label: str,
    ds: FullFeatureDataset,
    *,
    use_attention: bool,
    proj_feat_dim: int = 32,
    epochs: int = 8,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    memory_dim: int = 32,
    time_dim: int = 16,
    hidden_dim: int = 64,
    attn_dim: int = 32,
    num_heads: int = 4,
    tbptt_window: int = 32,
    seed: int = 17,
    save_name: str | None = None,
) -> tuple[ProperFrozenTGNKernel, dict[str, Any]]:
    t0 = time.perf_counter()
    kernel, hist = train_proper_tgn(
        ds,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        memory_dim=memory_dim,
        proj_feat_dim=proj_feat_dim,
        time_dim=time_dim,
        hidden_dim=hidden_dim,
        attn_dim=attn_dim,
        num_heads=num_heads,
        top_k=5,
        tbptt_window=tbptt_window,
        seed=seed,
        use_attention=use_attention,
    )
    elapsed_s = time.perf_counter() - t0
    best_row = max(hist, key=lambda r: r["val_ap"])
    attn_stats = _measure_attention_stats(kernel, ds, top_k=5, max_queries=300)
    params = sum(p.numel() for p in kernel.module.parameters())
    if save_name:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        (MODEL_DIR / save_name).write_bytes(kernel.state_bytes())
    res = {
        "label": label,
        "dataset": ds.name,
        "model_id": kernel.model_id,
        "use_attention": use_attention,
        "raw_feature_dim": ds.raw_feature_dim,
        "proj_feat_dim": proj_feat_dim,
        "memory_dim": memory_dim,
        "time_dim": time_dim,
        "hidden_dim": hidden_dim,
        "attn_dim": attn_dim,
        "num_heads": num_heads,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "tbptt_window": tbptt_window,
        "epochs": epochs,
        "seed": seed,
        "train_events": len(ds.train_events),
        "val_events": len(ds.val_events),
        "post_events": len(ds.post_events),
        "num_nodes": ds.num_nodes,
        "params": params,
        "train_elapsed_s": elapsed_s,
        "best_epoch": int(best_row["epoch"]),
        "best_val_ap_bipartite": float(best_row["val_ap"]),
        "best_val_ap_hist": float(best_row["val_ap_hist"]),
        "user_hist_neg_frac": float(best_row["user_hist_neg_frac"]),
        "history": hist,
        "attention_stats": attn_stats,
        "saved_checkpoint": str(MODEL_DIR / save_name) if save_name else None,
    }
    print(
        f"[{label}] params={params} best_ep={res['best_epoch']} "
        f"val_ap_bip={res['best_val_ap_bipartite']:.4f} val_ap_hist={res['best_val_ap_hist']:.4f} "
        f"t={elapsed_s:.1f}s ent_ratio={attn_stats.get('head_avg_entropy_ratio_to_uniform', 'n/a')}",
        flush=True,
    )
    return kernel, res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Exact CSV audit
    csv_audit = {
        "wikipedia": audit_jodie_csv("data/wikipedia.csv"),
        "mooc": audit_jodie_csv("data/mooc.csv"),
    }
    (OUT_DIR / "csv_audit.json").write_text(json.dumps(csv_audit, indent=2), encoding="utf-8")
    print("CSV audit:", json.dumps(csv_audit, indent=2), flush=True)

    # 2. Controlled ablation matrix on substantive prefixes (8,000 events: 4,800 train / 1,200 val / 2,000 post)
    max_ev = 8000
    wiki_full = load_full_feature_dataset("wikipedia", data_dir="data", max_events=max_ev, train_frac=0.60, val_frac=0.15)
    wiki_t8 = load_full_feature_dataset("wikipedia", data_dir="data", max_events=max_ev, train_frac=0.60, val_frac=0.15, truncate_feature_dim=8)
    mooc_full = load_full_feature_dataset("mooc", data_dir="data", max_events=max_ev, train_frac=0.60, val_frac=0.15)

    ablations: list[dict[str, Any]] = []
    _, r_wb = _train_variant("wiki_base_p32", wiki_full, use_attention=False, proj_feat_dim=32, save_name="wiki_base_best.pt")
    ablations.append(r_wb)
    k_wa, r_wa = _train_variant("wiki_tgna_4h_p32", wiki_full, use_attention=True, proj_feat_dim=32, save_name="wiki_tgna_best.pt")
    ablations.append(r_wa)
    _, r_wp8 = _train_variant("wiki_tgna_4h_p8", wiki_full, use_attention=True, proj_feat_dim=8, save_name="wiki_tgna_p8_best.pt")
    ablations.append(r_wp8)
    _, r_wt8 = _train_variant("wiki_tgna_4h_trunc8_p32", wiki_t8, use_attention=True, proj_feat_dim=32, save_name="wiki_tgna_trunc8_best.pt")
    ablations.append(r_wt8)
    _, r_mb = _train_variant("mooc_base_p32", mooc_full, use_attention=False, proj_feat_dim=32, save_name="mooc_base_best.pt")
    ablations.append(r_mb)
    k_ma, r_ma = _train_variant("mooc_tgna_4h_p32", mooc_full, use_attention=True, proj_feat_dim=32, save_name="mooc_tgna_best.pt")
    ablations.append(r_ma)

    ablation_payload = {
        "max_events": max_ev,
        "split": {"train_frac": 0.60, "val_frac": 0.15, "post_frac": 0.25},
        "shared_hyperparams": {
            "optimizer": "AdamW", "lr": 2e-3, "weight_decay": 1e-4, "dropout": 0.1,
            "memory_dim": 32, "time_dim": 16, "hidden_dim": 64, "attn_dim": 32,
            "num_heads": 4, "tbptt_window": 32, "epochs": 8, "seed": 17,
            "negative_sampling": "strict_bipartite_item_partition_no_collision",
            "checkpoint_selection": "best_val_ap_bipartite",
        },
        "ablations": ablations,
    }
    (OUT_DIR / "ablation_metrics.json").write_text(json.dumps(ablation_payload, indent=2), encoding="utf-8")

    # 3. Re-verify Phase 10 soundness + causal taint on newly trained TGN-A checkpoints
    soundness = {
        "wikipedia_8000_H240": _run_soundness_and_causal_taint(k_wa, wiki_full, horizon_h=240, num_deletions=20, num_query_events=50, top_k=5, seed=31),
        "mooc_8000_H240": _run_soundness_and_causal_taint(k_ma, mooc_full, horizon_h=240, num_deletions=20, num_query_events=50, top_k=5, seed=31),
    }
    (OUT_DIR / "soundness_learned_tgna.json").write_text(json.dumps(soundness, indent=2), encoding="utf-8")
    print("Soundness summary:", json.dumps(soundness, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

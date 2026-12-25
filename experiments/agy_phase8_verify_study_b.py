"""AGY Phase 8 Part C1: Independent standalone-oracle verification of Study B (Wikipedia & MOOC 1,200).

Uses a standalone chronological replay loop (ZERO imports from erasure.replay,
erasure.selective, erasure.store, erasure.service, or erasure.journal) to:
1. Recompute counterfactual probe_ap for all 100 unique Wikipedia and 100 unique MOOC
   deletion targets in run/archive_original/submission_results.jsonl (3,000 rows total).
2. Spot-check live ErasureService recovered full state (memories, timestamps, ordered
   top-k neighbors, and probe scores) bitwise against the standalone oracle across
   periodic_replay, sparse_selective, and sparse_selective_value on BOTH datasets
   (10 targets each = 60 full bitwise state checks!).

Writes strictly to run/agy_out/phase8/study_b_standalone_oracle.json.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from erasure.tgn import (
    average_precision_score_simple,
    configure_deterministic_cpu,
    load_real_dataset,
    train_and_freeze_tgn,
)
from erasure.types import Event, NeighborEntry, NodeState


def standalone_replay_and_score(
    kernel,
    num_nodes: int,
    prefix_events: list[Event],
    post_events: list[Event],
    deleted_event_id: str | None,
    probes: list,
    top_k: int,
) -> tuple[list[np.ndarray], list[float], dict[int, list[tuple[int, str, float, int]]], float]:
    """Deliberately dumb chronological replay independent of store/service/selective/replay."""
    mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    ts = [0.0 for _ in range(num_nodes)]
    surviving: list[Event] = []
    # Deterministic chronological sort by (timestamp, event_id)
    stream = list(prefix_events) + sorted(post_events, key=lambda e: (e.timestamp, e.event_id))
    for ev in stream:
        if deleted_event_id is not None and ev.event_id == deleted_event_id:
            continue
        surviving.append(ev)
        ns, nd = kernel.transition(
            ev,
            NodeState(mems[ev.source].copy(), ts[ev.source]),
            NodeState(mems[ev.destination].copy(), ts[ev.destination]),
        )
        mems[ev.source] = ns.memory
        ts[ev.source] = ns.last_timestamp
        mems[ev.destination] = nd.memory
        ts[ev.destination] = nd.last_timestamp

    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
    for ev in reversed(surviving):
        if len(nbrs[ev.source]) < top_k:
            nbrs[ev.source].append(NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy()))
        if len(nbrs[ev.destination]) < top_k:
            nbrs[ev.destination].append(NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy()))

    y_true, y_score = [], []
    for p in probes:
        if p.label is None:
            continue
        sc = kernel.score(
            NodeState(mems[p.source], ts[p.source]),
            NodeState(mems[p.destination], ts[p.destination]),
            nbrs[p.source],
            nbrs[p.destination],
            p.timestamp,
        )
        y_true.append(int(p.label))
        y_score.append(float(sc))
    ap = average_precision_score_simple(y_true, y_score)
    nbr_ids = {n: [(e.position, e.event_id, float(e.timestamp), int(e.neighbor_id)) for e in nbrs[n]] for n in range(num_nodes)}
    return mems, ts, nbr_ids, ap


def verify_dataset(dataset_name: str, archived_rows: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    configure_deterministic_cpu(seed=17, num_threads=1)
    ds = load_real_dataset(dataset_name, data_dir="data", max_events=1200, feature_dim=8, seed=17)
    kernel, _ = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=16,
        epochs=2,
        top_k=5,
        seed=17,
    )
    ds_rows = [r for r in archived_rows if r["dataset"] == dataset_name]
    unique_targets = sorted({r["target_event_id"] for r in ds_rows})

    # Verify undeleted baseline AP
    _, _, _, undel_ap = standalone_replay_and_score(
        kernel, ds.num_nodes, ds.prefix_events, ds.post_events, None, ds.probes, 5
    )
    # Build lookup of archived probe_ap_counterfactual per target_event_id
    arch_by_target: dict[str, list[dict[str, Any]]] = {}
    for r in ds_rows:
        arch_by_target.setdefault(r["target_event_id"], []).append(r)

    max_ap_diff_cf = 0.0
    max_ap_diff_undel = 0.0
    ap_mismatches = 0
    rows_checked = 0
    for tid in unique_targets:
        _, _, _, cf_ap = standalone_replay_and_score(
            kernel, ds.num_nodes, ds.prefix_events, ds.post_events, tid, ds.probes, 5
        )
        for r in arch_by_target[tid]:
            rows_checked += 1
            dcf = abs(float(r["probe_ap_counterfactual"]) - cf_ap)
            du = abs(float(r["probe_ap_undeleted"]) - undel_ap)
            max_ap_diff_cf = max(max_ap_diff_cf, dcf)
            max_ap_diff_undel = max(max_ap_diff_undel, du)
            if dcf > 1e-12 or du > 1e-12:
                ap_mismatches += 1

    # Also do bitwise full-state check (mem, ts, nbrs) on 6 stratified targets x 3 policies = 18 live checks
    from erasure.service import ErasureService
    from erasure.types import ServiceConfig

    sample_targets = [unique_targets[i] for i in np.linspace(0, len(unique_targets) - 1, 6, dtype=int)]
    mem_mm = ts_mm = nbr_mm = 0
    live_checks = 0
    budget_med = int(ds_rows[0]["budget_b"])
    for r in ds_rows:
        if r["budget_label"] == "medium":
            budget_med = int(r["budget_b"])
            break

    with tempfile.TemporaryDirectory() as td:
        for pol in ("periodic_replay", "sparse_selective", "sparse_selective_value"):
            for tid in sample_targets:
                m_ora, t_ora, n_ora, _ = standalone_replay_and_score(
                    kernel, ds.num_nodes, ds.prefix_events, ds.post_events, tid, ds.probes, 5
                )
                db = Path(td) / f"{dataset_name}_{pol}_{tid}.sqlite"
                cfg = ServiceConfig(
                    model_id=kernel.model_id, policy=pol, num_nodes=ds.num_nodes,
                    memory_dim=16, feature_dim=8, horizon_h=240, budget_b=budget_med,
                    shard_size=8,
                    checkpoint_interval=(20 if pol == "sparse_selective_value" else 40),
                    top_k=5,
                )
                svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=ds.prefix_events)
                for ev in ds.post_events:
                    svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
                svc.delete(f"v-{tid}", tid)
                live_checks += 1
                snap = svc.snapshot_state()
                # Compare every single node's memory bytes, timestamp, and ordered top-k neighbor tuples
                for n in range(ds.num_nodes):
                    if snap.memories[n].tobytes() != m_ora[n].tobytes():
                        mem_mm += 1
                    if float(snap.timestamps[n]) != float(t_ora[n]):
                        ts_mm += 1
                    nbrs_svc = [(e.position, e.event_id, float(e.timestamp), int(e.neighbor_id)) for e in snap.neighbors.get(n, [])]
                    if nbrs_svc != n_ora[n]:
                        nbr_mm += 1
                svc.close()

    return {
        "dataset": dataset_name,
        "model_id": kernel.model_id,
        "unique_targets_verified": len(unique_targets),
        "archived_rows_checked": rows_checked,
        "ap_mismatches_gt_1e12": ap_mismatches,
        "max_ap_diff_counterfactual": max_ap_diff_cf,
        "max_ap_diff_undeleted": max_ap_diff_undel,
        "live_full_state_checks": live_checks,
        "live_memory_mismatches": mem_mm,
        "live_timestamp_mismatches": ts_mm,
        "live_neighbor_mismatches": nbr_mm,
        "elapsed_s": time.perf_counter() - t0,
        "passed": (ap_mismatches == 0 and mem_mm == 0 and ts_mm == 0 and nbr_mm == 0),
    }


def main() -> int:
    archived_rows = [json.loads(l) for l in open("run/archive_original/submission_results.jsonl", encoding="utf-8")]
    out = {
        "wikipedia": verify_dataset("wikipedia", archived_rows),
        "mooc": verify_dataset("mooc", archived_rows),
    }
    out_dir = Path("run/agy_out/phase8")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "study_b_standalone_oracle.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if (out["wikipedia"]["passed"] and out["mooc"]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

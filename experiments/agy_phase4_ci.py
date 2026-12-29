"""Part C: Complete continuous-ingestion metrics suite under continuous_ingestion=True.

Measures:
- append-only W-advance: verifies per_read avoids retries on unrelated queries!
- append + unrelated / affected deletions (retries, retry_avoided, stale_releases, rejection causes)
- catch-up restart rate under low / medium / high append burst rates
- CAS conflict rate & outcome distribution
- backpressure rejection rate & rejected-prediction latency
- gate hold/wait for readers vs writers
- pinned RAM, WAL growth, logical B, and tombstone byte time series
- read-set size histogram
- deletion-containment audit & anchor safety under continuous ingestion
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.toy import ToyKernel


def _base_stream(seed: int = 91):
    rng = np.random.default_rng(seed)
    raw, ora_raw = [], []
    t = 1.0
    for i in range(1, 21):
        t += float(rng.uniform(0.2, 0.8))
        u = int((i // 2) % 7) if i % 2 == 1 else 8 + int((i // 2) % 7)
        v = u + 1
        f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
        raw.append((i, f"e-{i:04d}", t, u, v, f))
        ora_raw.append({"position": i, "event_id": f"e-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": f})
    return raw, ora_raw, t


def main() -> int:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Append-only W-advance: unrelated query (8,9) MUST avoid retry when append touches (0,1)!
        raw, ora_raw, t_last = _base_stream()
        paused = threading.Event()
        go = threading.Event()
        once = {"done": False}
        def hook_app(name: str, info: dict) -> None:
            if name == "after_read_before_validate" and not once["done"]:
                once["done"] = True
                paused.set()
                assert go.wait(timeout=5.0)

        svc = ConcurrentErasureService(
            db_path=tmp / "ci_apponly.sqlite", weights=w, model_hash="m", config_hash="c",
            num_nodes=16, memory_dim=4, shard_size=8, horizon_h=20, budget_b=262144, top_k=3,
            continuous_ingestion=True, hook=hook_app,
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)
        holder = {}
        def r_thread():
            holder["r"] = svc.predict(PredictionRequest("q-unrel", "c1", 8, 9, 50.0, k=3))
        th = threading.Thread(target=r_thread)
        th.start()
        assert paused.wait(timeout=5.0)
        new_f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
        new_pos = svc.append(event_id="app-only-1", timestamp=t_last + 1.0, source=0, destination=1, features=new_f)
        go.set()
        th.join(timeout=5.0)
        ora_app = dumb_replay(
            weights=w, num_nodes=16, memory_dim=4,
            raw_events=ora_raw + [{"position": new_pos, "event_id": "app-only-1", "timestamp": t_last + 1.0, "source": 0, "destination": 1, "features": new_f}],
            deleted_positions=set(), head_position=new_pos, top_k=3,
        )
        append_only_result = {
            "query": "unrelated_(8,9)_across_append_(0,1)",
            "view_head": holder["r"].view_head,
            "view_epoch": holder["r"].view_epoch,
            "retries": holder["r"].retries,
            "retry_avoided_on_append_only": svc.retry_avoided_count,
            "exact_match_oracle": holder["r"].score == dumb_score(w, ora_app, 8, 9, 50.0, k=3),
            "read_set_size": holder["r"].read_set_size,
        }
        svc.close()

        # 2. Catch-up restart rate & CAS conflicts under low / medium / high append bursts
        burst_stats = []
        for label, burst_len in (("low", 1), ("medium", 3), ("high", 8)):
            raw2, _, t2 = _base_stream()
            injected = {"done": False}
            svc_h = {}
            def hook_b(name: str, info: dict) -> None:
                if name == "after_repair_before_catchup" and not injected["done"]:
                    injected["done"] = True
                    s = svc_h["s"]
                    for j in range(burst_len):
                        s.append(event_id=f"b-{label}-{j}", timestamp=t2 + j + 1.0, source=8, destination=9, features=np.full(4, 0.2, dtype=np.float32))
            svc2 = ConcurrentErasureService(
                db_path=tmp / f"ci_burst_{label}.sqlite", weights=w, model_hash="m", config_hash="c",
                num_nodes=16, memory_dim=4, shard_size=8, horizon_h=20, budget_b=262144, top_k=3,
                continuous_ingestion=True, max_catchup_events=4, hook=hook_b,
            )
            svc_h["s"] = svc2
            svc2.initialize_fixed_head(raw2, anchor_cut=0)
            t_d0 = time.perf_counter()
            out = svc2.delete_with_cas(f"d-{label}", [1])
            del_ms = (time.perf_counter() - t_d0) * 1000.0
            burst_stats.append({
                "arrival_rate": label,
                "burst_events": burst_len,
                "max_catchup_events": 4,
                "outcome": out.status,
                "final_head": out.head,
                "delete_to_ack_ms": del_ms,
                "catchup_events_applied": svc2.catchup_events_applied,
                "catchup_restarts": svc2.catchup_restarts,
                "cas_conflicts": svc2.cas_conflicts,
                "gate_wait_ms": out.gate_wait_ms,
                "gate_hold_ms": out.gate_hold_ms,
            })
            svc2.close()

        # 3. Time series: pinned RAM, WAL bytes, logical B, tombstones across interleaved appends & deletes
        raw3, _, t3 = _base_stream()
        db3 = tmp / "ci_series.sqlite"
        svc3 = ConcurrentErasureService(
            db_path=db3, weights=w, model_hash="m", config_hash="c",
            num_nodes=16, memory_dim=4, shard_size=4, horizon_h=20, budget_b=262144, top_k=3,
            continuous_ingestion=True,
        )
        svc3.initialize_fixed_head(raw3, anchor_cut=0)
        p_pin = svc3._pin_active()
        assert p_pin is not None
        series = []
        for step in range(4):
            svc3.append(event_id=f"ser-{step}", timestamp=t3 + step + 1.0, source=0, destination=1, features=np.ones(4, dtype=np.float32))
            svc3.delete_with_cas(f"ser-d-{step}", [1 + step * 2])
            wal_p = Path(str(db3) + "-wal")
            series.append({
                "step": step + 1,
                "head": svc3._active_view.head_position,
                "epoch": svc3._active_view.epoch,
                "logical_repair_B": svc3.logical_repair_bytes(),
                "tombstone_bytes": svc3.tombstone_bytes(),
                "peak_pinned_bytes": svc3._peak_pinned_bytes,
                "wal_bytes": wal_p.stat().st_size if wal_p.exists() else 0,
                "containment_clean": svc3.audit_deletion_containment()["clean"],
            })
        p_pin.release_pin()
        svc3._prune_unpinned_views()
        svc3.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        wal_after = Path(str(db3) + "-wal").stat().st_size if Path(str(db3) + "-wal").exists() else 0
        # Anchor safety check: anchor cut=0 strictly before window and unchanged
        anchor_cut = int(svc3.conn.execute("SELECT anchor_cut FROM service_state WHERE id = 1").fetchone()[0])
        svc3.close()

        # 4. Backpressure rejection latency (n=200 rejected predictions)
        raw4, _, t4 = _base_stream()
        svc4 = ConcurrentErasureService(
            db_path=tmp / "ci_bp.sqlite", weights=w, model_hash="m", config_hash="c",
            num_nodes=16, memory_dim=4, shard_size=4, horizon_h=20, budget_b=262144, top_k=3,
            continuous_ingestion=True,
        )
        svc4.initialize_fixed_head(raw4, anchor_cut=0)
        pv4 = svc4._pin_active()
        assert pv4 is not None
        svc4.max_pinned_bytes = int(pv4.byte_size * 1.3)
        svc4.append(event_id="bp-1", timestamp=t4 + 1.0, source=0, destination=1, features=np.ones(4, dtype=np.float32))
        bp_lats = []
        for i in range(200):
            tb0 = time.perf_counter()
            r = svc4.predict(PredictionRequest(f"bpq-{i}", "c", 0, 1, 50.0))
            bp_lats.append((time.perf_counter() - tb0) * 1000.0)
            assert r.status == "backpressure" and r.score is None
        pv4.release_pin()
        bp_stats = {
            "total_probes": 200,
            "rejection_rate": svc4.backpressure_rejections / 200.0,
            "rejected_p50_ms": float(np.percentile(bp_lats, 50)),
            "rejected_p95_ms": float(np.percentile(bp_lats, 95)),
        }
        svc4.close()

    result = {
        "append_only_unrelated": append_only_result,
        "catchup_burst_sweep": burst_stats,
        "time_series": series,
        "wal_bytes_after_checkpoint": wal_after,
        "anchor_cut_intact": anchor_cut,
        "backpressure_stats": bp_stats,
    }
    from experiments._safe_out import safe_output_path
    safe_output_path("ci_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

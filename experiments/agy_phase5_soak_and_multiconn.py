"""Part E & D: Multi-connection ordering contract test + short continuous-ingestion durability soak."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from erasure.agy_oracle import canonical_full_state_digest, dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.toy import ToyKernel, make_kt_demo_stream


def run_multiconn_contract(tmp: Path) -> dict:
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=tmp / "mc.sqlite", weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, continuous_ingestion=True,
    )
    svc.initialize_fixed_head(raw, anchor_cut=0)

    conn_a_epochs = []
    conn_b_epochs = []

    r_a1 = svc.predict(PredictionRequest("a1", "conn_A", 0, 1, 5.0))
    conn_a_epochs.append(r_a1.view_epoch)
    d1 = svc.delete_with_cas("req-cross-1", [1])
    assert d1.status == "committed" and d1.epoch == 1
    r_a2 = svc.predict(PredictionRequest("a2", "conn_A", 0, 1, 5.0))
    conn_a_epochs.append(r_a2.view_epoch)

    # Cross-connection retry of req-cross-1 on conn_B returns committed outcome identically
    d1_retry_b = svc.delete_with_cas("req-cross-1", [1])
    assert d1_retry_b.status == "already-committed-same-id" and d1_retry_b.epoch == 1
    r_b1 = svc.predict(PredictionRequest("b1", "conn_B", 2, 3, 5.0))
    conn_b_epochs.append(r_b1.view_epoch)
    d2 = svc.delete_with_cas("req-b-2", [2])
    assert d2.epoch == 2
    r_b2 = svc.predict(PredictionRequest("b2", "conn_B", 2, 3, 5.0))
    conn_b_epochs.append(r_b2.view_epoch)
    r_a3 = svc.predict(PredictionRequest("a3", "conn_A", 2, 3, 5.0))
    conn_a_epochs.append(r_a3.view_epoch)

    mono_a = all(conn_a_epochs[i] <= conn_a_epochs[i + 1] for i in range(len(conn_a_epochs) - 1))
    mono_b = all(conn_b_epochs[i] <= conn_b_epochs[i + 1] for i in range(len(conn_b_epochs) - 1))
    svc.close()
    return {
        "conn_A_epochs": conn_a_epochs,
        "conn_B_epochs": conn_b_epochs,
        "conn_A_monotonic": mono_a,
        "conn_B_monotonic": mono_b,
        "cross_conn_retry_status": d1_retry_b.status,
        "passed": mono_a and mono_b and r_a2.view_epoch >= d1.epoch and r_b2.view_epoch >= d2.epoch,
    }


def run_durability_soak(tmp: Path, *, ops: int = 200) -> dict:
    """Short durability soak: interleaved appends, deletes, predictions, periodic crashes, GC, and WAL ckpts."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=19)
    w = dumb_extract_weights(kernel)
    rng = np.random.default_rng(777)
    db = tmp / "soak.sqlite"

    raw, ora_raw = [], []
    t = 1.0
    for i in range(1, 13):
        t += float(rng.uniform(0.2, 0.8))
        u = int(rng.integers(0, 12))
        v = int(rng.integers(0, 11))
        if v >= u:
            v += 1
        f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
        raw.append((i, f"init-{i:04d}", t, u, v, f))
        ora_raw.append({"position": i, "event_id": f"init-{i:04d}", "timestamp": t, "source": u, "destination": v, "features": f})

    def _open():
        return ConcurrentErasureService(
            db_path=db, weights=w, model_hash="m", config_hash="c",
            num_nodes=12, memory_dim=4, shard_size=3, horizon_h=500,
            budget_b=524288, top_k=4, continuous_ingestion=True,
        )

    svc = _open()
    svc.initialize_fixed_head(raw, anchor_cut=0)
    head = 12
    deleted: set[int] = set()
    counts = {"appends": 0, "deletes": 0, "preds": 0, "crashes": 0, "stale": 0, "digest_mismatches": 0}
    pred_lats_early = []
    pred_lats_late = []
    wal_peak = 0
    pinned_peak = 0

    for i in range(ops):
        roll = rng.random()
        if roll < 0.35:
            t += float(rng.uniform(0.2, 0.8))
            u = int(rng.integers(0, 12))
            v = int(rng.integers(0, 11))
            if v >= u:
                v += 1
            f = rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)
            pos = svc.append(event_id=f"soak-{i}", timestamp=t, source=u, destination=v, features=f)
            ora_raw.append({"position": pos, "event_id": f"soak-{i}", "timestamp": t, "source": u, "destination": v, "features": f})
            head = pos
            counts["appends"] += 1
        elif roll < 0.55:
            avail = [p for p in range(1, head + 1) if p not in deleted]
            if avail:
                p = int(rng.choice(avail))
                out = svc.delete_with_cas(f"sd-{i}", p)
                assert out.status == "committed"
                deleted.add(p)
                counts["deletes"] += 1
        else:
            u = int(rng.integers(0, 12))
            v = int(rng.integers(0, 11))
            if v >= u:
                v += 1
            t0 = time.perf_counter()
            r = svc.predict(PredictionRequest(f"sp-{i}", "c", u, v, t + 1.0, k=4))
            dt = (time.perf_counter() - t0) * 1000.0
            if i < ops // 2:
                pred_lats_early.append(dt)
            else:
                pred_lats_late.append(dt)
            ora = dumb_replay(weights=w, num_nodes=12, memory_dim=4, raw_events=ora_raw, deleted_positions=deleted, head_position=head, top_k=4)
            if r.score != dumb_score(w, ora, u, v, t + 1.0, k=4):
                counts["stale"] += 1
            counts["preds"] += 1

        wal_p = Path(str(db) + "-wal")
        if wal_p.exists():
            wal_peak = max(wal_peak, wal_p.stat().st_size)
        pinned_peak = max(pinned_peak, svc._peak_pinned_bytes)

        if (i + 1) % 40 == 0:
            svc.close()
            svc = _open()
            svc.recover()
            svc.gc_unreferenced_blobs()
            svc.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            counts["crashes"] += 1
            ora = dumb_replay(weights=w, num_nodes=12, memory_dim=4, raw_events=ora_raw, deleted_positions=deleted, head_position=head, top_k=4)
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

    wal_end = Path(str(db) + "-wal").stat().st_size if Path(str(db) + "-wal").exists() else 0
    svc.close()
    return {
        "ops": ops,
        "counts": counts,
        "pred_p50_early_ms": float(np.percentile(pred_lats_early, 50)) if pred_lats_early else 0.0,
        "pred_p50_late_ms": float(np.percentile(pred_lats_late, 50)) if pred_lats_late else 0.0,
        "wal_peak_bytes": wal_peak,
        "wal_end_bytes": wal_end,
        "pinned_peak_bytes": pinned_peak,
        "passed": counts["stale"] == 0 and counts["digest_mismatches"] == 0,
    }


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mc = run_multiconn_contract(tmp)
        soak = run_durability_soak(tmp, ops=200)
    out = {"multi_connection_contract": mc, "durability_soak": soak}
    from experiments._safe_out import safe_output_path
    safe_output_path("soak_and_multiconn.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if (mc["passed"] and soak["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

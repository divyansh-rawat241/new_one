"""Part F1: Resolve C1 with genuine asynchronous subprocess SIGKILL during SQLite COMMIT.

Runs against fresh disposable DBs under run/agy_out/phase3/c1_tmp/ (does NOT touch original crash_matrix.json).
Verifies every single recovered DB matches standalone agy_oracle.dumb_replay with 0 leaks!
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from erasure.agy_oracle import canonical_full_state_digest, dumb_extract_weights, dumb_replay
from erasure.concurrency import ConcurrentErasureService
from erasure.toy import ToyKernel, make_kt_demo_stream


def _worker_commit_loop(db_path: str) -> None:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    svc = ConcurrentErasureService(
        db_path=db_path, weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )
    svc.recover()
    # Signal parent that commit is starting, then execute delete (WAL + synchronous=FULL)
    print("COMMITTING", flush=True)
    svc.delete("async-del-1", 1)
    print("COMMITTED", flush=True)
    svc.close()


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker_commit_loop(sys.argv[2])
        return 0

    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    ora_raw = [
        {"position": e.position, "event_id": e.event_id, "timestamp": e.timestamp, "source": e.source, "destination": e.destination, "features": e.features}
        for e in events
    ]
    ora_e0 = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions=set(), head_position=4, top_k=3)
    ora_e1 = dumb_replay(weights=weights, num_nodes=6, memory_dim=4, raw_events=ora_raw, deleted_positions={1}, head_position=4, top_k=3)
    dig0 = canonical_full_state_digest(ora_e0)
    dig1 = canonical_full_state_digest(ora_e1)

    outcomes: Counter[str] = Counter()
    invalid_count = 0
    trials = 16

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(trials):
            db = Path(tmpdir) / f"c1_{i}.sqlite"
            svc = ConcurrentErasureService(
                db_path=db, weights=weights, model_hash="m", config_hash="c",
                num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
            )
            svc.initialize_fixed_head(raw, anchor_cut=0)
            svc.close()

            proc = subprocess.Popen(
                [sys.executable, "-m", "experiments.agy_c1_async_commit", "--worker", str(db)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            assert proc.stdout is not None
            line = proc.stdout.readline().strip()
            if line == "COMMITTING":
                # Vary tiny kill delay across [0.0 .. 1.5ms] to straddle fsync/COMMIT boundary
                if i > 0:
                    time.sleep((i % 8) * 0.0002)
                proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=10)

            rsvc = ConcurrentErasureService(
                db_path=db, weights=weights, model_hash="m", config_hash="c",
                num_nodes=6, memory_dim=4, shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
            )
            v = rsvc.recover()
            rec = rsvc.conn.execute("SELECT * FROM receipts WHERE request_id = 'async-del-1'").fetchone()
            act = {
                "memories": [v._memories[n] for n in range(6)],
                "timestamps": [float(v._timestamps[n]) for n in range(6)],
                "neighbors": {
                    n: [
                        {"position": e[0], "event_id": e[1], "timestamp": e[2], "neighbor_id": e[3], "features": np.frombuffer(e[4], dtype=np.float32)}
                        for e in v._node_events_desc[n][:3]
                    ]
                    for n in range(6)
                },
            }
            dig = canonical_full_state_digest(act)
            clean = rsvc.audit_deletion_containment()["clean"]
            rsvc.close()

            if v.epoch == 0 and rec is None and dig == dig0 and clean:
                outcomes["old_valid"] += 1
            elif v.epoch == 1 and rec is not None and dig == dig1 and clean:
                outcomes["new_valid"] += 1
            else:
                invalid_count += 1
                outcomes["INVALID"] += 1

    out = {"trials": trials, "outcomes": dict(outcomes), "invalid_count": invalid_count, "passed": invalid_count == 0}
    from experiments._safe_out import safe_output_path
    out_path = safe_output_path("c1_async_commit.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if invalid_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

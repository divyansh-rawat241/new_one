"""Parent-sent SIGKILL at the before-COMMIT and after-COMMIT boundaries."""

from __future__ import annotations

import json
import selectors
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from erasure.agy_oracle import canonical_full_state_digest, dumb_extract_weights, dumb_replay
from erasure.concurrency import ConcurrentErasureService
from erasure.toy import ToyKernel, make_kt_demo_stream

_PHASES = {"before_sql_commit": 0, "after_commit_before_install": 1}


def _open_service(db_path: str | Path) -> ConcurrentErasureService:
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    return ConcurrentErasureService(
        db_path=db_path, weights=dumb_extract_weights(kernel),
        model_hash="m", config_hash="c", num_nodes=6, memory_dim=4,
        shard_size=2, horizon_h=4, budget_b=131072, top_k=3, policy="per_read",
    )


def _worker(db_path: str, phase: str) -> None:
    svc = _open_service(db_path)

    def pause(name: str, info: dict[str, Any]) -> None:
        if name == phase:
            print(phase, flush=True)
            sys.stdin.read(1)

    try:
        svc.hook = pause
        svc.recover()
        svc.delete("async-del-1", 1)
    finally:
        svc.close()


def _kill_at_phase(db_path: Path, phase: str) -> int:
    cmd = [sys.executable, "-m", "experiments.agy_c1_async_commit", "--worker", str(db_path), phase]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as proc:
        assert proc.stdout is not None
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=15):
                    raise TimeoutError(f"Worker did not reach {phase}")
                if proc.stdout.readline().strip() != phase:
                    raise RuntimeError(f"Worker exited before reaching {phase}")
            proc.send_signal(signal.SIGKILL)
            return proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)


def run_commit_boundary_trials(trials: int = 16) -> dict[str, Any]:
    if trials < len(_PHASES):
        raise ValueError("Run at least one trial on each side of COMMIT")
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    weights = dumb_extract_weights(kernel)
    events, _, _ = make_kt_demo_stream(feature_dim=4)
    raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]
    oracle_events = [
        dict(position=e.position, event_id=e.event_id, timestamp=e.timestamp, source=e.source,
             destination=e.destination, features=e.features)
        for e in events
    ]
    expected = {
        epoch: canonical_full_state_digest(dumb_replay(
            weights=weights, num_nodes=6, memory_dim=4, raw_events=oracle_events,
            deleted_positions={1} if epoch else set(), head_position=4, top_k=3,
        ))
        for epoch in _PHASES.values()
    }

    outcomes: Counter[str] = Counter()
    return_codes: Counter[int] = Counter()
    with tempfile.TemporaryDirectory() as directory:
        for trial in range(trials):
            phase = tuple(_PHASES)[trial % len(_PHASES)]
            epoch = _PHASES[phase]
            db_path = Path(directory) / f"commit-{trial}.sqlite"
            service = _open_service(db_path)
            try:
                service.initialize_fixed_head(raw)
            finally:
                service.close()

            code = _kill_at_phase(db_path, phase)
            return_codes[code] += 1
            service = _open_service(db_path)
            try:
                view = service.recover()
                receipt = service.store.get_receipt("async-del-1")
                tombstone = service.store.get_tombstone_epoch(1)
                snapshot = {
                    "memories": view._memories,
                    "timestamps": view._timestamps,
                    "neighbors": {
                        node: [
                            dict(position=e.position, event_id=e.event_id, timestamp=e.timestamp,
                                 neighbor_id=e.neighbor_id, features=np.asarray(e.features))
                            for e in view.neighbor_entries(node, 3)
                        ]
                        for node in range(6)
                    },
                }
                valid = (
                    code == -signal.SIGKILL and (view.head_position, view.epoch) == (4, epoch)
                    and canonical_full_state_digest(snapshot) == expected[epoch]
                    and service.audit_deletion_containment()["clean"]
                    and service.store.measure_budget().within_budget
                )
                if epoch:
                    retry = service.delete("async-del-1", 1)
                    valid = (
                        valid and receipt is not None and receipt[0].epoch == epoch and tombstone == epoch
                        and retry.status == "already-committed-same-id" and retry.epoch == epoch
                    )
                else:
                    valid = valid and receipt is None and tombstone is None
                outcome = ("new_valid" if epoch else "old_valid") if valid else "INVALID"
                outcomes[outcome] += 1
            finally:
                service.close()

    return {
        "engine": "unified_SQLiteStore_ConcurrentErasureService",
        "trials": trials, "outcomes": dict(outcomes), "return_codes": dict(return_codes),
        "fault_points": list(_PHASES), "invalid_count": outcomes["INVALID"], "passed": outcomes["INVALID"] == 0,
    }


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], sys.argv[3])
        return 0
    from experiments._safe_out import safe_output_path

    out = run_commit_boundary_trials()
    safe_output_path("c1_async_commit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

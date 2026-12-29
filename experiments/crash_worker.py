"""Child subprocess worker for real SIGKILL fault injection tests."""

from __future__ import annotations

import json
import os
import random
import signal
import sys
import time
from typing import Any

from erasure.service import ErasureService
from erasure.tgn import FrozenTGNKernel
from erasure.toy import ToyKernel
from erasure.types import RequestConflictError, ServiceConfig


def _make_fault_hook(fault_point: str | None, jitter_ms: float | None = None):
    if fault_point is None:
        return None

    def _hook(stage: str) -> None:
        if stage != fault_point:
            return
        if stage == "during_commit" and jitter_ms is not None:
            # Small jitter around COMMIT boundary for unsynchronized kill trials
            time.sleep(max(0.0, jitter_ms / 1000.0))
        print(json.dumps({"event": "fault_hit", "stage": stage}), flush=True)
        os.kill(os.getpid(), signal.SIGKILL)

    return _hook


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"event": "error", "error": "missing json arg"}), flush=True)
        return 2
    spec: dict[str, Any] = json.loads(sys.argv[1])
    db_path = spec["db_path"]
    action = spec["action"]
    fault_point = spec.get("fault_point")
    jitter_ms = spec.get("jitter_ms")
    hook = _make_fault_hook(fault_point, jitter_ms)

    model_path = spec.get("model_path")
    if model_path:
        kernel = FrozenTGNKernel.load(model_path)
    else:
        kernel = ToyKernel(
            memory_dim=int(spec.get("memory_dim", 4)),
            feature_dim=int(spec.get("feature_dim", 4)),
            seed=int(spec.get("seed", 7)),
        )

    from erasure.store import SQLiteStore

    store = SQLiteStore(db_path)
    st = store.get_service_state()
    store.close()

    cfg = ServiceConfig(
        model_id=st.model_id,
        policy=spec.get("policy", st.policy),
        num_nodes=st.num_nodes,
        memory_dim=st.memory_dim,
        feature_dim=kernel.feature_dim,
        horizon_h=int(spec.get("horizon_h", st.horizon_h)),
        budget_b=int(spec.get("budget_b", st.budget_b)),
        shard_size=int(spec.get("shard_size", st.shard_size)),
        checkpoint_interval=int(spec.get("checkpoint_interval", st.checkpoint_interval)),
        anchor_rollover_chunk=int(spec.get("anchor_rollover_chunk", st.anchor_rollover_chunk)),
        top_k=int(spec.get("top_k", st.top_k)),
        work_limit=int(spec.get("work_limit", st.work_limit)),
        retry_ttl_epochs=st.retry_ttl_epochs,
        codec_version=st.codec_version,
        journal_index_enabled=bool(spec.get("journal_index_enabled", st.journal_index_enabled)),
    )

    if action == "recover_only":
        svc, report = ErasureService.create_or_open(db_path, kernel, cfg, fault_hook=hook)
        print(
            json.dumps(
                {
                    "event": "recovered",
                    "head": report.head_position,
                    "epoch": report.active_epoch,
                    "loaded_cut": report.loaded_cut,
                    "replayed_events": report.replayed_events,
                }
            ),
            flush=True,
        )
        svc.close()
        return 0

    if action == "delete":
        svc, _ = ErasureService.create_or_open(db_path, kernel, cfg, fault_hook=hook)
        try:
            res = svc.delete(spec["request_id"], spec["event_ids"])
            print(
                json.dumps(
                    {
                        "event": "reply",
                        "receipt": res.receipt.to_dict(),
                        "replayed_receipt": res.replayed_receipt,
                    }
                ),
                flush=True,
            )
            if fault_point == "after_ack":
                # Keep alive briefly so parent can send SIGKILL after reading reply
                time.sleep(2.0)
        except RequestConflictError as exc:
            print(json.dumps({"event": "conflict", "error": str(exc)}), flush=True)
            return 3
        finally:
            svc.close()
        return 0

    print(json.dumps({"event": "error", "error": f"unknown action {action}"}), flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Interleaved append/delete/anchor-rollover/restart lifecycle and CLI end-to-end tests."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_random_stream
from erasure.types import DURABLE_POLICIES, Probe, ServiceConfig


@pytest.mark.parametrize("policy", DURABLE_POLICIES)
def test_interleaved_append_delete_rollover_and_restart(tmp_path, policy: str) -> None:
    """Interleave appends, deletions, periodic checkpoints, anchor rollovers, and restarts."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=29)
    num_nodes = 14
    all_events = make_random_stream(
        num_nodes=num_nodes, num_events=45, feature_dim=4, seed=77, allow_ties=True
    )
    prefix = all_events[:5]
    # Re-index prefix to <= 0
    from erasure.types import Event
    prefix_events = [
        Event(i - 4, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=False)
        for i, e in enumerate(prefix)
    ]
    post_events = [
        Event(i + 1, e.event_id, e.timestamp, e.source, e.destination, e.features, is_post_deploy=True)
        for i, e in enumerate(all_events[5:])
    ]

    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy=policy,
        num_nodes=num_nodes,
        memory_dim=4,
        feature_dim=4,
        horizon_h=12,
        budget_b=262144,
        shard_size=3,
        checkpoint_interval=4,
        anchor_rollover_chunk=3,
        top_k=4,
    )
    db = tmp_path / f"interleaved_{policy}.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg, prefix_events=prefix_events)
    deleted_ids: set[str] = set()
    probes = [Probe(0, 1, 500.0), Probe(4, 9, 500.0), Probe(10, 13, 500.0)]

    req_counter = 0
    for idx, ev in enumerate(post_events, start=1):
        svc.append(
            event_id=ev.event_id,
            timestamp=ev.timestamp,
            source=ev.source,
            destination=ev.destination,
            features=ev.features,
        )
        # Periodically delete an event near the start and near the end of the active window
        if idx in (8, 16, 24, 32, 40):
            target_idx = max(0, idx - 10)  # inside H=12
            target_ev = post_events[target_idx]
            if target_ev.event_id not in deleted_ids:
                req_counter += 1
                res = svc.delete(f"il-del-{req_counter}", target_ev.event_id)
                assert res.receipt.status == "deleted"
                deleted_ids.add(target_ev.event_id)

            # Restart halfway through the stream
            svc.close()
            svc, _ = ErasureService.create_or_open(db, kernel, cfg)

            ora = replay_oracle(
                kernel,
                num_nodes=num_nodes,
                prefix_events=prefix_events,
                post_events=post_events,
                deleted_ids=deleted_ids,
                head_position=idx,
                top_k=4,
                probes=probes,
            )
            cmp = compare_states(svc.snapshot_state(probes), ora)
            assert cmp.exact_match, f"{policy} at W={idx}: {cmp.details}"

    assert svc.anchor_cut > 0
    assert svc.anchor_cut <= len(post_events) - cfg.horizon_h
    svc.close()


def test_cli_end_to_end_lifecycle(tmp_path) -> None:
    import os
    db = str(tmp_path / "cli_e2e.sqlite")
    env = {**os.environ, "PYTHONPATH": f"src{os.pathsep}."}

    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "erasure.cli", *args],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )

    assert _run("init", "--db", db, "--policy", "sparse_selective", "--num-nodes", "6", "--horizon", "10", "--budget", "65536").returncode == 0
    assert _run("ingest", "--db", db, "--event-id", "e1", "--timestamp", "1.0", "--source", "0", "--destination", "1", "--features", "1.5,-0.5,0.2,0.8").returncode == 0
    assert _run("ingest", "--db", db, "--event-id", "e2", "--timestamp", "2.0", "--source", "1", "--destination", "2", "--features", "0.1,0.2,0.3,0.4").returncode == 0

    p_before = json.loads(_run("predict", "--db", db, "--source", "0", "--destination", "2", "--timestamp", "3.0").stdout)
    d1 = _run("delete", "--db", db, "--request-id", "cli-req-1", "--event-ids", "e1")
    assert d1.returncode == 0
    r1 = json.loads(d1.stdout)
    assert r1["status"] == "deleted" and r1["epoch"] == 1 and r1["head"] == 2

    # Idempotent retry
    d1_retry = _run("delete", "--db", db, "--request-id", "cli-req-1", "--event-ids", "e1")
    assert d1_retry.returncode == 0
    assert json.loads(d1_retry.stdout) == r1

    # Conflicting request_id
    d1_conflict = _run("delete", "--db", db, "--request-id", "cli-req-1", "--event-ids", "e2")
    assert d1_conflict.returncode == 3
    assert json.loads(d1_conflict.stdout)["status"] == "conflict"

    p_after = json.loads(_run("predict", "--db", db, "--source", "0", "--destination", "2", "--timestamp", "3.0").stdout)
    assert p_after["score"] != p_before["score"]

    rec = _run("recover", "--db", db)
    assert rec.returncode == 0
    assert json.loads(rec.stdout)["epoch"] == 1

    st = _run("status", "--db", db)
    assert st.returncode == 0
    st_json = json.loads(st.stdout)
    assert st_json["wal_mode"] == "wal" and st_json["synchronous"] == 2

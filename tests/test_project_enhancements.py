"""Tests for project enhancements: cross-platform demo, CLI verify/edge-type, and multi-hop ErasureService."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from erasure._proc import HAS_SIGKILL, WINDOWS_HARD_EXIT_CODE, is_hard_killed
from erasure.demo import run_demo
from erasure.replay import compare_states
from erasure.service import ErasureService
from erasure.store import SQLiteStore
from erasure.tgn_multihop import MultiHopFrozenTGNKernel, MultiHopTGNModule
from erasure.types import Event, Probe, ServiceConfig


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": f"src{os.pathsep}."}
    return subprocess.run(
        [sys.executable, "-m", "erasure.cli", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_is_hard_killed_platform_contract() -> None:
    if HAS_SIGKILL:
        import signal

        assert is_hard_killed(-signal.SIGKILL)
        assert not is_hard_killed(0)
        assert not is_hard_killed(1)
    else:
        assert is_hard_killed(WINDOWS_HARD_EXIT_CODE)
        assert is_hard_killed(1, parent_initiated=True)
        assert not is_hard_killed(1, parent_initiated=False)
        assert not is_hard_killed(0)
    assert not is_hard_killed(None)


def test_cross_platform_demo_runs_and_recovers_exact(tmp_path) -> None:
    db_path = tmp_path / "demo.sqlite"
    summary = run_demo(db_path=db_path, policy="sparse_selective")
    assert summary["unsafe_control"]["live_exact_match_oracle"] is True
    assert summary["unsafe_control"]["resurrected"] is True
    assert summary["transactional_recovery"]["killed_after_commit_before_reply"] is True
    assert summary["transactional_recovery"]["after_restart_exact_match_oracle"] is True
    assert summary["transactional_recovery"]["after_restart_max_score_diff"] == 0.0
    assert summary["transactional_recovery"]["retry_receipt"]["status"] == "deleted"


def test_cli_verify_and_edge_type_roundtrip(tmp_path) -> None:
    db = str(tmp_path / "cli_enh.sqlite")
    r_init = _run_cli(
        "init", "--db", db, "--policy", "sparse_selective",
        "--num-nodes", "6", "--horizon", "10", "--budget", "65536",
    )
    assert r_init.returncode == 0, r_init.stderr

    r_ing1 = _run_cli(
        "ingest", "--db", db, "--event-id", "e1", "--timestamp", "1.0",
        "--source", "0", "--destination", "1", "--features", "1,0,0,0",
        "--edge-type", "click",
    )
    assert r_ing1.returncode == 0, r_ing1.stderr
    assert json.loads(r_ing1.stdout)["edge_type"] == "click"

    r_ing2 = _run_cli(
        "ingest", "--db", db, "--event-id", "e2", "--timestamp", "2.0",
        "--source", "1", "--destination", "2", "--features", "0,1,0,0",
        "--edge-type", "reply",
    )
    assert r_ing2.returncode == 0, r_ing2.stderr

    r_pred_all = _run_cli(
        "predict", "--db", db, "--source", "0", "--destination", "1",
        "--timestamp", "3.0", "--edge-type", "all",
    )
    r_pred_click = _run_cli(
        "predict", "--db", db, "--source", "0", "--destination", "1",
        "--timestamp", "3.0", "--edge-type", "click",
    )
    r_pred_reply = _run_cli(
        "predict", "--db", db, "--source", "0", "--destination", "1",
        "--timestamp", "3.0", "--edge-type", "reply",
    )
    assert r_pred_all.returncode == 0 and r_pred_click.returncode == 0 and r_pred_reply.returncode == 0
    s_all = json.loads(r_pred_all.stdout)["score"]
    s_click = json.loads(r_pred_click.stdout)["score"]
    s_reply = json.loads(r_pred_reply.stdout)["score"]
    assert s_all != s_reply
    assert s_click != s_reply

    r_del = _run_cli("delete", "--db", db, "--request-id", "del-1", "--event-ids", "e1")
    assert r_del.returncode == 0, r_del.stderr

    r_ver = _run_cli("verify", "--db", db)
    assert r_ver.returncode == 0, r_ver.stdout + r_ver.stderr
    ver_payload = json.loads(r_ver.stdout)
    assert ver_payload["all_ok"] is True
    assert ver_payload["sqlite_integrity"] == ["ok"]
    assert ver_payload["budget_audit"]["exact_match"] is True
    assert ver_payload["containment_audit"]["clean"] is True
    assert ver_payload["containment_audit"]["tombstone_count"] == 1

    # Tamper with stored byte_length metadata -> verify must detect and exit non-zero
    store = SQLiteStore(db)
    store.begin()
    store.conn.execute("UPDATE fragments SET byte_length = byte_length - 1 WHERE rowid = (SELECT rowid FROM fragments LIMIT 1)")
    store.commit()
    store.close()

    r_ver_bad = _run_cli("verify", "--db", db)
    assert r_ver_bad.returncode == 1
    bad_payload = json.loads(r_ver_bad.stdout)
    assert bad_payload["all_ok"] is False
    assert bad_payload["budget_audit"]["undercount_detected"] is True


def test_erasure_service_multihop_predict_snapshot_and_verify(tmp_path) -> None:
    module = MultiHopTGNModule(
        raw_feature_dim=4,
        proj_feat_dim=8,
        memory_dim=8,
        time_dim=8,
        attn_dim=8,
        hidden_dim=16,
        num_heads=2,
        num_layers=2,
    )
    kernel = MultiHopFrozenTGNKernel(module, model_id="mh-svc-test")
    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy="sparse_selective",
        num_nodes=6,
        memory_dim=8,
        feature_dim=4,
        horizon_h=10,
        budget_b=262144,
        shard_size=2,
        checkpoint_interval=2,
        anchor_rollover_chunk=10,
        top_k=3,
    )
    db = tmp_path / "mh_svc.sqlite"
    svc, _ = ErasureService.create_or_open(db, kernel, cfg)
    edges = [
        ("e1", 1.0, 0, 1, np.array([1, 0, 0, 0], dtype=np.float32)),
        ("e2", 2.0, 1, 2, np.array([0, 1, 0, 0], dtype=np.float32)),
        ("e3", 3.0, 2, 3, np.array([0, 0, 1, 0], dtype=np.float32)),
        ("e4", 4.0, 4, 5, np.array([0, 0, 0, 1], dtype=np.float32)),
    ]
    for eid, ts, u, v, feat in edges:
        svc.append(event_id=eid, timestamp=ts, source=u, destination=v, features=feat)

    # predict() must agree identically with snapshot_state() using L=2 attention (not 0-hop fallback)
    probe = Probe(0, 3, 5.0)
    pred_score = svc.predict(probe.source, probe.destination, probe.timestamp)
    snap = svc.snapshot_state([probe])
    assert pred_score == pytest.approx(snap.probe_scores[(0, 3, 5.0)], abs=0.0)

    # Deleting 2-hop neighbor edge e3 must change score(0, 3) when L=2 attention is actually invoked
    svc.delete("mh-del-1", "e3")
    after_score = svc.predict(probe.source, probe.destination, probe.timestamp)
    assert after_score != pred_score

    # Verify full integrity helper via ErasureService
    check = svc.verify_integrity()
    assert check["all_ok"] is True
    assert check["sqlite_integrity"] == ["ok"]
    assert check["budget_audit"]["exact_match"] is True
    assert check["containment_audit"]["clean"] is True
    svc.close()

    # Reopen and ensure exact state recovery
    svc2, _ = ErasureService.create_or_open(db, kernel, cfg)
    snap2 = svc2.snapshot_state([probe])
    assert snap2.probe_scores[(0, 3, 5.0)] == pytest.approx(after_score, abs=0.0)
    cmp = compare_states(snap2, svc2.snapshot_state([probe]))
    assert cmp.exact_match
    svc2.close()

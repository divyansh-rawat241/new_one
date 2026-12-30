"""Regression tests covering Milestone 1–3 engineering improvements."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from erasure.agy_oracle import dumb_extract_weights
from erasure.concurrency import ConcurrentErasureService
from erasure.dashboard_data import (
    compare_all_policies,
    compute_forward_dependency_region,
    list_demo_events,
    render_temporal_graph_figure,
    run_dashboard_scenario,
)
from erasure.kernels import inspect_checkpoint_kind, load_kernel
from erasure.showcase import run_showcase
from erasure.store import SQLiteStore
from erasure.tgn import FrozenTGNKernel, TGNModule
from erasure.tgn_attn import ProperFrozenTGNKernel, ProperTGNModule
from erasure.tgn_multihop import MultiHopFrozenTGNKernel, MultiHopTGNModule
from erasure.toy import ToyKernel, make_kt_demo_stream
from erasure.types import DURABLE_POLICIES, IncompatibleModelError, RecoveryError, ServiceConfig


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": f"src{os.pathsep}."}
    return subprocess.run(
        [sys.executable, "-m", "erasure.cli", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_unified_kernel_loader_all_formats_and_errors(tmp_path) -> None:
    # Default None -> ToyKernel
    assert isinstance(load_kernel(None), ToyKernel)

    # Missing path -> FileNotFoundError with actionable hint
    with pytest.raises(FileNotFoundError, match="Model checkpoint not found"):
        load_kernel(tmp_path / "missing.pt")

    # Base FrozenTGNKernel
    base_k = FrozenTGNKernel(TGNModule(memory_dim=8, feature_dim=4), model_id="base-rt")
    base_p = tmp_path / "base.pt"
    base_k.save(base_p)
    assert inspect_checkpoint_kind(base_p.read_bytes()) == "tgn_base"
    assert isinstance(load_kernel(base_p), FrozenTGNKernel)

    # 1-hop ProperFrozenTGNKernel (TGN-A)
    attn_k = ProperFrozenTGNKernel(
        ProperTGNModule(
            raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
            msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, dropout=0.0,
        ),
        model_id="attn-rt",
    )
    attn_p = tmp_path / "attn.pt"
    attn_k.save(attn_p)
    assert inspect_checkpoint_kind(attn_p.read_bytes()) == "tgn_attn"
    loaded_attn = load_kernel(attn_p)
    assert isinstance(loaded_attn, ProperFrozenTGNKernel)
    assert loaded_attn.model_id == "attn-rt"

    # 2-hop MultiHopFrozenTGNKernel
    mh_k = MultiHopFrozenTGNKernel(
        MultiHopTGNModule(
            raw_feature_dim=4, proj_feat_dim=8, memory_dim=8, time_dim=4,
            msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=2, num_layers=2, dropout=0.0,
        ),
        model_id="mh-rt",
    )
    mh_p = tmp_path / "mh.pt"
    mh_k.save(mh_p)
    assert inspect_checkpoint_kind(mh_p.read_bytes()) == "multihop_tgn_attn"
    loaded_mh = load_kernel(mh_p)
    assert isinstance(loaded_mh, MultiHopFrozenTGNKernel)
    assert loaded_mh.num_layers == 2

    # Corrupt bytes -> IncompatibleModelError
    bad_p = tmp_path / "bad.pt"
    bad_p.write_bytes(b"not-a-torch-checkpoint")
    with pytest.raises(IncompatibleModelError):
        load_kernel(bad_p)


def test_shard_overrides_match_full_write_and_preserve_budget(tmp_path) -> None:
    kernel = ToyKernel(memory_dim=8, feature_dim=4, seed=13)
    w = dumb_extract_weights(kernel)
    rng = np.random.default_rng(19)
    db = tmp_path / "shard_patch.sqlite"
    svc = ConcurrentErasureService(
        db_path=db, weights=w, model_hash="m", config_hash="c",
        num_nodes=24, memory_dim=8, shard_size=4,
        horizon_h=20, budget_b=262144, top_k=3, continuous_ingestion=True,
    )
    svc.initialize_fixed_head([], anchor_cut=0)
    for i in range(1, 25):
        u = int(rng.integers(0, 24))
        v = (u + 1 + int(rng.integers(0, 23))) % 24
        svc.append(
            event_id=f"sp-{i:03d}", timestamp=float(i), source=u, destination=v,
            features=rng.normal(size=4).astype(np.float32),
        )
    before_mem = svc._active_view._memories.copy()
    before_ts = svc._active_view._timestamps.copy()
    audit = svc.store.verify_budget_accounting(262144)
    assert audit["exact_match"] is True
    assert audit["within_budget_raw"] is True
    svc.close()

    # Reopen and verify recovered snapshot matches pre-close memories bitwise
    svc2 = ConcurrentErasureService(
        db_path=db, weights=w, model_hash="m", config_hash="c",
        num_nodes=24, memory_dim=8, shard_size=4,
        horizon_h=20, budget_b=262144, top_k=3, continuous_ingestion=True,
    )
    view = svc2.recover()
    assert np.array_equal(view._memories, before_mem)
    assert np.array_equal(view._timestamps, before_ts)
    svc2.close()


def test_write_snapshot_manifest_rejects_missing_non_reused_shard(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "missing_ov.sqlite")
    cfg = ServiceConfig(
        model_id="m", policy="sparse_selective", num_nodes=4, memory_dim=4,
        feature_dim=4, horizon_h=4, budget_b=65536, shard_size=2,
    )
    store.begin()
    with pytest.raises(ValueError, match="Missing memories/timestamps"):
        store.write_snapshot_manifest(
            cut=1, epoch=0, kind="head", memories=None, timestamps=None, config=cfg,
            reuse_fragment_map={}, shard_overrides={},
        )
    store.rollback()
    store.close()


def test_showcase_python_and_cli_report_export(tmp_path) -> None:
    report = run_showcase(policy="sparse_selective", compare_policies=True)
    assert report["all_checks_passed"] is True
    assert report["recovery"]["exact_match_oracle"] is True
    assert report["integrity"]["all_ok"] is True
    assert len(report["policy_comparison"]) == len(DURABLE_POLICIES)
    assert all(r["exact_match"] for r in report["policy_comparison"])

    out_path = tmp_path / "showcase_report.json"
    res = _run_cli("showcase", "--policy", "dense_journal", "--output-report", str(out_path))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "RESULT: PASS" in res.stdout
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["config"]["policy"] == "dense_journal"
    assert saved["all_checks_passed"] is True


def test_dashboard_backend_helpers_and_app_syntax() -> None:
    evs = list_demo_events()
    assert len(evs) == 4
    raw_events, target, _ = make_kt_demo_stream(feature_dim=4)
    dep = compute_forward_dependency_region(raw_events, target.event_id)
    assert dep["reusable_edge_ids"] == ["ev-0003-XY"]
    assert len(dep["affected_nodes"]) == 4

    scenario = run_dashboard_scenario(policy="sparse_selective", target_event_id=target.event_id)
    assert scenario["overview"]["integrity_ok"] is True
    assert scenario["overview"]["event_count"] == 3
    assert scenario["metrics"]["exact_match"] is True
    assert len(scenario["lifecycle"]) == 8

    fig = render_temporal_graph_figure(scenario)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)

    rows = compare_all_policies(target_event_id=target.event_id)
    assert {r["policy"] for r in rows} == set(DURABLE_POLICIES)
    assert all(r["exact_match"] and r["integrity_ok"] for r in rows)

    # Verify app.py parses cleanly even in environments without Streamlit installed.
    app_src = Path("app.py").read_text(encoding="utf-8")
    tree = ast.parse(app_src, filename="app.py")
    assert tree is not None


def test_cli_validation_errors(tmp_path) -> None:
    db = str(tmp_path / "val.sqlite")
    assert _run_cli("init", "--db", db, "--policy", "sparse_selective").returncode == 0
    assert _run_cli(
        "ingest", "--db", db, "--event-id", "e1", "--timestamp", "1.0",
        "--source", "0", "--destination", "1", "--features", "1,0,0,0",
    ).returncode == 0
    assert _run_cli(
        "ingest", "--db", db, "--event-id", "e2", "--timestamp", "2.0",
        "--source", "1", "--destination", "2", "--features", "0,1,0,0",
    ).returncode == 0
    assert _run_cli("delete", "--db", db, "--request-id", "r1", "--event-ids", "e1").returncode == 0
    # Reusing request_id with a different target set must fail with exit code 3 (conflict).
    conflict = _run_cli("delete", "--db", db, "--request-id", "r1", "--event-ids", "e2")
    assert conflict.returncode == 3
    assert json.loads(conflict.stdout)["status"] == "conflict"
    # Unknown policy rejected by argparse
    bad_pol = _run_cli("init", "--db", str(tmp_path / "bad.sqlite"), "--policy", "nonexistent")
    assert bad_pol.returncode != 0

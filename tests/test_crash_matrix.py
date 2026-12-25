"""Integration tests for the resurrection demo and full subprocess crash matrix."""

from __future__ import annotations

from erasure.demo import run_demo
from experiments.crash_matrix import run_crash_matrix


def test_vertical_slice_demo_resurrection_and_safe_recovery(tmp_path) -> None:
    summary = run_demo(db_path=tmp_path / "demo.sqlite", policy="sparse_selective")
    assert summary["unsafe_control"]["live_exact_match_oracle"] is True
    assert summary["unsafe_control"]["resurrected"] is True
    assert summary["unsafe_control"]["after_restart_exact_match_oracle"] is False
    assert summary["transactional_recovery"]["killed_after_commit_before_reply"] is True
    assert summary["transactional_recovery"]["after_restart_exact_match_oracle"] is True
    assert summary["transactional_recovery"]["after_restart_memory_mismatches"] == 0
    assert summary["transactional_recovery"]["after_restart_max_score_diff"] == 0.0


def test_full_subprocess_crash_matrix() -> None:
    results = run_crash_matrix(commit_trials=2)
    failed = [r for r in results if not r.passed]
    assert not failed, f"Failed crash cases: {failed}"

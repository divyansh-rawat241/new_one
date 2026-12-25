"""Phase 8 verification tests: archive overwrite protection and safe rerun defaults."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from experiments._safe_out import safe_output_path


def test_safe_output_path_defaults_away_from_archives() -> None:
    p = safe_output_path("probe_test.json", argv=[])
    assert "run/agy_out/reruns" in str(p).replace("\\", "/")
    assert "/phase" not in str(p).replace("\\", "/")


def test_safe_output_path_refuses_to_overwrite_protected_archive() -> None:
    # c1_async_commit.json already exists inside run/agy_out/phase3/
    assert Path("run/agy_out/phase3/c1_async_commit.json").exists()
    with pytest.raises(FileExistsError):
        safe_output_path("c1_async_commit.json", argv=["--output-dir", "run/agy_out/phase3"])
    assert Path("run/agy_out/phase4/model_check_p4.json").exists()
    with pytest.raises(FileExistsError):
        safe_output_path("model_check_p4.json", argv=["--output-dir", "run/agy_out/phase4"])


def test_appendix_model_checker_twice_preserves_archived_checksums() -> None:
    """Running agy_model_check_p4 twice writes to reruns/ and leaves phase4/ byte-identical."""
    p4_before = Path("run/agy_out/phase4/model_check_p4.json").read_bytes()
    for _ in range(2):
        rc = subprocess.call(
            [sys.executable, "-m", "experiments.agy_model_check_p4"],
            env={**__import__("os").environ, "PYTHONPATH": "src:."},
        )
        assert rc == 0
    assert Path("run/agy_out/phase4/model_check_p4.json").read_bytes() == p4_before
    assert Path("run/agy_out/reruns/model_check_p4.json").exists()

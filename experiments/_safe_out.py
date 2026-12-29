"""Safe output-path helper preventing appendix scripts from overwriting archived phase artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

_PROTECTED_SUBDIRS = (
    "archive_original",
    "phase2",
    "phase3",
    "phase4",
    "phase5",
    "phase6",
    "phase7",
    "phase8",
    "phase9",
    "phase10",
    "phase11_remediation",
)


def safe_output_path(filename: str, *, default_dir: str = "run/agy_out/reruns", argv: list[str] | None = None) -> Path:
    """Parse optional --output-dir and return a safe writable output path.

    Defaults to ``run/agy_out/reruns/<filename>`` so running any experiment script
    with no arguments never overwrites archived files under ``run/agy_out/phase*``
    or ``run/archive_original/``. If ``--output-dir`` points to an existing file
    inside a protected archive directory, raises ``FileExistsError``.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=str, default=default_dir)
    args, _ = parser.parse_known_args(argv)
    out_dir = Path(args.output_dir)
    out_path = out_dir / filename
    resolved_str = str(out_path).replace("\\", "/")
    if out_path.exists():
        for tag in _PROTECTED_SUBDIRS:
            if f"/{tag}/" in resolved_str or resolved_str.startswith(f"run/{tag}/"):
                raise FileExistsError(
                    f"Refusing to overwrite protected archived artifact: {out_path}. "
                    "Pass --output-dir run/agy_out/reruns (default) or another directory."
                )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_path

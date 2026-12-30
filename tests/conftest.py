"""Shared pytest configuration, optional-dataset detection, and test marker classification."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKIPEDIA_CSV = REPO_ROOT / "data" / "wikipedia.csv"
HAS_WIKIPEDIA = WIKIPEDIA_CSV.exists()

# File-level classification for concise, accurate marker selection without
# cluttering every historical test function with boilerplate decorators.
_SLOW_TEST_NAMES = {
    "test_scaled_fuzz_5000_cases_with_crash_injection",
    "test_full_subprocess_crash_matrix",
    "test_2500_case_fuzz_and_double_crash_recovery",
    "test_1000_case_fuzz_against_independent_oracle",
}

_CRASH_FILES = {
    "test_crash_matrix.py",
}

_CRASH_TEST_NAMES = {
    "test_parent_kill_during_fallback_recovery_then_reopen",
    "test_cross_platform_demo_runs_and_recovers_exact",
    "test_scaled_fuzz_5000_cases_with_crash_injection",
    "test_2500_case_fuzz_and_double_crash_recovery",
    "test_cli_cl38_checks_both_epochs_and_rejects_missing_or_mislabeled_replies",
    "test_cl38_checks_both_epochs_and_rejects_missing_or_mislabeled_replies",
}

_UNIT_FILES = {
    "test_store_budget.py",
    "test_toy_oracle.py",
    "test_gate1_ml.py",
    "test_agy_phase10.py",
    "test_agy_phase9.py",
}

_UNIT_TEST_NAMES = {
    "test_is_hard_killed_platform_contract",
    "test_historical_negative_sampling_prefers_user_history_and_avoids_collisions",
    "test_per_head_attention_weights_and_base_tgn_empty_nbr_mem_tokens",
    "test_audit_jodie_csv_malformed_row_synthetic",
    "test_cross_process_cache_key_immutability_and_stale_rejection",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        filename = Path(str(item.fspath)).name
        name = item.originalname or item.name

        if name in _SLOW_TEST_NAMES:
            item.add_marker(pytest.mark.slow)
        if filename in _CRASH_FILES or name in _CRASH_TEST_NAMES:
            item.add_marker(pytest.mark.crash)

        has_explicit_scope = any(
            item.get_closest_marker(m) is not None for m in ("unit", "integration")
        )
        if not has_explicit_scope:
            if filename in _UNIT_FILES or name in _UNIT_TEST_NAMES:
                item.add_marker(pytest.mark.unit)
            else:
                item.add_marker(pytest.mark.integration)

        if item.get_closest_marker("requires_wikipedia") is not None and not HAS_WIKIPEDIA:
            item.add_marker(
                pytest.mark.skip(
                    reason="Optional dataset data/wikipedia.csv not present (see docs/testing.md)."
                )
            )

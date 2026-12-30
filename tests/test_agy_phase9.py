"""Phase 9 regression tests: heterogeneous edge_type filtering, absence cutoff validation, GRU state erasure."""

from __future__ import annotations

import numpy as np

import pytest

from experiments.agy_phase9_het_and_falsify import run_part_b_heterogeneous, run_part_d_falsification


def test_heterogeneous_edge_type_validation_and_absence_cutoff() -> None:
    res = run_part_b_heterogeneous()
    assert res["passed"] is True
    assert res["follow_query_invalidated"] is True
    assert res["mention_query_preserved"] is True
    assert res["refill_follow_pos"] == 1
    assert res["refill_mention_pos"] == 2
    assert res["absence_reply_preserved_on_follow_del"] is True
    assert res["absence_reply_invalidated_on_reply_add"] is True
    assert res["absence_causes"] == ["absence"]
    assert res["strata"]["unrelated"]["retry_rate"] == 0.0
    assert res["strata"]["alternating"]["retry_rate"] == 0.5
    assert res["strata"]["all_affected"]["retry_rate"] == 1.0


def test_gru_state_erasure_and_simultaneous_ties_core() -> None:
    """Fresh-clone check: GRU state erasure, bitwise erasure, and tie-breaking without wikipedia.csv."""
    d = run_part_d_falsification(include_wikipedia=False)
    assert d["D1_gru_ablation"]["gru_state_matters_for_erasure"] is True
    assert d["D2_state_erasure"]["exact_bitwise_state_erasure"] is True
    assert d["D5_tie_breaking"]["order_preserved_for_survivor"] is True


@pytest.mark.requires_wikipedia
def test_gru_state_erasure_and_simultaneous_ties() -> None:
    d = run_part_d_falsification(include_wikipedia=True)
    assert d["D1_gru_ablation"]["gru_state_matters_for_erasure"] is True
    assert d["D2_state_erasure"]["exact_bitwise_state_erasure"] is True
    assert d["D5_tie_breaking"]["order_preserved_for_survivor"] is True
    assert d["D6_realistic_affected_frac"]["wikipedia_600_H120"]["below_75pct_breakeven_on_mean_actual"] is True

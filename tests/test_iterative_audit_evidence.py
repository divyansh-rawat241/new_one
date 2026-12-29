from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from erasure.concurrency import PredictionResponse
from erasure.replay import compare_states
from erasure.types import Event, NeighborEntry, StateSnapshot
from experiments.audit_fairness import audit_jsonl


@pytest.mark.parametrize("change", ["missing_probe", "nan", "edge_type", "head"])
def test_state_oracle_rejects_incomplete_or_different_observations(change):
    node = NeighborEntry(1, "e", 2.0, 1, np.ones(4, dtype=np.float32), "follow")
    key = (0, 1, 3.0)
    expected = StateSnapshot(
        memories=np.zeros((2, 4), dtype=np.float32), timestamps=np.zeros(2),
        neighbors={0: [node]}, probe_scores={key: 0.5}, head_position=1, epoch=0,
    )
    changes = {
        "missing_probe": {"probe_scores": {}},
        "nan": {"probe_scores": {key: float("nan")}},
        "edge_type": {"neighbors": {0: [replace(node, edge_type="reply")]}},
        "head": {"head_position": 2},
    }
    assert compare_states(expected, expected).exact_match
    assert not compare_states(replace(expected, **changes[change]), expected).exact_match


@pytest.mark.parametrize("change", ["drop", "duplicate", "score", "skip", "rollover", "checkpoint_swap", "status", "empty"])
def test_fairness_audit_rejects_invalid_evidence(tmp_path, change):
    schedule = [["r1", "e1", 1], ["r2", "e2", 2]]
    policies = ["periodic_replay", "sparse_selective"]
    plan = {"dataset": "toy", "budgets": ["tight"], "policies": policies, "requests": schedule}
    rows = [
        dict(
            dataset="toy", budget_label="tight", policy=policy, request_id=req, target_event_id=event,
            target_position=position, committed_repair_bytes_after=200, budget_b=256,
            memory_mismatches=0, timestamp_mismatches=0, neighbor_mismatches=0, max_score_diff=0.0,
            model_id="m", head_position=2, horizon_h=2, common_event_bytes=40, durable_outcome="deleted",
            checkpoint_interval=position, anchor_rollover_chunk=4, oracle_checked=True, oracle_exact_match=True,
        )
        for policy in policies for req, event, position in schedule
    ]
    path = tmp_path / "evidence.jsonl"

    def run(values):
        path.write_text("".join(json.dumps(r) + "\n" for r in values))
        return audit_jsonl(path, require_checkpoint_interval=True, expected_matrix=plan)

    assert run(rows)["passed"]
    if change == "drop":
        rows = rows[:2]
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "score":
        rows[0]["max_score_diff"] = 0.125
    elif change == "skip":
        rows[0]["oracle_checked"] = False
    elif change == "rollover":
        rows[0]["anchor_rollover_chunk"] = 1
    elif change == "checkpoint_swap":
        rows[0]["checkpoint_interval"], rows[1]["checkpoint_interval"] = 2, 1
    elif change == "status":
        rows[0]["durable_outcome"] = "not_found"
    else:
        rows = []
    assert not run(rows)["passed"]


def test_cl38_checks_both_epochs_and_rejects_missing_or_mislabeled_replies():
    from experiments.agy_phase11_gate3_unified import _check_prediction_batch

    planned = {"r0": (0, 1), "r1": (0, 1), "r2": (1, 2)}
    oracle = {0: {(0, 1): 0.25}, 1: {(0, 1): 0.5}}
    r0 = PredictionResponse("r0", "c", "ok", 0.25, 4, 0, 0)
    r1 = PredictionResponse("r1", "c", "ok", 0.5, 4, 1, 0)
    r2 = PredictionResponse("r2", "c", "retry_exhausted", None, None, None, 2)
    replies = [(0, 1, r0), (0, 1, r1), (1, 2, r2)]
    counts = _check_prediction_batch(replies, planned, 4, oracle)
    assert (counts["attempted"], counts["completed"], counts["oracle_checked"], counts["rejected"]) == (3, 3, 2, 1)
    for bad in [replies[:-1], [*replies, replies[0]], [(0, 1, replace(r0, view_epoch=1)), *replies[1:]]]:
        with pytest.raises(ValueError):
            _check_prediction_batch(bad, planned, 4, oracle)


def test_causal_taint_does_not_propagate_backward_or_include_the_query_event():
    from experiments.causal_taint import causal_taint_rates

    events = [
        Event(1, "target", 1.0, 0, 1, np.zeros(4)),
        Event(2, "bridge", 2.0, 1, 2, np.zeros(4)),
    ]
    queries = [(1, ({0},)), (2, ({2},)), (3, ({2},))]
    assert causal_taint_rates(events, 0, queries) == (1 / 3,)


def test_pyg_fallback_preserves_disjoint_bipartite_roles(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    import torch

    from erasure.tgn import load_real_dataset

    raw = SimpleNamespace(
        src=torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
        dst=torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]),
        t=torch.arange(8), msg=torch.ones((8, 4)), num_events=8,
    )
    monkeypatch.setitem(sys.modules, "torch_geometric.datasets", SimpleNamespace(JODIEDataset=lambda **kw: [raw]))
    data = load_real_dataset("mooc", data_dir=tmp_path, max_events=8, feature_dim=4)
    assert data.is_bipartite and data.excluded_self_loops == 0
    assert set(data.source_node_ids).isdisjoint(data.dest_node_ids)
    assert sum(len(stream) for stream in (data.prefix_events, data.post_events)) == 8
    assert data.probes
    assert all(probe.source in data.source_node_ids and probe.destination in data.dest_node_ids for probe in data.probes)

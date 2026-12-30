"""Gate 1 unit tests: CSV audit, strict bipartite & historical negative sampling, TGN-A ablations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from erasure.tgn import (
    audit_jodie_csv,
    configure_deterministic_cpu,
    load_csv_dataset,
    sample_bipartite_negative,
    sample_historical_negative,
)
from erasure.tgn_attn import (
    ProperFrozenTGNKernel,
    ProperTGNModule,
    TemporalGraphAttention,
    load_full_feature_dataset,
)
from erasure.types import NeighborEntry


@pytest.mark.requires_wikipedia
def test_audit_jodie_csv_exact_counts_and_malformed_detection() -> None:
    wiki = audit_jodie_csv("data/wikipedia.csv")
    assert wiki["header_excluded"] is True
    assert wiki["complete_events"] == 65588
    assert wiki["skipped_malformed_rows"] == 1
    assert wiki["feature_dim"] == 172
    assert wiki["malformed_details"][0]["row"] == 65589
    assert wiki["malformed_details"][0]["feat_len"] == 96

    mooc = audit_jodie_csv("data/mooc.csv")
    assert mooc["header_excluded"] is True
    assert mooc["complete_events"] == 411749
    assert mooc["skipped_malformed_rows"] == 0
    assert mooc["feature_dim"] == 4


def test_audit_jodie_mooc_csv_exact_counts() -> None:
    mooc = audit_jodie_csv("data/mooc.csv")
    assert mooc["header_excluded"] is True
    assert mooc["complete_events"] == 411749
    assert mooc["skipped_malformed_rows"] == 0
    assert mooc["feature_dim"] == 4


def test_audit_jodie_csv_malformed_row_synthetic(tmp_path) -> None:
    """Fresh-clone check verifying malformed/truncated row detection without wikipedia.csv."""
    sample = tmp_path / "mini_jodie.csv"
    sample.write_text(
        "user,item,timestamp,state_label,f0,f1,f2,f3\n"
        "0,1,1.0,0,0.1,0.2,0.3,0.4\n"
        "0,2,2.0,1,0.5,0.6,0.7,0.8\n"
        "1,2,3.0,0,0.9,1.0\n",
        encoding="utf-8",
    )
    report = audit_jodie_csv(sample)
    assert report["header_excluded"] is True
    assert report["complete_events"] == 2
    assert report["skipped_malformed_rows"] == 1
    assert report["feature_dim"] == 4
    assert report["malformed_details"][0]["row"] == 3
    assert report["malformed_details"][0]["feat_len"] == 2


@pytest.mark.requires_wikipedia
def test_bipartite_negative_sampling_zero_leakage_and_zero_self_loops() -> None:
    ds = load_csv_dataset("data/wikipedia.csv", name="wikipedia", max_events=600, feature_dim=8, seed=17)
    assert ds.is_bipartite is True
    src_set = set(ds.source_node_ids)
    dst_set = set(ds.dest_node_ids)
    assert src_set.isdisjoint(dst_set)
    assert len(dst_set) > 5

    rng = np.random.default_rng(42)
    for ev in ds.val_events:
        # Mark two true destinations as positive at this timestamp
        other_pos = ev.destination
        pos_at_t = {other_pos, ds.dest_node_ids[0]}
        for _ in range(5):
            neg = sample_bipartite_negative(rng, ev.source, ev.destination, ds.dest_node_ids, pos_at_t)
            assert neg in dst_set
            assert neg not in src_set
            assert neg != ev.source
            assert neg not in pos_at_t

    # Also verify probes use destination partition only
    for p in ds.probes:
        if p.label == 0:
            assert p.destination in dst_set
            assert p.destination != p.source


def test_historical_negative_sampling_prefers_user_history_and_avoids_collisions() -> None:
    rng = np.random.default_rng(7)
    dest_pool = (10, 11, 12, 13)
    # User previously saw item 10 and 11; item 11 is positive at t -> must pick 10
    neg, used_uh = sample_historical_negative(rng, 0, 11, {10, 11}, [10, 11, 12], dest_pool, {11})
    assert used_uh is True and neg == 10
    # User has only seen item 11 (positive at t) -> must fall back to seen_dests {12}
    neg2, used_uh2 = sample_historical_negative(rng, 0, 11, {11}, [11, 12], dest_pool, {11})
    assert used_uh2 is False and neg2 == 12


@pytest.mark.requires_wikipedia
def test_full_feature_loader_preserves_partitions_and_skips_truncated_tail() -> None:
    ds = load_full_feature_dataset("wikipedia", data_dir="data", max_events=70000)
    assert len(ds.prefix_events) + len(ds.post_events) == 65588
    assert ds.skipped_malformed_rows == 1
    assert set(ds.source_node_ids).isdisjoint(set(ds.dest_node_ids))


def test_per_head_attention_weights_and_base_tgn_empty_nbr_mem_tokens() -> None:
    configure_deterministic_cpu(seed=17, num_threads=1)
    attn = TemporalGraphAttention(memory_dim=8, proj_feat_dim=8, time_dim=4, attn_dim=8, num_heads=4, dropout=0.0)
    emb, w_ph = attn(
        torch.zeros(1, 8), torch.zeros(1, 4),
        torch.randn(5, 8), torch.randn(5, 4), torch.randn(5, 8),
        return_per_head=True,
    )
    assert emb.shape == (1, 8)
    assert w_ph.shape == (4, 5)
    assert torch.allclose(w_ph.sum(dim=-1), torch.ones(4), atol=1e-5)

    # Round-trip serialization for both use_attention=True and use_attention=False
    for use_attn in (True, False):
        mod = ProperTGNModule(
            raw_feature_dim=8, proj_feat_dim=8, memory_dim=8, time_dim=4,
            msg_dim=8, attn_dim=8, hidden_dim=16, num_heads=4, dropout=0.0, use_attention=use_attn,
        )
        k = ProperFrozenTGNKernel(mod, model_id=f"rt-{use_attn}")
        k2 = ProperFrozenTGNKernel.from_bytes(k.state_bytes())
        assert k2.module.use_attention is use_attn
        mems = [np.ones(8, dtype=np.float32) * (i + 1) for i in range(4)]
        ts = [float(i) for i in range(4)]
        nbrs = {0: [NeighborEntry(1, "e1", 1.0, 1, np.ones(8, dtype=np.float32))], 1: [], 2: [], 3: []}
        _, _, _, rs = k2.score_with_attn(
            src_id=0, dst_id=2, all_memories=mems, all_timestamps=ts, all_neighbors=nbrs,
            query_timestamp=3.0, head_position=1, epoch=0, top_k=5,
        )
        if use_attn:
            assert 1 in rs.nbr_mem_tokens
        else:
            assert rs.nbr_mem_tokens == {}

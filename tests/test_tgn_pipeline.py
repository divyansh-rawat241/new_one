"""Tests for the frozen PyTorch TGN pipeline, determinism, and oracle parity."""

from __future__ import annotations

import pytest

from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.tgn import (
    DatasetUnavailableError,
    FrozenTGNKernel,
    generate_synthetic_dataset,
    load_real_dataset,
    train_and_freeze_tgn,
)
from erasure.types import DURABLE_POLICIES, ServiceConfig


@pytest.mark.parametrize("policy", DURABLE_POLICIES)
def test_frozen_tgn_serving_and_restart_match_oracle_bitwise(tmp_path, policy: str) -> None:
    ds = generate_synthetic_dataset(
        kind="wiki_like", num_nodes=24, num_events=110, feature_dim=8, seed=17
    )
    kernel, summary = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=8,
        epochs=1,
        top_k=4,
        seed=17,
    )
    assert 0.0 <= summary.val_ap <= 1.0

    # Round-trip model serialization
    reloaded = FrozenTGNKernel.from_bytes(kernel.state_bytes())
    assert reloaded.model_id == kernel.model_id

    cfg = ServiceConfig(
        model_id=reloaded.model_id,
        policy=policy,
        num_nodes=ds.num_nodes,
        memory_dim=8,
        feature_dim=ds.feature_dim,
        horizon_h=len(ds.post_events),
        budget_b=512 * 1024,
        shard_size=4,
        checkpoint_interval=15,
        anchor_rollover_chunk=len(ds.post_events) + 10,
        top_k=4,
    )
    db = tmp_path / f"tgn_{policy}.sqlite"
    svc, _ = ErasureService.create_or_open(
        db, reloaded, cfg, prefix_events=ds.prefix_events, model_weights_bytes=reloaded.state_bytes()
    )
    for ev in ds.post_events:
        svc.append(
            event_id=ev.event_id,
            timestamp=ev.timestamp,
            source=ev.source,
            destination=ev.destination,
            features=ev.features,
        )

    targets = [ds.post_events[10].event_id, ds.post_events[30].event_id]
    svc.delete("tgn-del-1", targets[0])
    svc.delete("tgn-del-2", targets[1])

    ora = replay_oracle(
        reloaded,
        num_nodes=ds.num_nodes,
        prefix_events=ds.prefix_events,
        post_events=ds.post_events,
        deleted_ids=set(targets),
        head_position=len(ds.post_events),
        top_k=4,
        probes=ds.probes,
    )
    cmp_live = compare_states(svc.snapshot_state(ds.probes), ora)
    assert cmp_live.exact_match, cmp_live.details
    svc.close()

    rsvc, _ = ErasureService.create_or_open(db, reloaded, cfg)
    cmp_rec = compare_states(rsvc.snapshot_state(ds.probes), ora)
    assert cmp_rec.exact_match, cmp_rec.details
    rsvc.close()


def test_real_dataset_missing_raises_explicit_error(tmp_path) -> None:
    try:
        import torch_geometric  # noqa: F401
        pytest.skip("torch_geometric is installed in this environment")
    except ImportError:
        pass
    with pytest.raises(DatasetUnavailableError):
        load_real_dataset("wikipedia", data_dir=tmp_path / "empty_data")

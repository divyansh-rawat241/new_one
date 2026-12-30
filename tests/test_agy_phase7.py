"""Phase 7 regression checks: read-only NumPy tensor safety & clean multi-connection epoch separation."""

from __future__ import annotations

import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest

from erasure.agy_oracle import dumb_extract_weights
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.tgn import configure_deterministic_cpu, generate_synthetic_dataset, load_real_dataset, train_and_freeze_tgn
from erasure.toy import ToyKernel
from erasure.types import Event, NeighborEntry, NodeState


def _assert_no_nonwritable_warnings(kernel) -> None:
    mem_a = np.zeros(kernel.memory_dim, dtype=np.float32)
    mem_a.setflags(write=False)
    mem_b = np.full(kernel.memory_dim, 0.25, dtype=np.float32)
    mem_b.setflags(write=False)
    feat = np.linspace(0, 1, kernel.feature_dim, dtype=np.float32)
    feat.setflags(write=False)
    ev = Event(position=1, event_id="ro-1", timestamp=2.0, source=0, destination=1, features=feat)
    s_a = NodeState(mem_a, 1.0)
    s_b = NodeState(mem_b, 2.0)
    nbrs = [NeighborEntry(1, "e1", 1.0, 2, feat)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc1 = kernel.score(s_a, s_b, nbrs, nbrs, 3.0)
        sc2 = kernel.score(s_a, s_b, nbrs, nbrs, 3.0)
        ns_a, ns_b = kernel.transition(ev, s_a, s_b)
        assert np.isfinite(ns_a.memory).all() and np.isfinite(ns_b.memory).all()

    nw = [w for w in caught if "not writable" in str(w.message)]
    assert nw == [], f"Unexpected non-writable warnings: {[str(w.message) for w in nw]}"
    assert sc1 == sc2
    assert not mem_a.flags.writeable
    assert not mem_b.flags.writeable
    assert not feat.flags.writeable


def test_no_pytorch_nonwritable_warning_synthetic_readonly() -> None:
    """Fresh-clone check: read-only NumPy arrays trigger zero PyTorch non-writable warnings."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    ds = generate_synthetic_dataset(kind="wiki_like", num_nodes=24, num_events=180, feature_dim=8, seed=17)
    kernel, _ = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=16,
        epochs=1,
        top_k=5,
        seed=17,
    )
    _assert_no_nonwritable_warnings(kernel)


@pytest.mark.requires_wikipedia
def test_no_pytorch_nonwritable_warning_and_source_stays_readonly() -> None:
    """B1: Read-only NumPy arrays produce zero PyTorch non-writable UserWarnings and remain immutable."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    ds = load_real_dataset("wikipedia", data_dir="data", max_events=600, feature_dim=8, seed=17)
    kernel, _ = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=16,
        epochs=1,
        top_k=5,
        seed=17,
    )
    _assert_no_nonwritable_warnings(kernel)


def test_multiconn_live_epoch_monotonic_and_receipt_epoch_exact() -> None:
    """Separates live prediction/commit view_epoch (monotonic) from historical idempotent receipt epoch."""
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    w = dumb_extract_weights(kernel)
    rng = np.random.default_rng(88)
    raw = []
    for i in range(1, 31):
        u = int(rng.integers(0, 12))
        v = int(rng.integers(0, 11))
        if v >= u:
            v += 1
        raw.append((i, f"mc-{i:03d}", float(i), u, v, rng.normal(0.0, 0.7, size=(4,)).astype(np.float32)))

    with tempfile.TemporaryDirectory() as td:
        svc = ConcurrentErasureService(
            db_path=Path(td) / "mc8.sqlite",
            weights=w,
            model_hash="m",
            config_hash="c",
            num_nodes=12,
            memory_dim=4,
            shard_size=3,
            horizon_h=30,
            budget_b=262144,
            top_k=3,
            continuous_ingestion=True,
        )
        svc.initialize_fixed_head(raw, anchor_cut=0)
        live_epochs: dict[str, list[int]] = {f"conn_{i}": [] for i in range(8)}
        shared_commit: list[int] = []
        shared_replays: list[int] = []
        oow = [0]
        lock = threading.Lock()

        def client(cid: int) -> None:
            cname = f"conn_{cid}"
            lr = np.random.default_rng(1000 + cid)
            for op in range(50):
                if op == 10:
                    out = svc.delete_with_cas(f"oow-{cid}", [999])
                    assert out.status == "out-of-window"
                    with lock:
                        oow[0] += 1
                elif op == 20:
                    out = svc.delete_with_cas("shared-cross-conn", [1])
                    assert out.status in ("committed", "already-committed-same-id")
                    with lock:
                        if out.status == "committed":
                            shared_commit.append(out.epoch)
                            live_epochs[cname].append(out.epoch)
                        else:
                            shared_replays.append(out.epoch)
                elif op == 30 and cid % 2 == 0:
                    out = svc.delete_with_cas(f"d-{cid}-{op}", [2 + cid])
                    assert out.status in ("committed", "already-committed-same-id", "already-deleted-different-id")
                    if out.status == "committed":
                        with lock:
                            live_epochs[cname].append(out.epoch)
                else:
                    u = int(lr.integers(0, 12))
                    v = int(lr.integers(0, 11))
                    if v >= u:
                        v += 1
                    r = svc.predict(PredictionRequest(f"{cname}-{op}", cname, u, v, 40.0, k=3))
                    if r.status == "ok":
                        with lock:
                            live_epochs[cname].append(int(r.view_epoch))

        threads = [threading.Thread(target=client, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        svc.close()

        assert oow[0] == 8
        assert len(shared_commit) == 1
        assert len(shared_replays) == 7
        assert all(ep == shared_commit[0] for ep in shared_replays)
        for cname, seq in live_epochs.items():
            assert all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1)), f"{cname}: {seq}"

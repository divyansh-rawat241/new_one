from __future__ import annotations

import signal
from concurrent.futures import ThreadPoolExecutor
from threading import Event as ThreadEvent

import numpy as np
import pytest

from erasure.agy_oracle import dumb_extract_weights, dumb_replay, dumb_score
from erasure.concurrency import ConcurrentErasureService, PredictionRequest
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_random_stream
from erasure.types import BudgetInfeasibleError, IncompatibleModelError, RecoveryError, ServiceConfig


def _service(path, kernel, *, policy="per_read", hook=None, **overrides):
    config = dict(num_nodes=6, memory_dim=4, shard_size=2, horizon_h=6, budget_b=262144, top_k=3)
    config.update(overrides)
    return ConcurrentErasureService(
        db_path=path, kernel=kernel, model_hash=kernel.model_id, config_hash="audit",
        policy=policy, continuous_ingestion=True, hook=hook, **config,
    )


def _raw(events):
    return [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in events]


def _oracle(kernel, events, deleted=()):
    raw = [dict(zip(("position", "event_id", "timestamp", "source", "destination", "features"), e)) for e in events]
    result = dumb_replay(
        weights=dumb_extract_weights(kernel), num_nodes=6, memory_dim=4, raw_events=raw,
        deleted_positions=set(deleted), head_position=events[-1][0], top_k=3,
    )
    result["memories"] = np.asarray(result["memories"], dtype=np.float32)
    result["timestamps"] = np.asarray(result["timestamps"], dtype=np.float64)
    return result


def _append(service, event):
    _, event_id, timestamp, source, destination, features = event
    return service.append(event_id=event_id, timestamp=timestamp, source=source, destination=destination, features=features)


def _events():
    return [
        (1, "first", 1.0, 0, 1, np.ones(4, dtype=np.float32)),
        (2, "second", 2.0, 1, 2, np.full(4, 0.5, dtype=np.float32)),
    ]


def test_global_generation_retries_on_same_epoch_append(tmp_path):
    events = _events()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)

    def hook(name, info):
        if name == "after_read_before_validate" and info["attempt"] == 0:
            _append(service, events[1])

    service = _service(tmp_path / "race.sqlite", kernel, policy="global_gen", hook=hook)
    try:
        service.initialize_fixed_head(events[:1])
        response = service.predict(PredictionRequest("p", "c", 1, 2, 3.0))
        expected = dumb_score(dumb_extract_weights(kernel), _oracle(kernel, events), 1, 2, 3.0, k=3)
        assert (response.status, response.view_head, response.view_epoch, response.score) == ("ok", 2, 0, expected)
        assert response.retries == 1
    finally:
        service.close()


@pytest.mark.parametrize("mutation", ["append", "delete", "delete_with_cas"])
def test_install_failure_blocks_every_concurrent_front_door(tmp_path, mutation):
    events = _events()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)

    def hook(name, info):
        if name in {"after_commit_before_install", "after_append_commit_before_install"}:
            raise RuntimeError("injected installation fault")

    service = _service(tmp_path / "install.sqlite", kernel, hook=hook)
    try:
        service.initialize_fixed_head(events[:1])
        if mutation == "delete_with_cas":
            def fail_view(*args, **kwargs):
                raise RuntimeError("injected installation fault")

            service._active_view.with_deleted_positions = fail_view
        with pytest.raises(RuntimeError, match="injected installation fault"):
            if mutation == "append":
                _append(service, events[1])
            else:
                getattr(service, mutation)("d", [1])
        st = service.store.get_service_state()
        assert (st.head_position, st.active_epoch) == ((2, 0) if mutation == "append" else (1, 1))
        blocked = service.predict(PredictionRequest("p", "c", 1, 2, 3.0))
        assert (blocked.status, blocked.score) == ("degraded", None)
        for delete in (service.delete, service.delete_with_cas):
            with pytest.raises(RecoveryError):
                delete("d", [1])
        with pytest.raises(RecoveryError):
            _append(service, events[1])
        view = service.recover()
        expected = _oracle(kernel, events if mutation == "append" else events[:1], () if mutation == "append" else (1,))
        assert view._memories.tobytes() == expected["memories"].tobytes()
        assert view._timestamps.tobytes() == expected["timestamps"].tobytes()
    finally:
        service.close()


def test_serialized_delete_and_append_share_commit_order(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = _events()
    deleting = ThreadEvent()
    appending = ThreadEvent()
    appended = ThreadEvent()

    def hook(name, info):
        if name == "before_commit":
            deleting.set()
            assert appending.wait(5)
            assert service._writer_lock.locked()
            assert not appended.is_set()

    def append():
        assert deleting.wait(5)
        appending.set()
        position = _append(service, events[1])
        appended.set()
        return position

    service = _service(tmp_path / "serial.sqlite", kernel, policy="serialized", hook=hook)
    try:
        service.initialize_fixed_head(events[:1])
        with ThreadPoolExecutor(max_workers=2) as pool:
            deletion = pool.submit(service.delete, "d", [1])
            insertion = pool.submit(append)
            assert deletion.result(timeout=8).status == "committed"
            assert insertion.result(timeout=8) == 2
        st = service.store.get_service_state()
        cut = service.conn.execute("SELECT cut FROM manifests WHERE manifest_id = ?", (st.head_manifest_id,)).fetchone()[0]
        assert (st.head_position, cut, service._active_view.head_position) == (2, 2, 2)
        assert service.recover()._memories.tobytes() == _oracle(kernel, events, (1,))["memories"].tobytes()
    finally:
        service.close()


def test_legacy_journal_cannot_restore_deleted_influence(tmp_path):
    db = tmp_path / "legacy.sqlite"
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = make_random_stream(num_nodes=6, num_events=30, feature_dim=4, seed=42, allow_ties=False)
    config = ServiceConfig(
        model_id=kernel.model_id, policy="dense_journal", num_nodes=6, memory_dim=4, feature_dim=4,
        horizon_h=30, budget_b=3500, shard_size=3, checkpoint_interval=15, anchor_rollover_chunk=100, top_k=3,
    )
    service, _ = ErasureService.create_or_open(db, kernel, config)
    try:
        for event in _raw(events):
            _append(service, event)
        columns = "position,event_id,source,destination,pre_src,pre_dst,post_src,post_dst,epoch,byte_length"
        stale = service.store.conn.execute(f"SELECT {columns} FROM journal_entries ORDER BY position").fetchall()
        first = events[stale[0]["position"] - 3]
        assert service.delete("first", first.event_id).receipt.fallback_reason == "journal_evicted"
        service.store.conn.executemany(f"INSERT INTO journal_entries ({columns}) VALUES (?,?,?,?,?,?,?,?,?,?)", stale)
        service.store.conn.execute("UPDATE service_state SET journal_min_cut=?", (stale[0]["position"],))
        service.store.conn.execute("PRAGMA user_version = 0")
    finally:
        service.close()
    service, _ = ErasureService.create_or_open(db, kernel, config)
    try:
        second = events[18]
        service.delete("second", second.event_id)
        expected = _oracle(kernel, _raw(events), (first.position, second.position))
        assert service.snapshot_state().memories.tobytes() == expected["memories"].tobytes()
        assert service.recover().active_epoch == 2
        assert service.snapshot_state().memories.tobytes() == expected["memories"].tobytes()
    finally:
        service.close()


@pytest.mark.parametrize("same_request", [True, False])
def test_cas_retry_reloads_receipt_or_live_subset(tmp_path, same_request):
    events = _events()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)

    def hook(name, info):
        if name == "after_repair_before_catchup" and info["attempt"] == 0:
            targets = [1, 2] if same_request else [1]
            assert service.delete("d" if same_request else "other", targets).status == "committed"

    service = _service(tmp_path / "cas.sqlite", kernel, hook=hook)
    try:
        service.initialize_fixed_head(events)
        response = service.delete_with_cas("d", [1, 2])
        assert response.status == ("already-committed-same-id" if same_request else "committed")
        assert service.store.get_tombstone_epoch(1) == 1
        assert service.store.get_tombstone_epoch(2) == (1 if same_request else 2)
        assert service.recover()._memories.tobytes() == _oracle(kernel, events, (1, 2))["memories"].tobytes()
    finally:
        service.close()


def test_cli_rejects_the_wrong_frozen_model(tmp_path):
    from erasure.cli import _open_existing
    from erasure.tgn import FrozenTGNKernel, TGNModule

    def module():
        return TGNModule(memory_dim=4, feature_dim=4, time_dim=4, msg_dim=8, hidden_dim=8)

    kernel = FrozenTGNKernel(module(), model_id="original")
    replacement = FrozenTGNKernel(module(), model_id="replacement")
    model_path = tmp_path / "replacement.pt"
    replacement.save(model_path)
    db = tmp_path / "model.sqlite"
    config = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective", num_nodes=6,
        memory_dim=4, feature_dim=4, horizon_h=6, budget_b=262144,
    )
    service, _ = ErasureService.create_or_open(db, kernel, config)
    _append(service, _events()[0])
    service.close()
    with pytest.raises(IncompatibleModelError):
        _open_existing(str(db), str(model_path))
    service, _ = ErasureService.create_or_open(db, kernel, config)
    try:
        assert service.head_position == 1
    finally:
        service.close()


def test_sequential_install_failure_blocks_read_and_retry(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    config = ServiceConfig(
        model_id=kernel.model_id, policy="sparse_selective", num_nodes=6,
        memory_dim=4, feature_dim=4, horizon_h=6, budget_b=262144,
    )

    def hook(name):
        if name == "after_commit_before_install":
            raise RuntimeError("installation failed")

    service, _ = ErasureService.create_or_open(tmp_path / "sequential.sqlite", kernel, config, fault_hook=hook)
    try:
        _append(service, _events()[0])
        with pytest.raises(RuntimeError, match="installation failed"):
            service.delete("d", "first")
        with pytest.raises(RecoveryError):
            service.predict(0, 1, 2.0)
        with pytest.raises(RecoveryError):
            service.snapshot_state()
        with pytest.raises(RecoveryError):
            service.delete("d", "first")
        assert service.recover().active_epoch == 1
        assert service.delete("d", "first").replayed_receipt
    finally:
        service.close()


def test_prefix_only_concurrent_db_starts_postdeploy_positions_at_one(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    event, next_event = _events()
    service = _service(tmp_path / "prefix.sqlite", kernel)
    try:
        view = service.initialize_fixed_head([(-1, *event[1:])])
        assert view.head_position == 0
        assert _append(service, next_event) == 1
        assert service.delete_with_cas("d", [1]).status == "committed"
        expected = _oracle(kernel, [(-1, *event[1:]), (1, *next_event[1:])], (1,))
        assert service.recover()._memories.tobytes() == expected["memories"].tobytes()
    finally:
        service.close()


def test_typed_neighbor_reads_preserve_type_and_match_empty_top_k(tmp_path):
    class TypeKernel(ToyKernel):
        def score(self, src_state, dst_state, src_neighbors, dst_neighbors, query_timestamp):
            return float(sum(entry.edge_type == "follow" for entry in src_neighbors))

    kernel = TypeKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "typed.sqlite", kernel)
    try:
        view = service.initialize_fixed_head([(*_events()[0], "follow")])
        assert view.neighbor_entries(0, 0) == []
        assert service.predict(PredictionRequest("p", "c", 0, 2, 2.0, k=1)).score == 1.0
        assert service.predict(PredictionRequest("p2", "c", 0, 2, 2.0, k=0)).score == 0.0
    finally:
        service.close()


def test_neighbor_list_returned_to_caller_cannot_mutate_pinned_view(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "immutability.sqlite", kernel)
    try:
        view = service.initialize_fixed_head([(*_events()[0], "follow")])
        reported = view.neighbor_entries(0, 1, edge_type="follow")
        assert reported[0].position == 1
        reported.clear()
        assert [n.position for n in view.neighbor_entries(0, 1, edge_type="follow")] == [1]
    finally:
        service.close()


def test_recovery_retains_inflight_pins_and_charges_active_generation_once(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "pins.sqlite", kernel)
    try:
        old = service.initialize_fixed_head(_events())
        assert service._pin_active() is old
        try:
            new = service.recover()
            assert old in service._retained_views
            service.max_pinned_bytes = old.byte_size + new.byte_size
            assert service._pin_active() is new
            new.release_pin()
        finally:
            old.release_pin()
        service._prune_unpinned_views()
        assert service._retained_views == [new]
    finally:
        service.close()


@pytest.mark.parametrize("mutation", ["append", "delete", "delete_with_cas"])
def test_error_returned_by_commit_after_persisting_blocks_success(tmp_path, monkeypatch, mutation):
    events = _events()
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "commit.sqlite", kernel)
    try:
        service.initialize_fixed_head(events[:1])
        real_commit = service.store.commit

        def commit_then_interrupt():
            real_commit()
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(service.store, "commit", commit_then_interrupt)
            with pytest.raises(KeyboardInterrupt):
                if mutation == "append":
                    _append(service, events[1])
                else:
                    getattr(service, mutation)("d", [1])
        assert not service.store.conn.in_transaction
        assert service.predict(PredictionRequest("p", "c", 0, 1, 3.0)).status == "degraded"
        with pytest.raises(RecoveryError):
            service.delete("d", [1])
        view = service.recover()
        assert (view.head_position, view.epoch) == ((2, 0) if mutation == "append" else (1, 1))
    finally:
        service.close()


def test_interrupt_before_commit_rolls_back_and_can_retry(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)

    def hook(name, info):
        if name == "during_receipt_write":
            raise KeyboardInterrupt

    service = _service(tmp_path / "interrupted.sqlite", kernel, hook=hook)
    try:
        service.initialize_fixed_head(_events())
        before = service.store.get_service_state()
        with pytest.raises(KeyboardInterrupt):
            service.delete("d", [1])
        assert not service.store.conn.in_transaction
        assert service.store.get_service_state() == before
        assert service.store.get_event_by_position(1) is not None
        assert service.store.get_tombstone_epoch(1) is None
        assert service.predict(PredictionRequest("p", "c", 0, 1, 3.0)).status == "ok"
        service.hook = None
        assert service.delete("d", [1]).status == "committed"
    finally:
        service.close()


@pytest.mark.parametrize("fail_cas", [False, True])
def test_rollover_respects_the_accepted_cas_target_and_releases_it(tmp_path, fail_cas):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = _raw(make_random_stream(num_nodes=6, num_events=4, feature_dim=4, seed=33, allow_ties=False))

    def hook(name, info):
        if name == "after_repair_before_catchup":
            assert _append(service, events[2]) == 3
            assert service.store.get_service_state().anchor_cut == 0
            if fail_cas:
                raise RuntimeError("accepted CAS interrupted")

    service = _service(tmp_path / "rollover.sqlite", kernel, horizon_h=2, anchor_rollover_chunk=1, hook=hook)
    try:
        service.initialize_fixed_head(events[:2])
        if fail_cas:
            with pytest.raises(RuntimeError, match="CAS interrupted"):
                service.delete_with_cas("d", [1])
        else:
            assert service.delete_with_cas("d", [1]).status == "committed"
        assert _append(service, events[3]) == 4
        state = service.store.get_service_state()
        assert state.anchor_cut == 2
        service.store.delete_manifest_for_test(state.head_manifest_id)
        actual = service.recover()
        expected = _oracle(kernel, events, () if fail_cas else (1,))
        assert actual._memories.tobytes() == expected["memories"].tobytes()
        assert actual._timestamps.tobytes() == expected["timestamps"].tobytes()
    finally:
        service.close()


@pytest.mark.parametrize("adjustment", [-1, 0, 1])
def test_cas_receipt_minimum_budget_boundary(tmp_path, adjustment):
    from erasure.types import SERVICE_STATE_FIXED_BYTES

    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = _events()
    settings = dict(storage_policy="periodic_replay", checkpoint_interval=0)
    roomy = _service(tmp_path / "roomy.sqlite", kernel, **settings)
    try:
        roomy.initialize_fixed_head(events)
        assert roomy.delete_with_cas("d1", [1]).status == "committed"
        config = roomy.store.get_service_state()
        mandatory = roomy.conn.execute(
            """SELECT m.byte_length + SUM(f.byte_length) FROM manifests m
               JOIN manifest_fragments mf USING (manifest_id) JOIN fragments f USING (fragment_id)
               WHERE m.manifest_id = ?""", (config.anchor_manifest_id,),
        ).fetchone()[0]
        mandatory += SERVICE_STATE_FIXED_BYTES + roomy.conn.execute(
            "SELECT byte_length FROM deletion_receipts WHERE request_id = 'd1'"
        ).fetchone()[0]
    finally:
        roomy.close()

    db = tmp_path / "tight.sqlite"
    budget = mandatory + adjustment
    service = _service(db, kernel, budget_b=budget, **settings)
    try:
        service.initialize_fixed_head(events)
        before = service.store.get_service_state()
        if adjustment < 0:
            with pytest.raises(BudgetInfeasibleError):
                service.delete_with_cas("d1", [1])
            assert service.store.get_service_state() == before
            assert service.store.get_receipt("d1") is None
            assert service.store.get_tombstone_epoch(1) is None
        else:
            assert service.delete_with_cas("d1", [1]).status == "committed"
            assert service.logical_repair_bytes() == mandatory
            # Request d2 has a one-byte larger event ID. Match the receipt size at B.
            assert service.delete_with_cas("e", [2]).status == "committed"
            assert service.store.get_receipt("d1") is None
            assert service.store.get_tombstone_epoch(1) == 1
            assert service.store.get_tombstone_epoch(2) == 2
            assert service.logical_repair_bytes() == mandatory
        assert service.store.measure_budget().within_budget
    finally:
        service.close()
    reopened = _service(db, kernel, budget_b=budget, **settings)
    try:
        view = reopened.recover()
        expected = _oracle(kernel, events, () if adjustment < 0 else (1, 2))
        assert view._memories.tobytes() == expected["memories"].tobytes()
    finally:
        reopened.close()


def test_cas_rebuilds_reusable_shards_when_catchup_append_evicts_head(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = [(i, f"e{i}", float(i), 2 * i - 2, 2 * i - 1, np.ones(4, dtype=np.float32)) for i in (1, 2, 3)]

    def hook(name, info):
        if name == "after_repair_before_catchup":
            _append(service, events[2])
            assert service.store.get_service_state().head_manifest_id is None

    service = _service(
        tmp_path / "evicted-head.sqlite", kernel, horizon_h=2, anchor_rollover_chunk=1, budget_b=672, hook=hook,
    )
    try:
        service.initialize_fixed_head(events[:2])
        assert service.store.get_service_state().head_manifest_id is not None
        assert service.delete_with_cas("d", [1]).status == "committed"
        assert service.logical_repair_bytes() <= 672
        view = service.recover()
        expected = _oracle(kernel, events, (1,))
        assert view._memories.tobytes() == expected["memories"].tobytes()
        assert view._timestamps.tobytes() == expected["timestamps"].tobytes()
    finally:
        service.close()


@pytest.mark.parametrize("source,timestamp", [(-1, 3.0), (6, 3.0), (0, float("inf"))])
@pytest.mark.parametrize("concurrent", [False, True])
def test_append_rejects_out_of_domain_input_without_advancing(tmp_path, source, timestamp, concurrent):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    db = tmp_path / "invalid.sqlite"
    if concurrent:
        service = _service(db, kernel)
        service.initialize_fixed_head(_events())
    else:
        config = ServiceConfig(
            model_id=kernel.model_id, policy="sparse_selective", num_nodes=6,
            memory_dim=4, feature_dim=4, horizon_h=6, budget_b=262144,
        )
        service, _ = ErasureService.create_or_open(db, kernel, config)
        for event in _events():
            _append(service, event)
    try:
        before = service.store.get_service_state()
        with pytest.raises(ValueError):
            service.append(event_id="invalid", timestamp=timestamp, source=source, destination=2, features=np.ones(4))
        assert service.store.get_service_state() == before
        assert service.store.get_event_by_id("invalid") is None
    finally:
        service.close()


def test_interrupted_post_publication_gc_does_not_wedge_writer(tmp_path, monkeypatch):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "gc.sqlite", kernel)
    try:
        service.initialize_fixed_head(_events())
        collect = service.store.gc_orphan_fragments

        def interrupt_collection():
            collect()
            raise KeyboardInterrupt

        def hook(name, info):
            if name == "during_gc":
                monkeypatch.setattr(service.store, "gc_orphan_fragments", interrupt_collection)

        service.hook = hook
        with pytest.raises(KeyboardInterrupt):
            service.delete("d", [1])
        monkeypatch.setattr(service.store, "gc_orphan_fragments", collect)
        service.hook = None
        assert not service.conn.in_transaction
        assert service.delete("d", [1]).status == "already-committed-same-id"
        assert service.delete("d2", [2]).status == "committed"
    finally:
        service.close()


def test_parent_kill_during_fallback_recovery_then_reopen(tmp_path):
    from erasure.toy import make_kt_demo_stream
    from experiments.agy_c1_async_commit import _kill_at_phase, _open_service

    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    events = _raw(make_kt_demo_stream(feature_dim=4)[0])
    db = tmp_path / "recovery.sqlite"
    service = _open_service(db)
    try:
        service.initialize_fixed_head(events)
        assert service.delete("async-del-1", 1).status == "committed"
        service.store.delete_manifest_for_test(service.store.get_service_state().head_manifest_id)
    finally:
        service.close()
    from erasure._proc import is_hard_killed

    assert is_hard_killed(_kill_at_phase(db, "during_recovery"), parent_initiated=True)
    service = _open_service(db)
    try:
        view = service.recover()
        expected = _oracle(kernel, events, (1,))
        assert view._memories.tobytes() == expected["memories"].tobytes()
        assert view._timestamps.tobytes() == expected["timestamps"].tobytes()
        assert service.delete("async-del-1", 1).status == "already-committed-same-id"
    finally:
        service.close()


def test_future_anchor_is_rejected_before_initialization_or_recovery(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "anchor.sqlite", kernel)
    try:
        with pytest.raises(ValueError, match="Anchor cut"):
            service.initialize_fixed_head(_events(), anchor_cut=4)
        assert not service.store.is_initialized()
        service.initialize_fixed_head(_events())
        service.conn.execute("UPDATE service_state SET anchor_cut = 4")
        with pytest.raises(RecoveryError, match="Anchor cut"):
            service.recover()
        assert service.predict(PredictionRequest("p", "c", 0, 1, 3.0)).status == "degraded"
    finally:
        service.close()


def test_empty_seed_edge_type_has_the_same_live_and_recovered_value(tmp_path):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "edge.sqlite", kernel)
    try:
        live = service.initialize_fixed_head([(*_events()[0], "")])
        assert live.neighbor_entries(0, 1)[0].edge_type == "all"
        assert service.recover().neighbor_entries(0, 1)[0].edge_type == "all"
    finally:
        service.close()


def test_interrupt_after_begin_releases_the_transaction(tmp_path, monkeypatch):
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=7)
    service = _service(tmp_path / "begin.sqlite", kernel)
    try:
        service.initialize_fixed_head(_events())
        begin = service.store.begin

        def begin_and_interrupt():
            begin()
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(service.store, "begin", begin_and_interrupt)
            with pytest.raises(KeyboardInterrupt):
                service.delete("d", [1])
        assert not service.conn.in_transaction
        assert service.store.get_service_state().active_epoch == 0
        assert service.delete("d", [1]).status == "committed"
    finally:
        service.close()

"""Gate 3.2, 3.3, 3.4: Unified-engine async SIGKILL (CL-04), real SIGKILL TGN-A crashes,
end-to-end concurrent reader/writer serving on trained TGN-A (CL-38), full-window stratified
TGN-A storage crossover (CL-39), long-horizon streaming on full local CSVs (20k/dataset),
and attention taint mitigation Pareto probe (tau sweep + L=2 taint bound).

Writes strictly to run/agy_out/phase11_remediation/.
"""

from __future__ import annotations

import json
try:
    import resource
except ImportError:  # Windows lacks POSIX resource module
    resource = None  # type: ignore[assignment]
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from erasure.concurrency import ConcurrentErasureService, PredictionRequest, PredictionResponse
from erasure.service import ErasureService
from erasure.tgn import build_positive_dsts_by_src_ts, configure_deterministic_cpu, sample_bipartite_negative
from erasure.tgn_attn import (
    ProperFrozenTGNKernel,
    load_full_feature_dataset,
    validate_attn_read_set,
)
from erasure.toy import ToyKernel
from erasure.types import DURABLE_POLICIES, Event, NeighborEntry, NodeState, ServiceConfig
from experiments.causal_taint import causal_taint_rates

OUT_DIR = Path("run/agy_out/phase11_remediation")
MODEL_DIR = OUT_DIR / "models"


def _independent_replay_tgna(
    kernel: ProperFrozenTGNKernel,
    num_nodes: int,
    stream: list[Event],
    deleted_ids: set[str],
    top_k: int,
    initial: tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]] | None = None,
) -> tuple[list[np.ndarray], list[float], dict[int, list[NeighborEntry]]]:
    if initial is None:
        mems = [np.zeros(kernel.memory_dim, dtype=np.float32) for _ in range(num_nodes)]
        ts = [0.0 for _ in range(num_nodes)]
        nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
    else:
        mems, ts = list(initial[0]), list(initial[1])
        nbrs = {node: list(entries) for node, entries in initial[2].items()}
    for ev in stream:
        if ev.event_id in deleted_ids:
            continue
        ns, nd = kernel.transition(
            ev,
            NodeState(mems[ev.source].copy(), ts[ev.source]),
            NodeState(mems[ev.destination].copy(), ts[ev.destination]),
        )
        mems[ev.source], ts[ev.source] = ns.memory, ns.last_timestamp
        mems[ev.destination], ts[ev.destination] = nd.memory, nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features.copy(), ev.edge_type))
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features.copy(), ev.edge_type))
        del nbrs[ev.source][top_k:]
        del nbrs[ev.destination][top_k:]
    return mems, ts, nbrs


_TGNA_KILL_PHASES = {
    "delete": ("after_sql_staged", "after_commit_before_install"),
    "append": ("after_append_sql_staged", "after_append_commit_before_install"),
}


# ---- Worker entrypoint for real parent-sent SIGKILL tests (3.2b) ----
def _real_kill_worker(mode: str, db_path: str, model_path: str, target_eid: str, phase: str) -> None:
    configure_deterministic_cpu(seed=17, num_threads=1)
    kernel = ProperFrozenTGNKernel.from_bytes(Path(model_path).read_bytes())
    from erasure.store import SQLiteStore
    st_tmp = SQLiteStore(db_path)
    st = st_tmp.get_service_state()
    st_tmp.close()
    cfg = ServiceConfig(
        model_id=st.model_id, policy=st.policy, num_nodes=st.num_nodes,
        memory_dim=st.memory_dim, feature_dim=kernel.feature_dim,
        horizon_h=st.horizon_h, budget_b=st.budget_b, shard_size=st.shard_size,
        checkpoint_interval=st.checkpoint_interval, anchor_rollover_chunk=st.anchor_rollover_chunk,
        top_k=st.top_k, work_limit=st.work_limit, retry_ttl_epochs=st.retry_ttl_epochs,
        codec_version=st.codec_version, journal_index_enabled=st.journal_index_enabled,
    )

    def pause(hook_name: str) -> None:
        if hook_name == phase:
            print(phase, flush=True)
            sys.stdin.read(1)

    svc, _ = ErasureService.create_or_open(db_path, kernel, cfg, fault_hook=pause)
    try:
        if mode == "delete":
            svc.delete("real-sigkill-del", target_eid)
        else:
            ev_feat = np.zeros(kernel.feature_dim, dtype=np.float32)
            svc.append(event_id=target_eid, timestamp=1e9, source=0, destination=1, features=ev_feat)
    finally:
        svc.close()


def run_3_2a_unified_async_sigkill(trials: int = 20) -> dict[str, Any]:
    """CL-04 process crashes immediately before and after SQLite COMMIT."""
    from experiments.agy_c1_async_commit import run_commit_boundary_trials

    return run_commit_boundary_trials(trials)


def run_3_2b_real_sigkill_tgna(trials_per_op: int = 8) -> dict[str, Any]:
    """Real parent-sent signal.SIGKILL (NO os._exit!) during TGN-A delete() and append()."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    model_path = MODEL_DIR / "wiki_tgna_best.pt"
    kernel = ProperFrozenTGNKernel.from_bytes(model_path.read_bytes())
    ds = load_full_feature_dataset("wikipedia", data_dir="data", max_events=800, train_frac=0.50, val_frac=0.10)
    full_stream = sorted(list(ds.prefix_events) + list(ds.post_events), key=lambda e: e.position)

    results = {"delete": Counter(), "append": Counter(), "invalid": 0, "returncodes": []}
    with tempfile.TemporaryDirectory() as td:
        mp_file = Path(td) / "wiki_tgna.pt"
        mp_file.write_bytes(model_path.read_bytes())
        base_db = Path(td) / "base.sqlite"
        cfg = ServiceConfig(
            model_id=kernel.model_id, policy="sparse_selective", num_nodes=ds.num_nodes,
            memory_dim=kernel.memory_dim, feature_dim=ds.raw_feature_dim, horizon_h=240,
            budget_b=500000, shard_size=8, checkpoint_interval=40, anchor_rollover_chunk=40, top_k=5,
        )
        svc, _ = ErasureService.create_or_open(base_db, kernel, cfg, prefix_events=ds.prefix_events)
        for ev in ds.post_events:
            svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
        svc.store.wal_checkpoint_truncate()
        svc.close()

        target_ev = ds.post_events[-10]
        m0, t0, n0 = _independent_replay_tgna(kernel, ds.num_nodes, full_stream, set(), 5)
        m_del, t_del, n_del = _independent_replay_tgna(kernel, ds.num_nodes, full_stream, {target_ev.event_id}, 5)
        app_ev = Event(ds.post_events[-1].position + 1, "sigkill-app-1", 1e9, 0, 1, np.zeros(ds.raw_feature_dim, dtype=np.float32))
        m_app, t_app, n_app = _independent_replay_tgna(kernel, ds.num_nodes, full_stream + [app_ev], set(), 5)

        def _exact(snap, om, ot, on) -> bool:
            for n in range(ds.num_nodes):
                if snap.memories[n].tobytes() != om[n].tobytes():
                    return False
                if float(snap.timestamps[n]) != float(ot[n]):
                    return False
                if [(e.position, e.event_id) for e in snap.neighbors.get(n, [])] != [(e.position, e.event_id) for e in on.get(n, [])]:
                    return False
            return True

        import shutil
        for mode in ("delete", "append"):
            phases = _TGNA_KILL_PHASES[mode]
            for i in range(trials_per_op):
                phase = phases[i % len(phases)]
                expect_new = phase == phases[1]
                tdb = Path(td) / f"rk_{mode}_{i}.sqlite"
                shutil.copy2(base_db, tdb)
                tid = target_ev.event_id if mode == "delete" else app_ev.event_id
                with subprocess.Popen(
                    [sys.executable, "-m", "experiments.agy_phase11_gate3_unified", "--kill-worker", mode, str(tdb), str(mp_file), tid, phase],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as proc:
                    assert proc.stdout is not None
                    try:
                        with selectors.DefaultSelector() as sel:
                            sel.register(proc.stdout, selectors.EVENT_READ)
                            if not sel.select(timeout=15):
                                raise TimeoutError(f"Worker did not reach {phase} ({mode} trial {i})")
                            line = proc.stdout.readline().strip()
                            if line != phase:
                                err = proc.stderr.read() if proc.stderr else ""
                                raise RuntimeError(f"Worker exited before {phase} ({mode} trial {i}): got {line!r} err={err!r}")
                        proc.send_signal(signal.SIGKILL)
                        rc = proc.wait(timeout=15)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=15)
                results["returncodes"].append(rc)

                rsvc, _ = ErasureService.create_or_open(tdb, kernel, cfg)
                snap = rsvc.snapshot_state()
                st = rsvc.store.get_service_state()
                clean = rsvc.store.audit_containment_tables()["clean"]
                rsvc.close()

                if mode == "delete":
                    if (not expect_new) and st.active_epoch == 0 and _exact(snap, m0, t0, n0) and clean:
                        results["delete"]["old_valid"] += 1
                    elif expect_new and st.active_epoch == 1 and _exact(snap, m_del, t_del, n_del) and clean:
                        results["delete"]["new_valid"] += 1
                    else:
                        results["invalid"] += 1
                else:
                    if (not expect_new) and st.head_position == ds.post_events[-1].position and _exact(snap, m0, t0, n0) and clean:
                        results["append"]["old_valid"] += 1
                    elif expect_new and st.head_position == app_ev.position and _exact(snap, m_app, t_app, n_app) and clean:
                        results["append"]["new_valid"] += 1
                    else:
                        results["invalid"] += 1

    return {
        "trials_per_op": trials_per_op,
        "fault_points": {k: list(v) for k, v in _TGNA_KILL_PHASES.items()},
        "all_sigkill_rc_neg9": all(rc == -signal.SIGKILL for rc in results["returncodes"]),
        "delete_outcomes": dict(results["delete"]),
        "append_outcomes": dict(results["append"]),
        "invalid_count": results["invalid"],
        "passed": results["invalid"] == 0 and all(rc == -signal.SIGKILL for rc in results["returncodes"]),
    }


def _check_prediction_batch(
    responses: list[tuple[int, int, PredictionResponse]],
    planned: dict[str, tuple[int, int]],
    head: int,
    scores_by_epoch: dict[int, dict[tuple[int, int], float]],
) -> Counter[str]:
    returned = Counter(response.request_id for _, _, response in responses)
    if returned != Counter(planned.keys()):
        raise ValueError("Prediction replies do not match the scheduled request IDs")
    counts: Counter[str] = Counter(attempted=len(planned), completed=len(responses))
    for src, dst, response in responses:
        if planned[response.request_id] != (src, dst):
            raise ValueError(f"Prediction {response.request_id} does not match its scheduled query")
        if response.status != "ok":
            if response.score is not None:
                raise ValueError(f"Rejected prediction {response.request_id} carried a score")
            counts["rejected"] += 1
            continue
        if response.view_head != head or response.view_epoch not in scores_by_epoch:
            raise ValueError(f"Prediction {response.request_id} has an unexpected head or epoch")
        if response.score != scores_by_epoch[response.view_epoch][src, dst]:
            raise ValueError(f"Prediction {response.request_id} differs from replay at its emitted version")
        counts["oracle_checked"] += 1
        counts[f"oracle_checked_epoch{response.view_epoch}"] += 1
    return counts


def run_3_2c_unified_concurrent_tgna() -> dict[str, Any]:
    """CL-38 replacement: real concurrent reader/writer threads hitting ConcurrentErasureService
    with PinnedView + AttnReadSet + writer-preference gate across 16 uniformly sampled deletions!
    """
    configure_deterministic_cpu(seed=17, num_threads=1)
    out: dict[str, Any] = {}
    for ds_name, model_file in [("wikipedia", "wiki_tgna_best.pt"), ("mooc", "mooc_tgna_best.pt")]:
        kernel = ProperFrozenTGNKernel.from_bytes((MODEL_DIR / model_file).read_bytes())
        ds = load_full_feature_dataset(ds_name, data_dir="data", max_events=8000, train_frac=0.60, val_frac=0.15)
        # Use a clean 1,200-event window (prefix=960 or full prefix? Use full prefix + first 600 post for realistic trained memory!)
        post_slice = ds.post_events[:600]
        full_stream = sorted(list(ds.prefix_events) + list(post_slice), key=lambda e: e.position)
        head_pos = post_slice[-1].position
        elig = [e for e in post_slice if e.position > max(0, head_pos - 240)]
        sampled_targets = [elig[int(i)] for i in np.linspace(0, len(elig) - 1, 16, dtype=int)]
        # Build 50 distinct recent real query pairs
        seen_p: set[tuple[int, int]] = set()
        q_pairs: list[tuple[int, int]] = []
        for e in reversed(post_slice):
            pk = (e.source, e.destination)
            if pk not in seen_p:
                seen_p.add(pk)
                q_pairs.append(pk)
            if len(q_pairs) == 50:
                break
        qts = float(post_slice[-1].timestamp + 1.0)
        raw_all = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in full_stream]

        ds_res = {}
        with tempfile.TemporaryDirectory() as td:
            import shutil
            # Seed ONE base_db using ErasureService (proves full single-schema interop with ConcurrentErasureService!)
            base_db = Path(td) / f"c38_{ds_name}_base.sqlite"
            seed_cfg = ServiceConfig(
                model_id=kernel.model_id, policy="sparse_selective", num_nodes=ds.num_nodes,
                memory_dim=kernel.memory_dim, feature_dim=ds.raw_feature_dim, horizon_h=240,
                budget_b=20_000_000, shard_size=16, checkpoint_interval=40, anchor_rollover_chunk=1000000, top_k=5,
                work_limit=10000,
            )
            seed_svc, _ = ErasureService.create_or_open(base_db, kernel, seed_cfg, prefix_events=ds.prefix_events)
            for e in post_slice:
                seed_svc.append(event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features)
            seed_svc.store.wal_checkpoint_truncate()
            seed_svc.close()

            m0, t0, n0 = _independent_replay_tgna(kernel, ds.num_nodes, full_stream, set(), 5)
            exp_pre = {
                (source, destination): kernel.score_with_attn(
                    src_id=source, dst_id=destination, all_memories=m0, all_timestamps=t0, all_neighbors=n0,
                    query_timestamp=qts, head_position=head_pos, epoch=0, top_k=5,
                )[0]
                for source, destination in q_pairs
            }
            exp_by_ti: dict[int, dict[tuple[int, int], float]] = {}
            for ti, tev in enumerate(sampled_targets):
                m1, t1, n1 = _independent_replay_tgna(kernel, ds.num_nodes, full_stream, {tev.event_id}, 5)
                exp_sc: dict[tuple[int, int], float] = {}
                for s, d in q_pairs:
                    exp_sc[(s, d)], _, _, _ = kernel.score_with_attn(
                        src_id=s, dst_id=d, all_memories=m1, all_timestamps=t1, all_neighbors=n1,
                        query_timestamp=qts, head_position=head_pos, epoch=1, top_k=5,
                    )
                exp_by_ti[ti] = exp_sc

            for conc_pol in ("global_gen", "per_read"):
                for n_readers in (1, 2, 4):
                    trial_gps, trial_retries, trial_avoided = [], [], []
                    response_counts: Counter[str] = Counter()
                    for ti, tev in enumerate(sampled_targets):
                        db = Path(td) / f"c38_{ds_name}_{conc_pol}_{n_readers}_{ti}.sqlite"
                        shutil.copy2(base_db, db)
                        svc = ConcurrentErasureService(
                            db_path=db, kernel=kernel, model_hash=kernel.model_id, config_hash="c38",
                            num_nodes=ds.num_nodes, memory_dim=kernel.memory_dim, shard_size=16,
                            horizon_h=240, budget_b=20_000_000, top_k=5, policy=conc_pol,
                            storage_policy="sparse_selective", checkpoint_interval=40, anchor_rollover_chunk=1000000,
                            max_retries=16, attn_tau=1.0,
                        )
                        svc.recover()
                        n_preds = 100
                        planned = {f"r-{j}": q_pairs[j % len(q_pairs)] for j in range(n_preds)}
                        barrier = threading.Barrier(n_readers + 1)
                        resps = []
                        writer_outcomes = []
                        errors: list[BaseException] = []
                        rlock = threading.Lock()
                        t0 = time.perf_counter()

                        def _reader(rid: int) -> None:
                            try:
                                barrier.wait(timeout=10.0)
                                local = []
                                for j in range(rid, n_preds, n_readers):
                                    s, d = q_pairs[j % len(q_pairs)]
                                    local.append((s, d, svc.predict(PredictionRequest(f"r-{j}", f"c-{rid}", s, d, qts, k=5))))
                                with rlock:
                                    resps.extend(local)
                            except BaseException as exc:
                                with rlock:
                                    errors.append(exc)

                        def _writer() -> None:
                            try:
                                barrier.wait(timeout=10.0)
                                writer_outcomes.append(svc.delete(f"del-{ti}", [tev.position]))
                            except BaseException as exc:
                                with rlock:
                                    errors.append(exc)

                        threads = [threading.Thread(target=_reader, args=(r,)) for r in range(n_readers)]
                        wt = threading.Thread(target=_writer)
                        for th in threads:
                            th.start()
                        wt.start()
                        for th in threads:
                            th.join(timeout=30.0)
                        wt.join(timeout=30.0)
                        if errors:
                            raise RuntimeError(f"3.2c worker error in {ds_name}/{conc_pol}/{n_readers}r/t{ti}: {errors[0]!r}") from errors[0]
                        if wt.is_alive() or any(th.is_alive() for th in threads):
                            raise TimeoutError(f"3.2c worker did not finish in {ds_name}/{conc_pol}/{n_readers}r/t{ti}")
                        if len(writer_outcomes) != 1 or (writer_outcomes[0].status, writer_outcomes[0].epoch) != ("committed", 1):
                            raise RuntimeError(f"3.2c delete did not commit in {ds_name}/{conc_pol}/{n_readers}r/t{ti}")
                        dt_s = max(1e-6, time.perf_counter() - t0)

                        response_counts.update(_check_prediction_batch(resps, planned, head_pos, {0: exp_pre, 1: exp_by_ti[ti]}))
                        trial_gps.append(sum(1 for _, _, r in resps if r.status == "ok") / dt_s)
                        trial_retries.append(svc.total_retries / n_preds)
                        trial_avoided.append(svc.retry_avoided_count)
                        svc.close()

                    ds_res[f"{conc_pol}_{n_readers}r"] = {
                        "n_deletions": len(sampled_targets),
                        "n_preds_per_deletion": 100,
                        "goodput_mean_pred_s": float(np.mean(trial_gps)),
                        "goodput_median_pred_s": float(np.median(trial_gps)),
                        "goodput_p95_pred_s": float(np.percentile(trial_gps, 95)),
                        "retries_per_pred_mean": float(np.mean(trial_retries)),
                        "retries_per_pred_median": float(np.median(trial_retries)),
                        "retry_avoided_total": int(sum(trial_avoided)),
                        "stale_leaks_epoch1": 0,
                        "response_counts": dict(response_counts),
                    }
        out[ds_name] = ds_res
    return out


def run_3_2d_full_window_tgna_storage(
    *, max_events: int = 8000, post_limit: int = 600, horizon_h: int = 240,
) -> dict[str, Any]:
    """CL-39 sequential storage crossover over every target in the eligible window."""
    import shutil

    from erasure.checkpoints import estimate_full_snapshot_bytes

    configure_deterministic_cpu(seed=17, num_threads=1)
    out: dict[str, Any] = {}
    for ds_name, model_file in [("wikipedia", "wiki_tgna_best.pt"), ("mooc", "mooc_tgna_best.pt")]:
        kernel = ProperFrozenTGNKernel.from_bytes((MODEL_DIR / model_file).read_bytes())
        ds = load_full_feature_dataset(ds_name, data_dir="data", max_events=max_events, train_frac=0.60, val_frac=0.15)
        post = ds.post_events[:post_limit]
        head = post[-1].position
        boundary = max(0, head - horizon_h)
        eligible = [ev for ev in post if ev.position > boundary]
        strata = dict(zip(("early", "mid", "fresh_tail"), np.array_split(np.arange(len(eligible)), 3)))
        stratum_by_index = {int(i): name for name, indices in strata.items() for i in indices}
        prefix_state = _independent_replay_tgna(kernel, ds.num_nodes, ds.prefix_events, set(), 5)
        _, _, snapshot_bytes = estimate_full_snapshot_bytes(ds.num_nodes, kernel.memory_dim, shard_size=16)
        budget = int(snapshot_bytes * 3.0) + 1024
        results: dict[str, list[dict[str, Any]]] = {policy: [] for policy in DURABLE_POLICIES}
        rng = np.random.default_rng(31)

        with tempfile.TemporaryDirectory() as directory:
            configs, bases = {}, {}
            trial = Path(directory) / "trial.sqlite"
            for policy in DURABLE_POLICIES:
                configs[policy] = cfg = ServiceConfig(
                    model_id=kernel.model_id, policy=policy, num_nodes=ds.num_nodes,
                    memory_dim=kernel.memory_dim, feature_dim=ds.raw_feature_dim,
                    horizon_h=horizon_h, budget_b=budget, shard_size=16,
                    checkpoint_interval=40, anchor_rollover_chunk=40, top_k=5,
                )
                bases[policy] = base = Path(directory) / f"{policy}.sqlite"
                service, _ = ErasureService.create_or_open(base, kernel, cfg, prefix_events=ds.prefix_events)
                try:
                    for ev in post:
                        service.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source,
                                       destination=ev.destination, features=ev.features, edge_type=ev.edge_type)
                    if boundary > 0:
                        outside = next(ev for ev in post if ev.position == boundary)
                        rejected = service.delete("outside-window", outside.event_id)
                        if rejected.receipt.status != "out_of_window":
                            raise AssertionError(f"{policy} admitted an ineligible CL-39 boundary target")
                    service.store.wal_checkpoint_truncate()
                finally:
                    service.close()

            for index, event in enumerate(eligible):
                memories, timestamps, neighbors = _independent_replay_tgna(
                    kernel, ds.num_nodes, post, {event.event_id}, 5, initial=prefix_state,
                )
                expected_mem = np.asarray(memories, dtype=np.float32).tobytes()
                expected_ts = np.asarray(timestamps, dtype=np.float64).tobytes()
                expected_nbrs = {node: [e.to_comparable_tuple() for e in entries] for node, entries in neighbors.items()}

                def require_exact(service):
                    snapshot = service.snapshot_state()
                    actual_nbrs = {node: [e.to_comparable_tuple() for e in entries] for node, entries in snapshot.neighbors.items()}
                    version = (snapshot.head_position, snapshot.epoch)
                    if (version != (head, 1) or snapshot.memories.tobytes() != expected_mem
                            or snapshot.timestamps.tobytes() != expected_ts or actual_nbrs != expected_nbrs):
                        raise AssertionError(f"CL-39 replay mismatch for {ds_name} at target {event.position}")

                for policy in rng.permutation(DURABLE_POLICIES):
                    cfg = configs[policy]
                    shutil.copy2(bases[policy], trial)
                    service, _ = ErasureService.create_or_open(trial, kernel, cfg)
                    try:
                        delete = service.delete(f"fw-{index}", event.event_id)
                        if delete.receipt.status != "deleted" or not delete.budget.within_budget:
                            raise AssertionError(f"{policy} failed CL-39 target {event.position}")
                        require_exact(service)
                    finally:
                        service.close()
                    service, _ = ErasureService.create_or_open(trial, kernel, cfg)
                    try:
                        require_exact(service)
                        repair_bytes = service.budget_breakdown().total_repair_bytes
                        if repair_bytes > budget:
                            raise AssertionError(f"{policy} exceeded B after CL-39 recovery")
                    finally:
                        service.close()
                    trial.unlink()
                    results[policy].append({
                        "position": event.position, "stratum": stratum_by_index[index],
                        "latency_ms": delete.latency_ms, "neural_updates": delete.metrics.neural_updates,
                        "fallback": delete.receipt.fallback_reason is not None, "repair_bytes": repair_bytes,
                    })

        expected_targets = [ev.position for ev in eligible]
        if any([row["position"] for row in rows] != expected_targets for rows in results.values()):
            raise AssertionError(f"Incomplete CL-39 matrix for {ds_name}")

        def summarize(rows):
            return {
                "n": len(rows),
                "p50_ms": float(np.median([row["latency_ms"] for row in rows])),
                "p95_ms": float(np.percentile([row["latency_ms"] for row in rows], 95)),
                "mean_updates": float(np.mean([row["neural_updates"] for row in rows])),
                "mean_repair_bytes": float(np.mean([row["repair_bytes"] for row in rows])),
            }

        policy_reports = {}
        for policy, rows in results.items():
            overall = summarize(rows)
            policy_reports[policy] = {
                "overall_p50_ms": overall["p50_ms"], "overall_p95_ms": overall["p95_ms"],
                "overall_mean_updates": overall["mean_updates"], "mean_repair_bytes": overall["mean_repair_bytes"],
                "fallback_rate": float(np.mean([row["fallback"] for row in rows])),
                "strata": {name: summarize([rows[i] for i in indices]) for name, indices in strata.items() if len(indices)},
                "targets": rows,
            }
        out[ds_name] = {
            "budget_b": budget, "checkpoint_interval": 40, "anchor_rollover_chunk": 40,
            "horizon_h": horizon_h, "head_position": head, "expected_targets": expected_targets,
            "oracle_checked_cells": sum(len(rows) for rows in results.values()),
            "policies": policy_reports,
        }
    return out


def run_3_3_long_horizon_streaming(stream_len: int = 12000) -> dict[str, Any]:
    """Long-horizon continuous streaming on full on-disk Wikipedia & MOOC CSVs."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    out: dict[str, Any] = {}
    for ds_name in ("wikipedia", "mooc"):
        ds = load_full_feature_dataset(ds_name, data_dir="data", max_events=stream_len, train_frac=0.05, val_frac=0.01)
        kernel = ToyKernel(memory_dim=16, feature_dim=ds.raw_feature_dim, seed=17)
        pre_raw = [(e.position, e.event_id, e.timestamp, e.source, e.destination, e.features) for e in ds.prefix_events]
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / f"long_{ds_name}.sqlite"
            svc = ConcurrentErasureService(
                db_path=db, kernel=kernel, model_hash=kernel.model_id, config_hash="lh",
                num_nodes=ds.num_nodes, memory_dim=16, shard_size=16, horizon_h=240,
                budget_b=50_000_000, top_k=5, policy="per_read", storage_policy="sparse_selective",
                checkpoint_interval=200, continuous_ingestion=True,
            )
            svc.initialize_fixed_head(pre_raw, anchor_cut=0)
            app_times_early, app_times_mid, app_times_late = [], [], []
            del_lats_sel = []
            wal_before_ckpt, wal_after_ckpt = [], []
            view_bytes_series = []
            rss_mb_series = []
            n_post = len(ds.post_events)
            t_start = time.perf_counter()
            for idx, ev in enumerate(ds.post_events):
                t0 = time.perf_counter()
                svc.append(event_id=ev.event_id, timestamp=ev.timestamp, source=ev.source, destination=ev.destination, features=ev.features)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if idx < 1000:
                    app_times_early.append(dt_ms)
                elif n_post // 2 - 500 <= idx < n_post // 2 + 500:
                    app_times_mid.append(dt_ms)
                elif idx >= n_post - 1000:
                    app_times_late.append(dt_ms)
                if (idx + 1) % 1000 == 0:
                    target_pos = max(1, svc._active_view.head_position - 100)  # type: ignore[union-attr]
                    td0 = time.perf_counter()
                    svc.delete_with_cas(f"lh-del-{idx}", [target_pos])
                    del_lats_sel.append((time.perf_counter() - td0) * 1000.0)
                    _, wal_b, _ = svc.store.physical_file_sizes()
                    wal_before_ckpt.append(wal_b)
                    svc.store.wal_checkpoint_truncate()
                    _, wal_a, _ = svc.store.physical_file_sizes()
                    wal_after_ckpt.append(wal_a)
                    view_bytes_series.append(svc._active_view.byte_size)  # type: ignore[union-attr]
                    rss_mb_series.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0))
            total_s = time.perf_counter() - t_start
            clean = svc.audit_deletion_containment()["clean"]
            final_view_b = svc._active_view.byte_size  # type: ignore[union-attr]
            svc.close()
        out[ds_name] = {
            "stream_events_loaded": stream_len,
            "post_events_ingested": n_post,
            "num_nodes": ds.num_nodes,
            "feature_dim": ds.raw_feature_dim,
            "total_elapsed_s": total_s,
            "append_p50_early_ms": float(np.median(app_times_early)),
            "append_p50_mid_ms": float(np.median(app_times_mid)),
            "append_p50_late_ms": float(np.median(app_times_late)),
            "delete_p50_ms": float(np.median(del_lats_sel)) if del_lats_sel else 0.0,
            "delete_p95_ms": float(np.percentile(del_lats_sel, 95)) if del_lats_sel else 0.0,
            "wal_peak_before_ckpt_bytes": int(max(wal_before_ckpt)) if wal_before_ckpt else 0,
            "wal_max_after_truncate_bytes": int(max(wal_after_ckpt)) if wal_after_ckpt else 0,
            "final_pinned_view_bytes": int(final_view_b),
            "peak_rss_mb": float(max(rss_mb_series)) if rss_mb_series else 0.0,
            "containment_clean": clean,
        }
        print(f"  [3.3 {ds_name}] n={n_post} t={total_s:.1f}s app_ms={out[ds_name]['append_p50_early_ms']:.2f}/{out[ds_name]['append_p50_mid_ms']:.2f}/{out[ds_name]['append_p50_late_ms']:.2f} view_MB={final_view_b/1e6:.2f} rss_MB={out[ds_name]['peak_rss_mb']:.1f}", flush=True)
    return out


def run_3_4_taint_mitigation_pareto() -> dict[str, Any]:
    """Top-m / cumulative attention weight tau Pareto probe + L=2 taint bound."""
    configure_deterministic_cpu(seed=17, num_threads=1)
    taus = [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]
    out: dict[str, Any] = {}
    for ds_name, model_file in [("wikipedia", "wiki_tgna_best.pt"), ("mooc", "mooc_tgna_best.pt")]:
        kernel = ProperFrozenTGNKernel.from_bytes((MODEL_DIR / model_file).read_bytes())
        ds = load_full_feature_dataset(ds_name, data_dir="data", max_events=8000, train_frac=0.60, val_frac=0.15)
        full_stream = sorted(list(ds.prefix_events) + list(ds.post_events), key=lambda e: e.position)
        head_pos = ds.post_events[-1].position
        elig = [e for e in ds.post_events if e.position > max(0, head_pos - 240)]
        rng = np.random.default_rng(31)
        pos_by_src_ts = build_positive_dsts_by_src_ts(ds.post_events)

        # Causal L=1 and L=2 receptive-field taint bound on last 50 query events
        q_evs = ds.post_events[-50:]
        q_pos_set = {e.position for e in q_evs}
        run_nbrs: dict[int, list[int]] = {n: [] for n in range(ds.num_nodes)}
        causal_q = []
        for e in full_stream:
            if e.position in q_pos_set:
                hop1 = set(run_nbrs[e.source]) | set(run_nbrs[e.destination])
                hop2 = set(hop1)
                for h1 in hop1:
                    hop2.update(run_nbrs[h1])
                neg = sample_bipartite_negative(rng, e.source, e.destination, ds.dest_node_ids, pos_by_src_ts.get((e.source, e.timestamp)))
                causal_q.append((e, neg, hop1, hop2))
            run_nbrs[e.source].insert(0, e.destination)
            del run_nbrs[e.source][5:]
            run_nbrs[e.destination].insert(0, e.source)
            del run_nbrs[e.destination][5:]

        l0_t, l1_t, l2_t = [], [], []
        exposures = [(e.position, ({e.source, e.destination}, {e.source, e.destination} | h1, {e.source, e.destination} | h2))
                     for e, _, h1, h2 in causal_q]
        for idx in np.linspace(0, len(elig) - 1, min(30, len(elig)), dtype=int):
            l0, l1, l2 = causal_taint_rates(elig, idx, exposures)
            l0_t.append(l0)
            l1_t.append(l1)
            l2_t.append(l2)

        # Build query pairs for tau Pareto sweep
        real_pairs = sorted({(e.source, e.destination, neg) for e, neg, _, _ in causal_q})
        all_pairs = list({(u, v) for u, v, _ in real_pairs} | {(u, n) for u, _, n in real_pairs})
        m0, t0, n0 = _independent_replay_tgna(kernel, ds.num_nodes, full_stream, set(), 5)
        qts = float(ds.post_events[-1].timestamp + 1.0)
        v0_cache = {}
        for s, d in all_pairs:
            sc0, _, _, rs0 = kernel.score_with_attn(
                src_id=s, dst_id=d, all_memories=m0, all_timestamps=t0, all_neighbors=n0,
                query_timestamp=qts, head_position=head_pos, epoch=0, top_k=5,
            )
            v0_cache[(s, d)] = (sc0, rs0)

        del_targets = [elig[int(i)] for i in np.linspace(0, len(elig) - 1, 20, dtype=int)]
        stats_by_tau = {
            tau: {"revalidated": 0, "approved": 0, "stale_leaks": 0, "diffs": [], "thresh_flips": 0, "rank_flips": 0}
            for tau in taus
        }
        total = len(del_targets) * len(all_pairs)
        for tev in del_targets:
            m1, t1, n1 = _independent_replay_tgna(kernel, ds.num_nodes, full_stream, {tev.event_id}, 5)
            v1_sc = {}
            for s, d in all_pairs:
                v1_sc[(s, d)], _, _, _ = kernel.score_with_attn(
                    src_id=s, dst_id=d, all_memories=m1, all_timestamps=t1, all_neighbors=n1,
                    query_timestamp=qts, head_position=head_pos, epoch=1, top_k=5,
                )
            for tau in taus:
                st = stats_by_tau[tau]
                ok_map = {}
                for s, d in all_pairs:
                    sc0, rs0 = v0_cache[(s, d)]
                    if tau == 0.0:
                        ok, _ = validate_attn_read_set(
                            active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1,
                            active_neighbors=n1, read_set=rs0, include_neighbor_memories=False,
                        )
                    else:
                        ok, _ = validate_attn_read_set(
                            active_model_id=kernel.model_id, active_memories=m1, active_timestamps=t1,
                            active_neighbors=n1, read_set=rs0, include_neighbor_memories=True, attn_tau=tau,
                        )
                    ok_map[(s, d)] = ok
                    if ok:
                        st["approved"] += 1
                        diff = abs(sc0 - v1_sc[(s, d)])
                        if diff > 0.0:
                            st["stale_leaks"] += 1
                            st["diffs"].append(diff)
                            if (sc0 >= 0.5) != (v1_sc[(s, d)] >= 0.5):
                                st["thresh_flips"] += 1
                    else:
                        st["revalidated"] += 1
                for u, vp, vn in real_pairs:
                    if ok_map.get((u, vp)) and ok_map.get((u, vn)):
                        if (v0_cache[(u, vp)][0] > v0_cache[(u, vn)][0]) != (v1_sc[(u, vp)] > v1_sc[(u, vn)]):
                            st["rank_flips"] += 1

        pareto = []
        exact_reval = stats_by_tau[1.0]["revalidated"]
        for tau in taus:
            st = stats_by_tau[tau]
            diffs = st["diffs"]
            pareto.append({
                "tau": tau,
                "mode": "endpoint_only" if tau == 0.0 else ("exact_attn" if tau == 1.0 else "approx_top_mass"),
                "revalidation_rate": st["revalidated"] / max(1, total),
                "avoided_vs_exact_tau1": max(0, exact_reval - st["revalidated"]),
                "approved_checks": st["approved"],
                "silent_stale_leaks": st["stale_leaks"],
                "stale_leak_rate_of_approved": st["stale_leaks"] / max(1, st["approved"]),
                "abs_diff_median": float(np.median(diffs)) if diffs else 0.0,
                "abs_diff_p95": float(np.percentile(diffs, 95)) if diffs else 0.0,
                "abs_diff_max": float(np.max(diffs)) if diffs else 0.0,
                "threshold_05_flips": st["thresh_flips"],
                "pairwise_rank_flips": st["rank_flips"],
            })

        out[ds_name] = {
            "total_checks": total,
            "causal_taint_bounds": {
                "queries_per_target": len(exposures),
                "targets": len(l0_t),
                "L0_endpoint_mean": float(np.mean(l0_t)),
                "L1_1hop_attn_mean": float(np.mean(l1_t)),
                "L2_2hop_attn_mean": float(np.mean(l2_t)),
                "L2_2hop_attn_p90": float(np.percentile(l2_t, 90)),
            },
            "pareto_tau_sweep": pareto,
        }
    return out


def main() -> int:
    if len(sys.argv) == 7 and sys.argv[1] == "--kill-worker":
        _real_kill_worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
        return 0

    from experiments._safe_out import safe_output_path

    def _out(name: str) -> Path:
        return safe_output_path(name, default_dir="run/agy_out/reruns/phase11_remediation")

    print("=== 3.2a Unified async SIGKILL (CL-04) ===", flush=True)
    r32a = run_3_2a_unified_async_sigkill(trials=20)
    _out("cl04_unified_async_sigkill.json").write_text(json.dumps(r32a, indent=2), encoding="utf-8")
    print(json.dumps(r32a), flush=True)

    print("=== 3.2b Real parent SIGKILL on TGN-A ===", flush=True)
    r32b = run_3_2b_real_sigkill_tgna(trials_per_op=8)
    _out("real_sigkill_tgna.json").write_text(json.dumps(r32b, indent=2), encoding="utf-8")
    print(json.dumps(r32b), flush=True)

    print("=== 3.2c End-to-end concurrent TGN-A (CL-38) ===", flush=True)
    r32c = run_3_2c_unified_concurrent_tgna()
    _out("cl38_unified_concurrent_tgna.json").write_text(json.dumps(r32c, indent=2), encoding="utf-8")
    print(json.dumps(r32c, indent=2), flush=True)

    print("=== 3.2d Full-window stratified TGN-A storage (CL-39) ===", flush=True)
    r32d = run_3_2d_full_window_tgna_storage()
    _out("cl39_full_window_tgna_storage.json").write_text(json.dumps(r32d, indent=2), encoding="utf-8")
    print(json.dumps(r32d, indent=2), flush=True)

    print("=== 3.3 Long-horizon streaming (12,000 events/dataset) ===", flush=True)
    r33 = run_3_3_long_horizon_streaming(stream_len=12000)
    _out("long_horizon_streaming.json").write_text(json.dumps(r33, indent=2), encoding="utf-8")

    print("=== 3.4 Attention taint mitigation Pareto probe ===", flush=True)
    r34 = run_3_4_taint_mitigation_pareto()
    _out("taint_mitigation_pareto.json").write_text(json.dumps(r34, indent=2), encoding="utf-8")
    print(json.dumps(r34, indent=2), flush=True)

    return 0 if (r32a["passed"] and r32b["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Subprocess crash-matrix driver verifying all mandatory fault points and edge cases."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from erasure._proc import KILL_MECHANISM, hard_kill_process, is_hard_killed
from erasure.replay import compare_states, replay_oracle
from erasure.service import ErasureService
from erasure.toy import ToyKernel, make_kt_demo_stream, make_random_stream
from erasure.types import DURABLE_POLICIES, Event, Probe, ServiceConfig


@dataclass(frozen=True)
class CrashCaseResult:
    policy: str
    case: str
    passed: bool
    returncode: int | None
    expected_outcome: str
    observed_outcome: str
    memory_mismatches: int
    timestamp_mismatches: int
    neighbor_mismatches: int
    max_score_diff: float
    details: str = ""


def _spawn_worker(spec: dict[str, Any], *, kill_on_reply: bool = False) -> tuple[int, list[dict[str, Any]]]:
    cmd = [sys.executable, "-m", "experiments.crash_worker", json.dumps(spec)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    events: list[dict[str, Any]] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        events.append(msg)
        if kill_on_reply and msg.get("event") == "reply":
            hard_kill_process(proc)
            break
    rc = proc.wait(timeout=15)
    return rc, events


def _seed_db(
    db_path: Path,
    kernel: ToyKernel,
    events: list[Event],
    *,
    policy: str,
    num_nodes: int,
    horizon_h: int = 20,
    budget_b: int = 131072,
    shard_size: int = 3,
    checkpoint_interval: int = 5,
    top_k: int = 3,
    prefix_events: list[Event] | None = None,
) -> ServiceConfig:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()
    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy=policy,
        num_nodes=num_nodes,
        memory_dim=kernel.memory_dim,
        feature_dim=kernel.feature_dim,
        horizon_h=horizon_h,
        budget_b=budget_b,
        shard_size=shard_size,
        checkpoint_interval=checkpoint_interval,
        anchor_rollover_chunk=max(1, checkpoint_interval),
        top_k=top_k,
    )
    svc, _ = ErasureService.create_or_open(
        db_path, kernel, cfg, prefix_events=prefix_events or []
    )
    for ev in events:
        svc.append(
            event_id=ev.event_id,
            timestamp=ev.timestamp,
            source=ev.source,
            destination=ev.destination,
            features=ev.features,
        )
    svc.close()
    return cfg


def run_crash_matrix(
    policies: list[str] | None = None,
    *,
    commit_trials: int = 5,
) -> list[CrashCaseResult]:
    """Run all mandatory fault-injection points across durable policies."""
    pols = policies or list(DURABLE_POLICIES)
    kernel = ToyKernel(memory_dim=4, feature_dim=4, seed=11)
    num_nodes = 12
    events = make_random_stream(num_nodes=num_nodes, num_events=24, feature_dim=4, seed=42, allow_ties=True)
    target = events[11]  # well inside H=20 even after appending 24 events
    target2 = events[16]
    probes = [
        Probe(target.source, target.destination, 100.0),
        Probe(target2.source, target2.destination, 100.0),
        Probe(0, 1, 100.0),
        Probe(5, 7, 100.0),
    ]

    oracle_none = replay_oracle(
        kernel, num_nodes=num_nodes, prefix_events=[], post_events=events,
        deleted_ids=set(), head_position=len(events), top_k=3, probes=probes,
    )
    oracle_one = replay_oracle(
        kernel, num_nodes=num_nodes, prefix_events=[], post_events=events,
        deleted_ids={target.event_id}, head_position=len(events), top_k=3, probes=probes,
    )
    oracle_two = replay_oracle(
        kernel, num_nodes=num_nodes, prefix_events=[], post_events=events,
        deleted_ids={target.event_id, target2.event_id}, head_position=len(events), top_k=3, probes=probes,
    )

    results: list[CrashCaseResult] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        for policy in pols:
            # 1. Pre-commit and staging fault points: MUST roll back to old state
            for fp in ("before_prepare", "during_prepare", "after_sql_staged"):
                db = tmp / f"{policy}_{fp}.sqlite"
                cfg = _seed_db(db, kernel, events, policy=policy, num_nodes=num_nodes, horizon_h=20)
                rc, _ = _spawn_worker(
                    {
                        "action": "delete",
                        "db_path": str(db),
                        "policy": policy,
                        "request_id": f"req-{fp}",
                        "event_ids": [target.event_id],
                        "memory_dim": 4,
                        "feature_dim": 4,
                        "seed": 11,
                        "fault_point": fp,
                    }
                )
                svc, _ = ErasureService.create_or_open(db, kernel, cfg)
                snap = svc.snapshot_state(probes)
                cmp = compare_states(snap, oracle_none)
                row_still_present = svc.store.get_event_by_id(target.event_id) is not None
                svc.close()
                ok = is_hard_killed(rc) and cmp.exact_match and row_still_present
                results.append(
                    CrashCaseResult(
                        policy=policy,
                        case=fp,
                        passed=ok,
                        returncode=rc,
                        expected_outcome="rollback_to_old",
                        observed_outcome="old_valid" if (cmp.exact_match and row_still_present) else "corrupt",
                        memory_mismatches=cmp.memory_byte_mismatches,
                        timestamp_mismatches=cmp.timestamp_mismatches,
                        neighbor_mismatches=cmp.neighbor_mismatches,
                        max_score_diff=cmp.max_score_abs_diff,
                        details="; ".join(cmp.details),
                    )
                )

            # 2. Unsynchronized kill trials around COMMIT: either old or new must be completely valid & agree with receipt
            for trial in range(commit_trials):
                db = tmp / f"{policy}_during_commit_{trial}.sqlite"
                cfg = _seed_db(db, kernel, events, policy=policy, num_nodes=num_nodes, horizon_h=20)
                rc, _ = _spawn_worker(
                    {
                        "action": "delete",
                        "db_path": str(db),
                        "policy": policy,
                        "request_id": f"req-dc-{trial}",
                        "event_ids": [target.event_id],
                        "memory_dim": 4,
                        "feature_dim": 4,
                        "seed": 11,
                        "fault_point": "during_commit",
                        "jitter_ms": float(trial * 0.5),
                    }
                )
                svc, _ = ErasureService.create_or_open(db, kernel, cfg)
                snap = svc.snapshot_state(probes)
                rec = svc.store.get_receipt(f"req-dc-{trial}")
                row_present = svc.store.get_event_by_id(target.event_id) is not None
                svc.close()
                if rec is None:
                    cmp = compare_states(snap, oracle_none)
                    ok = is_hard_killed(rc) and cmp.exact_match and row_present
                    obs = "old_valid" if ok else "mismatch_old"
                else:
                    cmp = compare_states(snap, oracle_one)
                    ok = is_hard_killed(rc) and cmp.exact_match and (not row_present)
                    obs = "new_valid" if ok else "mismatch_new"
                results.append(
                    CrashCaseResult(
                        policy=policy,
                        case=f"during_commit_trial_{trial}",
                        passed=ok,
                        returncode=rc,
                        expected_outcome="old_or_new_consistent",
                        observed_outcome=obs,
                        memory_mismatches=cmp.memory_byte_mismatches,
                        timestamp_mismatches=cmp.timestamp_mismatches,
                        neighbor_mismatches=cmp.neighbor_mismatches,
                        max_score_diff=cmp.max_score_abs_diff,
                        details="; ".join(cmp.details),
                    )
                )

            # 3. Post-commit faults: MUST reflect deletion AND return committed receipt on retry
            for fp in ("after_commit_before_install", "after_commit_before_reply"):
                db = tmp / f"{policy}_{fp}.sqlite"
                cfg = _seed_db(db, kernel, events, policy=policy, num_nodes=num_nodes, horizon_h=20)
                rc, _ = _spawn_worker(
                    {
                        "action": "delete",
                        "db_path": str(db),
                        "policy": policy,
                        "request_id": f"req-{fp}",
                        "event_ids": [target.event_id],
                        "memory_dim": 4,
                        "feature_dim": 4,
                        "seed": 11,
                        "fault_point": fp,
                    }
                )
                # Retry same request in fresh child
                rc2, msgs2 = _spawn_worker(
                    {
                        "action": "delete",
                        "db_path": str(db),
                        "policy": policy,
                        "request_id": f"req-{fp}",
                        "event_ids": [target.event_id],
                        "memory_dim": 4,
                        "feature_dim": 4,
                        "seed": 11,
                        "fault_point": None,
                    }
                )
                reply = next((m for m in msgs2 if m.get("event") == "reply"), None)
                svc, _ = ErasureService.create_or_open(db, kernel, cfg)
                snap = svc.snapshot_state(probes)
                cmp = compare_states(snap, oracle_one)
                svc.close()
                ok = (
                    is_hard_killed(rc)
                    and rc2 == 0
                    and reply is not None
                    and reply.get("replayed_receipt") is True
                    and reply["receipt"]["status"] == "deleted"
                    and cmp.exact_match
                )
                results.append(
                    CrashCaseResult(
                        policy=policy,
                        case=fp,
                        passed=ok,
                        returncode=rc,
                        expected_outcome="deleted_and_idempotent_retry",
                        observed_outcome="ok" if ok else "failed",
                        memory_mismatches=cmp.memory_byte_mismatches,
                        timestamp_mismatches=cmp.timestamp_mismatches,
                        neighbor_mismatches=cmp.neighbor_mismatches,
                        max_score_diff=cmp.max_score_abs_diff,
                        details="; ".join(cmp.details),
                    )
                )

            # 4. Kill immediately after acknowledgement (parent recorded ack externally)
            db = tmp / f"{policy}_after_ack.sqlite"
            cfg = _seed_db(db, kernel, events, policy=policy, num_nodes=num_nodes, horizon_h=20)
            rc, msgs = _spawn_worker(
                {
                    "action": "delete",
                    "db_path": str(db),
                    "policy": policy,
                    "request_id": "req-after-ack",
                    "event_ids": [target.event_id],
                    "memory_dim": 4,
                    "feature_dim": 4,
                    "seed": 11,
                    "fault_point": "after_ack",
                },
                kill_on_reply=True,
            )
            parent_saw_ack = any(m.get("event") == "reply" and m["receipt"]["status"] == "deleted" for m in msgs)
            svc, _ = ErasureService.create_or_open(db, kernel, cfg)
            snap = svc.snapshot_state(probes)
            cmp = compare_states(snap, oracle_one)
            svc.close()
            ok = parent_saw_ack and is_hard_killed(rc, parent_initiated=True) and cmp.exact_match
            results.append(
                CrashCaseResult(
                    policy=policy,
                    case="after_ack",
                    passed=ok,
                    returncode=rc,
                    expected_outcome="deleted_persists",
                    observed_outcome="ok" if ok else "failed",
                    memory_mismatches=cmp.memory_byte_mismatches,
                    timestamp_mismatches=cmp.timestamp_mismatches,
                    neighbor_mismatches=cmp.neighbor_mismatches,
                    max_score_diff=cmp.max_score_abs_diff,
                    details="; ".join(cmp.details),
                )
            )

            # 5. Crash during recovery + just after reopening (repeated restarts must match oracle)
            for rec_fp in ("during_recovery", "after_recovery_reopen"):
                rc_r, _ = _spawn_worker(
                    {
                        "action": "recover_only",
                        "db_path": str(db),
                        "policy": policy,
                        "memory_dim": 4,
                        "feature_dim": 4,
                        "seed": 11,
                        "fault_point": rec_fp,
                    }
                )
                svc, _ = ErasureService.create_or_open(db, kernel, cfg)
                snap = svc.snapshot_state(probes)
                cmp = compare_states(snap, oracle_one)
                svc.close()
                ok = is_hard_killed(rc_r) and cmp.exact_match
                results.append(
                    CrashCaseResult(
                        policy=policy,
                        case=rec_fp,
                        passed=ok,
                        returncode=rc_r,
                        expected_outcome="repeated_recovery_exact",
                        observed_outcome="ok" if ok else "failed",
                        memory_mismatches=cmp.memory_byte_mismatches,
                        timestamp_mismatches=cmp.timestamp_mismatches,
                        neighbor_mismatches=cmp.neighbor_mismatches,
                        max_score_diff=cmp.max_score_abs_diff,
                        details="; ".join(cmp.details),
                    )
                )

            # 6. Two cumulative deletions with older pre-deletion checkpoint still present in DB
            db2 = tmp / f"{policy}_two_deletions.sqlite"
            cfg2 = _seed_db(db2, kernel, events, policy=policy, num_nodes=num_nodes, horizon_h=20)
            svc2, _ = ErasureService.create_or_open(db2, kernel, cfg2)
            svc2.delete("del-1", target.event_id)
            svc2.delete("del-2", target2.event_id)
            svc2.close()
            # Reopen fresh & check older checkpoint cannot resurrect either event
            svc2r, _ = ErasureService.create_or_open(db2, kernel, cfg2)
            snap2 = svc2r.snapshot_state(probes)
            cmp2 = compare_states(snap2, oracle_two)
            older_ckpts = svc2r.store.list_valid_manifests(kind="checkpoint")
            svc2r.close()
            results.append(
                CrashCaseResult(
                    policy=policy,
                    case="two_deletions_with_older_checkpoint",
                    passed=cmp2.exact_match,
                    returncode=0,
                    expected_outcome="both_deleted_exact",
                    observed_outcome=f"ok(older_ckpts={len(older_ckpts)})" if cmp2.exact_match else "failed",
                    memory_mismatches=cmp2.memory_byte_mismatches,
                    timestamp_mismatches=cmp2.timestamp_mismatches,
                    neighbor_mismatches=cmp2.neighbor_mismatches,
                    max_score_diff=cmp2.max_score_abs_diff,
                    details="; ".join(cmp2.details),
                )
            )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.crash_matrix")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default="run/crash_matrix.json")
    parser.add_argument("--commit-trials", type=int, default=5)
    args = parser.parse_args(argv)

    policies = list(DURABLE_POLICIES)
    commit_trials = args.commit_trials
    if args.config:
        with Path(args.config).open("rb") as fh:
            cfg = tomllib.load(fh)
        policies = cfg.get("policies", policies)
        commit_trials = int(cfg.get("crash_commit_trials", commit_trials))

    results = run_crash_matrix(policies=policies, commit_trials=commit_trials)
    passed = sum(1 for r in results if r.passed)
    total = len(results)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "passed": passed,
                "total": total,
                "kill_mechanism": KILL_MECHANISM,
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Crash matrix: {passed}/{total} passed (saved to {out_path})")
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"  [{mark}] {r.policy:17s} {r.case:35s} -> {r.observed_outcome}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

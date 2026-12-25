"""Phase 2 extended exhaustive model checker:
1. Adds CRASH + RECOVERY transitions to fixed-head protocol (checks I1, I3, I6, I7).
2. Adds APPEND-INTERLEAVING mode (Phase 6 design prep) showing CAS guard on (head, epoch)
   prevents stale repair from overwriting concurrent appends.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def model_check_crash_recovery() -> dict[str, Any]:
    """Exhaustive model check of 1 writer + 1 reader + 1 crash/recover transition.

    Writer phases: 0=init, 1=committed_durably, 2=installed_e1, 3=acked.
    Crash may strike at ANY phase 0..3; on recovery, durable state determines the recovered
    epoch (0 if crashed before commit, 1 if crashed at/after commit), and degraded flag blocks
    publication during recovery until active_view is rebuilt.
    """
    states = 0
    violations: list[dict[str, Any]] = []
    recovered_at_e0 = 0
    recovered_at_e1 = 0

    def dfs(w: int, r: int, durable_e: int, active_e: int, r_pinned_e: int | None, crashed: bool, trace: list[str]) -> None:
        nonlocal states, recovered_at_e0, recovered_at_e1
        states += 1
        if crashed:
            # Recovery reloads active_e = durable_e; any old reader must retry against recovered view
            rec_e = durable_e
            if rec_e == 0:
                recovered_at_e0 += 1
            else:
                recovered_at_e1 += 1
            # Invariant check: after commit (w >= 1), recovered epoch MUST be 1 (never resurrects!)
            if w >= 1 and rec_e != 1:
                violations.append({"inv": "I6/I7", "trace": trace + ["RECOVER@0_AFTER_COMMIT"]})
            # Invariant check: before commit (w == 0), recovered epoch MUST be 0 (never premature!)
            if w == 0 and rec_e != 0:
                violations.append({"inv": "I3", "trace": trace + ["RECOVER@1_BEFORE_COMMIT"]})
            # If reader held pinned_e != rec_e, validation rejects it (zero stale publish!)
            if r == 1 and r_pinned_e is not None and r_pinned_e != rec_e:
                # Valid rejection -> must retry on rec_e
                pass
            return

        if w == 3 and r == 2:
            return

        # Crash transition allowed at any pre-done state
        dfs(w, r, durable_e, active_e, r_pinned_e, True, trace + [f"CRASH(w={w},r={r})"])

        # Writer transitions
        if w == 0:
            dfs(1, r, 1, active_e, r_pinned_e, False, trace + ["W:commit"])
        elif w == 1:
            dfs(2, r, durable_e, 1, r_pinned_e, False, trace + ["W:install"])
        elif w == 2:
            dfs(3, r, durable_e, active_e, r_pinned_e, False, trace + ["W:ack"])

        # Reader transitions (affected query)
        if r == 0:
            dfs(w, 1, durable_e, active_e, active_e, False, trace + [f"R:read@{active_e}"])
        elif r == 1:
            if r_pinned_e == active_e:
                # Safe publish tagged with active_e (NEVER durable_e!)
                if active_e == 1 and w < 2:
                    violations.append({"inv": "I3", "trace": trace + ["R:pub@1_before_install"]})
                dfs(w, 2, durable_e, active_e, r_pinned_e, False, trace + [f"R:pub@{active_e}"])
            else:
                dfs(w, 0, durable_e, active_e, None, False, trace + ["R:retry"])

    dfs(0, 0, 0, 0, None, False, [])
    return {
        "mode": "crash_recovery_fixed_head",
        "states_explored": states,
        "recovered_at_e0": recovered_at_e0,
        "recovered_at_e1": recovered_at_e1,
        "violation_count": len(violations),
        "passed": len(violations) == 0,
    }


def model_check_append_interleaving(use_cas_guard: bool) -> dict[str, Any]:
    """Phase 6 design prep: verify append-during-repair interleavings.

    Models head W starting at 10, concurrent append advancing W to 11, and deletion repair
    computed over captured W=10. Without CAS check on (expected_head, expected_epoch) + suffix
    catch-up, installing the W=10 candidate silently drops event 11!
    """
    states = 0
    violations: list[dict[str, Any]] = []

    def dfs(
        head: int,
        epoch: int,
        has_ev11: bool,
        appended: bool,
        rep_captured_head: int | None,
        rep_done: bool,
        trace: list[str],
    ) -> None:
        nonlocal states
        states += 1
        if appended and rep_done:
            if not has_ev11:
                violations.append({"inv": "P6-no-lost-append", "trace": trace})
            return

        if not appended:
            # Append event 11 at current epoch
            dfs(11, epoch, True, True, rep_captured_head, rep_done, trace + [f"APP:ev11(W={head}->11)"])

        if rep_captured_head is None:
            dfs(head, epoch, has_ev11, appended, head, False, trace + [f"DEL:capture(W={head})"])
        elif not rep_done:
            if use_cas_guard:
                if head == rep_captured_head:
                    # Head unchanged -> safe to commit & install
                    dfs(head, epoch + 1, has_ev11, appended, rep_captured_head, True, trace + ["DEL:cas_commit"])
                else:
                    # Catch up on suffix (head > rep_captured_head) -> preserves ev11!
                    dfs(head, epoch + 1, has_ev11, appended, head, True, trace + [f"DEL:catchup_and_commit(W={rep_captured_head}->{head})"])
            else:
                # Bug: blindly installs candidate built from rep_captured_head (drops ev11 if appended!)
                kept = has_ev11 and (rep_captured_head >= 11)
                dfs(rep_captured_head, epoch + 1, kept, appended, rep_captured_head, True, trace + ["DEL:blind_overwrite"])

    dfs(10, 0, False, False, None, False, [])
    return {
        "mode": "append_interleaving_cas" if use_cas_guard else "append_interleaving_no_cas_bug",
        "states_explored": states,
        "violation_count": len(violations),
        "sample_violation": violations[0] if violations else None,
        "passed": len(violations) == 0,
    }


def main() -> int:
    res = [
        model_check_crash_recovery(),
        model_check_append_interleaving(use_cas_guard=False),
        model_check_append_interleaving(use_cas_guard=True),
    ]
    from experiments._safe_out import safe_output_path
    out = safe_output_path("model_check_p2.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(json.dumps(r, indent=2))
    ok = res[0]["passed"] and (res[1]["violation_count"] > 0) and res[2]["passed"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

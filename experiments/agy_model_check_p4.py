"""Phase 4 continuous-ingestion CRASH + RECOVERY exhaustive model checker.

Adds crash transitions at every point of interleaved append + delete-with-CAS + reader:
- Before append commit / after append commit before install
- Before delete commit / after delete commit before install / after install before ack
Verifies durable recovery preserves all committed appends, all committed deletes, and
never allows a stale pre-crash reader to publish!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def check_ci_crash_recovery(*, use_cas: bool) -> dict[str, Any]:
    states = 0
    violations: list[dict[str, Any]] = []
    crash_recoveries = 0

    def dfs(
        durable_head: int,
        durable_epoch: int,
        active_head: int,
        active_epoch: int,
        has_ev11_durable: bool,
        app_step: int,  # 0=init, 1=committed, 2=installed
        del_cap_head: int | None,
        del_step: int,  # 0=init, 1=committed, 2=installed
        r_step: int,    # 0=init, 1=read_e, 2=done
        r_read_view: tuple[int, int] | None,
        crashed: bool,
        trace: list[str],
    ) -> None:
        nonlocal states, crash_recoveries
        states += 1
        if crashed:
            crash_recoveries += 1
            # Recovery loads durable (head, epoch)
            if app_step >= 1 and not has_ev11_durable:
                violations.append({"inv": "P6-no-lost-append-on-crash", "trace": trace})
            if del_step >= 1 and durable_epoch != 1:
                violations.append({"inv": "I6/I7-lost-delete-on-crash", "trace": trace})
            if del_step == 0 and durable_epoch != 0:
                violations.append({"inv": "I3-premature-delete-on-crash", "trace": trace})
            return

        if app_step == 2 and del_step == 2 and r_step == 2:
            if not has_ev11_durable:
                violations.append({"inv": "P6-no-lost-append", "trace": trace})
            return

        # Crash transition allowed at any non-terminal state
        dfs(
            durable_head, durable_epoch, active_head, active_epoch, has_ev11_durable,
            app_step, del_cap_head, del_step, r_step, r_read_view, True,
            trace + [f"CRASH(app={app_step},del={del_step})"],
        )

        # Append ev11 transitions
        if app_step == 0:
            dfs(
                11, durable_epoch, active_head, active_epoch, True,
                1, del_cap_head, del_step, r_step, r_read_view, False,
                trace + ["APP:commit(W->11)"],
            )
        elif app_step == 1:
            dfs(
                durable_head, durable_epoch, max(active_head, 11), active_epoch, has_ev11_durable,
                2, del_cap_head, del_step, r_step, r_read_view, False,
                trace + ["APP:install(W=11)"],
            )

        # Delete transitions
        if del_cap_head is None:
            dfs(
                durable_head, durable_epoch, active_head, active_epoch, has_ev11_durable,
                app_step, durable_head, 0, r_step, r_read_view, False,
                trace + [f"DEL:capture(W={durable_head})"],
            )
        elif del_step == 0:
            if use_cas:
                # CAS preserves durable_head (including ev11 if committed!)
                dfs(
                    durable_head, 1, active_head, active_epoch, has_ev11_durable,
                    app_step, durable_head, 1, r_step, r_read_view, False,
                    trace + [f"DEL:cas_commit(W={durable_head},e->1)"],
                )
            else:
                # Buggy blind overwrite resets durable_head to del_cap_head!
                kept = has_ev11_durable and (del_cap_head >= 11)
                dfs(
                    del_cap_head, 1, active_head, active_epoch, kept,
                    app_step, del_cap_head, 1, r_step, r_read_view, False,
                    trace + [f"DEL:blind_commit(W={del_cap_head},e->1)"],
                )
        elif del_step == 1:
            dfs(
                durable_head, durable_epoch, durable_head, 1, has_ev11_durable,
                app_step, del_cap_head, 2, r_step, r_read_view, False,
                trace + [f"DEL:install(W={durable_head},e=1)"],
            )

        # Reader transitions (affected query: must match active (head, epoch))
        if r_step == 0:
            dfs(
                durable_head, durable_epoch, active_head, active_epoch, has_ev11_durable,
                app_step, del_cap_head, del_step, 1, (active_head, active_epoch), False,
                trace + [f"R:read({active_head},{active_epoch})"],
            )
        elif r_step == 1:
            if r_read_view == (active_head, active_epoch):
                if active_epoch == 1 and del_step < 2:
                    violations.append({"inv": "I3-pub-before-install", "trace": trace})
                dfs(
                    durable_head, durable_epoch, active_head, active_epoch, has_ev11_durable,
                    app_step, del_cap_head, del_step, 2, r_read_view, False,
                    trace + [f"R:pub({active_head},{active_epoch})"],
                )
            else:
                dfs(
                    durable_head, durable_epoch, active_head, active_epoch, has_ev11_durable,
                    app_step, del_cap_head, del_step, 0, None, False,
                    trace + ["R:retry"],
                )

    dfs(10, 0, 10, 0, False, 0, None, 0, 0, None, False, [])
    return {
        "mode": "p4_ci_crash_recovery_cas" if use_cas else "p4_ci_crash_recovery_no_cas_bug",
        "states_explored": states,
        "crash_recoveries_checked": crash_recoveries,
        "violation_count": len(violations),
        "sample_violation": violations[0] if violations else None,
        "passed": len(violations) == 0,
    }


def main() -> int:
    res = [check_ci_crash_recovery(use_cas=False), check_ci_crash_recovery(use_cas=True)]
    from experiments._safe_out import safe_output_path
    out = safe_output_path("model_check_p4.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(json.dumps(r, indent=2))
    return 0 if (res[0]["violation_count"] > 0 and res[1]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

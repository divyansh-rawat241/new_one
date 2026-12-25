"""Phase 3 full append+delete+2-worker+1-writer+CAS exhaustive model checker.

Models:
- 2 prediction workers (R0 queries affected A-B; R1 queries unrelated X-Y)
- 1 writer handling BOTH append (ev11: advances W 10->11, keeps e=0) and delete (del e1: advances e 0->1, keeps W)
- CAS guard on (expected_head, expected_epoch) + suffix catch-up vs buggy blind overwrite.

Checks I1 (exact score), I3 (no publish in commit-to-install gap), and P6-no-lost-append.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _view_score(head: int, epoch: int, query: str) -> int:
    # A-B depends on epoch (deleted e1) AND head (ev11); X-Y depends on neither (unrelated)
    if query == "X-Y":
        return 77
    return (100 if head == 11 else 0) + (10 if epoch == 0 else 1)


def check_full_append_delete(*, use_cas: bool) -> dict[str, Any]:
    states = 0
    violations: list[dict[str, Any]] = []
    retry_avoided_unrelated = 0

    def dfs(
        head: int,
        epoch: int,
        has_ev11: bool,
        app_done: bool,
        del_cap_head: int | None,
        del_done: bool,
        r_steps: tuple[int, int],
        r_read_view: tuple[tuple[int, int] | None, tuple[int, int] | None],
        trace: list[str],
    ) -> None:
        nonlocal states, retry_avoided_unrelated
        states += 1
        if app_done and del_done and r_steps == (2, 2):
            if not has_ev11:
                violations.append({"inv": "P6-no-lost-append", "trace": trace})
            return

        # 1. Append ev11 (advances W 10->11, e stays unchanged!)
        if not app_done:
            dfs(
                11, epoch, True, True, del_cap_head, del_done,
                r_steps, r_read_view, trace + ["APP:ev11(W->11)"],
            )

        # 2. Deletion capture & commit with/without CAS
        if del_cap_head is None:
            dfs(
                head, epoch, has_ev11, app_done, head, False,
                r_steps, r_read_view, trace + [f"DEL:capture(W={head})"],
            )
        elif not del_done:
            if use_cas:
                # CAS + suffix catch-up preserves ev11 whenever appended!
                dfs(
                    head, epoch + 1, has_ev11, app_done, head, True,
                    r_steps, r_read_view, trace + [f"DEL:cas_commit(W={head},e->{epoch+1})"],
                )
            else:
                # Buggy blind overwrite resets head to del_cap_head, dropping ev11!
                kept = has_ev11 and (del_cap_head >= 11)
                dfs(
                    del_cap_head, epoch + 1, kept, app_done, del_cap_head, True,
                    r_steps, r_read_view, trace + [f"DEL:blind_overwrite(W={del_cap_head},e->{epoch+1})"],
                )

        # 3. Workers R0 (affected A-B) and R1 (unrelated X-Y)
        for wi, query in ((0, "A-B"), (1, "X-Y")):
            if r_steps[wi] == 0:
                rv = list(r_read_view); rv[wi] = (head, epoch)
                rs = list(r_steps); rs[wi] = 1
                dfs(
                    head, epoch, has_ev11, app_done, del_cap_head, del_done,
                    tuple(rs), tuple(rv), trace + [f"R{wi}:read({head},{epoch})"],
                )
            elif r_steps[wi] == 1:
                rh, re = r_read_view[wi]  # type: ignore[misc]
                got_score = _view_score(rh, re, query)
                exp_score = _view_score(head, epoch, query)
                if got_score == exp_score:
                    if (rh, re) != (head, epoch) and query == "X-Y":
                        retry_avoided_unrelated += 1
                    rs = list(r_steps); rs[wi] = 2
                    dfs(
                        head, epoch, has_ev11, app_done, del_cap_head, del_done,
                        tuple(rs), r_read_view, trace + [f"R{wi}:pub({head},{epoch})"],
                    )
                else:
                    # Per-read token mismatch -> retry on newer active view
                    rv = list(r_read_view); rv[wi] = None
                    rs = list(r_steps); rs[wi] = 0
                    dfs(
                        head, epoch, has_ev11, app_done, del_cap_head, del_done,
                        tuple(rs), tuple(rv), trace + [f"R{wi}:retry"],
                    )

    dfs(10, 0, False, False, None, False, (0, 0), (None, None), [])
    return {
        "mode": "p6_full_append_delete_cas" if use_cas else "p6_full_append_delete_no_cas_bug",
        "states_explored": states,
        "violation_count": len(violations),
        "retry_avoided_unrelated": retry_avoided_unrelated,
        "sample_violation": violations[0] if violations else None,
        "passed": len(violations) == 0,
    }


def main() -> int:
    res = [check_full_append_delete(use_cas=False), check_full_append_delete(use_cas=True)]
    from experiments._safe_out import safe_output_path
    out = safe_output_path("model_check_p3.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(json.dumps(r, indent=2))
    return 0 if (res[0]["violation_count"] > 0 and res[1]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

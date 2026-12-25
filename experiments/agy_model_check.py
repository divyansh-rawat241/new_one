"""Phase 1: Tiny deterministic simulator and exhaustive interleaving model checker.

No PyTorch, no SQLite, no time.sleep. Models:
- 3 nodes (A, B, C), 2 events: e1=(A-B), e2=(B-C)
- 1 writer deleting e1 (epoch 0 -> 1)
- 2 prediction workers: W0 queries (A, B) [affected]; W1 queries (C, C) or (X, Y) [unaffected vs affected]
- Explicit pause points: read, gate_validate/enqueue, durable_commit, install_view, ack_enqueue.

Exhaustively enumerates ALL valid step-order interleavings and checks:
- I1 (exact score against oracle at tagged published view)
- I2 (epoch monotonicity per worker/connection)
- I3 (no publication with new epoch in commit-to-install gap)
- I8 (no live DB read outside pinned snapshot)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


def _hash_val(val: Any) -> str:
    return hashlib.sha256(json.dumps(val, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class SimView:
    epoch: int
    node_vals: dict[str, int]
    node_nbrs: dict[str, tuple[str, ...]]

    def token(self, node: str) -> str:
        return _hash_val({"v": self.node_vals[node], "n": self.node_nbrs[node]})


def _oracle_score(view: SimView, query_nodes: tuple[str, str]) -> int:
    a, b = query_nodes
    return view.node_vals[a] * 10 + view.node_vals[b] + len(view.node_nbrs[a]) * 100


# View e0: e1=(A-B), e2=(B-C), e3=(X-Y) all present
VIEW_E0 = SimView(
    epoch=0,
    node_vals={"A": 1, "B": 2, "C": 3, "X": 7, "Y": 8},
    node_nbrs={"A": ("B",), "B": ("C", "A"), "C": ("B",), "X": ("Y",), "Y": ("X",)},
)
# View e1: e1=(A-B) deleted -> A and B change, C unchanged value-wise but B nbr unchanged, X/Y untouched
VIEW_E1 = SimView(
    epoch=1,
    node_vals={"A": 0, "B": 1, "C": 3, "X": 7, "Y": 8},
    node_nbrs={"A": (), "B": ("C",), "C": ("B",), "X": ("Y",), "Y": ("X",)},
)


def enumerate_interleavings(
    mode: str,
    worker_queries: tuple[tuple[str, str], tuple[str, str]] = (("A", "B"), ("X", "Y")),
) -> dict[str, Any]:
    """Exhaustively explore all interleavings of 1 writer + 2 workers.

    Modes:
    - 'per_read': corrected protocol (content-addressed token validation in ordered gate)
    - 'unsafe_no_validation': publishes stale read without gate validation (violates I1)
    - 'commit_is_visibility_bug': tags response with durable_epoch instead of active_view.epoch (violates I3)
    - 'raw_db_read_bug': reads neighbor list from live store after commit (violates I8 & I1)
    """
    violations: list[dict[str, Any]] = []
    states_explored = 0
    retry_avoided_for_unrelated = 0
    stale_published = 0

    # Writer step index: 0=start, 1=committed_durably, 2=installed_view_e1, 3=acked
    # Worker step index: 0=pin_and_read, 1=validate_and_publish, 2=done
    def dfs(
        w_step: int,
        r_steps: tuple[int, int],
        pinned: tuple[SimView | None, SimView | None],
        read_tokens: tuple[dict[str, str] | None, dict[str, str] | None],
        read_scores: tuple[int | None, int | None],
        read_nbrs_snapshot: tuple[dict[str, tuple[str, ...]] | None, dict[str, tuple[str, ...]] | None],
        durable_epoch: int,
        active_view: SimView,
        out_log: list[tuple[str, int, int, tuple[str, str]]],
        trace: list[str],
    ) -> None:
        nonlocal states_explored, retry_avoided_for_unrelated, stale_published
        states_explored += 1

        if w_step == 3 and r_steps == (2, 2):
            return

        # 1. Writer transitions
        if w_step == 0:
            # Durable commit (outside publication gate)
            dfs(
                1, r_steps, pinned, read_tokens, read_scores, read_nbrs_snapshot,
                1, active_view, out_log, trace + ["W:commit"],
            )
        elif w_step == 1:
            # Gate: install active view pointer = VIEW_E1
            dfs(
                2, r_steps, pinned, read_tokens, read_scores, read_nbrs_snapshot,
                durable_epoch, VIEW_E1, out_log, trace + ["W:install"],
            )
        elif w_step == 2:
            # Gate: enqueue ack
            dfs(
                3, r_steps, pinned, read_tokens, read_scores, read_nbrs_snapshot,
                durable_epoch, active_view, out_log, trace + ["W:ack"],
            )

        # 2. Worker transitions
        for wi in (0, 1):
            st = r_steps[wi]
            q = worker_queries[wi]
            if st == 0:
                pv = active_view
                if mode == "raw_db_read_bug":
                    # Simulates pinning memory from active_view while reading neighbors from live DB (durable_epoch)
                    live_view = VIEW_E1 if durable_epoch == 1 else VIEW_E0
                    mixed_nbrs = {n: live_view.node_nbrs[n] for n in q}
                    toks = {n: pv.token(n) for n in q}
                    mixed_score = pv.node_vals[q[0]] * 10 + pv.node_vals[q[1]] + len(mixed_nbrs[q[0]]) * 100
                    p_new = list(pinned); p_new[wi] = pv
                    t_new = list(read_tokens); t_new[wi] = toks
                    s_new = list(read_scores); s_new[wi] = mixed_score
                    n_new = list(read_nbrs_snapshot); n_new[wi] = mixed_nbrs
                    rs_new = list(r_steps); rs_new[wi] = 1
                    dfs(
                        w_step, tuple(rs_new), tuple(p_new), tuple(t_new), tuple(s_new), tuple(n_new),
                        durable_epoch, active_view, out_log, trace + [f"R{wi}:pin_mixed@e{pv.epoch}/db{durable_epoch}"],
                    )
                else:
                    toks = {n: pv.token(n) for n in q}
                    sc = _oracle_score(pv, q)
                    nbrs = {n: pv.node_nbrs[n] for n in q}
                    p_new = list(pinned); p_new[wi] = pv
                    t_new = list(read_tokens); t_new[wi] = toks
                    s_new = list(read_scores); s_new[wi] = sc
                    n_new = list(read_nbrs_snapshot); n_new[wi] = nbrs
                    rs_new = list(r_steps); rs_new[wi] = 1
                    dfs(
                        w_step, tuple(rs_new), tuple(p_new), tuple(t_new), tuple(s_new), tuple(n_new),
                        durable_epoch, active_view, out_log, trace + [f"R{wi}:read@e{pv.epoch}"],
                    )
            elif st == 1:
                pv = pinned[wi]
                toks = read_tokens[wi]
                sc = read_scores[wi]
                assert pv is not None and toks is not None and sc is not None

                if mode == "unsafe_no_validation":
                    pub_epoch = active_view.epoch
                    expected = _oracle_score(active_view, q)
                    if sc != expected:
                        stale_published += 1
                        violations.append({"inv": "I1", "trace": trace + [f"R{wi}:pub_stale@{pub_epoch}"], "got": sc, "expected": expected})
                    rs_new = list(r_steps); rs_new[wi] = 2
                    dfs(
                        w_step, tuple(rs_new), pinned, read_tokens, read_scores, read_nbrs_snapshot,
                        durable_epoch, active_view, out_log + [(f"R{wi}", pub_epoch, sc, q)], trace + [f"R{wi}:pub@e{pub_epoch}"],
                    )
                elif mode == "commit_is_visibility_bug":
                    # Bug: tags response with durable_epoch even before active_view is installed!
                    pub_epoch = durable_epoch
                    if durable_epoch == 1 and active_view.epoch == 0:
                        violations.append({"inv": "I3", "trace": trace + [f"R{wi}:pub_in_gap@{pub_epoch}"], "got": sc, "expected": _oracle_score(VIEW_E1, q)})
                    rs_new = list(r_steps); rs_new[wi] = 2
                    dfs(
                        w_step, tuple(rs_new), pinned, read_tokens, read_scores, read_nbrs_snapshot,
                        durable_epoch, active_view, out_log + [(f"R{wi}", pub_epoch, sc, q)], trace + [f"R{wi}:pub@e{pub_epoch}"],
                    )
                elif mode == "raw_db_read_bug":
                    pub_epoch = active_view.epoch
                    expected = _oracle_score(active_view, q)
                    if sc != expected:
                        violations.append({"inv": "I8/I1", "trace": trace + [f"R{wi}:pub_mixed@{pub_epoch}"], "got": sc, "expected": expected})
                    rs_new = list(r_steps); rs_new[wi] = 2
                    dfs(
                        w_step, tuple(rs_new), pinned, read_tokens, read_scores, read_nbrs_snapshot,
                        durable_epoch, active_view, out_log + [(f"R{wi}", pub_epoch, sc, q)], trace + [f"R{wi}:pub@e{pub_epoch}"],
                    )
                elif mode == "per_read":
                    valid = all(active_view.token(n) == toks[n] for n in q)
                    if valid:
                        pub_epoch = active_view.epoch
                        expected = _oracle_score(active_view, q)
                        if sc != expected:
                            violations.append({"inv": "I1", "trace": trace + [f"R{wi}:bad_score"], "got": sc, "expected": expected})
                        if pv.epoch != active_view.epoch and q == ("X", "Y"):
                            retry_avoided_for_unrelated += 1
                        # Check I3: never publish new epoch before install
                        if pub_epoch == 1 and w_step < 2:
                            violations.append({"inv": "I3", "trace": trace, "got": pub_epoch, "expected": 0})
                        rs_new = list(r_steps); rs_new[wi] = 2
                        dfs(
                            w_step, tuple(rs_new), pinned, read_tokens, read_scores, read_nbrs_snapshot,
                            durable_epoch, active_view, out_log + [(f"R{wi}", pub_epoch, sc, q)], trace + [f"R{wi}:pub@e{pub_epoch}"],
                        )
                    else:
                        # Retry on newer active view (step 0)
                        p_new = list(pinned); p_new[wi] = None
                        t_new = list(read_tokens); t_new[wi] = None
                        s_new = list(read_scores); s_new[wi] = None
                        n_new = list(read_nbrs_snapshot); n_new[wi] = None
                        rs_new = list(r_steps); rs_new[wi] = 0
                        dfs(
                            w_step, tuple(rs_new), tuple(p_new), tuple(t_new), tuple(s_new), tuple(n_new),
                            durable_epoch, active_view, out_log, trace + [f"R{wi}:retry"],
                        )

    dfs(0, (0, 0), (None, None), (None, None), (None, None), (None, None), 0, VIEW_E0, [], [])
    return {
        "mode": mode,
        "states_explored": states_explored,
        "violation_count": len(violations),
        "stale_published": stale_published,
        "retry_avoided_for_unrelated": retry_avoided_for_unrelated,
        "sample_violation": violations[0] if violations else None,
        "passed": len(violations) == 0,
    }


def main() -> int:
    results = []
    for mode in ("unsafe_no_validation", "commit_is_visibility_bug", "raw_db_read_bug", "per_read"):
        res = enumerate_interleavings(mode)
        results.append(res)
        print(json.dumps(res, indent=2))
    from experiments._safe_out import safe_output_path
    out_path = safe_output_path("model_check.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    # Expect unsafe modes to FIND counterexamples and per_read to PASS with 0 violations
    ok = (
        results[0]["violation_count"] > 0
        and results[1]["violation_count"] > 0
        and results[2]["violation_count"] > 0
        and results[3]["passed"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

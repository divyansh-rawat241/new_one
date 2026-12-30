"""Optional interactive Streamlit dashboard for TGN Crash-Durable Erasure.

Install the optional extra and launch from the repository root:

    pip install -e ".[dashboard]"
    streamlit run app.py

This UI is strictly a thin presentation layer over the real ``erasure`` services.
Every scenario runs inside an isolated temporary SQLite workspace and never
modifies existing repository databases.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from erasure.dashboard_data import (
    compare_all_policies,
    list_demo_events,
    render_temporal_graph_figure,
    run_dashboard_scenario,
)
from erasure.demo import run_demo
from erasure.types import DURABLE_POLICIES

st.set_page_config(
    page_title="TGN Crash-Durable Erasure",
    page_icon="🛡️",
    layout="wide",
)

st.title("TGN Crash-Durable Erasure")
st.caption(
    "Interactive demo of exact, crash-safe event deletion in Temporal Graph Networks "
    "under a fixed logical storage budget B. All runs use an isolated synthetic workspace."
)

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    policy = st.selectbox(
        "Durable repair policy",
        options=list(DURABLE_POLICIES),
        index=list(DURABLE_POLICIES).index("sparse_selective"),
        help="All 5 durable policies enforce atomic deletion, recovery, and budget B.",
    )
    demo_events = list_demo_events()
    event_labels = {ev["event_id"]: ev["label"] for ev in demo_events}
    target_event_id = st.selectbox(
        "Interaction to delete",
        options=[ev["event_id"] for ev in demo_events],
        format_func=lambda eid: event_labels[eid],
        index=0,
    )
    budget_b = st.slider(
        "Logical storage budget B (bytes)",
        min_value=1024,
        max_value=131072,
        value=65536,
        step=1024,
        help="Lower budgets force fallback replay-on-restart when snapshots cannot fit.",
    )
    if st.button("Reset demo workspace", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("crash_demo_result", None)
        st.session_state.pop("policy_table", None)
        st.rerun()

# Run the real isolated scenario
try:
    scenario = run_dashboard_scenario(
        policy=policy,
        target_event_id=target_event_id,
        budget_b=budget_b,
    )
except Exception as exc:
    st.error(
        f"Failed to execute scenario for policy '{policy}' with budget B={budget_b}: {exc}\n\n"
        "Try increasing the logical storage budget B or clicking 'Reset demo workspace'."
    )
    st.stop()

ov = scenario["overview"]

# 1. System overview
st.subheader("1. System Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Active policy", ov["policy"])
c2.metric("Epoch", str(ov["epoch"]))
c3.metric("Events (remaining / initial)", f"{ov['event_count']} / {ov['initial_event_count']}")
c4.metric("Active nodes", str(ov["active_nodes"]))

c5, c6, c7, c8 = st.columns(4)
c5.metric("Storage budget B", f"{ov['budget_b']:,} B")
c6.metric("Used repair bytes", f"{ov['used_bytes']:,} B", f"{ov['utilization'] * 100:.1f}% utilized")
c7.metric("Remaining capacity", f"{ov['remaining_bytes']:,} B")
c8.metric("Integrity status", "PASS" if ov["integrity_ok"] else "FAIL")

tabs = st.tabs(
    [
        "Temporal Graph & Lifecycle",
        "Crash & Resurrection Demo",
        "Policy Comparison",
        "Integrity & Audit",
    ]
)

# 2 & 3. Interactive temporal graph + Deletion lifecycle
with tabs[0]:
    st.subheader("2. Interactive Temporal Graph")
    st.write(
        "Deleting an earlier interaction can affect downstream node memories along causal edges. "
        "Clean nodes whose shard fragments are unchanged can be reused directly."
    )
    fig = render_temporal_graph_figure(scenario)
    st.pyplot(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Before vs. After Recovery Link Scores**")
        score_rows = [
            {
                "Pair": pair,
                "Before delete": scenario["scores"]["before_delete"][pair],
                "After recover": scenario["scores"]["after_recover"][pair],
                "Oracle target": scenario["scores"]["oracle_after"][pair],
            }
            for pair in ("A-B", "C-D", "X-Y")
        ]
        st.dataframe(pd.DataFrame(score_rows), hide_index=True, use_container_width=True)
    with col_b:
        st.markdown("**Deletion Receipt & Repair Output**")
        st.json({"receipt": scenario["receipt"], "repair_metrics": scenario["metrics"]})

    st.subheader("3. Deletion Lifecycle")
    for idx, step in enumerate(scenario["lifecycle"], start=1):
        icon = "✅" if step["status"] == "done" else ("⚠️" if step["status"] == "warning" else "❌")
        st.markdown(f"**{idx}. {icon} {step['stage']}** — {step['detail']}")

# 4. Crash & resurrection demo
with tabs[1]:
    st.subheader("4. Crash & Resurrection Demonstration")
    st.warning(
        "The **unsafe_live** control below is **deliberately unsafe and demo-only**: "
        "it repairs live memory without retiring stale checkpoints, reproducing deleted-event "
        "resurrection after restart. The durable path kills a real child process after SQLite COMMIT."
    )
    if st.button("Run live crash & recovery demo", type="primary"):
        with st.spinner("Spawning child process, hard-killing after COMMIT, and verifying recovery..."):
            st.session_state["crash_demo_result"] = run_demo(policy=policy)

    demo_res = st.session_state.get("crash_demo_result")
    if demo_res:
        u = demo_res["unsafe_control"]
        s = demo_res["transactional_recovery"]
        left, right = st.columns(2)
        with left:
            st.error("UNSAFE live-only control (demo-only)")
            st.write(f"- Live matches oracle: `{u['live_exact_match_oracle']}`")
            st.write(f"- After restart matches oracle: `{u['after_restart_exact_match_oracle']}`")
            st.write(f"- Memory mismatches on restart: `{u['after_restart_memory_mismatches']}/6`")
            st.write(f"- Resurrected deleted event: `{u['resurrected']}`")
            st.write(f"- C-D score snapped back to: `{u['after_restart_score_CD']}`")
        with right:
            st.success(f"Durable policy: {demo_res['policy']}")
            st.write(f"- Kill mechanism: `{s.get('kill_mechanism', 'SIGKILL')}`")
            st.write(f"- Hard-killed after COMMIT: `{s['killed_after_commit_before_reply']}` (rc=`{s['worker_returncode']}`)")
            st.write(f"- After restart matches oracle: `{s['after_restart_exact_match_oracle']}`")
            st.write(f"- Max score diff vs oracle: `{s['after_restart_max_score_diff']}`")
            st.json(s["retry_receipt"])
    else:
        st.info("Click **Run live crash & recovery demo** to execute the real subprocess crash test.")

# 5. Repair policy comparison
with tabs[2]:
    st.subheader("5. Repair Policy Comparison")
    st.write(
        "All five durable policies run on the exact same synthetic scenario, target interaction, "
        "and logical storage budget B."
    )
    if st.button("Compare all 5 durable policies"):
        with st.spinner("Running all 5 durable policies..."):
            st.session_state["policy_table"] = compare_all_policies(
                target_event_id=target_event_id,
                budget_b=budget_b,
            )

    rows = st.session_state.get("policy_table")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True)
        chart_df = df.set_index("policy")[["neural_updates", "fragments_reused", "fragments_written"]]
        st.bar_chart(chart_df)
    else:
        st.info("Click **Compare all 5 durable policies** to measure real metrics across policies.")

# 6. Integrity and audit
with tabs[3]:
    st.subheader("6. Integrity & Audit")
    st.write(
        "Runs SQLite `PRAGMA integrity_check`, raw-row `verify_budget_accounting()` "
        "(independent of stored `byte_length` columns), and tombstone containment checks."
    )
    integ = scenario["integrity"]
    b_audit = integ["budget_audit"]
    c_audit = integ["containment_audit"]

    a1, a2, a3 = st.columns(3)
    a1.metric("SQLite integrity", ", ".join(integ["sqlite_integrity"]))
    a2.metric("Raw-row budget audit", "EXACT" if b_audit["exact_match"] else "MISMATCH")
    a3.metric("Tombstone containment", "CLEAN" if c_audit["clean"] else "LEAK")

    with st.expander("Full verification JSON", expanded=True):
        st.json(integ)

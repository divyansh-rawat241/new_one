# Demo Guide

Use either the **interactive dashboard**, the **one-command showcase**, or the **hard-kill crash demo** depending on your audience.

## Option A — Interactive Dashboard (Visual, ~2 minutes)

```bash
python -m pip install -e ".[dashboard]"
streamlit run app.py
```

Walk through the 4 tabs:
1. **Temporal Graph & Lifecycle:** Select `ev-0001-AB` (`A–B`) vs `ev-0003-XY` (`X–Y`). Point out how deleting `A–B` propagates downstream to `B, C, D`, while `X–Y` stays green/reusable.
2. **Crash & Resurrection Demo:** Click **Run live crash & recovery demo** to show the visibly labeled `unsafe_live` control resurrecting `A–B` (`4/6` memory mismatches), contrasted with the durable policy surviving a hard kill right after SQLite `COMMIT`.
3. **Policy Comparison:** Click **Compare all 5 durable policies** to show real measured neural updates, reused fragments, bytes used, latencies, and exactness across all 5 policies.
4. **Integrity & Audit:** Show SQLite `PRAGMA integrity_check`, raw-row `verify_budget_accounting()`, and tombstone containment all passing.

## Option B — Single-Command Terminal Showcase (~2 seconds)

```bash
python -m erasure.cli showcase --compare-policies
```

Demonstrates deterministic ingest → delete → fresh SQLite reopen → bitwise oracle comparison → integrity audit → 5-policy table in one shot.

## Option C — Hard-Kill Recovery Demo (~10–25 seconds)

```bash
python -m erasure.cli demo --policy sparse_selective
```

- On **macOS/Linux:** sends real `signal.SIGKILL` (`rc=-9`) immediately after SQLite `COMMIT` and before reply.
- On **Windows:** uses immediate `os._exit(137)` bypassing `finally`/`atexit`/buffer flushes.
- Retries the same `request_id` (`demo-delete-1`), receives the persisted idempotent receipt, and verifies bitwise equality with the independent replay oracle (`mem=0, ts=0, nbr=0, max_score_diff=0.0`).

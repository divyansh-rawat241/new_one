# Knowledge Transfer & 5-Minute Faculty Demo

## 1. Trace One Deletion Through a Temporal Chain

Stream:
| Position | Event | Action when deleting position 1 (`A-B`) |
|---:|---|---|
| 1 | `A-B` | Remove row and incidence. Mark `A` and `B` affected from position 1. |
| 2 | `B-C` | Reads affected `B`. Recompute using `B`'s corrected state. Mark `C` affected from position 2. |
| 3 | `X-Y` | Neither endpoint affected. Reuse shard fragment directly from previous head manifest. |
| 4 | `C-D` | Reads affected `C`. Recompute using `C`'s corrected state. Mark `D` affected from position 4. |

**Why stale recovery breaks privacy:** If the service repairs `A..D` only in live memory, acknowledges deletion, and later crashes, reopening a stale checkpoint restores `A..D`'s old memories—even though the `A-B` row is gone from SQLite.

## 2. Recovery After Commit Before Reply

1. The client sends `delete(request_id="demo-delete-1", event_ids=["ev-0001-AB"])`.
2. Inside one SQLite transaction (`WAL`, `synchronous=FULL`), the service deletes `ev-0001-AB` and its `incidence` rows, publishes the repaired head manifest (or marks `replay_on_restart=1` if budget `B` is tight), retires older non-anchor manifests with `cut >= 1`, increments `active_epoch`, and writes the `deletion_receipts` row.
3. Process dies with `SIGKILL` immediately after `COMMIT` and before writing the HTTP/CLI reply.
4. Fresh process restarts, reads `service_state`, and loads only the active epoch's valid generation (or replays surviving events from the clean anchor).
5. Client retries with the same `request_id="demo-delete-1"` and target set. The service returns the persisted receipt idempotently without deleting twice. Reusing the same `request_id` with different targets raises `RequestConflictError`.

## 3. When Selective Repair Loses to Sequential Replay

- **Hub cascades:** Deleting an early interaction touching a hub marks most of the graph affected. Sparse predecessor lookups (`last_before`) and scattered shard reads then add overhead over a single linear scan from the closest checkpoint (`synthetic_hub_heavy` generous budget: `sparse_selective` p95 = `7.14 ms` vs `periodic_replay` p95 = `5.84 ms`).
- **Tight budgets:** When `B` cannot hold a repaired head snapshot alongside the required anchor, both policies fall back to exact replay-on-restart (`~5 ms` cold recovery vs `~0.09 ms`).
- **Dense rolling journal trade-off:** LateGraph-style `dense_journal` stores 4 node states per event (`pre_src`, `pre_dst`, `post_src`, `post_dst`). At generous `B` on hub-heavy graphs it avoids backward predecessor lookups; at medium `B` it runs out of budget and evicts entries (`60–65%` fallback to full replay).

## 4. Five-Minute Faculty Demo Script

1. Run the single self-contained command:
   ```bash
   PYTHONPATH=src:. python3 -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective
   ```
2. Point out the reference scores (`A-B`, `C-D`, `X-Y`) with and without `ev-0001-AB`.
3. Show `[1] UNSAFE live-only repair control`: matches oracle live (`True`), fails after restart (`4/6` memory mismatches: `A..D` resurrected, `X-Y` unaffected, `C-D` snaps back to `0.349593`).
4. Show `[2] TRANSACTIONAL durable repair + SIGKILL after commit before reply`: child killed with `SIGKILL` (`rc=-9`), idempotent retry returns saved JSON receipt, recovered state matches oracle bitwise (`mem=0, ts=0, nbr=0, max_score_diff=0.0`).
5. Show `run/figures/storage_vs_latency.png` and `run/summary.md`: explain the sparse-graph win (`11×` fewer updates, `3.5×` lower p95 vs replay and `30%` smaller than `dense_journal` at medium budget) and the honest hub-heavy p95 trade-off.

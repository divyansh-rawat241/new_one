# Five-Minute Faculty Demo Script (Narayanan & Divyansh)

**Goal:** Show that a deleted interaction survives a process crash after SQLite `COMMIT` and before reply, then explain when sparse selective repair beats full replay and when it does not.

---

## Pre-Demo Check (10 seconds before presenting)
Have two terminals ready in the repository root (`./`):
- Terminal 1: runs commands
- Open `run/figures_submission/storage_vs_latency.png` and `run/figures_submission/repair_profile.png` in Preview.

---

## Minute 0:00 – 0:45 | Problem Framing *(Narayanan)*
> "In a Temporal Graph Network, each node keeps live memory updated by every interaction. Deleting a row from the event database does not erase its influence from later node memories—or from saved model checkpoints. If the service repairs live memory, acknowledges deletion, crashes, and restores a stale checkpoint, the deleted event comes right back."

Point to the 4-edge chain:
- `1: A–B` (strong recognizable feature — **target to delete**)
- `2: B–C` (carries `B`'s state into `C`)
- `3: X–Y` (unrelated — shard can be reused untouched)
- `4: C–D` (carries `C`'s state into `D`)

---

## Minute 0:45 – 2:15 | Live Demo: Resurrection → Crash-Safe Recovery *(Narayanan)*
Run:
```bash
PYTHONPATH=src:. python3 -m erasure.cli demo --db run/submission_demo.sqlite --policy sparse_selective
```

Read the three sections directly from stdout:
1. **Reference scores (`A-B, C-D, X-Y`):** with `A-B` present (`0.257, 0.350, 0.381`) vs never-seen oracle without `A-B` (`0.436, 0.409, 0.381`). Notice `X-Y` never moves.
2. **`[1] UNSAFE live-only repair control`:**
   - Live matches oracle: **`True`**
   - After restart matches oracle: **`False`** (**`4/6` memory mismatches**: `A, B, C, D` resurrected!)
   - `C-D` snaps right back to pre-deletion **`0.349593`**; `A-B` drops to **`0.192399`** (stale memory + missing row).
3. **`[2] TRANSACTIONAL durable repair + SIGKILL after commit before reply`:**
   - Child killed with real **`SIGKILL` (`rc=-9`)** immediately after SQLite `COMMIT` and before writing the reply.
   - Client retries with the same `request_id` (`demo-delete-1`) and gets back the saved idempotent JSON receipt (`epoch: 1, head: 4`).
   - Recovered state matches independent replay **bitwise** (`mem=0, ts=0, nbr=0, max_score_diff=0.0`).

---

## Minute 2:15 – 3:15 | How the Protocol & Selective Repair Work *(Divyansh)*
- **Durability contract:** One SQLite transaction (`WAL`, `synchronous=FULL`, `foreign_keys=ON`) deletes the event + incidence rows, writes/reuses content-addressed shard fragments, retires all older non-anchor manifests (`cut >= earliest_deleted_pos`), bumps `active_epoch`, and stores the idempotent receipt.
- **Selective repair:** Forward scan marks `first_affected[node]`. Clean shards reuse the exact old `fragment_id`. Missing node states are resolved with two-phase iterative topological evaluation, terminating at safe prior checkpoints or the anchor.
- **Crash matrix:** Show `run/crash_matrix.json` — **60/60 passed** across all 5 durable policies (`before_prepare`, `during_prepare`, `after_sql_staged`, 3 unsynchronized `during_commit` trials each, `after_commit_before_install`, `after_commit_before_reply`, `after_ack`, `during_recovery`, `after_recovery_reopen`, `two_deletions_with_older_checkpoint`).

---

## Minute 3:15 – 4:30 | The Decisive Figure: Storage vs Latency *(Divyansh)*
Show `run/figures_submission/storage_vs_latency.png` and `run/figures_submission/repair_profile.png`:
- **Top row:** Deletion p95 latency vs committed repair bytes (`mooc` | `wikipedia`).
  - **Wikipedia** (sparse, small affected fraction): `sparse_selective` cuts p95 deletion latency sharply over `periodic_replay` and avoids `dense_journal`'s eviction fallback at medium budget, using less than half the storage of `dense_journal` at generous budget.
  - **MOOC** (dense, broad cascades): plain `sparse_selective` pays scattered lookup overhead and can lose to `periodic_replay` at medium budget!
  - **Profile-driven improvement:** `repair_profile.png` shows reconstruction dominates MOOC deletion time. Replacing FIFO eviction with work-saved-per-byte eviction (`sparse_selective_value`) cuts reconstruction time and improves MOOC median/recent-deletion latency at matched budget.
- **Bottom row:** Cold recovery p95 latency vs committed repair bytes on the same x-axis.
  - Shows **no policy hides deletion work at restart**: once a head snapshot fits, every policy restores in sub-millisecond in-process time; at tight budget (`1.25×` anchor), all five safely fall back to replay-on-restart.

---

## Minute 4:30 – 5:00 | Scope & Faculty Q&A Prep *(Both)*
- **What we guarantee:** Bitwise equality to deterministic replay without `D` on all future restarts of the persistent SQLite store for post-deployment events within window `H`.
- **What is outside scope:** Whole-DB backup rollback, storage device loss, physical flash page erasure, and unlearning from training weights.
- **Honest comparison to LateGraph:** LateGraph already contributes selective TGN memory repair and a rolling journal; our contribution is the **crash-durable deletion/recovery contract** across `SIGKILL` boundaries and the **storage-budget-matched trade-off analysis** showing where sparse repair wins, where replay wins, and why.

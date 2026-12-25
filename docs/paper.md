# The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget

**Narayanan Subramanian and Divyansh Rawat**

---

## Abstract

Temporal Graph Networks (TGNs) maintain per-node memory states updated continuously by an event stream. Removing a historical interaction row from the event store does not remove its derived influence from downstream node memories or persisted model checkpoints. If a service repairs live memory, acknowledges deletion, crashes, and restarts from a stale checkpoint, the erased interaction silently resurrects into serving predictions. We present a single-process, crash-durable deletion and recovery protocol for a frozen TGN backed by SQLite (`WAL`, `synchronous=FULL`). Inside one atomic transaction, the service deletes active event rows, publishes immutable content-addressed shard fragments, retires incompatible manifests, advances the deletion epoch, and records an idempotent receipt. Building on LateGraph's selective TGN memory repair concept, we evaluate five durability-matched policies under a fixed logical repair byte budget `B` across **600-event (`H=120`)** and **1,200-event (`H=240`)** chronological slices of real SNAP JODIE **Wikipedia** and **MOOC** streams (`N=100` matched requests per cell; `6,000` total real-dataset trials across both scales, plus `60/60` subprocess `SIGKILL` crash cases). Across all tested cases we observe **zero mismatches** against an independent chronological replay oracle and **zero budget violations**. On sparse Wikipedia (`435` nodes, `1,200` events, `H=240`, medium budget `84,100 B`), dependency-aware sparse repair achieves **`4.03–4.50 ms` p95** deletion latency (`7.9–8.7` neural updates), **`3.7–4.2×` faster** than periodic checkpoint replay (`16.85 ms`, `203.0` updates) and a durability-matched LateGraph-style dense rolling journal (`16.68 ms`, `72%` eviction fallback). On dense MOOC (`173` nodes, `1,200` events, `H=240`, medium budget `34,300 B`), scaling from `H=120` to `H=240` reverses the median advantage: **`periodic_replay` wins both p50 (`15.84 ms`) and p95 (`16.11 ms`)** over plain sparse repair (`17.48 / 18.15 ms`), while work-per-byte checkpoint eviction (`sparse_selective_value`) cuts reconstruction latency by **`10.3%`** (`12.66 → 11.36 ms`) and cuts recent-deletion p50 by **`2.4×`** (`15.76 → 6.45 ms`) without overtaking replay overall.

---

## 1. Problem & Motivation

Recommendation and fraud-detection systems deployed on temporal interaction graphs maintain mutable per-node memory vectors updated by each observed edge `(u, v, t, x)`. Suppose interaction `A–B` arrives, followed by `B–C`, an unrelated `X–Y`, and `C–D`. When a user requests deletion of `A–B`, deleting its database row leaves derived traces inside the memories of `A`, `B`, `C`, and `D`, as well as inside any model checkpoint captured after `A–B`.

A subtle durability failure arises even when the serving system computes exact repaired memories in RAM: if it acknowledges deletion before durably retiring incompatible checkpoints, a crash and restart restores stale state and **resurrects the deleted event's influence** even though its database row is gone. Our vertical slice demo (`run/submission_demo.json`) reproduces this failure directly: after deleting `ev-0001-AB` in `unsafe_live` mode, live state matches the oracle exactly, yet restarting restores stale memories on `4/6` nodes (`A, B, C, D`), reverting the `C–D` link score from the counterfactual oracle value **`0.409247`** back to its exact pre-deletion value **`0.349593`** (while unrelated `X–Y` stays at `0.380708`).

**Research question.** Under a fixed logical repair byte budget `B`, can a frozen TGN recover bitwise-identical serving state to deterministic replay without committed deletions `D` after every acknowledged deletion and crash—and under which graph regimes does sparse selective repair outperform full replay or a durability-matched rolling journal?

---

## 2. Recovery Contract and Scope

- **Model & pure transition.** A compact PyTorch TGN (`TimeEncoder`, message MLP, `GRUCell` memory updater, neighbor-aware link scorer) is trained on a chronological prefix and frozen before serving. Each serving transition `(u, v, t, x)` reads only both endpoints' pre-event `(memory, last_timestamp)` and edge features, computes both updated states, and writes them together. Ordered top-`k` temporal neighbors (backfilled from pre-deployment prefix events indexed at `position <= 0`) are read strictly by the link scorer and never feed back into memory updates.
- **Event ordering & window.** Admitted post-deployment events receive strictly increasing positions `1..W`. Equal-timestamp ties break deterministically by lexicographic `event_id`; self-loops and out-of-order appends are rejected. Deletions leave permanent position holes without moving `W` backward. Eligible positions satisfy `max(0, W - H) < position <= W`.
- **Counterfactual oracle.** An independent chronological interpreter (`src/erasure/replay.py`) replays the untouched prefix and post-deployment trace through `W` omitting `D`, sharing only the pure transition kernel. Exactness checks compare memory bytes, float64 timestamp bytes, ordered neighbor tuples, and probe scores on fixed single-threaded CPU execution (`torch==2.12.0`, `numpy==2.4.6`).
- **Crash & erasure scope.** One writer process may die via `SIGKILL` at any instruction; a fresh process reopens the same persistent SQLite store (`PRAGMA journal_mode=WAL`, `PRAGMA synchronous=FULL`, `PRAGMA foreign_keys=ON`). Out of scope: whole-database backup rollback, storage device loss, physical flash page erasure, multi-replica replication, and unlearning from frozen training weights.

---

## 3. Protocol, Selective Repair, and Value-Aware Eviction

### 3.1 Atomic Deletion & Recovery Protocol
1. **Receive & idempotency check:** Acquire the serialized service gate. Look up `request_id` in `deletion_receipts`; return the saved receipt on exact fingerprint match, reject mismatched targets (`RequestConflictError`), and return `out_of_window` / `not_found` for ineligible or missing targets.
2. **Prepare candidate state:** Compute repaired `(memories, timestamps)` using the active policy while original event rows remain intact in SQLite.
3. **Single SQLite commit:** Inside `BEGIN IMMEDIATE ... COMMIT`, delete event and `incidence` rows, insert/reuse immutable content-addressed shard fragments, publish a new `head` manifest (or omit it and set `replay_on_restart=1` if `B` cannot hold it), retire all older non-anchor manifests with `cut >= earliest_deleted_pos`, garbage-collect orphan fragments, advance `active_epoch`, write the `deletion_receipts` row, and enforce budget `B`.
4. **Install & acknowledge:** Install candidate arrays in live RAM under the gate and return the JSON receipt.
5. **Recover:** Open SQLite, verify model/configuration/codec compatibility, load the active epoch's valid `head` manifest when available, or else load the newest valid checkpoint at or below `W` (always at least the clean `anchor` at `anchor_cut <= max(0, W - H)`) and replay surviving tail events.

### 3.2 Correctness Invariants
- *Pure-endpoint replay:* By induction over ascending surviving positions from a clean anchor, matching pre-event states yield bitwise-identical trajectories.
- *Unaffected-state invariance:* Any node absent from the forward affected set `first_affected` never lost an incident update and never read an affected node after `earliest_deleted_pos`.
- *Safe checkpoint reuse:* For node `u` with latest surviving event `p <= c`, a prior-epoch checkpoint row at cut `q` is reusable iff `p <= q <= c` and (`u` not in `first_affected` or `q < first_affected[u]`). Unaffected nodes also reuse `old_head[u]` whenever `last_surviving(u, W) == p`.
- *Acyclic two-phase resolution:* Dependencies strictly decrease in event position. Phase 1 discovers required event positions iteratively with a visited set; Phase 2 evaluates them once in ascending position order, avoiding recursion limits and cross-branch re-pushes (an earlier DFS bug that caused 2 spurious `work_limit` fallbacks on synthetic pilots was eliminated by this design).

### 3.3 Storage Budget Accounting (`B`) & Policies
`SQLiteStore.measure_budget()` charges the fixed `service_state` row (`160 B`), unique content-hash-deduplicated blobs in `fragments` (**counted once**), manifest rows (`48 B`) plus shard references (`16 B` each), retained receipts, and policy-specific `journal_entries` + `journal_index` rows. Common event store bytes, physical `.sqlite`/`-wal`/`-shm` sizes, and peak transient bytes are logged separately. Configurations whose mandatory anchor + metadata exceeds `B` raise `BudgetInfeasibleError`.

We evaluate five durability-matched policies:
- `periodic_replay` — periodic checkpoints + full replay from newest safe checkpoint.
- `sparse_replay` — ablation: proposed sparse shard layout with full replay.
- `dense_journal` — LateGraph-style adaptation persisting `(pre_src, pre_dst, post_src, post_dst)` per event inside SQLite within `B`; falls back to full replay on `journal_evicted`.
- `sparse_selective` — immutable node-shard fragments, clean-shard reuse, two-phase topological repair, FIFO checkpoint eviction.
- `sparse_selective_value` — same planner fed denser candidate checkpoints (`value_candidate_interval`), evicting the checkpoint minimizing `((cut - prev_cut) * (next_cut - cut)) / freed_unique_bytes` (lowest expected replay work saved per freed byte).

---

## 4. Crash Verification

We spawn real child processes (`experiments/crash_worker.py`) and terminate them with `os.kill(pid, signal.SIGKILL)` across all 5 durable policies (`run/crash_matrix.json`):
- `before_prepare`, `during_prepare`, `after_sql_staged` → rolls back cleanly; old state and event row preserved.
- 3 unsynchronized `during_commit` trials per policy → either old or new state is fully valid and matches `deletion_receipts`.
- `after_commit_before_install`, `after_commit_before_reply` → recovery honors the deletion; client retry returns the committed receipt (`replayed_receipt=True`).
- `after_ack` (parent records ack externally, sends `SIGKILL`), `during_recovery`, `after_recovery_reopen` → repeated recovery matches oracle bitwise.
- `two_deletions_with_older_checkpoint` → older checkpoints remain present without resurrecting either deleted event.

**Result: `60/60` crash cases passed.**

---

## 5. Matched Benchmarks on Wikipedia and MOOC

All runs used Apple M4 (16 GB RAM), Python `3.12.12`, single-threaded deterministic CPU PyTorch (`torch==2.12.0`), `numpy==2.4.6`, SQLite `WAL` + `synchronous=FULL`, `feature_dim=8`, `memory_dim=16`, `shard_size=8`, `top_k=5`, `train_epochs=2`, `model_seed=17`, and `N=100` matched isolated deletions per cell. Programmatic audits (`experiments/audit_fairness.py`) verified identical `model_id`, `head_position`, `horizon_h`, `budget_b`, request IDs, targets, and `common_event_bytes` across all policies in every cell.

- **Dataset slices:** `data/mooc.csv` is the complete `411,750`-line SNAP JODIE file; `data/wikipedia.csv` is the first `65,588` chronological lines from SNAP JODIE. Both studies read complete chronological prefixes:
  - **Study A (`600` events, `H=120`):** `300` prefix + `300` post-deploy, `checkpoint_interval=30`, `value_candidate_interval=15`, seeds `808`/`909` (`run/final_heldout.jsonl`, `3,000` rows, `0` mismatches, `0` budget violations).
  - **Study B — Sequential 2× Repeat (`1,200` events, `H=240`):** `600` prefix + `600` post-deploy (`wikipedia`: `435` nodes, `0` self-loops; `mooc`: `173` nodes, `0` self-loops), `checkpoint_interval=40`, `value_candidate_interval=20`, fresh seeds `1201`/`1202`, run **strictly sequentially** to eliminate CPU contention (`run/submission_results.jsonl`, `3,000` rows, **`0` mismatches**, **`0` budget violations**, `max_score_diff=0.0`).

### 5.1 Main Sequential 1,200-Event Results (`run/submission_results.jsonl`, `H=240`)

Main dual-panel figure: `run/figures_submission/storage_vs_latency.png` (top: p95 deletion latency vs committed repair bytes; bottom: p95 in-process recovery latency vs committed repair bytes on the same x-axis).

| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | State Restore p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wikipedia` | tight (`42050 B`) | `periodic_replay` | 100 | 16.84 | 17.18 | 14.89 | 239.0 | 33495 | 100% | 0 |
| `wikipedia` | tight (`42050 B`) | `sparse_replay` | 100 | 16.87 | 17.52 | 14.90 | 239.0 | 33495 | 100% | 0 |
| `wikipedia` | tight (`42050 B`) | `dense_journal` | 100 | 16.96 | 18.65 | 15.02 | 239.0 | 33486 | 100% | 0 |
| `wikipedia` | tight (`42050 B`) | `sparse_selective` | 100 | 17.09 | 18.27 | 15.06 | 239.0 | 33492 | 100% | 0 |
| `wikipedia` | tight (`42050 B`) | `sparse_selective_value` | 100 | 16.96 | 17.54 | 15.03 | 239.0 | 33492 | 100% | 0 |
| `wikipedia` | medium (`84100 B`) | `periodic_replay` | 100 | 16.45 | 16.85 | 0.23 | 203.0 | 60964 | 0% | 0 |
| `wikipedia` | medium (`84100 B`) | `sparse_replay` | 100 | 16.68 | 17.21 | 0.23 | 203.0 | 60964 | 0% | 0 |
| `wikipedia` | medium (`84100 B`) | `dense_journal` | 100 | 16.35 | 16.68 | 0.23 | 172.6 | 82676 | 72% | 0 |
| `wikipedia` | medium (`84100 B`) | `sparse_selective` | 100 | **2.52** | 4.50 | 0.23 | **7.9** | 60964 | **0%** | 0 |
| `wikipedia` | medium (`84100 B`) | `sparse_selective_value` | 100 | 2.68 | **4.03** | 0.23 | 8.7 | 64759 | **0%** | 0 |
| `wikipedia` | generous (`201840 B`) | `periodic_replay` | 100 | 12.12 | 17.44 | 0.24 | 143.4 | 82652 | 0% | 0 |
| `wikipedia` | generous (`201840 B`) | `sparse_replay` | 100 | 12.30 | 17.83 | 0.24 | 143.4 | 82652 | 0% | 0 |
| `wikipedia` | generous (`201840 B`) | `dense_journal` | 100 | 3.43 | 4.65 | 0.23 | **4.2** | 161295 | 0% | 0 |
| `wikipedia` | generous (`201840 B`) | `sparse_selective` | 100 | **3.08** | **4.63** | 0.24 | 5.9 | **82652** | **0%** | 0 |
| `wikipedia` | generous (`201840 B`) | `sparse_selective_value` | 100 | 4.09 | 5.56 | 0.24 | 5.0 | 98715 | **0%** | 0 |
| `mooc` | tight (`17150 B`) | `periodic_replay` | 100 | 16.06 | 16.34 | 14.66 | 239.0 | 13565 | 100% | 0 |
| `mooc` | tight (`17150 B`) | `sparse_replay` | 100 | 16.06 | 16.42 | 14.62 | 239.0 | 13565 | 100% | 0 |
| `mooc` | tight (`17150 B`) | `dense_journal` | 100 | 16.10 | 16.48 | 14.68 | 239.0 | 13556 | 100% | 0 |
| `mooc` | tight (`17150 B`) | `sparse_selective` | 100 | 16.10 | 16.34 | 14.66 | 239.0 | 13562 | 100% | 0 |
| `mooc` | tight (`17150 B`) | `sparse_selective_value` | 100 | 16.06 | 16.52 | 14.68 | 239.0 | 13562 | 100% | 0 |
| `mooc` | medium (`34300 B`) | `periodic_replay` | 100 | **15.84** | **16.11** | 0.13 | 201.0 | **25937** | 0% | 0 |
| `mooc` | medium (`34300 B`) | `sparse_replay` | 100 | 15.96 | 16.37 | 0.13 | 201.0 | 25937 | 0% | 0 |
| `mooc` | medium (`34300 B`) | `dense_journal` | 100 | 16.19 | 17.10 | 0.14 | 220.3 | 34107 | 92% | 0 |
| `mooc` | medium (`34300 B`) | `sparse_selective` | 100 | 17.48 | 18.15 | 0.13 | 179.5 | 25937 | 0% | 0 |
| `mooc` | medium (`34300 B`) | `sparse_selective_value` | 100 | 16.29 | 18.17 | 0.13 | **160.9** | 27882 | 0% | 0 |
| `mooc` | generous (`82320 B`) | `periodic_replay` | 100 | 9.05 | **16.18** | 0.13 | 137.8 | 42881 | 0% | 0 |
| `mooc` | generous (`82320 B`) | `sparse_replay` | 100 | 9.03 | 16.23 | 0.13 | 137.8 | 42881 | 0% | 0 |
| `mooc` | generous (`82320 B`) | `dense_journal` | 100 | **7.74** | 16.49 | 0.13 | 118.3 | 81979 | 40% | 0 |
| `mooc` | generous (`82320 B`) | `sparse_selective` | 100 | 9.36 | 17.23 | 0.13 | 105.0 | **42881** | 0% | 0 |
| `mooc` | generous (`82320 B`) | `sparse_selective_value` | 100 | 8.99 | 17.39 | 0.13 | **96.6** | 49881 | 0% | 0 |

*(Note: Zero observed mismatches applies strictly to the tested configurations and cases above—3,000 rows in Study A, 3,000 rows in Study B, 60 subprocess crash cases, and 30 pytest tests.)*

### 5.2 Did the Repeat Run Reproduce or Change Our Earlier Findings?
- **Wikipedia speedup REPRODUCED and grew stronger.** At `600 events / H=120`, medium-budget `sparse_selective_value` was `3.2×` faster at p95 than `periodic_replay` (`2.93 ms` vs `9.41 ms`). At `1,200 events / H=240`, it is **`4.2×` faster at p95 (`4.03 ms` vs `16.85 ms`)** and **`6.1×` faster at p50 (`2.68 ms` vs `16.45 ms`)**, while `dense_journal` suffers `72%` eviction fallback (`16.68 ms` p95). Even at generous budget, `sparse_selective` (`4.63 ms` p95, `82.7 KiB`) ties `dense_journal` (`4.65 ms`, `161.3 KiB`) at **half the storage**.
- **MOOC median-vs-tail trade-off CHANGED quantitatively at 2× scale.** At `600 events / H=120` (medium B), `sparse_selective_value` beat `periodic_replay` on overall p50 (`5.71 ms` vs `8.97 ms`) while trailing slightly on p95 (`10.18 ms` vs `9.65 ms`). At **`1,200 events / H=240` (medium B)**, **`periodic_replay` won both overall p50 (`15.84 ms`) and p95 (`16.11 ms`)**. Recorded evidence explains why: with `173` tightly coupled nodes and `H=240`, `sparse_selective` still had to recompute **`179.5`** neural transitions (and `sparse_selective_value` **`160.9`** transitions vs `201.0` for linear replay), so scattered SQLite predecessor lookups and shard reads wiped out the saved transitions. On `age_bucket=recent` (`N=51`), `sparse_selective_value` still cut p50 by **`2.4×`** (`6.45 ms` vs `15.76 ms` replay), showing selective repair remains valuable only when deletions are recent or the affected subgraph is sparse.

### 5.3 Stage Profile & Value-Eviction Ablation (`1,200` Events, `run/figures_submission/repair_profile.png`)
| Dataset | Budget | Policy | `forward_scan` | `reconstruct` | `ckpt_io` | `commit` | Total Mean |
|---|---|---|---:|---:|---:|---:|---:|
| `wikipedia` | medium | `sparse_selective` | 0.282 ms | 1.019 ms (37.9%) | 0.461 ms | 1.122 ms | 2.689 ms |
| `wikipedia` | medium | `sparse_selective_value` | 0.286 ms | 1.068 ms (38.1%) | 0.446 ms | 1.185 ms | 2.805 ms |
| `mooc` | medium | `sparse_selective` | 0.281 ms | **12.663 ms (89.7%)** | 0.254 ms | 0.875 ms | 14.109 ms |
| `mooc` | medium | `sparse_selective_value` | 0.286 ms | **11.358 ms (88.6%)** | 0.260 ms | 0.883 ms | **12.819 ms** |
| `mooc` | generous | `sparse_selective` | 0.281 ms | 7.491 ms (82.3%) | 0.394 ms | 1.048 ms | 9.102 ms |
| `mooc` | generous | `sparse_selective_value` | 0.284 ms | 6.897 ms (78.4%) | 0.558 ms | 1.316 ms | **8.802 ms** |

Reconstruction dominates **`89.7%`** of MOOC deletion latency. Work-per-byte eviction (`sparse_selective_value`) reduces MOOC medium-budget reconstruction by **`10.3%`** (`12.663 → 11.358 ms`), neural updates by **`10.4%`** (`179.5 → 160.9`), and `age_bucket=recent` p50 by **`2.4×`** (`17.00 → 6.45 ms`). However, when ~75–85% of the window's transitions remain reachable in MOOC, even fewer checkpoints cannot beat sequential replay's zero-lookup overhead.

### 5.4 Recovery Timer Verification (`run/submission_recovery_timers.json`, `repeats=3`)
We separate **in-process state restoration** (`recover()`) from **fresh-process time to first verified prediction** (spawning a new Python process, loading PyTorch/weights, opening SQLite, recovering, running `predict()`, and checking the oracle score; `max_score_diff = 0.0e+00` in all 30 cells):

| Dataset | Budget | State Restore p50 (ms) | Fresh-Process 1st Pred p50 (ms) | Max Score Diff |
|---|---|---:|---:|---:|
| `wikipedia` | tight (`42050 B`) | `15.22–15.56` | `659.0–667.7` | `0.0e+00` |
| `wikipedia` | medium (`84100 B`) | `0.28–0.30` | `640.6–671.6` | `0.0e+00` |
| `wikipedia` | generous (`201840 B`) | `0.28–0.30` | `648.9–690.0` | `0.0e+00` |
| `mooc` | tight (`17150 B`) | `15.14–15.39` | `651.1–679.3` | `0.0e+00` |
| `mooc` | medium (`34300 B`) | `0.17–0.20` | `646.8–691.6` | `0.0e+00` |
| `mooc` | generous (`82320 B`) | `0.18–0.19` | `691.4–743.0` | `0.0e+00` |

Whenever a head snapshot fits (`medium`, `generous`), state restoration takes `0.17–0.30 ms` across all five policies—confirming no policy hides deletion work at restart. At `tight` budget (`1.25×` anchor), all five safely shift `~15 ms` of replay to recovery. End-to-end fresh-process restart is dominated by Python + PyTorch cold-start (`~640–743 ms`).

---

## 6. Related Work

- **Temporal Graph Networks (Rossi et al., 2020)** define the per-node memory, message, GRU updater, and temporal neighbor scoring architecture adapted here for explicit single-event serving.
- **LateGraph** introduced exact selective TGN memory repair using dependency propagation and a rolling pre/post-state journal over a bounded horizon. We explicitly attribute selective TGN memory repair to LateGraph. Our project adds (1) a **crash-durable atomic deletion/recovery contract** tying event removal, snapshot retirement, epoch advancement, and idempotent receipts together across `SIGKILL` boundaries, and (2) a **durability- and storage-budget-matched evaluation** comparing sparse immutable shard fragments, value-aware eviction, periodic full replay, and a LateGraph-style rolling journal adaptation.
- **Dynamic Graph Unlearning & Forget Unlearning (Chourasia et al., ICML 2023)** highlight that counterfactual replay equivalence bounds application-visible serving state without guaranteeing erasure of information inferable from surviving interactions.

---

## 7. Limitations

1. **Frozen serving weights only:** Training-time parameter unlearning is outside scope.
2. **Single-process CPU prototype:** Experiments run single-threaded on local SQLite over chronological subsets (`600` and `1,200` events); full `157k`–`412k` event streams, batched GPU transitions, and multi-replica consensus remain future work.
3. **Dataset prefix:** `data/wikipedia.csv` contains the first `65,588` chronological rows from SNAP JODIE (both studies use complete prefixes of `600` or `1,200` events).
4. **Logical vs physical erasure:** Guarantees cover application-visible serving/recovery reads; raw OS/flash pages, external DB backups, and previously returned predictions are outside scope.
5. **Simple eviction heuristic:** `sparse_selective_value` models expected replay span uniformly over positions rather than weighting by observed node degree or deletion-request distribution.

---

## 8. Reproduction Commands

```bash
# 1. Prerequisite crash-after-COMMIT-before-reply demo (saves oracle comparison & retry receipt)
PYTHONPATH=src:. python3 -m erasure.cli demo --db run/submission_demo.sqlite --policy sparse_selective --json > run/submission_demo.json

# 2. Unit/integration suite (30 tests) and subprocess crash matrix (60 cases)
PYTHONPATH=src:. python3 -m pytest -q
PYTHONPATH=src:. python3 -m experiments.crash_matrix --commit-trials 3 --output run/crash_matrix.json

# 3. Sequential 1,200-event Wikipedia -> MOOC benchmarks, fairness audit, and figures
PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/wikipedia_1200.toml
PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/mooc_1200.toml
cat run/submission_wiki_1200.jsonl run/submission_mooc_1200.jsonl > run/submission_results.jsonl
PYTHONPATH=src:. python3 -m experiments.audit_fairness --input run/submission_results.jsonl --output run/audit_submission.json
PYTHONPATH=src:. MPLCONFIGDIR=/tmp/mplconfig python3 -m experiments.report --input run/submission_results.jsonl --figures-dir run/figures_submission --output-md run/submission_summary.md

# 4. Distinct recovery timers (in-process state restore vs fresh-process first verified prediction)
PYTHONPATH=src:. python3 -m experiments.measure_recovery --configs configs/wikipedia_1200.toml configs/mooc_1200.toml --repeats 3 --output run/submission_recovery_timers.json
```

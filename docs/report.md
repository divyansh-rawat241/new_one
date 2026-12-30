# The Deletion That Survives a Crash — Methods, Invariants, and Results

> **Historical baseline notice:** This report documents the earlier **Study A** configuration (`max_events=600`, `feature_dim=8`, `memory_dim=16`, `H=120`, `checkpoint_interval=30`, `value_candidate_interval=15`, `N=40`, `1,200` rows, legacy shared-helper oracle). It is **superseded** for submission claims by the matched `checkpoint_interval=40`, `1,200`-event benchmarks (`run/agy_out/phase11_remediation/storage/`), the standalone manuscript ([`docs/manuscript.md`](manuscript.md)), and the next-phase audit and results ([`docs/next_phase_audit.md`](next_phase_audit.md), [`docs/next_phase_results.md`](next_phase_results.md)). Preserved verbatim below for provenance.

> **Environment:** Apple M4 (16 GB RAM), macOS, Python `3.12.12`, `torch==2.12.0` (single-threaded CPU deterministic mode), `numpy==2.4.6`, `matplotlib==3.10.7`, `pytest==9.1.1`, stdlib `sqlite3` (`WAL`, `synchronous=FULL`, `foreign_keys=ON`).
>
> **Datasets used:**
> - **Real JODIE MOOC** (`data/mooc.csv`, 411,750 lines total, chronological first `600` events, `synthetic=False`).
> - **Real JODIE Wikipedia** (`data/wikipedia.csv`, 65,588-line chronological prefix downloaded from SNAP JODIE, first `600` events, `synthetic=False`).
> - **Synthetic pilots** (`synthetic_sparse_components`, `synthetic_hub_heavy`) kept explicitly labeled and separate below.

## 1. Correctness Contract & Invariants

For a frozen Temporal Graph Network with durable event head `W`, deletion window `H`, and committed deletion set `D`:
1. **Pure transition invariant.** Each retained event `(u, v, t, x)` reads pre-event `(memory, last_timestamp)` of `u` and `v` before writing either endpoint. Top-k temporal neighbor reads occur strictly in the scorer and never feed back into memory updates.
2. **Order & eligibility.** Post-deployment events receive strictly increasing positions `1..W`; equal-timestamp ties break deterministically by `event_id`; self-loops and out-of-order appends are rejected. Pre-deployment prefix events live at positions `<= 0` for top-k neighbor backfill. Eligible positions satisfy `max(0, W - H) < position <= W`.
3. **Replay invariant.** Starting from a clean anchor at `anchor_cut <= max(0, W - H)`, induction over surviving events in ascending position order yields bitwise-identical memories, timestamps, ordered neighbors, and probe scores against an independent chronological oracle (`src/erasure/replay.py`).
4. **Unaffected & reused-state invariants.** Nodes absent from `first_affected` never lost an update or read an affected state. For node `u` with latest surviving event `p <= c`, a previous-epoch checkpoint row at cut `q` is safe iff `p <= q <= c` and (`u` not in `first_affected` or `q < first_affected[u]`). An unaffected node may also reuse `old_head[u]` whenever `last_surviving(u, W) == p`.
5. **Two-phase iterative topological resolution.** Dependencies strictly decrease in position; Phase 1 discovers required events iteratively with a visited set, and Phase 2 evaluates them once in ascending position order (`src/erasure/selective.py`), avoiding Python recursion limits and cross-branch re-pushes.
6. **Atomic publication & budget liveness.** One SQLite transaction deletes event/incidence rows, writes/reuses immutable content-addressed shard fragments, retires incompatible non-anchor manifests (`cut >= earliest_deleted_pos`), advances `active_epoch`, and stores the idempotent `deletion_receipts` row. If optional head snapshots exceed `B`, the transaction commits a valid anchor + `replay_on_restart = 1`.

## 2. Priority 1: Privacy Failure Demo & Crash Matrix

- **Demo (`PYTHONPATH=src:. python3 -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective`):**
  - On `A-B, B-C, X-Y, C-D`, `unsafe_live` matches the oracle live (`True`), then resurrects `A-B` after restart (`4/6` memory mismatches; `C-D` snaps back to pre-deletion `0.349593` vs oracle `0.409247`; `A-B` becomes `0.192399` vs oracle `0.435664`; `X-Y` stays unaffected at `0.380708`).
  - Under `sparse_selective`, killing the child with `SIGKILL` (`rc=-9`) immediately after SQLite `COMMIT` and before reply leaves `demo-delete-1` durable: retry returns the saved idempotent JSON receipt, and restarted state matches the oracle bitwise (`mem=0, ts=0, nbr=0, max_score_diff=0.0`).
- **Crash matrix (`experiments.crash_matrix`):** Verified across all 5 durable policies (`periodic_replay`, `sparse_selective`, `sparse_selective_value`, `sparse_replay`, `dense_journal`) for `before_prepare`, `during_prepare`, `after_sql_staged`, 3 unsynchronized `during_commit` trials per policy, `after_commit_before_install`, `after_commit_before_reply`, `after_ack`, `during_recovery`, `after_recovery_reopen`, and `two_deletions_with_older_checkpoint` (**saved to `run/crash_matrix.json`**).

## 3. Priority 2: Decisive Real-Dataset Comparison (Wikipedia & MOOC)

Matched configuration: `max_events=600` (first 600 chronological events; `300` train/val prefix + `300` post-deploy), `feature_dim=8`, `memory_dim=16`, `H=120`, `shard_size=8`, `checkpoint_interval=30`, `value_candidate_interval=15`, `top_k=5`, `N=40` paired isolated requests per cell (stratified into old/recent and low/high activity), single-thread CPU, identical durability & oracle checks on every row (**1,200 rows, 0 mismatches**).

**Decisive figure:** `run/figures_real/storage_vs_latency.png` (top row: p95 deletion latency vs committed repair bytes; bottom row: cold recovery p95 vs committed repair bytes on the same x-axis).

| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | Rec p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wikipedia` | tight (`21980 B`) | `dense_journal` | 40 | 8.48 | 10.26 | 7.39 | 119.0 | 17429 | 100% | 0 |
| `wikipedia` | tight (`21980 B`) | `periodic_replay` | 40 | 8.51 | 9.51 | 7.48 | 119.0 | 17438 | 100% | 0 |
| `wikipedia` | tight (`21980 B`) | `sparse_replay` | 40 | 8.68 | 9.51 | 7.47 | 119.0 | 17438 | 100% | 0 |
| `wikipedia` | tight (`21980 B`) | `sparse_selective` | 40 | 8.26 | 8.49 | 7.24 | 119.0 | 17435 | 100% | 0 |
| `wikipedia` | tight (`21980 B`) | `sparse_selective_value` | 40 | 8.54 | 9.66 | 7.47 | 119.0 | 17435 | 100% | 0 |
| `wikipedia` | medium (`43960 B`) | `dense_journal` | 40 | 8.03 | 8.21 | 0.14 | 78.1 | 43634 | 65% | 0 |
| `wikipedia` | medium (`43960 B`) | `periodic_replay` | 40 | 6.41 | 8.37 | 0.14 | 81.5 | 33052 | 0% | 0 |
| `wikipedia` | medium (`43960 B`) | `sparse_replay` | 40 | 6.75 | 9.77 | 0.15 | 81.5 | 33052 | 0% | 0 |
| `wikipedia` | medium (`43960 B`) | `sparse_selective` | 40 | **1.57** | 2.40 | 0.14 | **6.8** | 33052 | **0%** | **0** |
| `wikipedia` | medium (`43960 B`) | `sparse_selective_value` | 40 | 1.70 | **2.38** | 0.14 | 7.4 | **31774** | **0%** | **0** |
| `wikipedia` | generous (`105504 B`) | `dense_journal` | 40 | 1.88 | 2.74 | 0.14 | **4.8** | 82794 | 0% | 0 |
| `wikipedia` | generous (`105504 B`) | `periodic_replay` | 40 | 5.55 | 8.30 | 0.14 | 74.8 | 36979 | 0% | 0 |
| `wikipedia` | generous (`105504 B`) | `sparse_replay` | 40 | 5.69 | 8.58 | 0.14 | 74.8 | 36979 | 0% | 0 |
| `wikipedia` | generous (`105504 B`) | `sparse_selective` | 40 | **1.63** | **2.44** | 0.14 | 6.4 | **36979** | **0%** | **0** |
| `wikipedia` | generous (`105504 B`) | `sparse_selective_value` | 40 | 1.83 | 2.58 | 0.14 | 5.6 | 45830 | 0% | 0 |
| `mooc` | tight (`10980 B`) | `dense_journal` | 40 | 8.11 | 8.77 | 7.08 | 119.0 | 8619 | 100% | 0 |
| `mooc` | tight (`10980 B`) | `periodic_replay` | 40 | 8.23 | 8.56 | 7.12 | 119.0 | 8628 | 100% | 0 |
| `mooc` | tight (`10980 B`) | `sparse_replay` | 40 | 8.13 | 8.67 | 7.12 | 119.0 | 8628 | 100% | 0 |
| `mooc` | tight (`10980 B`) | `sparse_selective` | 40 | 8.33 | 9.79 | 7.44 | 119.0 | 8625 | 100% | 0 |
| `mooc` | tight (`10980 B`) | `sparse_selective_value` | 40 | 8.66 | 9.42 | 7.42 | 119.0 | 8625 | 100% | 0 |
| `mooc` | medium (`21960 B`) | `dense_journal` | 40 | 7.97 | 8.36 | 0.10 | 101.3 | 21896 | 85% | 0 |
| `mooc` | medium (`21960 B`) | `periodic_replay` | 40 | 7.94 | **8.16** | 0.10 | 98.8 | **16428** | 0% | 0 |
| `mooc` | medium (`21960 B`) | `sparse_replay` | 40 | 8.14 | 8.44 | 0.10 | 98.8 | 16428 | 0% | 0 |
| `mooc` | medium (`21960 B`) | `sparse_selective` | 40 | 8.50 | 9.16 | 0.10 | 87.7 | 16428 | 0% | 0 |
| `mooc` | medium (`21960 B`) | `sparse_selective_value` | 40 | **7.29** | 8.64 | 0.10 | **76.8** | 17609 | 0% | 0 |
| `mooc` | generous (`52704 B`) | `dense_journal` | 40 | **4.39** | 8.17 | 0.10 | **49.8** | 52343 | 18% | 0 |
| `mooc` | generous (`52704 B`) | `periodic_replay` | 40 | 6.33 | 8.37 | 0.11 | 77.0 | 22620 | 0% | 0 |
| `mooc` | generous (`52704 B`) | `sparse_replay` | 40 | 6.28 | 8.44 | 0.10 | 77.0 | 22620 | 0% | 0 |
| `mooc` | generous (`52704 B`) | `sparse_selective` | 40 | 5.45 | **7.86** | 0.10 | 57.3 | **22620** | 0% | 0 |
| `mooc` | generous (`52704 B`) | `sparse_selective_value` | 40 | 5.34 | 8.25 | 0.11 | 51.8 | 28728 | 0% | 0 |

### Where Each Policy Wins (and Loses)
- **Wikipedia (~1% affected nodes):** `sparse_selective` and `sparse_selective_value` dominate medium budgets — **`2.38–2.40 ms` p95** (`3.5×` faster than `periodic_replay`, `3.4×` faster than `dense_journal`), **`12×` fewer neural updates**, **`0%` fallback** (vs `65%` `journal_evicted` for `dense_journal`), and **`2.2–2.6×` less storage** than `dense_journal` at generous budget. On old deletions (`age_bucket=old`, medium budget), `sparse_selective` hits **`1.86 ms` p50** vs `8.16 ms` replay and `8.08 ms` dense journal.
- **MOOC (~16–24% affected nodes):** Dense shared activity shrinks selective savings. At medium budget, plain `sparse_selective` (`8.50 ms` p50 / `9.16 ms` p95) is **slower than `periodic_replay`** (`7.94 ms` p50 / `8.16 ms` p95). At generous budget, `sparse_selective` achieves the lowest p95 (`7.86 ms`) using **`2.3×` less storage** than `dense_journal` (`22,620 B` vs `52,343 B`, which still suffers `18%` eviction).
- **Tight budget (`1.25×` anchor):** All 5 policies omit optional head snapshots cleanly and recover exactly via tail replay (`~7.1–7.5 ms` cold recovery vs `~0.10–0.14 ms` when a head snapshot fits). No policy hides work at restart.

## 4. Priority 3: Stage Profile & Targeted Improvement (`sparse_selective_value`)

Measured mean stage times (`run/figures_real/repair_profile.png`):

| Dataset | Budget | Policy | `forward_scan` | `reconstruct` | `ckpt_io` | `commit` | Total |
|---|---|---|---:|---:|---:|---:|---:|
| `wikipedia` | medium | `sparse_selective` | 0.140 ms | 0.695 ms (40.7%) | 0.246 ms | 0.682 ms | 1.705 ms |
| `wikipedia` | medium | `sparse_selective_value` | 0.142 ms | 0.746 ms (42.9%) | 0.216 ms | 0.661 ms | 1.740 ms |
| `mooc` | medium | `sparse_selective` | 0.150 ms | **6.063 ms (85.6%)** | 0.191 ms | 0.662 ms | 7.085 ms |
| `mooc` | medium | `sparse_selective_value` | 0.149 ms | **5.344 ms (84.5%)** | 0.176 ms | 0.632 ms | **6.322 ms** |
| `mooc` | generous | `sparse_selective` | 0.151 ms | 4.060 ms (80.2%) | 0.215 ms | 0.654 ms | 5.065 ms |
| `mooc` | generous | `sparse_selective_value` | 0.158 ms | 3.874 ms (76.1%) | 0.305 ms | 0.824 ms | 5.092 ms |

Because **reconstruction dominates `85.6%`** of medium-budget MOOC latency, we implemented **value-aware checkpoint eviction** (`sparse_selective_value` in [`store.py`](../src/erasure/store.py)): instead of evicting the oldest checkpoint (FIFO), it evicts the checkpoint minimizing `((cut - prev_cut) * (next_cut - cut)) / freed_unique_bytes` — the least expected replay work saved per byte freed — fed with denser candidate checkpoints (`value_candidate_interval = 15`).

**Measured impact on real MOOC (medium budget, `21,960 B`):**
- `reconstruct` dropped **`6.063 ms` → `5.344 ms` (`-11.9%`)**.
- Mean neural updates dropped **`87.7` → `76.8` (`-12.4%`)**.
- Overall p50 dropped **`8.50 ms` → `7.29 ms`** (beating `periodic_replay` `7.94 ms` and `dense_journal` `7.97 ms`) and p95 dropped **`9.16 ms` → `8.64 ms`**.
- On `age_bucket=recent`, p95 dropped **`8.69 ms` → `4.74 ms` (`-45.5%`)**.
- On real Wikipedia (medium budget), `sparse_selective_value` stayed tied at p95 (`2.38 ms` vs `2.40 ms`) while reducing committed bytes (`31,774 B` vs `33,052 B`).

## 5. Synthetic Pilot Results (Separate Reference)
Earlier synthetic pilot results (`synthetic_sparse_components`, `synthetic_hub_heavy`; 480 rows, 0 mismatches) remain preserved in `run/results.jsonl` and `run/summary.md`. On `synthetic_sparse_components` (medium budget), `sparse_selective` hit `1.23 ms` p50 / `1.66 ms` p95 (`4.7` updates) vs `periodic_replay` `4.09 ms` / `5.83 ms` (`52.0` updates). On `synthetic_hub_heavy` (generous budget), `sparse_selective` p95 (`7.14 ms`) lost to `periodic_replay` (`5.84 ms`) and `dense_journal` (`5.84 ms`).

## 6. Reproducing From Scratch
```bash
PYTHONPATH=src:. python3 -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective
PYTHONPATH=src:. python3 -m pytest -q
PYTHONPATH=src:. python3 -m experiments.crash_matrix --commit-trials 3 --output run/crash_matrix.json
PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/wikipedia.toml
PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/mooc.toml
cat run/real_wikipedia.jsonl run/real_mooc.jsonl > run/real_results.jsonl
PYTHONPATH=src:. MPLCONFIGDIR=/tmp/mplconfig python3 -m experiments.report --input run/real_results.jsonl --figures-dir run/figures_real --output-md run/summary_real.md
```

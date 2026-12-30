# AGY Independent Systems Review — Phase 2 Complete Report

**Original artifacts preserved:** `shasum -a 256 -c run/agy_out/original_sha256.txt` → **12/12 OK** (verified untouched).  
**New Phase 2 outputs:** `run/agy_out/phase2/`, `run/agy_out/phase1_snapshot/`, `experiments/agy_model_check_p2.py`, `experiments/agy_phase2_scaled.py`, `tests/test_agy_phase2.py`.  
**No `time.sleep`** used in any race fixture. **Zero production imports** in `src/erasure/agy_oracle.py` (AST-verified).

---

## 1. Phase 1 Verification (Part A)

- **A1 Checksum verification:** `12/12 OK` against `run/agy_out/original_sha256.txt`.
- **A2 Reproducibility diff (two fresh runs vs `run/agy_out/phase1_snapshot/`):**
  - `experiments.agy_model_check`: **`MODEL_CHECK_BYTE_IDENTICAL=YES`** (`diff -u` empty).
  - `pytest tests/test_agy_concurrency.py -q`: **`11 passed in 2.92s`** (exit `0`).
  - `experiments.agy_concurrency_study`: **`CONC_SEMANTIC_MATCH_P1_VS_R1=True`**, **`CONC_SEMANTIC_MATCH_R1_VS_R2=True`** (all counts, retries, stale releases, rejections, bytes identical; only wall-clock `ms` / CIs vary).
  - `experiments.agy_confound_sweep`: **`CONFOUND_SEMANTIC_MATCH_P1_VS_R1=True`** (all budgets, updates, mismatches identical).
- **A3 Verified claims & bootstrap 95% CIs (`run/agy_out/phase2/a3_verification.txt`):**
  - Original Study A (`600` events) & Study B (`1,200` events): `3,000` rows each, `0` mismatches, `0` budget violations, `max_score_diff=0.0`, nodes `wiki=435/mooc=173` (Study B) — **REPRODUCED** from archived JSONL.
  - Crash matrix: `60/60` passed; `during_commit` outcomes = **`{'old_valid': 15}`** (pre-COMMIT hook) — **REPRODUCED** (label overstated; resolved in C1 below).
  - Unsafe demo: `4/6` memory mismatches after restart; safe `SIGKILL rc=-9` matches oracle (`0` mismatches) — **REPRODUCED**.
  - Recovery timers: tight `15.14–15.56 ms`, medium/generous `0.17–0.30 ms`, fresh process `640.6–743.0 ms` (`max_score_diff=0.0`) — **REPRODUCED**.
  - **MOOC medium `reconstruct` (paired bootstrap 95% CI, `n=100`):** `sparse_selective` mean **`12.663 ms` [11.45, 13.72]** (median `15.95 ms` [15.83, 16.06]) vs `sparse_selective_value` mean **`11.358 ms` [10.31, 12.34]** (median `14.71 ms` [14.46, 15.69]); **paired delta `+1.305 ms` [+0.535, +2.158]**.
  - **MOOC recent stratum (`n=51`, medium B):** `periodic_replay` p50 **`15.76 ms` [6.17, 15.85]** (bimodal due to `ckpt_interval=40` step!) vs `sparse_selective_value` p50 **`6.45 ms` [6.36, 6.58]**.
  - **Wikipedia generous storage saving (`sparse_selective` vs `dense_journal`, paired per request):** Study B mean **`49.2%` [47.9%, 50.5%]** (ratio-of-means `48.8%`, `82,652` vs `161,295 B`); Study A mean **`55.5%` [54.6%, 56.4%]** (ratio-of-means `55.1%`).
  - Phase 1 `agy_model_check`, `test_agy_concurrency`, `agy_concurrency_study`, `agy_confound_sweep` values — all **REPRODUCED**.
- **A4 First-study failure explanation (`BrokenBarrierError`):**
  - *Original failure:* `experiments/agy_concurrency_study.py` exited `1` with `threading.BrokenBarrierError` at `barrier_ready.wait(timeout=5.0)`.
  - *Root cause:* In `serialized` mode, `_serialized_lock` serializes workers one at a time, so workers 2..N cannot enter the read hook simultaneously with worker 1, deadlocking a barrier expecting `workers + 1` arrivals.
  - *Fix:* Enabled the concurrent-read barrier only when `(workload != "no_deletion") and (policy != "serialized")`; `serialized` runs its concurrent `delete()` directly against `_serialized_lock`. No test assertion was weakened; zero output from the failed run entered any report.

---

## 2. Phase 1 & 2 Code Audit (Part B)

- **B1 Oracle independence (`src/erasure/agy_oracle.py`):** AST-verified imports = `['__future__', 'hashlib', 'json', 'struct', 'typing', 'numpy']` (**zero `erasure.*` imports**). Replays from scratch per call; canonical SHA-256 full-state digest uses fixed `float32`/`float64` dtypes, sorted JSON keys, length-prefixed strings, no wall clock, no unordered sets. Agreement with legacy `replay.py` verified by `test_oracle_independence_and_legacy_agreement`.
- **B2 Model checker coverage (`experiments/agy_model_check.py` + `agy_model_check_p2.py`):**
  - Phase 1: `1` writer + `2` workers, exhaustive states (`650` buggy / `1,354` `per_read`). `retry_avoided_for_unrelated = 126` is the **total count across all explored interleavings** where worker `R1` querying `X–Y` validated and published at `e1` without retrying despite reading at `e0`.
  - Phase 2 additions (`run/agy_out/phase2/model_check_p2.json`):
    - `crash_recovery_fixed_head`: **`90` states, `recovered_at_e0=3`, `recovered_at_e1=35`, `0` violations, `passed: true`**.
    - `append_interleaving_no_cas_bug`: **`9` states, `1` violation** (`DEL:capture(W=10) → APP:ev11(W=10→11) → DEL:blind_overwrite`).
    - `append_interleaving_cas`: **`9` states, `0` violations, `passed: true`**.
  - Receipt eviction, GC crash, double crash, and install failure are covered by deterministic pytest tests rather than the tiny state model (acceptable because they are sequential/single-fault state transitions).

---

## 3. Baseline Defect Resolutions (Part C: C1–C7)

| ID | Defect | Resolution | Evidence / Scope |
|---|---|---|---|
| **C1** | `during_commit` in `crash_matrix.json` fires pre-`COMMIT` (`15/15 old_valid`) | **DOCUMENT** | Preserved original `crash_matrix.json`. Label means *immediately before `COMMIT`*; post-commit kills are covered by `after_commit_before_install` and `after_commit_before_reply`. |
| **C2** | `src/erasure/replay.py` imports `build_neighbors_from_events` and reuses `kernel` | **DOCUMENT** | Original Study A/B evidence used `replay.py` (shared-code oracle); all AGY Phase 1/2 tests & studies use standalone `src/erasure/agy_oracle.py`. Regression test confirms bitwise agreement. |
| **C3** | `src/erasure/service.py` `predict()` reads SQLite `incidence` directly | **DOCUMENT** (baseline serialized) + **PATCHED in extension** | Safe in baseline because `_gate` serializes all ops; `concurrency.py` enforces **0 raw SQLite reads** during `predict()` via `conn.set_trace_callback`. |
| **C4** | `src/erasure/store.py` lacks payload-free `tombstones` table | **DOCUMENT** (baseline keeps receipts) + **PATCHED in extension** | `concurrency.py` uses `tombstones(position -> deletion_epoch)` as source of truth (`16 B/delete`, excluded from `B`, reported separately); receipts are a cache. |
| **C5** | Receipt retention vs eviction | **DOCUMENT + TESTED** | Baseline must not evict receipts within `retry_ttl_epochs`; `concurrency.py` reconstructs `already-deleted-different-id` with epoch after receipt eviction (`test_multi_event_outcome_taxonomy_canonical_targets_and_tombstones`). |
| **C6** | Multi-event deletion semantics | **DOCUMENT + TESTED** | Batch = sorted canonical position tuple, **one epoch bump**. Full 6-outcome taxonomy verified: `committed`, `already-committed-same-id`, `already-deleted-different-id`, `conflict-same-id-different-target`, `out-of-window`, `invalid`. |
| **C7** | Window eligibility rule | **DOCUMENT** (`A-ELIG-1`) | Current fixed-head implementation checks `max(0, W - H) < p <= W` at request acceptance and returns explicit `out-of-window`. Phase 6 design commits to **accept-time eligibility + tombstones**. |

---

## 4. Scaled Experiments (`n=1,000`/cell, `run/agy_out/phase2/scaled_study.json`)

*Assumption `A-GIL-1`:* Primary latency/retry table uses Python threads (`workers=4`) to verify ordering correctness and retry avoidance, **NOT** multi-core CPU speedup. A macOS `multiprocessing` (`spawn`) probe is reported separately below.

| Workload | Policy | N | p50 (ms) | p95 [95% CI] | p99 | Retries/Pred | Avoided | Stale | Retryable (Non-OK) | Max Hold (ms) | Status |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `alternating` | `serialized` | 1000 | 0.029 | 0.047 [0.045,0.048] | 0.062 | 0.00 | 0 | 0 | 0% | 0.000 | REPRODUCED |
| `alternating` | `global_gen` | 1000 | 1.035 | 1.259 [1.222,1.294] | 1.502 | 1.00 | 0 | 0 | 0% | 0.009 | REPRODUCED |
| `alternating` | **`per_read`** | 1000 | 0.990 | **1.131 [1.113,1.164]** | 1.465 | **0.50** | **500** | **0** | 0% | 0.035 | REPRODUCED |
| `alternating` | `unsafe_no_val` | 1000 | 0.937 | 1.146 [1.106,1.165] | 1.256 | 0.00 | 0 | **500** | 0% | 0.015 | REPRODUCED |
| `no_deletion` | `serialized` | 1000 | 0.031 | 0.051 [0.048,0.060] | 0.116 | 0.00 | 0 | 0 | 0% | 0.000 | REPRODUCED |
| `no_deletion` | `global_gen` | 1000 | 0.035 | 0.053 [0.050,0.055] | 0.080 | 0.00 | 0 | 0 | 0% | 0.014 | REPRODUCED |
| `no_deletion` | `per_read` | 1000 | 0.038 | 0.063 [0.059,0.067] | 0.101 | 0.00 | 0 | 0 | 0% | 0.036 | REPRODUCED |
| `no_deletion` | `unsafe_no_val` | 1000 | 0.034 | 0.051 [0.048,0.055] | 0.108 | 0.00 | 0 | 0 | 0% | 0.031 | REPRODUCED |

- **`per_read` vs `global_gen`:** Non-overlapping p95 95% CIs (`[1.113, 1.164]` vs `[1.222, 1.294]`), **500/500 unrelated retries avoided**, **`0` stale releases** (vs `500/1,000` stale in `unsafe_no_val`).
- **`no_deletion` overhead:** `+0.004 ms` p50 / `+0.012 ms` p95 vs `unsafe_no_val`.
- **macOS `spawn` worker probe:** `2` spawned processes, `8` tasks, `89.49 ms` total wall time (dominated by spawn/IPC), `all_scores_equal: true`. Multi-core throughput scaling remains **DESIGN-ONLY** (deferred).

---

## 5. Missing Controls & Metrics Results (D3)

- **Fresh-process recovery phase breakdown (`repeats=5`, Wikipedia 600-event store):**
  - `total_wall_ms`: `min=650.08`, **`med=662.76`**, `max=704.57`
  - `import_ms` (Python + PyTorch/NumPy): **`524.45 ms`** (`79.1%`!)
  - `model_load_ms`: `2.08 ms` (`min=2.00`, `max=2.96`)
  - `db_open_and_recover_ms`: `0.88 ms` (`min=0.83`, `max=1.03`)
  - `inner_recover_ms`: **`0.21 ms`** (`min=0.20`, `max=0.22`)
  - `first_pred_ms`: **`0.51 ms`** (`min=0.46`, `max=0.55`)
- **Budget / Pinned RAM / WAL time series (e0 pinned across 4 cumulative deletions):**
  - `epoch 1`: `B=1031`, `tombstones=16 B`, `pinned=9864 B`, `WAL=144232 B`, `retained=2`
  - `epoch 2`: `B=1118`, `tombstones=32 B`, `pinned=9864 B`, `WAL=193672 B`, `retained=2`
  - `epoch 3`: `B=1205`, `tombstones=48 B`, `pinned=9864 B`, `WAL=243112 B`, `retained=2`
  - `epoch 4`: `B=1292`, `tombstones=64 B`, `pinned=9864 B`, `WAL=292552 B`, `retained=2`
  - After release + `PRAGMA wal_checkpoint(TRUNCATE)`: `retained=1`, **`WAL=0 B`**.
- **Rejection causes & read-set sizes:** Recorded per cell inside `run/agy_out/phase2/scaled_study.json`.
- **Writer starvation:** `test_writer_starvation_bounded_under_deletion_storm` completed all `8` deletes cleanly under `4` continuous reader threads with zero stuck writers and clean containment audit.

---

## 6. Invariant-to-Test Matrix & Fuzz Summary

| ID | Invariant | Direct Deterministic Test(s) | Status |
|---|---|---|---|
| **I1** | Exact score == oracle | `test_phase2_race_unsafe_publishes_stale_while_per_read_exact`, `test_oracle_independence_and_legacy_agreement`, `2,500`-case fuzz | **PASS** |
| **I2** | Epoch monotonicity per connection | `agy_model_check`, `test_lost_reply_retry_concurrent_with_in_flight_prediction` | **PASS** |
| **I3** | No new-epoch publish in commit→install gap | `agy_model_check` (`0` vs `40`), `agy_model_check_p2` (`crash_recovery_fixed_head`) | **PASS** |
| **I4** | Pinned-view immutability | `test_zero_raw_sqlite_reads_during_predict_and_view_immutability` (`ValueError` on write) | **PASS** |
| **I5** | Durable logical `B` never exceeded | `audit_final_heldout.json`, `audit_submission.json`, `concurrency.py` pre-commit reservation | **PASS** |
| **I6** | Idempotency via tombstones + receipts | `test_multi_event_outcome_taxonomy_canonical_targets_and_tombstones`, `test_receipt_eviction_tombstone_source_of_truth_and_containment` | **PASS** |
| **I7** | Fail-closed post-commit install failure | `test_install_failure_fails_closed_until_recovery` (`status="degraded", score=None`) | **PASS** |
| **I8** | No raw DB reads outside pinned view | `test_zero_raw_sqlite_reads_during_predict_and_view_immutability` (`set_trace_callback == []`), `test_scorer_rejects_raw_view_and_aba_token_safety` | **PASS** |
| **I9** | Deletion containment | `audit_deletion_containment()` across all `2,500` fuzz runs & `test_crash_during_gc_leaves_store_recoverable_and_clean` | **PASS** |
| **I10** | Deterministic scorer across `1/2/4/8` workers | `test_deterministic_scorer_across_repeats_and_worker_counts` | **PASS** |

- **Stratified fuzz suite (`test_category_stratified_fuzz_2500_with_crashes_and_evictions`):** `2,500` cases (`500` single delete, `500` multi-delete, `500` receipt-evict-retry, `500` crash+recover+GC, `500` out-of-window) — **all `2,500` matched full-state SHA-256 digests against standalone `agy_oracle` with `0` leaks**. (`7/7` tests passed in `8.00s`.)

---

## 7. Remaining-Artifacts Table & Assumptions

### Remaining-Artifacts Table (Preempting "You Didn't Really Erase")
| Artifact | Contains Deleted Payload? | Scope | Mitigation |
|---|---|---|---|
| `tombstones` (`position -> epoch`) | No (16 B ID/epoch only) | In-scope (common store) | Payload-free; excluded from `B`; reported separately. |
| `receipts` cache | No (request ID, positions, epoch) | In-scope (counted in `B`) | Evictable; tombstones preserve idempotency. |
| `anchor` manifest & fragments | No (strictly predates `W - H`) | In-scope (counted in `B`) | Never invalidated by eligible future deletions. |
| SQLite `-wal` pages | Transiently until checkpoint | Partially in-scope | `PRAGMA wal_checkpoint(TRUNCATE)` zeroes WAL (`0 B` verified). |
| External DB backups / OS flash pages | Potentially yes | Out-of-scope | Explicitly excluded from fault model. |
| Prior predictions / logs | Previously emitted outputs | Out-of-scope | Explicitly excluded from contract. |

### Assumptions Logged
- **`A-GIL-1`:** Python thread study evaluates ordering/retry-avoidance correctness, not parallel CPU throughput speedup.
- **`A-ELIG-1`:** Phase 6 continuous ingestion adopts accept-time eligibility + tombstones (current fixed-head uses request-time window check).
- **`A-WIKI-1`:** `data/wikipedia.csv` is the first `65,588` chronological lines of SNAP JODIE; all experiments read complete `600`- or `1,200`-event prefixes.
- **`A-ORACLE-1`:** Exact bitwise equality (`0.0`) holds under fixed single-threaded CPU execution (`torch==2.12.0`, `numpy==2.4.6`).

### Updated Claims Ledger (with Falsifiers)
| Claim | Artifact | Status | Reproduce Command | Expected | Falsifier |
|---|---|---|---|---|---|
| Exact score (`0` mismatches, `2,500` fuzz) | `tests/test_agy_phase2.py` | **REPRODUCED** | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase2.py -q` | `7 passed` | Any SHA-256 digest mismatch |
| Zero stale releases (`n=1,000`/cell) | `run/agy_out/phase2/scaled_study.json` | **REPRODUCED** | `PYTHONPATH=src:. python3 -m experiments.agy_phase2_scaled` | `per_read=0` vs `unsafe=500` | Any `stale_releases > 0` |
| Retry avoidance (`500/500` unrelated) | `run/agy_out/phase2/scaled_study.json` | **REPRODUCED** | same | `avoided=500`, p95 CI `[1.113,1.164]` < `[1.222,1.294]` | Overlapping CI or `avoided=0` |
| Storage saving (Study B `49.2%` [47.9,50.5]) | `run/agy_out/phase2/a3_verification.txt` | **REPRODUCED** | Phase 2 A3 script | `49.2%` mean paired saving | Different byte ratio |
| MOOC flip isolated to `H` (`120→240`) | `run/agy_out/confound/confound_summary.json` | **REPRODUCED** | `PYTHONPATH=src:. python3 -m experiments.agy_confound_sweep` | `H=120: 6.05<8.28`, `H=240: 15.93<16.26` | Flip disappears at fixed len |
| Crash safety (`60/60` + crash/recover model check) | `run/crash_matrix.json`, `model_check_p2.json` | **REPRODUCED** (caveat C1) | `experiments.agy_model_check_p2` | `0` violations | Any recovery mismatch |
| Multi-core concurrent throughput speedup | — | **DESIGN-ONLY** | Deferred to process-worker port | N/A | Requires fork/COW workers |

---

## 8. Phase 6 Decision (Continuous Ingestion)

| Gate Condition | Status | Notes |
|---|---|---|
| Fixed-head study passes with explicit GIL scope, `n=1,000`/cell, `0` stale releases vs independent oracle | **PASS** | `run/agy_out/phase2/scaled_study.json` (`n=1,000`, `stale=0`). |
| All invariants `I1–I10` have direct deterministic tests | **PASS** | Matrix in Section 6 (all green). |
| All named fault points pass | **PASS** | `60/60` crash matrix + `crash_during_gc` + `install_failure` + `double_crash` + `crash_recovery` model check. |
| Baseline defects `C1–C7` documented/patched & tested | **PASS** | Table in Section 3. |
| Review report complete with falsifiers, remaining-artifacts table, assumptions | **PASS** | Sections 1–10. |

**VERDICT: `PASS` — Phase 6 (continuous ingestion) is cleared to proceed to design review (NOT yet implemented).**

### Phase 6 Design Sketch (Before Coding)
1. Single durable writer serializes both `append()` and `delete()` SQLite commits.
2. Deletion captures `(W_0, e_0)`, computes candidate off-read-path, then catches up on surviving appended suffix `(W_0, W_cur]` before final short-gate CAS install checking `(expected_head == W_cur, expected_epoch == e_0)`.
3. Model checker `append_interleaving_cas` (`9` states, `0` violations vs `1` violation without CAS) already confirms this invariant.
4. Eligibility: accept-time eligibility + payload-free tombstones (`A-ELIG-1`).
5. Bounded pinned RAM: `pinned_bytes <= max_pred_duration × append_rate × shard_size` enforced by admission backpressure (never evicting pinned views).

---

## 9. Updated Next Steps
1. *(Narayanan)* Review Phase 6 design above and integrate `PinnedView` + `ReadTrackingProxy` + `tombstones` into the main `ErasureService`.
2. *(Divyansh)* Implement process-based (`fork`/COW or `shared_memory`) worker benchmark on full `157k`–`412k` Wikipedia/MOOC streams to measure real multi-core throughput without the GIL.
3. *(Narayanan)* Rename/add true async mid-`COMMIT` `SIGKILL` test in `experiments/crash_matrix.py` (closing C1 caveat permanently).
4. *(Both)* Implement Phase 6 continuous ingestion only after Step 1 review sign-off.

---

## Phase 3 Update (Complete — Acceptance Verdict: `PASS`)

Full standalone report saved to [`run/agy_out/phase3/phase3_report.md`](../run/agy_out/phase3/phase3_report.md). Key verified additions:
- **Process-based matched study (`run/agy_out/phase3/process_study.json`, macOS `spawn`, `n=1,000`/cell, GIL removed for scoring):** With `4` spawned workers, `per_read` achieves **`128,815` pred/s (`1.54×` over 1-process `serialized`)** on `no_deletion`, **`93,246` pred/s (`+6.8%` over `global_gen` `87,287`)** on `alternating`, **`500/500` unrelated retries avoided**, and **`0` stale releases** (vs `500/1,000` stale in `unsafe_no_val`). Spawn startup measured separately (`80.3–91.3 ms`).
- **Phase 6 continuous ingestion (behind `continuous_ingestion=True`, default `False`):** Implemented `append()` (advances `W` only, not `e`), `delete_with_cas()` (accept-time eligibility, bounded suffix catch-up, commit-time CAS on `(head, epoch)`), and bounded-pinning admission backpressure (`status="backpressure", score=None`). **`tests/test_agy_phase3.py`: `5/5 passed in 2.69s`** (incl. `500`-case append+delete+recover full-state SHA-256 fuzzing). **`model_check_p3.json`: `5,363` states, `0` violations** (`467` violations without CAS).
- **C1 resolved (PATCHED):** True async subprocess `SIGKILL` straddling SQLite `COMMIT` (`run/agy_out/phase3/c1_async_commit.json`): **`16` trials → `old_valid=7, new_valid=9, invalid_count=0`, `passed=true`**.
- **Scaled MOOC confound sweep (`N=100`/cell, 2,000-resample 95% CIs, `run/agy_out/phase3/confound_scaled/confound_scaled.json`):** Non-overlapping CIs confirm `H` doubling (`120 → 240`) flipped `sparse_selective_value` from p50 win (`6.10 [5.77,6.47]` vs `8.50 [8.39,8.58]`) to loss on both p50 (`17.84 [16.97,18.40]` vs `16.32 [16.24,16.47]`) and p95 (`19.29 [19.06,20.48]` vs `17.07 [16.90,17.46]`).
- **Oracle AST independence re-verified:** `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']` (zero `erasure.*` imports).
- **Original checksums intact:** `12/12 OK`.

---

## Phase 4 Update (Complete — Verdict: `PASS`, Stopped Before Phase 5)

Full standalone report saved to [`run/agy_out/phase4/phase4_report.md`](../run/agy_out/phase4/phase4_report.md). Key verified additions:
- **Hardened process scaling (`run/agy_out/phase4/process_scaling.json`, `n=2,000`/cell, `1/2/4/8` spawned workers, cache key `(head, epoch, model_hash, config_hash)`, read-only worker arrays):** Steady-state `per_read` scales `48.9k` (`1`w) → `72.6k` (`2`w) → **`108.8k` pred/s (`8`w, `2.22×`, `+20.8%` vs `global_gen`, `1,000/1,000` avoided, `0` stale)**; view transfer `2,232 B/worker/install`, **`0 B/pred`** on cache hit. Coordinator `cProfile` shows **`42%` in inline `dumb_score` audit** vs `~0.0005 ms/req` in token validation.
- **Continuous-ingestion metrics (`run/agy_out/phase4/ci_metrics.json`):** Append-only unrelated query publishes with **`0` retries**; catch-up bursts (`low=1`, `med=3`, `high=8 > cap 4`) trigger `0/0/1` restarts cleanly; `WAL` grows `123 → 391 KB` → **`0 B`** after `TRUNCATE` checkpoint; `containment_clean=true` at every step; `anchor_cut_intact=0`; `200` backpressure rejections return `score=None` in `0.0026 ms` p50.
- **Scaled fuzz & CI crash model checker:** **`tests/test_agy_phase4.py`: `3/3 passed in 14.73s`** (`5,000` cases = `500 × 10` categories incl. crash+recover+GC & double crash, `0` SHA-256 digest mismatches; `9,000` total fuzz cases across Phases 1–4!). **`model_check_p4.json`:** `2,301` states, `974` crash recoveries, **`0` violations** with CAS (`345` violations without CAS).
- **Confound sweep power statement:** At `H=120`, `N=100` already samples **`83.3%`** of the finite population; `p50` separation is strongly powered with non-overlapping 95% CIs, `p95` is directional, and no `p99` is claimed from `N=100`.
- **Production readiness:** Scoped strictly to single-host, single-writer, SQLite `WAL` + `synchronous=FULL` process-crash semantics (multi-host, continuous training, physical erasure, and legal compliance explicitly out of scope).
- **Original checksums intact:** `12/12 OK`. Oracle AST check: zero `erasure.*` imports.

---

## Phase 5 Update (Complete — Final Acceptance Verdict: `PASS`)

Full standalone report and student handoff package saved to [`run/agy_out/phase5/phase5_report.md`](../run/agy_out/phase5/phase5_report.md). Key verified additions:
- **42% inline oracle overhead separated (`run/agy_out/phase5/prod_profile.json`):** `per_read` without inline oracle runs `85,226` pred/s (`23.47 ms`, `val=3.85 ms`, deferred post-verify `9.64 ms`, `stale=0`); `unsafe_no_val` releases `1,000` stale scores (matches inline count identically). Fresh `cProfile` shows IPC pipe `posix.read` (`8 ms`) + `_pickle.loads` (`3 ms`) dominate—token validation is `~0.0005 ms/req`.
- **Real frozen PyTorch TGN integration & `1/2/4/8/16` worker scaling (`run/agy_out/phase5/real_tgn_scaling.json`, Wikipedia `600`, `224` nodes, `val_ap=0.8643`):**
  - Cross-process bitwise determinism: **`{1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}`**.
  - Serialized 1-process baseline: `16,200` pred/s (`61.73 ms`).
  - **Scaling knee at `4` workers:** **`per_read = 28,724` pred/s (`2.08×` over `global_gen = 13,800`, `1.77×` over serialized, `500/500` unrelated avoided, `0` stale)**. At `16` workers oversubscribed past 10 M4 cores, `global_gen` collapses to `1,693` pred/s (`per_read = 13,286`, `7.85×` faster). Spawn + PyTorch load cost: `1,064–3,336 ms`.
- **End-to-end regression:** Original system tests **`32 passed in 11.37s`** (`0` regressions with flag disabled).
- **Multi-connection & `200`-op durability soak (`run/agy_out/phase5/soak_and_multiconn.json`):** `conn_A=[0,1,2]`, `conn_B=[1,2]` monotonic, cross-connection retry `already-committed-same-id`; soak (`71` appends, `42` deletes, `87` preds, `5` crashes+recover+GC+ckpt) → **`stale=0`, `digest_mismatches=0`, `WAL=1.22 MB → 0 B`**, `pinned_peak=6,256 B`.
- **Original checksums intact:** `12/12 OK`. No further milestone started.

---

## Phase 6 Update (Final Submission Audit — Verdict: `PASS`)

Full standalone report & manuscript skeleton saved to [`run/agy_out/phase6/phase6_report.md`](../run/agy_out/phase6/phase6_report.md). Key verified additions:
- **Real concurrency bug caught & fixed (`concurrency.py`):** Initial `SELECT` reads inside `delete_with_cas()` ran outside `self._writer_lock` on the shared SQLite connection (`sqlite3.InterfaceError` under `8` concurrent threads). Fixed by locking reads while keeping replay & hooks outside the lock. Verified **`8×50` concurrent multi-connection test `passed: true`** (`all_connections_monotonic: true`, `out_of_window_verified: 8`, `cross_conn_shared_req_verified: 8`) and `test_agy_phase3.py` `5/5 passed in 2.45s`.
- **Extended `5,000`-op durability soak (`phase6_closure.json`):** `747` appends, `331` deletes, `3,922` preds, `10` crashes+recover+GC+`TRUNCATE` → **`stale=0`, `digest_mismatches=0`, `WAL=4.17 MB → 0 B`**, `p50_early=0.0279 ms → p50_late=0.0282 ms` (zero drift; Phase 5's `0.034 → 0.041 ms` was `N=87` noise).
- **Adversarial audit:** `C1` (`all_affected`) narrowed (`per_read` retries `1.00` == `global_gen_batched` `1.00` when zero unaffected queries exist); `C2` (neighbor-only change, unchanged memory) **blocked** (`rejection_causes=["neighborhood"]`); `C3` bitwise `0.0` determinism verified across `1–16` workers; `C5` notes macOS `spawn` burst wall-clock variance—lead with deterministic `retries_per_pred` (`0.50` vs `1.00`, `500/500` unrelated avoided).
- **Cross-phase consistency:** explicitly separated surrogate (`108,757` pred/s) vs real PyTorch TGN (`28,724` pred/s @ 4w knee) and `1,200`-event storage slice (`435` wiki / `173` mooc nodes) vs `600`-event TGN concurrency slice (`224` wiki nodes).
- **Original checksums intact:** `12/12 OK`. **Submission readiness: `PASS`.**

---

## Phase 7 (Final Polish, Manuscript & Submission Package — Verdict: `SUBMIT`)

Full standalone report (9 sections, reviewer audit `D1`–`D10`, final claims ledger `CL-01`–`CL-28`, do-not-claim list) saved to [`run/agy_out/phase7/phase7_report.md`](../run/agy_out/phase7/phase7_report.md). Key results:
- **Phase 6 verification & real harness catch:** `original_sha256.txt` **`12/12 OK`**; Phase 4 snapshot `10/12 OK` & Phase 5 snapshot `9/11 OK` (only expected edits: `docs/agy_review.md`, `src/erasure/concurrency.py`). Phase 6's `extended_soak_5000`, `adversarial_c2_neighbor_only`, `repair_policy_cross`, and `retries_per_pred` reproduced cleanly twice (`phase6_repro_{1,2}.json`). Repeating `run_expanded_multiconn` `7` times caught a **real test-harness bug** (`3/7` failures): it mixed historical `already-committed-same-id` receipt epochs (`1`) into live `predict()` `view_epoch` lists (`2`). Separating them (`tests/test_agy_phase7.py`, `mc8x50_fixed_10x.json`) passes **`10/10`** with all 8 connections strictly monotonic on live epochs and all 7 replays matching the exact original commit epoch.
- **Polish B1 (read-only NumPy warning):** Added `_to_writable_f32_tensor()` in [`src/erasure/tgn.py`](../src/erasure/tgn.py) so only `write=False` arrays copy to a throwaway buffer before `torch.from_numpy`, preserving source immutability (`b1_readonly_fix.json`). Warnings `1 → 0`, latency `0.0500 → 0.0497 ms/call`, score delta **`0.0`**.
- **Polish B2 (10-trial warmed burst study):** [`experiments/agy_phase7_multitrial.py`](../experiments/agy_phase7_multitrial.py) (`multitrial_burst.json`, `4` spawned workers, real PyTorch TGN, `n=1,000`/trial, warmed + counterbalanced): `retries_per_pred` invariant (`0.50` vs `1.00`, `500/500` avoided, `0` stale); `per_read` median **`37,062 [34,408, 37,933]`** vs `global_gen_batched` **`26,583 [18,538, 28,614] pred/s`** (non-overlapping CIs; paired diff `+9,316 [+7,436, +17,580]`; ratio **`1.32× [1.27×, 2.12×]`**, `10/10` trials `per_read > batched`). **Decision:** retry counts remain primary evidence; warmed ratio quoted as secondary with macOS `spawn` caveat.
- **Polish B3 (anonymization):** Replaced 6 local absolute paths (`docs/agy_review.md`, `docs/report.md`, `docs/demo_script.md`) with relative links (`anonymization_checklist.md`). Zero matches across all submission-facing text files.
- **Manuscript & package:** [`docs/manuscript.md`](manuscript.md) (`4,873` words, `224`-word abstract, all required sections, `CL-01`–`CL-28` tagged 1:1), [`README_SUBMISSION.md`](../README_SUBMISSION.md), [`ARTIFACT_APPENDIX.md`](../ARTIFACT_APPENDIX.md). Clean-directory reproduction check passed: `original_sha256.txt` **`12/12 OK`**, **`62 passed in 75.66s`** (`34` original + `28` AGY), **`CLEAN_ANON_ZERO_MATCHES`**.
- **Final verdict: `SUBMIT`** (`10/10` criteria `PASS`). No multi-host, continuous training, distributed writer, or further milestone started.

---

## Phase 8 (Response to External Review — Verdict: `SUBMIT`)

Full report saved to [`run/agy_out/phase8/phase8_report.md`](../run/agy_out/phase8/phase8_report.md); point-by-point response saved to [`run/agy_out/phase8/response_to_reviewer.md`](../run/agy_out/phase8/response_to_reviewer.md). Key verified actions:
- **Verified every external reviewer finding cold:** `W1`–`W8c` `CONFIRMED`; `W8d` (`b1_readonly_fix`, zero local paths, `10`-trial burst) `REFUTED` as defects (already clean).
- **Substantive fixes executed:**
  1. **Study B standalone-oracle verification** ([`study_b_standalone_oracle.json`](../run/agy_out/phase8/study_b_standalone_oracle.json)): all `3,000/3,000` archived rows (`100` Wiki + `100` MOOC targets) match independent replay with **`max_ap_diff=0.0`** + `36/36` live bitwise checks (`mem=0, ts=0, nbr=0`). Upgraded `CL-01` & `CL-06`–`CL-09` to `REPRODUCED`; Study A (`CL-05`) remains explicitly tagged `AUTHOR-REPORTED`.
  2. **MOOC reversal explained** ([`phase8_substantive.json`](../run/agy_out/phase8/phase8_substantive.json)): median affected-node fraction drops **`50.0%` (`600/120`) → `24.0%` (`1200/120`) → `37.7%` (`1200/240`, `3.0×` updates)**; retracted *"`H` alone"* claim. Semantic identity confirmed on rerun (`MOOC exact match: True`).
  3. **`global_gen_batched` at `1/2/4/8/16`w + real-TGN coordinator breakdown + breakeven curve:** `16`w `per_read 34,400` vs `ggb 14,415` (`2.39×`) vs `gg 9,872` (`3.48×`), with `wShare = 0.92` (`4`w), `0.77` (`8`w), `0.40/0.26` (`16`w). Breakeven sweep (`4`w, `5` warmed trials): `1.95×` (`0%`), `1.55×` (`25%`), `1.28×` (`50%`), `1.04×` (`75%`, overlap), `0.99×` (`100%`, overlap).
  4. **Archive overwrite fix & cryptographic restoration:** Added `experiments/_safe_out.py` across 12 `experiments/agy_*.py` scripts (default `run/agy_out/reruns/`, refuses protected overwrites); preserved reviewer's `6/10` rerun at `run/agy_out/phase8/c1_async_commit_reviewer_rerun.json`; restored `run/agy_out/phase3/c1_async_commit.json` to exact snapshot SHA-256 (`7/9`, `OK`); added [`tests/test_agy_phase8.py`](../tests/test_agy_phase8.py) (`3 passed`).
- **Standalone manuscript rewrite:** [`docs/manuscript.md`](manuscript.md) (`ZERO_JARGON_OK`, `12` References + [`docs/refs.bib`](refs.bib), embedded `CL-01`–`CL-31` ledger, `A1–A5`/`D1–D2` renames, `2.4×` un-warmed `all_affected` reported in body & Abstract, `edge_type` removed from validated claims, unsupported `36.0k` & `32 passed in 11.37s` removed).
- **Clean-directory reproduction:** `original_sha256.txt` **`12/12 OK`**, **`65 passed in 72.21s`**, **`ZERO_ARCHIVE_OVERWRITES_OK`**, **`CLEAN_ANON_ZERO_MATCHES`**.
- **Final verdict: `SUBMIT`** (`11/11` criteria `PASS`, scoped to workshop / single-host CPU systems venue).

---

## Phase 9 (Novelty & Generalization Push — Verdict: `SUBMIT (workshop only)`)

Full standalone report saved to [`run/agy_out/phase9/phase9_report.md`](../run/agy_out/phase9/phase9_report.md); point-by-point response to the Graph ML specialist saved to [`run/agy_out/phase9/response_to_reviewer2.md`](../run/agy_out/phase9/response_to_reviewer2.md). Key verified outcomes:
- **Second cold review (Graph ML / TGN specialist, zero Phase 1–8 context):** Soundness `2/4`, **Novelty `2/4`** (matches systems reviewer!), Clarity `3/4`, Confidence `4/5`, **`Weak Reject`** for a Graph ML conference. Surfaced real model/data gaps: 1-hop parameter-free edge-feature aggregator (no multi-head temporal attention over neighbor memories), Wikipedia features truncated `172→8` (`95.3%` discarded), `epochs=1` in concurrency scaling, `2`-pair workload, `94/100` & `96/100` single-event AP insensitivity, `append()` missing `validate_append_event()`, `total_nodes` vs `window_active_nodes` denominator, and un-refereed LateGraph repo.
- **Heterogeneous `edge_type` implemented & validated (`CL-32`):** Enforced natively in [`src/erasure/concurrency.py`](../src/erasure/concurrency.py) `PinnedView._raw_neighbors()`; caught & fixed a real head-advancing absence-cutoff bug in `validate_read_set()`. Verified on synthetic 3-type fixture (`follow`, `mention`, `reply`): cross-type isolation, type-filtered refill, absence invalidation (`["absence"]`), and 4 strata (`0.00 / 0.50 / 1.00 / 1.00`).
- **Third dataset (`CL-35`):** Offline sandbox lacks network access for Reddit/GDELT/Twitter — narrowed honestly to 2 external bipartite datasets (`wikipedia`, `mooc`) with falsifier; disjoint late-slice checks (`part_c_slice_check.json`) confirm persistent low sparsity on later Wikipedia (`1.4%`) vs higher density on later MOOC (`18.4%`, p90 `34.8%`).
- **Falsification sprint `D1`–`D6` (`phase9_het_and_falsify.json`):** GRU ablation `L2=0.6117` vs `0.0` memoryless; direct real Wikipedia `600` GRU bitwise state erasure (`2` nodes changed, `0` post-repair mismatches, `CL-33`); zero hidden caches in `FrozenTGNKernel`; edge-deletion-only; tie order preserved (`["ev-b","ev-a"]→["ev-b"]`); **realistic next-event query taint (`CL-34`): Wikipedia `7.1%–7.5%` (far below `75%`) vs MOOC `70.6%–71.8%` mean (`91%–98%` p90 — above `75%`!)**.
- **Clean-directory reproduction:** `original_sha256.txt` **`12/12 OK`**, **`67 passed in 73.75s`** (`34` original + `33` extension/safety), **`ZERO_ARCHIVE_OVERWRITES_OK`**, **`CLEAN_ANON_ZERO_MATCHES`**.
- **Final verdict: `SUBMIT (workshop only)`** (`9/9` criteria `PASS`; top-venue blockers documented honestly). No milestone beyond Phase 9 started.

---

## Phase 10 (Proper TGN-A Upgrade & Read-Set Soundness Discovery — Verdict: `SUBMIT`, strong workshop / short paper)

Full standalone report saved to [`run/agy_out/phase10/phase10_report.md`](../run/agy_out/phase10/phase10_report.md); updated Graph ML reviewer response saved to [`run/agy_out/phase10/response_to_reviewer2_phase10.md`](../run/agy_out/phase10/response_to_reviewer2_phase10.md). Key verified results:
- **Proper Rossi et al. TGN-A implemented ([`src/erasure/tgn_attn.py`](../src/erasure/tgn_attn.py), `CL-36`):** Full `172`-dim Wikipedia features → learned `Linear(172, 32) + LayerNorm` (zero truncation!), `4`-head `nn.MultiheadAttention` over **actual neighbor memories `M_k`**, `GRUCell(32, 32)`, `43,361` params, `8` epochs + `AdamW(wd=1e-4)` + `dropout=0.1` → **`val_ap = 0.9092`** (vs old 1-hop `0.8643`/`0.8509`; `0/20` deletions leave AP unchanged, `max_ap_gap=0.2037`).
- **Key soundness discovery (`CL-37`):** On natural Wikipedia deletion `wikipedia-0000596`, endpoint-only read-set validation **FALSELY PASSES** and silently emits a stale score (`0.54983133` vs `0.54983425`, `diff=2.92e-6`) because attended neighbor memories changed while endpoint memories (`D=171, E=0`) did not. Extending the read set with **`neighbor_mem_tokens` (`AttnReadSet`)** rejects the stale read (`causes=["neighbor_memory"]`) and restores **I1**.
- **`50`-distinct-pair TGN-A scaling (`CL-38`, `1–16`w, warmed, `n=500`):** `per_read_attn` avoids **`490/500` (`98%`) retries** with **`0` stale leaks**, scaling monotonically to `16`w (`13,814` vs `ggb 7,767 pred/s`, **`1.78×`**; `4`w **`1.83×`**).
- **Storage–latency, crash & atomic node deletion (`CL-39`, `CL-40`):** Both Wikipedia & MOOC (`H=120`) outperform `periodic_replay`; crash-after-`COMMIT` exits `137` with `0` mem/ts mismatches; atomic erasure of **`node 198`** (`7` edges within `H`) + reopen yields **`zero_mem=true` and `0/0/0` bitwise mismatches vs never-saw-node replay** (zero new invariants beyond `I1`–`I10` within `H`).
- **Attention taint inflation (`CL-41`):** Realistic next-event taint stays tiny on Wikipedia `600/120` (`6.7% → 6.9%`, `p90=15.0%`), but **jumps `73.9% → 92.1%` (`p90=100%`) on MOOC `600/120`** — honestly proving optimistic validation loses on hub-heavy traffic under real TGN-A attention.
- **Clean-directory reproduction:** `original_sha256.txt` **`12/12 OK`**, **`69 passed in 75.35s`** (`34` original + `35` extension/safety), **`ZERO_ARCHIVE_OVERWRITES_OK`**, **`CLEAN_ANON_ZERO_MATCHES`**.
- **Final verdict: `SUBMIT` (strong systems/ML workshop or short paper)** (`11/11` criteria `PASS`). No milestone beyond Phase 10 started.

---

## Phase 11 Remediation & Post-Phase-11 Cycles (`N+1`–`N+10`) Summary

*(Added during the next-phase repository audit to bring `docs/agy_review.md` into sync with `HEAD` `49e8054`.)*

- **Phase 11 (`run/agy_out/phase11_remediation/`, `29/29` SHA-256 verified):**
  - Unified `ErasureService` and `ConcurrentErasureService` onto a single SQLite `WAL` + `synchronous=FULL` schema (persisted `edge_type`, payload-free `tombstones`, full `service_state` config persistence, hard `budget_b` across all mutations).
  - Fixed `dense_journal` fallback tainted-suffix retention (`prune_journal_from(earliest_pos)` on any fallback) and no-op receipt spam budget exhaustion (`CL-42`).
  - Controlled `8,000`-event bipartite TGN vs TGN-A ablation (`CL-36`) confirming non-uniform per-head attention (Wiki `[0.645, 0.962, 0.500, 0.937]`; MOOC `[0.737, 0.645, 0.538, 0.847]`), revealing endpoint-only stale leaks (`11/2,507` Wiki, max `7.67e-4`; `455/2,384` = `19.09%` MOOC; `CL-37`) and exact `0`-leak recovery with `AttnReadSet` (`tau=1.0`).
  - Matched `checkpoint_interval=40` `1,200`-event storage–latency benchmarks (`CL-06`–`CL-08`) + isolated `ci=20` density-vs-eviction ablation + sequential 30-delete live-DB stress tests.
  - Real parent-sent `SIGKILL` tests: `CL-04` unified async (`20/20`: `8 old_valid, 12 new_valid, 0 invalid`) and `CL-44` TGN-A (`16/16`: delete `3/5`, append `3/5`, `0` invalid).
  - Unified concurrent TGN-A (`CL-38`, `19,200` preds, `0` stale leaks under GIL threads), full-window stratified TGN-A crossover (`CL-39`), `L=0/1/2` causal taint & `tau` Pareto sweep (`CL-41`, `CL-46`), CSV audit (`CL-43`: Wiki `65,588` + `1` truncated row `65589`; MOOC `411,749`), and `12k` streaming baseline (`CL-45`: exposed `measure_budget()` full-table scan bottleneck `1.62 → 255.09 ms` Wiki, `0.77 → 58.49 ms` MOOC).
- **Cycles `N+1`–`N+10` (`run/agy_out/cycles_n10/cycles_summary.json`, `169 passed in 108.65s` on macOS M4):**
  - `N+1`: Added `include_common_bytes=False` to `SQLiteStore.measure_budget()` for internal hot budget checks (flattening `1,500` synthetic 172-dim appends `0.262 → 0.264 ms`; `2,000` real Wiki `0.432 → 0.621 ms`).
  - `N+2`–`N+9`: `edge_type` metamorphic invariance, forged `AttnReadSet` fail-closed guards & `strict_feature_dim`, tight-budget receipt-flood hardening, journal epoch/timestamp tampering fallback, collision-free bipartite negative sampling in `_split_stream()`, manuscript conclusion sync & `benchmark.py` default `randomize_policy_order=True`, `initialize_store()` negative-input checks, and 100-op cross-engine differential fuzzing.
  - `N+10`: Multi-seed `CL-37` (`seeds=17, 29, 41`, `600`-event slices: MOOC `80/612` = `13.07%` endpoint-only stale vs `0/612` extended) + 50k CSV load check.
  - Deterministic stdin-blocked barrier `SIGKILL` reruns saved in `run/agy_out/reruns/pending_resolved/` (`CL-04` `10/10` + `CL-44` delete `4/4`, append `4/4`, `CL-38` `19,200/19,200` checked).
- **Next-Phase Audit & Enhancement:** See [`docs/next_phase_audit.md`](next_phase_audit.md) and [`docs/next_phase_results.md`](next_phase_results.md) (actual `L=2` multi-hop TGN-A & `MultiHopAttnReadSet`, independent raw-row `verify_budget_accounting()`, hardened `agy_oracle.py`, Windows cross-platform baseline, and post-`N+1` `6k` MOOC streaming benchmark).





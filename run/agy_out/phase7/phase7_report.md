# AGY Phase 7 Final Report — Final Polish, Manuscript & Submission Package

**Stop boundary:** Final polish and submission packaging complete. **No multi-host, distributed writer, continuous training, approximate unlearning, or further milestone started.**  
**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (**`12/12 OK`**).  
**Phase 6 snapshot:** `run/agy_out/phase7/phase6_snapshot.sha256` (`7` files).

---

## 1. Phase 6 Verification

- **Checksums:**
  - `run/agy_out/original_sha256.txt`: **`12/12 OK`**.
  - `run/agy_out/phase5/phase4_snapshot.sha256`: `10/12 OK` — only the 2 expected edits (`docs/agy_review.md` appended in Phases 5–6; `src/erasure/concurrency.py` thread-safety fix in Phase 6).
  - `run/agy_out/phase6/phase5_snapshot.sha256`: `9/11 OK` — same 2 expected edits (`docs/agy_review.md`, `src/erasure/concurrency.py`).
  - All prior JSON/report artifacts in Phases 4, 5, and 6 are byte-identical.
- **Reproducibility diffs (`run/agy_out/phase7/phase6_repro_{1,2}.json` vs `run/agy_out/phase6/phase6_closure.json`):**
  - `extended_soak_5000`: **identical deterministic counts** (`appends=747`, `deletes=331`, `preds=3,922`, `crashes=10`, `stale=0`, `digest_mismatches=0`, `wal_peak=4,173,592 B`, `wal_end=0 B`, `pinned_peak=58,328 B`). Timing jitter within `~1.1 μs` (`p50_early`: `0.0279` vs `0.0268` vs `0.0280 ms`; `p50_late`: `0.0282` vs `0.0274` vs `0.0283 ms`).
  - `adversarial_c2_neighbor_only`: **byte-identical** (`attack_blocked=true`, `rejection_causes=["neighborhood"]`, `memory_unchanged=true`).
  - `repair_policy_cross`: **identical updates & bytes** (`periodic_replay`: `29` updates, `46,026 B`, `2.60–2.83 ms`; `sparse_selective`: `0` updates, `46,026 B`, `0.97–0.98 ms`).
  - `global_gen_batched_and_adversarial_c1`: **`retries_per_pred` 100% invariant** across all 3 runs (`alternating`: `gg=1.00`, `ggb=1.00`, `per_read=0.50`, `500` avoided, `0` stale; `all_affected`: all `1.00`, `0` avoided, `0` stale). First un-warmed `global_gen` call paid `~1,060 ms` lazy worker init (`~908–943 pred/s`), motivating warmup in B2.
  - `tests/test_agy_phase3.py` rerun twice: `5 passed in 3.54s` and `5 passed in 2.42s`.
- **Edit audit (Phase 6 `delete_with_cas` fix):** Confirmed `self._writer_lock` wraps initial `SELECT` queries on the shared `sqlite3.Connection` while replay and crash hooks stay outside. Zero tests weakened.
- **5× stability rerun of `run_expanded_multiconn` (`run/agy_out/phase7/mc8x50_stability_5x.json`) — real test-harness bug caught:**
  - Across the 7 total reruns (`2` repros + `5` stability), `run_expanded_multiconn` returned `passed=true` **`4/7`** times and `passed=false` **`3/7`** times (`repro_1 conn_7`, `stability_3 conn_7`, `stability_4 conn_3`).
  - **Root cause diagnosed:** `(19, 'predict', 2) -> (20, 'already-committed-same-id', 1)`. Production was **correct**: an idempotent retry of `"shared-cross-conn"` must return its **historical commit epoch (`1`)**, not the later active epoch (`2`). The Phase 6 harness mistakenly appended historical receipt `out.epoch` into the live `predict()` `view_epoch` list!
  - **Verification (`run/agy_out/phase7/mc8x50_fixed_10x.json` + `tests/test_agy_phase7.py`):** Separating live `view_epoch` (predictions + newly `committed` deletes) from historical `already-committed-same-id` receipt epochs passes **`10/10`** trials with all 8 connections strictly monotonic on live epochs and all 7 replays returning the exact original commit epoch. Phase 6's preserved file `experiments/agy_phase6_closure.py` was left untouched.

---

## 2. Polish Items (Part B — All 3 DONE)

1. **B1 — Read-only NumPy warning fixed (`src/erasure/tgn.py`, `run/agy_out/phase7/b1_readonly_fix.json`):**
   - Added `_to_writable_f32_tensor(arr)` which copies **only** non-writable (`write=False`) arrays into a throwaway writable buffer before `torch.from_numpy`, leaving caller arrays strictly read-only. Wired into `aggregate_neighbors`, `_fit_feat`, `transition`, `score`, and training feature conversion.
   - Before (`n=300` Wikipedia `score` calls): `nonwritable_warnings=1`, `total_ms=15.00 ms` (`0.0500 ms/call`), `first_score=0.45538902282714844`, `source_still_readonly=true`.
   - After (`n=300`): **`nonwritable_warnings=0`**, `total_ms=14.91 ms` (`0.0497 ms/call`), `first_score=0.45538902282714844` (**`bitwise_score_delta=0.0`**), `source_still_readonly=true`.
   - Guarded permanently by `tests/test_agy_phase7.py::test_no_pytorch_nonwritable_warning_and_source_stays_readonly`.

2. **B2 — 10-trial warmed `global_gen_batched` vs `per_read` burst timing (`experiments/agy_phase7_multitrial.py`, `run/agy_out/phase7/multitrial_burst.json`):**
   - Setup: real frozen PyTorch TGN (`wikipedia`, `600` events, `224` nodes), `4` spawned workers, `n=1,000`/trial, explicit warmup on both views, counterbalanced order (`global→per` / `per→global`), `2,000`-resample bootstrap CIs.
   - | Trial | Order | `global_gen_batched` (pred/s) | `per_read` (pred/s) | Ratio `pr/ggb` |
     |---|---|---:|---:|---:|
     | T01 | ggb→pr | 18,538 | 36,118 | 1.948× |
     | T02 | pr→ggb | 28,752 | 37,323 | 1.298× |
     | T03 | ggb→pr | 29,078 | 38,543 | 1.326× |
     | T04 | pr→ggb | 13,556 | 38,333 | 2.828× |
     | T05 | ggb→pr | 24,501 | 34,408 | 1.404× |
     | T06 | pr→ggb | 26,471 | 32,772 | 1.238× |
     | T07 | ggb→pr | 28,476 | 37,643 | 1.322× |
     | T08 | pr→ggb | 26,694 | 31,473 | 1.179× |
     | T09 | ggb→pr | 28,500 | 36,802 | 1.291× |
     | T10 | pr→ggb | 12,502 | 37,533 | 3.002× |
   - **Summary:** `global_gen_batched` median **`26,583 [18,538, 28,614] pred/s`** vs `per_read` **`37,062 [34,408, 37,933] pred/s`**. **Marginal CIs do NOT overlap.** Paired diff: **`+9,316 [+7,436, +17,580] pred/s`**. Ratio: **`1.32× [1.27×, 2.12×]`** (`10/10` trials `per_read > batched`). `all_stale_zero=true`, `retry_counts_invariant=true` (`0.50` vs `1.00`, `500/500` avoided).
   - **Manuscript decision:** Lead with deterministic retry counts (`0.50` vs `1.00`, `500/500` avoided) as **primary** evidence; quote the `1.32× [1.27×, 2.12×]` warmed ratio only as **secondary** evidence with the macOS `spawn` burst-variance caveat.

3. **B3 — Anonymization (`run/agy_out/phase7/anonymization_checklist.md`):**
   - Replaced 6 local absolute paths (`4` in `docs/agy_review.md`, `1` in `docs/report.md`, `1` in `docs/demo_script.md`) with relative links/text.
   - Zero matches remain across `docs/`, `configs/`, `src/`, `experiments/`, `tests/`, `README.md`, `README_SUBMISSION.md`, `ARTIFACT_APPENDIX.md`, and `run/agy_out/**/*.{md,txt}` (excluding binary `__pycache__/*.pyc`).
   - Post-anonymization clean-directory reproduction check passed (`12/12 OK`, `62 passed in 75.66s`, `CLEAN_ANON_ZERO_MATCHES`).

---

## 3. Manuscript (`docs/manuscript.md`)

- **Location:** `docs/manuscript.md`
- **Length:** `4,873` words (~8–10 pages in standard two-column conference layout); abstract is `224` words (`< 250`).
- **Sections (all present, zero deferred):** Title Choice & Justification, Abstract, 1. Introduction, 2. Background & Related Work (all 12 clusters), 3. System Model & Terminology, 4. Baseline (Architecture + Evidence), 5. Concurrent Serving Extension (`I1`–`I10`), 6. Correctness Argument, 7. Implementation, 8. Evaluation (Real TGN Scaling, B2 Multi-Trial, CI Metrics, Repair Cross, Adversarial C1–C5, Soak & Multiconn), 9. Threats to Validity, 10. Conclusion, Appendix.
- **Claim tagging:** Every quantitative claim carries an inline status tag (`REPRODUCED` / `AUTHOR-REPORTED`), artifact path, and 1:1 ledger ID (`CL-01`–`CL-28`).

---

## 4. Reviewer-Style Final Audit (`D1`–`D10`)

- **D1. Novelty ("OCC and snapshot isolation already exist"):** Our contribution is the combination of (i) a temporal-graph scorer read-set taxonomy (ordered neighbors, refill, absence, `k`, cutoff, edge-type metadata), (ii) split commit/install crash-consistent publication ordering with fail-closed recovery under SQLite `WAL` + `synchronous=FULL`, (iii) exact score guarantee verified against standalone replay, and (iv) a budget-matched erasure baseline contrasting with LateGraph, Noria, DBSP, and versioned cache validation.
- **D2. Dataset mismatch (`1,200` vs `600` events):** Explicitly separated as **two distinct experiments**: Study B (`1,200` events, `435` wiki / `173` mooc nodes) benchmarks storage–latency erasure policies; Phase 5–7 real-TGN concurrency (`600` wiki events, `224` nodes) benchmarks concurrent serving and scaling. They are never compared directly as equivalent throughput figures. *Smallest fix for unification if desired later:* rerun real-TGN scaling on the `1,200`-event slice.
- **D3. Confound sweep power (`p95` at `N=100`):** At `H=120`, only `120` eligible positions exist (`N=100` = `83.3%` of finite population). `p50` is strongly powered with non-overlapping 95% CIs (`6.10 [5.77, 6.47]` vs `8.50 [8.39, 8.58]`); `p95` is directional; `p99` is not claimed. *Falsifier:* a rerun at larger `H` (`N=500`) reversing the `H=120` vs `H=240` crossover.
- **D4. `global_gen` collapse at `16`w (`1,693` vs `13,286 pred/s`):** Retry counts are deterministic (`global_gen=1.00`, `global_gen_batched=1.00`, `per_read=0.50` across all `1/2/4/8/16` worker counts). Batching partially rescues `global_gen` (`26,583 pred/s` warmed median at `4`w), confirming `per_read`'s **primary** advantage is retry avoidance (`500/500`), supplemented by `1.32× [1.27×, 2.12×]` warmed median throughput at `4`w.
- **D5. Coordinator ceiling:** At `4` workers on the NumPy surrogate (`prod_profile.json`), coordinator IPC (`posix.read` `8 ms` / `33%`, `_pickle.loads` `3 ms`, `posix.write` `2 ms`) dominates while token validation itself costs only `~0.0005 ms/req`. On the real PyTorch TGN, throughput peaks at `4` workers (`28,724 pred/s`) and declines at `8`–`16` workers due to coordinator IPC/pickling saturation. Retry avoidance is algorithmic; wall-clock throughput past `4` workers is coordinator-bound.
- **D6. `all_affected` narrowing:** Retry avoidance by stratum: `unrelated` `40/40` (`100%`), `alternating` `500/500` (`50%`), `affected` `0` (`0%`), `all_affected` `0` (`0%`). Claim is explicitly workload-dependent. *Falsifier:* a realistic workload with ~0% unaffected concurrent queries removes `per_read`'s advantage.
- **D7. Determinism scope:** Bitwise `0.0` equality is verified **only** on `torch==2.12.0`, Apple M4, single-thread CPU, `use_deterministic_algorithms(True)`. Cross-platform/Linux/BLAS/GPU determinism is untested and explicitly out of scope.
- **D8. Oracle common-mode risk (C2):** **C2 was genuinely accepted**, not patched retroactively. Original Study A/B outputs (`CL-01`, `CL-05`–`CL-09`) depend on the shared-helper legacy oracle (`src/erasure/replay.py`) and are tagged `AUTHOR-REPORTED`. All AGY evidence (`CL-04`, `CL-13`–`CL-26`) uses standalone independent oracles (`agy_oracle.py` with zero `erasure.*` imports, or `_independent_tgn_replay`). *Falsifier:* rerunning Study A/B with a standalone oracle and observing any mismatch.
- **D9. Crash model scope:** Single-host, single-writer SQLite `WAL` + `synchronous=FULL` process-crash only. Multi-host, disk-page erasure, whole-store rollback, and backup rollback are out of scope and listed in the Do-Not-Claim list.
- **D10. Polish items:** **B1 DONE** (`run/agy_out/phase7/b1_readonly_fix.json`), **B2 DONE** (`run/agy_out/phase7/multitrial_burst.json`), **B3 DONE** (`run/agy_out/phase7/anonymization_checklist.md`).

---

## 5. Submission Package

- **Files created/verified:** `docs/manuscript.md`, `docs/agy_review.md` (Phases 1–7), `README_SUBMISSION.md`, `ARTIFACT_APPENDIX.md`, `run/agy_out/phase7/*`, `run/archive_original/*`, `src/erasure/*`, `experiments/*`, `tests/*`.
- **Clean-directory reproduction check:** Copied full package into a fresh temp directory:
  - `shasum -a 256 -c run/agy_out/original_sha256.txt`: **`12/12 OK`**
  - `PYTHONPATH=src:. python3 -m pytest tests/ -q`: **`62 passed in 75.66s`** (`34` original: `32` unit + `2` crash-matrix; `28` AGY: `11 + 7 + 5 + 3 + 2`)
  - Anonymization grep: **`CLEAN_ANON_ZERO_MATCHES`**
- **Note:** `README_SUBMISSION.md` and `ARTIFACT_APPENDIX.md` updated to report the exact `34` original (`32` unit + `2` crash-matrix) + `28` AGY = `62` test breakdown.

---

## 6. Final Claims Ledger (`CL-01`–`CL-28`) & Do-Not-Claim List

| ID | Claim | Status | Artifact | Reproduce Command | Expected Value | Falsifier |
|---|---|---|---|---|---|---|
| `CL-01` | Study B zero mismatches & zero budget violations (`3,000` rows) | `AUTHOR-REPORTED` | `run/archive_original/submission_results.jsonl` | `experiments.benchmark --config configs/wikipedia_1200.toml` *(legacy oracle, C2)* | `0` mismatches, `0` violations, `max_score_diff=0.0` | Standalone-oracle rerun finds any mismatch |
| `CL-02` | Toy resurrection (`unsafe_live`) vs crash-after-`COMMIT` recovery | `REPRODUCED` | `run/archive_original/submission_demo.json` | `docs/demo_script.md` | `unsafe_live` `4/6` mismatch; `sparse_selective` `0/6`, `0.0` | Post-crash retry diverges from oracle |
| `CL-03` | Instrumented crash matrix across 5 durable policies | `REPRODUCED` | `run/archive_original/crash_matrix.json` | `experiments.crash_matrix` | `60/60` passed | Any crash point yields invalid state |
| `CL-04` | True async `SIGKILL` straddling `COMMIT` (C1 patch) | `REPRODUCED` | `run/agy_out/phase3/c1_async_commit.json` | `experiments.agy_c1_async_commit` | `16` trials: `7 old_valid`, `9 new_valid`, `0 invalid` | Any `invalid` outcome or missing receipt |
| `CL-05` | Study A `600`-event slice zero mismatches (`3,000` rows) | `AUTHOR-REPORTED` | `run/archive_original/final_heldout.jsonl` | `configs/wikipedia_heldout.toml` *(legacy oracle, C2)* | `0` mismatches | Standalone-oracle rerun finds mismatch |
| `CL-06` | Wiki medium (`B=84,100 B`): `sv` `4.18×` p95 speedup vs replay | `AUTHOR-REPORTED` | `run/archive_original/submission_results.jsonl` | `configs/wikipedia_1200.toml` *(legacy oracle, C2)* | `sv` `2.68/4.03` vs `replay` `16.45/16.85 ms` | Standalone rerun reverses speedup |
| `CL-07` | Wiki generous (`B=201,840 B`): `49.2%` paired / `48.8%` ratio saving | `AUTHOR-REPORTED` | `run/archive_original/submission_results.jsonl` | `configs/wikipedia_1200.toml` *(legacy oracle, C2)* | `82,652 B` vs `161,295 B` (`49.2% [47.9, 50.5]`) | Deduplicated accounting erases saving |
| `CL-08` | MOOC medium (`B=34,300 B`, `H=240`): replay wins p50 & p95 | `AUTHOR-REPORTED` | `run/archive_original/submission_results.jsonl` | `configs/mooc_1200.toml` *(legacy oracle, C2)* | `replay` `15.84/16.11` vs `ss` `17.48/18.15 ms` | Selective beats replay on dense `H=240` |
| `CL-09` | MOOC `sv` value eviction paired reconstruction delta | `AUTHOR-REPORTED` | `run/archive_original/submission_results.jsonl` | `configs/mooc_1200.toml` *(legacy oracle, C2)* | `ss-sv = +1.305 ms [0.535, 2.158]` | Delta CI crosses `0` |
| `CL-10` | Recovery state-restore latency | `REPRODUCED` | `run/archive_original/submission_recovery_timers.json` | `experiments.measure_recovery` | `0.17–0.30 ms` (med/gen), `15.14–15.56 ms` (tight) | Restore exceeds budget-free replay |
| `CL-11` | Fresh-process time to first pred dominated by import | `REPRODUCED` | `run/agy_out/phase2/scaled_study.json` | `experiments.agy_phase2_scaled` | `662.76 ms` med (`import=524.45`, `inner=0.21`) | Recovery dominates fresh startup |
| `CL-12` | Confound sweep: `H` (`120→240`), not length, flips MOOC | `REPRODUCED` | `run/agy_out/phase3/confound_scaled/confound_scaled.json` | `experiments.agy_confound_p3` | `H=120`: `sv 6.10 < replay 8.50`; `H=240`: `replay 16.32 < sv 17.84` | `N=500` larger-window rerun reverses sign |
| `CL-13` | Fixed-head model check (`I1`, `I3`, `I8`) | `REPRODUCED` | `run/agy_out/model_check.json` | `experiments.agy_model_check` | `per_read` `1,354` states `0` viol; bugs `72/40/82` | Any violation under `per_read` |
| `CL-14` | Fixed-head crash recovery model check | `REPRODUCED` | `run/agy_out/phase2/model_check_p2.json` | `experiments.agy_model_check_p2` | `90` states, `0` violations (`e0=3, e1=35`) | Post-crash `I1–I10` violation |
| `CL-15` | Full append+delete CAS model check | `REPRODUCED` | `run/agy_out/phase3/model_check_p3.json` | `experiments.agy_model_check_p3` | No-CAS `467` viol; CAS `5,363` states `0` viol | Lost append under CAS |
| `CL-16` | Continuous-ingestion crash-recovery model check | `REPRODUCED` | `run/agy_out/phase4/model_check_p4.json` | `experiments.agy_model_check_p4` | No-CAS `345` viol; CAS `2,301` states, `974` recov, `0` viol | Lost append after crash under CAS |
| `CL-17` | `9,000` cumulative stratified fuzz cases | `REPRODUCED` | `tests/test_agy_{concurrency,phase2,phase3,phase4}.py` | `pytest tests/test_agy_*.py -q` | `0` canonical SHA-256 digest mismatches | Any digest mismatch or leak |
| `CL-18` | Real TGN bitwise cross-process determinism (`1/2/4/8/16`w) | `REPRODUCED` | `run/agy_out/phase5/real_tgn_scaling.json` | `experiments.agy_phase5_real_tgn` | `{1,2,4,8,16}: 0.0` (Apple M4, `torch==2.12.0`) | Non-zero diff on same CPU config |
| `CL-19` | Real TGN scaling knee at `4`w (`500/500` avoided, `0` stale) | `REPRODUCED` | `run/agy_out/phase5/real_tgn_scaling.json` | `experiments.agy_phase5_real_tgn` | `per_read 28,724 pred/s` (`2.08× gg`, `1.77× ser`), `0` stale | Stale publication or >`0.50` retries |
| `CL-20` | Continuous-ingestion metrics (append-only, catch-up, WAL, BP) | `REPRODUCED` | `run/agy_out/phase4/ci_metrics.json` | `experiments.agy_phase4_ci` | `0` retries; `high(8)` `1` restart; `WAL=0`; `BP=1.0` | Append-only retry or containment fail |
| `CL-21` | `10`-trial warmed `global_gen_batched` vs `per_read` (B2) | `REPRODUCED` | `run/agy_out/phase7/multitrial_burst.json` | `experiments.agy_phase7_multitrial` | `0.50` vs `1.00`; `37,062` vs `26,583 pred/s`; `1.32× [1.27, 2.12]` | Overlapping CIs or retry variance |
| `CL-22` | Extended `5,000`-op durability soak (zero drift) | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `experiments.agy_phase6_closure` | `stale=0, mismatches=0, WAL=0 B, p50 0.0279→0.0282 ms` | Drift or mismatch over `5,000` ops |
| `CL-23` | Fixed `8×50` live-epoch monotonicity + exact receipt epoch (`10/10`) | `REPRODUCED` | `run/agy_out/phase7/mc8x50_fixed_10x.json` | `pytest tests/test_agy_phase7.py -q` | `10/10` live monotonic; `7/7` replays match commit epoch | Live epoch regression on any conn |
| `CL-24` | Repair-policy cross on real Wikipedia `600` | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `experiments.agy_phase6_closure` | `sparse 0.97 ms (0 upd)` vs `replay 2.71 ms (29 upd)` | Equal/higher updates for sparse |
| `CL-25` | Adversarial `C1` (`all_affected` narrowed) & `C2` (nbr blocked) | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `experiments.agy_phase6_closure` | `C1: 0 avoided`; `C2: ["neighborhood"]` | `C2` passes stale nbr token |
| `CL-26` | B1 zero PyTorch non-writable warnings, `0.0` score delta | `REPRODUCED` | `run/agy_out/phase7/b1_readonly_fix.json` | `pytest tests/test_agy_phase7.py -q` | `0` warnings, `delta=0.0`, `writeable=False` | Warning emitted or source mutated |
| `CL-27` | Clean-directory package reproduction & anonymization | `REPRODUCED` | `README_SUBMISSION.md`, `ARTIFACT_APPENDIX.md` | Clean temp copy + `pytest tests/ -q` | `12/12 OK`, `62 passed`, `CLEAN_ANON_ZERO_MATCHES` | Any test failure or local path |
| `CL-28` | Zero regression with extension flag off (`32` unit tests) | `REPRODUCED` | `run/agy_out/phase5/soak_and_multiconn.json` | `experiments.agy_phase5_soak_and_multiconn` | `32 passed in 11.37s` (`34` incl. crash-matrix) | Any original test fails |

**Do-not-claim list:** Physical disk/flash erasure; legal/GDPR compliance; training-weight erasure; whole-store rollback; raw disk-page erasure; multi-host safety; distributed writer; continuous training; approximate unlearning; previously emitted prediction retraction; network delivery order across connections; universal threshold from two slices; cross-platform determinism; parallel speedup beyond measured worker range (`1–16`); any wall-clock ratio without non-overlapping CIs across trials.

---

## 7. Threats to Validity

Workload dependence (`all_affected` eliminates retry savings); dataset slice mismatch (`1,200` vs `600` events); single-host single-writer scope; macOS `spawn` burst variance; single-platform determinism (`torch==2.12.0`, Apple M4, 1-thread CPU); legacy shared-helper oracle common-mode risk (C2 accepted, Study A/B marked `AUTHOR-REPORTED`); coordinator IPC/GIL ceiling past `4` workers; `p95` power at `N=100` in confound sweep (`p99` unclaimed); burst-timing generality across non-50/50 unaffected fractions.

---

## 8. Final `SUBMIT` / `NO-SUBMIT` Call

| Criterion | Status |
|---|---|
| 3 polish items closed (B1 warning, B2 10-trial decision, B3 anonymization) | **PASS** |
| Phase 6 verified; no tests weakened (and real `mc8x50` harness bug caught & fixed) | **PASS** |
| Manuscript draft (`docs/manuscript.md`) exists with all sections | **PASS** |
| Every quantitative claim tagged and mapped 1:1 to claims ledger (`CL-01`–`CL-28`) | **PASS** |
| Reviewer-style audit (`D1`–`D10`): every objection has response or stated gap | **PASS** |
| Package complete; clean-dir reproduction (`62 passed`) & anonymization verified | **PASS** |
| Claims ledger and do-not-claim list complete | **PASS** |
| Threats to validity cover every unresolved objection | **PASS** |
| No `AUTHOR-REPORTED` claim presented as `REPRODUCED` | **PASS** |
| No out-of-scope claim presented as in-scope | **PASS** |

### **FINAL VERDICT: `SUBMIT`**

---

## 9. Ordered Next Steps (Post-Submission / Camera-Ready Optional)

1. *(Optional, Authors — Narayanan & Divyansh)* Rehearse the 5-minute faculty demo using `docs/demo_script.md` with fresh DB paths (`run/tmp_demo_*.sqlite`). Exit: clean dry run <5 min.
2. *(Optional, Camera-Ready)* Rerun Study A/B (`CL-01`, `CL-05`–`CL-09`) with standalone `agy_oracle.py` to upgrade those 5 `AUTHOR-REPORTED` entries to `REPRODUCED` and remove the C2 caveat. Exit: zero mismatches vs legacy JSONLs.
3. *(Optional, Double-Blind Venue)* Replace author names in `docs/manuscript.md` and `README_SUBMISSION.md` with `Anonymous Authors`. Exit: grep returns zero personal names.

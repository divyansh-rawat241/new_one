# AGY Phase 8 Final Report — Response to External Review

**Stop boundary:** Response-to-review pass complete. **No multi-host, distributed writer, continuous training, approximate unlearning, or further milestone started.**  
**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (**`12/12 OK`**).  
**Phase 7 snapshot:** `run/agy_out/phase8/phase7_snapshot.sha256` (`14` files).  
**Archive restoration:** `run/agy_out/phase3/c1_async_commit.json` cryptographically restored to exact canonical SHA-256 (`a78f5489...`, `7 old_valid / 9 new_valid`); reviewer's `6/10` rerun preserved at `run/agy_out/phase8/c1_async_commit_reviewer_rerun.json`.

---

## 1. Reviewer Findings Verified (Part A)

| Finding | Verdict | Evidence / Artifact |
|---|---|---|
| `all_affected` `per_read` `9,782` vs `ggb` `23,554 pred/s` (`2.4×` slower) omitted from Sec. 8.4 | **CONFIRMED** | `run/agy_out/phase6/phase6_closure.json` |
| `"Run 1: per_read 36.0k vs batched 25.0k"` absent from cited artifacts | **CONFIRMED** | Absent from `phase6_closure.json` & `multitrial_burst.json` |
| `"32 passed in 11.37s"` absent from `soak_and_multiconn.json` | **CONFIRMED** | `run/agy_out/phase5/soak_and_multiconn.json` |
| `global_gen_batched` missing at `8` and `16` workers | **CONFIRMED** | `phase5/real_tgn_scaling.json`, `phase7/multitrial_burst.json` |
| Coordinator only profiled on NumPy surrogate, not real TGN at `4/8/16`w | **CONFIRMED** | `phase5/prod_profile.json` |
| No References section / BibTeX | **CONFIRMED** | Pre-Phase-8 `docs/manuscript.md` |
| `"Title Choice and Justification"` section in paper body | **CONFIRMED** | Pre-Phase-8 `docs/manuscript.md` |
| `C1`/`C2` label collision (defects vs attacks) | **CONFIRMED** | Pre-Phase-8 `docs/manuscript.md` |
| `CL-01`–`CL-28` pointed out to external repo files | **CONFIRMED** | Pre-Phase-8 `docs/manuscript.md` Appendix B |
| Internal jargon (`Phase 5/6/7`, `B1/B2`, `Option 1`, `accepted defect`) | **CONFIRMED** | Pre-Phase-8 `docs/manuscript.md` |
| `edge_type` unused default `"all"` in `concurrency.py` | **CONFIRMED** | `src/erasure/concurrency.py:67` |
| `agy_c1_async_commit` & `agy_model_check_p4` silently overwrote `phase3/` & `phase4/` JSON | **CONFIRMED** | `phase3_snapshot.sha256` (`c1_async_commit.json: FAILED`, `6/10` vs `7/9`); `model_check_p4.json` bytes matched |
| MOOC `len600_H120` (`9.57 vs 11.11`) vs `len1200_H120` (`6.10 vs 8.50`) reversal | **CONFIRMED** | `phase3/confound_scaled/confound_scaled.json` |
| Study A/B used shared-helper oracle; Abstract lacked tag | **CONFIRMED** | Pre-Phase-8 `docs/manuscript.md` Abstract & `submission_results.jsonl` |
| Polish checks (PyTorch warnings, absolute paths, multi-trial timing) | **REFUTED as defect (clean)** | `b1_readonly_fix.json`, `multitrial_burst.json`, zero local paths |

---

## 2. Triage Decisions (Part B)

| Finding | Decision | Smallest Action | Exit Criterion |
|---|---|---|---|
| Study A/B legacy shared-helper oracle | `FIX_IN_ARTIFACT` + `NARROW_CLAIM` | Run standalone oracle on Study B (`3,000` rows + `36` bitwise checks); keep Study A `AUTHOR-REPORTED` | `0` AP / state mismatches |
| Dataset mismatch (`1,200` vs `600`, no MOOC concurrency) | `NARROW_CLAIM` + `DOCUMENT_AS_LIMITATION` | State explicitly in Abstract, Sec. 8.1, Sec. 8.3, Sec. 9 | Zero implied comparability |
| `all_affected` `2.4×` slowdown omitted | `FIX_IN_MANUSCRIPT` + `FIX_IN_ARTIFACT` | Report `9,782 vs 23,554` in body + add `0%–100%` breakeven sweep | Present in Abstract & Table 3 |
| `global_gen_batched` missing at `8/16`w | `FIX_IN_ARTIFACT` | Run warmed `gg`/`ggb`/`per_read`/`unsafe` at `1/2/4/8/16`w | Table 2 published (`CL-29`) |
| Coordinator ceiling not profiled on real TGN | `FIX_IN_ARTIFACT` | Measure `worker_compute_share` & `coord_validate_ms` at `1–16`w | Reported in Table 2 (`CL-29`) |
| MOOC `len600/1200` reversal | `FIX_IN_ARTIFACT` + `NARROW_CLAIM` | Compute causal-cone affected fraction; retract *"`H` alone"* | Explained with exact metrics (`CL-31`) |
| Novelty / `edge_type` | `NARROW_CLAIM` | Lead with crash-durability + crossover; drop `edge_type` | Zero overclaiming |
| References, jargon, `"Title Choice"`, `C1/C2` collision, external ledger, unsupported `36.0k` & `32 passed` | `FIX_IN_MANUSCRIPT` | Full rewrite + `docs/refs.bib` + embedded `CL-01`–`CL-31` + `A1–A5`/`D1–D2` | `ZERO_JARGON_OK`, `31/31` embedded |
| Archive overwrite hazard | `FIX_IN_ARTIFACT` | `experiments/_safe_out.py` + patch 12 scripts + `tests/test_agy_phase8.py` + restore `c1_async_commit.json` | `ZERO_ARCHIVE_OVERWRITES_OK` |
| Single-host / Apple M4 / portability limits | `DOCUMENT_AS_LIMITATION` | Surface prominently in Abstract, Intro, Sec. 9 | Explicit in all 3 sections |

---

## 3. Substantive Fixes Executed (Part C)

1. **Study B standalone-oracle verification (`experiments/agy_phase8_verify_study_b.py` → `run/agy_out/phase8/study_b_standalone_oracle.json`, `34s`):**
   - Wikipedia `1,200` (`100` targets, `1,500` rows): `ap_mismatches_gt_1e12=0`, **`max_ap_diff_counterfactual=0.0`**, **`max_ap_diff_undeleted=0.0`**, `18/18` live bitwise checks (`mem=0, ts=0, nbr=0`).
   - MOOC `1,200` (`100` targets, `1,500` rows): `ap_mismatches_gt_1e12=0`, **`max_ap_diff_counterfactual=0.0`**, **`max_ap_diff_undeleted=0.0`**, `18/18` live bitwise checks (`mem=0, ts=0, nbr=0`).
   - Upgrades **`CL-01` and `CL-06`–`CL-09` from `AUTHOR-REPORTED` to `REPRODUCED`**. Study A (`final_heldout.jsonl`, `CL-05`) remains explicitly tagged `AUTHOR-REPORTED`.
2. **MOOC reversal structural analysis (`run/agy_out/phase8/phase8_substantive.json`, `CL-31`):**
   - `mooc_len600_H120`: `41` active nodes, mean deg `5.85`, **median affected-node frac `50.0%`**, median causal updates `36.5` → `periodic_replay` wins.
   - `mooc_len1200_H120`: `52` active nodes, mean deg `4.62`, **median affected-node frac `24.0%`**, median causal updates `24.0` → `sparse_selective_value` wins.
   - `mooc_len1200_H240`: `77` active nodes, mean deg `6.23`, **median affected-node frac `37.7%` (p90 `72.5%`)**, median causal updates `72.5` (`3.0×`) → `periodic_replay` wins.
   - *Rerun semantic identity:* **`MOOC exact match: True`**.
3. **Warmed `global_gen_batched` at `1/2/4/8/16`w + real-TGN coordinator breakdown (`run/agy_out/phase8/phase8_substantive.json`, `CL-29`):**
   - `w=4`: `gg=13,397`, `ggb=28,327`, `per_read=36,880` (`1.30×` batched, `wShare=0.92` — worker-compute-bound).
   - `w=8`: `gg=13,748`, `ggb=33,045`, `per_read=42,382` (`1.28×` batched, `wShare=0.77` — mostly worker-compute-bound).
   - `w=16`: `gg=9,872`, **`ggb=14,415`**, **`per_read=34,400`** (`2.39×` batched / `3.48×` unbatched, `wShare=0.40/0.26` — coordinator/IPC-bound past `8`w!).
   - *Rerun verification:* retries & stale counts matched exactly; `16`w rerun confirmed `pr 21,568 > ggb 12,508 > gg 9,243` (`wShare=0.39/0.29/0.21`).
4. **Affected-fraction breakeven curve (`4`w, `5` warmed trials, `CL-30`):** `0.00`: `1.95×`; `0.25`: `1.55×`; `0.50`: `1.28×`; `0.75`: `1.04×` *(CIs overlap)*; `1.00`: `0.99×` *(CIs overlap)* → breakeven **`~75%–85%`**.
5. **1,200-event real-TGN concurrency (C5 optional):** Deferred honestly and disclosed in Abstract, Sec. 8.1, and Sec. 9 (#2).
6. **Archive overwrite protection (C6):** Created `experiments/_safe_out.py`, patched all 12 `experiments/agy_*.py` scripts to default to `run/agy_out/reruns/` and refuse overwriting files inside `archive_original`/`phase{2..7}`, restored `phase3/c1_async_commit.json` (exact SHA-256 `OK`), and added `tests/test_agy_phase8.py` (`3 passed in 0.06s`).

---

## 4. Manuscript Changes (Part D)

- Rewrote `docs/manuscript.md` as a standalone paper (`ZERO_JARGON_OK`, `31` embedded ledger entries `CL-01`–`CL-31`, `12` References + `docs/refs.bib`, `A1`–`A5` & `D1`–`D2` renames, zero unsupported numbers, `edge_type` removed from validated claims).
- Full before/after summaries for Abstract, Section 8.4, and References are recorded in `run/agy_out/phase8/response_to_reviewer.md`.

---

## 5. Clean-Directory Reproduction Result (Part E2)

Fresh temp copy verified:
- `shasum -a 256 -c run/agy_out/original_sha256.txt`: **`12/12 OK`**
- `PYTHONPATH=src:. python3 -m pytest tests/ -q`: **`65 passed in 72.21s`** (`34` original + `31` extension/safety)
- Running `agy_c1_async_commit` & `agy_model_check_p4` with no args: **`ZERO_ARCHIVE_OVERWRITES_OK`** (`phase3/` & `phase4/` SHA-256 unchanged!)
- Anonymization grep: **`CLEAN_ANON_ZERO_MATCHES`**
- `phase3_snapshot.sha256`: `c1_async_commit.json: OK` and all other Phase 3 JSON/report files `OK` (only expected `.py`/`.md` edits).

---

## 6. `response_to_reviewer.md` Summary

Saved to `run/agy_out/phase8/response_to_reviewer.md` with cover paragraph, point-by-point table covering every finding `W1`–`W8d`, exact before/after Abstract and Sec. 8.4 descriptions, References summary, and deferred items with smallest next steps & falsifiers.

---

## 7. Updated Claims Ledger, Do-Not-Claim List & Threats to Validity

- **Claims ledger:** `CL-01`–`CL-31` embedded directly inside `docs/manuscript.md` Appendix A (`30` `REPRODUCED`, `1` `AUTHOR-REPORTED`: `CL-05` Study A `600`-event slice).
- **Do-not-claim list (unchanged + reinforced):** No physical erasure, legal compliance, training-weight erasure, whole-store rollback, raw disk-page erasure, multi-host safety, distributed writer, continuous training, approximate unlearning, prediction retraction, cross-connection network ordering, universal threshold, cross-platform determinism, new concurrency primitive, or `edge_type` read-set validation.
- **Threats to validity:** Updated in `docs/manuscript.md` Sec. 9 (workload dependence / `75%` breakeven + `2.4×` un-warmed loss, `1,200` vs `600` slice mismatch, single-host SQLite scope, Apple M4 determinism scope, coordinator ceiling past `8`w, MOOC density interaction, Study A `AUTHOR-REPORTED`, `p95` power at `N=100`, macOS `spawn` jitter).

---

## 8. Final `SUBMIT` / `NO-SUBMIT` Call (Part F)

| Criterion | Status |
|---|---|
| Reviewer findings verified against artifacts (`CONFIRMED`/`REFUTED`/`PARTIAL`) | **PASS** |
| All `CONFIRMED` mechanical findings fixed (jargon, References, `C1/C2`, unsupported numbers, embedded ledger) | **PASS** |
| All `CONFIRMED` substantive findings fixed with artifact or explicitly `NARROW_CLAIM` in Abstract & body | **PASS** |
| `all_affected` `2.4×` slowdown reported in manuscript body (+ Table 3 breakeven) | **PASS** |
| `global_gen_batched` at `16` workers measured (`Table 2`) | **PASS** |
| Study B re-verified against standalone oracle (`REPRODUCED`); Study A tagged `AUTHOR-REPORTED` | **PASS** |
| MOOC reversal explained structurally and oversimplified claim retracted | **PASS** |
| Artifact overwrite hazard fixed & verified (`ZERO_ARCHIVE_OVERWRITES_OK`) | **PASS** |
| Clean-directory reproduction passes with zero overwrites (`65 passed`) | **PASS** |
| Claims ledger (`CL-01`–`CL-31`) and do-not-claim list updated | **PASS** |
| `response_to_reviewer.md` complete | **PASS** |

### **FINAL VERDICT: `SUBMIT`** *(scoped honestly to workshop / CPU-first single-host systems venue)*

---

## 9. Ordered Next Steps (Optional, Outside Phase 8)

1. *(Authors)* Re-read `docs/manuscript.md` once end-to-end and rehearse `docs/demo_script.md` with fresh DB paths before faculty demo. Exit: clean <5 min run.
2. *(Optional camera-ready)* Run `experiments/agy_phase8_substantive.py` on `1,200`-event Wikipedia & MOOC slices to close the dataset-mismatch limitation. Exit: unified slice table added.
3. *(Optional camera-ready)* Run `experiments/agy_phase8_verify_study_b.py` parameterized for `max_events=600` to upgrade `CL-05` (Study A) to `REPRODUCED`. Exit: `0` mismatches.

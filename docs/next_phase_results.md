# Next-Phase Research Results & Final Report

**Project:** *The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget*  
**Output directory:** `run/agy_out/next_phase/` (SHA-256 manifest: `run/agy_out/next_phase/sha256.txt`; text artifacts are LF-normalized so `shasum -a 256 -c` verifies on fresh POSIX/Windows clones)  
**Environment:** Windows 11 (`10.0.26300`), Intel64 x86_64 (`16` logical CPUs), Python `3.14.5`, `numpy==2.4.4`, `torch==2.16.0+cpu` (single-threaded deterministic mode inside training/eval; default `12` threads prior to `configure_deterministic_cpu`), `matplotlib==3.11.2`, `pytest==9.2.0`, stdlib `sqlite3==3.50.4`.

---

## 1. Implementation Summary

All changes are minimal, targeted, backward-compatible extensions over `HEAD` `49e8054`:

| File | Change | Why |
|---|---|---|
| `src/erasure/tgn_multihop.py` *(new)* | True recursive `L=1` & `L=2` `MultiHopTGNModule` / `MultiHopFrozenTGNKernel`, hierarchical `MultiHopAttnReadSet`, `validate_multihop_read_set()` (exact default `max_validated_hop=None`, `attn_tau=1.0`), `train_multihop_tgn()`. | Closes the paper's #1 systems-ML gap (`L=2` was previously a causal-taint estimate only). |
| `src/erasure/concurrency.py` | Added `MultiHopAttnReadSet` dispatch in `_score_view()` (strictly `O(k^L)` frontier fetch, never `O(num_nodes)`) and `_validate_view_read_set()` (exact all-hop default). | Enables end-to-end concurrent `L=2` serving with zero SQL reads. |
| `src/erasure/store.py` | Added `verify_budget_accounting()` recomputing every byte directly from raw SQLite blobs, manifest shard counts, receipt strings, journal blobs, and index row counts. | Independent zero-trust audit catching stale/undercounted `byte_length` metadata. |
| `src/erasure/agy_oracle.py` | Updated `canonical_node_digest()` to signed `<idII` position packing + optional `edge_type` digest (zero `erasure.*` imports preserved). | Supports negative pre-deployment positions and heterogeneous edge-type checks. |
| `src/erasure/tgn_attn.py` | `load_full_feature_dataset()` raises `DatasetUnavailableError` instead of raw `FileNotFoundError`. | Consistent missing-dataset contract across loaders. |
| `src/erasure/_proc.py` *(new)* | Cross-platform ungraceful-termination helpers (`hard_kill_self`, `hard_kill_process`, `is_hard_killed`, `KILL_MECHANISM`): real `SIGKILL` on POSIX, `os._exit(137)` / `TerminateProcess` on Windows. | Makes demo/crash-matrix tests runnable and honest on Windows. |
| `src/erasure/kernels.py` *(new)* | Unified checkpoint loader (`inspect_checkpoint_kind`, `load_kernel`) for `ToyKernel`, `FrozenTGNKernel`, `ProperFrozenTGNKernel`, and `MultiHopFrozenTGNKernel`. | Removes format-specific CLI assumptions and gives actionable errors. |
| `src/erasure/showcase.py`, `src/erasure/dashboard_data.py`, `app.py` *(new)* | Deterministic one-command showcase (`erasure.cli showcase`), pure-Python dashboard backend, and optional Streamlit UI over the real engine in isolated temp workspaces. | Usable demo/artifact path without touching repository databases. |
| `src/erasure/cli.py`, `src/erasure/demo.py` | Added `showcase` and `verify` commands, `--edge-type` on ingest/predict, `storage_health` in status, and `_proc.py`-based demo kill handling. | Exposes integrity audit, edge-type filter, and cross-platform demo through the CLI. |
| `experiments/crash_matrix.py`, `experiments/crash_worker.py`, `experiments/agy_c1_async_commit.py` | Switched to `_proc.py` helpers and replaced POSIX pipe `selectors` with a portable reader thread + queue. | Crash tests run on Windows as well as POSIX. |
| `experiments/agy_phase9_het_and_falsify.py`, `experiments/agy_phase11_gate3_unified.py` | Optional Wikipedia guard (`include_wikipedia`) and graceful `resource` import on Windows. | Allows local tests/checks to run without the absent `wikipedia.csv`. |
| `tests/test_gate2_unified.py`, `tests/test_interleaved_lifecycle.py`, `tests/test_agy_phase7.py`, `tests/test_agy_phase9.py`, `tests/test_gate1_ml.py`, `tests/test_iterative_audit.py` | Replaced hardcoded `"src:."` with `f"src{os.pathsep}."`, skipped optional-Wikipedia paths cleanly, and used `_proc.py` kill checks. | Cross-platform subprocess CLI/crash tests on Windows and POSIX. |
| `tests/conftest.py` *(new)* | Central marker classification (`unit`, `integration`, `slow`, `crash`, `requires_wikipedia`) and automatic skip of missing-Wikipedia tests. | Accurate test selection and clean fresh-clone runs. |
| `tests/test_next_phase.py` *(new)* | `11` tests covering natural unpatched 2-hop leak, end-to-end concurrent `L=2` race, fail-closed `MultiHopAttnReadSet`, all-5-policy raw-row budget verifier + tamper detection, hardened oracle AST/digest checks, missing-dataset error, and query-feature-digest fail-closed behavior. | Direct verification of every modified correctness-critical component. |
| `tests/test_core_fundamentals.py`, `tests/test_milestone_engineering.py`, `tests/test_project_enhancements.py` *(new)* | Regression tests for trigger-maintained `budget_counters`, lazy view lookups, storage health/model-digest binding, unified kernel loader, shard overrides, showcase/dashboard, CLI validation/verify, cross-platform hard-kill contract, and multi-hop `ErasureService`. | Covers the new engineering surface end to end. |
| `experiments/next_phase_eval.py` *(new)* | Self-contained 3-experiment suite + matplotlib figure generation + SHA-256 manifest; Windows RSS helper uses `K32GetProcessMemoryInfo` with a full `HANDLE` type. | Reproducible isolated evaluation under `run/agy_out/next_phase/`. |

---

## 2. Research Contribution

The primary enhancement implements **actual recursive `L=2` temporal graph attention TGN (`MultiHopTGNModule`)** paired with **hierarchical exact read-set validation (`MultiHopAttnReadSet`)** — replacing the earlier causal-taint-only `L=2` estimate. This establishes a **double-bind law for exact optimistic concurrency in multi-hop TGNs**:

1. **On real hub-heavy bipartite traffic (`data/mooc.csv`, 2,000 events, 3 seeds):** `L=2` triples read-set tokens (`10.6 → 31.8`), more than doubles unique nodes read (`7.4 → 16.3`), still leaks **`70` silent stale predictions (`7.34%` of `954` approved)** under 1-hop `AttnReadSet` validation (`max_hop=1`), gives **no accuracy gain** (`val_ap` `0.708 → 0.682`), and pushes exact revalidation to **`93.3%`** (`90.0% / 94.9% / 95.0%`) — making optimistic selective validation impractical for dense `L=2` serving.
2. **On sparse modular graphs (`synthetic_sparse_community_1200`, explicitly synthetic, 3 seeds):** Exact `L=2` validation still avoids **`81.9%`** of retries (`18.1%` revalidation vs `9.8%` at `L=1`), **so incomplete 1-hop validation becomes even more dangerous in absolute volume: `224` silent stale leaks (`3.94%` of `5,682` approved)** across 3 seeds!
3. **Exact `L=2` `MultiHopAttnReadSet` (`max_validated_hop=None, attn_tau=1.0`) eliminates 100% of stale leaks (`0/12,675` total checks across both datasets and all 6 `L=2` runs).**

Secondary contributions: (a) independent raw-row budget accounting verification across `1,800` real-data deletions (`0` mismatches), (b) cross-platform empirical validation of Cycle `N+1`'s `include_common_bytes=False` `append()` fix on `6,000` real MOOC events (`1.29×` ratio vs Phase 11's `75.8×` pre-fix blowup), and (c) out-of-sample adaptive-router test across two disjoint slices of `data/mooc.csv`.

---

## 3. Experimental Results

### 3.1 Experiment 1 — True Multi-Hop `L=1` vs `L=2` TGN-A (`exp1_multihop_l1_vs_l2.json`)

Configuration: `seeds=[17, 29, 41]`, `H=240`, `top_k=4`, `num_heads=4`, `memory_dim=16`, `proj_feat_dim=16`, `attn_dim=16`, `hidden_dim=32`, `epochs=4`, `lr=2e-3`, `25` uniformly spaced deletions/seed. `mooc_real_2000` is real SNAP JODIE (`249` nodes, `85` query pairs, `2,125` checks/seed); `synthetic_sparse_community_1200` is **explicitly synthetic** (`240` nodes, `12` communities, `10%` bridge edges, `84` query pairs, `2,100` checks/seed).

| Dataset | `L` | Mean `val_ap` | Mean Tokens (Bytes) | Unique Nodes | Endpoint-Only (`h0`) Leaks | 1-Hop (`h1`) Leaks (% Appr) | Exact (`L`) Leaks | Mean Exact Reval Rate | Mean Exact Val (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mooc_real_2000` (real) | 1 | `0.7085` | `10.6` (`307 B`) | `7.4` | `637` | N/A | **`0`** | `86.4%` | `0.015` |
| `mooc_real_2000` (real) | 2 | `0.6820` | `31.8` (`923 B`) | `16.3` | `338` | **`70` (`7.34%`)** *(max `5.07e-7`)* | **`0`** | **`93.3%`** | `0.078` |
| `synthetic_sparse_community_1200` *(syn.)* | 1 | `0.5076` | `11.2` (`324 B`) | `7.8` | `296` | N/A | **`0`** | `9.8%` | `0.061` |
| `synthetic_sparse_community_1200` *(syn.)* | 2 | `0.5119` | `37.0` (`1,072 B`) | `19.9` | `494` | **`224` (`3.94%`)** *(max `4.77e-5`)* | **`0`** | `18.1%` | `0.225` |

Per-seed `L=2` 1-hop (`max_hop=1`) leak counts: MOOC `32 / 0 / 38` (seeds `17/29/41`, `h1` leak rate CIs up to `[0.032, 0.121]`); synthetic sparse community `97 / 20 / 107` (seeds `17/29/41`). Neither dataset produced threshold-`0.5` or pairwise rank flips in these slices (`0` flips across all checks). On MOOC `L=2` `seed=17`, the approximate `tau` sweep (`{0.5, 0.8, 0.9, 0.95}`) saved only `2/2,125` revalidations (`89.93%` vs `90.02%`) because `hop2_neighbor_memory` still rejected `1,909` checks independently of hop-1 `tau` weighting.

Figure: `run/agy_out/next_phase/figures/multihop_l1_vs_l2.png`.

### 3.2 Experiment 2 — Matched `ci=40` 5-Policy + Adaptive Router on Two `data/mooc.csv` Slices (`exp2_mooc_5policy_adaptive.json`)

Two disjoint `1,200`-event chronological slices of the **same** `data/mooc.csv` (`mooc_early_1200`: rows `0..1,200`, `173` nodes, `77` window-active, median affected frac **`28.6%`**, mean **`38.6%`**; `mooc_late_1200`: rows `200,000..201,200`, `231` nodes, `115` window-active, median affected frac **`12.2%`**, mean **`14.6%`**). `N=60` paired requests/cell, `1,800` total deletions, randomized policy order, **`0` oracle mismatches**, **`0` independent raw-row budget verifier mismatches**.

| Slice / Budget | Policy (`ci=40`) | p50 `[95% CI]` (ms) | p95 (ms) | p99 (ms) | Rec p50 (ms) | Updates | Repair B (Util) | Fallback |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `early` / medium (`34,300 B`) | `periodic_replay` | **`165.2`** `[149.0, 176.1]` | `205.9` | `208.1` | `0.95` | `202.3` | `25,923` (`75.6%`) | `0%` |
| `early` / medium (`34,300 B`) | `sparse_replay` | `172.2` `[156.1, 179.4]` | `215.0` | `225.5` | `0.98` | `202.3` | `25,923` (`75.6%`) | `0%` |
| `early` / medium (`34,300 B`) | `dense_journal` | `185.7` `[163.8, 195.8]` | `231.5` | `242.7` | `0.96` | `212.2` | `26,058` (`76.0%`) | `88.3%` |
| `early` / medium (`34,300 B`) | `sparse_selective` | `194.9` `[158.4, 205.4]` | `233.7` | `247.3` | `0.94` | `186.0` | `25,923` (`75.6%`) | `0%` |
| `early` / medium (`34,300 B`) | `sparse_selective_value` | `169.1` `[143.2, 177.2]` | `213.9` | `222.9` | `0.90` | **`166.1`** | `27,680` (`80.7%`) | `0%` |
| `late` / medium (`45,300 B`) | `periodic_replay` | `110.6` `[105.5, 114.0]` | `137.0` | `143.3` | `0.81` | `205.7` | `36,024` (`79.5%`) | `0%` |
| `late` / medium (`45,300 B`) | `sparse_replay` | `110.5` `[103.9, 117.7]` | `141.0` | `146.9` | `0.82` | `205.7` | `36,024` (`79.5%`) | `0%` |
| `late` / medium (`45,300 B`) | `dense_journal` | `105.0` `[102.0, 109.3]` | `138.5` | `140.5` | `0.64` | `207.4` | `35,804` (`79.0%`) | `86.7%` |
| `late` / medium (`45,300 B`) | **`sparse_selective`** | **`46.1`** `[32.4, 68.6]` | **`100.4`** | **`111.7`** | `0.87` | **`76.7`** | `36,024` (`79.5%`) | `0%` |
| `late` / medium (`45,300 B`) | `sparse_selective_value` | `86.0` `[75.4, 92.5]` | `117.1` | `121.6` | `0.62` | `135.4` | `34,372` (`75.9%`) | `0%` |
| `late` / generous (`108,720 B`) | `dense_journal` | **`21.1`** `[17.8, 25.4]` | `109.9` | `119.4` | `0.58` | `50.4` | `97,359` (`89.6%`) | `15.0%` |
| `late` / generous (`108,720 B`) | `sparse_selective` | `32.4` `[26.5, 40.9]` | **`65.3`** | **`78.4`** | `0.83` | **`36.5`** | **`65,536`** (`60.3%`) | `0%` |

*(Tight-budget rows for both slices all show `100%` fallback, `239.0` updates, `0` mismatches, and cold recovery `94.5–165.7 ms` on Windows NTFS; full table in `exp2_mooc_5policy_adaptive.json`.)*

**Paired comparisons (`X - periodic_replay`, `n=60`, `2,000`-resample bootstrap 95% CI, Cliff's delta):**
- `mooc_early_1200/medium`: `sparse_selective` **loses** (`+16.21 ms [+4.89, +26.84]`, `d=+0.29`, win rate `35%`); `dense_journal` **loses** (`+19.11 ms [+4.25, +34.11]`, `d=+0.25`); `sparse_selective_value` overlaps zero (`-5.60 ms [-18.61, +7.18]`, `d=+0.04`).
- `mooc_late_1200/medium`: `sparse_selective` **wins strongly** (`-47.71 ms [-56.56, -39.21]`, `d=-0.71`, win rate **`96.7%`**); `sparse_selective_value` also beats replay (`-25.13 ms [-37.15, -12.90]`, `d=-0.55`, win rate `73.3%`), **but loses to FIFO `sparse_selective` (`86.0` vs `46.1 ms`)** — a clear **negative result** showing value eviction is not universally better than FIFO!
- `mooc_early_1200/generous`: `dense_journal` (`-18.15 ms [-25.12, -10.43]`, `46.7%` fb) and `sparse_selective` (`-13.82 ms [-21.25, -7.14]`, `0%` fb, `24%` less storage) both beat replay.
- `mooc_late_1200/generous`: `dense_journal` leads p50 (`21.1 ms`) while `sparse_selective` leads **p95 (`65.3` vs `109.9 ms`)** using **`32.7%` less storage** (`65,536` vs `97,359 B`, `0%` vs `15%` fb).
- **Affected-node fraction correlation with `(t_ss - t_replay)`:** `r = +0.305` (`mooc_early/med`), `r = +0.419` (`mooc_late/med`).
- **Adaptive router negative result:** Fitting a threshold on `mooc_early_1200/medium` selected `theta = 0.10`. Out-of-sample on `mooc_late_1200/medium`, the router (`73.5 ms` mean) beat `periodic_replay` (`99.9 ms`), `sparse_replay` (`101.0 ms`), `dense_journal` (`96.3 ms`), and `sparse_selective_value` (`74.8 ms`), **but trailed fixed `sparse_selective` (`52.2 ms`)** because `theta = 0.10` was too conservative for the sparser late slice (`45%` routed selective).

Figure: `run/agy_out/next_phase/figures/mooc_5policy_slices.png`.

### 3.3 Experiment 3 — Post-Cycle-`N+1` Long-Horizon `append()` Scaling (`exp3_long_horizon_mooc.json`)

Stream: `6,000` real `data/mooc.csv` events (`600` prefix + `5,400` post-deployment appends, `618` nodes, `4`-dim features, `H=240`, `anchor_rollover_chunk=40`, `checkpoint_interval=40`, `B=2,000,000`, `sparse_selective`):
- **Flat latency verified:** `early (1–500)` p50 **`7.015 ms`** → `mid` p50 **`9.352 ms`** → `late (5001–5400)` p50 **`9.016 ms`** (**`late/early = 1.29×`**, compared to Phase 11's pre-fix `0.77 → 15.13 → 58.49 ms` = `75.8×` blowup!).
- Throughput: **`110.8 appends/s`** on Windows NTFS `WAL` + `synchronous=FULL` (`48.73 s` total).
- Anchor rolled cleanly to **`5,160`** (`5,400 - 240`).
- `WAL` peak before checkpoint: `4,272,472 B` → **`0 B` after `PRAGMA wal_checkpoint(TRUNCATE)`**.
- Final `PinnedView.byte_size`: `974,912 B`.
- Deletions at end (`10` ops): `p50=22.13 ms`, `p95=26.73 ms`.
- **Verification:** `5/5` periodic + final `verify_budget_accounting()` exact, `containment_clean=True`.

Figure: `run/agy_out/next_phase/figures/mooc_6k_append_scaling.png`.

---

## 4. Correctness Summary

- **Total collected tests:** `198` across `25` files (up from `169`).
- **New/updated regression tests:** `tests/test_next_phase.py` (`11 passed`), `tests/test_core_fundamentals.py` (`4 passed`), `tests/test_milestone_engineering.py` (`6 passed`), `tests/test_project_enhancements.py` (`4 passed`) — **`24 passed in 90.29s`** (incl. natural unpatched 2-hop leak, endpoint-omission fail-closed checks, end-to-end concurrent `L=2` race with `0` SQL reads, all-5-policy independent raw-row budget verifier + tamper detection, AST-verified zero `erasure.*` imports in `agy_oracle.py`, CLI `os.pathsep` tests, `resource`-guarded batch verifier test).
- **Fast fresh-clone selection:** `191/198` selected by `-m "not slow and not requires_wikipedia"` (7 deselected: 2 slow + 5 missing-`wikipedia.csv`); `4` `crash and not slow` tests.
- **Full Windows suite (`python -m pytest -q`, log `run/agy_out/next_phase_checks/full_suite.txt`):** **`193 passed, 5 skipped in 971.23s`** (exit `0`; the 5 skips are the missing `data/wikipedia.csv` tests). Post-edit targeted revalidation (`test_agy_concurrency.py`, `test_next_phase.py`, `test_core_fundamentals.py`, `test_milestone_engineering.py`, `test_project_enhancements.py`): **`36 passed in 140.37s`**.
- **Previously verified baseline on Windows (`task-111` + `task-129`):** `test_agy_concurrency.py` (`11/11`), `test_agy_phase2.py` (`7/7`), `test_agy_phase3.py` (`5/5`), `test_agy_phase4.py` (`2/3`; `5,000`-DB NTFS fsync test cancelled at >100s), `132/141` remaining tests passed (9 environmental: 5 missing `data/wikipedia.csv`, 4 now-resolved or POSIX-only). The crash-matrix/demo paths now use cross-platform `_proc.py` hard-kill helpers, so `test_crash_matrix.py` runs natively on Windows; the preserved macOS `60/60` crash-matrix baseline remains the POSIX `SIGKILL` reference.
- **Oracle mismatches across Experiments 1–3:** **`0`**.
- **Independent raw-row budget mismatches across Experiments 2–3:** **`0`**.
- **Model checkers reproduced on Windows:** `p1` (`1,354` states / `0` viol), `p2` (`90` states / `0` viol), `p3` (`5,363` states / `0` viol), `p4` (`2,301` states / `974` recov / `0` viol).
- **Preserved archive checksums:** `original_sha256.txt` (`12/12` match after CRLF→LF), `phase11_remediation/sha256.txt` (`6/6` binary raw + `23/23` text after CRLF→LF).

---

## 5. Performance & Cross-Platform Portability

- **Real NTFS vs APFS gap:** On Windows 11 NTFS with `synchronous=FULL`, `periodic_replay` deletion p50 is `165.2 ms` (vs `15.79 ms` on Apple M4 APFS — **`~10.5×` slower** due to `FlushFileBuffers` commit cost!). Exact **neural update counts** (`202.3` vs `201.0`, `111.0` vs `105.0`), **byte accounting**, and **speedup directions** (`mooc_late_1200` `2.40×` `ss` vs `replay`) transfer cleanly; absolute millisecond figures are strictly hardware/OS/filesystem-specific.
- **No regression on `append()`:** Post-Cycle-`N+1` `6k` MOOC streaming confirms flat `O(1)`-like scaling (`1.29×` across `5,400` appends) instead of the pre-fix `75.8×` `O(|E|)` blowup.
- **Residual note:** the recorded `exp3_long_horizon_mooc.json` has `peak_rss_mb: null` because the original Windows helper called `psapi.GetProcessMemoryInfo` without a full `HANDLE` return type; `experiments/next_phase_eval.py::_rss_mb()` is fixed to use `K32GetProcessMemoryInfo` (kernel32) with `wintypes.HANDLE`/`DWORD` and now returns a real value on Windows (e.g. `~241 MB` in-process check). macOS Phase 11 measured `328.1 MB` peak RSS at `12k`.

---

## 6. Publication Assessment

- **Strongly demonstrated (ready for peer review at a systems/ML workshop or short/systems paper):**
  - Crash-durable exact post-deployment serving-state erasure under fixed logical byte cap `B` (now backed by an independent raw-row budget verifier!).
  - Exact multi-hop (`L=1` and `L=2`) attention read-set validation & empirical proof that endpoint-only and 1-hop-only validation both silently leak stale scores on real `L=2` TGN-A (`70` MOOC leaks, `224` synthetic sparse leaks; `0` exact leaks).
  - Unconfounded matched-`ci=40` storage–latency crossovers including honest negative results (`mooc_early` `ss` loss, `mooc_late` `sv` loss vs `ss`, adaptive threshold under-generalization, `L=2` revalidation collapse to `93.3%`).
  - Post-`N+1` flat streaming `append()` scaling on real MOOC data.
- **Still needed for a top-tier full conference paper (e.g., VLDB/OSDI/NeurIPS):**
  - At least one real **unipartite** external dataset (e.g., `CollegeMsg`, Reddit, or GDELT) evaluated end-to-end.
  - `L=2` evaluation on full-feature `wikipedia.csv` (172-dim, unavailable offline here).
  - Linux/ext4 or NVMe power-loss testing & multi-process `L=2` worker scaling benchmark.
  - Formal machine-checked refinement proof (e.g., TLA+/Lean) linking protocol model checkers directly to SQLite transaction code.

---

## 7. Reproduction Commands

```powershell
# 1. Verify preserved archive checksums (note: git autocrlf=true on Windows converts LF->CRLF for text files)
#    Use core.autocrlf=false on checkout for raw POSIX sha256sum parity.

# 2. Run new next-phase + engineering regression tests (24 passed in 90.29s)
$env:PYTHONPATH="src;."
python -m pytest tests/test_next_phase.py tests/test_core_fundamentals.py tests/test_milestone_engineering.py tests/test_project_enhancements.py -v

# 2b. Fast fresh-clone suite (191/198 selected; excludes slow fuzz + missing wikipedia.csv)
python -m pytest -m "not slow and not requires_wikipedia" -q

# 2c. Fast crash-recovery checks (4 tests)
python -m pytest -m "crash and not slow" -v

# 3. Reproduce model checkers into isolated directory
python -m experiments.agy_model_check --output-dir run/agy_out/next_phase
python -m experiments.agy_model_check_p2 --output-dir run/agy_out/next_phase
python -m experiments.agy_model_check_p3 --output-dir run/agy_out/next_phase
python -m experiments.agy_model_check_p4 --output-dir run/agy_out/next_phase

# 4. Reproduce all 3 next-phase experiments + figures + SHA-256 manifest
python -m experiments.next_phase_eval
```

---

## 8. Remaining Limitations

1. **Offline dataset gaps:** `data/wikipedia.csv` absent in this checkout; no 3rd external unipartite dataset (`CollegeMsg`/Reddit/GDELT) available offline.
2. **Windows crash semantics vs POSIX `SIGKILL`:** `demo.py`, `crash_matrix.py`, `crash_worker.py`, and `agy_c1_async_commit.py` now use the cross-platform `_proc.py` helpers (real `signal.SIGKILL` on POSIX; `os._exit(137)` / `TerminateProcess` on Windows), so crash-after-`COMMIT` recovery is exercised natively on Windows too. The `agy_phase11_gate3_unified.py` real parent-sent `SIGKILL` (`rc=-9`) worker still uses POSIX `selectors`/`signal.SIGKILL`, so those preserved macOS/Linux results (`60/60` crash matrix, `20/20` async `COMMIT`, `16/16` TGN-A `SIGKILL`) are not re-run natively on Windows; Windows results are labeled by kill mechanism in output JSON (`kill_mechanism`).
3. **`L=2` scope:** Implemented for `L in {1, 2}` (not `L >= 3`); trained for `4` epochs on `mooc` 2k and synthetic sparse community 1.2k (not `wikipedia` 172-dim or 8k+ events).
4. **Adaptive router:** Naive single-slice threshold `theta=0.10` did not beat fixed `sparse_selective` on the sparser late slice; online/features-based routing remains future work.
5. **Explicit non-goals unchanged:** No physical flash/disk erasure, no GDPR/legal compliance certification, no training-weight unlearning, no multi-host replication, no continuous retraining, no power-loss/disk-loss guarantees.

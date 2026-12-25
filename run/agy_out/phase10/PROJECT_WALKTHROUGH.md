# Complete Project Walkthrough: *The Deletion That Survives a Crash*

**Project:** *The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget* (plus concurrent view-based serving extension)  
**Original Authors:** Narayanan Subramanian and Divyansh Rawat  
**Location rationale:** Saved to `run/agy_out/phase10/PROJECT_WALKTHROUGH.md` alongside the final Phase 10 report and snapshot so all historical phase directories (`phase1_snapshot/`, `phase2/`–`phase9/`, `archive_original/`) remain strictly untouched.  
**Archive integrity:** `shasum -a 256 -c run/agy_out/original_sha256.txt` → **`12/12 OK`**.  
**Final verified test count:** **`69 passed in 75.35s`** (`34` original + `35` extension/safety tests) from a clean temporary directory copy.

> **Reading guide.** This document reconstructs the **entire chronological arc** of the project — from the original baseline before AGY arrived through two independent cold external reviews and ten structured engineering/audit phases — without hiding contradictions, failed hypotheses, or unaddressed limits. Every quantitative claim cites its exact artifact path; anything absent from disk is explicitly marked `UNVERIFIABLE`.

---

## Section 1: The Original Project (Pre-AGY)

### 1.1 Problem Statement
Temporal Graph Networks (TGNs) fold historical interactions sequentially into mutable per-node memory vectors and score candidate links using endpoint memories plus ordered lists of recent temporal neighbors. When a serving system acknowledges deletion of a historical interaction (e.g., `A–B`), removing that row from the active database fails to erase its influence because:
1. Subsequent interactions (`B–C`, `C–D`) carry `A–B`'s influence forward into downstream node memories; and
2. If the process repairs live memory in memory, replies to the client, and dies before persisting consistent recovery metadata, restarting from an older checkpoint **resurrects** the deleted interaction's influence even though its row is gone.

The original authors set out to build a single-host, CPU-first Python prototype (SQLite + PyTorch + NumPy) on a MacBook Air M4 (16 GB RAM) guaranteeing exact post-deployment event erasure for a frozen TGN across process crashes (`SIGKILL`) under a **fixed logical repair storage budget `B`**, where eligible positions at head `W` and window `H` satisfy `max(0, W - H) < position <= W`.

### 1.2 Original Architecture (`src/erasure/`)
- **Persistent SQLite store (`src/erasure/store.py`):** Configured with `journal_mode=WAL`, `synchronous=FULL`, and `foreign_keys=ON`. Stores active events, node-incidence index, durable head position `W`, deletion epochs, model identity, content-addressed node-shard fragments, generation manifests, anchors strictly at or before `max(0, W - H)`, and idempotent request receipts.
- **Transactional commit (`src/erasure/service.py`):** Stages candidate state with target events omitted, verifies logical repair storage `<= B` (reserving mandatory anchor state first), then atomically deletes active event and incidence rows, retires incompatible snapshots, publishes the new generation manifest/fragments, advances the deletion epoch, and saves the receipt.
- **Six repair policies:**
  1. `unsafe_live` (demo control only): repairs live memory in place while restoring a stale snapshot on restart.
  2. `periodic_replay`: periodic full snapshots + replay from the nearest clean anchor `<= max(0, W - H)`.
  3. `sparse_replay`: sparse storage layout with full-replay ablation.
  4. `dense_journal`: durability-matched LateGraph-style dense rolling journal adaptation.
  5. `sparse_selective`: immutable content-addressed node-shard fragments with two-phase iterative topological selective repair and replay fallback when work limit or budget is exceeded.
  6. `sparse_selective_value`: `sparse_selective` with cost-benefit checkpoint eviction minimizing `((cut - prev_cut) * (next_cut - cut)) / freed_unique_bytes` and denser candidate cuts (`value_candidate_interval = 20` in `configs/wikipedia_1200.toml` and `configs/mooc_1200.toml`).

### 1.3 Original Experimental Setup & Preserved Artifacts (`run/archive_original/`)
All 12 original artifacts are checksummed in `run/agy_out/original_sha256.txt`:
- **Toy resurrection & crash demo (`run/archive_original/submission_demo.json`):** Causal chain `A–B`, `B–C`, `C–D` plus unrelated `X–Y`. `unsafe_live` reports `live_exact_match_oracle: true` before restart, then resurrects `ev-0001-AB` after restart (`after_restart_memory_mismatches: 4` out of 6 nodes; `C–D` score reverts `0.409247 → 0.349593`; `resurrected: true`). `sparse_selective` killed via `SIGKILL` (`worker_returncode: -9`) after `COMMIT` and before reply returns its saved receipt on retry and matches the oracle bitwise (`0` mem/ts/nbr mismatches, `max_score_diff: 0.0`).
- **Crash matrix (`run/archive_original/crash_matrix.json`):** `60/60` passed across `5` durable policies × `12` instrumented cases (`before_prepare`, `during_prepare`, `after_sql_staged`, `during_commit_trial_{0,1,2}`, `after_commit_before_install`, `after_commit_before_reply`, `after_ack`, `during_recovery`, `after_recovery_reopen`, `two_deletions_with_older_checkpoint`).
- **Study A (`run/archive_original/final_heldout.jsonl`, summary in `final_summary.md`):** `600`-event chronological subsets (`300` prefix + `300` post), `H=120`, `3,000` policy executions (`2` datasets × `3` budgets × `5` policies × `100` matched requests). Wikipedia generous (`105,504 B`): `sparse_selective` uses `37,299 B` vs `dense_journal` `83,114 B` (`55.1%` ratio saving).
- **Study B (`run/archive_original/submission_results.jsonl`, summary in `submission_summary.md`):** Sequential `1,200`-event slices (`600` prefix + `600` post), `435` Wikipedia nodes / `173` MOOC nodes, `H=240`, `3,000` executions (`100` matched requests/cell).
  - Wikipedia medium (`84,100 B`): `periodic_replay` `16.45 / 16.85 ms` (`203.0` upd), `dense_journal` `16.35 / 16.68 ms` (`72%` fallback), `sparse_selective` `2.52 / 4.50 ms` (`7.9` upd, `60,964 B`), `sparse_selective_value` **`2.68 / 4.03 ms`** (`8.7` upd, `64,759 B`, **`4.18×`** p95 speedup over `periodic_replay`).
  - Wikipedia generous (`201,840 B`): `sparse_selective` `3.08 / 4.63 ms` (`82,652 B`) vs `dense_journal` `3.43 / 4.65 ms` (`161,295 B`) → **`48.8%` ratio-of-means saving** (`49.2%` paired mean).
  - MOOC medium (`34,300 B`): **`periodic_replay` wins both p50 (`15.84 ms`) and p95 (`16.11 ms`, `201.0` upd)** over `sparse_selective` (`17.48 / 18.15 ms`, `179.5` upd) and `sparse_selective_value` (`16.29 / 18.17 ms`, `160.9` upd).
  - MOOC generous (`82,320 B`): `dense_journal` suffers `40%` fallback; `periodic_replay` p95 is `16.18 ms`.
  - Overall: `0` memory/timestamp/neighbor mismatches, `0` budget violations, `max_score_diff: 0.0`.
- **Recovery timers (`run/archive_original/submission_recovery_timers.json`):** In-process `state_restore_p50_ms` = `0.17–0.30 ms` (medium/generous), `15.14–15.56 ms` (tight replay-on-restart); `fresh_process_first_pred_p50_ms` = `640.6–743.0 ms`.

### 1.4 Original Weaknesses When AGY Arrived
As later documented in `run/agy_out/phase2/a3_verification.txt` and `docs/agy_review.md`:
1. **Pre-COMMIT mislabel (`C1` / later `D1`):** In `crash_matrix.json`, all `15` `during_commit_trial_{0,1,2}` runs returned `old_valid` because the hook fired *before* `COMMIT`, not straddling `COMMIT`.
2. **Shared-helper oracle (`C2` / later `D2`):** `src/erasure/replay.py` imports `build_neighbors_from_events` from production code (`a3_verification.txt:8`) and reuses the production kernel — risking common-mode bugs in Study A/B.
3. **Direct SQLite read in `predict()` (`C3`):** `service.py::predict()` calls `store.recent_neighbors` directly (`a3_verification.txt:9`). Safe only while serialized by `_gate`; fatal under concurrent deletions (**I8**).
4. **No payload-free `tombstones` table (`C4`):** `store.py` relied on retained receipts alone (`a3_verification.txt:10`), risking lost idempotency truth upon receipt eviction (**I6**).
5. **Confound between stream length and `H`:** Study A (`600`, `H=120`) showed `sparse_selective_value` winning MOOC medium p50 (`5.71` vs `8.97 ms`), whereas Study B (`1,200`, `H=240`) showed `periodic_replay` winning (`15.84` vs `16.29 ms`). Neither length nor `H` was held constant.
6. **Multi-event semantics & window eligibility under-specified (`C5–C7`).**

### 1.5 The Proposed Concurrency Extension (Handoff Design)
The handoff proposed running concurrent predictions while deletions (and eventually appends) execute, governed by a **view-based publication contract**: every successful response tagged `(W, e)` must equal independent oracle replay of the admitted stream through `W` with `D_e` omitted, with non-decreasing epochs per connection (**I1–I10**). This proposal triggered Phases 1–10.

---

## Section 2: What Each Phase Did — Chronological, Detailed

*(Note on historical records: no standalone `phase1_report.md` exists on disk; Phase 1's results are preserved inside `run/agy_out/phase1_snapshot/`, `run/agy_out/model_check.json`, `run/agy_out/concurrency_study.json`, `run/agy_out/confound/confound_summary.json`, and summarized in `docs/agy_review.md` Section 1.)*

### Phase 1 — Initial Audit, Standalone Oracle, Model Checker & Fixed-Head Concurrency Prototype

**Goal.** Audit the baseline without modifying original artifacts, build a deliberately dumb standalone oracle and deterministic race fixture, define invariants `I1`–`I10`, check interleavings exhaustively, and resolve the `600`-vs-`1,200` MOOC confound.

**What was done.** Created `src/erasure/agy_oracle.py` (AST-verified zero `erasure.*` imports: `['__future__', 'hashlib', 'json', 'struct', 'typing', 'numpy']`), `src/erasure/concurrency.py` (immutable `PinnedView`, `ReadTrackingProxy`, `OrderedPublicationGate`, payload-free `tombstones` excluded from `B`, split commit/install, fail-closed `_degraded`), `experiments/agy_model_check.py`, `experiments/agy_concurrency_study.py`, `experiments/agy_confound_sweep.py`, and `tests/test_agy_concurrency.py`. Fixed a `threading.BrokenBarrierError` in `agy_concurrency_study.py` where `_serialized_lock` deadlocked a barrier expecting `workers+1` arrivals (`docs/agy_review.md:26-29`).

**Findings.**
- Exhaustive model check (`run/agy_out/model_check.json`): `per_read` explored **`1,354` states, `0` violations, `126` unrelated retries avoided**. Three buggy controls caught real defects across `650` states each: `unsafe_no_validation` (`72` `I1` violations), `commit_is_visibility_bug` (`40` `I3` violations), `raw_db_read_bug` (`82` `I8/I1` violations).
- Thread concurrency study (`run/agy_out/concurrency_study.json`, `workers=4`, `n=40`/cell): `per_read` achieved `0.00` retries (`40/40` avoided) on `unrelated`, `0.50` (`20/20` avoided) on `alternating`, `1.00` on `affected`; `unsafe_no_val` leaked `20` stale on `alternating` and `40` on `affected`.
- Initial confound sweep (`run/agy_out/confound/confound_summary.json`, `n=40`/cell): `mooc_len600_H120` `replay` p50 `9.56` vs `sv` `10.91 ms`; `mooc_len1200_H120` **`sv` `6.45` vs `replay` `8.50 ms`**; `mooc_len1200_H240` **`replay` `16.07` vs `sv` `16.59 ms`**. *(Contradiction later uncovered in Phase 8: the `len600_H120` vs `len1200_H120` sign flip was noticed only superficially here and attributed prematurely to `H` alone!)*
- Caught baseline defects: `during_commit` fires pre-`COMMIT` (`15/15 old_valid`), `replay.py` shares helpers, `predict()` reads SQLite directly, no `tombstones` table.
- `tests/test_agy_concurrency.py`: `11/11` passed (incl. `1,000`-case fuzz, `0` digest mismatches; verified in `docs/agy_review.md:14`).

**Claims impact.** Added `I1`–`I10` fixed-head prototype claims (`REPRODUCED`); flagged original Study A/B oracle dependence; isolated `H` doubling as MOOC flip (later refined in Phase 8).

**What changed in the manuscript.** None yet (review phase; report kept in `docs/agy_review.md`).

**What would falsify this phase's key claim.** Any interleaving under `per_read` producing a stale score, or any `erasure.*` import inside `agy_oracle.py`.

---

### Phase 2 — Verification, Scaled Thread Study, Crash/CAS Model Check & Defect Registry

**Goal.** Verify every Phase 1 output twice, audit `agy_oracle.py` and `agy_model_check.py`, scale the thread study to `n=1,000`/cell with CIs, document baseline defects `C1`–`C7`, and decide whether continuous ingestion (design review) could begin.

**What was done.** Created `experiments/agy_model_check_p2.py`, `experiments/agy_phase2_scaled.py`, `tests/test_agy_phase2.py`, and `run/agy_out/phase2/a3_verification.txt`. Logged assumption `A-GIL-1` (thread study verifies ordering/retry avoidance, not parallel speedup) and `A-ELIG-1` (accept-time eligibility + tombstones).

**Findings.**
- Phase 1 reproducibility (`docs/agy_review.md:12-16`): `model_check.json` byte-identical; `test_agy_concurrency.py` `11 passed in 2.92s`; concurrency and confound reruns semantically identical.
- Paired bootstrap 95% CIs on archived Study B (`run/agy_out/phase2/a3_verification.txt`): MOOC medium reconstruction `ss` `12.663 [11.45, 13.72]` → `sv` `11.358 [10.31, 12.34]`, **paired delta `+1.305 ms [+0.535, +2.158]`**; MOOC recent (`n=51`): `replay` p50 `15.76 [6.17, 15.85]` vs `sv` `6.45 [6.36, 6.58]`; Wikipedia generous storage saving: Study B **`49.2% [47.9%, 50.5%]`** paired (`48.8%` ratio), Study A **`55.5% [54.6%, 56.4%]`**.
- `run/agy_out/phase2/model_check_p2.json`: `crash_recovery_fixed_head` **`90` states, `0` violations** (`recovered_at_e0=3, recovered_at_e1=35`); `append_interleaving_no_cas_bug` `9` states, **`1` violation** (`P6-no-lost-append`); `append_interleaving_cas` `9` states, **`0` violations**.
- Scaled thread study (`run/agy_out/phase2/scaled_study.json`, `n=1,000`/cell, `workers=4`): `alternating` `per_read` p95 **`1.131 [1.113, 1.164]`** vs `global_gen` `1.259 [1.222, 1.294]`, **`500/500` avoided, `0` stale** vs `500/1,000` stale in `unsafe_no_val`; `no_deletion` overhead `+0.004 ms` p50 / `+0.012 ms` p95.
- Recovery phase breakdown (`repeats=5`, `scaled_study.json`): `total_wall=662.76 ms` med, **`import=524.45 ms` (`79.1%`)**, `model_load=2.08 ms`, `db_open_and_recover=0.88 ms`, `inner_recover=0.21 ms`, `first_pred=0.51 ms`.
- Pinned RAM/WAL time series (`docs/agy_review.md:90-95`): `retained=2 → 9,864 B` pinned across 4 deletions; `WAL` grew to `292,552 B → 0 B` after release + `PRAGMA wal_checkpoint(TRUNCATE)`.
- macOS `spawn` probe: `2` processes, `8` tasks, `89.49 ms`, `all_scores_equal: true`.
- `tests/test_agy_phase2.py`: `7/7` passed (`2,500`-case stratified fuzz, `0` digest mismatches, `0` raw SQLite reads via `set_trace_callback`).

**Claims impact.** Added `C1`–`C7` defect registry; upgraded Study B paired CIs; cleared continuous ingestion for *design review only*.

**What changed in the manuscript.** None yet (review logged in `docs/agy_review.md`).

**What would falsify this phase's key claim.** Any non-zero raw SQLite callback during `predict()`, any digest mismatch across the `2,500` fuzz cases, or `per_read` p95 CI overlapping `global_gen`.

---

### Phase 3 — Process-Based Study (GIL Removed), Continuous Ingestion CAS & Async `COMMIT` Fix

**Goal.** Replace thread-only evidence with a macOS `spawn` process study, implement flag-gated continuous ingestion (`append` + `delete_with_cas` + backpressure), scale the MOOC confound sweep to `N=100`/cell with CIs, and patch `C1` with true async `SIGKILL` during `COMMIT`.

**What was done.** Added `continuous_ingestion=True` mode to `src/erasure/concurrency.py`, created `experiments/agy_process_study.py`, `experiments/agy_model_check_p3.py`, `experiments/agy_confound_p3.py`, `experiments/agy_c1_async_commit.py`, and `tests/test_agy_phase3.py`. Snapshot saved to `run/agy_out/phase3/phase2_snapshot.sha256`.

**Findings.**
- Process study (`run/agy_out/phase3/process_study.json`, `4` spawned workers, `n=1,000`/cell, NumPy surrogate): `alternating` `per_read` **`93,246 pred/s`** (`+6.8%` over `global_gen 87,287`), `500/500` avoided, `0` stale vs `500` stale in `unsafe_no_val`; `no_deletion` `per_read` **`128,815 pred/s`** (**`1.54×`** over 1-process `serialized 83,881`); spawn startup `80.29 ms` at `4`w (`80.3–91.3 ms` range reported in `docs/agy_review.md:183`).
- `run/agy_out/phase3/model_check_p3.json`: buggy no-CAS **`467` `P6-no-lost-append` violations**; CAS **`5,363` states, `0` violations, `672` unrelated retries avoided**.
- `tests/test_agy_phase3.py`: `5/5` passed in `2.69s` (incl. `500`-case append+delete+recover fuzz; `docs/agy_review.md:184`).
- Scaled MOOC confound sweep (`run/agy_out/phase3/confound_scaled/confound_scaled.json`, `ckpt=40`, `N=100`/cell, `2,000`-resample CIs): `mooc_len600_H120` `replay 9.57 [9.41, 9.75]` vs `sv 11.11 [10.95, 11.31]`; `mooc_len1200_H120` **`sv 6.10 [5.77, 6.47]` < `replay 8.50 [8.39, 8.58]`**; `mooc_len1200_H240` **`replay 16.32 [16.24, 16.47]` / p95 `17.07 [16.90, 17.46]`** < `sv 17.84 [16.97, 18.40]` / p95 `19.29 [19.06, 20.48]`.
- **`C1` patched (`run/agy_out/phase3/c1_async_commit.json`):** True async subprocess `SIGKILL` straddling SQLite `COMMIT`: **`16` trials → `old_valid: 7, new_valid: 9, invalid_count: 0, passed: true`**. `C2` formally accepted with documentation.

**Claims impact.** Added continuous-ingestion CAS claims and `C1` async patch (`REPRODUCED`); `C2` stayed accepted/documented; Phase 3 declared `PASS` scoped to single-host SQLite.

**What changed in the manuscript.** None yet (standalone report at `run/agy_out/phase3/phase3_report.md`).

**What would falsify this phase's key claim.** Any `invalid` state across async `COMMIT`-straddling kills, or any lost append under CAS.

---

### Phase 4 — Cross-Process Hardening, Continuous-Ingestion Metrics & `5,000`-Case Stratified Fuzz

**Goal.** Harden spawned-worker caching/immutability, scale workers `1/2/4/8`, measure continuous-ingestion metrics (WAL, pinned RAM, catch-up bursts, backpressure), run a `5,000`-case stratified fuzz suite, and model-check continuous ingestion **with crashes**.

**What was done.** Added bounded LRU (`cap=4`) keyed by `(head, epoch, model_hash, config_hash)` and read-only NumPy arrays to worker views; created `experiments/agy_phase4_process.py`, `experiments/agy_phase4_ci.py`, `experiments/agy_model_check_p4.py`, and `tests/test_agy_phase4.py`.

**Findings.**
- Hardened NumPy-surrogate scaling (`run/agy_out/phase4/process_scaling.json`, `n=2,000`/cell): `per_read` `48,923` (`1`w) → `72,551` (`2`w) → **`108,757 pred/s` (`8`w, `2.22×` vs `1`w, `+20.8%` vs `global_gen 90,005`)**, `1,000/1,000` avoided, `0` stale; view transfer **`2,232 B/worker/install`**, **`0 B/pred`** on cache hit. Coordinator `cProfile` revealed **`42%` inside inline `dumb_score` test-oracle checking** (later cleanly separated in Phase 5!).
- Continuous-ingestion metrics (`run/agy_out/phase4/ci_metrics.json`): append-only unrelated query `(8,9)` across append `(0,1)` incurred **`0` retries**; catch-up sweep (`max_catchup_events=4`): `low(1) 0 restarts 1.24 ms`, `med(3) 0 restarts 2.11 ms`, `high(8) 1 restart 3.91 ms`; `WAL` `123,632 → 391,432 B → 0 B` after `TRUNCATE`; `logical_repair_B` `1,214–1,336 B`; `containment_clean=true` every step; `200` backpressure probes rejected (`rejection_rate=1.0`, `p50=0.0026 ms`, `score=None`).
- `run/agy_out/phase4/model_check_p4.json`: buggy no-CAS **`345` `P6-no-lost-append-on-crash` violations** (`2,321` states, `984` recoveries); CAS **`2,301` states, `974` crash recoveries, `0` violations**.
- `tests/test_agy_phase4.py`: `3/3` passed (`10 × 500 = 5,000` stratified fuzz cases incl. GC crash & double crash → **`9,000` cumulative fuzz cases, `0` mismatches**; `docs/agy_review.md:197`).
- Power statement: at `H=120`, `N=100` samples `83.3%` of finite positions; `p50` strongly powered, `p95` directional, `p99` unclaimed.

**Claims impact.** Added continuous-ingestion metric & crash-model-check claims; flagged `42%` inline oracle artifact for Phase 5 cleanup.

**What changed in the manuscript.** None yet (`run/agy_out/phase4/phase4_report.md`).

**What would falsify this phase's key claim.** Any lost append after crash under CAS, or any mutation of a worker's cached view array.

---

### Phase 5 — Real Frozen PyTorch TGN Integration & `1/2/4/8/16` Worker Scaling

**Goal.** Remove the `42%` inline oracle overhead from coordinator timing, replace the NumPy surrogate with the **real frozen PyTorch `FrozenTGNKernel`** on SNAP JODIE Wikipedia (`600` events, `224` nodes), verify bitwise cross-process determinism (`1–16`w), run a durability soak + multi-connection check, and verify zero regression with the extension flag disabled.

**What was done.** Created `experiments/agy_phase5_prod_profile.py`, `experiments/agy_phase5_real_tgn.py`, and `experiments/agy_phase5_soak_and_multiconn.py`.

**Findings.**
- Production profile (`run/agy_out/phase5/prod_profile.json`, `4`w, `n=2,000`, NumPy surrogate without inline oracle): `per_read` `23.47 ms` (**`85,226 pred/s`**), `coord_validate_ms=3.85 ms`, token validation `~0.0005 ms/req`, `0` stale vs `1,000` unsafe stale; `posix.read` (`8 ms`, `33%`) and `_pickle.loads` (`3 ms`) dominate IPC.
- **Real PyTorch TGN scaling (`run/agy_out/phase5/real_tgn_scaling.json`, Wikipedia `600`, `224` nodes, `val_ap=0.8643`, `n=1,000`/cell, `alternating`, `epochs=1`):**
  - Cross-process bitwise determinism: **`{1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}`**.
  - Serialized 1-process baseline: `16,200 pred/s` (`61.73 ms`).
  - Knee at `4` workers: `per_read` **`28,724 pred/s`** (**`2.08×`** vs `global_gen 13,800`, **`1.77×`** vs serialized, `500/500` avoided, `0` stale); `unsafe_no_val` leaked `500/1,000` stale.
  - Past knee (`16` workers, un-warmed): `global_gen` collapsed to **`1,693 pred/s`** while `per_read` held **`13,286 pred/s`** (`7.85×` faster — later qualified by `global_gen_batched` + warmup in Phase 8!).
  - Spawn + PyTorch load cost: `1,064–3,336 ms`.
- Soak & multi-connection (`run/agy_out/phase5/soak_and_multiconn.json`): `conn_A=[0,1,2]`, `conn_B=[1,2]` monotonic, cross-conn retry `already-committed-same-id`; `200`-op soak (`71` appends, `42` deletes, `87` preds, `5` crashes) → `stale=0`, `digest_mismatches=0`, `WAL=1,219,552 → 0 B`, `pinned_peak=6,256 B`, `p50_early=0.0336 → p50_late=0.0406 ms` *(later proven `N=87` noise by Phase 6's `5,000`-op soak!)*.
- Original regression suite (flag off): `32 passed in 11.37s` *(note: excluded the 2 crash-matrix tests; total original suite is `34`, verified in Phases 7–10 — and `"32 passed in 11.37s"` was never written into `soak_and_multiconn.json`, which Reviewer 1 rightly flagged in Phase 8!)*.

**Claims impact.** Replaced surrogate performance headline with real PyTorch TGN numbers; declared Phase 5 `PASS`.

**What changed in the manuscript.** None yet (`run/agy_out/phase5/phase5_report.md`).

**What would falsify this phase's key claim.** Non-zero cross-worker score diff on fixed CPU PyTorch, or stale publication under `per_read`.

---

### Phase 6 — Evidence-Gap Closure, Adversarial Audit & Real Thread-Safety Bug Fix

**Goal.** Close reviewer-facing gaps (`5,000`-op soak, `8×50` multi-connection, repair-policy cross, `global_gen_batched` control), attack the strongest claims (`C1`–`C5`), reconcile cross-phase surrogate vs real-TGN numbers, and produce the manuscript skeleton.

**What was done.** Created `experiments/agy_phase6_closure.py`. Caught and fixed a **real thread-safety bug in `src/erasure/concurrency.py::delete_with_cas()`**: initial `SELECT` queries ran outside `self._writer_lock` on the shared `sqlite3.Connection`, triggering `sqlite3.InterfaceError` under `8` concurrent threads. Wrapped those reads in `with self._writer_lock:` while leaving replay and hooks outside (`docs/agy_review.md:221`).

**Findings (`run/agy_out/phase6/phase6_closure.json`):**
- `5,000`-op soak (`1.54s`, `747` appends, `331` deletes, `3,922` preds, `10` crashes+recover+GC+`TRUNCATE`): `stale=0`, `digest_mismatches=0`, `WAL=4,173,592 → 0 B`, `pinned_peak=58,328 B`, **`p50_early=0.0279 ms → p50_late=0.0282 ms`** (zero drift, resolving Phase 5's `0.034 → 0.041 ms` noise).
- Repair-policy cross (real Wikipedia `600`): `sparse_selective` **`0.97 ms` (`0` upd)** vs `periodic_replay` **`2.71 ms` (`29` upd)**, both `46,026 B`.
- `global_gen_batched` control (`4`w, `n=1,000`, real TGN): `retries_per_pred` invariant (`alternating`: `gg=1.00, ggb=1.00, per_read=0.50, 500 avoided, 0 stale`; `all_affected`: all `1.00, 0 avoided, 0 stale`). **Honest single-trial finding:** `all_affected` `per_read` ran **`9,782 pred/s`** vs `global_gen_batched` **`23,554 pred/s`** (**`2.4×` slower un-warmed** — later disclosed in Phase 8!).
- Adversarial audit: `C1` (`all_affected`) **NARROWED**; `C2` (neighbor-only, unchanged memory) **SURVIVES** (`rejection_causes=["neighborhood"]`); `C3` determinism **SURVIVES**; `C4` regression **SURVIVES**; `C5` single-run wall-clock variance **NARROWED**.
- `8×50` multi-connection test passed once after the lock fix *(later caught as flaky `3/7` in Phase 7 due to a test-harness bug!)*.

**Claims impact.** Narrowed `all_affected` & single-run wall-clock claims; documented surrogate vs real-TGN & `1,200` vs `600` slice distinctions.

**What changed in the manuscript.** Produced manuscript skeleton in `run/agy_out/phase6/phase6_report.md`.

**What would falsify this phase's key claim.** Drift over `5,000` ops, `sqlite3.InterfaceError` under concurrent threads, or neighbor-only mutation bypassing `validate_read_set()`.

---

### Phase 7 — Final Polish, First Manuscript Draft & Submission Package

**Goal.** Close 3 non-blocking polish items (PyTorch non-writable warning, multi-trial `global_gen_batched` vs `per_read` timing, path anonymization), write the full draft `docs/manuscript.md`, package `README_SUBMISSION.md` & `ARTIFACT_APPENDIX.md`, and verify clean-directory reproduction.

**What was done.** Added `_to_writable_f32_tensor()` to `src/erasure/tgn.py`, created `experiments/agy_phase7_multitrial.py`, `tests/test_agy_phase7.py`, `docs/manuscript.md`, `README_SUBMISSION.md`, `ARTIFACT_APPENDIX.md`, and `run/agy_out/phase7/anonymization_checklist.md`.

**Findings.**
- **Real test-harness bug caught in `run_expanded_multiconn` (`run/agy_out/phase7/mc8x50_stability_5x.json`):** Failed `3/7` reruns because the harness appended historical `already-committed-same-id` receipt epochs (`1`) into live `predict()` `view_epoch` lists (`2`). Production was correct! Separating live `view_epoch` from receipt epochs (`tests/test_agy_phase7.py`, `run/agy_out/phase7/mc8x50_fixed_10x.json`) passed **`10/10`**.
- **Polish B1 (`run/agy_out/phase7/b1_readonly_fix.json`):** Non-writable warnings `1 → 0`, latency `0.0500 → 0.0497 ms/call` (`n=300`), score delta **`0.0`**, source `writeable=False` preserved.
- **Polish B2 (`run/agy_out/phase7/multitrial_burst.json`, `10` warmed counterbalanced trials, `4`w, `n=1,000`):** `per_read` median **`37,062 [34,408, 37,933]`** vs `global_gen_batched` **`26,583 [18,538, 28,614] pred/s`** (non-overlapping CIs; paired diff `+9,316 [+7,436, +17,580]`; ratio **`1.32× [1.27×, 2.12×]`**, `10/10` trials `per_read > batched`; invariant `0.50` vs `1.00` retries).
- **Polish B3 (`anonymization_checklist.md`):** Replaced 6 local absolute paths (`docs/agy_review.md`, `docs/report.md`, `docs/demo_script.md`) with relative links.
- Clean-directory reproduction: `12/12 OK`, **`62 passed in 75.66s`** (`34` original + `28` AGY), `CLEAN_ANON_ZERO_MATCHES`. Declared `SUBMIT` (`CL-01`–`CL-28`).

**Claims impact.** Added `CL-21`, `CL-23`, `CL-26`, `CL-27`; Phase 7 manuscript was later criticized in Phase 8 for leaked jargon, missing References, colliding `C1`/`C2` labels, and omitting the `2.4×` `all_affected` loss.

**What changed in the manuscript.** Created first full `4,873`-word draft `docs/manuscript.md` (`CL-01`–`CL-28`).

**What would falsify this phase's key claim.** Non-writable warning emitted, live `view_epoch` regression on any connection, or overlapping 10-trial CIs.

---

### Phase 8 — Response to First Cold External Review (Systems / Security Specialist)

**Goal.** Verify every finding from an external systems/security reviewer (given zero Phase 1–7 context; verdict: **`Borderline` / `Weak Reject`**, Soundness `2/4`, **Novelty `2/4`**, Clarity `2/4`), execute substantive artifact fixes where feasible, fix the archive overwrite hazard, and rewrite `docs/manuscript.md` as a standalone paper.

**What was done.** Created `experiments/_safe_out.py` (default `--output-dir run/agy_out/reruns/`, refuses overwriting protected archives) and wired it into 12 `experiments/agy_*.py` scripts; cryptographically restored `run/agy_out/phase3/c1_async_commit.json` to `a78f5489...` (`7/9`, preserving reviewer's `6/10` rerun at `run/agy_out/phase8/c1_async_commit_reviewer_rerun.json`); wrote `experiments/agy_phase8_verify_study_b.py`, `experiments/agy_phase8_substantive.py`, `tests/test_agy_phase8.py`, `docs/refs.bib`, and `run/agy_out/phase8/response_to_reviewer.md`.

**Findings.**
- Verified reviewer's concrete catches cold: `all_affected` `2.4×` slowdown omitted; `"36.0k vs 25.0k"` and `"32 passed in 11.37s"` unsupported in cited JSONs; no References; `C1`/`C2` collision; internal jargon; `edge_type` unused default; `agy_c1_async_commit` overwrote `phase3/c1_async_commit.json` (`FAILED` checksum until restored).
- **Study B standalone-oracle verification (`run/agy_out/phase8/study_b_standalone_oracle.json`, `34s`):** ALL **`3,000/3,000` archived rows** (`100` Wiki + `100` MOOC targets) match standalone replay with **`max_ap_diff_counterfactual=0.0`, `max_ap_diff_undeleted=0.0`**, plus **`36/36` live bitwise checks (`mem=0, ts=0, nbr=0`)**.
- **MOOC reversal explained (`run/agy_out/phase8/phase8_substantive.json`):** Median causal-cone affected-node fraction drops **`50.0%` (`600/120`, `replay` wins) → `24.0%` (`1200/120`, `sv` wins) → `37.7%` (`1200/240`, `3.0×` updates, `replay` wins)**. Retracted oversimplified *"`H` alone"* claim! (`MOOC exact match: True` on rerun.)
- **`global_gen_batched` at `1/2/4/8/16`w + real-TGN coordinator breakdown (`phase8_substantive.json`, `3` warmed trials/cell, `n=1,000`):** `w=4`: `per_read 36,880` vs `ggb 28,327` (`1.30×`, **`wShare=0.92`**); `w=8`: `42,382` vs `33,045` (`1.28×`, **`wShare=0.77`**); `w=16`: `34,400` vs `ggb 14,415` (**`2.39×`**) vs `gg 9,872` (`3.48×`, **`wShare=0.40/0.26`** — coordinator/IPC-bound past `8`w!).
- **Breakeven sweep (`4`w, `5` warmed trials/cell, `phase8_substantive.json`):** `0%`: `1.95×`; `25%`: `1.55×`; `50%`: `1.28×`; `75%`: `1.04×` *(CIs overlap)*; `100%`: `0.99×` *(CIs overlap)* → **breakeven `~75%–85%`**.
- Clean-directory reproduction: `12/12 OK`, **`65 passed in 72.21s`**, **`ZERO_ARCHIVE_OVERWRITES_OK`**, **`CLEAN_ANON_ZERO_MATCHES`**.

**Claims impact.** **Upgraded** `CL-01` & `CL-06`–`CL-09` from `AUTHOR-REPORTED` → `REPRODUCED`; **retracted** *"`H` alone"* MOOC claim; **added** `CL-29`–`CL-31`; **narrowed** `edge_type` (temporarily dropped), novelty (no new concurrency primitive), and `16`w collapse claim.

**What changed in the manuscript.** Full standalone rewrite (`ZERO_JARGON_OK`, `12` References + `docs/refs.bib`, embedded `CL-01`–`CL-31`, `A1–A5`/`D1–D2` renames, `2.4×` un-warmed `all_affected` loss disclosed in Abstract & Sec. 8.4).

**What would falsify this phase's key claim.** Any non-zero diff vs standalone oracle on Study B, `ggb` tying `per_read` at `16`w, or any archive file overwritten by default appendix commands.

---

### Phase 9 — Second Cold Review (Graph ML Specialist), Heterogeneous `edge_type` & Falsification Sprint

**Goal.** Stress-test the Phase 8 manuscript with a completely fresh **Graph ML / TGN specialist** cold reviewer, reinstate/validate heterogeneous `edge_type`, assess a third dataset offline, run falsification sprint `D1`–`D6`, and reframe novelty honestly from both reviews.

**What was done.** Launched read-only `research` subagent (zero Phase 1–8 context); enforced `edge_type` natively in `PinnedView._raw_neighbors()` and fixed a **real head-advancing absence-cutoff bug** in `validate_read_set()` inside `src/erasure/concurrency.py`; created `experiments/agy_phase9_het_and_falsify.py`, `tests/test_agy_phase9.py`, `run/agy_out/phase9/part_c_slice_check.json`, and `run/agy_out/phase9/response_to_reviewer2.md`.

**Findings.**
- **Second cold review (Graph ML specialist):** Soundness `2/4`, **Novelty `2/4`** *(exact same score as systems reviewer!)*, Clarity `3/4`, Confidence `4/5`, **`Weak Reject`**. Caught: `TGNModule` lacks multi-head temporal attention over neighbor memories (1-hop heuristic edge-feature average); Wikipedia features truncated **`172→8` (`95.3%` discarded)** and `epochs=1` in scaling; `2`-pair concurrency workload; `94/100` Wiki & `96/100` MOOC single-event deletions leave aggregate AP unchanged (`max_ap_gap<=0.0236`); `append()` skips `validate_append_event()`; `LateGraph` is un-refereed CS224W repo.
- **Heterogeneous `edge_type` (`run/agy_out/phase9/phase9_het_and_falsify.json`, `tests/test_agy_phase9.py`):** Synthetic 3-type fixture (`follow`, `mention`, `reply`): deleting `follow` invalidates `follow` (`["neighborhood"]`), preserves `mention`, refills `follow` strictly from `pos=1` (skipping `mention` `pos=2`), and preserves `reply` absence until a `reply` append invalidates it (`["absence"]`); strata `0.00 / 0.50 / 1.00 / 1.00`.
- **Third dataset (`run/agy_out/phase9/part_c_slice_check.json`):** Offline sandbox lacks network for Reddit/GDELT/Twitter (`UNAVAILABLE_OFFLINE`). Disjoint late slices of *same* CSVs: Wiki `rows 30k–31.2k` mean causal frac `1.4%`; MOOC `rows 200k–201.2k` mean `18.4%` (`p90 34.8%`).
- **Falsification sprint (`phase9_het_and_falsify.json`):**
  - `D1`: Deleting `A–B` shifts non-adjacent node `D`'s GRU state **`L2=0.6117`** vs **`0.0`** memoryless.
  - `D2`: Real Wikipedia `600` (`wikipedia-0000580`): `2` nodes changed, **`0` post-repair bitwise memory mismatches**.
  - `D3`–`D5`: Zero hidden caches inside `FrozenTGNKernel`; edge-deletion-only; tie order preserved (`["ev-b","ev-a"]→["ev-b"]`).
  - `D6` realistic next-event query taint: **Wikipedia `7.1%–7.5%` mean (`20%–24%` p90)** vs **MOOC `70.6%–71.8%` mean (`91%–98%` p90)**.
- Clean-directory reproduction: `12/12 OK`, **`67 passed in 73.75s`**, `ZERO_ARCHIVE_OVERWRITES_OK`, `CLEAN_ANON_ZERO_MATCHES`.

**Claims impact.** Added `CL-32`–`CL-35`; narrowed novelty to *"systems-engineering integration for frozen 1-hop GRU temporal link predictors"*; expanded do-not-claim list to 20 items; verdict `SUBMIT (workshop only)`.

**What changed in the manuscript.** Reframed Abstract/Intro/Contributions, added Sec. 8.6 (Table 4 realistic taint) and 11 Threats to Validity, embedded `CL-01`–`CL-35`.

**What would falsify this phase's key claim.** Cross-type leak in `edge_type` validation, post-repair GRU memory mismatch, or Wikipedia realistic query taint exceeding `75%`.

---

### Phase 10 — Proper Rossi et al. TGN-A Upgrade, Read-Set Soundness Discovery & Node Deletion

**Goal.** Address Reviewer 2's two biggest attacks head-on: build a genuine **Rossi et al. TGN-A** with **full `172`-dim Wikipedia features**, **`4`-head temporal graph attention over neighbor memories**, and **`8` epochs + AdamW/dropout**; test whether the read-set taxonomy survives; scale to **`50` distinct real pairs**; re-run storage/crash/taint checks; and prototype atomic **node deletion**.

**What was done.** Created `src/erasure/tgn_attn.py` (`TemporalGraphAttention`, `ProperTGNModule`, `ProperFrozenTGNKernel`, `AttnReadSet`, `validate_attn_read_set`, `load_full_feature_dataset`, `train_proper_tgn`), `experiments/agy_phase10_proper_tgn.py`, `tests/test_agy_phase10.py`, and `run/agy_out/phase10/response_to_reviewer2_phase10.md`.

**Findings (`run/agy_out/phase10/phase10_proper_tgn.json`):**
- **Model upgrade & training quality (`CL-36`):** Full `172`-dim → learned `Linear(172, 32) + LayerNorm`, `4`-head `nn.MultiheadAttention` over **actual neighbor memories `M_k`**, `GRUCell(32, 32)`, `43,361` params, `8` epochs (`AdamW lr=1e-3, wd=1e-4, dropout=0.1`) raises **`val_ap` from `0.8643` (`epochs=1`) / `0.8509` (`epochs=8`) to `0.9092` (`+4.5` points)**. Non-uniform attention (`entropy=1.4753` vs uniform `1.4762`, `spread=0.0216`). Single-event AP sensitivity flips to **`0/20` unchanged (`max_ap_gap=0.2037`)** *(distinct probe slice vs Study B noted)*.
- **CRITICAL SOUNDNESS DISCOVERY (`CL-37`):** On **natural** Wikipedia deletion `wikipedia-0000596`, nodes `D=171, E=0` have unchanged own memories and topology, yet `D` attends to a neighbor whose memory changed. **The old endpoint-only validator (`include_neighbor_memories=False`) FALSELY PASSES**, silently emitting stale **`0.54983133`** vs oracle **`0.54983425`** (**`stale_score_diff=2.92e-6`**). Extending the read set with **`neighbor_mem_tokens` (`AttnReadSet`)** rejects the stale read (**`causes=["neighbor_memory"]`**) and restores **I1**.
- **`50`-distinct-pair TGN-A worker scaling (`CL-38`, warmed, `n=500`/cell):** `per_read_attn` avoids **`490/500` (`98%`) retries** with **`0` stale leaks**, scaling monotonically: `1`w `4,056` vs `ggb 2,133` (`1.90×`); `2`w `5,694` vs `2,068` (`2.75×`); `4`w `9,354` vs `5,116` (`1.83×`); `8`w `12,046` vs `7,121` (`1.69×`); **`16`w `13,814` vs `7,767` (`1.78×`)**.
- **Storage–latency & crash recovery (`CL-39`, `H=120`, `n=15`/policy):** Wiki `600` (`dense_journal 1.17 ms`, `sparse_selective 1.34 ms`, `sv 1.58 ms` vs `replay 3.58 ms`); MOOC `600` (`dense_journal 1.70 ms`, `ss 2.74 ms`, `sv 2.81 ms` vs `replay 3.30 ms`). Crash-after-`COMMIT` exits `137`, idempotent retry `"deleted"`, **`0` mem/ts mismatches**.
- **Atomic node deletion (`CL-40`):** Erasing active post-deployment **`node 198`** (`7` edges within `H=120`) + reopen gives **`zero_mem=true`, `0/0/0` bitwise mismatches vs never-saw-node replay** — requiring **zero new invariants beyond `I1`–`I10`** within `H`.
- **Attention taint inflation (`CL-41`):** Realistic next-event taint stays tiny on Wikipedia `600/120` (`6.7% → 6.9%`, `p90=15.0%`, `1.03×`), **but jumps `73.9% → 92.1%` (`p90=100.0%`, `1.25×`) on MOOC `600/120`**, completely eliminating optimistic validation gains on hub-heavy traffic!
- Clean-directory reproduction: `12/12 OK`, **`69 passed in 75.35s`**, `ZERO_ARCHIVE_OVERWRITES_OK`, `CLEAN_ANON_ZERO_MATCHES`.

**Claims impact.** Added `CL-36`–`CL-41`; **strengthened** the paper with a real architectural soundness discovery (`CL-37`) while **honestly worsening** MOOC taint (`92.1%`, `CL-41`); verdict **`SUBMIT` (strong systems/ML workshop or short paper)**.

**What changed in the manuscript.** Updated Abstract, added Sec. 8.7, updated Sec. 9 (#1–#4), embedded `CL-01`–`CL-41`, updated `README_SUBMISSION.md` & `ARTIFACT_APPENDIX.md`.

**What would falsify this phase's key claim.** Extended `AttnReadSet` failing to reject a stale attended-neighbor-memory read, or any mismatch on surviving nodes after atomic node erasure within `H`.

---

## Section 3: The Claims Ledger — Final State (`CL-01`–`CL-41`)

### 3.1 Baseline, Crash & Storage–Latency Claims (`CL-01`–`CL-12`)

| CL-ID | Claim (short) | Status | Key Phase Transition | Falsifier | Notes |
|---|---|---|---|---|---|
| `CL-01` | Study B `3,000` rows match standalone oracle (`0.0` AP diff) + `36/36` live bitwise | `REPRODUCED` | P1 flagged → **P8 upgraded** | Any non-zero diff vs standalone oracle | `study_b_standalone_oracle.json` |
| `CL-02` | Toy resurrection (`4/6` mismatch) vs crash-after-`COMMIT` (`0/6`, `0.0`) | `REPRODUCED` | Orig → P2 verified | Post-crash retry diverges | `submission_demo.json` |
| `CL-03` | Crash matrix `60/60` across 5 durable policies | `REPRODUCED` | Orig → P1 caveat `D1` | Any invalid post-crash state | `crash_matrix.json` (`during_commit` pre-`COMMIT`) |
| `CL-04` | True async `SIGKILL` straddling `COMMIT` (`16` trials, `0` invalid) | `REPRODUCED` | **P3 added** → P8 restored | Any invalid state / missing receipt | `phase3/c1_async_commit.json` (`7/9`) |
| `CL-05` | Study A `600`-event slice (`55.5%` paired / `55.1%` ratio saving) | **`AUTHOR-REPORTED`** | Orig → P8 kept tagged | Standalone rerun finds mismatch | **See Table 3.6** |
| `CL-06` | Wiki medium (`84,100 B`): `sv` `4.18×` p95 speedup vs replay | `REPRODUCED` | Orig → **P8 upgraded** | Standalone rerun reverses | `submission_results.jsonl` + `CL-01` |
| `CL-07` | Wiki generous (`201,840 B`): `49.2%` paired / `48.8%` ratio saving | `REPRODUCED` | Orig → **P8 upgraded** | Deduplicated accounting erases | `82,652` vs `161,295 B` |
| `CL-08` | MOOC medium (`34,300 B`, `H=240`): replay wins p50 & p95 | `REPRODUCED` | Orig → **P8 upgraded** | Selective beats replay | `15.84/16.11` vs `17.48/18.15 ms` |
| `CL-09` | MOOC `sv` value eviction paired recon delta `+1.305 ms` | `REPRODUCED` | P2 CI → **P8 upgraded** | Delta CI crosses `0` | `[+0.535, +2.158]` |
| `CL-10` | Recovery state-restore `0.17–0.30 ms` / tight `15.14–15.56 ms` | `REPRODUCED` | Orig → P2 verified | Restore exceeds replay | `submission_recovery_timers.json` |
| `CL-11` | Fresh startup `662.76 ms` med dominated by import (`524.45 ms`) | `REPRODUCED` | **P2 added** | Recovery dominates startup | `phase2/scaled_study.json` |
| `CL-12` | MOOC `(len, H)` sweep (`N=100`/cell, 95% CIs) | `REPRODUCED` | P1 → P3 scaled → **P8 narrowed** | Larger-`N` reverses sign | `600/120` replay; `1200/120` `sv`; `1200/240` replay |

### 3.2 Concurrency, Model-Checking, Fuzz & Durability Claims (`CL-13`–`CL-28`)

| CL-ID | Claim (short) | Status | Key Phase Transition | Falsifier | Notes |
|---|---|---|---|---|---|
| `CL-13` | Fixed-head model check (`per_read` `1,354` states `0` viol; bugs `72/40/82`) | `REPRODUCED` | **P1 added** | Any violation under `per_read` | `model_check.json` |
| `CL-14` | Fixed-head crash recovery model check (`90` states, `0` viol) | `REPRODUCED` | **P2 added** | Post-crash `I1–I10` violation | `phase2/model_check_p2.json` |
| `CL-15` | Append+delete CAS model check (`5,363` states `0` viol; no-CAS `467`) | `REPRODUCED` | **P3 added** | Lost append under CAS | `phase3/model_check_p3.json` |
| `CL-16` | CI crash-recovery model check (`2,301` states, `974` recov `0` viol; no-CAS `345`) | `REPRODUCED` | **P4 added** | Lost append post-crash | `phase4/model_check_p4.json` |
| `CL-17` | `9,000` stratified fuzz cases (`0` SHA-256 mismatches) | `REPRODUCED` | P1–P4 cumulative | Any digest mismatch / leak | `1k+2.5k+0.5k+5k` |
| `CL-18` | Real TGN bitwise determinism (`1/2/4/8/16`w: all `0.0`) | `REPRODUCED` | **P5 added** → P8 scoped | Non-zero diff same CPU | Apple M4, `torch==2.12.0`, 1-thr |
| `CL-19` | Serialized real-TGN `16,200 pred/s`; spawn `1,064–3,336 ms` | `REPRODUCED` | **P5 added** | Unexplained `>2×` shift | `phase5/real_tgn_scaling.json` |
| `CL-20` | CI metrics (append-only `0` retries, catch-up, `WAL→0`, `BP=1.0`) | `REPRODUCED` | **P4 added** | Append-only retry / leak | `phase4/ci_metrics.json` |
| `CL-21` | `10`-trial warmed `ggb` vs `per_read` (`4`w): `1.32× [1.27, 2.12]` | `REPRODUCED` | **P7 added** | Overlapping CIs | `37,062` vs `26,583 pred/s` |
| `CL-22` | `5,000`-op soak (`stale=0, mismatches=0, WAL→0, 0.0279→0.0282 ms`) | `REPRODUCED` | **P6 added** → P7 repro×2 | Drift or mismatch | Resolved P5 `N=87` noise |
| `CL-23` | `8×50` live-epoch monotonicity + exact receipt epoch (`10/10`) | `REPRODUCED` | P6 → **P7 harness fixed** | Live epoch regression | `mc8x50_fixed_10x.json` |
| `CL-24` | Repair-policy cross on Wiki `600` (`0.97 ms/0 upd` vs `2.71 ms/29 upd`) | `REPRODUCED` | **P6 added** | Equal/higher updates | `phase6_closure.json` |
| `CL-25` | `A1` (`2.4×` un-warmed loss) & `A2` (nbr-only blocked) | `REPRODUCED` | P6 → **P8 disclosed** | `A2` passes stale nbr | `9,782` vs `23,554 pred/s` |
| `CL-26` | Zero PyTorch non-writable warnings (`delta=0.0`, `writeable=False`) | `REPRODUCED` | **P7 added** | Warning or mutation | `b1_readonly_fix.json` |
| `CL-27` | Clean-dir package repro (`69 passed`, `0` overwrites, `0` local paths) | `REPRODUCED` | P7 → P8 → P9 → **P10** | Failure/overwrite/path | `test_agy_phase8.py` + clean run |
| `CL-28` | Zero regression on original suite (`34` tests, flag off) | `REPRODUCED` | P5 → **P7 exact count** | Any original test fails | `32` unit + `2` crash-matrix |

### 3.3 Phase 8–10 New Claims (`CL-29`–`CL-41`)

| CL-ID | Claim (short) | Status | Phase Added | Falsifier | Notes |
|---|---|---|---|---|---|
| `CL-29` | Warmed `ggb` `1–16`w + real-TGN `wShare` (`4`w `0.92`, `16`w `0.40/0.26`) | `REPRODUCED` | **P8** | `ggb` ties `pr` at `16`w | `16`w `34,400` vs `14,415` (`2.39×`) |
| `CL-30` | Affected-frac breakeven (`4`w, `5` trials): `0%` `1.95×` → `75%` `1.04×` → `100%` `0.99×` | `REPRODUCED` | **P8** | Non-overlap loss at `50%` | Breakeven `~75%–85%` |
| `CL-31` | MOOC density reversal (`50.0% → 24.0% → 37.7%` median aff) | `REPRODUCED` | **P8** | Contradicts density | Exact match on rerun |
| `CL-32` | Synthetic 3-type `edge_type` + absence cutoff fix | `REPRODUCED` | **P9** | Cross-type leak / bad refill | `tests/test_agy_phase9.py` |
| `CL-33` | GRU causal ablation (`L2=0.6117` vs `0.0`) + Wiki `600` bitwise erasure | `REPRODUCED` | **P9** | Post-repair mem mismatch | `2` nodes changed, `0` mismatches |
| `CL-34` | Realistic next-event taint: Wiki `7.1–7.5%` vs MOOC `70.6–71.8%` (`p90 91–98%`) | `REPRODUCED` | **P9** | Wiki taint `>75%` | Before TGN-A attention |
| `CL-35` | Disjoint late-slice density checks (same CSVs; no 3rd external dataset) | `REPRODUCED` | **P9** | 3rd benchmark flips | Wiki `1.4%`, MOOC `18.4%` |
| `CL-36` | Proper TGN-A (`172`-dim, `4`-head MHA, `8` ep) `val_ap=0.9092` | `REPRODUCED` | **P10** | `val_ap` regresses | `0/20` AP unchanged (`gap=0.2037`) |
| `CL-37` | **Endpoint-only validator FAILS on TGN-A; `neighbor_mem_tokens` fixes it** | `REPRODUCED` | **P10** | Extended misses stale | `wikipedia-0000596`, `diff=2.92e-6` |
| `CL-38` | `50`-distinct-pair TGN-A scaling (`1–16`w, `490/500` avoided, `0` stale) | `REPRODUCED` | **P10** | Any stale or `<ggb` | `16`w `13,814` vs `7,767` (`1.78×`) |
| `CL-39` | TGN-A storage–latency (`H=120`) + crash-after-`COMMIT` (`rc=137`, `0/0`) | `REPRODUCED` | **P10** | Non-zero post-crash diff | Wiki `1.17–1.58` vs `3.58 ms` |
| `CL-40` | Atomic node deletion (`node 198`, `7` edges within `H`, `0/0/0` mm) | `REPRODUCED` | **P10** | Any mismatch on survivors | Zero new invariants within `H` |
| `CL-41` | TGN-A attention taint: Wiki `6.7→6.9%`, MOOC `73.9→92.1%` (`p90 100%`) | `REPRODUCED` | **P10** | MOOC attn taint `<75%` | Destroys MOOC `per_read` win |

### 3.4 Claims Still `AUTHOR-REPORTED`

| CL-ID | Claim | Missing Artifact / Verification Needed |
|---|---|---|
| `CL-05` | Study A `600`-event slice (`final_heldout.jsonl`, `55.5%` paired / `55.1%` ratio Wiki saving, `0` mismatches) | Not yet re-verified with standalone oracle (`agy_phase8_verify_study_b.py` parameterized for `max_events=600`). |

### 3.5 Retracted / Superseded Claims
- *"`H`, not stream length, drives the MOOC crossover"* — **RETRACTED in Phase 8** (`CL-31`); both window position/density and `H` interact through causal-cone affected fraction.
- *"Endpoint-only read-set validation suffices for TGNs"* — **FALSIFIED & SUPERSEDED in Phase 10** (`CL-37`); unsound once the scorer attends over neighbor memories.
- *"`global_gen` collapses `7.85×` at `16`w purely from retry amplification"* — **SUPERSEDED in Phase 8** (`CL-29`); un-warmed unbatched artifact; warmed `16`w gap is `2.39×` vs `global_gen_batched` (`3.48×` vs unbatched), with coordinator/IPC dominating `60%–74%` of wall time.
- *"`Run 1: per_read 36.0k vs batched 25.0k`"* and *"`32 passed in 11.37s`"* (as cited to `soak_and_multiconn.json`) — **REMOVED in Phase 8** (absent from cited JSONs).
- *"The model is a full TGN (multi-hop)"* — **NARROWED in Phase 9, UPGRADED to `L=1` TGN-A in Phase 10** (`L>=2` remains out of scope).
- *"`edge_type` is a validated dimension on real data"* — **DROPPED in Phase 8, REINSTATED on synthetic 3-type fixture only in Phase 9** (`CL-32`).

---

## Section 4: Things That Changed Direction — The Turning Points

| # | Turning Point | Before | What Was Found | After | Phase | Effect on Paper |
|---|---|---|---|---|---|---|
| **1** | **MOOC `600` vs `1,200` confound** | Ambiguous contradiction across Study A vs B | First isolated `H` doubling (`120→240`); Phase 8 proved density dropped **`50% → 24% → 37.7%`** | Causal-cone affected fraction (density × `H`) drives crossover | P1→P3→**P8** | **Strengthens** (honest causal explanation) |
| **2** | **Shared-helper oracle (`D2`)** | Assumed Study A/B oracle was independent | `replay.py` imported `build_neighbors_from_events` | Built standalone `agy_oracle.py`; verified all `3,000` Study B rows (`0.0` AP diff) + `36` bitwise | P1→**P8** | **Strengthens** (eliminated Reviewer 1's #1 blocker) |
| **3** | **`during_commit` pre-`COMMIT` mislabel (`D1`)** | `crash_matrix` `15/15 old_valid` treated as mid-`COMMIT` | Hook fired pre-`COMMIT` | Added true async `SIGKILL` straddling `COMMIT` (`7/9`, `0` invalid) | P1→**P3** | **Strengthens** |
| **4** | **`42%` inline oracle in `cProfile`** | `per_read` timing included test-only `dumb_score` | `cProfile` exposed 42% test overhead | Separated production path from deferred verification (`85.2k pred/s`) | P4→**P5** | **Strengthens** |
| **5** | **`global_gen` `16`w collapse & batching** | Un-warmed `1,693` vs `13,286` (`7.85×`) claimed algorithmic | Warmed `ggb` hit `14,415` vs `pr 34,400` (`2.39×`); `wShare=0.40/0.26` | Qualified: retry avoidance + IPC saturation; `1–8`w algorithmic | P5→**P8** | **Strengthens** (defensible claim) |
| **6** | **`all_affected` `2.4×` slowdown** | Vaguely called "validation overhead" | `phase6_closure.json` showed `9,782` vs `23,554 pred/s` | Disclosed in Abstract + `5`-trial breakeven (`~75%–85%`) | P6→**P8** | **Weakens scope / strengthens honesty** |
| **7** | **`delete_with_cas` thread-safety bug** | `SELECT` outside `_writer_lock` | `sqlite3.InterfaceError` under `8` threads | Locked reads; replay/hooks stay outside | **P6** | **Strengthens** |
| **8** | **`mc8x50` harness bug** | Historical receipt `epoch=1` mixed into live `view_epoch` | Failed `3/7` reruns | Separated live `view_epoch` from receipt replay (`10/10` pass) | P6→**P7** | **Strengthens** |
| **9** | **Archive overwrite hazard** | Appendix scripts overwrote `phase3/c1_async_commit.json` | Reviewer rerun flipped `7/9 → 6/10` | Restored SHA-256 + `_safe_out.py` across 12 scripts (`test_agy_phase8`) | **P8** | **Strengthens** (reproducibility) |
| **10** | **`edge_type` dead field + absence cutoff bug** | Ignored in `_raw_neighbors()`; cutoff stayed pinned on append | Found while building 3-type fixture | Native `edge_type` filtering + cutoff fix in `validate_read_set()` | P8→**P9** | **Strengthens** |
| **11** | **1-hop predictor → Proper TGN-A (`172`-dim)** | `172→8`, `epochs=1`, parameter-free 1-hop average | Graph ML cold review flagged non-TGN model & `94/100` AP flatness | `4`-head MHA over neighbor memories, `val_ap=0.9092`, `0/20` AP flat | P9→**P10** | **Majorly strengthens** |
| **12** | **Endpoint-only validator FAILS on TGN-A** | Assumed endpoint memories + topology sufficed | Natural `wikipedia-0000596` stale score (`diff=2.92e-6`) slipped past | Extended `AttnReadSet` (`neighbor_mem_tokens`) blocks stale read | **P10** | **Strongest scientific finding** |

---

## Section 5: What Is True Now — Final Evidence State

1. **Exact crash-durable erasure baseline (`CL-01`–`CL-10`):** On single-host SQLite (`WAL`, `synchronous=FULL`) with frozen models and fixed logical budget `B`, atomic transactions prevent stale post-crash resurrection (`60/60` crash matrix + `16/16` async `COMMIT`-straddling kills + TGN-A crash-after-`COMMIT` exit `137`, all `0` invalid). Study B (`3,000/3,000` rows, `1,200` events) matches a standalone replay oracle with **`0.0` AP diff** and **`36/36` live bitwise checks**. On sparse Wikipedia (`H=240`, medium `B`), `sparse_selective_value` runs `4.18×` faster at p95 than `periodic_replay` and uses `49.2%` paired (`48.8%` ratio) less generous-budget repair storage; on dense MOOC (`H=240`, medium `B`), `periodic_replay` wins both p50 and p95 (`15.84/16.11` vs `17.48/18.15 ms`).
2. **Concurrent view-based serving (`CL-13`–`CL-30`, `CL-34`, `CL-38`, `CL-41`):** Exhaustive model checking (`1,354` / `90` / `5,363` / `2,301` states, `0` violations), `9,000` fuzz cases (`0` mismatches), a `5,000`-op soak (`0` drift, `WAL → 0 B`), and `10/10` multi-connection monotonicity hold. Optimistic per-read validation avoids `500/500` unrelated retries on alternating `2`-pair queries (`1.32× [1.27, 2.12]` warmed ratio at `4`w) and `490/500` (`98%`) retries on `50` distinct real TGN-A pairs (`1.78×` at `16`w). **Crucial caveat:** gains vanish past `~75%–85%` affected queries (`2.4×` un-warmed loss at `100%`), and under TGN-A attention MOOC next-event taint jumps to **`92.1%` (`100%` p90)** — so optimistic validation wins on sparse graphs (Wikipedia `6.9%`) and **loses on hub-heavy graphs (MOOC)**.
3. **Proper TGN-A & read-set soundness (`CL-36`, `CL-37`, `CL-39`):** Full `172`-dim `4`-head TGN-A (`val_ap=0.9092`) proves **endpoint-only read-set validation is UNSOUND** when scorers attend over neighbor memories (`wikipedia-0000596`, `diff=2.92e-6`); adding `neighbor_mem_tokens` (`AttnReadSet`) restores **I1**. Bitwise `0.0` determinism holds across `1–16` spawned workers on `torch==2.12.0`, Apple M4, single-thread CPU.
4. **Atomic node deletion within `H` (`CL-40`):** Erasing an active node (`node 198`, `7` edges within `H=120`) + DB reopen matches replay that never saw the node bitwise (`0/0/0` mismatches), requiring zero new invariants beyond `I1`–`I10`.
5. **Honest scope:** Single-host, single-writer, SQLite `WAL` + `synchronous=FULL`, frozen `L=1` GRU + `4`-head attention TGN-A, two bipartite datasets (`wikipedia`, `mooc`), synthetic 3-type `edge_type`, single-thread CPU determinism (`torch==2.12.0`, Apple M4).

---

## Section 6: What Is Still Open or Narrowed

- **Unresolved scientific questions:** (1) Third standard unipartite TGN benchmark (Reddit/GDELT/Twitter — offline-unavailable); (2) real-data heterogeneous `edge_type` at scale; (3) multi-hop `L>=2` temporal graph attention (`O(k^L)` receptive-field invalidation); (4) real-TGN concurrency on full-length (`>=50k` events) slices & `1,200`-event MOOC; (5) multi-host / distributed-writer replication; (6) continuous model retraining; (7) SSD power-loss fsync behavior; (8) Linux/x86/GPU determinism; (9) coordinator IPC ceiling past `8`w on lightweight scorers; (10) `CL-05` (Study A `600`-event slice) standalone-oracle rerun.
- **Documented limitations (not fixed):** `ConcurrentErasureService.append()` does not yet call `validate_append_event()` and disagrees with `canonicalize_events()` on self-loops; `candidate_list_hash` is unused in `_raw_neighbors()`; historical node deletions predating `H` require full rebuild; `94/100` & `96/100` Study B single deletions don't move aggregate AP (`tgn_attn.py` flips to `0/20` on the last-50 probe slice); LateGraph is an un-refereed CS224W repo; Study B Table 1 used the earlier `feature_dim=8`, `epochs=2` model.
- **Open design decisions carried forward:** Worker pool transport (`spawn` + pickle vs shared-memory zero-copy for `10^6`-node graphs), catch-up cap (`max_catchup_events`), window advancement rule, admission cap (`max_pinned_bytes`), retry bound / fallback to global epoch, and request batching/coalescing.
- **Do-not-claim list (20 items, `README_SUBMISSION.md`):** Physical disk/flash erasure; legal/GDPR compliance; training-weight erasure; approximate unlearning; whole-store rollback; prediction retraction; multi-host / distributed writer; continuous training; cross-connection network order; universal thresholds from two slices; cross-platform determinism; speedup beyond measured worker range; wall-clock ratios without non-overlapping CIs; `L>=2` multi-hop attention; real-data heterogeneous `edge_type`; third external unipartite benchmark; historical node deletions predating `H` / mutable node features; cached embeddings/memory pools/feature stores/`candidate_list_hash`; `per_read_attn` wins above ~`75%` taint; GPU/Linux/SSD fsync/full-length `>=50k` streams.

---

## Section 7: The Journey in One Page — What the Paper Is Now

**What the paper claims today.** For a single-host, single-writer SQLite (`WAL`, `synchronous=FULL`) service running a frozen TGN-A (`172`-dim features, GRU memory, `4`-head temporal graph attention over 1-hop neighbor memories), one atomic transaction guarantees crash-durable exact post-deployment edge (and in-window node) erasure under a fixed logical repair budget `B`, matching standalone replay bitwise across `SIGKILL` recovery (`60/60` matrix + `16/16` async `COMMIT` kills + `3,000/3,000` Study B rows + `36/36` live bitwise checks). Selective repair delivers large wins on sparse histories (`4.18×` p95 speedup, `49.2%` paired storage saving on Wikipedia) while periodic replay wins on dense MOOC (`H=240`), governed by causal-cone affected fraction. An opt-in OCC-style concurrent serving extension achieves bitwise equality on Apple M4 single-thread CPU (`torch==2.12.0`), requires extending the read set with **`neighbor_mem_tokens`** to remain sound under TGN-A attention (`CL-37`), and avoids `98%` of retries on sparse `50`-pair Wikipedia queries (`1.78×` at `16`w) while losing on hub-heavy MOOC (`92.1%` next-event taint, `100%` p90).

**What the paper is NOT.** Not a new concurrency primitive, not a multi-hop (`L>=2`) GNN serving framework, not a distributed or multi-host system, not physical disk erasure or legal compliance, not training-weight unlearning, and not validated beyond two truncated bipartite datasets (`wikipedia`, `mooc`).

**Strongest finding.** **Endpoint-only read-set validation fails naturally on a real TGN-A (`wikipedia-0000596`, `CL-37`)**, silently publishing a stale score (`diff=2.92e-6`) because attended neighbor memories mutated while endpoint memories did not. That discovery — paired with the minimal `neighbor_mem_tokens` fix, the MOOC `92.1%` attention taint inflation (`CL-41`), and the `0.0` AP standalone-oracle Study B verification (`CL-01`) — emerged directly from listening honestly to two cold external reviews instead of defending prior drafts.

**What remains weakest.** Two truncated bipartite datasets (no Reddit/GDELT/Twitter offline), MOOC hub-heavy taint pushing `per_read_attn` past breakeven, un-refereed LateGraph baseline, and the `append()` `validate_append_event()` gap.

**Venue & readiness.** Both independent cold reviewers rated **Novelty `2/4`**. With Phase 10's TGN-A upgrade and `neighbor_mem_tokens` soundness discovery, the paper belongs at a **systems/ML workshop or short/demo track** — **NOT** a top full-length systems or Graph ML conference.

**Final call: `SUBMIT` (strong systems/ML workshop or short/demo paper).** Smallest remaining optional polish before camera-ready: (1) call `validate_append_event()` inside `ConcurrentErasureService.append()`; (2) rerun `agy_phase8_verify_study_b.py` for `max_events=600` to upgrade `CL-05`; (3) double-check anonymization (`Anonymous Authors`) if submitting double-blind.

# AGY Phase 3 Final Report — Process-Based Study, Continuous Ingestion, C1 Resolution & Scaled Confound Sweep

**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (`12/12 OK`).  
**Phase 2 snapshot:** `run/agy_out/phase3/phase2_snapshot.sha256` (`15` files).  
**Oracle AST independence:** `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']` (**zero `erasure.*` imports**).

---

## 1. Phase 2 Verification (Part A)
- `experiments.agy_model_check_p2`: **`P2_MC_BYTE_IDENTICAL=YES`** (`diff -u` empty).
- `pytest tests/test_agy_phase2.py -q`: **`7 passed in 7.60s`** (exit `0`).
- All Phase 2 claims re-verified from archived raw JSON/JSONL (`run/agy_out/phase2/a3_verification.txt`):
  - MOOC medium `reconstruct` paired delta `ss - sv = +1.305 ms [+0.535, +2.158]` (`sv` faster: `12.663 → 11.358 ms` mean; `15.95 → 14.71 ms` median).
  - MOOC recent stratum (`n=51`, flagged underpowered): `periodic_replay` p50 `15.76 [6.17, 15.85]` (bimodal step from `ckpt_interval=40`) vs `sparse_selective_value` `6.45 [6.36, 6.58]`.
  - Wikipedia generous storage saving: Study B paired mean **`49.2% [47.9%, 50.5%]`** vs ratio-of-means **`48.8%`** (`82,652` vs `161,295 B`); Study A paired mean **`55.5% [54.6%, 56.4%]`**. (Ratio-of-means weights larger-byte requests slightly more than unweighted per-request mean percentage.)
  - `BrokenBarrierError` fix confirmed real (serialized lock deadlocked barrier expecting `workers+1` arrivals); no assertions weakened.
  - `test_agy_phase2.py` edit confirmed real AST improvement (original substring check matched `"erasure.replay"` inside `agy_oracle.py`'s docstring, not an import!).

---

## 2. Process-Based Matched Study (`run/agy_out/phase3/process_study.json`)
- **Architecture:** Option B (macOS-safe `multiprocessing` **`spawn`** pool, `workers=2` and `workers=4`, pure NumPy worker scoring, immutable views cached by `(head, epoch)` per worker process; coordinator owns single ordered publication gate and validates content-addressed per-node tokens). **GIL caveat REMOVED for worker-side scoring.**
- `spawn` startup measured separately: `91.3 ms` (`2` workers) / `80.3 ms` (`4` workers).

| Workers | Workload | Policy | N | Goodput (pred/s) | Total (ms) | Retries/Pred | Avoided | Stale | Spawn (ms) | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | `alternating` | `serialized` | 1000 | 111751 | 8.95 | 0.00 | 0 | 0 | 91.3 | REPRODUCED |
| 2 | `alternating` | `global_gen` | 1000 | 65313 | 15.31 | 1.00 | 0 | 0 | 91.3 | REPRODUCED |
| 2 | `alternating` | **`per_read`** | 1000 | **71418** | **14.00** | **0.50** | **500** | **0** | 91.3 | REPRODUCED |
| 2 | `alternating` | `unsafe_no_val` | 1000 | 104209 | 9.60 | 0.00 | 0 | **500** | 91.3 | REPRODUCED |
| 4 | `alternating` | `serialized` | 1000 | 93888 | 10.65 | 0.00 | 0 | 0 | 80.3 | REPRODUCED |
| 4 | `alternating` | `global_gen` | 1000 | 87287 | 11.46 | 1.00 | 0 | 0 | 80.3 | REPRODUCED |
| 4 | `alternating` | **`per_read`** | 1000 | **93246** | **10.72** | **0.50** | **500** | **0** | 80.3 | REPRODUCED |
| 4 | `alternating` | `unsafe_no_val` | 1000 | 141412 | 7.07 | 0.00 | 0 | **500** | 80.3 | REPRODUCED |
| 4 | `no_deletion` | `serialized` | 1000 | 83881 | 11.92 | 0.00 | 0 | 0 | 80.3 | REPRODUCED |
| 4 | `no_deletion` | `global_gen` | 1000 | 133427 | 7.49 | 0.00 | 0 | 0 | 80.3 | REPRODUCED |
| 4 | `no_deletion` | **`per_read`** | 1000 | **128815** | **7.76** | 0.00 | 0 | **0** | 80.3 | REPRODUCED |
| 4 | `no_deletion` | `unsafe_no_val` | 1000 | 135767 | 7.37 | 0.00 | 0 | 0 | 80.3 | REPRODUCED |

- **Thread vs process takeaway:** In Phase 2 threads, `per_read` avoided `500/500` unrelated retries with `0` stale releases (`p95 = 1.131 [1.113,1.164]` vs `global_gen 1.259 [1.222,1.294]`) but was GIL-bound. With `4` spawned OS processes, `per_read` achieves **`128,815` pred/s (`1.54×` real speedup over 1-process `serialized`)** on `no_deletion`, **`+6.8%` higher goodput than `global_gen`** on `alternating`, **`500/500` unrelated retries avoided**, and **`0` stale releases** (vs **`500/1,000` stale** in `unsafe_no_val`).

---

## 3. Phase 6 Continuous Ingestion (Implemented Behind `continuous_ingestion=True`)
Implemented in `src/erasure/concurrency.py` (default `False` — fixed-head contract unchanged):
- **Contract update:** `append()` advances **only `W`** (not `e`); `delete_with_cas()` advances **only `e`** (not `W`). Every successful prediction tagged `(W, e)` equals oracle replay through `W` with `D_e` omitted.
- **CAS + bounded suffix catch-up:** `delete_with_cas()` captures `(cap_head, cap_epoch)`, computes candidate off-read-path, replays newly appended suffix `(cap_head, cur_head]` (restarting if `len(suffix) > max_catchup_events`), and performs a SQLite commit-time CAS check on `(head_position == cur_head, active_epoch == cap_epoch)`.
- **Window eligibility (`A-ELIG-1`):** Accept-time eligibility + payload-free tombstones; logs `late_commit_older_anchor`.
- **Bounded history pinning + admission backpressure:** Rejects new predictions with `status="backpressure", score=None` when live pinned bytes would exceed `max_pinned_bytes` (never evicting pinned views).
- **Tests (`tests/test_agy_phase3.py`):** **`5/5 passed in 2.69s`** (flag-off rejection, append-advances-`W`-only, append-during-repair + CAS-conflict catch-up, catch-up backlog restart, admission backpressure preserving pinned view, **`500`-case randomized append+delete+recover full-state SHA-256 fuzzing with `0` mismatches**).
- **Model checker (`run/agy_out/phase3/model_check_p3.json`):**
  - `p6_full_append_delete_no_cas_bug`: `5,363` states, **`467` `P6-no-lost-append` violations**.
  - `p6_full_append_delete_cas`: `5,363` states, **`0` violations**, `672` unrelated retries avoided, **`passed: true`**.

---

## 4. Scaled Controlled MOOC Confound Sweep (`run/agy_out/phase3/confound_scaled/confound_scaled.json`)
`ckpt=40`, `medium=2.5×`, **`N=100`/cell** (2,000-resample bootstrap 95% CIs, `0` mismatches):

| Cell | Policy | N | p50 [95% CI] (ms) | p95 [95% CI] (ms) | Updates [95% CI] | MM |
|---|---|---:|---|---|---|---:|
| `mooc_len600_H120` | `periodic_replay` | 100 | 9.57 [9.41, 9.75] | 10.51 [10.38, 10.65] | 118.6 [109.0, 125.8] | 0 |
| `mooc_len600_H120` | `sparse_selective_value` | 100 | 11.11 [10.95, 11.31] | 11.94 [11.79, 12.00] | 109.2 [99.3, 117.6] | 0 |
| `mooc_len1200_H120` | `periodic_replay` | 100 | 8.50 [8.39, 8.58] | 9.36 [9.25, 9.49] | 93.4 [86.2, 99.8] | 0 |
| `mooc_len1200_H120` | **`sparse_selective_value`** | 100 | **6.10 [5.77, 6.47]** | 9.95 [9.49, 10.16] | **62.1 [55.1, 69.0]** | 0 |
| `mooc_len1200_H240` | **`periodic_replay`** | 100 | **16.32 [16.24, 16.47]** | **17.07 [16.90, 17.46]** | 203.0 [187.0, 217.0] | 0 |
| `mooc_len1200_H240` | `sparse_selective_value` | 100 | 17.84 [16.97, 18.40] | 19.29 [19.06, 20.48] | 167.5 [151.2, 182.9] | 0 |

**Conclusion (non-overlapping 95% CIs):** On the exact same `1,200`-event MOOC stream, doubling **`H` from `120` → `240`** flipped `sparse_selective_value` from a **statistically separated p50 win (`6.10 [5.77,6.47]` vs `8.50 [8.39,8.58]`)** to a **statistically separated loss on both p50 (`17.84 [16.97,18.40]` vs `16.32 [16.24,16.47]`) and p95 (`19.29 [19.06,20.48]` vs `17.07 [16.90,17.46]`)**.

---

## 5. C1 & C2 Resolution
- **C1 (`during_commit`) — PATCHED** via standalone async subprocess experiment (`experiments/agy_c1_async_commit.py`, `run/agy_out/phase3/c1_async_commit.json`): **`16` trials, `old_valid = 7`, `new_valid = 9`, `invalid_count = 0`, `passed = true`**! Both sides of the SQLite `COMMIT`/fsync boundary verified against standalone `agy_oracle` full-state SHA-256 digests with clean deletion containment.
- **C2 (`replay.py` shared helpers) — ACCEPTED (documented):** Original Study A/B JSONL outputs remain preserved as historical evidence verified with `replay.py` (which shares `build_neighbors_from_events` & `kernel`). Every Phase 1/2/3 AGY test, fuzz run (`3,000+` cases total across fixed-head + continuous ingestion), process study, and async commit trial used standalone `src/erasure/agy_oracle.py`.

---

## 6. Phase 6 Acceptance Verdict
| Condition | Status | Evidence |
|---|---|---|
| Process-based matched study passes with `0` stale releases | **PASS** | `process_study.json` (`n=1,000`/cell, `2` & `4` spawned workers, `stale=0`) |
| Continuous ingestion passes all tests, fuzz, & model checker | **PASS** | `test_agy_phase3.py` (`5/5`, `500`-case fuzz `0` mismatches), `model_check_p3.json` (`5,363` states `0` violations) |
| Invariants `I1–I10` directly tested under both modes | **PASS** | Fixed-head (`test_agy_concurrency`, `test_agy_phase2`) + continuous (`test_agy_phase3`) |
| Named fault points + true async mid-`COMMIT` pass | **PASS** | `crash_matrix.json` (`60/60`) + `c1_async_commit.json` (`7 old / 9 new / 0 invalid`) |
| `C1` & `C2` resolved | **PASS** | `C1` PATCHED; `C2` ACCEPTED with standalone-oracle table |
| Confound sweep scaled with CIs | **PASS** | `confound_scaled.json` (`N=100`/cell, non-overlapping 95% CIs) |
| Metric gaps filled | **PASS** | Phase 2 `scaled_study.json` + Phase 3 `process_study.json` |

**OVERALL VERDICT: `PASS` within the stated single-host, single-writer, SQLite process-crash model** (not claimed production-ready for multi-host, physical erasure, or training-weight unlearning).

---

## 7. Updated Risk Register & Open Decisions
- **Process-worker crash semantics:** Worker crash does not corrupt durable state (coordinator owns SQLite writer and gate).
- **Spawn overhead (`80–91 ms`):** Amortized cleanly by persistent worker pool; unacceptable for one-shot per-request spawning.
- **View transfer cost:** Cached per `(head, epoch)` inside workers; consider `multiprocessing.shared_memory` for graphs `> 10k` nodes.
- **CAS contention & catch-up starvation:** Bounded by `max_catchup_events` + `max_retries`; under sustained write bursts exceeding catch-up rate, serialize deletes behind a brief write barrier.
- **Backpressure rejection rate:** Tunable via `max_pinned_bytes`; never evict pinned views.
- **WAL growth under continuous appends:** Bound via periodic `PRAGMA wal_checkpoint(PASSIVE)` / `(TRUNCATE)` during idle windows.
- **MacOS `fork`-with-threads hazard:** Avoided cleanly by using `spawn`.

## 8. Remaining Reproduction Commands
```bash
PYTHONPATH=src:. python3 -m experiments.agy_model_check_p3
PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase3.py -q
PYTHONPATH=src:. python3 -m experiments.agy_process_study
PYTHONPATH=src:. python3 -m experiments.agy_c1_async_commit
PYTHONPATH=src:. python3 -m experiments.agy_confound_p3
```

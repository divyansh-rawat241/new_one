# AGY Phase 5 Final Report — Real Frozen PyTorch TGN Integration, 42% Oracle Overhead Separation, 1/2/4/8/16 Scaling Knee & Handoff Package

**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (**`12/12 OK`**).  
**Phase 4 snapshot:** `run/agy_out/phase5/phase4_snapshot.sha256` (`12` files).  
**Oracle AST independence:** `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']` (**zero `erasure.*` imports**).  
**Stop boundary:** Phase 5 complete. **No further milestone implemented.**

---

## 1. Phase 4 Verification (Part A)
- **Original checksums:** `12/12 OK` (`run/agy_out/original_sha256.txt`).
- **Phase 3 snapshot:** `13/14 OK` (the single modified file is `docs/agy_review.md`, where the Phase 4 section was appended; every Phase 3 code/JSON/report artifact is byte-identical).
- **Phase 2 snapshot (13/15 explained):** only `docs/agy_review.md` (Phases 3–4 appended) and `src/erasure/concurrency.py` (flag-gated `continuous_ingestion=True`) changed.
- **Edit audit:** confirmed zero weakened assertions in Phase 4 (`test_agy_phase3.py` replaced hard-coded `3000 B` with `int(v0.byte_size * 1.5)` so retaining 2 views actually triggers backpressure).

---

## 2. Oracle Overhead Diagnosis (Part B — `run/agy_out/phase5/prod_profile.json`)
In Phase 4's `cProfile`, **`11 ms (42%)` of `26 ms`** was the inline `dumb_score()` oracle check inside the coordinator loop (a test artifact, NOT production cost). Separating verification into a deferred post-run pass (4 spawned workers, `n=2,000`, NumPy surrogate):

| Policy | Prod Path (NO inline oracle) | Val Only | Deferred Verify | Avoided | Stale (post-verify) |
|---|---:|---:|---:|---:|---:|
| `per_read` | **`23.47 ms` (`85,226` pred/s)** | `3.85 ms` | `9.64 ms` | `1,000` | **`0`** |
| `unsafe_no_val` | `7.88 ms` (`253,823` pred/s) | `0.12 ms` | `9.81 ms` | `0` | **`1,000`** |

- **Fresh production `cProfile` (NO inline oracle):** `posix.read` = **`8 ms (33%)`**, `_pickle.loads` = `3 ms`, `posix.write` = `2 ms`, token validation `all(...)` = **`~1 ms` (`~0.0005 ms/req`)**. Pipe IPC serialization/deserialization—NOT validation—dominates the coordinator.
- **Stale count parity:** deferred verification matches inline verification exactly (`per_read=0`, `unsafe_no_val=1,000`).

---

## 3. Real Frozen PyTorch TGN Integration & 1/2/4/8/16 Scaling Knee (`run/agy_out/phase5/real_tgn_scaling.json`)
- **Audit finding:** Phases 1–4 concurrency studies used the lightweight NumPy `ToyKernel` surrogate. Phase 5 replaces it with the **real trained `FrozenTGNKernel`** (`TimeEncoder`, message MLP, `GRUCell`, neighbor-aware MLP `LinkScorer`) trained on real SNAP JODIE **Wikipedia (`600` events, `224` nodes, `val_ap = 0.8643`)**.
- **Cross-process bitwise determinism (`torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`):**  
  `max_diff` across spawned worker counts = **`{1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}`** (bitwise `0.0`!).
- **Serialized 1-process real TGN baseline (`n=1,000`):** **`16,200` pred/s** (`61.73 ms`, `stale=0`).
- **Matched study (`n=1,000`/cell, `alternating`, production path — NO inline oracle, post-run verification):**

| Workers | Policy | Steady (pred/s) | Speedup vs Ser | Retries/Pred | Avoided | Stale | Spawn+Load (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `global_gen` | 5,069 | 0.31× | 1.00 | 0 | 0 | 1,064 |
| 1 | `per_read` | 9,373 | 0.58× | 0.50 | 500 | 0 | 1,064 |
| 1 | `unsafe_no_val` | 12,678 | 0.78× | 0.00 | 0 | 500 | 1,064 |
| 2 | `global_gen` | 12,636 | 0.78× | 1.00 | 0 | 0 | 1,100 |
| 2 | `per_read` | 20,699 | 1.28× | 0.50 | 500 | 0 | 1,100 |
| 2 | `unsafe_no_val` | 30,321 | 1.87× | 0.00 | 0 | 500 | 1,100 |
| **4 (KNEE)** | `global_gen` | 13,800 | 0.85× | 1.00 | 0 | 0 | 1,247 |
| **4 (KNEE)** | **`per_read`** | **28,724** | **1.77×** | **0.50** | **500** | **0** | 1,247 |
| **4 (KNEE)** | `unsafe_no_val` | 41,671 | 2.57× | 0.00 | 0 | 500 | 1,247 |
| 8 | `global_gen` | 9,052 | 0.56× | 1.00 | 0 | 0 | 1,812 |
| 8 | `per_read` | 15,578 | 0.96× | 0.50 | 500 | 0 | 1,812 |
| 16 | `global_gen` | 1,693 | 0.10× | 1.00 | 0 | 0 | 3,336 |
| 16 | `per_read` | 13,286 | 0.82× | 0.50 | 500 | 0 | 3,336 |

- **Headline discovery:** With **real PyTorch TGN scoring**, the `per_read` advantage over `global_gen` **GROWS dramatically** (compared to `+20.8%` on the NumPy surrogate):
  - At the **4-worker scaling knee** on the 10-core Apple M4, **`per_read` delivers `2.08×` the goodput of `global_gen` (`28,724` vs `13,800` pred/s) and `1.77×` over the 1-process serialized baseline (`16,200` pred/s)** with **`500/500` unrelated retries avoided and `0` stale releases** (vs `500/1,000` stale in `unsafe_no_val`)!
  - Past `4` workers (`8` and `16`), OS process oversubscription + PyTorch/IPC contention degrades throughput sharply, and `global_gen`'s retry wave collapses to `1,693` pred/s at `16` workers (`7.85×` slower than `per_read`!).
- **Spawn+PyTorch-load cost (reported separately):** `1,064 ms` (`1`w) → `1,247 ms` (`4`w) → `3,336 ms` (`16`w). Persistent worker pools are essential.
- **Minor warning noted:** PyTorch emitted `UserWarning: The given NumPy array is not writable` because read-only (`write=False`) arrays were passed straight to `torch.from_numpy`; copy before tensor conversion if silencing warnings without relaxing view immutability.

---

## 4. End-to-End Regression, Multi-Connection Contract & Durability Soak
- **Original regression suite (default flag disabled):** `pytest tests/test_toy_oracle.py tests/test_store_budget.py tests/test_replay_service.py tests/test_tgn_pipeline.py tests/test_interleaved_lifecycle.py -q` → **`32 passed in 11.37s`** (`0` regressions).
- **Multi-connection ordering contract (`run/agy_out/phase5/soak_and_multiconn.json`):**
  - `conn_A_epochs = [0, 1, 2]` (monotonic `True`), `conn_B_epochs = [1, 2]` (monotonic `True`), cross-connection retry of `req-cross-1` returns **`already-committed-same-id`**. `passed: true`.
- **Short durability soak (`200` mixed ops: `71` appends, `42` deletes, `87` preds, `5` crashes+recover+GC+`wal_checkpoint(TRUNCATE)`):**
  - **`stale = 0`, `digest_mismatches = 0`**, `containment_clean = true` at every recovery.
  - `pred_p50_early_ms = 0.034 ms`, `pred_p50_late_ms = 0.041 ms` (no severe drift).
  - `wal_peak_bytes = 1,219,552 B` → **`wal_end_bytes = 0 B`** after checkpoint; `pinned_peak_bytes = 6,256 B`.

---

## 5. Final Handoff Package (Part I)

### Preserved Artifacts & Checksums
```bash
shasum -a 256 -c run/agy_out/original_sha256.txt          # 12/12 OK (baseline submission)
shasum -a 256 -c run/agy_out/phase5/phase4_snapshot.sha256 # Phase 4 snapshot
```

### Decision & Assumption Log
- `A-GIL-1`: Python thread studies evaluate ordering/retry avoidance; real multi-core throughput claims use `spawn` OS worker pools.
- `A-ELIG-1`: Continuous ingestion adopts accept-time eligibility + payload-free tombstones (`16 B/delete`, excluded from `B`).
- `A-WIKI-1`: `data/wikipedia.csv` holds the first `65,588` chronological lines of SNAP JODIE; benchmarks read complete `600`- or `1,200`-event prefixes.
- `A-ORACLE-1`: Exact bitwise equality (`0.0`) holds under fixed single-threaded CPU execution (`torch==2.12.0`, `numpy==2.4.6`).
- `C1`: Original `during_commit` hook fires pre-`COMMIT`; patched separately with genuine async `SIGKILL` (`7 old_valid / 9 new_valid / 0 invalid`).
- `C2`: Original Study A/B used `replay.py` (shared helpers); all AGY Phase 1–5 tests, `9,000` fuzz cases, process studies, and async commit trials use standalone `agy_oracle.py` (or independent chronological PyTorch replay loop for real TGN).

### Paper-Ready Abstract & Novelty Summary
> We study exact event erasure in frozen Temporal Graph Networks under a fixed repair storage budget and a single-host, single-writer SQLite (`WAL`, `synchronous=FULL`) process-crash model. Deleting an interaction row fails when stale checkpoints resurrect derived node memories after a crash; repairing in RAM before committing creates an erasure gap on `SIGKILL`. We design an atomic deletion and recovery protocol coupling event removal, immutable content-addressed shard fragments, manifest retirement, epoch advancement, payload-free tombstones, and idempotent receipts, plus a concurrent view-based serving extension with per-read content-addressed validation and CAS-guarded continuous ingestion. Building on LateGraph's selective TGN memory repair, we show on real SNAP JODIE Wikipedia (`435` nodes, `1,200` events, `H=240`) that sparse selective repair achieves **`4.03–4.50 ms` p95 (`3.7–4.2×` faster than replay/journal)** and **`48.8%` lower generous-budget storage**, while on dense MOOC (`173` nodes, `H=240`) periodic replay wins both median and tail (`15.84 / 16.11 ms` vs `16.29 / 18.17 ms`). With real frozen PyTorch TGN scoring across `4` spawned OS worker processes, per-read validation achieves **`28,724` pred/s (`2.08×` over global-epoch validation, `1.77×` over serialized)** with **`0` stale releases** and bitwise determinism (`0.0` diff across `1–16` workers). Guarantees apply strictly to application-visible serving and recovery state; physical disk erasure, training-weight unlearning, multi-host replication, backups, and legal compliance are outside scope.

### Student Onboarding (First Day & First Week)
- **Day 1:** Run `shasum -a 256 -c run/agy_out/original_sha256.txt`, `PYTHONPATH=src:. python3 -m erasure.cli demo --db run/demo_check.sqlite --policy sparse_selective`, read `docs/agy_review.md` and `run/agy_out/phase5/phase5_report.md`, and run `pytest tests/test_agy_concurrency.py tests/test_agy_phase2.py tests/test_agy_phase3.py tests/test_agy_phase4.py -q`.
- **Week 1 goal:** Silence the PyTorch non-writable NumPy warning via `.copy()` before `torch.from_numpy` and benchmark `multiprocessing.shared_memory` for view transfer on `>10k`-node graphs.
- **Never do:** Never overwrite `run/archive_original/`; never use `time.sleep` in race tests; never share production/oracle helpers; never claim physical erasure, compliance, or multi-host safety.

---

## 6. Phase 5 Acceptance Verdict
| Exit Criterion | Status |
|---|---|
| Phase 4 outputs verified; zero tests weakened | **PASS** |
| 42% oracle overhead separated from production path | **PASS** (`prod_profile.json`) |
| Real frozen PyTorch TGN integrated & `0.0` cross-process determinism | **PASS** (`real_tgn_scaling.json`) |
| Worker scaling `1/2/4/8/16` reported with knee identified (`4` workers) | **PASS** (`2.08×` vs `global_gen`, `1.77×` vs serialized) |
| Original system regression (`32/32` tests pass with flag disabled) | **PASS** |
| Multi-connection ordering contract & `200`-op durability soak (`0` stale / `0` mismatches) | **PASS** (`soak_and_multiconn.json`) |
| Confound power statement (`N=100` = `83.3%` of `H=120`) documented | **PASS** |
| Handoff package complete | **PASS** |

**OVERALL VERDICT: `PASS` (all Phase 5 exit criteria satisfied within single-host, single-writer, SQLite `WAL` + `synchronous=FULL` process-crash semantics).**  
**Explicitly out of scope:** multi-host / distributed writers, continuous training / weight updates, approximate unlearning, physical disk-page erasure, legal compliance, external backups, and previously emitted predictions.

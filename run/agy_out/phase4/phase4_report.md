# AGY Phase 4 Final Report — Hardened Process Scaling, Continuous-Ingestion Metrics, 5,000-Case Fuzz & Production-Readiness Assessment

**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (`12/12 OK`).  
**Phase 3 snapshot:** `run/agy_out/phase4/phase3_snapshot.sha256` (`14` files).  
**Oracle AST independence:** `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']` (**zero `erasure.*` imports**).  
**Stop boundary:** Phase 4 complete. **No Phase 5 code implemented.**

---

## 1. Phase 3 Verification & Edit Audit (Part A)
- **Checksums:** `original_sha256.txt` **`12/12 OK`**. `phase2_snapshot.sha256`: `13/15 OK`; the exact 2 expected changes are `docs/agy_review.md` (Phase 3 appended) and `src/erasure/concurrency.py` (flag-gated `continuous_ingestion=True`).
- **A4 Edit Audit (confirming zero weakened tests):**
  1. `src/erasure/concurrency.py` (6 edits): added flag-gated `append()`, `delete_with_cas()`, backpressure cap, and counters; fixed-head default unchanged.
  2. `tests/test_agy_phase3.py` (1 edit): replaced hard-coded `max_pinned_bytes=3000` (larger than 2 tiny ~850 B fixture views) with `int(v0.byte_size * 1.5)` so retaining `v0 + v1` actually exercises backpressure. Strengthened, not weakened.
  3. `experiments/agy_process_study.py` (3 edits): initialized `_WORKER_WEIGHTS` in coordinator for `serialized` baseline and passed `init_views` into `_init_spawn_worker` so every spawned worker deterministically caches both immutable views. No assertions relaxed.
  4. Zero results from any failed run leaked into `phase3_report.md`.

---

## 2. Hardened Process-Based Study (`run/agy_out/phase4/process_scaling.json`)
- **Fixes applied (B1):** Full cache key **`(head, epoch, model_hash, config_hash)`**, bounded LRU (`cap=4`), worker-side NumPy `write=False` immutability, coordinator always validates returned tokens against its authoritative active view (never worker cache). Tested in `test_cross_process_cache_key_immutability_and_stale_rejection`.
- **View transfer:** `2,232 B/worker` on view install; **`0 B/pred`** on cache hit.

| Workers | Policy | Steady (pred/s) | Cold (pred/s) | Val (ms) | Retries/Pred | Avoided | Stale | Spawn (ms) | View Install (B) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `global_gen` | 41078 | 14805 | 0.40 | 1.00 | 0 | 0 | 86.4 | 2232 |
| 1 | `per_read` | 48923 | 15713 | 5.76 | 0.50 | 1000 | 0 | 86.4 | 2232 |
| 2 | `global_gen` | 65150 | 19137 | 0.39 | 1.00 | 0 | 0 | 73.8 | 4464 |
| 2 | `per_read` | 72551 | 19728 | 5.18 | 0.50 | 1000 | 0 | 73.8 | 4464 |
| 4 | `global_gen` | 89622 | 19580 | 0.41 | 1.00 | 0 | 0 | 79.8 | 8928 |
| 4 | `per_read` | 76062 | 18846 | 9.83 | 0.50 | 1000 | 0 | 79.8 | 8928 |
| 8 | `global_gen` | 90005 | 15493 | 0.56 | 1.00 | 0 | 0 | 106.9 | 17856 |
| 8 | **`per_read`** | **108757** | **15967** | 5.16 | **0.50** | **1000** | **0** | 106.9 | 17856 |

- **Coordinator `cProfile` (4 workers, `per_read`, `26 ms` total for `n=2,000`):** `11 ms (42%)` in inline `dumb_score()` oracle check, `4 ms` in `posix.read`, `2 ms` in `_pickle.loads`, `~1 ms` in `all(...)` token validation (~`0.0005 ms/req`). True bottleneck in the test harness was the inline oracle check + pickle IPC, NOT token validation.
- **Scaling knee:** Steady-state `per_read` climbs from `48.9k` (`1`w) → `72.6k` (`2`w) → `108.8k` (`8`w, **`2.22×`**, `+20.8%` vs `global_gen`), while cold-start peaks at `2–4` workers (`~19.7k` pred/s) because `spawn` (`73.8–106.9 ms`) dominates short batches.

---

## 3. Continuous-Ingestion Metric Gaps Closed (`run/agy_out/phase4/ci_metrics.json`)
- **Append-only `W`-advance:** Unrelated `(8,9)` query across append `(0,1)` published with **`retries=0`, `view_head=21, view_epoch=0`, `exact_match_oracle=true`**, `read_set_size=4`. *(Note: `retry_avoided_on_append_only=0` because `global_changed` compares `epoch`, not `head`; an append advances `W` only.)*
- **Catch-up burst sweep (`max_catchup_events=4`):**
  - `low` (`1` event): `applied=1, restarts=0, delete_to_ack=1.24 ms, gate_hold=0.0019 ms`
  - `medium` (`3` events): `applied=3, restarts=0, delete_to_ack=2.11 ms, gate_hold=0.0019 ms`
  - `high` (`8` events > cap `4`): **`restarts=1, delete_to_ack=3.91 ms, gate_hold=0.0014 ms`, exact commit preserved**
- **Time series (`e0` pinned across 4 interleaved append+delete steps):**
  - `logical_repair_B`: `1336 → 1034 → 1124 → 1214 B` (strictly under `B`)
  - `tombstone_bytes` (excluded from `B`): `0 → 16 → 32 → 48 B`
  - `peak_pinned_bytes`: `7040 → 7168 → 7176 → 7184 B`
  - `wal_bytes`: `123,632 → 391,432 B` → **`0 B` after `PRAGMA wal_checkpoint(TRUNCATE)`**
  - `anchor_cut_intact = 0`, **`containment_clean = true`** at every step.
- **Backpressure (`200` rejected probes):** `rejection_rate=1.0`, **`rejected_p50=0.0026 ms`, `rejected_p95=0.0028 ms`**, `score=None`.

---

## 4. Confound Sweep Power Statement (Part D)
For `H=120`, there are **only `120` eligible positions** in the entire deletion window. `N=100` without replacement already samples **`83.3%` of the finite population**; `N=1,000` without replacement is mathematically impossible at `H=120`. Therefore:
- The `p50` conclusion is strongly powered (non-overlapping 2,000-resample 95% CIs at `N=100`: `mooc_len1200_H120` `6.10 [5.77,6.47]` vs `8.50 [8.39,8.58]`; `mooc_len1200_H240` `16.32 [16.24,16.47]` vs `17.84 [16.97,18.40]`).
- `p95` claims at `N=100` are directional only (`H=240` CIs separate cleanly: `[16.90,17.46]` vs `[19.06,20.48]`). No `p99` is reported from `N=100`.

---

## 5. Scaled 5,000-Case Fuzz & Continuous-Ingestion Crash Model Checker (Part E)
- **`tests/test_agy_phase4.py`: `3/3 passed in 14.73s`**, including **`5,000` stratified cases (`500` × `10` categories):** `single_delete`, `multi_delete`, `receipt_evict_retry`, `crash_recover_gc`, `out_of_window`, `invalid_target`, `append_only`, `append_delete`, `append_delete_crash_recover`, `double_crash` — **`0` SHA-256 full-state digest mismatches, `0` containment leaks**. *(Total across Phases 1–4: `9,000` full-state fuzz cases, `0` mismatches.)*
- **`experiments/agy_model_check_p4.py` (`run/agy_out/phase4/model_check_p4.json`):**
  - `p4_ci_crash_recovery_no_cas_bug`: `2,321` states, `984` crash recoveries, **`345` `P6-no-lost-append-on-crash` violations**.
  - `p4_ci_crash_recovery_cas`: **`2,301` states, `974` crash recoveries, `0` violations, `passed: true`**.

---

## 6. Production-Readiness Assessment (Part H)

### Scope Table
| Dimension | Status | Justification |
|---|---|---|
| Single-host, single-writer, SQLite `WAL` + `synchronous=FULL` process crash | **IN-SCOPE** | `60/60` crash matrix + `16/16` async `COMMIT` kills (`7 old / 9 new / 0 invalid`). |
| Continuous ingestion under single host (`continuous_ingestion=True`) | **IN-SCOPE** | `5/5` P6 tests + `5,000`-case fuzz + `2,301`-state crash/recovery model check. |
| Process-based read workers under single host (`spawn` pool) | **IN-SCOPE** | `1/2/4/8` workers verified, full cache key, read-only views, `0` stale. |
| Multi-host / distributed writer | **OUT-OF-SCOPE** | Deferred; requires consensus & distributed snapshot protocol. |
| Continuous training / weight updates / approximate unlearning | **OUT-OF-SCOPE** | Frozen weights only. |
| Physical disk-page erasure / legal compliance / backups / emitted scores | **OUT-OF-SCOPE** | Application-visible serving & recovery contract only. |

### Residual Risks & Open Decisions
- **Residual risks:** coordinator pickle IPC & inline audit overhead, `spawn` startup (`74–107 ms`, amortized only for long-lived pools), view transfer scaling for `>10k` nodes (consider `shared_memory`), CAS contention under sustained write bursts, WAL growth without periodic `wal_checkpoint`, bounded model-checker state space (`2,301–5,363` states), historical C2 shared-helper oracle for Study A/B.
- **Recommended defaults:** `spawn` pool with `(head, epoch, model_hash, config_hash)` cache key; accept-time eligibility + payload-free tombstones (`A-ELIG-1`); bounded suffix catch-up (`max_catchup_events` tuned per arrival rate); explicit `backpressure`/`retry_exhausted` returning `score=None`; defer multi-host and continuous training until required.

### Phase 5 Decision
| Criterion | Status |
|---|---|
| Phase 3 verified, zero tests weakened | **PASS** |
| Hardened process study (`1/2/4/8`, cache key, `cProfile`, `0` stale) | **PASS** |
| Continuous-ingestion metrics closed | **PASS** |
| Confound sweep finite-population power statement accepted | **PASS** |
| 5,000-case fuzz + crash model checker (`0` violations) | **PASS** |
| Remaining `AUTHOR-REPORTED` claims reconciled (`12/12` originals OK) | **PASS** |
| Invariant matrix & production-readiness scope documented | **PASS** |

**VERDICT: `PASS` — Phase 4 complete.** *(Potential Phase 5 scope: integrate `PinnedView` + `tombstones` + `spawn` pool into main CLI service on full `157k`–`412k` JODIE streams with `shared_memory`. Not implemented.)*

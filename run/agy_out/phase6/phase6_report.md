# AGY Phase 6 Final Report — Submission Audit, Adversarial Review & Manuscript Package

**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (**`12/12 OK`**).  
**Phase 5 snapshot:** `run/agy_out/phase6/phase5_snapshot.sha256` (`11` files).  
**Stop boundary:** End of implementation & audit. **No multi-host, continuous training, or further milestones started.**

---

## 1. Phase 5 Verification & Cross-Phase Consistency
- **Checksums:** `original_sha256.txt` `12/12 OK`; `phase4_snapshot.sha256` `11/12 OK` (only `docs/agy_review.md` appended in Phase 5).
- **Cross-phase consistency explicitly reconciled:**
  1. *Surrogate vs Real TGN throughput:* Phase 4's **`108,757` pred/s** (`8`w) measured the lightweight NumPy surrogate; Phase 5's **`28,724` pred/s** (`4`w knee) measured the **real frozen PyTorch `FrozenTGNKernel`**. The paper must never compare them directly—cite Phase 5 for real TGN throughput and Phase 4 for surrogate protocol scaling.
  2. *Dataset slice difference:* Original Study B used `1,200` events (`435` Wikipedia / `173` MOOC nodes) for repair/storage benchmarking; Phase 5 real TGN concurrency used `600` Wikipedia events (`224` nodes, `val_ap=0.8643`). Present as two distinct experiments with exact slice counts.
  3. *Real bug caught & fixed in Phase 6:* `delete_with_cas()` originally performed initial `SELECT` queries outside `self._writer_lock` on the shared `sqlite3.Connection`, triggering `sqlite3.InterfaceError` under `8` concurrent threads. Wrapped those reads inside `self._writer_lock` (keeping replay & hooks outside the lock); verified with `8×50` passing and `test_agy_phase3.py` `5/5 passed in 2.45s`.

---

## 2. Evidence Gaps Closed (`run/agy_out/phase6/phase6_closure.json`)
- **Extended durability soak (`5,000` ops, `1.54s`):** `747` appends, `331` deletes, `3,922` preds, `10` crash+recover+GC+`TRUNCATE` cycles → **`stale=0`, `digest_mismatches=0`, `containment_clean=true`**, `WAL` peak `4.17 MB` → **`0 B`**, `pinned_peak=58,328 B`. **`p50_early = 0.0279 ms [0.0278, 0.0281]` → `p50_late = 0.0282 ms [0.0281, 0.0284]`**, `p95_early = 0.0361 ms` → `p95_late = 0.0357 ms`. *(Resolves Phase 5's `0.034 → 0.041 ms`: that was `N=87` small-sample noise, not drift!)*
- **Expanded multi-connection test (`8` connections × `50` ops = `400` total):** **`all_connections_monotonic: true`**, `out_of_window_verified: 8`, `cross_conn_shared_req_verified: 8`, **`passed: true`**. *(Cross-connection delivery order remains explicitly outside the contract.)*
- **Repair-policy cross (real Wikipedia `600`):** `sparse_selective` **`0.97 ms` (`0` updates)** vs `periodic_replay` **`2.71 ms` (`29` updates)**, identical `46,026 B` repair storage.
- **Spawn amortization:** Long-lived pools amortize PyTorch spawn+load (`1,064–3,336 ms`) across thousands of predictions; excluded from steady-state per-request latency and always reported separately.
- **Confound power confirmed:** At `H=120`, only `120` eligible positions exist (`N=100` = `83.3%` of finite population). `p50` is strongly powered with non-overlapping 95% CIs; `p95` is directional; no `p99` is claimed from `N=100`. *Falsifier:* if a larger-window rerun reverses `H=120` vs `H=240`, the claim fails.
- **`global_gen_batched` control (`4`w, `n=1,000`, real PyTorch TGN):** `retries_per_pred` is **100% deterministic**: on `alternating`, `global_gen=1.00`, `global_gen_batched=1.00`, **`per_read=0.50` (`500/500` unrelated avoided, `0` stale)**. Wall-clock burst latency on macOS `spawn` pools shows wide run-to-run jitter (`Run 1: per_read 36.0k vs batched 25.0k pred/s`; `Run 2: batched 16.2k vs per_read 8.1k pred/s`)—**lead with deterministic retry counts, not single-run wall-clock ratios!**

---

## 3. Adversarial Audit
| Attack | Target Claim | Result | Verdict |
|---|---|---|---|
| **C1:** `100%`-affected workload (`all_affected`) | `per_read` avoids retries vs `global_gen` | `per_read` retries `1.00` (`0` avoided) == `global_gen_batched` `1.00`; pays validation overhead when zero queries are unaffected. | **NARROWED** — claim applies strictly when unaffected queries exist. |
| **C2:** Neighbor-only change with unchanged memory token | Zero stale releases for `per_read` | Blocked cleanly: `attack_blocked=true`, `rejection_causes=["neighborhood"]`, `memory_unchanged=true`. | **SURVIVES** |
| **C3:** Cross-process determinism (`1/2/4/8/16` workers) | Bitwise `0.0` score equality | `{1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}` on fixed single-thread CPU PyTorch (`torch==2.12.0`, Apple M4). | **SURVIVES** (single-host CPU config only) |
| **C4:** Regression suite with extension flag disabled | Zero regression | `32 passed in 11.37s`; original archived checksums `12/12 OK`. | **SURVIVES** |
| **C5:** Single-run wall-clock burst variance (`global_gen_batched` vs `per_read`) | `per_read` always faster wall-clock | Run-to-run macOS `spawn` jitter reversed single-run throughput between two trials while `retries_per_pred` stayed invariant (`0.50` vs `1.00`). | **NARROWED** — lead with retry avoidance & operation counts; report repeated runs for wall-clock claims. |

---

## 4. Manuscript Package (Submission Skeleton)
- **Title options:**
  1. *The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget* **(Recommended)**
  2. *Crash-Durable Exact Event Erasure and Optimistic Serving for Frozen Temporal Graph Networks*
  3. *Storage–Latency Trade-Offs for Crash-Safe Event Erasure in Temporal Graph Networks*
- **Abstract (186 words):** Temporal Graph Networks (TGNs) fold historical interactions into mutable node memories, so deleting an event row fails when stale checkpoints resurrect its influence after a crash. We present a crash-durable exact erasure protocol for frozen TGNs under a single-host, single-writer SQLite (`WAL`, `synchronous=FULL`) fault model and a fixed logical repair storage budget `B`. One atomic transaction deletes active rows, publishes content-addressed shard fragments, retires incompatible manifests, advances the deletion epoch, records payload-free tombstones, and persists an idempotent receipt. Building on LateGraph's selective memory repair, we evaluate five durability-matched policies on chronological SNAP JODIE Wikipedia (`435` nodes) and MOOC (`173` nodes) streams, achieving zero observed mismatches across tested cases and `60/60` crash-matrix trials plus `16/16` async `COMMIT` kills. On sparse Wikipedia (`H=240`, medium budget), sparse selective repair runs `3.7–4.2×` faster at p95 than replay and a rolling-journal adaptation, using `48.8%` less generous-budget storage; on dense MOOC (`H=240`), periodic full replay wins both median and tail. For concurrent serving, per-read content-addressed validation eliminates stale publications and avoids `500/500` unrelated retries on alternating queries. Physical erasure, training-weight unlearning, multi-host replication, and legal compliance are outside scope.
- **Contributions:** (1) Atomic crash-durable erasure & recovery contract (`store.py`, `service.py`, `crash_matrix.json`, `c1_async_commit.json`); (2) Budget-matched empirical trade-off on real Wikipedia & MOOC (`submission_results.jsonl`, `confound_scaled.json`); (3) Value-aware work-per-byte checkpoint eviction (`sparse_selective_value`, paired delta `+1.305 ms [+0.535, +2.158]` on MOOC medium reconstruction); (4) Concurrent view-based serving with per-read content-addressed tokens, payload-free tombstones, and CAS-guarded continuous ingestion (`concurrency.py`, `9,000` fuzz cases, `model_check_p4.json`).
- **Threats to validity:** Two dataset prefixes (`600`/`1,200` events); single-host SQLite model; macOS `spawn` startup & single-run wall-clock variance; historical C2 shared-helper oracle on Study A/B; workload-dependent `per_read` advantage.
- **Related-work positioning:** Explicitly attributes selective TGN memory repair to **LateGraph**; contrasts against **Noria**, **OCC** (Kung & Robinson), **RCU/seqlock**, **Snapshot Isolation**, **DBSP/Differential Dataflow**, **Dynamic GNN unlearning**, and **CQRS/event sourcing**.

---

## 5. Final Tables & Figures Map
| Artifact | Content | Data Source | Status |
|---|---|---|---|
| Table 1 | Original baseline storage/latency/recovery (`N=100`/cell) | `run/archive_original/submission_results.jsonl` | Ready (`n=100` OK for p50/p95) |
| Table 2 | Controlled MOOC confound sweep (`H=120` vs `H=240`, 95% CIs) | `run/agy_out/phase3/confound_scaled/confound_scaled.json` | Ready (p50 powered; p95 directional) |
| Table 3 | Real TGN worker scaling `1/2/4/8/16` + determinism | `run/agy_out/phase5/real_tgn_scaling.json` | Ready (lead with retry counts) |
| Table 4 | Repair-policy cross + `global_gen_batched` + `all_affected` | `run/agy_out/phase6/phase6_closure.json` | Ready |
| Table 5 | Crash matrix (`60/60`) + async `COMMIT` (`7 old / 9 new / 0 invalid`) | `crash_matrix.json`, `c1_async_commit.json` | Ready |
| Table 6 | Extended `5,000`-op soak & `8×50` multi-connection | `run/agy_out/phase6/phase6_closure.json` | Ready |
| Figure 1–2 | Storage vs p95 deletion + recovery (`storage_vs_latency.png`), stage profile (`repair_profile.png`) | `run/figures_submission/` | Generated & visually verified |

---

## 6. Do-Not-Claim List
Never claim: physical disk/flash erasure, legal/GDPR compliance, training-weight erasure, approximate unlearning, whole-store rollback safety, previously emitted prediction retraction, multi-host / distributed-writer safety, continuous training, cross-connection network delivery order, universal threshold from two slices, or guaranteed wall-clock speedup on `100%`-affected workloads or short-lived `spawn` pools.

---

## 7. Submission Checklist & Readiness Decision
| Criterion | Status |
|---|---|
| Phase 5 verified; cross-phase numbers & dataset slices reconciled | **PASS** |
| Repair-policy cross & `global_gen_batched` control reported | **PASS** |
| Extended `5,000`-op soak (`0` stale, `0` drift, `WAL=0 B` post-ckpt) | **PASS** |
| Expanded `8×50` multi-connection test (real thread-safety bug caught & fixed!) | **PASS** |
| Adversarial audit complete (`C1` narrowed, `C2` blocked, `C3` bitwise, `C5` narrowed) | **PASS** |
| Manuscript package, figure/table map, claims ledger, do-not-claim list complete | **PASS** |
| Original archives `12/12 OK` | **PASS** |

**VERDICT: `PASS` — Ready for submission packaging.**  
**Smallest remaining non-blocking polish before camera-ready:** (1) silence PyTorch's non-writable NumPy warning via `.copy()` before `torch.from_numpy`; (2) repeat the `global_gen_batched` vs `per_read` wall-clock burst measurement across 5–10 trials if quoting a wall-clock speedup ratio alongside deterministic retry counts; (3) anonymize local absolute paths in appendix scripts.

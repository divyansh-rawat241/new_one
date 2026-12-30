# Next-Phase Complete Repository & Systems Audit

**Repository:** `tgn-crash-durable-erasure` (`HEAD`: `49e8054`, clean working tree before next-phase edits)  
**Audit environment:** Windows 11 (`10.0.26300`), Intel64 x86_64 (`16` logical CPUs), Python `3.14.5`, `numpy==2.4.4`, `torch==2.16.0+cpu`, `matplotlib==3.11.2`, `pytest==9.2.0`, stdlib `sqlite3==3.50.4`.  
**Data availability note:** `data/mooc.csv` (`41,449,822` B, `411,749` complete 4-feature events) is present locally. `data/wikipedia.csv` is `.gitignore`d (exceeds GitHub's 100 MB limit) and absent in this checkout; no network fetch is attempted. Preserved directories (`run/archive_original/`, `run/agy_out/phase{2..10}/`, `run/agy_out/phase11_remediation/`) are untouched.

> **Status note (post-remediation):** Sections 1–8 below record the **pre-fix audit baseline** (before next-phase edits). The inconsistencies and gaps found there were subsequently addressed: README/README_SUBMISSION test and policy counts were reconciled to the actual `198 collected tests across 25 files` and `5 durable policies`; `tests/conftest.py` added marker classification and missing-`wikipedia.csv` skips; POSIX-only `SIGKILL`/`selectors` paths in `demo.py`/`crash_matrix.py`/`agy_c1_async_commit.py` now use `src/erasure/_proc.py` cross-platform helpers; `query_feat_digest` validation was unified fail-closed across all three validators; `store.py` enforces `PRAGMA recursive_triggers=ON` and `verify_budget_accounting()` checks raw bytes plus all `*_count` columns; endpoint omission in `MultiHopAttnReadSet`/`AttnReadSet` fails closed; and the `L=2` recursive attention + hierarchical exact validation was implemented and evaluated (see `docs/next_phase_results.md`). `data/wikipedia.csv` remains absent offline, and true parent-sent `SIGKILL` (`rc=-9`) tests in `agy_phase11_gate3_unified.py` remain POSIX-only.

---

## 1. Existing Architecture & End-to-End Execution Flow

The repository implements a single-host, single-writer, CPU-first Python / PyTorch / SQLite (`WAL`, `synchronous=FULL`, `foreign_keys=ON`) service for exact post-deployment event erasure in frozen Temporal Graph Networks under a fixed logical repair byte budget `B`:

```text
Event ingestion (append)
  → validate_append_event() (strict (timestamp, event_id), finite ts, no self-loops, bounds)
  → Pre-event NodeState lookup (u, v) → kernel.transition(ev, pre_u, pre_v) → (new_u, new_v)
  → Optional anchor rollover (anchor_cut <= max(0, W - H), gated by _cas_anchor_limits)
  → SQLite write transaction: insert events + incidence (+ dense journal entry if dense_journal),
    write optional periodic checkpoint & head manifest (content-addressed shard fragments),
    enforce_budget() (GC orphans → prune expired receipts → evict checkpoints FIFO/value →
    evict oldest journal entries → evict oldest receipts / drop head_manifest), hard <= B check
  → Install immutable COW PinnedView (update 1–2 dirty shards & 2 node tokens)

Deletion request (delete / delete_with_cas)
  → Idempotency receipt lookup → tombstone source-of-truth lookup (ConcurrentErasureService)
  → Window eligibility check: max(0, W - H) < p <= W (accept-time for delete_with_cas)
  → Dependency discovery & candidate repair (policy-specific planner; events intact until COMMIT)
  → (delete_with_cas only) bounded suffix catch-up + CAS check on (head_position, active_epoch)
  → Single atomic SQLite transaction: delete events/incidence, write payload-free tombstones,
    update/prune dense journal (prune >= earliest_pos on ANY fallback), publish new head manifest,
    retire non-anchor manifests with cut >= earliest_pos, GC orphan fragments, write receipt,
    advance active_epoch, enforce_budget() + hard <= B check (ROLLBACK on BudgetInfeasibleError)
  → Post-COMMIT view install under OrderedPublicationGate (writer-preference)
  → Fail-closed _degraded = True on post-COMMIT install failure until recover()

Recovery (recover)
  → Verify full ServiceConfig compatibility (model_id, codec, dims, policy, H, B, shard_size,
    top_k, checkpoint_interval, anchor_rollover_chunk, work_limit, retry_ttl_epochs,
    journal_index_enabled, config_hash)
  → Load head manifest iff !replay_on_restart & valid & cut==head & epoch==active_epoch
  → Else load newest valid checkpoint <= head_position (or mandatory anchor) and replay tail
  → Rebuild immutable PinnedView (with persisted edge_type and tombstones) from SQLite

Concurrent prediction (predict)
  → Pin immutable active PinnedView (zero raw SQLite reads; admission backpressure if capped)
  → Score via ReadTrackingProxy (ToyKernel/FrozenTGNKernel) or score_with_attn (ProperFrozenTGNKernel)
  → Acquire OrderedPublicationGate (reader), validate tokens against current _active_view
    (global_gen checks (head, epoch); per_read checks node, neighborhood/absence, and for
    TGN-A neighbor_mem_tokens at attn_tau=1.0 default)
  → Enforce per-connection live-epoch monotonicity via bounded LRU _conn_max_epoch; retry on miss
```

### Key Source Modules (`src/erasure/`)
- `types.py`: Shared dataclasses (`Event`, `NodeState`, `NeighborEntry`, `ServiceConfig`, `Receipt`, `RepairMetrics`), byte constants, `DURABLE_POLICIES` (5 policies), exceptions.
- `events.py`: `canonicalize_events()`, `validate_append_event()`, eligibility bounds, `build_neighbors_from_events()`.
- `checkpoints.py`: Immutable binary node-shard codec (`<IIII` header + float32 memories + float64 timestamps), SHA-256 content hashing.
- `store.py`: Single SQLite `WAL` + `synchronous=FULL` schema (`events` with `edge_type`, `tombstones`, `incidence`, `fragments`, `manifests`, `manifest_fragments`, `service_state`, `deletion_receipts`, `journal_entries`, `journal_index`, `model_blobs`), schema migrations, budget accounting (`measure_budget()`, `enforce_budget()`), O(C+F) value-based checkpoint eviction, containment audit (`audit_containment_tables()`).
- `service.py`: Serialized `ErasureService` implementing `create_or_open()`, `recover()`, `append()`, `delete()`, `predict()`, `snapshot_state()`.
- `concurrency.py`: Unified `ConcurrentErasureService` over the exact same `SQLiteStore` schema with copy-on-write `PinnedView`, `ReadTrackingProxy`, `OrderedPublicationGate`, `append()`, `delete()`, `delete_with_cas()`, `AttnReadSet` validation, bounded `_conn_max_epoch` LRU, and `audit_deletion_containment()`.
- `selective.py`: Forward affected-node scan + two-phase iterative topological DAG resolution (`_resolve_iterative`) with safe checkpoint reuse and `work_limit` replay fallback.
- `replay.py`: Legacy shared-helper replay oracle (`replay_oracle`), `compare_states()`, `plan_full_replay()`.
- `journal.py`: LateGraph-style dense rolling journal adaptation with completeness, epoch, and post-timestamp integrity checks (`journal_gap`, `journal_corrupt_epoch`, `journal_corrupt_timestamp`) and replay fallback.
- `tgn.py`: 1-hop parameter-free edge-feature-aggregator `TGNModule` / `FrozenTGNKernel`, CSV audit, bipartite & historical negative sampling, `_to_writable_f32_tensor()`.
- `tgn_attn.py`: Full-feature Rossi et al. 1-hop `L=1` TGN-A (`ProperTGNModule` with `nn.MultiheadAttention` over neighbor memories, `use_attention=False` matched ablation), `AttnReadSet`, `validate_attn_read_set()` (exact default `attn_tau=1.0`; opt-in approximate `attn_tau<1.0`).
- `agy_oracle.py`: Standalone independent `ToyKernel` replay oracle (AST-verified zero `erasure.*` imports).
- `toy.py`, `demo.py`, `cli.py`: Toy kernel/demo stream, resurrection + crash-after-commit vertical slice, CLI.

---

## 2. Implemented Features & Policy Comparison

| Policy | Checkpoint / Repair Layout | Deletion Algorithm | Fallback Behavior |
|---|---|---|---|
| `periodic_replay` | Periodic full snapshots + anchor | Full replay from newest valid checkpoint `< earliest_target` | `budget_replay_on_restart` if head exceeds `B` |
| `sparse_replay` | Content-addressed node-shards (ablation) | Same full replay; reuses identical shard fragments | `budget_replay_on_restart` if head exceeds `B` |
| `dense_journal` | Rolling `(pre_u, pre_v, post_u, post_v)` journal + index | Forward scan from earliest target; recomputes only touching events | `journal_evicted` / `journal_gap` / `journal_corrupt_epoch` / `journal_corrupt_timestamp` / `work_limit` + **atomic prune `>= earliest_pos`** |
| `sparse_selective` | Content-addressed shards, FIFO checkpoint eviction | Forward affected scan + two-phase iterative DAG repair reusing safe checkpoints/old head | `missing_head_manifest` / `work_limit` |
| `sparse_selective_value` | Same shard layout, value-aware eviction (`work_saved / freed_unique_bytes`) | Same iterative DAG repair | `missing_head_manifest` / `work_limit` |
| `unsafe_live` | Demo control only | Updates live memory without retiring/updating stale checkpoint manifest | Intentionally resurrects deleted events on restart |

**Concurrent serving policies (`ConcurrentErasureService`):** `serialized`, `global_gen`, `per_read` (exact OCC over `ReadSet` / `AttnReadSet`), `unsafe_no_val` (demo control). `global_gen_batched` exists in the multi-process experiment harnesses (`experiments/agy_phase{7,8}_*.py`).

---

## 3. Mathematical & Correctness Invariants

| ID | Invariant | Enforced By |
|---|---|---|
| **I1** | Published score at `(W, e)` equals independent replay through `W` omitting `D_e` | `ReadTrackingProxy` / `AttnReadSet` (`attn_tau=1.0`) + gate validation |
| **I2** | Per-connection live prediction/commit epochs non-decreasing; idempotent retry returns original receipt epoch | Bounded LRU `_conn_max_epoch` + receipt lookup |
| **I3** | No prediction tagged with new epoch publishes during commit-to-install gap | Split SQLite commit and gated view install |
| **I4** | Pinned view immutability | Read-only NumPy shards (`write=False`) + `_to_writable_f32_tensor()` copy |
| **I5** | Committed logical repair bytes `<= B` across all mutating paths | `enforce_budget()` + pre-COMMIT hard check (`BudgetInfeasibleError` rollback) |
| **I6** | Idempotent deletion surviving receipt eviction | `deletion_receipts` cache + durable payload-free `tombstones(position -> deletion_epoch)` |
| **I7** | Fail-closed after post-COMMIT install failure | `_degraded = True` blocks reads AND all mutations until `recover()` |
| **I8** | Zero raw SQLite reads during `predict()` | Lock-free reads strictly from `PinnedView` |
| **I9** | Deletion containment | `audit_deletion_containment()` across `events`, `incidence`, `journal_entries`, `journal_index`, orphan `fragments`, `_active_view` |
| **I10** | Single-thread deterministic scorer | `use_deterministic_algorithms(True)`, 1 CPU thread, signed `<idII` neighborhood digests |

---

## 4. Baseline Verification Results (Before Any Next-Phase Code Changes)

### 4.1 Archive Checksums (Preserved Untouched)
- `run/agy_out/original_sha256.txt`: `ok_raw=0`, **`ok_after_CRLF_to_LF=12`**, `bad=0`, `miss=0`.
- `run/agy_out/phase11_remediation/sha256.txt`: **`ok_raw=6`** (binary `.pt` models), **`ok_after_CRLF_to_LF=23`** (JSON/JSONL text files), `bad=0`, `miss=0`.
- *Finding:* Zero tampered or corrupted files. Windows git autocrlf converted LF→CRLF on text checkout; recommending `.gitattributes` or `core.autocrlf=false` for cross-OS checksum verification.

### 4.2 Baseline Test Suite (`pytest tests/ --collect-only -q`: **169 collected**)
| Test Group | Result | Notes |
|---|---|---|
| `test_agy_concurrency.py`, `test_agy_phase2.py`, `test_agy_phase3.py` | **23/23 passed** | Incl. `1,000` + `2,500` + `500` fuzz cases verified in `task-111` |
| `test_agy_phase4.py` (2 unit tests) | **2/2 passed** (2.29s) | `test_scaled_fuzz_5000_cases_with_crash_injection` timed out (>100s on Windows NTFS due to 5,000 sequential `WAL` + `synchronous=FULL` DB creates/fsyncs) |
| 16 remaining test files (`task-129`, 141 collected) | **132 passed, 9 failed** (46.98s) | **0 engine correctness failures**: 5 missing `data/wikipedia.csv` (`.gitignore`d), 2 hardcoded POSIX `PYTHONPATH="src:."`, 1 POSIX `selectors.DefaultSelector` on pipe + `signal.SIGKILL`, 1 POSIX `import resource` |
| `test_crash_matrix.py` (2 collected) | **2 failed** (6.22s) | `AttributeError: module 'signal' has no attribute 'SIGKILL'` on Windows (`demo.py:154`, `crash_matrix.py:165`) |

### 4.3 Baseline Model Checkers & Fairness Audits (`run/agy_out/next_phase/`)
- `agy_model_check`: `unsafe_no_validation` 72 viol, `commit_is_visibility_bug` 40 viol, `raw_db_read_bug` 82 viol, **`per_read` 1,354 states / 0 viol / 126 avoided**. (Exact match with documented values.)
- `agy_model_check_p2`: `crash_recovery_fixed_head` **90 states / 0 viol** (`e0=3, e1=35`), `append_interleaving_no_cas_bug` 1 viol, **`append_interleaving_cas` 9 states / 0 viol**.
- `agy_model_check_p3`: no-CAS 467 viol, **CAS 5,363 states / 0 viol / 672 avoided**.
- `agy_model_check_p4`: no-CAS 345 viol (984 recoveries), **CAS 2,301 states / 974 recoveries / 0 viol**.
- `audit_fairness` on preserved `matched_{mooc,wiki}_1200.jsonl`: **PASS** (`1,500` rows each, `0` budget violations, `0` mismatches, `max_score_diff=0.0`).
  - *Audit tooling finding:* Passing `--expected-meta run/agy_out/phase11_remediation/storage/matched_mooc_1200.meta.json` raises `KeyError: 'expected_matrix'` because the Phase 11 `.meta.json` files were written before `expected_matrix` was added to `benchmark.py` (and `oracle_checked` key wasn't populated in those older rows, so `oracle_checked_rows: 0` in the audit JSON even though `total_mismatches: 0` and `max_score_diff: 0.0`).

---

## 5. Mandatory Documentation Consistency Audit

Every inconsistency flagged in the prompt was verified directly against source code and repository artifacts:

1. **Test count & policy count mismatch (`README.md` vs `README_SUBMISSION.md` vs `docs/manuscript.md`):**
   - `README.md` claims **"25 tests"** and **"4 durable policies"** and **"48 crash cases across 4 durable policies"**.
   - `README_SUBMISSION.md` claims **"169 tests"** — **VERIFIED** (`pytest tests/ --collect-only -q` collects exactly **169 tests** across 21 files).
   - `src/erasure/types.py` defines **5** `DURABLE_POLICIES` (`periodic_replay`, `sparse_selective`, `sparse_selective_value`, `sparse_replay`, `dense_journal`).
   - `run/archive_original/crash_matrix.json` has **60** cases across 5 durable policies (`CL-03`).
   - `docs/manuscript.md` line 183 states **"unified regression suite (`98` tests)"** while `CL-27` states **"69 passed"** (from Phase 10, pre-Gate-0/1/2/diverse/N+10) and `cycles_summary.json` records **169 passed**. All three will be reconciled to the verified counts with explicit historical notes.
2. **Older experimental configurations in `docs/report.md`:**
   - `docs/report.md` documents the earlier Study A (`max_events=600`, `feature_dim=8`, `memory_dim=16`, `H=120`, `checkpoint_interval=30`, `value_candidate_interval=15`, `N=40`, `1,200` rows). It is a historical baseline report; `README.md` and `docs/report.md` should clearly mark it as superseded by matched `ci=40`, `1,200`-event Study B / Phase 11 artifacts.
3. **Inconsistent node-deletion claims in `docs/manuscript.md`:**
   - Line 242 (§8.6) says: *"The protocol is strictly 1-hop, edge-deletion-only (node deletions and post-hoc node-feature mutations are unsupported)."*
   - Line 275 (§8.7 / `CL-40`) says: *"Exact atomic node deletion (`CL-40`): Erasing active post-deployment node `198` (`7` incident edges within `H=120`) + close/reopen yields `target_node_zero_memory=true` and `0/0/0` mismatches."*
   - Line 302 (§9) says: *"historical node deletions predating `H` and post-hoc node-feature mutations remain unsupported."*
   - **Ground truth from code:** `delete(req_id, [e_1, ..., e_m])` deletes an arbitrary batch of eligible post-deployment edges atomically in one epoch. Thus **atomic node erasure IS supported whenever every incident edge of the node lies within `H`** (verified by `test_tgna_atomic_node_erasure_matches_never_saw_node_replay`); **historical node deletions with any incident edge predating `H`** (or post-hoc node-feature mutations) remain **unsupported**.
4. **Contradictory `append()` performance bottleneck claims in `docs/manuscript.md`:**
   - §1 (line 22) and §9 (line 298) cite `measure_budget()`'s `events`/`incidence` full-table scan as an **existing** `O(|E|)` bottleneck (`255 ms/append` at 12k Wikipedia, `CL-45`).
   - §8.7 (line 281) states Cycle `N+1` **already fixed** it via `measure_budget(..., include_common_bytes=False)` (`1,500` synthetic 172-dim appends: `0.262 → 0.264 ms`; `2,000` real Wikipedia events: `0.432 → 0.621 ms`).
   - **Ground truth from code (`store.py`, `concurrency.py`, `service.py`):** `include_common_bytes=False` **IS** implemented in `HEAD`. However, `append()` still has residual scaling costs (e.g., `SUM(byte_length)` scans over `fragments`, `manifests`, `deletion_receipts`, and `np.concatenate` copy of all shards in `concurrency.py:1748` on every append when `_cached_memories is None`). We will benchmark post-fix `append()` directly on **12,000 real `data/mooc.csv` events** in the next phase to establish exact ground truth!
5. **`docs/agy_review.md` coverage gap:**
   - `docs/agy_review.md` stops at **Phase 10** (matching `README_SUBMISSION.md`), omitting Phase 11 remediation (`CL-42`–`CL-46`) and Cycles `N+1`–`N+10` (plus the post-Phase-11 barrier `SIGKILL` reruns in `run/agy_out/reruns/pending_resolved/`).
6. **Actual available experiment scripts:**
   - Verified **35** `.py` files under `experiments/` (listed in audit log).
7. **Evidence tags & `CL-01`–`CL-46`:**
   - Study A (`CL-05`) properly remains `AUTHOR-REPORTED`. Preserved `phase11_remediation` artifacts match their SHA-256 checksums (`29/29`).

---

## 6. Deep Correctness & Systems Audit Findings

1. **Oracle scope gap (`src/erasure/agy_oracle.py`):**
   - `agy_oracle.py` has zero `erasure.*` imports (clean!) **but** only implements `ToyKernel`, uses unsigned `<IdII` in `canonical_node_digest()` (fails on negative pre-deployment positions), and omits `edge_type`.
   - `ProperFrozenTGNKernel` tests (`test_agy_phase10.py`, `agy_phase11_*.py`) still reimplement inline replay helpers that call `kernel.transition()`. An independent verifier checking multi-hop attention, negative positions, and `edge_type` strengthens non-circularity.
2. **Budget accounting verification gap (`src/erasure/store.py`):**
   - `measure_budget()` trusts stored `byte_length` columns in `fragments`, `manifests`, `deletion_receipts`, `journal_entries`, plus row count × `JOURNAL_INDEX_ENTRY_BYTES` in `journal_index`. No independent full-recomputation verifier exists that re-measures `LENGTH(state_bytes)`, manifest shard counts, receipt JSON lengths, journal blob lengths, and index row counts from raw SQLite rows to prove the accounting path cannot undercount.
3. **Subtle semantic difference between `ErasureService.delete()` and `ConcurrentErasureService.delete()`:**
   - Mixed batch `[already_deleted_pos, live_pos]`: `ErasureService.delete()` rejects the whole batch (`already_deleted` / `not_found`) without mutating live events; `ConcurrentErasureService.delete()` deletes only the live subset while preserving the original tombstone epoch for already-tombstoned positions.
   - Post-receipt-eviction status: `ErasureService.delete()` looks up `event_id` in `deletion_receipts` (returns `"not_found"` after eviction, still safe/no resurrection); `ConcurrentErasureService.delete()` checks position-keyed `tombstones` (returns `"already-deleted-different-id"` with original epoch).
4. **Residual `append()` scaling cost (`concurrency.py:1748`):**
   - Even with `include_common_bytes=False`, `ConcurrentErasureService.append()` calls `self._active_view._memories.copy()` which triggers `np.concatenate(self._shard_mems)` and copies the entire `(num_nodes, memory_dim)` array on every append, AND `write_snapshot_manifest()` loops over all `num_shards` querying `fragments` / inserting `manifest_fragments` on every append.
5. **Cross-platform Windows portability gaps:**
   - `demo.py`, `crash_matrix.py`, `crash_worker.py`, `agy_c1_async_commit.py`, `agy_phase11_gate3_unified.py` assume POSIX (`signal.SIGKILL`, `selectors.DefaultSelector` on pipes, `import resource`).
   - `test_gate2_unified.py` and `test_interleaved_lifecycle.py` hardcode `PYTHONPATH="src:."` instead of `os.pathsep`.
   - `load_full_feature_dataset()` raises `FileNotFoundError` instead of `DatasetUnavailableError` when a CSV is absent.
6. **Multi-hop (`L >= 2`) TGN-A gap:**
   - `tgn_attn.py` implements only `L=1` 1-hop multi-head temporal attention over neighbor memories. `L=2` in `taint_mitigation_pareto.json` is strictly a **structural causal-taint bound**, NOT an implemented `L=2` TGN-A model or validator.

---

## 7. Selected Research Enhancement for Next Phase

Evaluating Directions A–D against scientific value, novelty relative to 2024–2026 literature, and offline feasibility (`data/mooc.csv` available; no network for external downloads):

- **PRIMARY (Direction A): Actual Multi-Hop (`L=2`) Temporal Graph Attention (`MultiHopTGNModule` / `MultiHopFrozenTGNKernel`) + Exact Multi-Hop `AttnReadSet` & `L=1` vs `L=2` Empirical Study.**
  - *Scientific value:* Directly closes the paper's #1 systems-ML limitation (`L=2` was previously a causal-taint estimate only). Proves experimentally that **1-hop `AttnReadSet` validation (which catches 100% of `L=1` leaks) is UNSOUND for actual `L=2` temporal attention**—emitting silent stale scores even when endpoints, 1-hop neighborhoods, AND 1-hop neighbor memories are all unchanged! Measures actual `L=1` vs `L=2` read-set sizes, validation latency, retry rates, stale leak rates/magnitudes, rank flips, and taint collapse across **real `data/mooc.csv`** (hub-heavy bipartite) AND explicitly-labeled **synthetic sparse community graphs** (sparse regime).
  - *Exactness safety:* Exact mode (`attn_tau=1.0`, full recursive `L`-hop read-set validation) remains the strict default; approximate validation (`tau<1.0` or 1-hop-only) is opt-in and explicitly labeled approximate.
- **SECONDARY (Direction C): Independent Full-Accounting Budget Verifier + Generalized Independent Oracle Check.**
  - Adds a zero-trust `verify_budget_accounting_from_raw_rows()` verifier comparing `measure_budget()` against raw blob/JSON/row measurements across every mutation (`append`, `delete`, `delete_with_cas`, GC, rollover, receipt eviction).
  - Hardens `agy_oracle.py` `canonical_node_digest()` for signed negative pre-deployment positions and `edge_type` (backward-compatible default `"all"`).
- **SECONDARY (Direction D): Post-`N+1` Real `data/mooc.csv` `12,000`-Event Long-Horizon `append()` Scaling Benchmark + Adaptive Policy Predictor Analysis.**
  - Measures actual post-`include_common_bytes=False` `append()` latency scaling on `12,000` real `data/mooc.csv` events (comparing against Phase 11's `0.77 → 58.49 ms` baseline!) and isolates residual scaling costs (e.g., `measure_budget` vs `_memories.copy()` vs `write_snapshot_manifest`).
  - Evaluates a **matched 5-policy + adaptive-selector study** on `data/mooc.csv` (multiple seeds, randomized order, paired bootstrap 95% CIs, effect sizes) checking whether causal affected-node fraction predicts the optimal policy among `periodic_replay`, `sparse_replay`, `dense_journal`, `sparse_selective`, `sparse_selective_value`.
- **Blocked/Deferred (Documented Honestly):** Direction B (downloading a 3rd real unipartite dataset like `CollegeMsg` or `Reddit`) is blocked in the offline environment (no network access; we never substitute synthetic data for real benchmarks). `data/wikipedia.csv` reruns are similarly unavailable in this checkout.

---

## 8. Literature Positioning (2024–2026)

- **Distinguishing peer-reviewed venues from preprints/project repos:**
  - *Peer-reviewed:* Rossi et al. (`TGN`, ICML GRL+ Workshop 2020); Kumar et al. (`JODIE`, KDD 2019); Chen et al. (`GraphEraser`, CCS 2022); Poursafaei et al. (`EdgeBank`/historical negatives, NeurIPS 2022); `STEPS` (spatio-temporal graph unlearning, AAAI 2025); database/systems foundations (`ARIES` TODS 1992, `OCC` TODS 1981, `DBSP` PVLDB 2023, `Noria` OSDI 2018, `Naiad` SOSP 2013, `RCU` PDCS 1998, `Snapshot Isolation` SIGMOD 1995).
  - *Preprints / arXiv (not cited as peer-reviewed):* `Dynamic Graph Unlearning via Gradient Transformation` (Zhang et al., arXiv 2024–2025), `CallosumNet` (spatio-temporal unlearning, arXiv 2025/2026), `AnchorRM` (anchor-based residual memory for TGN batching, arXiv 2026), `MemExplainer` (memory backtracking trees, arXiv 2025/2026), `QRTN` (arXiv 2025/2026).
  - *Project companion repo (un-refereed):* `LateGraph` (CS224W 2024 GitHub repo).
- **What is genuinely new here vs prior work:** Gradient-transformation dynamic graph unlearning and spatio-temporal unlearning (`STEPS`, `CallosumNet`) target *model-parameter* unlearning (approximate/retraining-free weight adjustment). `LateGraph` targets exact *serving-state* memory repair without crash durability, budget `B` accounting, or concurrent inference validation. **This repository** uniquely combines (1) crash-durable exact post-deployment serving-state erasure under a hard byte budget `B`, (2) atomic taint-safe fallback & tombstone-backed idempotency, and (3) exact **multi-hop (`L=1` & `L=2`)** attention read-set validation for concurrent TGN inference alongside the empirical topology/hop-depth crossover and collapse characterization.

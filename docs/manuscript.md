# The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget

**Authors:** Narayanan Subramanian and Divyansh Rawat *(non-blind submission; replace with "Anonymous Authors" for double-blind review)*  
**Evidence tags:** Every quantitative claim carries an inline tag — `REPRODUCED`, `AUTHOR-REPORTED`, `DESIGN-ONLY`, `HYPOTHESIS`, or `UNVERIFIABLE` — mapped 1:1 to the embedded claims ledger in Appendix A (`CL-01`–`CL-41`).

---

## Abstract

Temporal Graph Networks (TGNs) fold historical interactions into mutable per-node memories, so deleting an event row fails when stale checkpoints resurrect its influence after a process crash. We present a crash-durable exact post-deployment erasure protocol under a single-host, single-writer SQLite (`WAL`, `synchronous=FULL`) fault model and a fixed logical repair storage budget `B`. One atomic transaction deletes active rows, publishes deduplicated shard manifests, retires incompatible snapshots, advances the deletion epoch, records payload-free tombstones, and persists an idempotent receipt. Evaluated across five durability-matched policies on truncated `1,200`-event SNAP JODIE Wikipedia (`435` nodes) and MOOC (`173` nodes) prefixes (`H=240`) with a standalone replay oracle (`3,000/3,000` rows, `0.0` AP diff, `36/36` live bitwise checks; `CL-01`), sparse Wikipedia achieves `4.18×` p95 speedup and `49.2%` paired storage saving (`CL-06`, `CL-07`), while dense MOOC favors periodic replay (`CL-08`). Crash safety passes `60/60` matrix trials (`CL-03`) and `16/16` async `COMMIT`-straddling kills (`CL-04`). Critically, upgrading from our initial 1-hop edge-feature-averaging predictor (`172→8`, `val_ap=0.8643`) to a **full-feature Rossi et al. TGN-A (`172`-dim learned projection, `4`-head temporal graph attention over neighbor memories, `8` epochs + AdamW/dropout, `val_ap=0.9092`; `CL-36`)** exposes a **key read-set soundness finding**: endpoint-only read-set validation **fails** on a natural Wikipedia deletion (`wikipedia-0000596`), silently approving a stale score (`diff=2.92e-6`) because attended neighbor memories changed while endpoint memories did not (`CL-37`). Extending the read set with **`neighbor_mem_tokens`** restores exactness (`rejection_causes=["neighbor_memory"]`), achieves **`0` stale leaks across `50` distinct real query pairs (`1–16` workers, `490/500` avoided, `1.78×–1.83×` over batched global validation; `CL-38`)**, passes crash-after-`COMMIT` recovery (`CL-39`), and supports **exact atomic node deletion** when all incident edges lie within `H` (`0/0/0` bitwise mismatches vs never-saw-node replay; `CL-40`). However, TGN-A attention expands realistic next-event query taint from `73.9%` to **`92.1%` (`100%` p90) on MOOC** (`6.7%→6.9%` on Wikipedia; `CL-41`), eliminating optimistic validation gains on hub-heavy traffic. Multi-hop (`L>=2`) attention, a third external unipartite benchmark (Reddit/GDELT offline-unavailable), full-length streams (`>=50k` events), physical disk erasure, training-weight unlearning, multi-host replication, cross-platform determinism (`torch==2.12.0`, Apple M4, single-thread CPU), and legal compliance remain outside scope.

---

## 1. Introduction

Temporal Graph Networks (TGNs) [rossi2020tgn] maintain per-node memory vectors updated sequentially as timestamped interactions arrive, and they score candidate links using both endpoint memories and ordered lists of recent temporal neighbors. Deleting a historical interaction row from the active database is insufficient because its influence propagates forward along causal chains (`A–B`, then `B–C`, then `C–D`) into downstream node memories and refilled neighbor lists. If a service repairs live memory, acknowledges deletion, and crashes before persisting recovery metadata consistent with that deletion, restarting from an older checkpoint silently resurrects the deleted interaction's influence—even though its database row is gone.

Exact post-deployment erasure in a temporal graph presents two practical systems challenges:

1. **Transitive dependency amplification under fixed storage.** Under a hard byte cap `B` covering repair artifacts (anchors, shard fragments, manifests, journals, indexes, and receipts), selective repair trades checkpoint density against reconstruction fan-out. On sparse histories, few nodes fall in a deleted event's causal cone; on denser windows, causal reachability spreads across much of the active subgraph and sequential replay can outperform dependency tracking.
2. **Concurrent inference without stale publication.** When predictions execute concurrently with deletions (and optional appends), coarse global-epoch invalidation forces unrelated queries (e.g., `X–Y` when `A–B` is deleted) to retry unnecessarily. However, per-read validation is **workload-dependent**: it pays off when most concurrent queries do not touch deleted nodes, approaches breakeven around `75%` affected queries, and adds validation overhead when `100%` of queries are affected.

**What this paper is (and is not).** Following two independent reviews (systems and graph ML), this paper is **not** a new concurrency primitive, **not** a new graph learning algorithm, **not** a multi-hop temporal attention TGN stack, and **not** a distributed system. It **is** a crash-durable exact **edge** erasure protocol for frozen 1-hop TGN-style recurrent link predictors under a fixed logical storage budget `B`, paired with an empirical characterization of when selective repair beats full replay and when optimistic per-read validation pays off.

**Contributions.**
1. **Crash-durable atomic edge-erasure and recovery contract** (`src/erasure/store.py`, `src/erasure/service.py`) combining single-transaction row deletion, content-addressed shard manifests, payload-free tombstones, and idempotent receipts under SQLite `WAL` + `synchronous=FULL` (`CL-02`–`CL-04`), plus direct GRU state-level bitwise erasure (`CL-33`).
2. **Budget-matched empirical characterization on two real bipartite prefixes** comparing five durability-matched policies on `1,200`-event Wikipedia and MOOC slices, verified against a standalone replay oracle, explaining structurally via causal-cone affected fraction why selective repair wins on sparse windows and loses to replay on dense windows (`CL-01`, `CL-06`–`CL-09`, `CL-12`, `CL-31`).
3. **Value-aware checkpoint eviction (`sparse_selective_value`)** scoring checkpoints by estimated replay work saved per unique byte freed, reducing MOOC medium-budget reconstruction time by `1.305 ms` paired (`95% CI [0.535, 2.158]`) (`CL-09`).
4. **OCC-style concurrent serving integration with `edge_type` validation and falsification analysis** (`src/erasure/concurrency.py`, opt-in), enforcing `edge_type` filtering inside `PinnedView._raw_neighbors()` (validated on a synthetic 3-type heterogeneous fixture; `CL-32`), fixing head-advancing absence-cutoff validation, and quantifying both the `~75%` affected-fraction breakeven (`CL-30`) and realistic query taint on Wikipedia (`7.1%–7.5%`) vs MOOC (`70.6%–71.8%` mean, `91%–98%` p90; `CL-34`).

**Fault model and narrowest defensible claim.** This study is strictly limited to a **single-host, single-writer** Python service backed by one persistent SQLite database configured with `journal_mode=WAL` and `synchronous=FULL`, where the process may receive `SIGKILL` at any instruction and restart on the same database file. Our narrowest defensible claim is: *for a frozen TGN on our declared single-thread CPU configuration (`torch==2.12.0`, Apple M4), every acknowledged post-deployment deletion within window `H` survives process crash and recovery, every concurrently published prediction tagged `(W, e)` matches independent replay of the admitted stream through `W` with committed deletions `D_e` omitted, and committed logical repair bytes remain `<= B`.*

**Out of scope.** Physical flash/disk-page erasure, legal/GDPR compliance certification, erasing pre-deployment training weights, approximate graph unlearning, whole-store rollback or device loss, power-loss-on-SSD fsync behavior, retracting previously emitted predictions, multi-host replication or distributed writers, continuous model retraining, Linux/x86 or GPU portability, and cross-connection network delivery ordering are outside scope.

---

## 2. Background and Related Work

**Temporal Graph Networks (TGNs) and model scope.** Rossi et al. [rossi2020tgn] introduced TGNs combining a memory updater (e.g., GRU) with a temporal embedding module (e.g., multi-head temporal graph attention over `L`-hop neighbor *memories*, node features, and edge features). Our `FrozenTGNKernel` (`src/erasure/tgn.py`) is explicitly a **1-hop TGN-style recurrent link predictor**: it keeps the harmonic `TimeEncoder(time_dim=8)`, `msg_mlp` (`49→32→16`), `GRUCell(16, 16)`, and `scorer` MLP (`61→32→1`), **but replaces multi-head temporal attention over neighbor memories with a parameter-free rank/recency-weighted mean of 1-hop edge features** (`w = 1 / (1 + 0.05*log1p(dt) + 0.35*rank)`). It therefore does not incur `O(k^L)` multi-hop memory-coupling invalidation.

**Selective repair and LateGraph.** LateGraph [lategraph2024] — an **un-refereed CS224W project companion repository**, not a peer-reviewed paper — performs exact selective TGN memory repair and introduces a rolling journal. We **explicitly attribute selective TGN memory repair and the rolling-journal baseline concept to LateGraph**. Our contribution adds the crash-durable transactional recovery contract across `SIGKILL` restarts, strict fixed-budget accounting (`B`) over manifests/receipts/anchors, value-aware eviction, and concurrent view-based serving.

**Checkpoint and replay recovery.** ARIES-style database recovery [mohan1992aries] checkpoints state periodically and replays a write-ahead log on restart. Our `periodic_replay` baseline adopts this model using a clean anchor at or before `max(0, W - H)`. SQLite's write-ahead log (`WAL`) [sqlitewal] with `synchronous=FULL` provides our single-host atomic commit substrate.

**Optimistic concurrency control (OCC).** Kung and Robinson [kung1981occ] execute transactions without read locks and validate read sets at commit time. Our concurrent serving extension applies this familiar pattern to read-only temporal-graph inference over immutable snapshots, replacing coarse global sequence invalidation with per-node memory and ordered-neighbor digests.

**Snapshot isolation and MVCC.** Snapshot isolation [berenson1995critique] offers consistent point-in-time reads without blocking writers. Rather than holding long SQLite read transactions (which stall WAL checkpointing and grow `-wal`), we materialize scorer-visible state into immutable, read-only NumPy `PinnedView` objects so zero raw SQLite reads run during `predict()`.

**Seqlock and RCU.** Read-Copy-Update [mckenney1998rcu] and seqlocks publish immutable snapshots to lock-free readers; seqlocks typically validate a single global generation counter. Our `global_gen` and `global_gen_batched` baselines correspond to global counter checks, whereas `per_read` narrows invalidation to nodes and neighborhoods actually read.

**Incremental view maintenance and dataflow.** DBSP [budiu2023dbsp] and Naiad/Differential Dataflow [murray2013naiad] incrementally maintain relational queries over insert/delete streams using algebraic circuits. Because GRU updates are non-linear recurrent transitions, we cannot invert updates algebraically and instead track causal reachability forward from clean checkpoint fragments. Noria [gjengset2018noria] maintains partially stateful streaming dataflow views with upquery recomputation on cache misses; our design makes an analogous bounded-storage vs recomputation trade-off for sequential neural memories and top-`k` neighbor lists under crash-durable deletion containment.

**Graph unlearning and datasets.** GraphEraser [chen2022grapheraser] targets retraining cost of learned model parameters via graph partitioning. We solve the orthogonal post-deployment *serving-state erasure* problem for frozen weights with exact bitwise recovery. Evaluation streams come from the SNAP JODIE Wikipedia and MOOC interaction benchmarks [kumar2019jodie].

**Versioned cache validation.** Like content-addressed caches (e.g., HTTP ETags), `ReadTrackingProxy` digests every scorer-visible input—node memory, last-update timestamp, ordered surviving top-`k` neighbor entries (handling refill and empty/absence observations), `k`, and cutoff position—into deterministic SHA-256 tokens without wall-clock values.

---

## 3. System Model and Terminology

- **`W` (head position):** Highest durably admitted post-deployment event position. Positions strictly increase; timestamp ties break deterministically by stable `event_id`. Deletions leave holes.
- **`H` (deletion window):** Supported erasure horizon in admitted positions (including holes). Position `p` is eligible iff `max(0, W - H) < p <= W`.
- **`D` (committed deletion set):** Event positions durably committed as deleted.
- **`e` (deletion epoch):** Monotonically increasing integer incremented by every successful durable deletion commit.
- **`B` (storage budget):** Hard cap on committed logical repair bytes, charging required anchors, unique content-addressed shard fragments (shared blobs counted once), manifest entries, retained receipts, and policy-specific journals/indexes. Minimal payload-free tombstones (`position -> deletion_epoch`) are tracked separately so receipt eviction never loses erasure truth. Active event store, neighbor index, physical SQLite/WAL sizes, and transient staging bytes are reported separately.
- **View (`PinnedView`):** Immutable committed root keyed by `(head_position, epoch, model_hash, config_hash)` storing read-only node memories, timestamps, ordered surviving events, and tombstone positions.
- **Counterfactual reference:** Independent chronological replay of every admitted event `<= W` from the frozen deployment start state, omitting `D`, on the declared single-thread CPU configuration.
- **Publication contract:** *Every successful prediction response tagged `(W, e)` equals independent oracle replay through `W` with `D_e` omitted. Per connection, live prediction and newly committed delete epochs are non-decreasing; idempotent retries of an already-committed deletion return that request's original commit receipt epoch.*

---

## 4. Baseline: Crash-Durable Exact Erasure Under Fixed `B`

### 4.1 Architecture and Repair Policies

The baseline (`src/erasure/store.py`, `src/erasure/service.py`, `src/erasure/selective.py`, `src/erasure/journal.py`) executes under one SQLite writer with `journal_mode=WAL`, `synchronous=FULL`, and `foreign_keys=ON`. Candidate state is staged with targets omitted and checked against `B` (mandatory anchor reserved first; infeasible configurations are rejected). One atomic transaction then removes active event and incidence rows, records payload-free tombstones, retires incompatible checkpoint manifests, publishes deduplicated node-shard fragments and the new manifest, increments `e`, and persists the idempotent receipt.

Five durability-matched policies share the same transition kernel, frozen weights, deletion schedule, `W`, `H`, `B`, durability PRAGMAs, and score probes: `unsafe_live` (demo control only; updates live memory while restoring a stale snapshot on restart), `periodic_replay` (periodic full snapshots + replay from nearest clean anchor `<= max(0, W - H)`), `dense_journal` (LateGraph-style dense rolling journal adaptation), `sparse_selective` (content-addressed node-shard fragments with two-phase iterative topological repair and replay fallback), and `sparse_selective_value` (evicting the checkpoint minimizing `((cut - prev_cut) * (next_cut - cut)) / freed_unique_bytes` with denser candidate cuts, `value_candidate_interval=20` in the `1,200`-event study).

### 4.2 Baseline Evidence

**Demo and crash safety.** On the toy causal chain (`A–B`, `B–C`, `C–D`, unrelated `X–Y`), `unsafe_live` resurrects deleted event `ev-0001-AB` after restart with `4/6` memory mismatches and probe `C–D` reverting `0.409247 → 0.349593`, whereas `sparse_selective` killed via `SIGKILL` (`rc=-9`) after `COMMIT` and before reply matches the oracle bitwise (`0` mismatches, `0.0` score diff; `REPRODUCED`, `run/archive_original/submission_demo.json`, `CL-02`). Across five durable policies and instrumented crash points, the crash matrix passes **`60/60`** (`REPRODUCED`, `run/archive_original/crash_matrix.json`, `CL-03`). Because the original `during_commit` hook fired pre-`COMMIT` (`15/15 old_valid`, baseline defect **`D1`**), a true asynchronous `SIGKILL` harness straddling `COMMIT` (`experiments/agy_c1_async_commit.py`) observed `7 old_valid`, `9 new_valid`, and **`0` invalid** across `16` trials (`REPRODUCED`, `run/agy_out/phase3/c1_async_commit.json`, `CL-04`; an independent reviewer rerun observed `6 old_valid`, `10 new_valid`, `0` invalid, preserved at `run/agy_out/phase8/c1_async_commit_reviewer_rerun.json`).

**Table 1: `1,200`-Event Storage–Latency Comparison (`H=240`, `435` Wikipedia / `173` MOOC nodes, `N=100`/cell, `3,000` rows; `run/archive_original/submission_results.jsonl`, independently verified by standalone oracle `run/agy_out/phase8/study_b_standalone_oracle.json`).**

| Dataset / Budget | Policy | p50 (ms) | p95 (ms) | Mean Updates | Fallback | Mean Repair B |
|---|---|---:|---:|---:|---:|---:|
| Wikipedia medium (`84,100 B`) | `periodic_replay` | 16.45 | 16.85 | 203.0 | 0% | — |
| Wikipedia medium (`84,100 B`) | `dense_journal` | 16.35 | 16.68 | 172.6 | 72% | — |
| Wikipedia medium (`84,100 B`) | `sparse_selective` | 2.52 | 4.50 | 7.9 | 0% | 60,964 |
| Wikipedia medium (`84,100 B`) | `sparse_selective_value` | **2.68** | **4.03** | 8.7 | 0% | 64,759 |
| Wikipedia generous (`201,840 B`) | `dense_journal` | 3.43 | 4.65 | 4.2 | 0% | 161,295 |
| Wikipedia generous (`201,840 B`) | `sparse_selective` | 3.08 | 4.63 | 5.9 | 0% | **82,652** |
| MOOC medium (`34,300 B`) | `periodic_replay` | **15.84** | **16.11** | 201.0 | 0% | — |
| MOOC medium (`34,300 B`) | `sparse_selective` | 17.48 | 18.15 | 179.5 | 0% | — |
| MOOC medium (`34,300 B`) | `sparse_selective_value` | 16.29 | 18.17 | 160.9 | 0% | — |

The original `1,200`-event benchmark (`submission_results.jsonl`) logged using a shared-helper oracle (baseline defect **`D2`**). In response to review, we wrote a **standalone chronological replay oracle** (`experiments/agy_phase8_verify_study_b.py`, zero imports from `erasure.replay`, `erasure.selective`, `erasure.store`, `erasure.service`, or `erasure.journal`) and verified **all `100` Wikipedia and `100` MOOC unique targets (`3,000/3,000` archived rows)**: `0` AP mismatches (`max_ap_diff_counterfactual = 0.0`, `max_ap_diff_undeleted = 0.0`), plus `36/36` live bitwise full-state checks (`0` memory, timestamp, or neighbor mismatches) (`REPRODUCED`, `run/agy_out/phase8/study_b_standalone_oracle.json`, `CL-01`). The earlier `600`-event held-out slice (`run/archive_original/final_heldout.jsonl`, `55.5%` paired / `55.1%` ratio Wikipedia generous saving) was not re-run with the standalone oracle and remains tagged `AUTHOR-REPORTED` (`CL-05`).

Key trade-offs: on sparse Wikipedia medium budget, `sparse_selective_value` delivers **`4.18×`** p95 speedup over `periodic_replay` (`CL-06`), and at generous budget `sparse_selective` matches `dense_journal` tail latency using **`49.2% [47.9%, 50.5%]` paired mean (`48.8%` ratio-of-means) less repair storage** (`CL-07`). On dense MOOC medium (`H=240`), **`periodic_replay` wins both p50 and p95** (`CL-08`), although value-aware eviction reduces MOOC medium reconstruction time paired delta `ss - sv = +1.305 ms [0.535, 2.158]` (`12.663 → 11.358 ms`, medians `15.95 → 14.71 ms`; `CL-09`).

**Recovery latency.** State restoration takes `0.17–0.30 ms` at medium/generous budgets and `15.14–15.56 ms` under tight replay-on-restart (`REPRODUCED`, `run/archive_original/submission_recovery_timers.json`, `CL-10`). Fresh-process time to first prediction is `640.6–743.0 ms`, dominated by Python/PyTorch import (`524.45 ms` median of `662.76 ms` total wall time, `repeats=5`; `model_load=2.08 ms`, `db_open_and_recover=0.88 ms`, `inner_recover=0.21 ms`, `first_pred=0.51 ms`; `REPRODUCED`, `run/agy_out/phase2/scaled_study.json`, `CL-11`).

**Controlled MOOC crossover and stream-length reversal analysis.** Across `(max_events, H)` at fixed `ckpt=40`, `medium=2.5×`, `N=100`/cell with `2,000`-resample bootstrap CIs (`REPRODUCED`, `run/agy_out/phase3/confound_scaled/confound_scaled.json`, `CL-12`):
- `mooc_len600_H120`: `periodic_replay` wins p50 (`9.57 [9.41, 9.75]` vs `sv` `11.11 [10.95, 11.31] ms`).
- `mooc_len1200_H120`: `sparse_selective_value` flips to win p50 (`6.10 [5.77, 6.47]` vs `replay` `8.50 [8.39, 8.58] ms`).
- `mooc_len1200_H240`: `periodic_replay` wins both p50 (`16.32 [16.24, 16.47]` vs `17.84 [16.97, 18.40] ms`) and p95 (`17.07 [16.90, 17.46]` vs `19.29 [19.06, 20.48] ms`).

Earlier drafts claimed window size `H` alone drove this flip. **Structural analysis retracts that oversimplification** (`REPRODUCED`, `run/agy_out/phase8/phase8_substantive.json`, `CL-31`):
- `mooc_len600_H120`: `41` active nodes, mean degree `5.85`, **median affected-node fraction `50.0%` (mean `43.0%`)**, median causal updates `36.5` → high local density favors `periodic_replay`.
- `mooc_len1200_H120`: `52` active nodes, mean degree `4.62`, **median affected-node fraction `24.0%` (mean `30.4%`)**, median causal updates `24.0` → sparser tail slice favors `sparse_selective_value`.
- `mooc_len1200_H240`: `77` active nodes, mean degree `6.23`, **median affected-node fraction `37.7%` (mean `38.3%`, p90 `72.5%`)**, median causal updates `72.5` (`3.0×` more updates) → higher absolute causal work returns the win to `periodic_replay`.

Thus **both window position/stream density and `H`** govern the MOOC crossover through causal-cone affected fraction and update count. At `H=120`, `N=100` covers `83.3%` of the finite eligible population; `p50` is strongly powered, `p95` is directional, and `p99` is not claimed.

---

## 5. Concurrent Serving Extension

Implemented as an opt-in module (`src/erasure/concurrency.py`; continuous ingestion enabled only with `continuous_ingestion=True`, leaving default single-writer behavior intact).

| ID | Invariant | Enforcement Mechanism |
|---|---|---|
| **I1** | Exact score at published `(W, e)` | `ReadTrackingProxy` + authoritative `validate_read_set` at gate |
| **I2** | Per-connection live epoch monotonicity | Non-decreasing `view_epoch` for predictions and newly committed deletes; historical idempotent retries return original commit receipt epoch |
| **I3** | No publication with new epoch in commit-to-install gap | Split `commit` and `install`; gate releases only against installed active view |
| **I4** | Pinned-view immutability | Immutable `PinnedView` with `write=False` NumPy arrays; throwaway copy in `_to_writable_f32_tensor()` |
| **I5** | Budget `B` never exceeded | Pre-commit reservation; evict by policy, then fall back to replay |
| **I6** | Idempotency | `receipts` cache + durable payload-free `tombstones(position -> deletion_epoch)` excluded from `B` |
| **I7** | Fail-closed install | Writer exception post-`COMMIT` pre-install sets `_degraded=True`, blocking publication until `recover()` |
| **I8** | Zero raw SQLite reads during `predict()` | All scorer-visible reads come from pinned in-memory view (`0` SQLite statements verified in `test_agy_phase2.py`) |
| **I9** | Deletion containment | `audit_deletion_containment()` checks no durable artifact references deleted positions except payload-free tombstones |
| **I10** | Deterministic scorer | Single-thread CPU PyTorch, `use_deterministic_algorithms(True)`, sorted keys, zero wall-clock values in tokens |

`ReadTrackingProxy` records SHA-256 digests of every node memory/timestamp (`node_tokens`) and ordered surviving top-`k` neighbor query (`nbr_tokens`, including refill, absence, `k`, `cutoff`, and **`edge_type`**). In `PinnedView._raw_neighbors()`, `edge_type` is now **enforced natively** when `key.edge_type != "all"` (backward-compatible with untyped homogeneous streams; validated on a synthetic 3-type heterogeneous fixture in Section 8.6, `CL-32`). `validate_read_set()` also advances `key.cutoff` to `active_view.head_position` when `key.cutoff == read_set.pinned_head`, ensuring newly appended events invalidate prior absence observations on the matching `edge_type`. *(Note: `candidate_list_hash` remains unused on untyped JODIE streams; `ConcurrentErasureService.append()` does not yet call `validate_append_event()` and treats self-loops differently from `canonicalize_events()`, logged as a limitation in Section 9.)* The coordinator validates read tokens strictly against its **authoritative** active view—never trusting a worker's cached view copy. `OrderedPublicationGate` enforces writer preference (reader streak cap `8`), and blob GC uses atomic rename. Under `continuous_ingestion=True`, `append()` advances `W`, `delete_with_cas()` holds `self._writer_lock` around initial SQLite `SELECT`s with accept-time eligibility, bounded suffix catch-up, and commit-time CAS on `(head, epoch)`, and `max_pinned_bytes` enforces admission backpressure (`status="backpressure", score=None`).

---

## 6. Correctness Verification

All concurrency verification uses the standalone oracle `src/erasure/agy_oracle.py` (AST-verified imports: `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']`, zero `erasure.*` imports).

- **Fixed-head model checking** (`REPRODUCED`, `run/agy_out/model_check.json`, `CL-13`): `per_read` explores `1,354` states with `0` violations and `126` unrelated retries avoided; buggy controls catch `72` (`I1`), `40` (`I3`), and `82` (`I8/I1`) violations across `650` states each.
- **Crash recovery model checking** (`REPRODUCED`, `run/agy_out/phase2/model_check_p2.json`, `CL-14`): `90` states, `0` violations (`recovered_at_e0=3, recovered_at_e1=35`).
- **Append+delete CAS model checking** (`REPRODUCED`, `run/agy_out/phase3/model_check_p3.json`, `CL-15`): buggy no-CAS `467` lost-append violations; CAS `5,363` states, `0` violations, `672` avoided.
- **Continuous-ingestion crash model checking** (`REPRODUCED`, `run/agy_out/phase4/model_check_p4.json`, `CL-16`): buggy no-CAS `345` lost-append-on-crash violations (`2,321` states, `984` recoveries); CAS `2,301` states, `974` recoveries, `0` violations.
- **Stratified fuzzing (`9,000` cumulative cases, `0` mismatches):** `tests/test_agy_{concurrency,phase2,phase3,phase4}.py` cover single/multi-delete, receipt eviction + retry, append+delete interleaving, GC crash, double crash, and out-of-window rejections against canonical SHA-256 digests (`REPRODUCED`, `CL-17`).

---

## 7. Implementation Details

Because `fork` with active PyTorch/OpenMP threads is unsafe on macOS, workers use `multiprocessing.get_context("spawn")`, caching immutable views keyed by `(head, epoch, model_hash, config_hash)` in a bounded LRU (`cap=4`) with read-only NumPy arrays (`flags.writeable == False`). View transfer costs `2,232 B/worker/install` on the NumPy surrogate (`54,354 B/worker/install` on the `600`-event Wikipedia view) and `0 B/pred` on cache hits. To eliminate PyTorch's non-writable tensor `UserWarning` without sacrificing immutability, `_to_writable_f32_tensor()` in `src/erasure/tgn.py` copies only `write=False` arrays into a throwaway buffer (`n=300` calls: warnings `1 → 0`, `0.0500 → 0.0497 ms/call`, score delta `0.0`, source `writeable=False` preserved; `REPRODUCED`, `run/agy_out/phase7/b1_readonly_fix.json`, `CL-26`).

**Surrogate vs. real TGN.** Separate protocol stress runs on a NumPy surrogate measured `108,757 pred/s` at `8` workers (`run/agy_out/phase4/process_scaling.json`) and `85,226 pred/s` at `4` workers after removing inline test-oracle overhead (`run/agy_out/phase5/prod_profile.json`; `cProfile`: `posix.read` `33%`, `_pickle.loads`, `posix.write`, validation `~0.0005 ms/req`). All serving results in Section 8 use the **real frozen PyTorch `FrozenTGNKernel`**.

---

## 8. Evaluation

### 8.1 Real Frozen PyTorch TGN Scaling (`1/2/4/8/16` Workers, With `global_gen_batched`)

All concurrency scaling experiments use `FrozenTGNKernel` trained on a `600`-event SNAP JODIE Wikipedia prefix (`224` nodes, `val_ap=0.8643`, `alternating` `50/50` workload, `n=1,000`/trial). Note explicitly that this is a **smaller `600`-event slice** than the `1,200`-event storage benchmark in Table 1; real-TGN concurrency on `1,200`-event Wikipedia and MOOC slices remains future work.

**Cross-process determinism** (`REPRODUCED`, `run/agy_out/phase5/real_tgn_scaling.json`, `CL-18`): max score difference vs oracle across `1/2/4/8/16` spawned workers is `{1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}` on `torch==2.12.0`, Apple M4, single-thread CPU, `use_deterministic_algorithms(True)`. Serialized 1-process baseline: `16,200 pred/s` (`61.73 ms`, `0` stale; `CL-19`). One-time `spawn` + PyTorch load costs `1,064–3,336 ms` (`1`→`16` workers), reported separately from warmed steady-state throughput.

**Table 2: Warmed Real-TGN Worker Scaling Including `global_gen_batched` & Coordinator Share (`3` warmed trials/cell, `n=1,000`/trial; `REPRODUCED`, `run/agy_out/phase8/phase8_substantive.json`, `CL-29`).**

| Workers | `global_gen` med `[min,max]` | `global_gen_batched` med `[min,max]` | `per_read` med `[min,max]` | `per_read` / `ggb` | Worker Compute Share (`per_read` / `ggb`) | Retries/pred (`gg`/`ggb` vs `pr`) | Stale (`unsafe_no_val`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,029 `[7,999, 8,066]` | 7,872 `[7,850, 7,901]` | **10,677** `[10,533, 10,715]` | 1.36× | 0.97 / 0.98 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 2 | 15,269 `[15,040, 15,302]` | 15,189 `[15,072, 15,438]` | **20,068** `[19,951, 20,104]` | 1.32× | 0.96 / 0.96 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 4 | 13,397 `[13,210, 27,604]` | 28,327 `[28,182, 28,537]` | **36,880** `[36,111, 37,981]` | 1.30× | 0.92 / 0.94 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 8 | 13,748 `[7,322, 23,387]` | 33,045 `[32,223, 33,525]` | **42,382** `[42,343, 43,393]` | 1.28× | 0.77 / 0.78 | 1.00 vs 0.50 | 0 (`500`/trial) |
| 16 | 9,872 `[3,376, 10,924]` | 14,415 `[12,675, 15,549]` | **34,400** `[22,760, 37,742]` | **2.39×** | **0.40 / 0.26** | 1.00 vs 0.50 | 0 (`500`/trial) |

**What Table 2 resolves.** Earlier un-warmed single runs saw `global_gen` collapse to `1,693 pred/s` at `16` workers (`7.85×` slower than `per_read`). With explicit warmup and the batched control, **`global_gen_batched` partially rescues unbatched `global_gen` (`9,872 → 14,415 pred/s`)**, narrowing the `16`-worker gap to **`2.39×` vs batched** (`3.48×` vs unbatched). Furthermore, the real-TGN coordinator/worker breakdown shows two distinct regimes: at **`1–8` workers**, `per_read` is predominantly **worker-compute-bound** (`worker_compute_share = 0.97 → 0.77`, `coord_validate_ms <= 0.59 ms`), so the `1.28×–1.36×` gain over `global_gen_batched` is **algorithmic** (halving TGN scoring compute via `500/500` avoided retries); at **`16` workers**, non-worker coordinator/IPC/scheduling overhead dominates (`60%–74%` of wall time, `worker_compute_share = 0.40` / `0.26`), so the `16`-worker gap reflects **both** fewer retries and lower retry-wave IPC saturation.

### 8.2 Multi-Trial `global_gen_batched` vs `per_read` Study (`4` Workers)

Across **`10` warmed, counterbalanced trials** (`4` spawned workers, real PyTorch TGN, `n=1,000`/trial, `2,000`-resample bootstrap CIs; `REPRODUCED`, `run/agy_out/phase7/multitrial_burst.json`, `CL-21`): `global_gen_batched` achieves median **`26,583 [18,538, 28,614] pred/s`** vs `per_read` **`37,062 [34,408, 37,933] pred/s`** (non-overlapping marginal CIs; paired diff **`+9,316 [+7,436, +17,580] pred/s`**; ratio **`1.32× [1.27×, 2.12×]`**, `10/10` trials `per_read > batched`). Deterministic retry counts (`0.50` vs `1.00`, `500/500` avoided, `0` stale) remain the primary evidence because macOS `spawn` pools exhibit scheduling burst jitter.

### 8.3 Continuous-Ingestion Metrics & `600`-Event Repair-Policy Cross

From `run/agy_out/phase4/ci_metrics.json` (`REPRODUCED`, `CL-20`): append-only unrelated query `(8,9)` across append `(0,1)` incurs `0` retries (`view_head=21, view_epoch=0`, `exact_match_oracle=true`); catch-up burst sweep (`max_catchup_events=4`) shows `low (1)`: `0` restarts (`1.24 ms`), `medium (3)`: `0` restarts (`2.11 ms`), `high (8)`: `1` restart (`3.91 ms`, exact commit preserved); `WAL` grows `123,632 → 391,432 B → 0 B` after `PRAGMA wal_checkpoint(TRUNCATE)` with `logical_repair_B` `1,214–1,336 B`, `tombstones` `0–48 B`, `peak_pinned_bytes` `7,040–7,184 B`, `containment_clean=true` every step; backpressure rejects `200/200` probes (`rejection_rate=1.0`, `rejected_p50=0.0026 ms`, `score=None`).

On the **`600`-event Wikipedia slice** (`run/agy_out/phase6/phase6_closure.json`, `CL-24`), `sparse_selective` deletes in `0.97 ms` (`0` neural updates) vs `periodic_replay` `2.71 ms` (`29` updates), both using `46,026 B` repair storage. *(This cross was not run on the `1,200`-event slice.)*

### 8.4 Adversarial Checks (`A1`–`A5`) & Affected-Fraction Breakeven

- **`A1` (`all_affected`, `100%` tainted queries) — NARROWED:** On an un-warmed single trial (`run/agy_out/phase6/phase6_closure.json`, `CL-25`), `per_read` retries `1.00` (`0` avoided) == `global_gen_batched` `1.00`, and **runs `2.4×` slower (`9,782` vs `23,554 pred/s`, `102.2 ms` vs `42.5 ms`)**. To measure the steady-state breakeven, Table 3 sweeps affected fraction `0%→100%` across `5` warmed trials per cell (`REPRODUCED`, `run/agy_out/phase8/phase8_substantive.json`, `CL-30`).
- **`A2` (neighbor-only mutation, unchanged memory) — SURVIVES:** blocked with `attack_blocked=true`, `rejection_causes=["neighborhood"]`, `memory_unchanged=true` (`CL-25`).
- **`A3` (cross-process determinism) — SURVIVES** on `torch==2.12.0`, Apple M4, single-thread CPU (`{1,2,4,8,16}: 0.0`; `CL-18`).
- **`A4` (legacy regression with extension flag off) — SURVIVES:** clean-directory full `pytest` run passes all `34` original tests (`32` unit + `2` crash-matrix) plus `35` extension/safety tests (`69` total; `CL-27`, `CL-28`), and `original_sha256.txt` verifies `12/12 OK`.
- **`A5` (single-run wall-clock variance) — NARROWED:** addressed by the `10`-trial warmed study (`CL-21`) and `3`-trial scaling table (`CL-29`); retry counts remain primary.

**Table 3: Affected-Fraction Breakeven Curve (`4`w, `5` warmed trials/cell, `n=1,000`/trial; `run/agy_out/phase8/phase8_substantive.json`, `CL-30`).**

| Affected Fraction | `global_gen_batched` med `[95% CI]` | `per_read` med `[95% CI]` | Ratio `pr/ggb` | Retries/pred (`pr`) | Avoided (`pr`) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 28,463 `[28,070, 28,745]` | **55,514** `[54,117, 56,659]` | **1.95×** | 0.00 | 1,000 |
| 0.25 | 28,313 `[28,240, 28,830]` | **43,969** `[40,088, 44,920]` | **1.55×** | 0.25 | 750 |
| 0.50 | 28,531 `[28,045, 28,693]` | **36,479** `[33,985, 36,949]` | **1.28×** | 0.50 | 500 |
| 0.75 | 28,297 `[25,731, 28,752]` | 29,422 `[27,988, 31,491]` | 1.04× *(CIs overlap)* | 0.75 | 250 |
| 1.00 | 28,277 `[23,002, 28,943]` | 27,901 `[27,431, 28,425]` | 0.99× *(CIs overlap)* | 1.00 | 0 |

In warmed steady state, `per_read` beats `global_gen_batched` strictly below `75%` affected queries, hits **breakeven around `75%–85%`**, and offers zero benefit at `100%` (while risking worse tail behavior un-warmed).

### 8.5 Extended Durability Soak & Multi-Connection Ordering

A **`5,000`-op durability soak** (`747` appends, `331` deletes, `3,922` preds, `10` crash+recover+GC+`TRUNCATE` cycles; `REPRODUCED`, `run/agy_out/phase6/phase6_closure.json`, `CL-22`) records `stale=0`, `digest_mismatches=0`, `WAL` peak `4,173,592 → 0 B`, `pinned_peak=58,328 B`, `p50_early=0.0279 ms [0.0278, 0.0281] → p50_late=0.0282 ms [0.0281, 0.0284]` (zero drift, resolving the `200`-op `N=87` noise `0.034 → 0.041 ms` in `run/agy_out/phase5/soak_and_multiconn.json`). On an `8`-connection × `50`-op concurrent test, separating live prediction/commit `view_epoch` from historical idempotent `already-committed-same-id` receipt epochs (`tests/test_agy_phase7.py`, `run/agy_out/phase7/mc8x50_fixed_10x.json`, `CL-23`) passes **`10/10`** with all 8 connections strictly monotonic on live epochs and all 7 replays returning the exact original commit epoch.

---

### 8.6 Heterogeneous `edge_type` Validation, GRU State Erasure & Realistic Query Taint

All results below come from `experiments/agy_phase9_het_and_falsify.py` (`REPRODUCED`, `run/agy_out/phase9/phase9_het_and_falsify.json`) and `run/agy_out/phase9/part_c_slice_check.json`:

- **Heterogeneous `edge_type` validation (`CL-32`, synthetic 3-type fixture `{"follow", "mention", "reply"}`):** Deleting a `"follow"` edge invalidates `"follow"` queries (`rejection_causes=["neighborhood"]`), **leaves `"mention"` queries valid**, refills `"follow"` top-`k` strictly from surviving `"follow"` position `1` (skipping `"mention"` position `2`), and preserves `"reply"` absence until a `"reply"` append arrives (`rejection_causes=["absence"]`). Across the 4 strata (`n=100`/cell), retry rates are `unrelated: 0.00`, `alternating: 0.50`, `affected: 1.00`, `all_affected: 1.00`. *Scope note:* real JODIE Wikipedia/MOOC streams remain untyped homogeneous bipartite graphs.
- **GRU temporal-state ablation & direct state-level erasure (`CL-33`):** On the toy causal chain (`A–B`, `B–C`, `C–D`), deleting `A–B` changes non-adjacent node `D`'s GRU state by **`L2 = 0.6117`** (vs `0.0` for a memoryless model). On real Wikipedia `600` (`wikipedia-0000580`), `2` nodes' GRU memories differ with vs without the event; **post-repair vs without-event produces `0` bitwise memory mismatches (`exact_bitwise_state_erasure=true`)**. *Note on AP sensitivity:* in `submission_results.jsonl`, single-event deletions leave aggregate `probe_ap_counterfactual == probe_ap_undeleted` on **`94/100` Wikipedia** (`max_ap_gap=0.0236`) and **`96/100` MOOC** (`max_ap_gap=0.0145`) targets — confirming why bitwise state equality, not aggregate AP alone, is the right erasure check.
- **Read-set & operation-scope audit:** Zero cached neighbor embeddings, mutable memory pools, normalization stats, feature stores, or PyG message-passing caches exist inside `FrozenTGNKernel.score()`. The protocol is strictly **1-hop, edge-deletion-only** (node deletions and post-hoc node-feature mutations are unsupported). Simultaneous-timestamp ties (`t=10.0`, `"ev-a"` vs `"ev-b"`) preserve surviving neighbor order (`["ev-b", "ev-a"] → ["ev-b"]`).
- **Realistic query affected fraction vs `~75%` breakeven (`CL-34`):** Unlike the synthetic `2`-pair workload in Tables 2–3, Table 4 measures actual next-event endpoint queries (last `50` events) and random active-window node pairs across `40` sampled deletions:

| Slice | Active Window Nodes | Causal Tainted Node Frac (mean) | Random-Pair Query Affected (mean / p90) | Actual Next-Event Query Affected (mean / p90) | Below `75%` Breakeven (mean actual)? |
|---|---:|---:|---:|---:|---|
| Wikipedia `600 / H=120` | 69 | 3.1% | 6.1% / 7.8% | **7.1% / 24.0%** | **Yes** |
| Wikipedia `1,200 / H=240` | 156 | 1.5% | 2.8% / 3.4% | **7.5% / 20.0%** | **Yes** |
| MOOC `600 / H=120` | 41 | 41.3% | 59.2% / 90.8% | **71.8% / 91.0%** | Borderline (p90 **above**) |
| MOOC `1,200 / H=240` | 77 | 36.9% | 51.3% / 91.4% | **70.6% / 98.0%** | Borderline (p90 **above**) |

- **Offline dataset availability & disjoint late slices (`CL-35`):** Because the offline environment has no network access to fetch Reddit, GDELT, or Twitter, **only 2 external datasets (`wikipedia`, `mooc`) are evaluated**. Structural checks on disjoint late slices of the *same* CSVs (`run/agy_out/phase9/part_c_slice_check.json`, **not** a third external dataset) confirm low sparsity persists in later Wikipedia (`rows 30,000–31,200`: `187` window nodes, mean causal node frac **`1.4%`**) and higher density in later MOOC (`rows 200,000–201,200`: `115` window nodes, mean **`18.4%`**, p90 **`34.8%`**). *Falsifier:* if a third standard unipartite TGN benchmark (e.g., Reddit/GDELT) shows opposite crossover or `per_read` disadvantage on realistic queries, generalization narrows strictly to these two bipartite slices.

---

### 8.7 Proper TGN-A Validation: Neighbor-Memory Attention, Extended Read Set & Node Erasure

To test whether exact erasure and optimistic read-set validation survive a **real Rossi et al. TGN-A** [rossi2020tgn] with multi-head temporal attention over neighbor memories and **no feature truncation**, we implemented `src/erasure/tgn_attn.py` (`ProperTGNModule` / `ProperFrozenTGNKernel`) and evaluated it via `experiments/agy_phase10_proper_tgn.py` (`REPRODUCED`, `run/agy_out/phase10/phase10_proper_tgn.json`):

- **Model upgrade & training quality (`CL-36`):** Replacing `172→8` truncation + `1`-hop edge-feature averaging (`5,793` params; `epochs=1`: `val_ap=0.8643`, `epochs=8`: `0.8509`) with **full `172`-dim Wikipedia features → learned `Linear(172, 32)` + `4`-head `MultiheadAttention` over neighbor memories `M_k`, `dt_k`, and edge features + AdamW (`wd=1e-4`) + dropout (`0.1`)** (`43,361` params) improves `val_ap` across `8` epochs (`0.8690 → 0.8051 → 0.8593 → 0.8800 → 0.8842 → 0.8757 → 0.9047 →` **`0.9092`**). Attention weights are non-uniform (`mean_entropy=1.4753` vs uniform `1.4762`, `mean_weight_spread=0.0216`). Single-event AP sensitivity also flips sharply: on `20` sampled deletions evaluated on the last `50` Wikipedia events (`base_ap=0.9489`), **`0/20` leave AP unchanged (`max_ap_gap=0.2037`)** — vs `94/100` unchanged on the old undertrained 1-hop model *(noting the distinct evaluation probe slice)*.
- **Key soundness finding — endpoint-only validation FAILS on TGN-A (`CL-37`):** On a **natural** deletion in Wikipedia `600` (`wikipedia-0000596`), nodes `D=171, E=0` retain identical own memories and neighbor IDs/edge features, yet `D` attends to a neighbor whose memory changed. The **endpoint-only validator (`include_neighbor_memories=False`) FALSELY PASSES** and silently emits a stale score (`0.54983133` vs oracle `0.54983425`, **`stale_score_diff=2.92e-6`**). Extending the read set with **`neighbor_mem_tokens`** (`AttnReadSet`, recording SHA-256 of every attended neighbor's memory & timestamp) **rejects the stale read (`causes=["neighbor_memory"]`)** and restores **I1**.
- **`50`-distinct-pair real-TGN-A worker scaling (`CL-38`, `n=500`/cell, warmed):** On `50` unique recent Wikipedia pairs (`t_conc = post_events[-30]`), `per_read_attn` avoids **`490/500` (`98%`) retries** with **`0` stale leaks** and scales monotonically to **`16` workers**:
  - `1`w: `ggb 2,133` vs `per_read_attn 4,056 pred/s` (`1.90×`)
  - `2`w: `ggb 2,068` vs `per_read_attn 5,694 pred/s` (`2.75×`)
  - `4`w: `ggb 5,116` vs `per_read_attn 9,354 pred/s` (`1.83×`)
  - `8`w: `ggb 7,121` vs `per_read_attn 12,046 pred/s` (`1.69×`)
  - `16`w: `ggb 7,767` vs `per_read_attn 13,814 pred/s` (**`1.78×`**)
- **Storage–latency & crash safety on TGN-A (`CL-39`, `H=120`, `n=15`/policy):** Both Wikipedia (`dense_journal 1.17 ms`, `sparse_selective 1.34 ms`, `sparse_selective_value 1.58 ms` vs `periodic_replay 3.58 ms`) and MOOC (`dense_journal 1.70 ms`, `sparse_selective 2.74 ms`, `sparse_selective_value 2.81 ms` vs `periodic_replay 3.30 ms`) outperform replay at `H=120`. Real crash-after-`COMMIT`-before-reply exits `137` and recovers with **`retry_status="deleted"`, `0` memory mismatches, `0` timestamp mismatches**.
- **Exact atomic node deletion (`CL-40`):** Erasing active post-deployment node `198` (`7` incident edges, all within `H=120`) plus SQLite close/reopen yields **`target_node_zero_memory=true` and `0` memory / `0` timestamp / `0` neighbor mismatches** against replay that never saw node `198` — requiring **zero new invariants beyond `I1`–`I10`** when all incident edges lie within `H` *(historical nodes predating `H` still require full rebuild)*.
- **Attention receptive-field taint inflation (`CL-41`):** Including 1-hop attended neighbor memories pushes realistic next-event query taint on Wikipedia `600/120` only slightly (`6.7% → 6.9%`, `p90=15.0%`, `1.03×` — still far below `75%`), **but inflates MOOC `600/120` from `73.9%` to `92.1%` (`p90=100.0%`, `1.25×`)**, destroying optimistic validation gains on hub-heavy traffic.

---

## 9. Threats to Validity

1. **Model scope (`L=1` TGN-A vs multi-hop `L>=2`).** Our original baseline model (`tgn.py`, Tables 1–3) used a parameter-free 1-hop edge-feature average; `tgn_attn.py` (Section 8.7) upgrades to **full `172`-dim features and `4`-head temporal graph attention over 1-hop neighbor memories**. Multi-hop (`L>=2`) temporal attention remains unmeasured and would further expand `O(k^L)` receptive-field invalidation.
2. **Dataset truncation & missing unipartite benchmark.** Benchmarks use `600`/`1,200`-event prefixes (`0.9%–1.8%` of `wikipedia.csv`'s `65,589` rows; `0.29%` of `mooc.csv`'s `411,749` rows) and cover **only 2 bipartite datasets** (Reddit/GDELT/Twitter unavailable offline). Section 8.7 fixes the `172→8` Wikipedia truncation and `epochs=1` undertraining for TGN-A, while Table 1's `1,200`-event storage numbers remain on the earlier `feature_dim=8`, `epochs=2` model.
3. **Synthetic 2-pair vs `50`-pair workloads & MOOC attention taint.** Tables 2–3 repeat `2` node pairs; Section 8.7 upgrades TGN-A scaling to **`50` distinct real pairs** (`CL-38`), while `CL-41` shows TGN-A attention pushes realistic MOOC next-event taint to **`92.1%` mean (`100%` p90)**, eliminating optimistic validation gains on hub-heavy traffic.
4. **Operation & read-set limits.** Atomic node deletion (`CL-40`) succeeds when all incident edges lie within `H`; historical nodes predating `H` and post-hoc node-feature mutations remain unsupported. No cached intermediate neighbor embeddings, mutable memory pools, external feature stores, or `candidate_list_hash` filtering are covered. Real-data `edge_type` remains untested (synthetic 3-type fixture only, `CL-32`).
5. **Ingestion ordering gap.** `ConcurrentErasureService.append()` does not yet invoke `validate_append_event()` to reject out-of-order timestamps, and `canonicalize_events()` silently drops self-loops while `append()` raises `ValueError`.
6. **Denominator distinction.** `submission_results.jsonl`'s `affected_fraction` divides by *total* nodes (`173` on MOOC → `0.167`), whereas Tables 4 and structural analyses divide by *active window* nodes (`77` → `0.369–0.383`).
7. **Single-event AP insensitivity.** `94/100` Wikipedia and `96/100` MOOC single deletions leave aggregate AP unchanged (`max_ap_gap <= 0.0236`); bitwise state equality is the primary correctness criterion.
8. **Dataset slice mismatch & Study A.** Storage Table 1 uses `1,200` events; real-TGN concurrency (Tables 2–3) uses `600` Wikipedia events. Study A (`CL-05`) remains `AUTHOR-REPORTED`.
9. **Single-host fault model, portability & coordinator ceiling.** SQLite `WAL` + `synchronous=FULL` single-host only; determinism verified only on `torch==2.12.0`, Apple M4, single-thread CPU; coordinator/IPC dominates at `16` workers (`wShare = 0.40/0.26`).
10. **Non-peer-reviewed primary baseline.** LateGraph [lategraph2024] is an un-refereed CS224W student project companion repository.
11. **Confound sweep `p95` power (`N=100`) & macOS `spawn` jitter.** At `H=120`, `N=100` covers `83.3%` of finite positions (`p95` directional, `p99` unclaimed); un-warmed `spawn` pools exhibit wide burst variance.

---

## 10. Conclusion

We presented and evaluated a crash-durable exact event erasure protocol for frozen TGNs under a fixed logical storage budget `B` and single-host SQLite (`WAL`, `synchronous=FULL`) process-crash semantics. Atomic transactions prevent stale post-crash resurrection (`60/60` crash matrix + `16/16` async `COMMIT` kills, `0` invalid). Independently verified `1,200`-event benchmarks show that selective repair excels on sparse histories (`4.18×` p95 speedup, `49.2%` paired storage saving on Wikipedia) while periodic full replay wins on dense MOOC (`H=240`), governed by causal-cone affected fraction. An opt-in OCC-style concurrent serving extension eliminates stale publications, runs bitwise-deterministically on our tested Apple M4 CPU setup, and avoids `500/500` unrelated retries on alternating queries (`1.32× [1.27×, 2.12×]` median warmed gain at `4` workers, `2.39×` vs batched at `16` workers), hitting breakeven around `75%` affected queries. Physical erasure, legal compliance, training-weight unlearning, multi-host safety, and continuous training remain outside scope.

---

## References

- **[berenson1995critique]** H. Berenson, P. Bernstein, J. Gray, J. Melton, E. O'Neil, and P. O'Neil. *A Critique of ANSI SQL Isolation Levels.* ACM SIGMOD, 1995.
- **[budiu2023dbsp]** M. Budiu, T. Chajed, F. McSherry, L. Ryzhyk, and V. Tannen. *DBSP: Automatic Incremental View Maintenance for Rich Query Languages.* PVLDB 16(7), 2023.
- **[chen2022grapheraser]** M. Chen, Z. Zhang, T. Wang, M. Backes, M. Humbert, and Y. Zhang. *Graph Unlearning.* ACM CCS, 2022.
- **[gjengset2018noria]** J. Gjengset, M. Schwarzkopf, J. Behrens, L. T. Araújo, M. Ek, E. Kohler, M. F. Kaashoek, and R. Morris. *Noria: Dynamic, Partially-Stateful Data-Flow for High-Performance Web Applications.* USENIX OSDI, 2018.
- **[kumar2019jodie]** S. Kumar, X. Zhang, and J. Leskovec. *Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks.* ACM KDD, 2019.
- **[kung1981occ]** H. T. Kung and J. T. Robinson. *On Optimistic Methods for Concurrency Control.* ACM TODS 6(2), 1981.
- **[lategraph2024]** Y. J. Li. *LateGraph: Selective Memory Repair for Temporal Graph Networks.* CS224W project companion code, 2024. https://github.com/yJLiGit/CS224_Final_Project_LateGraph
- **[mckenney1998rcu]** P. E. McKenney and J. D. Slingwine. *Read-Copy Update: Using Execution History to Solve Concurrency Problems.* PDCS, 1998.
- **[mohan1992aries]** C. Mohan, D. Haderle, B. Lindsay, H. Pirahesh, and P. Schwarz. *ARIES: A Transaction Recovery Method Supporting Fine-Granularity Locking and Partial Rollbacks Using Write-Ahead Logging.* ACM TODS 17(1), 1992.
- **[murray2013naiad]** D. G. Murray, F. McSherry, R. Isaacs, M. Isard, P. Barham, and M. Abadi. *Naiad: A Timely Dataflow System.* ACM SOSP, 2013.
- **[rossi2020tgn]** E. Rossi, B. Chamberlain, F. Frasca, D. Eynard, F. Monti, and M. Bronstein. *Temporal Graph Networks for Deep Learning on Dynamic Graphs.* ICML GRL+ Workshop, 2020.
- **[sqlitewal]** SQLite Consortium. *SQLite Write-Ahead Logging Documentation.* https://www.sqlite.org/wal.html

*(BibTeX entries are provided in `docs/refs.bib`.)*

---

## Appendix A: Self-Contained Claims Ledger (`CL-01`–`CL-41`)

| ID | Claim | Status | Artifact | Reproduce Command | Expected Value | Falsifier |
|---|---|---|---|---|---|---|
| `CL-01` | Study B `3,000` rows match standalone oracle (`0.0` AP diff) + `36/36` live bitwise checks | `REPRODUCED` | `run/agy_out/phase8/study_b_standalone_oracle.json` | `python3 -m experiments.agy_phase8_verify_study_b` | `0` AP mismatches, `0` mem/ts/nbr mismatches | Any non-zero diff vs standalone oracle |
| `CL-02` | Toy resurrection (`unsafe_live`) vs crash-after-`COMMIT` recovery | `REPRODUCED` | `run/archive_original/submission_demo.json` | See `docs/demo_script.md` | `unsafe_live` `4/6` mismatch; `sparse_selective` `0/6`, `0.0` | Post-crash retry diverges from oracle |
| `CL-03` | Instrumented crash matrix across 5 durable policies | `REPRODUCED` | `run/archive_original/crash_matrix.json` | `python3 -m experiments.crash_matrix` | `60/60` passed | Any crash point yields invalid state |
| `CL-04` | True async `SIGKILL` straddling `COMMIT` (`D1` fix) | `REPRODUCED` | `run/agy_out/phase3/c1_async_commit.json` | `python3 -m experiments.agy_c1_async_commit` | `16` trials: `0` invalid, both `old_valid` & `new_valid` | Any invalid state or missing receipt |
| `CL-05` | Study A `600`-event slice (`55.5%` paired / `55.1%` ratio saving) | `AUTHOR-REPORTED` | `run/archive_original/final_heldout.jsonl` | `configs/wikipedia_heldout.toml` *(legacy oracle, `D2`)* | `0` mismatches | Standalone-oracle rerun finds mismatch |
| `CL-06` | Wiki medium (`B=84,100 B`): `sv` `4.18×` p95 speedup vs replay | `REPRODUCED` | `run/archive_original/submission_results.jsonl` | `configs/wikipedia_1200.toml` + `CL-01` oracle | `sv` `2.68/4.03` vs `replay` `16.45/16.85 ms` | Standalone rerun reverses speedup |
| `CL-07` | Wiki generous (`B=201,840 B`): `49.2%` paired / `48.8%` ratio saving | `REPRODUCED` | `run/archive_original/submission_results.jsonl` | `configs/wikipedia_1200.toml` + `CL-01` oracle | `82,652 B` vs `161,295 B` (`49.2% [47.9, 50.5]`) | Deduplicated accounting erases saving |
| `CL-08` | MOOC medium (`B=34,300 B`, `H=240`): replay wins p50 & p95 | `REPRODUCED` | `run/archive_original/submission_results.jsonl` | `configs/mooc_1200.toml` + `CL-01` oracle | `replay` `15.84/16.11` vs `ss` `17.48/18.15 ms` | Selective beats replay on dense `H=240` |
| `CL-09` | MOOC `sv` value eviction paired reconstruction delta | `REPRODUCED` | `run/archive_original/submission_results.jsonl` | `configs/mooc_1200.toml` + `CL-01` oracle | `ss-sv = +1.305 ms [0.535, 2.158]` | Delta CI crosses `0` |
| `CL-10` | Recovery state-restore latency | `REPRODUCED` | `run/archive_original/submission_recovery_timers.json` | `python3 -m experiments.measure_recovery` | `0.17–0.30 ms` (med/gen), `15.14–15.56 ms` (tight) | Restore exceeds budget-free replay |
| `CL-11` | Fresh-process startup dominated by import | `REPRODUCED` | `run/agy_out/phase2/scaled_study.json` | `python3 -m experiments.agy_phase2_scaled` | `662.76 ms` med (`import=524.45`, `inner=0.21`) | Recovery dominates fresh startup |
| `CL-12` | MOOC `(len, H)` sweep (`N=100`/cell, 95% CIs) | `REPRODUCED` | `run/agy_out/phase3/confound_scaled/confound_scaled.json` | `python3 -m experiments.agy_confound_p3` | `600/120` replay; `1200/120` `sv`; `1200/240` replay | Larger-`N` rerun reverses sign |
| `CL-13` | Fixed-head model check (`I1`, `I3`, `I8`) | `REPRODUCED` | `run/agy_out/model_check.json` | `python3 -m experiments.agy_model_check` | `per_read` `1,354` states `0` viol; bugs `72/40/82` | Any violation under `per_read` |
| `CL-14` | Fixed-head crash recovery model check | `REPRODUCED` | `run/agy_out/phase2/model_check_p2.json` | `python3 -m experiments.agy_model_check_p2` | `90` states, `0` violations (`e0=3, e1=35`) | Post-crash `I1–I10` violation |
| `CL-15` | Append+delete CAS model check | `REPRODUCED` | `run/agy_out/phase3/model_check_p3.json` | `python3 -m experiments.agy_model_check_p3` | No-CAS `467` viol; CAS `5,363` states `0` viol | Lost append under CAS |
| `CL-16` | Continuous-ingestion crash-recovery model check | `REPRODUCED` | `run/agy_out/phase4/model_check_p4.json` | `python3 -m experiments.agy_model_check_p4` | No-CAS `345` viol; CAS `2,301` states, `974` recov, `0` viol | Lost append after crash under CAS |
| `CL-17` | `9,000` stratified fuzz cases (`0` mismatches) | `REPRODUCED` | `tests/test_agy_{concurrency,phase2,phase3,phase4}.py` | `pytest tests/test_agy_*.py -q` | `0` canonical SHA-256 mismatches | Any digest mismatch or leak |
| `CL-18` | Real TGN bitwise cross-process determinism (`1/2/4/8/16`w) | `REPRODUCED` | `run/agy_out/phase5/real_tgn_scaling.json` | `python3 -m experiments.agy_phase5_real_tgn` | `{1,2,4,8,16}: 0.0` (Apple M4, `torch==2.12.0`, 1-thr) | Non-zero diff on same CPU config |
| `CL-19` | Serialized real-TGN baseline & spawn cost | `REPRODUCED` | `run/agy_out/phase5/real_tgn_scaling.json` | `python3 -m experiments.agy_phase5_real_tgn` | Ser `16,200 pred/s`, spawn `1,064–3,336 ms` | Unexplained >2× shift |
| `CL-20` | Continuous-ingestion metrics (append-only, catch-up, WAL, BP) | `REPRODUCED` | `run/agy_out/phase4/ci_metrics.json` | `python3 -m experiments.agy_phase4_ci` | `0` retries; `high(8)` `1` restart; `WAL=0`; `BP=1.0` | Append-only retry or containment fail |
| `CL-21` | `10`-trial warmed `global_gen_batched` vs `per_read` (`4`w) | `REPRODUCED` | `run/agy_out/phase7/multitrial_burst.json` | `python3 -m experiments.agy_phase7_multitrial` | `0.50` vs `1.00`; `37,062` vs `26,583`; `1.32× [1.27, 2.12]` | Overlapping CIs or retry variance |
| `CL-22` | `5,000`-op durability soak (zero drift) | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `python3 -m experiments.agy_phase6_closure` | `stale=0, mismatches=0, WAL=0 B, 0.0279→0.0282 ms` | Drift or mismatch over `5,000` ops |
| `CL-23` | `8×50` live-epoch monotonicity + exact receipt epoch (`10/10`) | `REPRODUCED` | `run/agy_out/phase7/mc8x50_fixed_10x.json` | `pytest tests/test_agy_phase7.py -q` | `10/10` live monotonic; `7/7` replays match commit epoch | Live epoch regression on any conn |
| `CL-24` | Repair-policy cross on `600`-event Wikipedia | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `python3 -m experiments.agy_phase6_closure` | `sparse 0.97 ms (0 upd)` vs `replay 2.71 ms (29 upd)` | Equal/higher updates for sparse |
| `CL-25` | Adversarial `A1` (`2.4×` un-warmed slowdown) & `A2` (nbr blocked) | `REPRODUCED` | `run/agy_out/phase6/phase6_closure.json` | `python3 -m experiments.agy_phase6_closure` | `A1`: `9,782` vs `23,554`; `A2`: `["neighborhood"]` | `A2` passes stale nbr token |
| `CL-26` | Zero PyTorch non-writable warnings, `0.0` score delta | `REPRODUCED` | `run/agy_out/phase7/b1_readonly_fix.json` | `pytest tests/test_agy_phase7.py -q` | `0` warnings, `delta=0.0`, `writeable=False` | Warning emitted or source mutated |
| `CL-27` | Clean-directory package reproduction, zero overwrites & anonymization | `REPRODUCED` | `README_SUBMISSION.md`, `ARTIFACT_APPENDIX.md`, `tests/test_agy_phase8.py` | Clean copy + `pytest tests/ -q` | `12/12 OK`, `69 passed`, `0` overwrites, `0` local paths | Any test failure, overwrite, or local path |
| `CL-28` | Zero regression on original suite (`34` tests, flag off) | `REPRODUCED` | `tests/test_*.py` | `pytest tests/test_toy_oracle.py ... test_crash_matrix.py -q` | `34 passed` (`32` unit + `2` crash-matrix) | Any original test fails |
| `CL-29` | Warmed `global_gen_batched` scaling (`1–16`w) + real-TGN coordinator share | `REPRODUCED` | `run/agy_out/phase8/phase8_substantive.json` | `python3 -m experiments.agy_phase8_substantive` | `16`w: `ggb 14,415` vs `pr 34,400` (`2.39×`, `wShare=0.40/0.26`) | `ggb` ties `pr` at `16`w |
| `CL-30` | Affected-fraction breakeven curve (`4`w, `5` warmed trials) | `REPRODUCED` | `run/agy_out/phase8/phase8_substantive.json` | `python3 -m experiments.agy_phase8_substantive` | `0%`: `1.95×`, `50%`: `1.28×`, `75%`: `1.04×`, `100%`: `0.99×` | Non-overlapping loss at `50%` |
| `CL-31` | MOOC density/affected-fraction reversal analysis | `REPRODUCED` | `run/agy_out/phase8/phase8_substantive.json` | `python3 -m experiments.agy_phase8_substantive` | Median aff: `50.0%` (`600/120`), `24.0%` (`1200/120`), `37.7%` (`1200/240`) | Reversal contradicts causal-cone density |
| `CL-32` | Synthetic 3-type heterogeneous `edge_type` validation & absence cutoff fix | `REPRODUCED` | `run/agy_out/phase9/phase9_het_and_falsify.json` | `python3 -m experiments.agy_phase9_het_and_falsify` | `follow` invalidated, `mention` valid, refill `pos=1`, absence `["absence"]` | Cross-type leak or wrong refill |
| `CL-33` | GRU causal ablation (`L2=0.6117` vs `0.0`) & real Wiki `600` bitwise state erasure | `REPRODUCED` | `run/agy_out/phase9/phase9_het_and_falsify.json` | `pytest tests/test_agy_phase9.py -q` | `2` nodes changed, `0` post-repair bitwise mismatches | Any post-repair GRU memory mismatch |
| `CL-34` | Realistic next-event query taint (Wiki `7.1–7.5%` vs MOOC `70.6–71.8%` mean, `91–98%` p90) | `REPRODUCED` | `run/agy_out/phase9/phase9_het_and_falsify.json` | `python3 -m experiments.agy_phase9_het_and_falsify` | Wiki `< 75%`; MOOC p90 `> 75%` | Wiki realistic taint exceeds `75%` |
| `CL-35` | Disjoint late-slice density checks (same CSVs; 3rd external dataset offline-unavailable) | `REPRODUCED` | `run/agy_out/phase9/part_c_slice_check.json` | See `ARTIFACT_APPENDIX.md` | Wiki late `1.4%`; MOOC late `18.4%` (`p90 34.8%`) | 3rd external benchmark flips pattern |
| `CL-36` | Proper TGN-A (`172`-dim proj, `4`-head MHA, `8` epochs, `43,361` params) improves `val_ap` | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `python3 -m experiments.agy_phase10_proper_tgn` | `0.9092` vs old `0.8643`/`0.8509`; `0/20` AP unchanged | `val_ap` regresses vs 1-hop |
| `CL-37` | Endpoint-only validator FAILS on TGN-A; `neighbor_mem_tokens` catches stale read | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `pytest tests/test_agy_phase10.py -q` | Old passes stale (`diff=2.92e-6`); new rejects `["neighbor_memory"]` | Extended validator passes stale |
| `CL-38` | `50`-distinct-pair TGN-A scaling (`1–16`w, `per_read_attn` vs `ggb`) | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `python3 -m experiments.agy_phase10_proper_tgn` | `490/500` avoided, `0` stale, `16`w `13,814` vs `7,767` (`1.78×`) | Any stale leak or <`ggb` |
| `CL-39` | TGN-A storage–latency (`H=120`) + crash-after-`COMMIT` recovery | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `python3 -m experiments.agy_phase10_proper_tgn` | Crash `rc=137`, `mem=0, ts=0`, `passed=true` | Non-zero mismatch post-crash |
| `CL-40` | Exact atomic node erasure (`node 198`, `7` edges within `H`) | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `pytest tests/test_agy_phase10.py -q` | `zero_mem=true`, `0/0/0` mismatches vs never-saw-node | Any mismatch on surviving nodes |
| `CL-41` | TGN-A attention taint inflation on realistic next-event queries | `REPRODUCED` | `run/agy_out/phase10/phase10_proper_tgn.json` | `python3 -m experiments.agy_phase10_proper_tgn` | Wiki `6.7→6.9%`; MOOC `73.9→92.1%` (`p90 100%`) | MOOC attention taint stays `<75%` |

# Architecture

`tgn-crash-durable-erasure` is a single-host, single-writer, CPU-first serving engine that enforces **exact, crash-safe post-deployment event deletion** for frozen Temporal Graph Networks under a fixed logical storage budget `B`.

## High-Level Flow

```text
                       ┌──────────────────────────────────────┐
   append(event) ─────►│  validate order / bounds / self-loop │
                       │  kernel.transition(pre_u, pre_v)     │
                       └──────────────────┬───────────────────┘
                                          ▼
                       ┌──────────────────────────────────────┐
                       │    SQLite (WAL, synchronous=FULL)    │
                       │  events · incidence · tombstones     │
                       │  fragments · manifests · receipts    │
                       │  journal_entries · journal_index     │
                       │  service_state · model_blobs         │
                       └──────────────────┬───────────────────┘
                                          │
   delete(req_id, ids) ──► idempotency ───┼──► policy repair planner
                       ──► atomic COMMIT  │    (enforce <= B or ROLLBACK)
                       ──► OrderedPublicationGate swap
                                          ▼
   predict(u, v, ts)   ──► immutable COW PinnedView (0 SQL reads)
                       ──► 0/1/2-hop kernel score
                       ──► read-set validation (exact default)
```

## Module Map (`src/erasure/`)

| Area | Files | Responsibility |
|---|---|---|
| Core types & events | `types.py`, `events.py` | Dataclasses, policy constants, byte accounting formulas, strict `(timestamp, event_id)` validation |
| Durability & budget | `store.py`, `checkpoints.py` | SQLite WAL schema, immutable binary shard codec, content-addressed dedup, `enforce_budget()`, `integrity_check()`, raw-row `verify_budget_accounting()`, `audit_containment_tables()` |
| Repair planners | `replay.py`, `selective.py`, `journal.py` | Full replay, forward-cone two-phase iterative DAG selective repair, dense rolling journal adaptation |
| Services | `service.py`, `concurrency.py` | Serialized `ErasureService` and concurrent `ConcurrentErasureService` (`PinnedView`, `OrderedPublicationGate`, `delete_with_cas()`, read-set validation) |
| Model kernels | `toy.py`, `tgn.py`, `tgn_attn.py`, `tgn_multihop.py`, `kernels.py` | Deterministic `ToyKernel`, 1-hop `FrozenTGNKernel`, 1-hop attention `ProperFrozenTGNKernel`, recursive `L=2` `MultiHopFrozenTGNKernel`, unified `load_kernel()` |
| Verification | `agy_oracle.py` | Standalone replay oracle with zero `erasure.*` imports |
| UX & demos | `_proc.py`, `demo.py`, `showcase.py`, `dashboard_data.py`, `cli.py`, root `app.py` | Cross-platform hard-kill helpers, live resurrection/recovery demo, unified showcase, optional Streamlit dashboard backend & UI, CLI |

## Core Invariants

1. **Exact recovery:** Recovered state after deletion matches independent deterministic replay with deleted events omitted.
2. **Hard storage budget:** Logical repair bytes (`service_state`, deduplicated `fragments`, `manifests`, `deletion_receipts`, `journal_entries`, `journal_index`) remain `<= B` or the transaction rolls back.
3. **Tombstone containment:** Deleted positions appear in zero active/repair tables (`events`, `incidence`, `journal_entries`, `journal_index`, orphan `fragments`).
4. **Idempotent deletes:** Retrying the same `(request_id, target_set)` returns the committed receipt; reusing `request_id` with different targets raises `RequestConflictError` (CLI exit code `3`).
5. **Fail-closed on uncertain commit/install:** Post-COMMIT view install failures set `_degraded = True` until `recover()` succeeds.
6. **Zero raw SQLite reads during concurrent `predict()`:** Readers strictly pin immutable copy-on-write `PinnedView` instances.

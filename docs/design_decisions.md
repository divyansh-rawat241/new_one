# Design Decisions

## 1. SQLite WAL + `synchronous=FULL` for Single-Host Durability
SQLite gives atomic multi-table transactions (events, incidence, tombstones, manifests, receipts, journal, epoch) in one embedded file with zero external daemon setup. `WAL` + `synchronous=FULL` guarantees committed deletes survive sudden process termination (`SIGKILL` on POSIX, `os._exit` / `TerminateProcess` on Windows).

## 2. Content-Addressed Node-Shard Fragments
Splitting node memories into fixed-size immutable shard blobs keyed by SHA-256 lets unaffected shards be reused across snapshots and repairs without copying untouched nodes. On steady-state `ConcurrentErasureService.append()`, `write_snapshot_manifest(..., shard_overrides=...)` encodes only the 1–2 dirty shards instead of copying the full `(num_nodes, memory_dim)` array.

## 3. Payload-Free Tombstones + Bounded Receipts
Receipts provide exact idempotency within `retry_ttl_epochs` and can be evicted under tight byte budget `B`. Payload-free `tombstones(position -> deletion_epoch)` retain permanent deletion history at minimal byte cost without keeping deleted event payloads.

## 4. Exact Read-Set Validation by Default
For concurrent serving (`ConcurrentErasureService`), `PinnedView` isolates readers from writers with zero SQLite reads. Attention kernels (`L=1` `TGN-A`, `L=2` multi-hop `TGN-A`) validate all read neighbor memories by default (`attn_tau=1.0`, `max_validated_hop=None`). Approximate validation modes exist only as explicit opt-in arguments.

## 5. Intentional Differences: `ErasureService` vs. `ConcurrentErasureService`
Both share the exact same `SQLiteStore` schema, budget enforcement, and invariants. Two narrow behavioral differences are preserved for backwards compatibility with existing callers/tests:
- **Mixed batches `[already_deleted_pos, live_pos]`:** `ErasureService.delete()` rejects the batch without mutating live rows; `ConcurrentErasureService.delete()` deletes the live subset while preserving the original tombstone epoch for already-tombstoned positions.
- **After receipt eviction:** `ErasureService.delete()` looks up `event_id` in `deletion_receipts` (returns `"not_found"`, still no resurrection); `ConcurrentErasureService.delete()` checks position-keyed `tombstones` (returns `"already-deleted-different-id"` with the original epoch).

## 6. Cross-Platform Hard-Kill Semantics
`src/erasure/_proc.py` uses real `signal.SIGKILL` on POSIX (macOS/Linux). On Windows, where `SIGKILL` does not exist, child self-faults use `os._exit(137)` and parent-initiated kills use `TerminateProcess` (`Popen.kill()`). Code and outputs label the actual mechanism used rather than claiming Windows ran POSIX `SIGKILL`.

## 7. Optional Dashboard Dependency
Streamlit and pandas are kept in the optional `.[dashboard]` extra so CLI and library users stay lean. All dashboard logic lives in `src/erasure/dashboard_data.py` so it is directly unit-testable without Streamlit installed.

## 8. Research-Era Files Kept Separate
Earlier manuscript/review artifacts (`docs/manuscript.md`, `docs/paper.md`, `docs/report.md`, `docs/agy_review.md`, `run/archive_original/`, `run/agy_out/`) are preserved untouched (with SHA-256 manifests intact) and separated from the primary software-engineering docs above.

# TGN Crash-Durable Erasure

**Exact, crash-safe event deletion for Temporal Graph Networks (TGNs) under a fixed storage budget.**

Deleting an interaction row from a Temporal Graph Network's event log is not enough: its effect propagates forward along causal chains (`A–B → B–C → C–D`) into live node memories and saved checkpoints. If the service repairs memory in place, acknowledges the delete, and crashes before persisting consistent recovery metadata, restarting from a stale checkpoint **silently resurrects** the deleted event.

This project implements a single-process, CPU-first **Python / PyTorch / SQLite (`WAL` + `synchronous=FULL`)** serving engine that makes post-deployment event deletion **exact, crash-durable, idempotent, and bounded by a hard repair-byte budget `B`**.

---

## Key Features

- **Atomic exact deletion & recovery** — A single SQLite transaction removes the event and incidence rows, writes payload-free tombstones (`position → deletion_epoch`), publishes deduplicated content-addressed shard manifests, retires stale snapshots, advances `active_epoch`, and stores an idempotent request receipt.
- **5 durability-matched repair policies under budget `B`:**
  | Policy | Layout | Strategy |
  |---|---|---|
  | `periodic_replay` | Periodic full snapshots | Replay from newest valid checkpoint before the earliest deleted event |
  | `sparse_replay` | Content-addressed node shards | Same full replay; deduplicates unchanged shard fragments |
  | `dense_journal` | Rolling `(pre, post)` state journal + index | Forward scan recomputing only affected events (atomic suffix prune on fallback) |
  | `sparse_selective` | Content-addressed node shards | Dependency-aware two-phase topological repair, reusing clean shards |
  | `sparse_selective_value` | Content-addressed node shards | Selective repair with value-aware eviction (`work_saved / freed_unique_bytes`) |
  *(Plus `unsafe_live`, a demo-only control that intentionally reproduces deleted-event resurrection on restart.)*
- **Concurrent serving with exact read-set validation** (`src/erasure/concurrency.py`) — Lock-free reads against copy-on-write immutable `PinnedView` snapshots, ordered publication gate, `edge_type` filtering, and exact `AttnReadSet` (`L=1`) / `MultiHopAttnReadSet` (`L=2`) validation.
- **Built-in integrity & budget auditing** — `verify_budget_accounting()` recomputes every logical byte directly from raw SQLite blobs/rows (catching tampered or stale metadata), paired with `PRAGMA integrity_check` and deletion-containment checks (`erasure.cli verify`).
- **Multiple frozen TGN kernels** — Deterministic `ToyKernel` (for demos/fuzzing), 1-hop `FrozenTGNKernel`, 1-hop attention `TGN-A` (`tgn_attn.py`), and recursive `L=2` multi-hop attention (`tgn_multihop.py`).

---

## Architecture

```text
  append(event) ──► validate order/bounds ──► kernel.transition(u, v)
                                                    │
                                    SQLite WAL (synchronous=FULL)
                                    events · incidence · tombstones
                                    fragments · manifests · receipts
                                    journal_entries · service_state
                                                    │
  delete(req_id, ids) ──► idempotency check ──► policy repair planner
                      ──► single atomic COMMIT (enforce <= B or ROLLBACK)
                      ──► COW PinnedView swap (OrderedPublicationGate)

  predict(u, v, t) ──► read PinnedView (0 SQL reads) ──► score (0/1/2-hop)
                                                     ──► validate read set
```

---

## Setup

Requires **Python 3.11+**.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"
```

Optional extra for downloading SNAP JODIE datasets (`wikipedia`, `mooc`) via PyTorch Geometric:

```bash
python -m pip install -e ".[pyg]"
```

You can also place CSV files directly at `data/mooc.csv` (included) or `data/wikipedia.csv` (`.gitignore`d due to GitHub's 100 MB limit). Missing datasets raise `DatasetUnavailableError` explicitly—synthetic data is never substituted silently.

---

## Quickstart

### 1. Run the One-Command Showcase (Fastest Way to Try Everything)

```bash
python -m erasure.cli showcase --compare-policies
```

Exports a full JSON report if you add `--output-report showcase_report.json`.

### 2. Launch the Optional Interactive Dashboard

```bash
python -m pip install -e ".[dashboard]"
streamlit run app.py
```

The Streamlit UI wraps the real engine inside an isolated temp workspace: system overview, interactive `A–B → B–C → C–D` dependency graph, deletion lifecycle, live crash & resurrection demo (`unsafe_live` clearly labeled demo-only), 5-policy comparison, and integrity/audit checks.

### 3. Run the Crash-Safety Demo (4-Edge Resurrection → Hard-Kill Recovery)

```bash
# macOS / Linux
PYTHONPATH=src:. python -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective

# Windows PowerShell
$env:PYTHONPATH="src;."
python -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective
```

This runs the 4-edge chain (`A–B, B–C, X–Y, C–D`), shows the `unsafe_live` control resurrecting `A–B` after restart (`4/6` memory mismatches), then kills a child process **after SQLite `COMMIT` and before reply**, retries the same `request_id`, and verifies bitwise equality with an independent replay oracle (`mem=0, ts=0, nbr=0, max_score_diff=0.0`).

*Kill mechanism:* uses real `signal.SIGKILL` on POSIX (macOS/Linux) and immediate `os._exit(137)` / `TerminateProcess` on Windows.

### 4. CLI Walkthrough

```bash
# Initialize a persistent store
python -m erasure.cli init --db run/svc.sqlite --policy sparse_selective --num-nodes 6 --horizon 20 --budget 65536

# Ingest events (optional --edge-type)
python -m erasure.cli ingest --db run/svc.sqlite --event-id e1 --timestamp 1.0 --source 0 --destination 1 --features 1,0,0,0 --edge-type click
python -m erasure.cli ingest --db run/svc.sqlite --event-id e2 --timestamp 2.0 --source 1 --destination 2 --features 0,1,0,0 --edge-type reply

# Score a link (optionally filtered by --edge-type)
python -m erasure.cli predict --db run/svc.sqlite --source 0 --destination 1 --timestamp 3.0 --edge-type click

# Delete atomically & idempotently
python -m erasure.cli delete --db run/svc.sqlite --request-id req-1 --event-ids e1

# Recover, inspect status, and run full integrity/budget/containment audit
python -m erasure.cli recover --db run/svc.sqlite
python -m erasure.cli status --db run/svc.sqlite
python -m erasure.cli verify --db run/svc.sqlite
```

### 5. Train a Deterministic Frozen TGN Model

```bash
# Synthetic smoke model (explicitly labeled synthetic)
python -m erasure.cli train --dataset wiki_like --seed 17 --epochs 2 --output run/models/wiki_like_s17.pt

# Real SNAP JODIE MOOC dataset (data/mooc.csv included)
python -m erasure.cli train --dataset mooc --seed 17 --epochs 3
```

### 6. Run Tests & Crash Matrix

```bash
# Fast fresh-clone suite (191 tests, no slow fuzz or optional wikipedia.csv)
python -m pytest -m "not slow and not requires_wikipedia" -q

# Fast crash-recovery checks (4 tests; excludes slow full matrix)
python -m pytest -m "crash and not slow" -v

# Full test suite (198 collected tests across 25 files)
python -m pytest tests/ -q

# Standalone crash matrix across all 5 durable policies
python -m experiments.crash_matrix --commit-trials 5 --output run/crash_matrix.json
```

*(Note: 5 tests requiring the `.gitignore`d `data/wikipedia.csv` skip cleanly on fresh clones; run `pytest -m requires_wikipedia` after adding that CSV.)*

### 7. Run Benchmarks

```bash
python -m experiments.benchmark --config configs/mooc.toml
python -m experiments.report --input run/real_mooc.jsonl --figures-dir run/figures_mooc --output-md run/summary_mooc.md
```

---

## Project Layout

### Core Engine (`src/erasure/`)
- `types.py` — Shared dataclasses, byte-accounting constants, policy names, exceptions
- `events.py` — Chronological ordering, tie-breaking, validation, neighbor helpers
- `checkpoints.py` — Immutable binary node-shard codec and SHA-256 content hashing
- `store.py` — SQLite WAL + `synchronous=FULL` schema, tombstones, dedup, budget enforcement, `integrity_check()`, and raw-row `verify_budget_accounting()`
- `service.py` — Serialized `ErasureService` (`append`, `delete`, `recover`, `predict`, `snapshot_state`, `verify_integrity`) with 0/1/2-hop scoring dispatch
- `concurrency.py` — Concurrent `ConcurrentErasureService` with COW `PinnedView`, `OrderedPublicationGate`, and exact read-set validation
- `selective.py`, `replay.py`, `journal.py` — Repair planners (selective DAG, full replay, dense rolling journal)
- `tgn.py`, `tgn_attn.py`, `tgn_multihop.py` — Frozen TGN, 1-hop TGN-A, and recursive `L=2` multi-hop TGN-A kernels
- `toy.py`, `agy_oracle.py`, `kernels.py` — Deterministic toy kernel, standalone replay oracle (zero `erasure.*` imports), and unified checkpoint loader (`FrozenTGNKernel`, `ProperFrozenTGNKernel`, `MultiHopFrozenTGNKernel`)
- `_proc.py`, `demo.py`, `showcase.py`, `dashboard_data.py`, `cli.py` — Cross-platform hard-kill helper, live crash demo, unified showcase, Streamlit dashboard backend, and CLI entry point
- `app.py` (repo root) — Optional interactive Streamlit dashboard (`pip install -e ".[dashboard]"`)

### Tests & Scripts
- `tests/` — 198 collected tests across 25 files (`unit`, `integration`, `slow`, `crash`, `requires_wikipedia`)
- `configs/` — Dataset and budget TOML configs (`mooc*.toml`, `wikipedia*.toml`, `pilot.toml`, `hub.toml`)
- `experiments/` — Crash matrix driver, benchmark runner, report/figure generator, and extended evaluation scripts

### Scope & Limitations
- **What is guaranteed:** Exact, crash-durable erasure of **post-deployment** events within window `H` for frozen TGN serving state on a single host backed by SQLite (`WAL`, `synchronous=FULL`), with logical repair bytes `<= B`.
- **Out of scope:** Physical disk/flash erasure, regulatory/GDPR certification, erasing pre-deployment training weights, distributed/multi-host replication, whole-DB backup rollback, and continuous online retraining.

### Documentation
- [Architecture](docs/architecture.md) — System diagram, module map, invariants
- [Quickstart](docs/quickstart.md) — Installation, showcase, dashboard, CLI walkthrough
- [Demo Guide](docs/demo_guide.md) — Visual, terminal, and hard-kill demo scripts
- [Testing](docs/testing.md) — Pytest markers (`unit`, `integration`, `slow`, `crash`, `requires_wikipedia`), Ruff checks
- [Design Decisions](docs/design_decisions.md) — Durability, shard-patching, tombstones, cross-platform semantics

### Historical Reference Archive
Earlier research-era writeups and archived benchmark outputs are preserved untouched under `docs/` (`manuscript.md`, `paper.md`, `report.md`, `agy_review.md`, `next_phase_*.md`) and `run/`.

# The Deletion That Survives a Crash

Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget.

A single-process, CPU-first Python / PyTorch / SQLite service implementing:
1. **Frozen TGN-style link predictor** with explicit per-event endpoint transitions and top-k temporal neighbor scoring.
2. **Transactional exact deletion & recovery** backed by SQLite WAL + `synchronous=FULL`, atomic snapshot retirement, and idempotent request receipts.
3. **Four durability-matched repair policies** under a fixed logical repair byte budget `B`:
   - `periodic_replay` — periodic checkpoint + full replay from closest valid cut
   - `sparse_replay` — ablation: proposed sparse node-shard layout with full replay
   - `dense_journal` — LateGraph-style dense pre/post-state rolling journal adaptation
   - `sparse_selective` — proposed sparse node-shard fragments with dependency-aware two-phase topological repair and replay fallback
4. **Unsafe live-only control** (`unsafe_live`) that reproduces deleted-event resurrection on restart for the demo.

## Environment Setup

Tested on Apple Silicon M4 (macOS, 16 GB RAM) with Python 3.12.12, `torch 2.12.0`, `numpy 2.4.6`, `matplotlib 3.10.7`, `pytest 9.1.1`, and stdlib `sqlite3`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev]'
```

If your environment already has the dependencies installed, run commands directly with `PYTHONPATH=src:.`.

To enable real **Wikipedia** and **MOOC** downloads via PyG `JODIEDataset`, install the optional extra:

```bash
python3 -m pip install -e '.[pyg]'
```

Alternatively, place JODIE CSV files at `data/wikipedia.csv` or `data/mooc.csv`. If neither is present, the loader fails explicitly with `DatasetUnavailableError` and never silently substitutes synthetic data.

## Quickstart Commands

### 1. Shortest Faculty Demo (Toy Resurrection → Crash-Safe Recovery)
```bash
PYTHONPATH=src:. python3 -m erasure.cli demo --db run/demo.sqlite --policy sparse_selective
```
This runs the 4-edge chain (`A-B, B-C, X-Y, C-D`), shows the unsafe live-only control resurrecting `A-B` on restart, then kills a transactional child process with `SIGKILL` **after SQLite commit and before reply**, retries the same `request_id` on restart, and verifies bitwise equality with the independent replay oracle.

### 2. Run the Full Test Suite (25 tests incl. 200 randomized traces & subprocess crash tests)
```bash
PYTHONPATH=src:. python3 -m pytest -q
```

### 3. Train & Freeze a Deterministic CPU TGN Smoke Model
```bash
# Offline synthetic smoke test (explicitly labeled synthetic)
PYTHONPATH=src:. python3 -m erasure.cli train --dataset wiki_like --seed 17 --epochs 2 --output run/models/wiki_like_s17.pt

# Real JODIE Wikipedia (requires .[pyg] or data/wikipedia.csv)
PYTHONPATH=src:. python3 -m erasure.cli train --dataset wikipedia --seed 17 --epochs 3
```

### 4. Subprocess Crash Matrix (48 cases across all 4 durable policies)
```bash
PYTHONPATH=src:. python3 -m experiments.crash_matrix --commit-trials 3 --output run/crash_matrix.json
```

### 5. Real JODIE Wikipedia & MOOC Benchmarks (plus Decisive Dual-Panel Figure)
Requires `data/wikipedia.csv` and `data/mooc.csv` (from SNAP JODIE) or `pip install -e '.[pyg]'`.
```bash
PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/wikipedia.toml
PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/mooc.toml
cat run/real_wikipedia.jsonl run/real_mooc.jsonl > run/real_results.jsonl
PYTHONPATH=src:. MPLCONFIGDIR=/tmp/mplconfig python3 -m experiments.report --input run/real_results.jsonl --figures-dir run/figures_real --output-md run/summary_real.md
```

Synthetic pilot benchmarks (`configs/pilot.toml`, `configs/hub.toml`) are preserved separately and write to `run/pilot_sparse.jsonl` / `run/pilot_hub.jsonl`.

### 6. CLI Service Operations
```bash
PYTHONPATH=src:. python3 -m erasure.cli init --db run/svc.sqlite --policy sparse_selective --num-nodes 6 --horizon 20 --budget 65536
PYTHONPATH=src:. python3 -m erasure.cli ingest --db run/svc.sqlite --event-id e1 --timestamp 1.0 --source 0 --destination 1 --features 1,0,0,0
PYTHONPATH=src:. python3 -m erasure.cli predict --db run/svc.sqlite --source 0 --destination 1 --timestamp 2.0
PYTHONPATH=src:. python3 -m erasure.cli delete --db run/svc.sqlite --request-id req-1 --event-ids e1
PYTHONPATH=src:. python3 -m erasure.cli recover --db run/svc.sqlite
PYTHONPATH=src:. python3 -m erasure.cli status --db run/svc.sqlite
```

## Repo Layout

- `src/erasure/types.py` — Shared dataclasses, protocols, byte constants, exceptions
- `src/erasure/events.py` — Chronological ordering, tie-breaking, validation, neighbor helpers
- `src/erasure/toy.py` — Deterministic toy kernel and canonical `A-B, B-C, X-Y, C-D` demo stream
- `src/erasure/tgn.py` — Frozen PyTorch TGN (`TimeEncoder`, `TGNModule`, `FrozenTGNKernel`) and dataset loaders
- `src/erasure/checkpoints.py` — Immutable node-shard fragment codec and content hashing
- `src/erasure/store.py` — SQLite WAL + `synchronous=FULL` schema, fragment dedup, budget enforcement
- `src/erasure/replay.py` — Independent chronological replay oracle, comparator, full-replay planner
- `src/erasure/selective.py` — Forward affected set + two-phase iterative topological selective repair
- `src/erasure/journal.py` — LateGraph-style dense rolling journal adaptation
- `src/erasure/service.py` — Serialized serving operations (`append`, `delete`, `recover`, `predict`)
- `src/erasure/demo.py` — Resurrection + crash-after-commit vertical slice demo
- `src/erasure/cli.py` — Full CLI entry point
- `experiments/crash_worker.py` — Child process worker with `SIGKILL` fault points
- `experiments/crash_matrix.py` — Automated subprocess crash-matrix harness
- `experiments/workloads.py` — Deterministic deletion schedule generator
- `experiments/benchmark.py` — Matched-policy benchmark runner (JSONL + `.meta.json`)
- `experiments/report.py` — Summary Markdown tables and Matplotlib figures
- `docs/report.md` — Methods, correctness invariants, measured results, and scope/limitations
- `docs/kt.md` — Knowledge transfer guide and 5-minute faculty demo script

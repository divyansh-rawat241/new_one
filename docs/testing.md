# Testing & Quality Checks

## Pytest Markers

Markers are configured in `pyproject.toml` and assigned centrally in `tests/conftest.py` (with explicit `@pytest.mark.requires_wikipedia` decorators on dataset-dependent tests):

| Marker | Purpose |
|---|---|
| `unit` | Fast isolated unit tests with minimal I/O |
| `integration` | Multi-component tests exercising SQLite, CLI, or concurrent serving |
| `slow` | Heavy fuzz / full crash-matrix suites |
| `crash` | Subprocess hard-kill (`SIGKILL` / Windows `os._exit`) crash-recovery tests |
| `requires_wikipedia` | Tests needing the optional local `data/wikipedia.csv` file (skipped automatically on fresh clones) |

## Common Commands

```bash
# Fast fresh-clone suite (no slow fuzz, no optional wikipedia.csv)
pytest -m "not slow and not requires_wikipedia"

# Integration tests without slow fuzz/matrix
pytest -m "integration and not slow"

# Fast crash-recovery checks
pytest -m "crash and not slow"

# Full test suite (runs everything available in this checkout)
pytest

# Full subprocess crash matrix across all 5 durable policies
python -m experiments.crash_matrix --commit-trials 5 --output run/crash_matrix.json
```

## Optional Wikipedia Dataset Tests

`data/wikipedia.csv` exceeds GitHub's 100 MB limit and is `.gitignore`d. On a fresh clone, the 5 Wikipedia-specific tests skip cleanly while synthetic/MOOC companion tests still run and verify the same invariants (malformed-row detection, non-writable NumPy tensor safety, GRU erasure, and tie-breaking).

To enable the 5 skipped Wikipedia tests, place the SNAP JODIE CSV at `data/wikipedia.csv` and run:

```bash
pytest -m requires_wikipedia -v
```

## Linting & Formatting (Ruff)

```bash
ruff check src/erasure/_proc.py src/erasure/kernels.py src/erasure/showcase.py src/erasure/dashboard_data.py app.py tests/test_project_enhancements.py tests/test_milestone_engineering.py
ruff format --check src/erasure/_proc.py src/erasure/kernels.py src/erasure/showcase.py src/erasure/dashboard_data.py app.py tests/test_project_enhancements.py tests/test_milestone_engineering.py
```

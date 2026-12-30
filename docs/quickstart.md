# Quickstart

## Requirements

- **Python 3.11+**
- Windows, macOS, or Linux

## 1. Install

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Core engine + CLI
python -m pip install -e .

# Core + dev tooling (pytest, ruff)
python -m pip install -e ".[dev]"

# Core + optional Streamlit dashboard
python -m pip install -e ".[dashboard]"
```

Optional PyTorch Geometric dataset downloader:

```bash
python -m pip install -e ".[pyg]"
```

## 2. Run the One-Command Showcase

Runs an isolated ingest → delete → reopen/recover → oracle check → integrity audit flow without touching any repository database:

```bash
python -m erasure.cli showcase --compare-policies
```

Export a JSON report:

```bash
python -m erasure.cli showcase --policy sparse_selective --compare-policies --output-report showcase_report.json
```

## 3. Launch the Optional Interactive Dashboard

```bash
python -m pip install -e ".[dashboard]"
streamlit run app.py
```

## 4. Manual CLI Lifecycle

```bash
python -m erasure.cli init --db my.sqlite --policy sparse_selective --num-nodes 6 --horizon 20 --budget 65536
python -m erasure.cli ingest --db my.sqlite --event-id e1 --timestamp 1.0 --source 0 --destination 1 --features 1,0,0,0 --edge-type click
python -m erasure.cli ingest --db my.sqlite --event-id e2 --timestamp 2.0 --source 1 --destination 2 --features 0,1,0,0 --edge-type reply
python -m erasure.cli predict --db my.sqlite --source 0 --destination 1 --timestamp 3.0 --edge-type click
python -m erasure.cli delete --db my.sqlite --request-id req-1 --event-ids e1
python -m erasure.cli recover --db my.sqlite
python -m erasure.cli status --db my.sqlite
python -m erasure.cli verify --db my.sqlite
```

`tgn-erasure` is also installed as a console script alias for `python -m erasure.cli`.

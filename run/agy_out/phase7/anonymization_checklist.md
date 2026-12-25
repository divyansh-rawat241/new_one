# Anonymization Checklist (Phase 7 Part B3)

Scan pattern: `/Users/|varshini|/home/|/Desktop/` across `docs/`, `configs/`, `src/`, `experiments/`, `tests/`, `README.md`, and `run/agy_out/**/*.{md,txt}` (excluding binary `__pycache__/*.pyc` caches).

| File | Line | Path Found | Replacement | Classification | Status |
|---|---|---|---|---|---|
| `docs/agy_review.md` | 182 | `file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/phase3/phase3_report.md` | `../run/agy_out/phase3/phase3_report.md` | Submission-facing | DONE |
| `docs/agy_review.md` | 194 | `file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/phase4/phase4_report.md` | `../run/agy_out/phase4/phase4_report.md` | Submission-facing | DONE |
| `docs/agy_review.md` | 206 | `file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/phase5/phase5_report.md` | `../run/agy_out/phase5/phase5_report.md` | Submission-facing | DONE |
| `docs/agy_review.md` | 220 | `file:///Users/varshinisubramanian/Desktop/DP/run/agy_out/phase6/phase6_report.md` | `../run/agy_out/phase6/phase6_report.md` | Submission-facing | DONE |
| `docs/report.md` | 84 | `file:///Users/varshinisubramanian/Desktop/DP/src/erasure/store.py` | `../src/erasure/store.py` | Submission-facing | DONE |
| `docs/demo_script.md` | 8 | `/Users/varshinisubramanian/Desktop/DP` | `the repository root (./)` | Submission-facing | DONE |
| `src/**/*.py`, `experiments/**/*.py`, `tests/**/*.py`, `configs/*.toml`, `README.md` | — | None | — | Submission-facing | CLEAN |
| `run/agy_out/**/*.{md,txt}` | — | None | — | Internal | CLEAN |

**Author-name assumption:** Authors Narayanan Subramanian and Divyansh Rawat are retained under a non-blind course/faculty submission assumption. For double-blind venue submission, replace names with `Anonymous Authors`.

**Post-anonymization verification:** Zero matches remaining in all text files under `docs/`, `configs/`, `src/`, `experiments/`, `tests/`, `README.md`, `README_SUBMISSION.md`, and `ARTIFACT_APPENDIX.md`. Note: `.pyc` bytecode caches under `__pycache__/` naturally embed build paths and should be omitted from any archive tarball.

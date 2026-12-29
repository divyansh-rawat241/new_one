# Artifact Appendix

**Project:** *The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget*  
**Environment:** macOS Apple M4 (16 GB RAM), Python 3.12, `requirements-lock.txt` (`numpy==2.4.6`, `torch==2.12.0`, `matplotlib==3.10.7`, `pytest==9.1.1`), stdlib `sqlite3`.  
**Invocation prefix:** Run all commands from the repository root (`./`) with `PYTHONPATH=src:.` (and `MPLCONFIGDIR=/tmp/mplconfig` if plotting).  
**Integrity rule:** All `experiments/agy_*.py` scripts (including `agy_phase11_gate3_unified.py`) default to `--output-dir run/agy_out/reruns` via `experiments/_safe_out.py` and **refuse to overwrite** existing files inside `run/archive_original/`, `run/agy_out/phase{2..10}/`, or `run/agy_out/phase11_remediation/`.

| Artifact / Suite | Purpose | Exact Reproduce Command | Expected Result |
|---|---|---|---|
| `run/agy_out/original_sha256.txt` | Preserved original submission archive checksums | `shasum -a 256 -c run/agy_out/original_sha256.txt` | `12/12 OK` |
| Original regression suite | Core store, budget, replay, TGN, crash tests (flag off) | `PYTHONPATH=src:. python3 -m pytest tests/test_toy_oracle.py tests/test_store_budget.py tests/test_replay_service.py tests/test_tgn_pipeline.py tests/test_interleaved_lifecycle.py tests/test_crash_matrix.py -q` | `34 passed` (`32` unit + `2` crash-matrix) |
| `tests/test_agy_concurrency.py` | Fixed-head concurrency & `1,000`-case fuzz (`I1`–`I10`) | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_concurrency.py -q` | `11 passed` |
| `tests/test_agy_phase2.py` | Oracle AST check, `0` raw SQLite reads, GC crash, `2,500`-case fuzz | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase2.py -q` | `7 passed` |
| `tests/test_agy_phase3.py` | Continuous ingestion CAS, backpressure, `500`-case fuzz | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase3.py -q` | `5 passed` |
| `tests/test_agy_phase4.py` | `5,000`-case stratified fuzz with crash injection & double crash | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase4.py -q` | `3 passed` |
| `tests/test_agy_phase7.py` | Zero PyTorch non-writable warning & fixed `8×50` live-epoch multiconn | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase7.py -q` | `2 passed` |
| `tests/test_agy_phase8.py` | Safe output-path defaults & archive overwrite refusal | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase8.py -q` | `3 passed` |
| `tests/test_agy_phase9.py` | Heterogeneous `edge_type`, absence cutoff fix, GRU erasure, ties | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase9.py -q` | `2 passed` |
| `tests/test_agy_phase10.py` | TGN-A `neighbor_mem_tokens` soundness & atomic node erasure | `PYTHONPATH=src:. python3 -m pytest tests/test_agy_phase10.py -q` | `2 passed` |
| `run/agy_out/phase10/phase10_proper_tgn.json` | Proper TGN-A (`172`-dim, `4`-head MHA, `8` epochs), B3 killer test, `50`-pair scaling, node deletion | `PYTHONPATH=src:. python3 -m experiments.agy_phase10_proper_tgn` | `val_ap=0.9092`; old passes stale / new catches `["neighbor_memory"]`; `490/500` avoided; `0` node-del mismatches |
| `run/agy_out/phase9/phase9_het_and_falsify.json` | Synthetic 3-type `edge_type` + falsification suite (`D1`–`D6`) | `PYTHONPATH=src:. python3 -m experiments.agy_phase9_het_and_falsify` | `follow` invalid / `mention` valid; `0` GRU mem mismatches; Wiki `7.1–7.5%` vs MOOC `70.6–71.8%` |
| `run/agy_out/phase9/part_c_slice_check.json` | Disjoint late-slice density checks (same CSVs; no 3rd external dataset offline) | See inline script logged in `run/agy_out/phase9/phase9_report.md` | Wiki late `1.4%`; MOOC late `18.4%` (`p90 34.8%`) |
| `run/agy_out/phase8/study_b_standalone_oracle.json` | Independent standalone-oracle check of Study B (`3,000` rows + `36` bitwise) | `PYTHONPATH=src:. python3 -m experiments.agy_phase8_verify_study_b` | `0` AP mismatches (`0.0`), `0` mem/ts/nbr mismatches |
| `run/agy_out/phase8/phase8_substantive.json` | MOOC reversal, `ggb` at `1–16`w, coord share, breakeven `0%–100%` | `PYTHONPATH=src:. python3 -m experiments.agy_phase8_substantive` | `16`w `pr > ggb > gg`; breakeven `~75%`; MOOC med aff `50/24/37.7%` |
| `run/agy_out/model_check.json` | Fixed-head exhaustive interleaving checker | `PYTHONPATH=src:. python3 -m experiments.agy_model_check` | `per_read`: `1,354` states, `0` violations, `126` avoided; bugs catch `72/40/82` |
| `run/agy_out/phase3/model_check_p3.json` | Append+delete CAS exhaustive checker | `PYTHONPATH=src:. python3 -m experiments.agy_model_check_p3` | No-CAS `467` violations; CAS `5,363` states, `0` violations |
| `run/agy_out/phase4/model_check_p4.json` | CI + crash recovery exhaustive checker | `PYTHONPATH=src:. python3 -m experiments.agy_model_check_p4` | No-CAS `345` violations; CAS `2,301` states, `974` recoveries, `0` violations |
| `run/agy_out/phase3/c1_async_commit.json` | True async `SIGKILL` straddling `COMMIT` (C1 patch) | `PYTHONPATH=src:. python3 -m experiments.agy_c1_async_commit` | `16` trials: `invalid_count == 0`, both `old_valid` & `new_valid` observed |
| `run/agy_out/phase3/confound_scaled/confound_scaled.json` | MOOC `H=120` vs `H=240` confound sweep (`N=100`/cell, CIs) | `PYTHONPATH=src:. python3 -m experiments.agy_confound_p3` | `len1200_H120`: `sv` p50 `<` `replay`; `len1200_H240`: `replay` `<` `sv` on p50 & p95 |
| `run/agy_out/phase4/ci_metrics.json` | Append-only, catch-up sweep, WAL/RAM series, backpressure | `PYTHONPATH=src:. python3 -m experiments.agy_phase4_ci` | `0` append-only retries; `WAL=0` post-ckpt; `rejection_rate=1.0` |
| `run/agy_out/phase5/prod_profile.json` | Production profile without inline oracle check | `PYTHONPATH=src:. python3 -m experiments.agy_phase5_prod_profile` | `~85k pred/s`, `0` stale vs `1,000` unsafe stale |
| `run/agy_out/phase5/real_tgn_scaling.json` | Real PyTorch TGN `1/2/4/8/16` worker scaling & determinism | `PYTHONPATH=src:. python3 -m experiments.agy_phase5_real_tgn` | Det `{1,2,4,8,16}: 0.0`; knee at `4`w (`500/500` avoided, `0` stale) |
| `run/agy_out/phase5/soak_and_multiconn.json` | `200`-op soak & 2-conn ordering | `PYTHONPATH=src:. python3 -m experiments.agy_phase5_soak_and_multiconn` | `stale=0`, `digest_mismatches=0`, `WAL=0 B` |
| `run/agy_out/phase6/phase6_closure.json` | `5,000`-op soak, `8×50` multiconn, `A1`/`A2`, repair cross | `PYTHONPATH=src:. python3 -m experiments.agy_phase6_closure` *(defaults to `run/agy_out/reruns/`)* | Soak `stale=0, mismatches=0, WAL=0 B`; `A2` blocked (`["neighborhood"]`); `29` vs `0` updates |
| `run/agy_out/phase7/multitrial_burst.json` | B2 `10`-trial warmed `global_gen_batched` vs `per_read` | `PYTHONPATH=src:. python3 -m experiments.agy_phase7_multitrial` | `retries_per_pred` `0.50` vs `1.00`; `10/10` trials `pr > ggb`; non-overlapping CIs |
| `run/archive_original/submission_demo.json` | Toy resurrection vs crash-after-COMMIT-before-reply demo | See `docs/demo_script.md` (use fresh `--db run/tmp_demo.sqlite`) | `unsafe_live` `4/6` mismatches; `sparse_selective` `0/6`, `max_score_diff=0.0` |
| `run/archive_original/submission_results.jsonl` | Study B (`1,200` events, `H=240`, `3,000` rows; `AUTHOR-REPORTED`, C2) | `PYTHONPATH=src:. python3 -m experiments.benchmark --config configs/wikipedia_1200.toml` | Wiki med `sv` p95 `~4.0 ms` vs `replay` `~16.9 ms`; MOOC med `replay` wins |
| `run/archive_original/crash_matrix.json` | `60`-case instrumented crash matrix | `PYTHONPATH=src:. python3 -m experiments.crash_matrix` | `60/60` passed |
| `run/agy_out/phase11_remediation/sha256.txt` | Unconfounded storage, TGN-A, CSV audit, streaming & Pareto artifacts | `shasum -a 256 -c run/agy_out/phase11_remediation/sha256.txt` | `29/29 OK` |
| `run/agy_out/cycles_n10/cycles_summary.json` | 10 escalating adversarial cycles (`N+1`–`N+10`), multi-seed `CL-37`, 50k CSV audit | `PYTHONPATH=src:. python3 -m pytest tests/test_cycle_n10.py -q && PYTHONPATH=src:. python3 -m experiments.cycle_n10_eval` | `9 passed`; MOOC `80/612` (`13.07%`) ep-only stale vs `0/612` ext |
| `run/agy_out/reruns/pending_resolved/` | Deterministic barrier `SIGKILL` (`CL-04`, `CL-44`, zero `time.sleep`) & dual-epoch `CL-38` | `PYTHONPATH=src:. python3 -m experiments.agy_c1_async_commit --output-dir run/agy_out/reruns/pending_resolved` | `CL-04`: `10/10` (`rc=-9`, `0` invalid); `CL-44`: del `4/4`, app `4/4`; `CL-38`: `19,200/19,200` checked, `0` stale |
| `run/figures_submission/*.png` | Main Pareto figure & repair profile figure | `MPLCONFIGDIR=/tmp/mplconfig PYTHONPATH=src:. python3 -m experiments.report` | Clean PNGs matching `submission_results.jsonl` |

## Oracle Independence Note

`src/erasure/agy_oracle.py` has **zero imports** from `erasure.*` (AST-verified: `['__future__', 'hashlib', 'json', 'numpy', 'struct', 'typing']`). Original Study A/B JSONLs used the legacy shared-helper oracle (`src/erasure/replay.py`, accepted defect **C2**) and are therefore tagged `AUTHOR-REPORTED`. All AGY model checks, fuzz suites, async `COMMIT` kills, and real-TGN concurrency studies use standalone independent oracles.

# Submission Package — The Deletion That Survives a Crash

**Title:** *The Deletion That Survives a Crash: Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget*  
**Authors:** Narayanan Subramanian and Divyansh Rawat *(non-blind assumption)*

## Package Layout

```text
.
├── docs/
│   ├── manuscript.md            # Standalone submission draft (References + embedded CL-01..CL-46)
│   ├── refs.bib                 # BibTeX references
│   ├── agy_review.md            # Cumulative independent systems review (Phases 1–10)
│   ├── kt.md                    # Knowledge transfer guide
│   ├── demo_script.md           # 5-minute faculty demo script
│   ├── report.md                # Baseline technical report
│   └── paper.md                 # Earlier draft (superseded by docs/manuscript.md)
├── src/erasure/
│   ├── store.py, service.py, selective.py, journal.py, tgn.py, ...
│   ├── tgn_attn.py              # Rossi et al. TGN-A (172-dim, 4-head MHA over nbr mems) + AttnReadSet
│   ├── agy_oracle.py            # 100% standalone replay oracle (zero erasure.* imports)
│   └── concurrency.py           # View-based concurrent serving + edge_type + flag-gated CI
├── experiments/                 # Baseline, crash matrix, model checkers, real-TGN, TGN-A, _safe_out.py
├── tests/                       # 169 tests across original, AGY phases 1–10, gates 0–2, iterative audit, & cycles N+1..N+10
├── configs/                     # Dataset & budget TOML configs
├── data/                        # SNAP JODIE mooc.csv & wikipedia.csv chronological prefix
├── run/
│   ├── archive_original/        # Preserved original artifacts (12/12 SHA-256 verified)
│   ├── figures_submission/      # Main Pareto & repair-profile figures
│   ├── agy_out/phase{2..10}/    # Phase-isolated reproducible outputs & snapshots
│   ├── agy_out/phase11_remediation/ # Unconfounded storage, TGN-A, & CSV audit (29/29 SHA-256 verified)
│   ├── agy_out/cycles_n10/      # 10-cycle adversarial verification ledger & multi-seed CL-37 eval
│   └── agy_out/reruns/pending_resolved/ # Barrier-based SIGKILL (CL-04/CL-44) & dual-epoch CL-38 reruns
├── ARTIFACT_APPENDIX.md         # Exact commands & expected values for every artifact
└── README_SUBMISSION.md         # This file
```

## Quick Reproduction

```bash
python3 -m pip install -r requirements-lock.txt
shasum -a 256 -c run/agy_out/original_sha256.txt
PYTHONPATH=src:. python3 -m pytest tests/ -q
PYTHONPATH=src:. python3 -m experiments.agy_model_check_p4
PYTHONPATH=src:. python3 -m experiments.agy_c1_async_commit --output-dir run/agy_out/reruns/pending_resolved
PYTHONPATH=src:. python3 -m experiments.agy_phase11_gate3_storage
PYTHONPATH=src:. python3 -m experiments.cycle_n10_eval
```

See `ARTIFACT_APPENDIX.md` for the full command table matching every number in `docs/manuscript.md`.

## Out of Scope & Do-Not-Claim List

Do **not** claim any of the following based on this artifact:
1. Physical disk/flash page erasure or secure overwriting.
2. Legal / GDPR / regulatory compliance certification.
3. Training-weight erasure or removal of pre-deployment training events.
4. Approximate or certified graph unlearning.
5. Whole-store rollback, backup rollback, or storage-device loss tolerance.
6. Retraction of previously emitted predictions.
7. Multi-host replication or distributed writers.
8. Continuous online model retraining.
9. Network delivery ordering across separate client connections.
10. Universal sparsity/window thresholds from two dataset slices (`wikipedia`, `mooc`).
11. Cross-platform/GPU/BLAS bitwise determinism (verified only on `torch==2.12.0`, Apple M4, 1-thread CPU).
12. Parallel speedup beyond the measured worker range (`1`–`16` spawned workers; knee at `4`w).
13. Wall-clock speedup ratios without non-overlapping multi-trial CIs (lead with deterministic retry counts).
14. Multi-hop `L>=2` temporal graph attention TGN (`tgn_attn.py` implements 1-hop `4`-head attention over neighbor memories).
15. Real-data heterogeneous `edge_type` evaluation (validated on synthetic 3-type fixture only).
16. Third external unipartite TGN benchmark (Reddit/GDELT/Twitter unavailable offline; only Wikipedia and MOOC prefixes evaluated).
17. Historical node deletions predating horizon `H` or post-hoc node-feature mutations (atomic node erasure verified only when all incident edges lie within `H`).
18. Read-set coverage of cached intermediate neighbor embeddings, mutable memory pools, external feature stores, or `candidate_list_hash` filtering.
19. `per_read_attn` throughput advantage on hub-dominated workloads above ~`75%` taint (MOOC next-event TGN-A attention taint reaches `92.1%` mean / `100%` p90).
20. GPU, Linux/x86, SSD power-loss fsync, or full-length (`>=50k` events) streams.

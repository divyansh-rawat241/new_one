# AGY Phase 9 Final Report — Novelty & Generalization Push

**Stop boundary:** Phase 9 complete. **No multi-host, distributed writer, continuous training, approximate unlearning, or further milestone started.**  
**Original artifacts preserved:** `run/agy_out/original_sha256.txt` (**`12/12 OK`**).  
**Phase 8 snapshot:** `run/agy_out/phase9/phase8_snapshot.sha256` (`15` files).

---

## 1. Phase 8 Verification

- `run/agy_out/original_sha256.txt`: **`12/12 OK`**.
- `experiments.agy_phase8_verify_study_b` and `tests/test_agy_phase8.py` reproduced cleanly (`3 passed in 0.06s`, `P8_VERIFY_OK`, zero weakened tests).
- All Phase 8 substantive JSON artifacts remain byte-identical inside `run/agy_out/phase8/`.

---

## 2. Second Cold Review (Graph ML / TGN Specialist)

Commissioned as a completely fresh read-only subagent with zero Phase 1–8 context (given only `docs/manuscript.md`, `docs/refs.bib`, `ARTIFACT_APPENDIX.md`, `README_SUBMISSION.md`, and cited code/data files).

- **Scores:** Soundness **`2/4`**, Novelty **`2/4`**, Clarity **`3/4`**, Confidence **`4/5`**.
- **Overall recommendation:** **`Weak Reject`** (for a Graph ML / TGN conference; suggests rescoping to a focused systems workshop/short paper).
- **Key findings (all verified against code/CSVs):**
  1. `TGNModule.aggregate_neighbors()` is a parameter-free 1-hop rank/recency-weighted edge-feature mean — NOT Rossi et al. (2020) multi-head temporal graph attention over neighbor memories (`epochs=1` in concurrency scaling).
  2. Extreme truncation (`0.9%–1.8%` of `wikipedia.csv` `65,589` rows; `0.29%` of `mooc.csv` `411,749` rows), Wikipedia edge features truncated **`172→8` (`95.3%` discarded)**, bipartite only, no Reddit/GDELT/Twitter.
  3. Concurrent scaling/breakeven studies repeat **2 node pairs**; `submission_results.jsonl` `affected_fraction` divides by `total_nodes` (`173 → 0.167`) while `phase8_substantive.json` divides by `window_active_nodes` (`77 → 0.383`).
  4. `ReadTrackingProxy` / `PinnedView` does not cover multi-hop `k`-hop attention, cached embeddings, PyG memory pools, external feature stores, or GPU scatter.
  5. `94/100` Wikipedia and `96/100` MOOC single-event deletions leave aggregate `probe_ap_counterfactual == probe_ap_undeleted` (`max_ap_gap <= 0.0236`).
  6. `ConcurrentErasureService.append()` skips `validate_append_event()` (out-of-order timestamps) and disagrees with `canonicalize_events()` on self-loops.
  7. Missing node deletions / mutable node features; unused `candidate_list_hash` in `NbrQueryKey`.
  8. `LateGraph` (`lategraph2024`) is an un-refereed CS224W project companion repo; Study A (`CL-05`) remains `AUTHOR-REPORTED`.

---

## 3. Heterogeneous `edge_type` Validation (Part B — IMPLEMENTED & TESTED)

- **Code fix (`src/erasure/concurrency.py`):**
  1. Added optional `edge_type_by_position` parameter to `PinnedView` and enforced `key.edge_type != "all"` filtering natively inside `PinnedView._raw_neighbors()`.
  2. Caught and fixed a **real bug** in `validate_read_set()`: previously, when an append advanced `head_position` (`4 → 5`), `key.cutoff` stayed pinned at `4`, causing newly appended events matching an observed absence to be silently ignored! Advancing `key.cutoff` to `active_view.head_position` when `key.cutoff == read_set.pinned_head` catches the invalidated absence (`rejection_causes=["absence"]`).
- **Results (`run/agy_out/phase9/phase9_het_and_falsify.json`, `tests/test_agy_phase9.py`):**
  - Deleting `"follow"` (`pos=3`) invalidates `"follow"` query (`["neighborhood"]`), **preserves `"mention"` query**, refills `"follow"` strictly from surviving `"follow"` (`pos=1`, skipping `"mention"` `pos=2`), and preserves `"reply"` absence until a `"reply"` append arrives (`["absence"]`).
  - 4 workload strata (`n=100`/cell): `unrelated 0.00`, `alternating 0.50`, `affected 1.00`, `all_affected 1.00`.
  - *Scope note:* validated on a synthetic 3-type fixture; real JODIE Wikipedia/MOOC remain untyped homogeneous bipartite streams.

---

## 4. Third Dataset (Part C — NARROWED HONESTLY, OFFLINE)

- The sandbox has **no network access**, and `data/` contains only `wikipedia.csv` (`65,589` rows) and `mooc.csv` (`411,750` rows). A third standard unipartite TGN benchmark (Reddit, GDELT, or Twitter) is **`UNAVAILABLE_OFFLINE`**.
- **Disjoint late-slice structural checks on the *same* CSVs** (`run/agy_out/phase9/part_c_slice_check.json`, explicitly **not** a third external dataset):
  - `wikipedia_rows_30000_31200_H240`: `187` window nodes, mean causal node frac **`1.4%`** (p90 `2.1%`).
  - `mooc_rows_200000_201200_H240`: `115` window nodes, mean causal node frac **`18.4%`** (p90 `34.8%`).
- **Falsifier added to manuscript:** if a third standard unipartite TGN benchmark (e.g., Reddit/GDELT) shows opposite crossover or `per_read` disadvantage on realistic queries, generalization narrows strictly to the two tested bipartite slices.

---

## 5. Falsification Sprint (`D1`–`D6`, `run/agy_out/phase9/phase9_het_and_falsify.json`)

| ID | Attack | Result | Claim Status |
|---|---|---|---|
| **D1** | Exact architecture + GRU vs memoryless causal ablation | `TimeEncoder(8)`, `msg_mlp(49→32→16)`, `GRUCell(16,16)`, `scorer(61→32→1)` (`val_ap=0.8643`). Deleting `A–B` shifts non-adjacent node `D`'s GRU state **`L2=0.6117`** vs **`0.0`** memoryless. | **NARROWED** (model is 1-hop TGN-style recurrent predictor, not multi-hop attention) / GRU **SURVIVES** |
| **D2** | Direct GRU state-level erasure on real Wikipedia `600` (`wikipedia-0000580`) | `2` nodes changed with vs without event; **post-repair vs without-event = `0` bitwise memory mismatches (`exact_bitwise_state_erasure=true`)**. | **SURVIVES** |
| **D3** | Read-set completeness for real TGN caches | Zero cached neighbor embeddings, mutable memory pools, normalization stats, feature stores, or PyG caches inside `FrozenTGNKernel`. Multi-hop `k`-hop attention not supported. | **NARROWED** (1-hop pure scorer only) |
| **D4** | Node deletions & feature changes | Edge-deletion-only (`node_deletion_supported=false`, `node_feature_mutation_supported=false`). | **NARROWED** (edge-deletion-only + falsifier) |
| **D5** | Simultaneous-timestamp tie-breaking (`t=10.0`, `"ev-a"` vs `"ev-b"`) | `["ev-b", "ev-a"] → ["ev-b"]` after deleting `"ev-a"`; surviving order preserved. | **SURVIVES** (code gap in `append()` disclosed separately) |
| **D6** | Realistic query affected fraction vs `~75%` breakeven | **Wikipedia `600/120`:** actual next-event **`7.1%`** mean (`24.0%` p90). **Wikipedia `1,200/240`:** **`7.5%`** mean (`20.0%` p90). **MOOC `600/120`:** **`71.8%`** mean (**`91.0%` p90**). **MOOC `1,200/240`:** **`70.6%`** mean (**`98.0%` p90**). | **NARROWED** (`per_read` wins on sparse Wiki; borderline/loses on hub-heavy MOOC tail) |

---

## 6. Novelty Reframing

- **Synthesis of two independent cold reviews:**
  - *Systems reviewer:* Soundness `2/4`, Novelty **`2/4`**, Borderline / Weak Reject *(pre-Phase-8)*.
  - *Graph ML reviewer:* Soundness `2/4`, Novelty **`2/4`**, Clarity `3/4`, Weak Reject *(Phase-8 draft)*.
  - **Consensus:** Both reviewers converge cleanly on **Novelty `2/4`** — the paper is **not** a breakthrough concurrency primitive, **not** a multi-hop TGN architecture, and **not** a general large-scale unlearning framework. Its genuine, defensible contribution is a **systems-engineering integration**: crash-durable atomic edge erasure for frozen 1-hop GRU temporal link predictors under fixed logical storage budget `B`, direct bitwise state recovery, and an honest empirical characterization of when selective repair and optimistic per-read validation win or lose.
- **Updated do-not-claim list** (`README_SUBMISSION.md`, items 14–20 added): full multi-hop temporal attention TGN; real-data heterogeneous `edge_type`; 3rd external unipartite benchmark; node deletions/mutable node features; cached embeddings/memory pools/feature stores/`candidate_list_hash`; `per_read` advantage on hub-dominated workloads above ~`75%` taint; GPU/Linux/SSD fsync/`172`-dim Wikipedia.

---

## 7. Manuscript Revision (`docs/manuscript.md`)

- **Abstract:** Reframed to *"frozen 1-hop TGN-style recurrent link predictor"*, *"edge erasure"*, *"systems-engineering integration and empirical characterization"*; added `172→8` Wikipedia truncation, LateGraph un-refereed note, synthetic `edge_type` validation (`CL-32`), GRU state erasure (`CL-33`), realistic query taint (`CL-34`), and full out-of-scope list.
- **Contributions:** Added explicit *"What this paper is (and is not)"* paragraph; demoted concurrency to an OCC-style integration; highlighted `CL-32`–`CL-34`.
- **Added Section 8.6** (Table 4 realistic query taint, `edge_type` validation, GRU ablation + bitwise state erasure, `94/100` & `96/100` AP insensitivity, tie test, offline disjoint-slice checks).
- **Expanded Section 9** (`11` explicit threats to validity including `172→8` truncation, `epochs=1`, `append()` `validate_append_event()` gap, `total_nodes` vs `window_active_nodes` denominator, un-refereed LateGraph baseline, and multi-hop attention limit).
- **Embedded ledger expanded to `CL-01`–`CL-35`**.

---

## 8. Response to Second Reviewer

Complete point-by-point response saved to `run/agy_out/phase9/response_to_reviewer2.md` covering all `8` weaknesses (`W1`–`W8`) with honest verdicts (`7` `CONFIRMED`, `1` `PARTIAL`), decisions, actions, and manuscript locations.

---

## 9. Clean-Directory Reproduction Result

Fresh temp copy:
- `shasum -a 256 -c run/agy_out/original_sha256.txt`: **`12/12 OK`**
- `PYTHONPATH=src:. python3 -m pytest tests/ -q`: **`67 passed in 73.75s`** (`34` original + `33` extension/safety)
- `ZERO_ARCHIVE_OVERWRITES_OK`
- `CLEAN_ANON_ZERO_MATCHES`

---

## 10. Final `SUBMIT` / `NO-SUBMIT` Call

| Criterion | Status |
|---|---|
| Phase 8 verified; no tests weakened | **PASS** |
| Second cold review (Graph ML) commissioned and answered | **PASS** |
| Heterogeneous `edge_type` validation done (synthetic 3-type + absence cutoff bug fixed!) | **PASS** |
| Third dataset narrowed honestly with offline disjoint-slice checks & falsifier | **PASS** |
| Falsification sprint (`D1`–`D6`): every Graph-ML objection tested & reported | **PASS** |
| Novelty claims reframed honestly from both reviews (`2/4` consensus) | **PASS** |
| Manuscript standalone-readable, References present, no jargon, no unsupported numbers | **PASS** |
| Clean-directory reproduction passes (`67 passed`, zero overwrites, zero local paths) | **PASS** |
| Do-not-claim list updated (items 1–20) | **PASS** |

### **FINAL VERDICT: `SUBMIT (workshop only)`**

Not ready for a top-tier Graph ML or systems conference (would require multi-hop `L=2` temporal graph attention, full `172`-dim features on ≥50k-event Reddit/GDELT/Wikipedia benchmarks, real future-interaction concurrency benchmarks, and calling `validate_append_event()` inside `append()`). **Fully ready as an honest, deeply audited systems/ML workshop or course-capstone submission.**

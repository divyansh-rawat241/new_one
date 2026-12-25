# Benchmark Summary

Source: `run/real_results.jsonl` (1200 rows)

## Overall (by dataset, budget, policy)

| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | Rec p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mooc | generous (52704 B) | `dense_journal` | 40 | 4.39 | 8.17 | 0.10 | 49.8 | 52343 | 18% | 0 |
| mooc | generous (52704 B) | `periodic_replay` | 40 | 6.33 | 8.37 | 0.11 | 77.0 | 22620 | 0% | 0 |
| mooc | generous (52704 B) | `sparse_replay` | 40 | 6.28 | 8.44 | 0.10 | 77.0 | 22620 | 0% | 0 |
| mooc | generous (52704 B) | `sparse_selective` | 40 | 5.45 | 7.86 | 0.10 | 57.3 | 22620 | 0% | 0 |
| mooc | generous (52704 B) | `sparse_selective_value` | 40 | 5.34 | 8.25 | 0.11 | 51.8 | 28728 | 0% | 0 |
| mooc | medium (21960 B) | `dense_journal` | 40 | 7.97 | 8.36 | 0.10 | 101.3 | 21896 | 85% | 0 |
| mooc | medium (21960 B) | `periodic_replay` | 40 | 7.94 | 8.16 | 0.10 | 98.8 | 16428 | 0% | 0 |
| mooc | medium (21960 B) | `sparse_replay` | 40 | 8.14 | 8.44 | 0.10 | 98.8 | 16428 | 0% | 0 |
| mooc | medium (21960 B) | `sparse_selective` | 40 | 8.50 | 9.16 | 0.10 | 87.7 | 16428 | 0% | 0 |
| mooc | medium (21960 B) | `sparse_selective_value` | 40 | 7.29 | 8.64 | 0.10 | 76.8 | 17609 | 0% | 0 |
| mooc | tight (10980 B) | `dense_journal` | 40 | 8.11 | 8.77 | 7.08 | 119.0 | 8619 | 100% | 0 |
| mooc | tight (10980 B) | `periodic_replay` | 40 | 8.23 | 8.56 | 7.12 | 119.0 | 8628 | 100% | 0 |
| mooc | tight (10980 B) | `sparse_replay` | 40 | 8.13 | 8.67 | 7.12 | 119.0 | 8628 | 100% | 0 |
| mooc | tight (10980 B) | `sparse_selective` | 40 | 8.33 | 9.79 | 7.44 | 119.0 | 8625 | 100% | 0 |
| mooc | tight (10980 B) | `sparse_selective_value` | 40 | 8.66 | 9.42 | 7.42 | 119.0 | 8625 | 100% | 0 |
| wikipedia | generous (105504 B) | `dense_journal` | 40 | 1.88 | 2.74 | 0.14 | 4.8 | 82794 | 0% | 0 |
| wikipedia | generous (105504 B) | `periodic_replay` | 40 | 5.55 | 8.30 | 0.14 | 74.8 | 36979 | 0% | 0 |
| wikipedia | generous (105504 B) | `sparse_replay` | 40 | 5.69 | 8.58 | 0.14 | 74.8 | 36979 | 0% | 0 |
| wikipedia | generous (105504 B) | `sparse_selective` | 40 | 1.63 | 2.44 | 0.14 | 6.4 | 36979 | 0% | 0 |
| wikipedia | generous (105504 B) | `sparse_selective_value` | 40 | 1.83 | 2.58 | 0.14 | 5.6 | 45830 | 0% | 0 |
| wikipedia | medium (43960 B) | `dense_journal` | 40 | 8.03 | 8.21 | 0.14 | 78.1 | 43634 | 65% | 0 |
| wikipedia | medium (43960 B) | `periodic_replay` | 40 | 6.41 | 8.37 | 0.14 | 81.5 | 33052 | 0% | 0 |
| wikipedia | medium (43960 B) | `sparse_replay` | 40 | 6.75 | 9.77 | 0.15 | 81.5 | 33052 | 0% | 0 |
| wikipedia | medium (43960 B) | `sparse_selective` | 40 | 1.57 | 2.40 | 0.14 | 6.8 | 33052 | 0% | 0 |
| wikipedia | medium (43960 B) | `sparse_selective_value` | 40 | 1.70 | 2.38 | 0.14 | 7.4 | 31774 | 0% | 0 |
| wikipedia | tight (21980 B) | `dense_journal` | 40 | 8.48 | 10.26 | 7.39 | 119.0 | 17429 | 100% | 0 |
| wikipedia | tight (21980 B) | `periodic_replay` | 40 | 8.51 | 9.51 | 7.48 | 119.0 | 17438 | 100% | 0 |
| wikipedia | tight (21980 B) | `sparse_replay` | 40 | 8.68 | 9.51 | 7.47 | 119.0 | 17438 | 100% | 0 |
| wikipedia | tight (21980 B) | `sparse_selective` | 40 | 8.26 | 8.49 | 7.24 | 119.0 | 17435 | 100% | 0 |
| wikipedia | tight (21980 B) | `sparse_selective_value` | 40 | 8.54 | 9.66 | 7.47 | 119.0 | 17435 | 100% | 0 |

## Stratified Breakdown (medium budget: recent vs old, low vs high endpoint activity)

| Dataset | Policy | Stratum (medium B) | N | Del p50 (ms) | Del p95 (ms) | Neural Updates | Affected Frac |
|---|---|---|---:|---:|---:|---:|---:|
| mooc | `dense_journal` | age_bucket=old | 23 | 8.02 | 8.34 | 119.0 | 1.00 |
| mooc | `dense_journal` | age_bucket=recent | 17 | 7.90 | 8.47 | 77.4 | 0.66 |
| mooc | `periodic_replay` | age_bucket=old | 23 | 7.96 | 8.53 | 119.0 | 1.00 |
| mooc | `periodic_replay` | age_bucket=recent | 17 | 2.77 | 8.05 | 71.4 | 1.00 |
| mooc | `sparse_replay` | age_bucket=old | 23 | 8.20 | 8.45 | 119.0 | 1.00 |
| mooc | `sparse_replay` | age_bucket=recent | 17 | 2.93 | 8.26 | 71.4 | 1.00 |
| mooc | `sparse_selective` | age_bucket=old | 23 | 8.67 | 9.30 | 113.0 | 0.24 |
| mooc | `sparse_selective` | age_bucket=recent | 17 | 2.64 | 8.69 | 53.5 | 0.09 |
| mooc | `sparse_selective_value` | age_bucket=old | 23 | 8.10 | 8.68 | 102.1 | 0.24 |
| mooc | `sparse_selective_value` | age_bucket=recent | 17 | 4.29 | 4.74 | 42.5 | 0.09 |
| wikipedia | `dense_journal` | age_bucket=old | 20 | 8.08 | 8.21 | 119.0 | 1.00 |
| wikipedia | `dense_journal` | age_bucket=recent | 20 | 1.32 | 8.17 | 37.2 | 0.31 |
| wikipedia | `periodic_replay` | age_bucket=old | 20 | 8.16 | 8.38 | 119.0 | 1.00 |
| wikipedia | `periodic_replay` | age_bucket=recent | 20 | 3.68 | 4.68 | 44.0 | 1.00 |
| wikipedia | `sparse_replay` | age_bucket=old | 20 | 8.62 | 13.02 | 119.0 | 1.00 |
| wikipedia | `sparse_replay` | age_bucket=recent | 20 | 4.38 | 5.15 | 44.0 | 1.00 |
| wikipedia | `sparse_selective` | age_bucket=old | 20 | 1.86 | 2.42 | 8.6 | 0.01 |
| wikipedia | `sparse_selective` | age_bucket=recent | 20 | 1.48 | 2.09 | 5.0 | 0.01 |
| wikipedia | `sparse_selective_value` | age_bucket=old | 20 | 1.84 | 2.42 | 8.6 | 0.01 |
| wikipedia | `sparse_selective_value` | age_bucket=recent | 20 | 1.50 | 2.05 | 6.3 | 0.01 |
| mooc | `dense_journal` | activity_bucket=high | 17 | 7.99 | 8.33 | 112.1 | 0.94 |
| mooc | `dense_journal` | activity_bucket=low | 23 | 7.96 | 8.40 | 93.3 | 0.79 |
| mooc | `periodic_replay` | activity_bucket=high | 17 | 7.95 | 8.28 | 103.1 | 1.00 |
| mooc | `periodic_replay` | activity_bucket=low | 23 | 7.93 | 8.09 | 95.5 | 1.00 |
| mooc | `sparse_replay` | activity_bucket=high | 17 | 8.13 | 8.29 | 103.1 | 1.00 |
| mooc | `sparse_replay` | activity_bucket=low | 23 | 8.15 | 8.45 | 95.5 | 1.00 |
| mooc | `sparse_selective` | activity_bucket=high | 17 | 8.66 | 9.04 | 94.2 | 0.20 |
| mooc | `sparse_selective` | activity_bucket=low | 23 | 8.43 | 9.14 | 82.9 | 0.16 |
| mooc | `sparse_selective_value` | activity_bucket=high | 17 | 8.03 | 8.70 | 83.7 | 0.20 |
| mooc | `sparse_selective_value` | activity_bucket=low | 23 | 5.88 | 8.61 | 71.7 | 0.16 |
| wikipedia | `dense_journal` | activity_bucket=high | 19 | 8.00 | 8.18 | 82.7 | 0.69 |
| wikipedia | `dense_journal` | activity_bucket=low | 21 | 8.06 | 8.21 | 74.0 | 0.62 |
| wikipedia | `periodic_replay` | activity_bucket=high | 19 | 4.67 | 8.31 | 79.5 | 1.00 |
| wikipedia | `periodic_replay` | activity_bucket=low | 21 | 8.11 | 8.37 | 83.3 | 1.00 |
| wikipedia | `sparse_replay` | activity_bucket=high | 19 | 5.14 | 9.03 | 79.5 | 1.00 |
| wikipedia | `sparse_replay` | activity_bucket=low | 21 | 8.30 | 12.21 | 83.3 | 1.00 |
| wikipedia | `sparse_selective` | activity_bucket=high | 19 | 2.08 | 2.44 | 10.9 | 0.01 |
| wikipedia | `sparse_selective` | activity_bucket=low | 21 | 1.33 | 1.92 | 3.0 | 0.01 |
| wikipedia | `sparse_selective_value` | activity_bucket=high | 19 | 2.03 | 2.44 | 12.2 | 0.01 |
| wikipedia | `sparse_selective_value` | activity_bucket=low | 21 | 1.36 | 1.87 | 3.1 | 0.01 |

Figures:
- `run/figures_real/storage_vs_latency.png`
- `run/figures_real/repair_profile.png`
- `run/figures_real/affected_vs_updates.png`
- `run/figures_real/recovery_latency.png`

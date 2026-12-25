# Benchmark Summary

Source: `run/final_heldout.jsonl` (3000 rows)

## Overall (by dataset, budget, policy)

| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | Rec p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mooc | generous (52704 B) | `dense_journal` | 100 | 3.94 | 9.28 | 0.11 | 44.5 | 52343 | 18% | 0 |
| mooc | generous (52704 B) | `periodic_replay` | 100 | 5.64 | 9.55 | 0.12 | 73.1 | 23272 | 0% | 0 |
| mooc | generous (52704 B) | `sparse_replay` | 100 | 5.78 | 9.26 | 0.11 | 73.1 | 23272 | 0% | 0 |
| mooc | generous (52704 B) | `sparse_selective` | 100 | 5.12 | 8.67 | 0.11 | 51.3 | 23272 | 0% | 0 |
| mooc | generous (52704 B) | `sparse_selective_value` | 100 | 4.88 | 8.33 | 0.11 | 45.3 | 29861 | 0% | 0 |
| mooc | medium (21960 B) | `dense_journal` | 100 | 9.09 | 10.56 | 0.12 | 99.0 | 21888 | 83% | 0 |
| mooc | medium (21960 B) | `periodic_replay` | 100 | 8.97 | 9.65 | 0.12 | 95.6 | 16617 | 0% | 0 |
| mooc | medium (21960 B) | `sparse_replay` | 100 | 9.02 | 9.71 | 0.11 | 95.6 | 16617 | 0% | 0 |
| mooc | medium (21960 B) | `sparse_selective` | 100 | 9.49 | 11.26 | 0.12 | 81.4 | 16617 | 0% | 0 |
| mooc | medium (21960 B) | `sparse_selective_value` | 100 | 5.71 | 10.18 | 0.11 | 68.3 | 18164 | 0% | 0 |
| mooc | tight (10980 B) | `dense_journal` | 100 | 9.38 | 9.84 | 8.24 | 119.0 | 8619 | 100% | 0 |
| mooc | tight (10980 B) | `periodic_replay` | 100 | 9.51 | 10.25 | 8.37 | 119.0 | 8628 | 100% | 0 |
| mooc | tight (10980 B) | `sparse_replay` | 100 | 9.52 | 11.10 | 8.29 | 119.0 | 8628 | 100% | 0 |
| mooc | tight (10980 B) | `sparse_selective` | 100 | 9.34 | 10.09 | 8.19 | 119.0 | 8625 | 100% | 0 |
| mooc | tight (10980 B) | `sparse_selective_value` | 100 | 9.40 | 10.03 | 8.26 | 119.0 | 8625 | 100% | 0 |
| wikipedia | generous (105504 B) | `dense_journal` | 100 | 2.06 | 3.42 | 0.16 | 4.6 | 83114 | 0% | 0 |
| wikipedia | generous (105504 B) | `periodic_replay` | 100 | 5.82 | 9.01 | 0.16 | 73.1 | 37299 | 0% | 0 |
| wikipedia | generous (105504 B) | `sparse_replay` | 100 | 6.36 | 9.56 | 0.16 | 73.1 | 37299 | 0% | 0 |
| wikipedia | generous (105504 B) | `sparse_selective` | 100 | 1.77 | 2.94 | 0.16 | 6.0 | 37299 | 0% | 0 |
| wikipedia | generous (105504 B) | `sparse_selective_value` | 100 | 2.03 | 3.20 | 0.16 | 5.3 | 46328 | 0% | 0 |
| wikipedia | medium (43960 B) | `dense_journal` | 100 | 8.62 | 9.48 | 0.16 | 78.0 | 43622 | 65% | 0 |
| wikipedia | medium (43960 B) | `periodic_replay` | 100 | 6.47 | 9.41 | 0.16 | 80.9 | 33117 | 0% | 0 |
| wikipedia | medium (43960 B) | `sparse_replay` | 100 | 7.80 | 9.75 | 0.16 | 80.9 | 33117 | 0% | 0 |
| wikipedia | medium (43960 B) | `sparse_selective` | 100 | 1.84 | 2.99 | 0.15 | 6.6 | 33117 | 0% | 0 |
| wikipedia | medium (43960 B) | `sparse_selective_value` | 100 | 1.86 | 2.93 | 0.16 | 7.1 | 31826 | 0% | 0 |
| wikipedia | tight (21980 B) | `dense_journal` | 100 | 9.18 | 10.28 | 7.94 | 119.0 | 17429 | 100% | 0 |
| wikipedia | tight (21980 B) | `periodic_replay` | 100 | 8.98 | 10.22 | 7.66 | 119.0 | 17438 | 100% | 0 |
| wikipedia | tight (21980 B) | `sparse_replay` | 100 | 9.26 | 10.57 | 7.96 | 119.0 | 17438 | 100% | 0 |
| wikipedia | tight (21980 B) | `sparse_selective` | 100 | 9.22 | 10.31 | 7.88 | 119.0 | 17435 | 100% | 0 |
| wikipedia | tight (21980 B) | `sparse_selective_value` | 100 | 9.19 | 9.79 | 7.89 | 119.0 | 17435 | 100% | 0 |

## Stratified Breakdown (medium budget: recent vs old, low vs high endpoint activity)

| Dataset | Policy | Stratum (medium B) | N | Del p50 (ms) | Del p95 (ms) | Neural Updates | Affected Frac |
|---|---|---|---:|---:|---:|---:|---:|
| mooc | `dense_journal` | age_bucket=old | 48 | 9.18 | 10.03 | 119.0 | 1.00 |
| mooc | `dense_journal` | age_bucket=recent | 52 | 9.00 | 10.91 | 80.6 | 0.68 |
| mooc | `periodic_replay` | age_bucket=old | 48 | 9.16 | 9.59 | 119.0 | 1.00 |
| mooc | `periodic_replay` | age_bucket=recent | 52 | 6.09 | 9.75 | 74.0 | 1.00 |
| mooc | `sparse_replay` | age_bucket=old | 48 | 9.16 | 9.72 | 119.0 | 1.00 |
| mooc | `sparse_replay` | age_bucket=recent | 52 | 8.77 | 9.62 | 74.0 | 1.00 |
| mooc | `sparse_selective` | age_bucket=old | 48 | 9.99 | 11.35 | 110.0 | 0.23 |
| mooc | `sparse_selective` | age_bucket=recent | 52 | 3.71 | 10.63 | 54.9 | 0.09 |
| mooc | `sparse_selective_value` | age_bucket=old | 48 | 9.27 | 10.27 | 97.5 | 0.23 |
| mooc | `sparse_selective_value` | age_bucket=recent | 52 | 4.98 | 5.91 | 41.4 | 0.09 |
| wikipedia | `dense_journal` | age_bucket=old | 49 | 8.88 | 9.66 | 119.0 | 1.00 |
| wikipedia | `dense_journal` | age_bucket=recent | 51 | 1.52 | 9.27 | 38.6 | 0.32 |
| wikipedia | `periodic_replay` | age_bucket=old | 49 | 9.06 | 9.45 | 119.0 | 1.00 |
| wikipedia | `periodic_replay` | age_bucket=recent | 51 | 4.81 | 5.23 | 44.3 | 1.00 |
| wikipedia | `sparse_replay` | age_bucket=old | 49 | 9.21 | 11.24 | 119.0 | 1.00 |
| wikipedia | `sparse_replay` | age_bucket=recent | 51 | 5.01 | 6.07 | 44.3 | 1.00 |
| wikipedia | `sparse_selective` | age_bucket=old | 49 | 2.21 | 3.09 | 9.4 | 0.01 |
| wikipedia | `sparse_selective` | age_bucket=recent | 51 | 1.72 | 2.36 | 4.0 | 0.01 |
| wikipedia | `sparse_selective_value` | age_bucket=old | 49 | 2.20 | 3.03 | 9.4 | 0.01 |
| wikipedia | `sparse_selective_value` | age_bucket=recent | 51 | 1.67 | 2.34 | 4.9 | 0.01 |
| mooc | `dense_journal` | activity_bucket=high | 47 | 9.08 | 10.10 | 99.1 | 0.84 |
| mooc | `dense_journal` | activity_bucket=low | 53 | 9.13 | 10.71 | 98.9 | 0.83 |
| mooc | `periodic_replay` | activity_bucket=high | 47 | 8.95 | 9.59 | 96.0 | 1.00 |
| mooc | `periodic_replay` | activity_bucket=low | 53 | 9.01 | 9.74 | 95.2 | 1.00 |
| mooc | `sparse_replay` | activity_bucket=high | 47 | 9.15 | 9.71 | 96.0 | 1.00 |
| mooc | `sparse_replay` | activity_bucket=low | 53 | 8.92 | 9.70 | 95.2 | 1.00 |
| mooc | `sparse_selective` | activity_bucket=high | 47 | 9.48 | 11.21 | 83.5 | 0.16 |
| mooc | `sparse_selective` | activity_bucket=low | 53 | 9.50 | 11.06 | 79.5 | 0.16 |
| mooc | `sparse_selective_value` | activity_bucket=high | 47 | 5.58 | 10.22 | 68.3 | 0.16 |
| mooc | `sparse_selective_value` | activity_bucket=low | 53 | 5.84 | 9.92 | 68.3 | 0.16 |
| wikipedia | `dense_journal` | activity_bucket=high | 45 | 8.72 | 9.40 | 93.4 | 0.78 |
| wikipedia | `dense_journal` | activity_bucket=low | 55 | 8.49 | 9.58 | 65.4 | 0.55 |
| wikipedia | `periodic_replay` | activity_bucket=high | 45 | 8.76 | 9.42 | 89.7 | 1.00 |
| wikipedia | `periodic_replay` | activity_bucket=low | 55 | 5.00 | 9.38 | 73.7 | 1.00 |
| wikipedia | `sparse_replay` | activity_bucket=high | 45 | 8.93 | 9.65 | 89.7 | 1.00 |
| wikipedia | `sparse_replay` | activity_bucket=low | 55 | 5.65 | 9.81 | 73.7 | 1.00 |
| wikipedia | `sparse_selective` | activity_bucket=high | 45 | 2.38 | 3.10 | 11.7 | 0.01 |
| wikipedia | `sparse_selective` | activity_bucket=low | 55 | 1.64 | 2.19 | 2.5 | 0.01 |
| wikipedia | `sparse_selective_value` | activity_bucket=high | 45 | 2.32 | 3.06 | 12.7 | 0.01 |
| wikipedia | `sparse_selective_value` | activity_bucket=low | 55 | 1.64 | 2.19 | 2.5 | 0.01 |

Figures:
- `run/figures_final/storage_vs_latency.png`
- `run/figures_final/repair_profile.png`
- `run/figures_final/affected_vs_updates.png`
- `run/figures_final/recovery_latency.png`

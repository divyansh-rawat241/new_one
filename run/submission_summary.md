# Benchmark Summary

Source: `run/submission_results.jsonl` (3000 rows)

## Overall (by dataset, budget, policy)

| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | Rec p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mooc | generous (82320 B) | `dense_journal` | 100 | 7.74 | 16.49 | 0.13 | 118.3 | 81979 | 40% | 0 |
| mooc | generous (82320 B) | `periodic_replay` | 100 | 9.05 | 16.18 | 0.13 | 137.8 | 42881 | 0% | 0 |
| mooc | generous (82320 B) | `sparse_replay` | 100 | 9.03 | 16.23 | 0.13 | 137.8 | 42881 | 0% | 0 |
| mooc | generous (82320 B) | `sparse_selective` | 100 | 9.36 | 17.23 | 0.13 | 105.0 | 42881 | 0% | 0 |
| mooc | generous (82320 B) | `sparse_selective_value` | 100 | 8.99 | 17.39 | 0.13 | 96.6 | 49881 | 0% | 0 |
| mooc | medium (34300 B) | `dense_journal` | 100 | 16.19 | 17.10 | 0.14 | 220.3 | 34107 | 92% | 0 |
| mooc | medium (34300 B) | `periodic_replay` | 100 | 15.84 | 16.11 | 0.13 | 201.0 | 25937 | 0% | 0 |
| mooc | medium (34300 B) | `sparse_replay` | 100 | 15.96 | 16.37 | 0.13 | 201.0 | 25937 | 0% | 0 |
| mooc | medium (34300 B) | `sparse_selective` | 100 | 17.48 | 18.15 | 0.13 | 179.5 | 25937 | 0% | 0 |
| mooc | medium (34300 B) | `sparse_selective_value` | 100 | 16.29 | 18.17 | 0.13 | 160.9 | 27882 | 0% | 0 |
| mooc | tight (17150 B) | `dense_journal` | 100 | 16.10 | 16.48 | 14.68 | 239.0 | 13556 | 100% | 0 |
| mooc | tight (17150 B) | `periodic_replay` | 100 | 16.06 | 16.34 | 14.66 | 239.0 | 13565 | 100% | 0 |
| mooc | tight (17150 B) | `sparse_replay` | 100 | 16.06 | 16.42 | 14.62 | 239.0 | 13565 | 100% | 0 |
| mooc | tight (17150 B) | `sparse_selective` | 100 | 16.10 | 16.34 | 14.66 | 239.0 | 13562 | 100% | 0 |
| mooc | tight (17150 B) | `sparse_selective_value` | 100 | 16.06 | 16.52 | 14.68 | 239.0 | 13562 | 100% | 0 |
| wikipedia | generous (201840 B) | `dense_journal` | 100 | 3.43 | 4.65 | 0.23 | 4.2 | 161295 | 0% | 0 |
| wikipedia | generous (201840 B) | `periodic_replay` | 100 | 12.12 | 17.44 | 0.24 | 143.4 | 82652 | 0% | 0 |
| wikipedia | generous (201840 B) | `sparse_replay` | 100 | 12.30 | 17.83 | 0.24 | 143.4 | 82652 | 0% | 0 |
| wikipedia | generous (201840 B) | `sparse_selective` | 100 | 3.08 | 4.63 | 0.24 | 5.9 | 82652 | 0% | 0 |
| wikipedia | generous (201840 B) | `sparse_selective_value` | 100 | 4.09 | 5.56 | 0.24 | 5.0 | 98715 | 0% | 0 |
| wikipedia | medium (84100 B) | `dense_journal` | 100 | 16.35 | 16.68 | 0.23 | 172.6 | 82676 | 72% | 0 |
| wikipedia | medium (84100 B) | `periodic_replay` | 100 | 16.45 | 16.85 | 0.23 | 203.0 | 60964 | 0% | 0 |
| wikipedia | medium (84100 B) | `sparse_replay` | 100 | 16.68 | 17.21 | 0.23 | 203.0 | 60964 | 0% | 0 |
| wikipedia | medium (84100 B) | `sparse_selective` | 100 | 2.52 | 4.50 | 0.23 | 7.9 | 60964 | 0% | 0 |
| wikipedia | medium (84100 B) | `sparse_selective_value` | 100 | 2.68 | 4.03 | 0.23 | 8.7 | 64759 | 0% | 0 |
| wikipedia | tight (42050 B) | `dense_journal` | 100 | 16.96 | 18.65 | 15.02 | 239.0 | 33486 | 100% | 0 |
| wikipedia | tight (42050 B) | `periodic_replay` | 100 | 16.84 | 17.18 | 14.89 | 239.0 | 33495 | 100% | 0 |
| wikipedia | tight (42050 B) | `sparse_replay` | 100 | 16.87 | 17.52 | 14.90 | 239.0 | 33495 | 100% | 0 |
| wikipedia | tight (42050 B) | `sparse_selective` | 100 | 17.09 | 18.27 | 15.06 | 239.0 | 33492 | 100% | 0 |
| wikipedia | tight (42050 B) | `sparse_selective_value` | 100 | 16.96 | 17.54 | 15.03 | 239.0 | 33492 | 100% | 0 |

## Stratified Breakdown (medium budget: recent vs old, low vs high endpoint activity)

| Dataset | Policy | Stratum (medium B) | N | Del p50 (ms) | Del p95 (ms) | Neural Updates | Affected Frac |
|---|---|---|---:|---:|---:|---:|---:|
| mooc | `dense_journal` | age_bucket=old | 49 | 16.16 | 17.02 | 239.0 | 1.00 |
| mooc | `dense_journal` | age_bucket=recent | 51 | 16.20 | 17.17 | 202.4 | 0.85 |
| mooc | `periodic_replay` | age_bucket=old | 49 | 15.89 | 16.17 | 239.0 | 1.00 |
| mooc | `periodic_replay` | age_bucket=recent | 51 | 15.76 | 16.07 | 164.5 | 1.00 |
| mooc | `sparse_replay` | age_bucket=old | 49 | 16.06 | 16.41 | 239.0 | 1.00 |
| mooc | `sparse_replay` | age_bucket=recent | 51 | 15.87 | 16.30 | 164.5 | 1.00 |
| mooc | `sparse_selective` | age_bucket=old | 49 | 17.72 | 18.13 | 224.0 | 0.25 |
| mooc | `sparse_selective` | age_bucket=recent | 51 | 17.00 | 18.01 | 136.7 | 0.09 |
| mooc | `sparse_selective_value` | age_bucket=old | 49 | 17.62 | 18.18 | 219.5 | 0.25 |
| mooc | `sparse_selective_value` | age_bucket=recent | 51 | 6.45 | 18.01 | 104.6 | 0.09 |
| wikipedia | `dense_journal` | age_bucket=old | 54 | 16.45 | 16.76 | 239.0 | 1.00 |
| wikipedia | `dense_journal` | age_bucket=recent | 46 | 2.15 | 16.48 | 94.7 | 0.39 |
| wikipedia | `periodic_replay` | age_bucket=old | 54 | 16.51 | 16.84 | 239.0 | 1.00 |
| wikipedia | `periodic_replay` | age_bucket=recent | 46 | 16.30 | 16.83 | 160.7 | 1.00 |
| wikipedia | `sparse_replay` | age_bucket=old | 54 | 16.78 | 17.13 | 239.0 | 1.00 |
| wikipedia | `sparse_replay` | age_bucket=recent | 46 | 16.34 | 17.31 | 160.7 | 1.00 |
| wikipedia | `sparse_selective` | age_bucket=old | 54 | 2.63 | 3.70 | 6.2 | 0.01 |
| wikipedia | `sparse_selective` | age_bucket=recent | 46 | 2.40 | 4.60 | 9.9 | 0.01 |
| wikipedia | `sparse_selective_value` | age_bucket=old | 54 | 2.68 | 4.32 | 6.5 | 0.01 |
| wikipedia | `sparse_selective_value` | age_bucket=recent | 46 | 2.64 | 3.99 | 11.2 | 0.01 |
| mooc | `dense_journal` | activity_bucket=high | 53 | 16.24 | 16.95 | 217.3 | 0.91 |
| mooc | `dense_journal` | activity_bucket=low | 47 | 16.15 | 17.35 | 223.8 | 0.94 |
| mooc | `periodic_replay` | activity_bucket=high | 53 | 15.84 | 16.05 | 193.7 | 1.00 |
| mooc | `periodic_replay` | activity_bucket=low | 47 | 15.85 | 16.18 | 209.2 | 1.00 |
| mooc | `sparse_replay` | activity_bucket=high | 53 | 15.98 | 16.45 | 193.7 | 1.00 |
| mooc | `sparse_replay` | activity_bucket=low | 47 | 15.93 | 16.18 | 209.2 | 1.00 |
| mooc | `sparse_selective` | activity_bucket=high | 53 | 17.59 | 18.14 | 185.5 | 0.20 |
| mooc | `sparse_selective` | activity_bucket=low | 47 | 17.40 | 18.13 | 172.8 | 0.13 |
| mooc | `sparse_selective_value` | activity_bucket=high | 53 | 17.19 | 18.16 | 178.8 | 0.20 |
| mooc | `sparse_selective_value` | activity_bucket=low | 47 | 15.87 | 18.13 | 140.6 | 0.13 |
| wikipedia | `dense_journal` | activity_bucket=high | 50 | 16.26 | 16.74 | 154.0 | 0.64 |
| wikipedia | `dense_journal` | activity_bucket=low | 50 | 16.43 | 16.66 | 191.3 | 0.80 |
| wikipedia | `periodic_replay` | activity_bucket=high | 50 | 16.34 | 16.91 | 191.0 | 1.00 |
| wikipedia | `periodic_replay` | activity_bucket=low | 50 | 16.50 | 16.81 | 215.0 | 1.00 |
| wikipedia | `sparse_replay` | activity_bucket=high | 50 | 16.77 | 17.55 | 191.0 | 1.00 |
| wikipedia | `sparse_replay` | activity_bucket=low | 50 | 16.52 | 17.09 | 215.0 | 1.00 |
| wikipedia | `sparse_selective` | activity_bucket=high | 50 | 2.81 | 4.64 | 13.0 | 0.01 |
| wikipedia | `sparse_selective` | activity_bucket=low | 50 | 2.37 | 2.82 | 2.9 | 0.01 |
| wikipedia | `sparse_selective_value` | activity_bucket=high | 50 | 2.94 | 4.40 | 13.8 | 0.01 |
| wikipedia | `sparse_selective_value` | activity_bucket=low | 50 | 2.51 | 3.09 | 3.6 | 0.01 |

Figures:
- `run/figures_submission/storage_vs_latency.png`
- `run/figures_submission/repair_profile.png`
- `run/figures_submission/affected_vs_updates.png`
- `run/figures_submission/recovery_latency.png`

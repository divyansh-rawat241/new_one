# Benchmark Summary

Source: `run/real_mooc.jsonl` (600 rows)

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

Figures:
- `run/figures_mooc/storage_vs_latency.png`
- `run/figures_mooc/repair_profile.png`
- `run/figures_mooc/affected_vs_updates.png`
- `run/figures_mooc/recovery_latency.png`

# Benchmark Summary

Source: `run/results.jsonl` (480 rows)

## Overall (by dataset, budget, policy)

| Dataset | Budget | Policy | N | Del p50 (ms) | Del p95 (ms) | Rec p50 (ms) | Neural Updates | Repair Bytes | Fallback | Mismatches |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic_hub_heavy | generous (79200 B) | `dense_journal` | 20 | 1.79 | 5.84 | 0.10 | 19.6 | 47769 | 0% | 0 |
| synthetic_hub_heavy | generous (79200 B) | `periodic_replay` | 20 | 4.18 | 5.84 | 0.09 | 47.0 | 14789 | 0% | 0 |
| synthetic_hub_heavy | generous (79200 B) | `sparse_replay` | 20 | 4.19 | 5.96 | 0.09 | 47.0 | 14789 | 0% | 0 |
| synthetic_hub_heavy | generous (79200 B) | `sparse_selective` | 20 | 2.08 | 7.14 | 0.10 | 26.9 | 14789 | 0% | 0 |
| synthetic_hub_heavy | medium (19800 B) | `dense_journal` | 20 | 5.84 | 6.13 | 0.10 | 51.6 | 19625 | 60% | 0 |
| synthetic_hub_heavy | medium (19800 B) | `periodic_replay` | 20 | 4.64 | 6.04 | 0.09 | 55.0 | 11715 | 0% | 0 |
| synthetic_hub_heavy | medium (19800 B) | `sparse_replay` | 20 | 4.73 | 6.18 | 0.09 | 55.0 | 11715 | 0% | 0 |
| synthetic_hub_heavy | medium (19800 B) | `sparse_selective` | 20 | 2.92 | 6.34 | 0.10 | 32.2 | 11715 | 0% | 0 |
| synthetic_hub_heavy | tight (5940 B) | `dense_journal` | 20 | 6.02 | 6.10 | 5.21 | 85.0 | 4258 | 100% | 0 |
| synthetic_hub_heavy | tight (5940 B) | `periodic_replay` | 20 | 5.99 | 6.75 | 5.11 | 85.0 | 4267 | 100% | 0 |
| synthetic_hub_heavy | tight (5940 B) | `sparse_replay` | 20 | 6.02 | 6.22 | 5.19 | 85.0 | 4267 | 100% | 0 |
| synthetic_hub_heavy | tight (5940 B) | `sparse_selective` | 20 | 6.03 | 6.74 | 5.24 | 85.0 | 4264 | 100% | 0 |
| synthetic_sparse_components | generous (79200 B) | `dense_journal` | 20 | 1.41 | 1.99 | 0.09 | 3.5 | 47234 | 0% | 0 |
| synthetic_sparse_components | generous (79200 B) | `periodic_replay` | 20 | 4.16 | 6.08 | 0.09 | 52.0 | 13574 | 0% | 0 |
| synthetic_sparse_components | generous (79200 B) | `sparse_replay` | 20 | 4.36 | 6.01 | 0.09 | 52.0 | 13574 | 0% | 0 |
| synthetic_sparse_components | generous (79200 B) | `sparse_selective` | 20 | 1.23 | 1.67 | 0.09 | 4.7 | 13574 | 0% | 0 |
| synthetic_sparse_components | medium (19800 B) | `dense_journal` | 20 | 5.67 | 5.84 | 0.08 | 55.9 | 19502 | 65% | 0 |
| synthetic_sparse_components | medium (19800 B) | `periodic_replay` | 20 | 4.09 | 5.83 | 0.08 | 52.0 | 13574 | 0% | 0 |
| synthetic_sparse_components | medium (19800 B) | `sparse_replay` | 20 | 4.08 | 5.87 | 0.08 | 52.0 | 13574 | 0% | 0 |
| synthetic_sparse_components | medium (19800 B) | `sparse_selective` | 20 | 1.23 | 1.66 | 0.09 | 4.7 | 13574 | 0% | 0 |
| synthetic_sparse_components | tight (5940 B) | `dense_journal` | 20 | 5.92 | 5.99 | 5.07 | 85.0 | 4274 | 100% | 0 |
| synthetic_sparse_components | tight (5940 B) | `periodic_replay` | 20 | 5.92 | 6.08 | 5.01 | 85.0 | 4283 | 100% | 0 |
| synthetic_sparse_components | tight (5940 B) | `sparse_replay` | 20 | 5.94 | 6.22 | 5.13 | 85.0 | 4283 | 100% | 0 |
| synthetic_sparse_components | tight (5940 B) | `sparse_selective` | 20 | 5.91 | 5.95 | 5.04 | 85.0 | 4280 | 100% | 0 |

## Stratified Breakdown (medium budget: recent vs old, low vs high endpoint activity)

| Dataset | Policy | Stratum (medium B) | N | Del p50 (ms) | Del p95 (ms) | Neural Updates | Affected Frac |
|---|---|---|---:|---:|---:|---:|---:|
| synthetic_hub_heavy | `dense_journal` | age_bucket=old | 10 | 5.96 | 6.15 | 85.0 | 1.00 |
| synthetic_hub_heavy | `dense_journal` | age_bucket=recent | 10 | 1.08 | 5.89 | 18.2 | 0.26 |
| synthetic_hub_heavy | `periodic_replay` | age_bucket=old | 10 | 5.84 | 6.05 | 85.0 | 1.00 |
| synthetic_hub_heavy | `periodic_replay` | age_bucket=recent | 10 | 2.28 | 3.49 | 25.0 | 1.00 |
| synthetic_hub_heavy | `sparse_replay` | age_bucket=old | 10 | 5.97 | 6.19 | 85.0 | 1.00 |
| synthetic_hub_heavy | `sparse_replay` | age_bucket=recent | 10 | 2.35 | 3.60 | 25.0 | 1.00 |
| synthetic_hub_heavy | `sparse_selective` | age_bucket=old | 10 | 6.02 | 6.59 | 53.7 | 0.51 |
| synthetic_hub_heavy | `sparse_selective` | age_bucket=recent | 10 | 1.55 | 4.41 | 10.7 | 0.15 |
| synthetic_sparse_components | `dense_journal` | age_bucket=old | 10 | 5.69 | 5.83 | 85.0 | 1.00 |
| synthetic_sparse_components | `dense_journal` | age_bucket=recent | 10 | 1.14 | 5.78 | 26.7 | 0.34 |
| synthetic_sparse_components | `periodic_replay` | age_bucket=old | 10 | 4.72 | 5.91 | 71.0 | 1.00 |
| synthetic_sparse_components | `periodic_replay` | age_bucket=recent | 10 | 2.79 | 3.53 | 33.0 | 1.00 |
| synthetic_sparse_components | `sparse_replay` | age_bucket=old | 10 | 4.71 | 5.87 | 71.0 | 1.00 |
| synthetic_sparse_components | `sparse_replay` | age_bucket=recent | 10 | 2.90 | 3.58 | 33.0 | 1.00 |
| synthetic_sparse_components | `sparse_selective` | age_bucket=old | 10 | 1.43 | 1.75 | 6.8 | 0.08 |
| synthetic_sparse_components | `sparse_selective` | age_bucket=recent | 10 | 1.11 | 1.23 | 2.5 | 0.06 |
| synthetic_hub_heavy | `dense_journal` | activity_bucket=high | 9 | 5.91 | 6.12 | 67.1 | 0.81 |
| synthetic_hub_heavy | `dense_journal` | activity_bucket=low | 11 | 1.17 | 6.14 | 38.9 | 0.48 |
| synthetic_hub_heavy | `periodic_replay` | activity_bucket=high | 9 | 5.77 | 6.06 | 60.6 | 1.00 |
| synthetic_hub_heavy | `periodic_replay` | activity_bucket=low | 11 | 3.51 | 5.89 | 50.5 | 1.00 |
| synthetic_hub_heavy | `sparse_replay` | activity_bucket=high | 9 | 5.86 | 6.13 | 60.6 | 1.00 |
| synthetic_hub_heavy | `sparse_replay` | activity_bucket=low | 11 | 3.52 | 6.10 | 50.5 | 1.00 |
| synthetic_hub_heavy | `sparse_selective` | activity_bucket=high | 9 | 5.92 | 6.61 | 50.4 | 0.55 |
| synthetic_hub_heavy | `sparse_selective` | activity_bucket=low | 11 | 1.69 | 5.41 | 17.3 | 0.16 |
| synthetic_sparse_components | `dense_journal` | activity_bucket=high | 13 | 5.68 | 5.84 | 72.3 | 0.86 |
| synthetic_sparse_components | `dense_journal` | activity_bucket=low | 7 | 1.09 | 5.78 | 25.3 | 0.33 |
| synthetic_sparse_components | `periodic_replay` | activity_bucket=high | 13 | 4.63 | 5.89 | 60.4 | 1.00 |
| synthetic_sparse_components | `periodic_replay` | activity_bucket=low | 7 | 2.24 | 4.74 | 36.4 | 1.00 |
| synthetic_sparse_components | `sparse_replay` | activity_bucket=high | 13 | 4.67 | 5.87 | 60.4 | 1.00 |
| synthetic_sparse_components | `sparse_replay` | activity_bucket=low | 7 | 2.40 | 4.71 | 36.4 | 1.00 |
| synthetic_sparse_components | `sparse_selective` | activity_bucket=high | 13 | 1.39 | 1.73 | 5.8 | 0.08 |
| synthetic_sparse_components | `sparse_selective` | activity_bucket=low | 7 | 1.09 | 1.26 | 2.6 | 0.06 |

Figures:
- `run/figures/storage_vs_latency.png`
- `run/figures/affected_vs_updates.png`
- `run/figures/recovery_latency.png`

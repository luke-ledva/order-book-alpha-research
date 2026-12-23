# Frozen post-pilot predictive study

**Evaluation:** December 21, 2026 04:35:00 UTC to December 23, 2026 14:32:46 UTC. Code commit `f883ddc`, snapshot hash in the protocol. One chronological evaluation after the pre-outcome A10 audit and corrections. H6 was deliberately withheld before opening the holdout.

## Data quality and chronology

| Measure | Feed 1 (primary) | Feed 2 (quality only) |
|---|---:|---:|
| Closed raw segments | 59 | 60 |
| Reconstructed book records | 15,905,362 | 16,064,269 |
| CRC32-verified | 100% | 100% |
| Trade records | 406,981 | 411,252 |
| Fresh common-grid coverage | 98.85% | 98.86% |

Common grid: 208,667 seconds; 206,209 seconds both fresh, with 96.78% exact top-of-book agreement conditional on freshness. The same clock adjustment was seen on both feeds; ±120s was censored around it. They observe the same market, and are not pooled for inference. Primary train/validation/test valid row counts: 124,905 / 39,532 / 41,704 after purges/embargoes. The pilot was excluded. The holdout covers ~11.6 hours of valid seconds. No raw or per-event data is publicly included.

## Predictive hypotheses

Predefined 22-row family, centered two-sided time-block bootstrap (1,000 draws, 5-minute blocks), percentile intervals, BH adjustment; directional support requires positive point estimate and q < 0.10. The p-value resolution is approximately 0.001, not zero. Tests are related, not independent trials. See the complete machine-readable table for each estimate, interval and q-value.

| Family | Positive with q < 0.10 | Interpretation |
|---|---:|---|
| H1 | 9/9 | Displayed imbalance predicts midpoint changes at all depths and horizons in this sample. |
| H2 | 2/3 | OFI adds small paired held-out log-loss gains at 1s and 5s; not at 30s. |
| H3 | 3/3 | Microprice beats a recent midpoint trend among nonzero labels and nonzero predictions. |
| H4 | 0/3 | Incremental trade pressure beyond book features is not supported. |
| H5 | 2/4 | Both OBI and OFI correlations increase from 1s to 5s, then decrease at 30s. The stipulated monotonic decay fails. |
| H6 | Not tested | Audit identified economically material execution defects; no sign or profitability conclusion. |

| Five-level OBI horizon | Spearman rho | 95% CI |
|---|---:|---|
| 1s | 0.323 | [0.313, 0.335] |
| 5s | 0.395 | [0.375, 0.414] |
| 30s | 0.176 | [0.149, 0.205] |

H2 matched-sample log-loss gains at 1s and 5s were 0.00114 and 0.000383 respectively, small relative to model loss. H4 is not a proof of no effect. All three lagged-60s placebo intervals include zero; the partial-rank-correlation sensitivity retains positive signs after conditioning on the previous second's move. These six robustness comparisons are exploratory, not in the primary family.

## Directional model

Tuned logistic regularization (C=0.01 selected on validation at all horizons). Accuracy is conditional on the future midpoint changing and features being complete; it is **not** a success rate across all decision seconds, a trade win rate, or an unconditional trading signal. Different models have different complete-case sets; incremental conclusions come from the matched H2/H4 nested tests, not comparisons of the raw accuracy numbers.

| Horizon | Tuned model test n | Accuracy | Majority baseline | ROC AUC |
|---|---:|---:|---:|---:|
| 1s | 9,114 | 77.62% | 51.14% | 0.860 |
| 5s | 23,852 | 69.78% | 50.56% | 0.768 |
| 30s | 35,656 | 57.05% | 51.37% | 0.596 |

![Frozen predictive results](figures/frozen_predictability.png)

## What remains open

The study does not establish persistence beyond the short holdout, other venues, or feasible execution. The A10 protocol explicitly leaves H6 unresolved because the legacy simulator permits premature passive fills, selects aggressive entries using future exit liquidity, and lacks prespecified economics uncertainty and inventory/capital tracking. It must be repaired before a new economic test. The first 15-minute pilot is superseded. The data gate and code were frozen before the post-pilot predictive outcomes; the holdout is now observed and cannot be treated as a new blind test. No result-driven retuning or rerun was performed.

Files: `results/frozen_20261223/{protocol,summary,data_quality,replay_feed1,replay_feed2}.json`, `hypothesis_tests.csv`, `models.csv`, `robustness.csv`, and calibration CSVs. `scripts/check_frozen_outputs.py` checks aggregate consistency without re-running the research. Historical raw inputs are local only; code and sample fixtures reproduce offline without the historical data.

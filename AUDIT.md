# Audit log

Running record of defects found in this project, how each was fixed, and what is still open. Every entry names the
test or check that now guards it. The final independent audit (before any publication) will extend this file.

## Defects found and fixed

| # | Where | Defect | Effect if uncorrected | Fix and guard |
|---|---|---|---|---|
| 1 | `pipeline.py` (execution) | Traded rows were selected with `direction_rows`, which drops rows whose realised move is zero. | Trade selection used the future outcome (look-ahead selection), which biases economics upward. | Traded set uses feature availability only. Guard: `test_execution_signal_set_does_not_depend_on_labels`. |
| 2 | `execution.py` (passive) | Passive exit was fixed at signal time + horizon, not fill time + horizon. | A late fill got almost no holding period, so its PnL was measured over the wrong interval. | Exit is fill time + horizon + latency. Guard: `test_passive_fills_only_on_trade_through_and_exits_after_fill`. |
| 3 | `execution.py` (passive) | Per-signal pandas mask over the full trade table, and the whole simulation re-run for every fee level. | Too slow for 8-hour sessions with a 4 x 4 fee grid, and the fee grid could in principle change which trades occur. | Gross paths are simulated once per execution variant, then fees are applied. Guard: `test_fees_are_applied_per_leg...`. |
| 4 | `dataset.py` (OFI) | OFI windows silently added zero for over-long gaps. | A window that spans a gap looked like no order-flow change, understating or distorting OFI. | Windows containing a gap are undefined (NaN). Guards: `test_ofi_is_undefined_across_an_over_long_gap`, `test_ofi_level1_matches_cont_kukanov_stoikov_by_hand`. |
| 5 | `research.py` (bootstrap) | p-value from percentile inversion, `2*min(P(draw<=0), P(draw>=0))`. | Not a valid test of H0 (the bootstrap distribution is not centred under H0). | Centred test: share of draws at least as far from the estimate as zero is from the estimate. Guard: `test_bootstrap_p_value_distinguishes_signal_from_noise`. |
| 6 | Environment | `pyproject.toml` required Python 3.10+, but the working venv was 3.9. Scripts needed manual `sys.path` edits. NumPy 2.0.2 raised a spurious `divide by zero in matmul` under `filterwarnings=error`. | Non-reproducible install; tests failed on the recommended stack. | Python 3.12 venv (`.venv312`), pinned versions (numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, pyarrow 17.0.0, scipy 1.13.1, matplotlib 3.9.4, websockets 13.1), editable install. The warning does not occur with the pinned NumPy. |
| 7 | `research.py` (split) | A short session produced an empty validation set after the 30 s purge, failing silently with NaN. | Results from a meaningless split. | `chronological_split` raises an error if any split is empty. Guard: pipeline test and smoke run. |
| 8 | `pipeline.py` (model 3) | If no validation fit produced a log-loss, `best` was `None` and the script crashed. | Crash, not a wrong result. | Falls back to C = 1.0 and says so in the output. |
| 9 | `dataset.py` (OFI) | Earlier, the OBI check compared against the wrong book state. | Test was wrong, not the code. | Corrected to the state visible at the grid time. Guard: `test_dataset_offline.py`. |
| 10 | `execution.py` (passive) | Queue-fill draw was `hash((t, d))`, which is not reproducible across Python runs. | Results could change between runs. | Seeded generator; the draw is taken for every signal so the random stream does not depend on fills. |

| 11 | `pipeline.py` | Availability and labels were indexed by exchange timestamp. Receipt lags exchange time by about 55 ms median and 210 ms at p99. | Look-ahead of the receipt delay, which matters most at the 1-second horizon. | `availability_clock()` uses receipt time for states, trades, labels, and execution. Guard: `test_availability_clock_uses_receipt_time_and_keeps_exchange_time`. |
| 12 | `research.py` (bootstrap) | With one 5-minute block, every resample was identical: CI collapsed to the point estimate and p hit the floor. | Spurious "p = 0.001" results. | Intervals are withheld when there are fewer than `MIN_BLOCKS` (10) blocks. Guard: `test_bootstrap_refuses_interval_with_too_few_blocks`. |
| 13 | `validate_session.py` | Fresh-book share could exceed 1 (numerator and denominator used different second grids). | Misleading coverage figure. | Same inclusive grid for both. Result: 884 of 885 seconds. |
| 14 | `pipeline` test | Test passed trivially on a session with too few blocks for inference. | Would have hidden problems 11–12. | Test lowers the block threshold explicitly and uses 30 s blocks; the guard is tested separately. |

## Interpretation findings (not defects)

- The imbalance correlates with the past move as strongly as with the future move. The 1-second correlation is
  therefore partly contemporaneous. The partial correlation (controlling for the past move) is reported as a robustness
  check outside the 22-test family.
- The 30-second placebo is larger than the 30-second signal on the current sample. This is unexplained on 147 seconds.

## Open items (carried to the final audit)

- Only one market (BTC/USD) and one exchange. No claim beyond this.
- Session length: the first pilot is about 8 hours. Multi-day conclusions are not supported until more sessions exist.
- Passive fill model: the queue-fill share (0.25 base) is an assumption, tested at 0.10, 0.50 and 1.00. It is not estimated.
- Fee schedule: sources conflict; a grid is used and the rates are unverified.
- Timestamps: exchange timestamps are millisecond resolution; 858 book updates in the verification session share a timestamp with a neighbour.
- Multiple testing: 22 prespecified tests with BH correction. Exploratory analyses are labelled as such.
- Model selection: only C in the ridge grid is tuned, on validation data.

## Separate AI technical review before the new research window (2026-12-23)

Review verdict: do not run the old pipeline unchanged. Verified passive fill search starts before latency-adjusted
arrival, aggressive entry exclusion depends on future exit liquidity, passive expiry lacks exit size constraints,
explicit invalid/reconnect masks were missing, terminal labels could extend five seconds beyond sample end, and
execution outputs lacked prespecified uncertainty and inventory/capital treatment. Nested models used differing
training samples; missing tests could shrink the fixed multiplicity family. Raw replay accumulated all records
in memory. Concurrent feeds cannot be pooled as if independent. Pilot receipt horizon was through
2026-12-21 03:46:21.410121 UTC.

Disposition: A10 freezes a disjoint window, retains H6 as unanswered, and blocks the superseded economics
module from prospective `run_frozen_research.py`. Bound memory with typed streaming raw replay, explicit receipt
clock validity/segment masks and endpoint labels, drop trade snapshots, match nested-model training cases, preserve
22-test denominator. Run synthetic regression tests only before new evaluation. The old pilot remains recoverable
from `8f209cd`; no pilot inference is repurposed. No raw, parsed event or derived data are committed. Live feeds
untouched; 59 and 60 closed raw/records pairs were frozen locally at 2026-12-23 15:30:03 UTC with SHA-256 hashes.

## Post-run publication review (2026-12-23)

A separate AI reviewer independently recalculated BH across 22 unique keys, positive support flags, model/calibration
counts, time-window counts, quality metrics and the three frozen SHA-256 provenance values. Both feeds had 100%
checksum-verified book states and no replay rejects or duplicate trades. The one receipt-clock reversal in each
feed was disclosed and censored under the pre-outcome rule. The data quality gate passed. The immutable H1–H5
run completed once; no outcome-driven rerun, tuning, or parameter changes were made. Positive support: 16/22;
H5 monotonic decay is not supported. Documentation qualifies direction accuracy as conditional on non-ties and
complete-case rows, and avoids interpreting model comparisons on distinct samples as increments. H6 remains unanswered.
The separate reviewer found no additional numerical or publication blocker in the scoped predictive study. This
is an AI technical review, not human peer review. Only aggregate data are committed; exchange raw data licensing
for redistribution has not been established. MIT covers original source and documentation only.

## A11 execution model: development-only independent audit

A separate reviewer examined V2 and the training-only ledgers for causality, gaps, quantity conservation and fee reconciliation. Initial review identified repeated consumption of unchanged displayed size, including across orders. The correction shares a conservative liquidity budget between all orders, credits signed size changes at the same price, and resets only at a sampled price change. It also preserves nullable integer nanosecond timestamps and adds the final stale boundary. Synthetic regression tests cover both defects and partial inventory, fee reconciliation, gap cancellation, queue triggers, and no future-dependent entry selection. First and intermediate development runs are retained locally under ignored data paths.

V2 is suitable for development-only publication, not proof of actual execution. The queue, fee, latency and touch-budget assumptions are not empirically validated. The corrected study uses the original training interval only, never the previous holdout. H6 remains unanswered. Prospective evaluation requires independently frozen assumptions, source integrity and fresh data. See [EXECUTION_DESIGN.md](EXECUTION_DESIGN.md) and [the development report](reports/EXECUTION_DEVELOPMENT.md).

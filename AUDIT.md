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

## Open items (carried to the final audit)

- Only one market (BTC/USD) and one exchange. No claim beyond this.
- Session length: the first pilot is about 8 hours. Multi-day conclusions are not supported until more sessions exist.
- Passive fill model: the queue-fill share (0.25 base) is an assumption, tested at 0.10, 0.50 and 1.00. It is not estimated.
- Fee schedule: sources conflict; a grid is used and the rates are unverified.
- Timestamps: exchange timestamps are millisecond resolution; 858 book updates in the verification session share a timestamp with a neighbour.
- Multiple testing: 22 prespecified tests with BH correction. Exploratory analyses are labelled as such.
- Model selection: only C in the ridge grid is tuned, on validation data.

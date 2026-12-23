> **Superseded exploratory pilot.** See [post-pilot predictive results](../reports/RESULTS.md). The legacy execution findings are not valid evidence for H6; the economic hypothesis remains unanswered. The original text below is preserved for provenance.

# Preliminary findings (not a result; about 15 minutes of one feed)

**Snapshot:** frozen copy of the raw files of `btc_feed_1` and `btc_feed_2` at about 22:46 EST on 2026-12-20,
checksums in `data/snapshots/prelim_20261220T2246EST/MANIFEST.sha256`. All numbers below come from that snapshot.
Reproduce with:

```bash
.venv312/bin/python scripts/run_research.py --sessions data/snapshots/prelim_20261220T2246EST/btc_feed_1 \
  --out results/preliminary_20261220T2246EST --B 1000
```

## 1. Data quality

| | feed 1 | feed 2 |
|---|---|---|
| Span (wall clock) | 0.246 h | 0.246 h |
| Book states | 56,322 | 56,171 |
| Checksum-verified states | 100% | 100% |
| Invalid books / rejected messages | 0 / 0 | 0 / 0 |
| Exchange-time reversals | 0 | 0 |
| Silences over 5 s (exchange time) | 0 | 0 |
| Seconds with a fresh book | 884 of 885 | 884 of 885 |
| Trades | 1,235 | 1,233 |

Cross-feed check over 677 concurrent seconds (earlier snapshot): top of book agreed in 99.85% of seconds. The ten
disagreeing seconds all fall in fast moves, with bid differences up to about $14. Checksums pass on both feeds, so this
looks like delivery timing on separate connections, not bad data. Not yet explained in full.

Note on the `truncated_raw_files` flag: the snapshot copies were taken while files were open, so each last compressed
block may be incomplete. Replay drops only that tail.

## 2. What the pipeline can and cannot say

- **Sample size is too small for inference.** The test period is 147 seconds, which is one 5-minute block. The block
  bootstrap refuses to report intervals with fewer than 10 blocks (see AUDIT.md item 12), so every confidence interval
  and p-value is empty. The point estimates below are descriptive only.
- **Earlier results in this session were wrong and have been discarded.** The first run used exchange timestamps for
  availability (a look-ahead of about 55 ms median, 210 ms at p99), and its bootstrap CIs collapsed to the point
  estimate. Both were fixed before the snapshot run.

## 3. Descriptive results

**Contemporaneous versus predictive (1-second grid, depth-5 imbalance, 0.1 USD tick, spread median 0.1 USD):**

| Check | 1 s | 5 s | 30 s |
|---|---|---|---|
| Spearman(OBI5 at t, return t to t+h) | 0.26 | 0.40 | 0.12 |
| Partial, controlling for the move t-1 to t | 0.26 | 0.33 | 0.10 |
| Placebo: OBI5 lagged 60 s | 0.01 | 0.08 | 0.39 |

The imbalance correlates with the move that just happened (about 0.28, from the earlier run), not only with the next
move. A time-shuffled control gives about 0.03. After controlling for the past move, a positive correlation remains at
1 and 5 seconds, which is consistent with a real short-horizon link. The 30-second placebo (0.39) is larger than the
30-second signal, and that cannot be explained on this sample.

**Directional models (test period, 147 s; ties excluded):**

| Model | Horizon | n | Accuracy | Majority baseline | AUC | Log-loss |
|---|---|---|---|---|---|---|
| OBI5 alone | 5 s | 87 | 0.78 | 0.64 | 0.84 | 0.53 |
| All features, ridge (C=0.01) | 5 s | 80 | 0.83 | 0.61 | 0.83 | 0.53 |
| OBI5 alone | 30 s | 122 | 0.51 | 0.72 | 0.43 | 0.71 |
| All features, ridge (C=0.01) | 30 s | 104 | 0.51 | 0.70 | 0.38 | 0.73 |

The 30-second majority baseline of 0.72 means nearly all moves in the test window go one way, so accuracy there tells us
nothing. The 5-second models beat the majority baseline, but on 80–87 observations this is not evidence.

**Adverse selection (passive fills, test period):** Resting bids that are hit have negative mark-outs when the order
book is sell-heavy (OBI quintile 1 to 3: −1.4 to −1.7 bp at 1 s), so we fill just before the midpoint drops. Mark-outs
are noisy at this sample size (8 to 33 fills per cell).

**Execution economics (5-second holding period, 250 ms latency, base fee 26 bp taker / 16 bp maker):**

| Mode | Trades | Mean gross (bp) | Mean net (bp) | Total net (bp) |
|---|---|---|---|---|
| Aggressive | 16 | +0.65 | −51.4 | −822 |
| Passive, 25% queue share | 8 | −0.29 | −42.3 | −338 |

Gross moves average under 1 bp per trade. Fees and the spread are 40 to 50 bp per round trip. No cost assumption in the
fee grid (down to 10 bp taker, 0 bp maker) makes these trades profitable. Even at zero fees the gross edge is far too
small to clear the spread. This negative result is consistent with the market-making simulator's finding that adverse
selection erodes most of the quoting edge.

## 4. Bugs found in this round

1. Look-ahead through exchange timestamps. Fixed: availability uses receipt time (`availability_clock`).
2. Block bootstrap returned degenerate intervals on a single block. Fixed: refuses fewer than 10 blocks.
3. Fresh-book share could exceed 1 in the validator. Fixed.
4. A pipeline test passed trivially on a short session. Fixed: the test lowers the block threshold explicitly.

## 5. What remains

- The 5–7 day study has not been run. At about 0.4 GB/day, collection and validation are the constraint. The current
  feeds have been running about 15 minutes of valid data.
- Chronological holdout: the runner analyses each session separately. A single chronological holdout across sessions
  (final days untouched until the end) is not implemented yet.
- Hypothesis tests H1–H6 are computed but have no valid intervals until the test set has at least 10 five-minute
  blocks, which means roughly 50 minutes of test data per session.
- The market-making link is limited to the mark-out analysis. A signal-aware quoting experiment would need the
  multi-day data.

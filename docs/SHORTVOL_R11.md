# Round 11 short-volume stress test

This file is committed before any round-11 number is scored. The rule, the windows, the costs, and the pass line do not change after this commit. A crash, a missing file, or a leakage bug may be fixed. A cutoff may not.

Round 10's H12 is the only lead. It is not retuned. H10, H11, and H13 stay retired.

## Economic rationale

FINRA daily short volume is not short interest. It counts shares sold short and reported to a FINRA trade-reporting facility that day. A large part of that print is market-maker shorting: a dealer sells to a customer who is buying, and the short is a facilitation print, not a bet. The file does not label market-maker shorts versus directional shorts, and this round does not invent that split.

H12 goes long after an extreme short-volume ratio. That is a reversal bet. It is the hypothesis that a crowded or overdone short print, including a burst of facilitation that arrived with aggressive selling, is followed by a bounce. The opposite hypothesis is that the extreme print is informed short selling and the long loses, or that the print is noise and the mean is zero after costs.

The reversal check asks whether any positive mean is just the ordinary 1-day or 5-day return reversal. High short-volume days often land on down days. If the costed mean disappears once the prior return is controlled, H12 is that reversal and not a separate short-volume fact.

## Frozen H12

Names, and only these strings: SPY, QQQ, NVDA, TSLA, AMD, AAPL, MSFT, AMZN, META, GOOGL, IWM, XLE, GLD, USO, SMH. META is not rewritten to FB. A missing row is a missing episode.

The ratio is short volume over total volume. At the close of session t, if the ratio is at or above the 90th percentile of that name's prior 60 sessions of the same file family, not including t, the name is long for the next 5 sessions. There must be 60 prior sessions in that family. Non-overlapping gap is 5. Newey-West lag is 4. No file, no episode.

File family, so the percentile is not taken across a splice:

- From 2018-08-01 onward, the ratio comes from the consolidated file `CNMSshvolYYYYMMDD.txt` on the FINRA CDN. That is the file round 10 used.
- Before 2018-08-01 the consolidated file is not on the free CDN. The ratio is the sum of short volume over the sum of total volume across the free facility files that actually return for that day: `FNSQshvol` and `FNYXshvol`. A facility that 403s or 404s is skipped. ADF and ORF are not added. On a day when the consolidated file is used, the facility files are not added on top.
- Columns are read by header. Older files omit `ShortExemptVolume`. `TotalVolume` is the total either way.
- A consolidated day uses only prior consolidated ratios. A facility-sum day uses only prior facility-sum ratios.

Size is 5% of equity. Name cap 10%. Gross cap 80%. No leverage. No martingale. No stacking: a name stays occupied until the hold ends. Every name uses the equity cost schedule, including the ETFs: one-way cost is 0.0006. The episode result is `1 * 0.05 * forward_price_return - 2 * 0.0006 * 0.05`. The portfolio path used for Sharpe, deflated Sharpe, and PBO charges that one-way cost on turnover. A daily move with absolute value 10 or larger is zero that day. The forward 5-session return compounds the next five session moves from the signal close, the same construction as round 10.

## What is banned from every reported statistic

Round 10 already used calendar 2022 as the walk-forward path and 2024-01-02 through 2024-06-28 as the holdout for this same rule. An episode whose entry date falls in either window is dropped from the stress table, from the holdout, and from the gate paths. Those dates may still sit in a prior-60 percentile history, because that history is the past. They are not scored again.

## Stress sample

Every other session from 2009-08-03 through 2026-12-10 for which the price panel has a bar. Partial years stay partial: 2009 starts when the first facility file exists, and 2024 in this sample is only 2024-07-01 onward. Year rows and regime rows are descriptive. They are not a search, and they do not change the rule, the side, or the holdout.

## Holdout

The pass/fail sample is entries from 2014-01-02 through 2015-12-31, pooled. The two calendar years are also printed beside that pooled number. The pooled number is the test. A better year inside the pair is not a new test.

This window is unseen for H12. Round 10 never read a 2014 or 2015 short-volume file. It is not round 7 (2018–2019), not round 8's train (2016–2017), validation (2021–2022), or holdout (2024-07-01 through 2024-12-31), not round 9's train (2017–2020), validation (2023), or holdout (2025), and not the last 126 sessions of the research panel. The research panel itself starts in December 2016, so these prices were not in that book. The window is not moved if a cell is short.

## H12b

H12b is H12 restricted to signal days on which the same-day VIX close is at least 20. VIX is the Yahoo `^VIX` close. A missing VIX print is not an H12b episode. The same size, hold, gap, costs, and lag apply. H12b keeps its own occupancy. It does not share inventory with H12.

VIX at 20 is the conventional fixed stress line. It is not a quantile fit on this sample. The reversal story says a stressed tape is where a short-volume extreme is more likely to be overreaction than quiet market-making. Round 10's positive window was 2024's first half, which was mostly a calm tape, and its negative window was 2022, which was stressed. H12b takes the stressed side anyway. It does not take the side that already won, and those two windows are excluded from this round's scores.

H12b is a second trial. Holm and deflated Sharpe count two trials, H12 and H12b, and nothing else.

## Regime report

These rows are descriptive, computed on the stress sample only. They are not extra Holm trials and they cannot fund a sleeve.

- Bull: SPY close is above the mean of the prior 200 SPY closes, not including today. Bear: SPY close is at or below that mean. Fewer than 200 prior closes, and the day is left out of both cells.
- High VIX: same-day VIX close at least 20. Low VIX: below 20. A missing print is left out of both cells.
- Rate hike, from the Federal Reserve open-market table as published on the day of this commit: 2015-12-17 through 2018-12-20, 2022-03-17 through 2023-07-27, and 2026-09-17 through 2026-12-10. Rate cut: 2019-08-01 through 2020-03-16, and 2024-09-19 through 2025-12-11. Every other day is other. The 2022 hike days are inside the banned window, so that cell is thin on purpose.
- COVID crash: entries from 2020-02-19 through 2020-03-23.

## Reversal control

On stress-sample H12 episodes only, record the name's own prior 1-session return and prior 5-session return ending at the signal close. Report the costed mean for prior-5-day negative versus non-negative, and the same split at one day. Also fit one pooled line, costed return on a constant plus the prior 5-session return, and report the intercept with a Newey-West t using lag 4. A positive intercept is the part of the mean that is not a linear function of the prior 5-day return. This line does not fund a sleeve and is not a third trial.

## Pass line and gates

`n` is the number of holdout episodes. It must be at least 60. The costed mean must be positive. Newey-West uses the Bartlett kernel with lag 4. `t` must exceed 1.645. If the variance is not positive, the test fails.

One-sided `p = 1 - Φ(t)`. With two tests, Holm at 5% uses `0.05 / (2 - r)` with `r` starting at 0 for the smaller p, and stops at the first failure. A hypothesis passes only if it also survives Holm.

Deflated Sharpe uses `n_trials = 2` on the stress-sample daily path of that rule. Walk-forward Sharpe is the stress-sample daily-path Sharpe. Holdout Sharpe is the 2014–2015 daily-path Sharpe. Both paths include flat sessions, not only the days a position is open. Sharpe is the desk function with its default 365-day scaling, the same function round 10 called. PBO is the existing CSCV on the two stress-sample daily paths, H12 and H12b, with no column dropped for being flat. If PBO cannot be estimated, the gate stays shut.

A funded sleeve needs the statistical pass and all of the gates: deflated Sharpe at least 0.95, PBO at most 0.20, both Sharpes above 0, no leverage, no martingale. Otherwise the result is report-only. The sleeve, if any, is the existing high-risk sleeve: 10% of positive core profit, and it cannot draw on the core.

## Data this round does not have

The consolidated file begins 2018-08-01 on the free CDN. Earlier history is the facility sum above, which is not the same file and can sit at a different level; the separate percentile families are there so the splice itself is not a signal. There is no free flag for market-maker versus directional shorts. ORF, a paid short-interest history, and a labeled false-news tape are not used.

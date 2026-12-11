# Round 10 crowd psychology

This file is committed before any of the four tests below are scored. The rules, the windows, the size, the costs, and the pass line do not change after that commit. A crash, a missing file, or a leakage bug may be fixed. A cutoff may not.

Simple price rules and the earlier searches are retired. This round asks whether the crowd leaves a footprint: people herd, they are not the same person, place and clock matter, stories can be wrong or hyped, and a few large actors can push the tape.

## What is built

An agent market with five kinds of trader: retail accounts that chase recent gains, slower funds that fade extremes, momentum programs, regional cohorts that only trade in Asia, Europe, or the US clock, and a few whales that can buy size or seed a story. The simulator is there to show the usual facts (fat tails, volatility that clusters, volume that rises with volatility) and to name three fingerprints: herding (returns compress across names while the market falls), a push (a whale's buying lines up with a one-sided burst), and capitulation (a crowded down day followed by a bounce in the simulation). Those names are the motivation. The numbers used on real data are the causal rules below, not thresholds fit on the holdout.

Real-data readings, all causal:

- Cross-sectional absolute deviation of daily returns, CSAD, on the liquid set.
- On the GDELT daily files, how many articles name a focus asset and how tightly their tones agree.
- A hype flag when the existing lexicon marks a headline as hype, or when the same filing day has many near-duplicate titles.
- SEC Form 4 filings for TSLA, NVDA, and AMD are counted for the panel. Open-market buy versus sell is recorded when the filing XML is fetched. If a file does not parse, it is skipped, not guessed.
- FINRA daily short-sale volume, where the free daily file exists.
- Session splits on hourly bars when the free hourly cache or Yahoo/Coinbase history actually contains them: Asia 00:00–08:00 UTC, Europe 08:00–13:00, US 13:00–21:00.

Not ingested, because a free historical feed was not available without a paid key: 13F bulk holdings, and labeled on-chain whale transfers (Whale Alert and similar). The panel says so instead of inventing a flow.

## Holdout

Every pass/fail number uses entries from 2024-01-02 through 2024-06-28 only.

That half-year is not round 7 (2018–2019 on Q/V/W/Y/Z names). It is not round 8 (train 2016–2017, pick 2021–2022, holdout from 2024-07-01 on D/E/F names). It is not round 9 (train 2017–2020, pick 2023, holdout calendar 2025). It is not the last 126 sessions of the panel, which end in December 2026.

Residual: those prices still sat in the 711-name book, so an older cross-sectional rule could have held a name then. These four statistics were not computed, and this search does not train on the holdout. If a series does not cover the window, that test fails closed. The window is not moved.

The gate statistics that are not the holdout test use calendar 2022, which is not this holdout. 2022 was round 8's validation for a different rule on different names. It is not used to change these rules.

## Shared trading rules

Size is 5% of equity. Name cap 10%. Gross cap 80%. No leverage. No martingale. No stacking: a name stays occupied until its hold ends. Costs on an episode are two one-way charges, `2 * one_way * 0.05`, from the asset-class schedule. The portfolio path used for Sharpe, deflated Sharpe, and PBO charges that schedule on turnover. A daily move with absolute value 10 or larger is zero that day.

`n` is the number of kept episodes. It must be at least 60. The costed mean must be positive. Newey-West uses the Bartlett kernel with lag `H - 1`. `t` must exceed 1.645. If the variance is not positive, the test fails.

One-sided `p = 1 - Φ(t)`. With four tests, Holm at 5% uses `0.05 / (4 - r + 1)` and stops at the first failure. A hypothesis passes only if it also survives Holm.

Deflated Sharpe uses `n_trials = 4` on the 2022 daily path. PBO is the existing CSCV on the four 2022 daily paths. If it cannot be estimated, the gate stays shut. Walk-forward Sharpe is the 2022 Sharpe. Holdout Sharpe is the 2024-H1 Sharpe. Both must be above 0. A funded sleeve needs the statistical pass and all of those gates. Otherwise the result is report-only.

## H10 — Herding capitulation

Liquid names only: SPY, QQQ, IWM, GLD, USO, TLT, BTC-USD, ETH-USD, SOL-USD, DOGE-USD. CSAD is the mean absolute deviation of their daily returns from their equal-weight return. At the close of `t`, CSAD is below the 10th percentile of its prior 252 sessions, not including `t`, and the equal-weight return is negative. There must be at least 60 prior CSAD values. Then each liquid name is long for the next 5 sessions. Non-overlapping gap is 5. Lag is 4.

## H11 — Asia clock

Bitcoin's return from 00:00 to 08:00 UTC, summed from hourly bars. If that return is above 2%, SPY and QQQ are short for the next US cash session (13:00–21:00 UTC). If it is below −2%, they are long for that session. The hourly bars have to exist in the free cache or the free hourly endpoints. Flat if they do not. One episode per signal day. Lag is 1. This is a clock test, not a headline test.

## H12 — Short-volume crowd

FINRA daily short-sale volume for SPY, QQQ, NVDA, TSLA, AMD, AAPL, MSFT, AMZN, META, GOOGL, IWM, XLE, GLD, USO, SMH, when the free daily file has the row. The ratio is short volume over total volume. At the close, if the ratio is at or above the 90th percentile of that name's prior 60 sessions, not including today, the name is long for the next 5 sessions. Gap 5. Lag 4. No file, no episode.

## H13 — Story cascade

Wednesday GDELT files only: 2016-01-06 and every seventh day. Monday and Thursday files were already used and are not read here. A focus name's article count on a file date is compared with its prior 20 Wednesday files, not including that file. If the count is at or above the 90th percentile of those 20, and the mean tone is positive, the name is short for the next 5 sessions. Focus names are BTC-USD, ETH-USD, SOL-USD, DOGE-USD, GC=F, CL=F, TSLA, NVDA, AMD, GLD, USO, SMH, XLE. Gap 5. Lag 4. The pass/fail episodes are only those whose entry falls in the holdout. Earlier Wednesdays exist only so the percentile has a past.

## Panel

The desk shows the latest CSAD versus its trailing median, the latest Wednesday article-count z-score when a file has been read, and the latest short-volume ratio versus its trailing median. Form 4 buy and sell counts for TSLA, NVDA, and AMD are shown when the XML was fetched. Missing sources are labeled missing. None of these readings are a backtest, and none of them loosen a gate.

# Round 7 ideas

The word list was drawn before any of the tests below were scored. Seed 17, `draw_words` from the desk bank, 50 words:

ceiling, flood, island, cousin, fence, quiet, snap, lunch, duration, roll, breadth, pair, floor, hedge, wick, cushion, shadow, carry, bridge, patience, ripple, mean, size, drift, signal, auction, lag, tail, harbor, gap, calendar, panic, yield, leadership, dawn, contango, fear, sector, storm, kite, monday, crowd, spread, rotation, memory, reversion, habit, jump, growth, echo

Headline fade, follow-the-headline, the scratch transformer, and Chronos-Bolt-Tiny are retired. None of the four tests below is one of those. Words that point at them (memory, echo as a model, fade as a headline rule) were not used to write a fifth news or model test.

## What is unseen

Rounds 3–6 reported focus-asset forecasts, the paper-subset book, Yahoo headlines, SEC 8-Ks, Hacker News titles, and two GDELT file grids (2016-01-04+7d and 2016-01-07+7d). They did not estimate Monday returns, gold-spike responses, blow-off fades, or dispersion reversals on this slice.

The slice is equities in the loaded panel whose ticker begins with Q, V, W, Y, or Z, excluding BTC-USD, ETH-USD, SOL-USD, DOGE-USD, GC=F, CL=F, TSLA, NVDA, GLD, USO, SMH, AMD, AVGO, XOM, CVX, XLE, SPY, QQQ, IWM, DIA, XLK, XLF, SLV, TLT, HYG, EEM, and the three FX pairs. The pass/fail dates are sessions from 2018-01-02 through 2019-12-31.

Residual, stated now: those prices also sat in the 711-name panel, so a cross-sectional book could have held a name when it ranked in the top slice. These four statistics were not computed, and 2018–2019 is not the news window and not the last 126 sessions of 2026.

## Shared rules

Size is 5% of equity. Name cap 10%. Gross cap 80%. No leverage. No martingale. No stacking: the first position on a name occupies it until that hold ends. A later signal on that name during the hold is ignored by the portfolio and is not a second event.

Costs on the event mean are two one-way charges, `2 * one_way * 0.05`, from the equity schedule. The portfolio path used for Sharpe, deflated Sharpe, and PBO charges that same schedule on turnover only. A daily move with absolute value 10 or larger is zero that day.

`n` is the number of kept name-episodes. It must be at least 60. The costed mean of those episodes must be positive. Newey-West uses the Bartlett kernel. `t` must exceed 1.645. If the variance is not positive, or `n` is short, the test fails.

One-sided `p = 1 - Φ(t)`. With four tests, Holm at 5% compares the ordered p-values with `0.05 / (4 - r + 1)`. The first failure stops the rest. A hypothesis passes the statistical test only if it also survives Holm.

Deflated Sharpe uses `n_trials = 4`. PBO is the existing CSCV on the four daily paths. If PBO cannot be estimated, the gate stays shut. Inside 2018–2019, the last 63 panel sessions are the gate holdout. Deflated Sharpe, PBO, and the pre-holdout Sharpe use the earlier sessions. Holdout Sharpe uses those 63. An episode is not used to choose the rule. A day counts in the window that contains it, even if a hold straddles the split.

A funded sleeve requires the statistical pass and all of: deflated Sharpe at least 0.95, PBO at most 0.20, pre-holdout Sharpe above 0, holdout Sharpe above 0, and the caps above. Otherwise the result is report-only. The one-bar contrarian family is not turned back on.

## H6 — Monday

Words: monday, calendar, dawn, habit, auction.

The position is set on the session before a New York Monday and earns that Monday only. It is long. It is flat the other days. Newey-West lag is 1, on one portfolio observation per Monday (equal weight of the names that have a Monday), not on each name as if it were independent.

## H7 — Gold cousin

Words: cousin, bridge, lag, echo, shadow.

At the close of `t`, gold's five-day return is compared with gold's own five-day returns on the prior 252 sessions, not including `t`. If there are fewer than 60 prior observations, there is no signal. If gold is at or above its 90th percentile, each holdout equity is short for the next five sessions. The threshold does not use those five sessions. Non-overlapping gap is 5 bars per name. Newey-West lag is 4, on the name-episodes ordered by entry, then name.

## H8 — Wick

Words: wick, jump, tail, snap, storm, panic.

At the close of `t`, volume is above the 95th percentile of that name's prior 60 sessions, and the same-day simple return is above 2%. The prior window does not include `t`. The trade is short the next five sessions. Same gap, lag, costs, and size as H7. No headline is an input.

## H9 — Breadth

Words: breadth, rotation, leadership, reversion, mean, size.

Dispersion is the cross-sectional standard deviation of 21-day returns across the holdout names only. At `t` it is compared with its own prior 252 values, not including `t`. If it is at or above the 80th percentile, and at least 10 names have a 21-day return, the worst quintile of those names is long for the next 10 sessions. Equal weight, then the gross cap. Non-overlapping gap is 10. Newey-West lag is 9.

## What does not move

Checkpoint 1 is still 1% per day net for at least 60 out-of-sample paper days. The goal is still 2% per day on that rule. Lockdown is still the gates, 60 days, 0.1% per day, and deflated Sharpe 0.95. Public CI still sets `NEXTTRADE_MODELS=0` and `NEXTTRADE_NEWS=0`. After this file is committed, the horizons, percentiles, size, lag, letter set, and date window do not change. A crash or a leakage bug may be fixed. A cutoff may not.

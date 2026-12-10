# 24-day and 5-day costed fades

This file is the pre-registration for round 6. It is committed before any held-out headline is scored. Horizons, size, costs, the date offset, the t threshold, and which sample decides a pass do not change after that commit. A crash or a leakage bug may be fixed. A threshold may not.

Round 5 already reported uncosted 5-day and 24-day fade means on a different set of headlines. Those numbers are not evidence here, and they do not pick the hold. H4 is the primary test. H5 is secondary and cannot fund a sleeve.

## Why this sample was not used in round 5

Round 5 read GDELT 1.0 daily files on 2016-01-04 and every seventh day through 2026-11-30, plus SEC 8-Ks and Hacker News titles. It did not request the files three days later.

The holdout files are 2016-01-07 and every seventh day through 2026-12-03. Same parser, same keywords, same tone rule, same 15-row cap. Different URLs. They are not in the round-5 cache. SEC filings and Hacker News titles are not in this test, because their 5-day and 24-day returns were inside the round-5 pooled mean. The Monday-grid files are not in this test. The Yahoo sample through 2026-12-10 stays excluded.

These headlines were never averaged. Their forward windows do share calendar days with round-5 windows, because both live on the same price panel. That is dependence of the market, not reuse of the headlines. The tests below do not treat the events as independent draws.

## Entry, exit, sign, size

Seen-time is the file date at 12:00 UTC, not `SQLDATE`. Entry bar `t` is the first session whose date is strictly after that file date. If the panel does not contain bar `t+H`, the event is dropped. There is no partial hold.

`H` is 24 for H4 and 5 for H5. The signed price return is the compound of the daily simple returns from the close of `t` to the close of `t+H`. Any daily simple return inside that span with absolute value 10 or larger is set to zero before compounding, the same listing-print rule as the book.

The fade sign is the opposite of the sign of `AvgTone`. Rows with absolute tone below 0.5 are already dropped by the parser. Size is 5% of equity per event. It is not a gene. Nothing in this test adds to a loser, and nothing may exceed the desk caps (10% per name, 80% gross).

## Costs

Event-level costed return:

`fade_sign * 0.05 * price_return - 2 * one_way * 0.05`

`one_way` is the asset-class schedule in `cost_for`. One cost to enter and one cost to exit. Days inside the hold are not charged again.

The portfolio path used for Sharpe, deflated Sharpe, and PBO charges the same one-way schedule on turnover only. Overlapping events on the same name do not stack: the first event's 5% weight stays until its hold ends, and a later event on that name during the hold is ignored by the portfolio. It is still in the event-level series. After that, gross exposure is capped at 80%, which can only shrink weights.

## The two statistics

Events are ordered by entry bar, then asset.

**Non-overlapping mean.** On each asset, walk forward and keep an event only when its entry is at least `H` bars after the previous kept entry on that asset. The statistic is the mean costed return of the kept events. H4 requires this mean to be positive and the kept count to be at least 60. H5 uses the same rule with `H=5` and the same count.

**Newey-West t.** On every held-out event, including the ones the greedy filter dropped, in that same order. Bartlett kernel, lag `L = H - 1`.

`γ_j = (1/n) Σ_{t=j+1}^{n} (r_t - μ)(r_{t-j} - μ)`

`var = γ_0 + 2 Σ_{j=1}^{L} (1 - j/(L+1)) γ_j`

`t = μ / sqrt(var / n)`

If `var` is not positive, the t-stat is undefined and the test fails. H4 passes the t-test only if `t > 1.645` (one-sided 5%). H5 uses lag 4 and the same cutoff.

## Pass, and what funding requires

H4 passes its pre-registered test only if the non-overlapping mean is positive, the kept count is at least 60, and the Newey-West t is above 1.645.

H5 is the same statement with horizon 5. It is reported either way. It does not fund a sleeve.

A funded sleeve also requires the existing gates, on the portfolio path, with no new search:

- Deflated Sharpe of the daily portfolio, excluding the last 126 trading days, at least 0.95. `n_trials` is 2, because H4 and H5 are the two pre-registered rules.
- PBO of those two daily paths, on that same window, at most 0.20, using the existing CSCV. If it cannot be estimated, the gate stays shut.
- Sharpe of that window above 0. There is no refit. This is the pre-holdout path of a frozen rule.
- Sharpe of the last 126 trading days above 0.
- Caps as above. No leverage. No martingale.

The last 126 trading days are not used to choose the horizon, the size, or the offset. If any line fails, the sleeve weight stays zero and the result is a report. The one-bar contrarian family from round 5 is not given this hold.

Checkpoint 1 remains a paper-subset average of at least 1% per day for at least 60 out-of-sample days. The 2% line is the same rule at 2%. Lockdown is unchanged: gates, at least 60 days, mean daily return at least 0.1%, deflated Sharpe at least 0.95. None of those definitions move if H4 fails or passes.

## What this run does not do

It does not retune the one-bar family. It does not add Google News or Reddit. It does not download these files in public CI (`NEXTTRADE_NEWS=0`). The word drawer still offers 50 words when the population stagnates. Those births do not change H4 or H5.

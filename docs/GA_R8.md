# Round 8 genetic search

This file is committed before any candidate in this search is scored. Population, generations, seed, gene sets, the complexity penalty, costs, the three windows, and the pass rule do not change after that commit. A crash or a leakage bug may be fixed. A cutoff may not.

Headline fade, follow-the-headline, the scratch transformer, Chronos-Bolt-Tiny, and H6–H9 are not genes here. The search does not read those results and does not get a second try if the champion fails.

## Universe

Equities in the loaded panel whose ticker begins with D, E, or F. Excluded even then: BTC-USD, ETH-USD, SOL-USD, DOGE-USD, GC=F, CL=F, TSLA, NVDA, GLD, USO, SMH, AMD, AVGO, XOM, CVX, XLE, SPY, QQQ, IWM, DIA, XLK, XLF, SLV, TLT, HYG, EEM, EURUSD=X, GBPUSD=X, USDJPY=X.

Linked series used only as conditions, never as the traded book: GC=F, CL=F, BTC-USD, NVDA, TSLA.

## Windows

Dates are the panel's `utc_date`.

- Train, where genomes are born and ranked: 2016-01-04 through 2017-12-29.
- Validation, where the champion is chosen: 2021-01-04 through 2022-12-30.
- Holdout, touched once: 2024-07-01 through 2024-12-31.

The holdout is not 2018–2019 (round 7's Q/V/W/Y/Z tests) and not the last 126 sessions of the panel (round 6's gate tail, which ends in December 2026). This search does not train or pick on the holdout. Residual: D/E/F prices in 2024 also sat in the 711-name panel, so an older cross-sectional book could have held a name then. No round 3–7 test estimated this gene search on these names in this half-year.

A rule that needs more history than the window has (fewer than 60 prior observations for a percentile, or a lookback that runs off the start) emits no position that day.

## Genes

Each genome is one value from each set.

- `signal`: momentum or reversal. Momentum is the sign of the lookback return. Reversal is the opposite sign.
- `lookback`: 5, 21, or 63 sessions.
- `vol_filter`: off, low, or high. The name's 21-day return volatility against the median of that volatility over the prior 63 sessions, not including the current day. Low keeps the quiet names. High keeps the loud ones.
- `regime`: off, calm, or stress. The equal-weight 21-day volatility of the D/E/F names against the median of that series over the prior 252 sessions, not including the current day.
- `link`: none, gold, oil, btc, nvda, or tsla. The link's five-day return, known at the close. Momentum requires the name and the link to share a sign. Reversal requires opposite signs. None skips the condition.
- `season`: any, monday, or tom. Monday means the position is allowed only on the session that earns a New York Monday. Turn-of-month means the position is allowed only when the session it earns is the last session of a month or one of the first three of the next month. The calendar is known before that session's return.
- `anomaly`: off or fade_spike. If today's volume is above the 95th percentile of the prior 60 sessions and the absolute same-day return is above 2%, the sign flips. Both facts are known at the close. The position earns the next session.

The position is long or short 5% of equity, or flat. Name cap 10%. Gross cap 80%. No leverage. No martingale. No adding to a loser. Two names do not share a position.

## Search

Seed 23. Population 8. Generations 3.

The initial 8 genomes draw each gene uniformly. Each generation ranks the current 8 by train score, keeps the top 4, and adds 4 children: uniform crossover of ranks 1 with 2 and of ranks 1 with 3, then a one-gene mutation of rank 1 and of rank 2. A child whose gene tuple already exists is mutated again, up to 5 times, then kept. Every new tuple is scored on the train window. Elites are not scored again.

Complexity is the count of active filters: vol not off, regime not off, link not none, season not any, anomaly not fade-off. Train score and validation score are the mean daily portfolio return after costs, minus 0.0001 times complexity. The penalty is one basis point per active filter.

The champion is the genome with the best validation score. Ties break toward lower complexity, then toward the lexicographic gene tuple. The only other holdout entry is the equal-weight average of the top 3 validation genomes, then the gross cap. Nothing else is scored on the holdout.

## Costs and the pass test

Costs are the equity one-way schedule, charged on turnover by the existing portfolio backtest. A daily move with absolute value 10 or larger is zero that day.

Holdout statistics use the daily portfolio returns on holdout dates, already net of those costs. `n` is the number of holdout sessions with non-zero gross weight. Newey-West uses the Bartlett kernel with lag 5.

The champion, and separately the ensemble, pass the statistical test only if the holdout mean is positive, `n` is at least 60, and the Newey-West t is above 1.645. If the variance is not positive, the test fails.

Every genome whose train score was computed counts as a trial. The ensemble counts as one more trial. Deflated Sharpe uses that full count, on the validation daily path, not on the holdout. PBO is the existing CSCV on every candidate's validation daily path. If it cannot be estimated, the gate stays shut. Walk-forward Sharpe is the validation Sharpe. Holdout Sharpe is the holdout Sharpe. Both must be above 0.

A funded sleeve requires the statistical pass and deflated Sharpe at least 0.95, PBO at most 0.20, both Sharpes above 0, and the caps above. Otherwise the result is report-only. The trial count is reported with the result.

Checkpoint 1, the 2% line, and lockdown are unchanged. Public CI sets `NEXTTRADE_GA=0` and does not run this search. The local reproduce command sets `NEXTTRADE_GA=1`. Gene tuples and this run's numbers stay in gitignored `data/private`.

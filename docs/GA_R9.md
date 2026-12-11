# Round 9 genetic search

This file is committed before any genome in this search is scored. Population, generations, islands, seed, gene sets, the complexity penalty, the fold years, the validation year, the holdout year, and the pass rule do not change after that commit. A crash or a leakage bug may be fixed. A cutoff may not.

Round 8 (population 8, three generations, 21 trials) is retired as too small to be informative. Its champion is not a parent here. Headline fade, follow-the-headline, the scratch transformer, Chronos-Bolt-Tiny, and H6–H9 are not rerun.

## Universe

Traded names are the ones present in the loaded panel among:

- Crypto, gold, oil, Nvidia, and Elon-related: BTC-USD, ETH-USD, SOL-USD, DOGE-USD, GC=F, CL=F, TSLA, NVDA, AMD, GLD, USO, SMH, XLE.
- Liquid funds: SPY, QQQ, IWM, XLK, XLF, TLT.
- Equities whose ticker begins with A, B, C, G, H, I, J, K, L, M, S, or T.

Not traded, even if the letter matches: DIA, EEM, SLV, HYG, EURUSD=X, GBPUSD=X, USDJPY=X, and every equity whose ticker begins with D, E, F (round 8's search book) or Q, V, W, Y, Z (round 7's slice). A name on the explicit list above is kept even if its letter would otherwise be excluded. Each name is included once.

## Windows

Dates are the panel's `utc_date`. Warmup before a fold may use earlier bars. A rule with fewer than 60 prior observations for a percentile, or a lookback that runs off the start, is flat that day.

- Train folds, the only place genomes are born: the sessions of 2017, of 2018, of 2019, and of 2020. Four folds. Fitness is the average of the four fold means of daily portfolio returns after costs, minus the complexity penalty. A missing fold scores as a failure.
- Validation, where the champion is chosen: the sessions of 2023.
- Holdout, touched once: the sessions of 2025.

Left out of train, validation, and holdout: 2021, 2022, 2024, and 2026. 2021–2022 was round 8's validation. The second half of 2024 was round 8's holdout. 2018–2019 was round 7's window, but on Q/V/W/Y/Z names, which this search does not trade; those two years are train folds here on a different name set. The last 126 sessions of the panel end in December 2026 and are not in the holdout.

2025 was inside the older book's walk-forward, because that book's untouched tail is only the last 126 sessions. This search does not train or pick on 2025. No round 3–8 test used 2025 as its holdout or as its selection window.

## Genes

Each genome is one value from each set.

- `signal`: momentum or reversal. Momentum is the sign of the lookback return. Reversal is the opposite sign.
- `lookback`: 5, 21, or 63 sessions.
- `vol_filter`: off, low, or high. A name's 21-day return volatility against the median of that volatility over the prior 63 sessions, not including the current day. Low keeps the quiet names. High keeps the loud ones.
- `regime`: off, calm, or stress. The equal-weight 21-day volatility of the traded names against the median of that series over the prior 252 sessions, not including the current day.
- `link`: none, gold, oil, btc, nvda, or tsla, reading GC=F, CL=F, BTC-USD, NVDA, or TSLA. The link's five-day return is known at the close. Momentum requires the name and the link to share a sign. Reversal requires opposite signs. None skips the condition. A zero link return forces a flat position.
- `season`: any, monday, or tom. Monday allows a position only on the session that earns a New York Monday. Turn-of-month allows a position only when the session it earns is the last session of a month or one of the first three of the next month. The calendar is known before that session's return.
- `anomaly`: off or fade_spike. If today's volume is above the 95th percentile of the prior 60 sessions and the absolute same-day return is above 2%, the sign flips. Both facts are known at the close. The position earns the next session.

The position is long or short 5% of equity, or flat. Name cap 10%. Gross cap 80%. No leverage. No martingale. No adding to a loser.

Complexity is the count of active filters: vol not off, regime not off, link not none, season not any, anomaly not off. The penalty is 0.0001 per active filter, subtracted once from the average of the four fold means, and subtracted the same way from the validation mean. The holdout pass test uses the raw costed mean, without the penalty.

## Islands

Seed 29. Four islands of 64 genomes. 256 in the first generation.

- Island 0 starts as momentum.
- Island 1 starts as reversal.
- Island 2 starts with a link other than none.
- Island 3 starts with season not any, or anomaly not off.

After the start, mutation may leave the niche. Each generation, inside each island, the top 32 stay. The other 32 are replaced: 16 by uniform crossover of tournament-3 parents drawn from that island, and 16 by a one-gene mutation of the current top 16. A child must differ in at least two genes from the nearest member of its island. It is mutated again until that is true or eight attempts are used, then kept. There are 20 generations.

Every fifth generation, each island's best genome migrates to the next island and replaces that island's worst, if the tuple is not already there.

Every new gene tuple whose train fitness is computed counts as one trial. Elites and migrants that were already scored are not counted again. The ensemble counts as one more trial. Deflated Sharpe uses that full count. With thousands of trials the bar is meant to be harsh.

## Champion and ensemble

The champion is the genome with the best penalized validation mean in 2023. Ties break toward lower complexity, then toward the lexicographic gene tuple.

The only other holdout entry is the equal-weight average of the top 5 validation genomes, then the name cap and the gross cap. Nothing else is scored on 2025.

## Costs and the pass test

Costs are the asset-class one-way schedule, charged on turnover. Crypto, equity, and commodity keep their existing schedules. A daily move with absolute value 10 or larger is zero that day.

Holdout statistics use the daily portfolio returns on 2025 dates, already net of those costs. `n` is the number of those sessions with non-zero gross weight. Newey-West uses the Bartlett kernel with lag 5.

The champion, and separately the ensemble, pass the statistical test only if the holdout mean is positive, `n` is at least 60, and the Newey-West t is above 1.645. If the variance is not positive, the test fails.

Deflated Sharpe uses the validation daily path and the full trial count, not the holdout. PBO is the existing CSCV on every candidate's validation daily path. Duplicate and flat paths are collapsed first, as in the desk. If PBO cannot be estimated, the gate stays shut. Walk-forward Sharpe is the 2023 validation Sharpe. Holdout Sharpe is the 2025 Sharpe. Both must be above 0.

A funded sleeve requires the statistical pass and deflated Sharpe at least 0.95, PBO at most 0.20, both Sharpes above 0, and the caps above. Otherwise the result is report-only.

## Cost and how to run it

Public CI does not run this search. `NEXTTRADE_GA_BIG` defaults off, and the weekday paper job does not set it. A separate workflow runs only when dispatched by hand. The search is array jobs on the cached daily panel: no new vendor, no GPU, no paid runner. A later 10× scale (thousands of genomes per island, more folds) is still a CPU job on one machine, measured in minutes to a few hours. It does not require a paid accelerator. Gene tuples and this run's numbers stay in gitignored `data/private`.

Checkpoint 1, the 2% line, and lockdown are unchanged.

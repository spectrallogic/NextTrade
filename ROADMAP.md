# Roadmap

The stretch is +2% per trading day, net of costs, on out-of-sample and live paper days. Checkpoint 1 is +1% per day on the same rules, with +0.1%, +0.25%, and +0.5% along the way. None of these are permission to add leverage. A checkpoint that is "hit" is an average over at least 60 eligible days, not a single session.

What is in the tree now: a broad daily panel, walk-forward with the existing gates, word-pair ideation when the population stalls, a paper subset for the cheap loop, and a lockdown flag if something clears hedge-fund pace with the gates still passing.

## Next iterations

1. **Point-in-time membership.** Replace the current S&P 500 file with a survivorship-safe history (additions and deletions by date). Until that exists, every equity result carries the bias noted on the dashboard.
2. **Name-level costs.** Spreads and borrow differ a lot across the panel. A single equity schedule is honest as an average and too kind to the illiquid tail.
3. **Intraday for the subset only.** Hourly bars are cached for about 60 days. A later round can walk-forward that panel on its own and keep it out of the daily gates, which is where the 60-day milestone is measured.
4. **Reputable crypto volume.** Prefer Coinbase or Kraken prints over the Yahoo composite when those histories are long enough. Binance is often blocked from US runners.
5. **Private persistence.** After the repo is private, an artifact or a private branch can keep `data/private/` between runs. Do not turn that on while the repo is public. See `docs/ALWAYS_ON.md` for the Actions-minute tradeoff.
6. **Ideation review.** Word seeds are logged. A later round can retire families that the words keep resurrecting with no out-of-sample edge, still without loosening the deflated-Sharpe gate.
7. **Live trading stays closed.** Nothing on this list removes the hard disable, the trade-only key rule, or the ban on withdrawal scopes.

# Roadmap

The stretch is +2% per trading day, net of costs, on out-of-sample and live paper days. Checkpoint 1 is +1% per day on the same rules, with +0.1%, +0.25%, and +0.5% along the way. None of these are permission to add leverage. A checkpoint that is "hit" is an average over at least 60 eligible days, not a single session.

What is in the tree now: a broad daily panel, walk-forward with the existing gates, word-pair ideation when the population stalls, a paper subset for the cheap loop, and a lockdown flag if something clears hedge-fund pace with the gates still passing.

## Done in the latest iteration

- Point-in-time S&P membership from a public MIT snapshot file back to 1996, applied only backward. Names Yahoo has dropped are still missing.
- A long-only cross-sectional book, cut (never levered) in a high-vol regime.
- Thin names pay up to 3× the base cost. Nothing pays less than the base schedule.
- Word seeds can spawn that cross-sectional book, not only nudge an old family.
- A separate hourly Coinbase crypto walk-forward. Same deflated-Sharpe and PBO gates. It is not mixed into the daily milestone.
- A context gene fed by frozen Chronos-Bolt-Tiny, compared with a tiny scratch transformer and with the non-model book. Same gates. Listing prints of 10× or more earn nothing.
- Free headlines (GDELT and RSS) with a next-session lag, bge-small and FinBERT when weights load, and a lexicon when they do not. News spikes skip hype. See `docs/INPUTS.md`.
- Hourly Yahoo bars for the focus equities and ETFs, a longer Coinbase hourly tape, and a 15-minute Coinbase tape. Each is a separate book with the same gates.
- Relative-value spreads and an equal-weight ensemble of weak signals. Neither can lever.
- A pre-registered one-bar fade of headline polarity on a confirmation sample that excludes the PR #4 Yahoo headlines. See `docs/CONTRARIAN.md`.

## Next iterations

1. **Delisted price history.** Point-in-time membership cannot invent a price series Yahoo no longer serves. A survivorship-safe panel needs those dead names.
2. **Borrow and spread by name.** The liquidity multiplier is a blunt proxy, not a located borrow.
3. **Longer 15-minute history.** The Coinbase 15-minute tape is about 90 days. A longer reputable history would make that book easier to read. The hourly tape is already long enough for the 60-day rule.
4. **Private persistence.** After the repo is private, an artifact can keep `data/private/` between runs. Do not turn that on while the repo is public. See `docs/ALWAYS_ON.md`.
5. **Live trading stays closed.** Nothing on this list removes the hard disable, the trade-only key rule, or the ban on withdrawal scopes.

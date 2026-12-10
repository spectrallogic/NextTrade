# Inputs

This iteration adds data, not another model. The context gene and its gates are unchanged. `NEXTTRADE_NEWS=0` (set in the public job, next to `NEXTTRADE_MODELS=0`) skips headline downloads and embedding weights.

## Headlines

- **GDELT DOC 2.0** artlist, one query every six seconds, about three months of coverage. A 429 is retried once after 15 seconds, then the rest of the GDELT pull stops. A non-JSON body is recorded and does not crash the book. RSS still scores.
- **Yahoo Finance headline RSS** for the focus names, and the CoinDesk RSS feed.
- Google News is not used. Its feed terms limit it to personal, non-commercial use. Reddit is not used. The contrarian test and the longer archives are in `docs/CONTRARIAN.md`.

A headline dated on session D is first eligible on the next session in the panel. The backtest then holds that signal over the following bar, so it cannot earn D's own return. Polarity is the average of frozen **bge-small-en-v1.5** (MIT, anchor similarity) and **ProsusAI/finbert** (Apache-2.0) when both load. A lexicon is the fallback. Indirect edges copy the same sign onto the linked name: Elon/TSLA/DOGE, Nvidia/AMD/SMH, gold/GLD, oil/USO/XLE. The event-study columns (1, 5, and 24 bars) are a report. They do not pick the sign. Hype headlines do not get a news-spike trade.

Cached scored headlines live in `data/cache/news_headlines.json`, which is gitignored.

## Intraday

- Coinbase public candles, no key: hourly (about a year) and 15-minute (about 90 days) for the crypto focus names.
- Yahoo chart hourly, `range=730d`, for SPY, QQQ, NVDA, TSLA, AMD, SMH, GLD, USO, and XLE.

Each of those is its own walk-forward with the same deflated-Sharpe and PBO gates. None of them is added into the daily milestone. Opening-range, relative-value, and the short-hold news family have something to do on these bars. On the daily panel, opening-range and the 8:30am family still have little to trade.

## Portfolio construction

- **Relative value.** Fixed baskets (GLD vs gold, USO/XLE vs oil, NVDA vs SMH and AMD, BTC vs ETH, TSLA vs DOGE). Long the cheap leg and short the rich leg, gross-capped, no leverage.
- **Ensemble.** Equal weight of momentum, mean-reversion, a cross-sectional rank, and the sign of lagged news. Inverse-vol can only shrink a name. Turning every leg off is a flat book.

Both are ordinary families. They are born into the trial log and culled like the rest.

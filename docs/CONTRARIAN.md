# Contrarian news test

This file is the pre-registration. It was written before the confirmation sample was scored. The numbers from that run, whatever they are, do not get to edit this section.

## Motive, not evidence

PR #4 scored 72 Yahoo Finance headlines seen from 2026-05-31 through 2026-12-10. Following the headline's sign, the mean forward return was −0.48% at 1 day, −3.23% at 5 days, and −9.07% at 24 days. That sample is closed. It is not the test.

## Exclusion

A row is in the motive sample, and is dropped from the signal, the event study, and the trial, if either of these is true:

- Its source is `yahoo_rss` and its seen-date is on or before 2026-12-10.
- The SHA-256 of its normalized title (lowercased, internal whitespace collapsed) is in `backend/nexttrade/data/motive_sha256.txt` (108 titles from that Yahoo pull).

A later copy of the same headline under another source is excluded too.

## Hypothesis

Entry is the first session whose date is strictly after the publication date. The position earns the next bar after that, which is the return the book can actually collect. Publication-day returns are not used. An absolute asset return of 10 or larger is set to zero, the same listing-print rule as the book.

**H1, primary.** On the confirmation sample, fading the polarity (the opposite sign), one position per entry bar and asset, size 5% of equity, after two one-way costs, has a positive mean simple return at the 1-day horizon.

**H2 and H3, secondary.** The same fade has a positive mean signed return at 5 days and at 24 days, before costs. These two columns are reported even if they disagree with H1. They do not choose the holding period.

The traded family holds for one bar. That horizon is not a gene. Hype rows are skipped, the same filter as the follow-the-headline family, so the only difference between the two families is the sign.

Several headlines on the same name and entry bar become one position, majority sign, not a stack. A headline that links two names is two positions. Indirect links are the existing ones: Elon/TSLA/DOGE, Nvidia/AMD/SMH/AVGO, gold/GLD, oil/USO/XLE.

## What a pass is

The family is one sleeve in the existing population. It is funded only if it clears the unchanged gates: deflated Sharpe at least 0.95, PBO at most 0.20, walk-forward Sharpe above 0, holdout Sharpe above 0, the minimum sample, no leverage, no martingale. A positive H1 mean is not a pass, not a capital allocation, and not a lockdown.

## PBO

`pbo_max` stays 0.20. CSCV stays on the selection window and never sees the holdout. Before the splits, two cleanups are applied and then left alone:

- Exact duplicate daily paths count as one candidate.
- A path with no variance is not a candidate.

That is so clones and flat books do not pad the median. It is not refit after the number is known. If PBO is still above 0.20, or if it cannot be estimated, capital stays off.

## Sources

Polarity is fixed by source, not chosen after the run.

- **GDELT 1.0 daily event files**, every 7 days from 2016-01-04 through 2026-11-30. The DOC API returned 429 and is not the history. Seen-date is the file's publication date, not `SQLDATE`, because the file often contains older events. Polarity is `AvgTone / 10`, clipped to [−1, 1]. Rows with absolute tone below 0.5 are dropped. At most 15 rows per symbol per file, the largest absolute tones. Keywords are whole words: Tesla/Elon/Musk, Nvidia, Bitcoin/BTC, Ethereum, Dogecoin/Doge, Solana, crude/OPEC/WTI, bullion/gold price.
- **SEC EDGAR 8-Ks** for TSLA, NVDA, AMD, AVGO, XOM, and CVX since 2016-01-01, at most 180 filings per company. US government filings are public. Seen-time is `acceptanceDateTime`. Polarity is the existing lexicon on the 8-K exhibit text (press release if the filing index has one, otherwise the primary document, tags stripped, first 4,000 characters). Unsigned filings are dropped. XOM and CVX also tag XLE, CL=F, and USO.
- **Hacker News** official search (`hn.algolia.com`), story titles only, at most 5 pages of 50 for each of: nvidia, tesla, bitcoin, ethereum, dogecoin, crude oil, gold price. Polarity is the lexicon. The posts are not copied into the repo.
- **RSS** already in the desk, after the exclusion above.

Not used:

- **Google News RSS.** The feed is personal and non-commercial. This desk is built so a firm could buy it.
- **Reddit.** No dump with a license that allows that use was found. It is skipped, not scraped.

GDELT tone is not passed through FinBERT. Embeddings stay on the short RSS headlines when `NEXTTRADE_NEWS=1`. The public job keeps `NEXTTRADE_NEWS=0` and does not download the files.

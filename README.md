# NextTrade

Paper-only trading research. The desk runs a population of strategies on crypto, gold, oil, NVIDIA, and Tesla, scores them with costs, and **keeps capital in cash unless every statistical gate opens**. The +2%/day line is a stretch path drawn on the chart. It is not a target the sizer is allowed to chase, and nothing in the book uses leverage or martingale sizing to imitate it.

v1 does not trade live. See [docs/GOING_LIVE.md](docs/GOING_LIVE.md).

## What a seeded demo actually does

Demo mode needs no API keys. Seed 7, $100,000 starting cash, about 150 days of simulated hourly bars:

| | |
| --- | --- |
| Research book | about **$99,000** after costs (roughly −1%) |
| Sleeve | about **$630**, skimmed from up-days only |
| Days at or above +2% | **0 of 150** |
| Research Sharpe | about **−0.9** |
| Max drawdown | about **2.4%** |
| Strategies funded | **0** (a few show positive walk-forward fitness and still fail the gates) |
| Trials logged | **100** |
| PBO of the final set | about **0.41** (the gate is 0.20) |
| 2% every trading day for 252 days | **~147×** |

Those figures are the point. A desk that hid them, or levered the book until a lucky day printed +2%, would be lying. Hype sources in the demo tape get down-weighted; slower news sources keep more credibility. The equity curve is the walk-forward simulation. The funded account stays in cash because deflated Sharpe, walk-forward Sharpe, probability of backtest overfitting, and the untouched holdout did not all clear.

Simulated posts are labeled synthetic. They are not real tweets or headlines.

![Walk-forward equity against the 147× stretch. Gates closed, funded book still at $100,000.](docs/screenshots/dashboard-overview.png)

![Strategy population, credibility-weighted sentiment, and anomaly log.](docs/screenshots/population-sentiment.png)

## Run it

```bash
./start.sh
```

Then open http://localhost:8000. The first boot builds a Python virtualenv and the dashboard, then spends a few seconds on the walk-forward. Demo mode is the default.

```bash
docker compose up --build
```

Same desk, port 8000, suitable for a small VPS. Expect roughly one CPU and well under a gigabyte of RAM. There is no model call in the trading loop.

Tests:

```bash
cd backend && python -m pytest
```

Copy `.env.example` to `.env` only for local overrides. Do not commit `.env`.

## Architecture

```mermaid
flowchart LR
  tape[Demo tape or public REST] --> features[Regimes, calendar, sentiment]
  features --> families[10 strategy families]
  families --> wf[Walk-forward research book]
  wf --> gates[DSR, PBO, holdout]
  gates --> funded[Funded paper book]
  wf --> ui[Dashboard]
  funded --> ui
  anomalies[Anomaly haircut] --> wf
```

- **Data.** Demo tape by default. Live-paper mode can read Binance, then Coinbase, then Kraken for crypto, and optional yfinance (Apache-2.0, not installed by default) for `GC=F`, `CL=F`, `NVDA`, and `TSLA`. Crypto volume is not taken from unregulated venues. Add an `Asset` in `backend/nexttrade/universe.py` to extend the list.
- **Families.** Trend, mean reversion, momentum, pairs, cross-asset lead-lag, opening-range breakout, scheduled 8:30am America/New_York macro window (hourly bars, so this is the 08:00 hour), funding-rate carry, grid with fixed-fraction scale-in, and a social spike that must go flat within three hours. Each genome also carries a sizing gene and a risk gene. Those genes can only be tighter than the global caps, and the risk budget cannot exceed 1×.
- **Social.** RSS and Reddit parsers are included. The X/Twitter adapter stays off until `NEXTTRADE_TWITTER_BEARER_TOKEN` is set, then it is capped at 1,000 reads/day and 30 requests/minute. Credibility is a hit rate on the next hour, shrunk toward a coin-flip prior. Indirect links are explicit: an Elon handle maps to TSLA and DOGE, Fed language to gold, chip language to NVDA, oil headlines to crude.
- **Anomalies.** Wash-like tape, spoofed book flips, pump-and-dump with hype, coordinated hype, stop-hunt wicks, volume without news, and correlation breaks. The response is to cut size or stand aside, and to log why.
- **Evaluation.** Fees, spread, and slippage are in both the research curve and the paper broker. Signals at time t earn the next bar only. Allocation inside the research book is walk-forward. The last holdout slice is not used to evolve or to pick who may be funded. Every birth is a trial; deflated Sharpe uses that count, not the count of survivors. PBO is combinatorially symmetric cross-validation on the selection window only.
- **Risk.** Core gross cap 80%, name cap 10%, 3% daily loss kill switch, 3% stops. Ten percent of positive core profit moves to a sleeve that cannot draw on core. The sleeve has its own halt.
- **Broker.** Built-in paper broker. Alpaca paper and Coinbase sandbox adapters exist only as disabled stubs.
- **Loop.** A short poll. Power level 1–5 (or auto from equity) chooses population size for the next boot. CPU, memory, API counts, X read budget, and LLM spend (default off, budget $0) are on the dashboard.

## Dependencies and licensing

Runtime libraries are permissive: FastAPI (MIT), Uvicorn (BSD), NumPy (BSD), httpx (BSD), psutil (BSD), pytest (MIT), React (MIT). This project does **not** depend on Freqtrade or OctoBot (GPL-3.0) or NautilusTrader (LGPL-3.0). ccxt is MIT and would be a reasonable way to add venues later; v1 calls the three public crypto REST APIs directly so the install stays small. The evaluation math is in-tree on purpose, so the multiple-testing code stays readable. vectorbt (Apache-2.0 for the open-source package) was not added.

## Real data, without publishing the result

`NEXTTRADE_MODE=real` builds a broad daily panel (S&P 500 names, liquid ETFs, commodity futures, FX majors, and about 40 crypto pairs) from keyless Yahoo charts, with Coinbase and Kraken as reputable crypto fallbacks. Equity membership follows a public MIT point-in-time S&P file back to 1996: a name is tradable only on dates it was in that file. Companies Yahoo has delisted are still missing, so a residual survivorship bias remains. That limitation is on the dashboard and in `ROADMAP.md`.

The paper loop trades a liquid subset. Research sees the whole panel. Word-pair ideation runs when fitness stalls; those births go through the same trial log and the same gates. Milestones at +0.1%, +0.25%, +0.5%, +1% (checkpoint 1), and +2% are averages on out-of-sample, holdout, and live paper days only, after costs, and only after 60 trading days. A lockdown banner appears if a strategy clears the capital gates at a net pace of at least 0.1% per day over that kind of sample with the deflated Sharpe still passing.

A `context` strategy can read a walk-forward forecast. The default encoder is frozen Chronos-Bolt-Tiny (Apache-2.0). A one-layer PyTorch transformer is the scratch comparison. Both are scored with the same costs, deflated Sharpe, PBO, and holdout as the rest of the book. See `docs/MODEL.md`. Headlines from GDELT and RSS, hourly and 15-minute tapes, and a relative-value ensemble are described in `docs/INPUTS.md`. The public job sets `NEXTTRADE_MODELS=0` and `NEXTTRADE_NEWS=0`, so it does not download weights.

Results, genomes, and snapshots are written to `data/private/`, which is gitignored. They are not committed. The weekday GitHub Actions job recomputes and prints only whether lockdown fired. It does not upload artifacts or GitHub Pages. If the repo is made private, Actions minutes become limited; keep the job daily. See `docs/ALWAYS_ON.md`.

```bash
NEXTTRADE_MODE=real ./start.sh
```

## What not to expect

A durable +2% per day, unlevered, after costs, is not a realistic research result. Over 252 trading days that stretch is about 147×. The dashboard shows how often the path touches it (in the seeded demo: never) and the compounded pace of the path you actually have. Passing the gates on a short paper window would still be an engineering check, not proof. The confidence meter marks 568 and 2,269 daily observations for that reason.

Demo prices contain planted regimes and planted anomalies so the machinery is visible. They are not a backtest of the live market, and they are not evidence you should fund the book.

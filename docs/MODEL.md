# Context model

The context gene is one more strategy in the same population. It does not get a softer gate, a private holdout, or its own definition of a checkpoint. If it cannot beat a flat book out of sample after costs, the deflated Sharpe and the holdout say so.

## What it is

A multi-asset time-series model. Each token is an asset. Attention mixes assets, so a move in Nvidia can show up in the representation of power and semiconductor names, and a move in Tesla can show up in DOGE, because those edges are in the graph. The target is the next session's return. Volatility and regime are read off the same hidden state by the surrounding book (the stress scale already cuts gross exposure when market vol is in its top quintile). A separate volatility head is not trained in this iteration; the return forecast is the signal.

Inputs, when they are turned on:

- Price and volume features: 1-day, 5-day, and 21-day returns, 21-day volatility.
- A relationship graph. Static edges are priors, not fitted on the future: TSLA↔DOGE-USD, NVDA↔AMD/SMH/AVGO, GC=F↔GLD, CL=F↔USO/XLE. Co-movement edges are the highest correlation inside the training window only.
- News and social text. Off unless `NEXTTRADE_NEWS_EMBEDDINGS=1`. Headlines would come from RSS or GDELT (free, no key) and be encoded by a frozen text model. They are not in the default signal, because this run has no point-in-time headline archive aligned to the daily panel.

Timestamps are causal. A forecast dated t is allowed to read prices through the close of t and is filled at that close, so it earns the return from t to t+1 and not the return that just printed. Walk-forward folds retrain the head, and the scratch network, only on days before the fold. The pretrained encoder is frozen.

## Which pretrained models were considered

Licenses checked against the Hugging Face model cards and the project repositories. Non-commercial and GPL weights are out, because the owner may sell the desk.

| Model | Role | License | Size | Used now |
| --- | --- | --- | --- | --- |
| Amazon Chronos-Bolt-Tiny (`amazon/chronos-bolt-tiny`) | Frozen time-series encoder and zero-shot forecast | Apache-2.0 | about 9M parameters | Yes, default frozen encoder |
| Amazon Chronos-T5-Small / Base | Same family, heavier | Apache-2.0 | about 46M / 200M | No. CPU cost is not justified yet |
| Google TimesFM 2.0 500M | Zero-shot forecast | Apache-2.0 | about 500M | No. Too heavy for the CPU default |
| Salesforce Moirai 1.0 R-small | Masked time-series encoder | Apache-2.0 | hundreds of MB | No. Heavier than Bolt-Tiny and a worse CPU fit |
| IBM Granite TTM r2 | Tiny time-series mixer | Apache-2.0 | a few million | Documented alternative if Chronos weights cannot be fetched |
| Lag-Llama | Probabilistic decoder | Apache-2.0 | tens of millions | No. Sampling is slower than a point forecast on CPU |
| `sentence-transformers/all-MiniLM-L6-v2` | Headline embeddings | Apache-2.0 | about 80MB, 384-d | Optional, off by default |
| BAAI `bge-small-en-v1.5` | Headline embeddings | MIT | about 130MB | Alternative text encoder, not loaded |
| intfloat `e5-small-v2` | Headline embeddings | MIT | about 130MB | Alternative text encoder, not loaded |
| ProsusAI FinBERT | Finance sentiment | Apache-2.0 | about 440MB | Not loaded. MiniLM is the smaller default if text is turned on |

PyTorch itself is BSD-style. `chronos-forecasting` and `sentence-transformers` are Apache-2.0. None of these are GPL.

## The two prototypes

**Scratch.** One PyTorch transformer layer, width 32, four heads, no dropout. Tokens are the focus assets (crypto majors, gold, oil, Tesla, Nvidia, and the listed proxies). Three epochs, Adam, CPU. Retrained at every walk-forward fold on earlier days only.

**Frozen Chronos-Bolt-Tiny.** The encoder is loaded with `from_pretrained` and not updated. Every 21 sessions it forecasts one step from the previous 128 closes. A single scale, fit by least squares on forecasts and next-day returns strictly before the fold, multiplies the next fold. The scale is clipped to [-1, 1], so the head cannot lever the forecast.

Both write a `(time, asset)` forecast that is zero outside the focus names. The `context` gene turns that into a capped long/short weight. Evolution can keep it, cull it, or give it no capital. It is a normal birth in the trial log. Deflated Sharpe uses the trial count. PBO and the holdout are unchanged.

## What it costs to go bigger later

Nothing paid is required now. The CPU default is meant to finish in minutes on the cached daily panel.

- **Free Colab or Kaggle GPU** is the first step up. A T4 is enough to fine-tune Chronos-Bolt-Small, or to LoRA a larger Chronos/TimesFM, on this panel for a few hours. Kaggle gives about 30 GPU hours a week at no charge; Colab's free tier is bursty but enough for a weekly retrain. Keep the same walk-forward split. Do not train on the holdout.
- **LoRA** on the attention layers, rank 8, is the right fine-tune. Full fine-tunes of TimesFM-500M or Moirai are wasted until the tiny head shows an out-of-sample edge.
- **News.** A nightly RSS/GDELT pull, encoded by MiniLM on CPU (or MiniLM on the same free GPU), cached as vectors. Still no paid embedding API.
- **Do not** turn on a hosted inference API, a paid GPU, or a data vendor for this. If a later round wants a longer reputable crypto tape or point-in-time delisted prices, that is a data question, not a model-hosting question.

## How to reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install chronos-forecasting sentence-transformers
NEXTTRADE_SEED=7 NEXTTRADE_MODELS=1 PYTHONPATH=backend python -m nexttrade.publish
```

Those three packages are optional. They are not in `requirements.txt`, so the weekday job stays small. `NEXTTRADE_MODELS=0` skips the encoders. The GitHub Actions job sets that, so a public run does not download weights or print a path. Headline numbers land in `data/private/`, which is gitignored.

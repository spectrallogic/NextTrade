"""Walk-forward forecasts for the context gene.

Two encoders, both causal:

- scratch: a one-layer PyTorch cross-asset transformer trained only on the
  past at each fold.
- pretrained: frozen Amazon Chronos-Bolt-Tiny (Apache-2.0). A single scale
  is fit on the past and applied to the next fold. The encoder weights do
  not change.

News text embeddings stay off unless NEXTTRADE_NEWS_EMBEDDINGS=1.
Static relationship edges (Elon→TSLA/DOGE, Nvidia→AI names, gold↔GLD,
oil↔USO/XLE) are priors, not fit on future returns. Co-movement neighbors
are chosen inside the training window only.
"""

from __future__ import annotations

import os

import numpy as np

FOCUS: tuple[str, ...] = (
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "DOGE-USD",
    "GC=F",
    "CL=F",
    "TSLA",
    "NVDA",
    "GLD",
    "USO",
    "SMH",
    "AMD",
)

# Hand priors. Indirect links the desk already believes, not estimated from the future.
STATIC_LINKS: dict[str, tuple[str, ...]] = {
    "TSLA": ("DOGE-USD",),
    "DOGE-USD": ("TSLA",),
    "NVDA": ("AMD", "SMH", "AVGO"),
    "AMD": ("NVDA", "SMH"),
    "SMH": ("NVDA", "AMD"),
    "GC=F": ("GLD",),
    "GLD": ("GC=F",),
    "CL=F": ("USO", "XLE"),
    "USO": ("CL=F", "XLE"),
    "XLE": ("CL=F", "USO"),
}


def focus_index(symbols: list[str]) -> list[int]:
    wanted = set(FOCUS)
    return [i for i, symbol in enumerate(symbols) if symbol in wanted]


def _returns(close: np.ndarray) -> np.ndarray:
    out = np.zeros_like(close)
    out[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    return np.clip(out, -0.5, 0.5)


def _neighbor_feature(returns: np.ndarray, symbols: list[str], idx: list[int], train_end: int) -> np.ndarray:
    """Static links plus a co-movement neighbor chosen on returns[:train_end] only."""
    n, _assets = returns.shape
    feat = np.zeros((n, len(idx)))
    symbol_of = {symbols[j]: k for k, j in enumerate(idx)}
    # correlation on the train window among focus names
    window = returns[:train_end][:, idx]
    if window.shape[0] > 30:
        corr = np.corrcoef(window.T)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, -np.inf)
        buddy = np.argmax(corr, axis=1)
    else:
        buddy = np.arange(len(idx))
    for k, asset_i in enumerate(idx):
        symbol = symbols[asset_i]
        linked = [symbol_of[name] for name in STATIC_LINKS.get(symbol, ()) if name in symbol_of]
        use = linked or [int(buddy[k])]
        acc = np.zeros(n)
        for other in use:
            acc += returns[:, idx[other]]
        feat[:, k] = acc / max(len(use), 1)
    return feat


def scratch_forecast(close: np.ndarray, symbols: list[str], seed: int, fold_bars: int, burn: int) -> np.ndarray:
    """Tiny cross-asset transformer. Each fold is trained only on earlier days."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    idx = focus_index(symbols)
    forecast = np.zeros_like(close)
    if len(idx) < 2:
        return forecast
    rets = _returns(close)
    t_len = close.shape[0]
    device = torch.device("cpu")

    class Net(nn.Module):
        def __init__(self, n_feat: int) -> None:
            super().__init__()
            self.proj = nn.Linear(n_feat, 32)
            layer = nn.TransformerEncoderLayer(
                d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1)
            self.head = nn.Linear(32, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (batch, assets, features)
            h = torch.tanh(self.proj(x))
            h = self.enc(h)
            return self.head(h).squeeze(-1)

    def features_at(t0: int, graph: np.ndarray) -> np.ndarray:
        # features known at t0, predicting return at t0+1
        r1 = rets[t0, idx]
        r5 = rets[t0 - 4 : t0 + 1, idx].mean(axis=0) if t0 >= 4 else r1
        r21 = rets[t0 - 20 : t0 + 1, idx].mean(axis=0) if t0 >= 20 else r5
        vol = rets[max(0, t0 - 20) : t0 + 1, idx].std(axis=0)
        graph_now = graph[t0]
        return np.stack([r1, r5, r21, vol, graph_now], axis=1).astype(np.float32)

    t = max(burn, 32)
    while t < t_len - 1:
        t1 = min(t_len - 1, t + max(int(fold_bars), 1))
        if t1 <= t:
            break
        graph = _neighbor_feature(rets, symbols, idx, t)
        xs = []
        ys = []
        for end in range(32, t - 1):
            xs.append(features_at(end, graph))
            ys.append(rets[end + 1, idx].astype(np.float32))
        if len(xs) < 40:
            t = t1
            continue
        x = torch.tensor(np.stack(xs), device=device)
        y = torch.tensor(np.stack(ys), device=device)
        model = Net(x.shape[-1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(3):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        steps = list(range(t, t1))
        if not steps:
            break
        with torch.no_grad():
            batch = np.stack([features_at(step, graph) for step in steps])
            pred = model(torch.tensor(batch, device=device)).cpu().numpy()
        forecast[t:t1, idx] = pred
        t = t1
    return forecast


def pretrained_forecast(close: np.ndarray, symbols: list[str], fold_bars: int, burn: int) -> tuple[np.ndarray | None, str]:
    """Frozen Chronos-Bolt-Tiny plus a one-parameter head fit on the past only."""
    idx = focus_index(symbols)
    if len(idx) < 1:
        return None, "no focus assets in the panel"
    try:
        import torch
        from chronos import BaseChronosPipeline
    except Exception as exc:
        return None, f"chronos import failed: {type(exc).__name__}"
    try:
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny", device_map="cpu")
    except Exception as exc:
        return None, f"chronos weights unavailable: {type(exc).__name__}"
    context = 128
    stride = 21
    t_len = close.shape[0]
    raw = np.zeros_like(close)
    origins = list(range(max(burn, context), t_len - 1, stride))
    for origin in origins:
        batch = [torch.tensor(close[origin - context : origin, j], dtype=torch.float32) for j in idx]
        try:
                quantiles, _mean = pipe.predict_quantiles(batch, prediction_length=1, quantile_levels=[0.5])
        except Exception as exc:
            return None, f"chronos predict failed: {type(exc).__name__}"
        level = np.asarray(quantiles.detach().cpu().numpy()).reshape(len(idx), -1)[:, 0]
        last = close[origin - 1, idx]
        pred_ret = level / np.maximum(last, 1e-12) - 1.0
        # Context ends at close[origin - 1]. The one-step forecast is the
        # return that bar `origin` will earn, so it is stored at index origin-1.
        # portfolio_returns holds signal[t] over the next bar.
        start = origin - 1
        end = min(t_len, start + stride)
        raw[start:end, idx] = pred_ret
    # Walk-forward scale. a is fit on (forecast, next return) pairs strictly before the fold.
    rets = _returns(close)
    scaled = np.zeros_like(raw)
    t = max(burn, context + stride)
    while t < t_len - 1:
        t1 = min(t_len - 1, t + max(int(fold_bars), 1))
        if t1 <= t:
            break
        past_x = raw[context:t, idx].reshape(-1)
        past_y = rets[context + 1 : t + 1, idx].reshape(-1)
        var = float(np.dot(past_x, past_x))
        scale = float(np.dot(past_x, past_y) / var) if var > 1e-8 else 0.0
        scale = float(np.clip(scale, -1.0, 1.0))
        scaled[t:t1, idx] = scale * raw[t:t1, idx]
        t = t1
    return scaled, "amazon/chronos-bolt-tiny"


def probe_news_encoder() -> dict:
    """Off unless NEXTTRADE_NEWS_EMBEDDINGS=1. Does not enter the order path."""
    if os.environ.get("NEXTTRADE_NEWS_EMBEDDINGS") != "1":
        return {
            "enabled": False,
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "license": "Apache-2.0",
        }
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        return {"enabled": False, "reason": type(exc).__name__}
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = model.encode(
        [
            "Fed hints at a rate cut",
            "central bank may ease policy",
            "oil supply disruption",
        ],
        normalize_embeddings=True,
    )
    related = float(np.dot(vectors[0], vectors[1]))
    unrelated = float(np.dot(vectors[0], vectors[2]))
    return {
        "enabled": True,
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "license": "Apache-2.0",
        "dim": int(vectors.shape[1]),
        "related_closer_than_unrelated": related > unrelated,
    }


def score_signal_forecast(close, forecast, tradable, volume, asset_classes, settings, n_trials: int) -> dict:
    """Costed, lagged backtest of a forecast. Same return cap and milestone rules."""
    from nexttrade.evaluation.backtest import portfolio_returns
    from nexttrade.evaluation.costs import cost_for
    from nexttrade.evaluation.metrics import aggregate_bars
    from nexttrade.evaluation.milestones import evaluate_milestones
    from nexttrade.features.indicators import cap_gross

    signal = np.clip(np.asarray(forecast, dtype=float), -0.05, 0.05)
    if tradable is not None:
        signal = signal * tradable
    signal = cap_gross(signal, settings.max_gross_pct)
    # Same one-way schedule the milestone board uses on the non-model book.
    del volume
    costs = np.array([cost_for(name).one_way for name in asset_classes], dtype=float)
    daily = aggregate_bars(portfolio_returns(signal, close, costs), settings.bars_per_day)
    sample = daily[settings.burn_days :]
    board = evaluate_milestones(sample, n_trials, settings.lockdown_min_days)
    return {
        "oos_mean_daily": board["mean_daily"],
        "oos_days": board["days"],
        "max_drawdown": board["max_drawdown"],
        "deflated_sharpe": board["deflated_sharpe"],
        "highest_checkpoint": board["highest_hit"],
    }

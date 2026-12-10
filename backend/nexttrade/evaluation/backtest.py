"""Weight backtests. Signals dated t are filled at t and earn the next bar only."""

from __future__ import annotations

import numpy as np


def portfolio_returns(signal: np.ndarray, close: np.ndarray, cost_rate: np.ndarray) -> np.ndarray:
    """Cost-aware simple returns of a weight signal.

    `signal[t]` may use prices through `close[t]`. It is held starting on the
    *next* bar, so it cannot earn `close[t] / close[t - 1]`. `cost_rate` is the
    one-way cost as a fraction of notional, per asset.
    """
    signal = np.asarray(signal, dtype=float)
    close = np.asarray(close, dtype=float)
    if signal.shape != close.shape:
        raise ValueError("signal and close shapes must match")
    asset_ret = np.zeros_like(close)
    asset_ret[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    # Listing artifacts (a new coin printing 0.01 then 7000) are not returns.
    # Real daily moves of 10× or more are vanishingly rare; they earn nothing.
    asset_ret = np.where(np.abs(asset_ret) >= 10.0, 0.0, asset_ret)
    held = np.zeros_like(signal)
    held[1:] = signal[:-1]
    previous = np.zeros_like(held)
    previous[1:] = held[:-1]
    turnover = np.abs(held - previous)
    costs = np.asarray(cost_rate, dtype=float)
    if costs.ndim == 1:
        costs = costs.reshape(1, -1)
    elif costs.shape[0] != signal.shape[0] and costs.shape[0] > signal.shape[0] and costs.shape[1] == signal.shape[1]:
        costs = costs[: signal.shape[0]]
    per_asset = held * asset_ret - turnover * costs
    return per_asset.sum(axis=1)


def trade_count(signal: np.ndarray, min_delta: float = 0.004) -> int:
    signal = np.asarray(signal, dtype=float)
    if signal.shape[0] < 2:
        return 0
    delta = np.abs(np.diff(signal, axis=0))
    return int(np.sum(np.any(delta > min_delta, axis=1)))

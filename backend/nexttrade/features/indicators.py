"""Causal rolling indicators. No wraparound, no full-sample normalization."""

from __future__ import annotations

import numpy as np


def rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if window <= 0:
        raise ValueError("window must be positive")
    c = np.cumsum(x, axis=0)
    out = np.full_like(c, np.nan)
    if x.shape[0] < window:
        return out
    out[window - 1] = c[window - 1]
    if x.shape[0] > window:
        out[window:] = c[window:] - c[:-window]
    return out


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return rolling_sum(x, window) / float(window)


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    mean = rolling_mean(x, window)
    mean_sq = rolling_mean(np.asarray(x, dtype=float) ** 2, window)
    var = np.maximum(mean_sq - mean ** 2, 0.0)
    return np.sqrt(var)


def rolling_z(x: np.ndarray, window: int) -> np.ndarray:
    mu = rolling_mean(x, window)
    sd = rolling_std(x, window)
    z = (np.asarray(x, dtype=float) - mu) / np.maximum(sd, 1e-12)
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def ema(x: np.ndarray, span: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    span = max(int(span), 1)
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, x.shape[0]):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def returns(close: np.ndarray) -> np.ndarray:
    close = np.asarray(close, dtype=float)
    out = np.zeros_like(close)
    out[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    return out


def cap_gross(weights: np.ndarray, limit: float) -> np.ndarray:
    gross = np.sum(np.abs(weights), axis=1, keepdims=True)
    scale = np.ones_like(gross)
    np.divide(limit, gross, out=scale, where=gross > limit)
    return weights * scale


def lag(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Shift forward in time. Index t of the result is the value from t-k. No wrap."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    if k <= 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out

"""Time-of-day liquidity. Equities and commodities are scaled down in thin hours.

Crypto stays fully sized. The scaler is causal: it only reads the bar's own timestamp.
"""

from __future__ import annotations

import numpy as np


def liquidity_scale(hours: np.ndarray, asset_classes: list[str]) -> np.ndarray:
    """Return a (T, A) multiplier in (0, 1]. `hours` is the UTC hour of each bar."""
    hours = np.asarray(hours, dtype=int).reshape(-1)
    scale = np.ones((hours.shape[0], len(asset_classes)), dtype=float)
    for j, asset_class in enumerate(asset_classes):
        if asset_class == "crypto":
            continue
        column = np.full(hours.shape[0], 0.75, dtype=float)
        column[(hours >= 0) & (hours < 7)] = 0.55
        column[(hours >= 13) & (hours < 21)] = 1.0
        scale[:, j] = column
    return scale

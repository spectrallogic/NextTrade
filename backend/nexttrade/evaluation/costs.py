"""Explicit trading frictions. Same constants feed the research backtest and the paper broker."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cost:
    fee: float
    slippage: float
    half_spread: float

    @property
    def one_way(self) -> float:
        """Fraction of notional paid to cross the spread, slip, and pay the fee."""
        return self.fee + self.slippage + self.half_spread


# Crypto taker-style costs are intentionally harsher than equities.
COSTS: dict[str, Cost] = {
    "crypto": Cost(fee=0.0010, slippage=0.0005, half_spread=0.0002),
    "equity": Cost(fee=0.00005, slippage=0.0004, half_spread=0.00015),
    "commodity": Cost(fee=0.0002, slippage=0.0004, half_spread=0.0001),
}


def cost_for(asset_class: str) -> Cost:
    # ETFs and spot FX use the equity schedule. They are not a license to lever.
    key = {"etf": "equity", "fx": "equity"}.get(asset_class, asset_class)
    return COSTS[key]


def cost_vector(asset_classes: list[str]) -> list[float]:
    return [cost_for(name).one_way for name in asset_classes]


def liquidity_scaled_costs(close, volume, asset_classes: list[str], window: int = 21) -> "np.ndarray":
    """Raise costs on thin names. Never cheaper than the base schedule, never above 3x.

    The multiplier uses a trailing average of dollar volume, so today's print
    does not get a free pass and the future is not used.
    """
    import numpy as np

    from nexttrade.features.indicators import rolling_mean

    close = np.asarray(close, dtype=float)
    volume = np.asarray(volume, dtype=float)
    base = np.array([cost_for(name).one_way for name in asset_classes], dtype=float)
    dollar = np.maximum(volume, 0.0) * np.maximum(close, 0.0)
    trail = rolling_mean(dollar, window)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmedian(np.where(trail > 0, trail, np.nan), axis=1)
    multiplier = np.ones_like(trail)
    for i, center in enumerate(ref):
        if not np.isfinite(center) or center <= 0:
            continue
        row = trail[i]
        scaled = center / np.maximum(row, 1e-6)
        scaled = np.clip(scaled, 1.0, 3.0)
        scaled = np.where(np.isfinite(row) & (row > 0), scaled, 1.5)
        multiplier[i] = scaled
    multiplier = np.nan_to_num(multiplier, nan=1.0, posinf=3.0, neginf=1.0)
    multiplier = np.maximum(multiplier, 1.0)
    return base.reshape(1, -1) * multiplier

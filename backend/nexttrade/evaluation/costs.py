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

"""Decompose the walk-forward book by asset class and strategy family.

Contributions are lagged weight times asset return, so they match the
no-lookahead backtest. They are a description of the path, not a new trial.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from nexttrade.config import Settings
from nexttrade.data.universe_wide import PAPER_SUBSET
from nexttrade.evaluation.backtest import portfolio_returns
from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.metrics import aggregate_bars
from nexttrade.evaluation.research import ResearchResult
from nexttrade.features.indicators import cap_gross
from nexttrade.strategies import FAMILY_LABELS


def attribute(result: ResearchResult) -> dict:
    close = result.market.close
    asset_ret = np.zeros_like(close)
    asset_ret[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    held = np.zeros_like(result.core_weights)
    held[1:] = result.core_weights[:-1] + result.sleeve_weights[:-1]
    if result.market.tradable is not None:
        held = held * result.market.tradable
    contrib = held * asset_ret
    by_symbol = contrib.sum(axis=0)
    classes: dict[str, float] = defaultdict(float)
    class_count: dict[str, int] = defaultdict(int)
    for symbol, asset_class, value in zip(result.market.symbols, result.market.asset_classes, by_symbol):
        classes[asset_class] += float(value)
        class_count[asset_class] += 1
    class_rows = [
        {"asset_class": name, "symbols": class_count[name], "contribution": classes[name]}
        for name in sorted(classes)
    ]
    families: dict[str, list] = defaultdict(list)
    for view in result.strategies:
        families[view.genome.strategy_type].append(view)
    family_rows = []
    for name in sorted(families):
        views = families[name]
        family_rows.append(
            {
                "family": name,
                "label": FAMILY_LABELS.get(name, name),
                "n": len(views),
                "funded": sum(1 for view in views if view.funded),
                "research_alloc": float(sum(view.allocation_research for view in views)),
                "best_oos_sharpe": float(max(view.oos_sharpe for view in views)),
                "best_deflated_sharpe": float(max(view.dsr for view in views)),
                "best_holdout_sharpe": None
                if all(view.holdout_sharpe is None for view in views)
                else float(max(view.holdout_sharpe or -1e9 for view in views)),
                "word_seeds": [list(view.genome.words) for view in views if view.genome.words],
            }
        )
    return {"by_class": class_rows, "by_family": family_rows}


def paper_subset_daily(result: ResearchResult, settings: Settings) -> np.ndarray:
    """Walk-forward daily returns of the liquid slice the paper loop is allowed to trade."""
    wanted = set(PAPER_SUBSET)
    mask = np.array([symbol in wanted for symbol in result.market.symbols], dtype=float)
    if not mask.any():
        return np.asarray(result.daily_returns[settings.burn_days :], dtype=float)
    weights = (result.core_weights + result.sleeve_weights) * mask
    if result.market.tradable is not None:
        weights = weights * result.market.tradable
    weights = cap_gross(weights, settings.max_gross_pct)
    costs = np.array([cost_for(name).one_way for name in result.market.asset_classes], dtype=float)
    daily = aggregate_bars(portfolio_returns(weights, result.market.close, costs), settings.bars_per_day)
    return daily[settings.burn_days :]

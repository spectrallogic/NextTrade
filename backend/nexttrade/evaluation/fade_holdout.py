"""Costed 24-day and 5-day fades on the held-out GDELT files.

The rules are docs/CONTRARIAN_24D.md. This module does not choose a horizon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nexttrade.evaluation.backtest import portfolio_returns
from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.metrics import deflated_sharpe, pbo_cscv, sharpe
from nexttrade.features.indicators import cap_gross


@dataclass(frozen=True)
class _Event:
    t: int
    asset: int
    fade: int  # -1 or +1


def newey_west_t(returns: np.ndarray, lag: int) -> float | None:
    """Bartlett-kernel t-stat of the mean. Lag is H-1. None if the variance is not positive."""
    r = np.asarray(returns, dtype=float).reshape(-1)
    n = int(r.size)
    if n < lag + 2 or lag < 0:
        return None
    mu = float(r.mean())
    demean = r - mu
    gamma0 = float(np.dot(demean, demean) / n)
    var = gamma0
    for j in range(1, lag + 1):
        gamma = float(np.dot(demean[j:], demean[:-j]) / n)
        weight = 1.0 - j / (lag + 1.0)
        var += 2.0 * weight * gamma
    if var <= 0.0 or not math.isfinite(var):
        return None
    return float(mu / math.sqrt(var / n))


def compound_return(close: np.ndarray, start: int, horizon: int, asset: int) -> float:
    """Compound daily simple returns over `horizon` bars. A 10x daily print earns nothing that day."""
    growth = 1.0
    for step in range(1, horizon + 1):
        previous = float(close[start + step - 1, asset])
        current = float(close[start + step, asset])
        day = current / max(previous, 1e-12) - 1.0
        if abs(day) >= 10.0:
            day = 0.0
        growth *= 1.0 + day
    return growth - 1.0


def _events_from_items(items: list[dict], market) -> list[_Event]:
    from datetime import datetime

    from nexttrade.data.news import expand_symbols, first_visible_index

    index = {symbol: i for i, symbol in enumerate(market.symbols)}
    found: list[_Event] = []
    seen_slot: set[tuple[int, int]] = set()
    for item in items:
        try:
            seen = datetime.fromisoformat(str(item["seen"]))
        except (TypeError, ValueError):
            continue
        bar = first_visible_index(seen, market.utc_date)
        if bar is None:
            continue
        polarity = float(item.get("polarity") or 0.0)
        if polarity == 0.0:
            continue
        fade = -1 if polarity > 0.0 else 1
        for symbol in expand_symbols(str(item.get("title") or ""), list(item.get("symbols") or [])):
            asset = index.get(symbol)
            if asset is None or (bar, asset) in seen_slot:
                continue
            seen_slot.add((bar, asset))
            found.append(_Event(bar, asset, fade))
    found.sort(key=lambda event: (event.t, event.asset))
    return found


def _nonoverlapping(events: list[_Event], horizon: int) -> list[_Event]:
    last: dict[int, int] = {}
    kept: list[_Event] = []
    for event in events:
        previous = last.get(event.asset, -10**9)
        if event.t >= previous + horizon:
            kept.append(event)
            last[event.asset] = event.t
    return kept


def _costed(events: list[_Event], close: np.ndarray, classes: list[str], horizon: int) -> np.ndarray:
    out = []
    n = close.shape[0]
    for event in events:
        if event.t < 0 or event.t + horizon >= n:
            continue
        price = compound_return(close, event.t, horizon, event.asset)
        one_way = float(cost_for(classes[event.asset]).one_way)
        out.append(event.fade * 0.05 * price - 2.0 * one_way * 0.05)
    return np.asarray(out, dtype=float)


def _portfolio(events: list[_Event], close: np.ndarray, classes: list[str], horizon: int) -> np.ndarray:
    n, n_assets = close.shape
    signal = np.zeros_like(close)
    occupied = np.full(n_assets, -1)
    for event in events:
        if event.t <= occupied[event.asset]:
            continue
        if event.t + horizon >= n:
            continue
        signal[event.t : event.t + horizon, event.asset] = event.fade * 0.05
        occupied[event.asset] = event.t + horizon - 1
    signal = np.clip(signal, -0.10, 0.10)
    signal = cap_gross(signal, 0.80)
    costs = np.array([cost_for(name).one_way for name in classes], dtype=float)
    return portfolio_returns(signal, close, costs)


def _hypothesis(events: list[_Event], close: np.ndarray, classes: list[str], horizon: int) -> dict:
    usable = [event for event in events if event.t + horizon < close.shape[0]]
    kept = _nonoverlapping(usable, horizon)
    costed_kept = _costed(kept, close, classes, horizon)
    costed_all = _costed(usable, close, classes, horizon)
    mean = float(costed_kept.mean()) if costed_kept.size else None
    t_stat = newey_west_t(costed_all, horizon - 1) if costed_all.size else None
    stat_pass = bool(
        mean is not None
        and mean > 0.0
        and costed_kept.size >= 60
        and t_stat is not None
        and t_stat > 1.645
    )
    return {
        "horizon": horizon,
        "n_events": len(usable),
        "n_nonoverlapping": int(costed_kept.size),
        "costed_mean": mean,
        "newey_west_t": t_stat,
        "stat_pass": stat_pass,
    }


def _gates(h4_daily: np.ndarray, h5_daily: np.ndarray) -> dict:
    if h4_daily.size < 126 + 8 or h5_daily.size < 126 + 8:
        return {
            "deflated_sharpe": 0.0,
            "pbo": None,
            "pre_holdout_sharpe": 0.0,
            "holdout_sharpe": 0.0,
            "gates_pass": False,
        }
    selection = h4_daily[:-126]
    holdout = h4_daily[-126:]
    dsr = float(deflated_sharpe(selection, 2))
    matrix = np.column_stack([h4_daily[:-126], h5_daily[:-126]])
    blocks = 8 if matrix.shape[0] >= 16 else 4
    pbo = pbo_cscv(matrix, blocks=blocks) if matrix.shape[0] >= blocks * 2 else None
    pre = float(sharpe(selection))
    tail = float(sharpe(holdout))
    gates_pass = bool(dsr >= 0.95 and pbo is not None and pbo <= 0.20 and pre > 0.0 and tail > 0.0)
    return {
        "deflated_sharpe": dsr,
        "pbo": pbo,
        "pre_holdout_sharpe": pre,
        "holdout_sharpe": tail,
        "gates_pass": gates_pass,
    }


def evaluate_fade_holdout(market, items: list[dict] | None = None) -> dict:
    """Score H4 and H5. Downloads the held-out files only when news is on and `items` is omitted."""
    from nexttrade.data.news import news_enabled

    status = "injected"
    if items is None:
        if not news_enabled():
            return {"ran": False, "reason": "NEXTTRADE_NEWS=0", "funded": False}
        from nexttrade.data.archives import load_gdelt_holdout

        items, status = load_gdelt_holdout()
    events = _events_from_items(items, market)
    h4 = _hypothesis(events, market.close, market.asset_classes, 24)
    h5 = _hypothesis(events, market.close, market.asset_classes, 5)
    h4_daily = _portfolio(events, market.close, market.asset_classes, 24)
    h5_daily = _portfolio(events, market.close, market.asset_classes, 5)
    gates = _gates(h4_daily, h5_daily)
    funded = bool(h4["stat_pass"] and gates["gates_pass"])
    return {
        "ran": True,
        "files": status,
        "headlines": len(items),
        "events": len(events),
        "h4": h4,
        "h5": h5,
        "gates": gates,
        "funded": funded,
        "sleeve": "funded" if funded else "report-only",
    }

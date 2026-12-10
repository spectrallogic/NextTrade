"""Four pre-registered tests from docs/IDEAS_R7.md. No free parameters."""

from __future__ import annotations

import numpy as np

from nexttrade.evaluation.backtest import portfolio_returns
from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.fade_holdout import newey_west_t
from nexttrade.evaluation.metrics import deflated_sharpe, norm_cdf, pbo_cscv, sharpe
from nexttrade.features.indicators import cap_gross

BANNED = {
    "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "GC=F", "CL=F", "TSLA", "NVDA",
    "GLD", "USO", "SMH", "AMD", "AVGO", "XOM", "CVX", "XLE", "SPY", "QQQ", "IWM",
    "DIA", "XLK", "XLF", "SLV", "TLT", "HYG", "EEM", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
}
LETTERS = set("QVWYZ")
WINDOW_START = 20180102
WINDOW_END = 20191231
ONE_WAY = cost_for("equity").one_way
SIZE = 0.05
ROUND_TRIP = 2.0 * ONE_WAY * SIZE


def holdout_names(symbols: list[str], classes: list[str]) -> list[int]:
    chosen = []
    for i, (symbol, asset_class) in enumerate(zip(symbols, classes)):
        if asset_class != "equity" or not symbol or symbol[0] not in LETTERS or symbol in BANNED:
            continue
        chosen.append(i)
    return chosen


def _day_return(close: np.ndarray, t: int, asset: int) -> float:
    if t <= 0:
        return 0.0
    move = float(close[t, asset]) / max(float(close[t - 1, asset]), 1e-12) - 1.0
    if abs(move) >= 10.0:
        move = 0.0
    return move


def _compound(close: np.ndarray, start: int, horizon: int, asset: int) -> float | None:
    if start < 0 or start + horizon >= close.shape[0]:
        return None
    growth = 1.0
    for step in range(1, horizon + 1):
        move = _day_return(close, start + step, asset)
        growth *= 1.0 + move
    return growth - 1.0


def _tradable(market, t: int, asset: int) -> bool:
    if market.tradable is None:
        return True
    return float(market.tradable[t, asset]) > 0.0


def _window_split(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero((dates >= WINDOW_START) & (dates <= WINDOW_END))
    if idx.size < 63 + 8:
        return np.array([], dtype=int), np.array([], dtype=int)
    return idx[:-63], idx[-63:]


def _costed(sign: int, price_return: float) -> float:
    return sign * SIZE * price_return - ROUND_TRIP


def _monday(market, names: list[int]) -> tuple[list[float], list[float], np.ndarray]:
    """Prior-session long that earns the Monday. Portfolio series is one value per Monday."""
    close = market.close
    signal = np.zeros_like(close)
    episodes: list[float] = []
    mondays: list[float] = []
    for t in range(1, close.shape[0]):
        if int(market.weekday[t]) != 0 or not (WINDOW_START <= int(market.utc_date[t]) <= WINDOW_END):
            continue
        day_values = []
        for asset in names:
            if not _tradable(market, t, asset):
                continue
            value = _costed(1, _day_return(close, t, asset))
            episodes.append(value)
            day_values.append(value)
            signal[t - 1, asset] = SIZE
        if day_values:
            mondays.append(float(np.mean(day_values)))
    return episodes, mondays, _book(signal, close, market.asset_classes)


def _gold_short(market, names: list[int]) -> tuple[list[float], np.ndarray]:
    if "GC=F" not in market.symbols:
        return [], np.zeros(market.n)
    gold = market.symbols.index("GC=F")
    close = market.close
    gold_ret = np.full(close.shape[0], np.nan)
    gold_ret[5:] = close[5:, gold] / np.maximum(close[:-5, gold], 1e-12) - 1.0
    signal = np.zeros_like(close)
    occupied = {asset: -1 for asset in names}
    episodes: list[float] = []
    for t in range(252, close.shape[0]):
        if not (WINDOW_START <= int(market.utc_date[t]) <= WINDOW_END):
            continue
        hist = gold_ret[t - 252 : t]
        hist = hist[np.isfinite(hist)]
        if hist.size < 60 or not np.isfinite(gold_ret[t]):
            continue
        if gold_ret[t] < np.quantile(hist, 0.90):
            continue
        for asset in names:
            if t <= occupied[asset] or not _tradable(market, t, asset):
                continue
            price = _compound(close, t, 5, asset)
            if price is None:
                continue
            episodes.append(_costed(-1, price))
            signal[t : t + 5, asset] = -SIZE
            occupied[asset] = t + 4
    return episodes, _book(signal, close, market.asset_classes)


def _wick(market, names: list[int]) -> tuple[list[float], np.ndarray]:
    close = market.close
    volume = market.volume
    signal = np.zeros_like(close)
    occupied = {asset: -1 for asset in names}
    episodes: list[float] = []
    for t in range(61, close.shape[0]):
        if not (WINDOW_START <= int(market.utc_date[t]) <= WINDOW_END):
            continue
        for asset in names:
            if t <= occupied[asset] or not _tradable(market, t, asset):
                continue
            hist = volume[t - 60 : t, asset]
            if np.count_nonzero(hist > 0) < 30:
                continue
            if volume[t, asset] < np.quantile(hist, 0.95):
                continue
            if _day_return(close, t, asset) <= 0.02:
                continue
            price = _compound(close, t, 5, asset)
            if price is None:
                continue
            episodes.append(_costed(-1, price))
            signal[t : t + 5, asset] = -SIZE
            occupied[asset] = t + 4
    return episodes, _book(signal, close, market.asset_classes)


def _breadth(market, names: list[int]) -> tuple[list[float], np.ndarray]:
    close = market.close
    trail = np.full(close.shape, np.nan)
    trail[21:] = close[21:] / np.maximum(close[:-21], 1e-12) - 1.0
    cols = np.array(names, dtype=int)
    disp = np.full(close.shape[0], np.nan)
    for t in range(21, close.shape[0]):
        row = trail[t, cols]
        row = row[np.isfinite(row)]
        if row.size >= 10:
            disp[t] = float(np.std(row))
    signal = np.zeros_like(close)
    occupied = {asset: -1 for asset in names}
    episodes: list[float] = []
    for t in range(252, close.shape[0]):
        if not (WINDOW_START <= int(market.utc_date[t]) <= WINDOW_END):
            continue
        hist = disp[t - 252 : t]
        hist = hist[np.isfinite(hist)]
        if hist.size < 60 or not np.isfinite(disp[t]) or disp[t] < np.quantile(hist, 0.80):
            continue
        row = trail[t, cols]
        finite = np.isfinite(row)
        if int(finite.sum()) < 10:
            continue
        cutoff = np.quantile(row[finite], 0.20)
        losers = [names[k] for k in range(len(names)) if finite[k] and row[k] <= cutoff]
        for asset in losers:
            if t <= occupied[asset] or not _tradable(market, t, asset):
                continue
            price = _compound(close, t, 10, asset)
            if price is None:
                continue
            episodes.append(_costed(1, price))
            signal[t : t + 10, asset] = SIZE
            occupied[asset] = t + 9
    return episodes, _book(signal, close, market.asset_classes)


def _book(signal: np.ndarray, close: np.ndarray, classes: list[str]) -> np.ndarray:
    weights = cap_gross(np.clip(signal, -0.10, 0.10), 0.80)
    costs = np.array([cost_for(name).one_way for name in classes], dtype=float)
    return portfolio_returns(weights, close, costs)


def _holm(p_values: list[float]) -> list[bool]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    passed = [False] * len(p_values)
    m = len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] <= 0.05 / (m - rank):
            passed[i] = True
        else:
            break
    return passed


def _summarize(name: str, episodes: list[float], series: list[float] | np.ndarray, lag: int, daily: np.ndarray, select: np.ndarray, holdout: np.ndarray) -> dict:
    values = np.asarray(episodes, dtype=float)
    mean = float(values.mean()) if values.size else None
    t_stat = newey_west_t(np.asarray(series, dtype=float), lag) if np.size(series) else None
    p_value = 1.0 if t_stat is None else float(1.0 - norm_cdf(t_stat))
    selection = daily[select] if select.size else np.zeros(0)
    tail = daily[holdout] if holdout.size else np.zeros(0)
    return {
        "name": name,
        "n": int(values.size),
        "costed_mean": mean,
        "newey_west_t": t_stat,
        "p": p_value,
        "deflated_sharpe": float(deflated_sharpe(selection, 4)) if selection.size else 0.0,
        "pre_holdout_sharpe": float(sharpe(selection)) if selection.size else 0.0,
        "holdout_sharpe": float(sharpe(tail)) if tail.size else 0.0,
        "daily": daily,
    }


def evaluate_fresh_ideas(market) -> dict:
    names = holdout_names(market.symbols, market.asset_classes)
    select, holdout = _window_split(market.utc_date)
    episodes_m, mondays, daily_m = _monday(market, names)
    episodes_g, daily_g = _gold_short(market, names)
    episodes_w, daily_w = _wick(market, names)
    episodes_b, daily_b = _breadth(market, names)
    rows = [
        _summarize("H6", episodes_m, mondays, 1, daily_m, select, holdout),
        _summarize("H7", episodes_g, episodes_g, 4, daily_g, select, holdout),
        _summarize("H8", episodes_w, episodes_w, 4, daily_w, select, holdout),
        _summarize("H9", episodes_b, episodes_b, 9, daily_b, select, holdout),
    ]
    holm = _holm([row["p"] for row in rows])
    dailies = [row.pop("daily") for row in rows]
    pbo = None
    if select.size >= 16:
        matrix = np.column_stack([day[select] for day in dailies])
        blocks = 8 if matrix.shape[0] >= 16 else 4
        pbo = pbo_cscv(matrix, blocks=blocks)
    funded = []
    for row, ok in zip(rows, holm):
        stat = bool(
            ok
            and row["n"] >= 60
            and row["costed_mean"] is not None
            and row["costed_mean"] > 0.0
            and row["newey_west_t"] is not None
            and row["newey_west_t"] > 1.645
        )
        gates = bool(
            stat
            and row["deflated_sharpe"] >= 0.95
            and pbo is not None
            and pbo <= 0.20
            and row["pre_holdout_sharpe"] > 0.0
            and row["holdout_sharpe"] > 0.0
        )
        row["holm"] = ok
        row["stat_pass"] = stat
        row["funded"] = gates
        row["sleeve"] = "funded" if gates else "report-only"
        if gates:
            funded.append(row["name"])
    return {
        "ran": True,
        "names": len(names),
        "hypotheses": rows,
        "pbo": pbo,
        "funded": funded,
        "sleeve": "funded" if funded else "report-only",
    }

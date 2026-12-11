"""Crowd tests. The rules are docs/CROWD_R10.md."""

from __future__ import annotations

import os

import numpy as np

from nexttrade.crowd.simulator import fingerprints_present, simulate, stylized_facts
from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.fade_holdout import newey_west_t
from nexttrade.evaluation.metrics import deflated_sharpe, norm_cdf, pbo_cscv, sharpe

LIQUID = ("SPY", "QQQ", "IWM", "GLD", "USO", "TLT", "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD")
SHORT_NAMES = ("SPY", "QQQ", "NVDA", "TSLA", "AMD", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "IWM", "XLE", "GLD", "USO", "SMH")
CASCADE = ("BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "GC=F", "CL=F", "TSLA", "NVDA", "AMD", "GLD", "USO", "SMH", "XLE")
HOLD_START = 20240102
HOLD_END = 20240628
SIZE = 0.05


def _indexes(symbols: list[str], wanted: tuple[str, ...]) -> list[int]:
    index = {symbol: i for i, symbol in enumerate(symbols)}
    return [index[symbol] for symbol in wanted if symbol in index]


def _cost(sign: int, price_return: float, asset_class: str) -> float:
    one_way = float(cost_for(asset_class).one_way)
    return sign * SIZE * price_return - 2.0 * one_way * SIZE


def _compound(close: np.ndarray, start: int, horizon: int, asset: int) -> float | None:
    if start < 0 or start + horizon >= close.shape[0]:
        return None
    growth = 1.0
    for step in range(1, horizon + 1):
        previous = float(close[start + step - 1, asset])
        move = float(close[start + step, asset]) / max(previous, 1e-12) - 1.0
        if abs(move) >= 10.0:
            move = 0.0
        growth *= 1.0 + move
    return growth - 1.0


def _book(weights: np.ndarray, close: np.ndarray, classes: list[str]) -> np.ndarray:
    gross = np.abs(weights).sum(axis=1, keepdims=True)
    scale = np.ones_like(gross)
    np.divide(0.80, gross, out=scale, where=gross > 0.80)
    weights = np.clip(weights, -0.10, 0.10) * scale
    rets = np.zeros_like(close)
    rets[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    rets = np.where(np.abs(rets) >= 10.0, 0.0, rets)
    one_way = np.array([cost_for(name).one_way for name in classes], dtype=float)
    held = np.zeros_like(weights)
    held[1:] = weights[:-1]
    previous = np.zeros_like(held)
    previous[1:] = held[:-1]
    turnover = np.abs(held - previous)
    return (held * rets).sum(axis=1) - (turnover * one_way).sum(axis=1)


def _h10(market) -> tuple[list[tuple[int, float]], np.ndarray]:
    cols = _indexes(market.symbols, LIQUID)
    if len(cols) < 4:
        return [], np.zeros(market.n)
    rets = np.zeros((market.n, len(cols)))
    rets[1:] = market.close[1:, cols] / np.maximum(market.close[:-1, cols], 1e-12) - 1.0
    rets = np.where(np.abs(rets) >= 10.0, 0.0, rets)
    basket = rets.mean(axis=1)
    csad = np.mean(np.abs(rets - basket[:, None]), axis=1)
    classes = [market.asset_classes[i] for i in cols]
    occupied = {asset: -1 for asset in cols}
    episodes: list[tuple[int, float]] = []
    weights = np.zeros((market.n, len(cols)))
    for t in range(252, market.n - 5):
        hist = csad[t - 252 : t]
        hist = hist[np.isfinite(hist)]
        if hist.size < 60 or not np.isfinite(csad[t]) or basket[t] >= 0.0:
            continue
        if csad[t] >= float(np.quantile(hist, 0.10)):
            continue
        day = int(market.utc_date[t])
        for slot, asset in enumerate(cols):
            if t <= occupied[asset]:
                continue
            price = _compound(market.close, t, 5, asset)
            if price is None:
                continue
            episodes.append((day, _cost(1, price, classes[slot])))
            weights[t : t + 5, slot] = SIZE
            occupied[asset] = t + 4
    return episodes, _book(weights, market.close[:, cols], classes)


def _h11(market) -> tuple[list[tuple[int, float]], np.ndarray]:
    from nexttrade.crowd.feeds import asia_btc_and_us

    episodes, by_date = asia_btc_and_us()
    daily = np.zeros(market.n)
    for day, value in by_date.items():
        slots = np.flatnonzero(market.utc_date == day)
        if slots.size:
            daily[int(slots[0])] = value
    return episodes, daily


def _h12(market) -> tuple[list[tuple[int, float]], np.ndarray]:
    from nexttrade.crowd.feeds import short_ratios

    ratios = short_ratios()
    cols = _indexes(market.symbols, SHORT_NAMES)
    if not ratios or not cols:
        return [], np.zeros(market.n)
    classes = [market.asset_classes[i] for i in cols]
    occupied = {asset: -1 for asset in cols}
    episodes: list[tuple[int, float]] = []
    weights = np.zeros((market.n, len(cols)))
    for slot, asset in enumerate(cols):
        series = ratios.get(market.symbols[asset]) or {}
        history: list[float] = []
        for t in range(market.n - 5):
            day = int(market.utc_date[t])
            ratio = series.get(day)
            if ratio is None:
                continue
            if len(history) >= 60 and t > occupied[asset]:
                if ratio >= float(np.quantile(history[-60:], 0.90)):
                    price = _compound(market.close, t, 5, asset)
                    if price is not None:
                        episodes.append((day, _cost(1, price, classes[slot])))
                        weights[t : t + 5, slot] = SIZE
                        occupied[asset] = t + 4
            history.append(float(ratio))
    return episodes, _book(weights, market.close[:, cols], classes)


def _h13(market) -> tuple[list[tuple[int, float]], np.ndarray]:
    from nexttrade.crowd.feeds import wednesday_counts

    counts = wednesday_counts()
    cols = _indexes(market.symbols, CASCADE)
    if not counts or not cols:
        return [], np.zeros(market.n)
    classes = [market.asset_classes[i] for i in cols]
    date_index = {int(day): i for i, day in enumerate(market.utc_date)}
    occupied = {asset: -1 for asset in cols}
    episodes: list[tuple[int, float]] = []
    weights = np.zeros((market.n, len(cols)))
    for slot, asset in enumerate(cols):
        series = counts.get(market.symbols[asset]) or []
        for i, (file_date, count, tone) in enumerate(series):
            prior = [row[1] for row in series[max(0, i - 20) : i]]
            if len(prior) < 20 or float(tone) <= 0.0 or count < float(np.quantile(prior, 0.90)):
                continue
            later = [index for day, index in date_index.items() if day > int(file_date)]
            if not later:
                continue
            t = min(later)
            if t <= occupied[asset]:
                continue
            price = _compound(market.close, t, 5, asset)
            if price is None:
                continue
            episodes.append((int(market.utc_date[t]), _cost(-1, price, classes[slot])))
            weights[t : min(market.n, t + 5), slot] = -SIZE
            occupied[asset] = t + 4
    return episodes, _book(weights, market.close[:, cols], classes)


def _holm(p_values: list[float]) -> list[bool]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    passed = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] <= 0.05 / (len(p_values) - rank):
            passed[i] = True
        else:
            break
    return passed


def _row(name: str, episodes: list[tuple[int, float]], daily: np.ndarray, dates: np.ndarray, lag: int) -> dict:
    from nexttrade.evaluation.metrics import deflated_sharpe, norm_cdf, sharpe

    hold = [value for day, value in episodes if 20240102 <= int(day) <= 20240628]
    values = np.asarray(hold, dtype=float)
    mean = float(values.mean()) if values.size else None
    t_stat = newey_west_t(values, lag) if values.size else None
    p_value = 1.0 if t_stat is None else float(1.0 - norm_cdf(t_stat))
    gate = (dates // 10000) == 2022
    hold_mask = (dates >= 20240102) & (dates <= 20240628)
    selection = daily[gate]
    tail = daily[hold_mask]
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


def readings(market, h10_csad_note: dict | None = None) -> dict:
    from nexttrade.crowd.feeds import form4_readings, panel_tape

    note = h10_csad_note or {}
    tape = panel_tape()
    panel = {
        "herding_csad": note.get("csad"),
        "herding_vs_median": note.get("vs_median"),
        "short_ratio": tape.get("short_ratio"),
        "short_vs_median": tape.get("short_vs_median"),
        "article_z": tape.get("article_z"),
        "hype_share": tape.get("hype_share"),
        "duplicate_share": tape.get("duplicate_share"),
        "correction_mentions": tape.get("correction_mentions"),
        "tone_dispersion": tape.get("tone_dispersion"),
        "false_vs_true": tape.get("false_vs_true"),
        "form4": form4_readings(),
        "missing": ["13F bulk holdings", "labeled on-chain whale transfers", "labeled false-news price study"],
    }
    return panel


def _latest_csad(market) -> dict:
    cols = _indexes(market.symbols, LIQUID)
    if len(cols) < 4:
        return {}
    rets = np.zeros((market.n, len(cols)))
    rets[1:] = market.close[1:, cols] / np.maximum(market.close[:-1, cols], 1e-12) - 1.0
    basket = rets.mean(axis=1)
    csad = np.mean(np.abs(rets - basket[:, None]), axis=1)
    hist = csad[-252:]
    hist = hist[np.isfinite(hist)]
    latest = float(csad[-1]) if np.isfinite(csad[-1]) else None
    median = float(np.median(hist)) if hist.size else None
    return {"csad": latest, "vs_median": None if latest is None or not median else latest / median}


def evaluate_crowd(market) -> dict:
    if os.environ.get("NEXTTRADE_CROWD", "0") != "1":
        return {"ran": False, "sleeve": "off"}
    facts = stylized_facts(**simulate())
    h10_eps, h10_daily = _h10(market)
    h11_eps, h11_daily = _h11(market)
    h12_eps, h12_daily = _h12(market)
    h13_eps, h13_daily = _h13(market)
    rows = [
        _row("H10", h10_eps, h10_daily, market.utc_date, 4),
        _row("H11", h11_eps, h11_daily, market.utc_date, 1),
        _row("H12", h12_eps, h12_daily, market.utc_date, 4),
        _row("H13", h13_eps, h13_daily, market.utc_date, 4),
    ]
    holm = _holm([row["p"] for row in rows])
    paths = [row.pop("daily") for row in rows]
    gate = (market.utc_date // 10000) == 2022
    pbo = None
    if np.count_nonzero(gate) >= 16:
        matrix = np.column_stack([path[gate] for path in paths])
        blocks = 8 if matrix.shape[0] >= 16 else 4
        if matrix.shape[0] >= blocks * 2:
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
        row["holm"] = bool(ok)
        row["stat_pass"] = stat
        row["funded"] = gates
        row["sleeve"] = "funded" if gates else "report-only"
        if gates:
            funded.append(row["name"])
    panel = readings(market)
    panel.update(_latest_csad(market))
    return {
        "ran": True,
        "simulator": facts,
        "simulator_ok": fingerprints_present(facts),
        "hypotheses": rows,
        "pbo": None if pbo is None else float(pbo),
        "funded": funded,
        "sleeve": "funded" if funded else "report-only",
        "readings": panel,
    }

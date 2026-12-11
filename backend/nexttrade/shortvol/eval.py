"""Score the frozen short-volume rule. Thresholds live in docs/SHORTVOL_R11.md."""

from __future__ import annotations

import math
import os

import numpy as np

from nexttrade.evaluation.fade_holdout import newey_west_t
from nexttrade.evaluation.metrics import deflated_sharpe, norm_cdf, pbo_cscv, sharpe

NAMES = ("SPY", "QQQ", "NVDA", "TSLA", "AMD", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "IWM", "XLE", "GLD", "USO", "SMH")
SIZE = 0.05
ONE_WAY = 0.0006
HOLD_START = 20140102
HOLD_END = 20151231
CNMS_START = 20180801


def banned(day: int) -> bool:
    return (day // 10000) == 2022 or 20240102 <= day <= 20240628


def holdout(day: int) -> bool:
    return HOLD_START <= day <= HOLD_END


def stress(day: int) -> bool:
    return not banned(day) and not holdout(day)


def rate_label(day: int) -> str:
    if (20190801 <= day <= 20200316) or (20240919 <= day <= 20251211):
        return "cut"
    if (20151217 <= day <= 20181220) or (20220317 <= day <= 20230727) or (20260917 <= day <= 20261210):
        return "hike"
    return "other"


def covid(day: int) -> bool:
    return 20200219 <= day <= 20200323


def family(day: int) -> str:
    return "cnms" if day >= CNMS_START else "trf"


def _compound(close: np.ndarray, start: int) -> float | None:
    if start < 0 or start + 5 >= close.shape[0]:
        return None
    growth = 1.0
    for step in range(1, 6):
        previous = float(close[start + step - 1])
        nxt = float(close[start + step])
        if not math.isfinite(previous) or not math.isfinite(nxt) or previous <= 0:
            return None
        move = nxt / previous - 1.0
        if abs(move) >= 10.0:
            move = 0.0
        growth *= 1.0 + move
    return growth - 1.0


def _prior(close: np.ndarray, start: int, horizon: int) -> float | None:
    if start - horizon < 0:
        return None
    previous = float(close[start - horizon])
    nxt = float(close[start])
    if not math.isfinite(previous) or not math.isfinite(nxt) or previous <= 0:
        return None
    return nxt / previous - 1.0


def _book(weights: np.ndarray, close: np.ndarray) -> np.ndarray:
    gross = np.abs(weights).sum(axis=1, keepdims=True)
    scale = np.ones_like(gross)
    np.divide(0.80, gross, out=scale, where=gross > 0.80)
    weights = np.clip(weights, -0.10, 0.10) * scale
    rets = np.zeros_like(close)
    valid = np.isfinite(close)
    rets[1:] = np.where(
        valid[1:] & valid[:-1] & (close[:-1] > 0),
        close[1:] / np.maximum(close[:-1], 1e-12) - 1.0,
        0.0,
    )
    rets = np.where(np.abs(rets) >= 10.0, 0.0, rets)
    held = np.zeros_like(weights)
    held[1:] = weights[:-1]
    previous = np.zeros_like(held)
    previous[1:] = held[:-1]
    turnover = np.abs(held - previous)
    return (held * rets).sum(axis=1) - turnover.sum(axis=1) * ONE_WAY


def _signals(calendar: np.ndarray, close: np.ndarray, ratio_rows: list[dict[int, float] | None], vix: np.ndarray, conditional: bool):
    n = calendar.shape[0]
    episodes = []
    weights = np.zeros((n, len(NAMES)))
    occupied = [-1] * len(NAMES)
    for slot in range(len(NAMES)):
        series = ratio_rows[slot] or {}
        past: dict[str, list[float]] = {"cnms": [], "trf": []}
        for t, day in enumerate(int(value) for value in calendar):
            ratio = series.get(day)
            if ratio is None:
                continue
            bucket = family(day)
            sample = past[bucket]
            if len(sample) >= 60 and t > occupied[slot] and t + 5 < n:
                level = float(np.quantile(np.asarray(sample[-60:], dtype=float), 0.90))
                stressed = math.isfinite(float(vix[t])) and float(vix[t]) >= 20.0
                if ratio >= level and (stressed or not conditional):
                    price = _compound(close[:, slot], t)
                    if price is not None:
                        episodes.append(
                            {
                                "day": day,
                                "t": t,
                                "symbol": NAMES[slot],
                                "costed": SIZE * price - 2.0 * ONE_WAY * SIZE,
                                "prior1": _prior(close[:, slot], t, 1),
                                "prior5": _prior(close[:, slot], t, 5),
                                "vix": float(vix[t]) if math.isfinite(float(vix[t])) else None,
                                "rate": rate_label(day),
                            }
                        )
                        weights[t : t + 5, slot] = SIZE
                        occupied[slot] = t + 4
            sample.append(float(ratio))
    return episodes, _book(weights, close)


def _cell(rows: list[dict]) -> dict:
    values = np.asarray([row["costed"] for row in rows], dtype=float)
    mean = float(values.mean()) if values.size else None
    t_stat = newey_west_t(values, 4) if values.size else None
    return {"n": int(values.size), "costed_mean": mean, "newey_west_t": t_stat}


def _year_key(day: int) -> str:
    if 20240701 <= day <= 20241231:
        return "2024H2"
    return str(day // 10000)


def _hac_intercept(rows: list[dict]) -> dict:
    usable = [row for row in rows if row["prior5"] is not None]
    usable.sort(key=lambda row: (row["day"], row["symbol"]))
    if len(usable) < 8:
        return {"n": len(usable), "intercept": None, "intercept_t": None, "slope": None}
    y = np.asarray([row["costed"] for row in usable], dtype=float)
    x = np.asarray([row["prior5"] for row in usable], dtype=float)
    design = np.column_stack([np.ones(y.size), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    scores = design * residual[:, None]
    meat = scores.T @ scores
    lag = 4
    for step in range(1, lag + 1):
        weight = 1.0 - step / (lag + 1.0)
        gamma = scores[step:].T @ scores[:-step]
        meat = meat + weight * (gamma + gamma.T)
    try:
        variance = np.linalg.inv(design.T @ design) @ meat @ np.linalg.inv(design.T @ design)
        scale = float(variance[0, 0])
    except np.linalg.LinAlgError:
        scale = -1.0
    t_stat = None if scale <= 0 else float(beta[0] / math.sqrt(scale))
    return {"n": int(y.size), "intercept": float(beta[0]), "intercept_t": t_stat, "slope": float(beta[1])}


def _bull_mask(spy: np.ndarray) -> np.ndarray:
    out = np.full(spy.shape[0], np.nan)
    for t in range(200, spy.shape[0]):
        window = spy[t - 200 : t]
        if not np.isfinite(window).all() or not math.isfinite(float(spy[t])):
            continue
        out[t] = 1.0 if float(spy[t]) > float(window.mean()) else 0.0
    return out


def score_panel(calendar: np.ndarray, close: np.ndarray, vix: np.ndarray, ratio_rows: list[dict[int, float] | None]) -> dict:
    """calendar, close (sessions, names), vix, and one ratio map per frozen name."""
    h12_eps, h12_path = _signals(calendar, close, ratio_rows, vix, conditional=False)
    h12b_eps, h12b_path = _signals(calendar, close, ratio_rows, vix, conditional=True)
    dates = np.asarray(calendar, dtype=int)
    stress_mask = np.asarray([stress(int(day)) for day in dates])
    hold_mask = np.asarray([holdout(int(day)) for day in dates])
    bull = _bull_mask(close[:, 0])
    for episodes in (h12_eps, h12b_eps):
        for row in episodes:
            marker = bull[row["t"]]
            row["bull"] = None if not math.isfinite(float(marker)) else bool(marker >= 0.5)

    def hypothesis(name: str, episodes: list[dict], path: np.ndarray) -> dict:
        kept = [row for row in episodes if holdout(row["day"])]
        cell = _cell(kept)
        t_stat = cell["newey_west_t"]
        p_value = 1.0 if t_stat is None else float(1.0 - norm_cdf(t_stat))
        selection = path[stress_mask]
        tail = path[hold_mask]
        return {
            "name": name,
            "n": cell["n"],
            "costed_mean": cell["costed_mean"],
            "newey_west_t": t_stat,
            "p": p_value,
            "deflated_sharpe": float(deflated_sharpe(selection, 2)) if selection.size else 0.0,
            "pre_holdout_sharpe": float(sharpe(selection)) if selection.size else 0.0,
            "holdout_sharpe": float(sharpe(tail)) if tail.size else 0.0,
        }

    rows = [hypothesis("H12", h12_eps, h12_path), hypothesis("H12b", h12b_eps, h12b_path)]
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    holm = [False, False]
    for rank, index in enumerate(order):
        if rows[index]["p"] <= 0.05 / (len(rows) - rank):
            holm[index] = True
        else:
            break
    matrix = np.column_stack([h12_path[stress_mask], h12b_path[stress_mask]])
    pbo = None
    if matrix.shape[0] >= 16:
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

    stress_eps = [row for row in h12_eps if stress(row["day"])]
    years = []
    keys = []
    for row in stress_eps:
        key = _year_key(row["day"])
        if key not in keys:
            keys.append(key)
    for key in keys:
        cell = _cell([row for row in stress_eps if _year_key(row["day"]) == key])
        cell["year"] = key
        years.append(cell)
    years.sort(key=lambda cell: cell["year"])
    hold_years = []
    for year in (2014, 2015):
        cell = _cell([row for row in h12_eps if row["day"] // 10000 == year])
        cell["year"] = str(year)
        hold_years.append(cell)

    def regime(label: str, pred) -> dict:
        cell = _cell([row for row in stress_eps if pred(row)])
        cell["name"] = label
        return cell

    regimes = [
        regime("bull", lambda row: row["bull"] is True),
        regime("bear", lambda row: row["bull"] is False),
        regime("vix_high", lambda row: row["vix"] is not None and row["vix"] >= 20.0),
        regime("vix_low", lambda row: row["vix"] is not None and row["vix"] < 20.0),
        regime("hike", lambda row: row["rate"] == "hike"),
        regime("cut", lambda row: row["rate"] == "cut"),
        regime("other", lambda row: row["rate"] == "other"),
        regime("covid", lambda row: covid(row["day"])),
    ]
    reversal = {
        "prior5_down": _cell([row for row in stress_eps if row["prior5"] is not None and row["prior5"] < 0.0]),
        "prior5_up": _cell([row for row in stress_eps if row["prior5"] is not None and row["prior5"] >= 0.0]),
        "prior1_down": _cell([row for row in stress_eps if row["prior1"] is not None and row["prior1"] < 0.0]),
        "prior1_up": _cell([row for row in stress_eps if row["prior1"] is not None and row["prior1"] >= 0.0]),
        "control": _hac_intercept(stress_eps),
    }
    return {
        "ran": True,
        "hypotheses": rows,
        "pbo": None if pbo is None else float(pbo),
        "funded": funded,
        "sleeve": "funded" if funded else "report-only",
        "years": years,
        "holdout_years": hold_years,
        "regimes": regimes,
        "reversal": reversal,
        "stress_episodes": len(stress_eps),
    }


def _align(frames: dict[str, dict[int, float]], ratio_maps: dict[str, dict[int, float]]):
    spy = frames.get("SPY") or {}
    calendar = np.asarray(sorted(spy), dtype=int)
    if calendar.size == 0:
        return None
    close = np.full((calendar.size, len(NAMES)), np.nan)
    for slot, symbol in enumerate(NAMES):
        series = frames.get(symbol) or {}
        for t, day in enumerate(calendar.tolist()):
            value = series.get(int(day))
            if value is not None:
                close[t, slot] = float(value)
    vix_map = frames.get("^VIX") or {}
    vix = np.asarray([vix_map.get(int(day), np.nan) for day in calendar.tolist()], dtype=float)
    rows = [ratio_maps.get(symbol) or {} for symbol in NAMES]
    return calendar, close, vix, rows


def evaluate_shortvol(_market=None) -> dict:
    if os.environ.get("NEXTTRADE_SHORTVOL", "0") != "1":
        return {"ran": False, "sleeve": "off"}
    from nexttrade.shortvol.feeds import prices, ratios

    frames = prices()
    aligned = _align(frames, ratios())
    if aligned is None:
        return {"ran": True, "sleeve": "report-only", "hypotheses": [], "pbo": None, "note": "no prices"}
    calendar, close, vix, rows = aligned
    result = score_panel(calendar, close, vix, rows)
    result["sessions"] = int(calendar.size)
    result["start"] = int(calendar[0])
    result["end"] = int(calendar[-1])
    return result

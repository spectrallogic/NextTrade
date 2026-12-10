"""Round-8 genetic search. Rules are docs/GA_R8.md. No free parameters."""

from __future__ import annotations

import os

import numpy as np

from nexttrade.evaluation.backtest import portfolio_returns
from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.fade_holdout import newey_west_t
from nexttrade.evaluation.metrics import collapse_candidate_paths, deflated_sharpe, pbo_cscv, sharpe
from nexttrade.features.indicators import cap_gross, rolling_std

BANNED = {
    "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "GC=F", "CL=F", "TSLA", "NVDA",
    "GLD", "USO", "SMH", "AMD", "AVGO", "XOM", "CVX", "XLE", "SPY", "QQQ", "IWM",
    "DIA", "XLK", "XLF", "SLV", "TLT", "HYG", "EEM", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
}
LETTERS = set("DEF")
LINKS = {"gold": "GC=F", "oil": "CL=F", "btc": "BTC-USD", "nvda": "NVDA", "tsla": "TSLA"}
GENE_SETS = (
    ("momentum", "reversal"),
    (5, 21, 63),
    ("off", "low", "high"),
    ("off", "calm", "stress"),
    ("none", "gold", "oil", "btc", "nvda", "tsla"),
    ("any", "monday", "tom"),
    ("off", "fade_spike"),
)
TRAIN = (20160104, 20171229)
VAL = (20210104, 20221230)
HOLD = (20240701, 20241231)


def ga_names(symbols: list[str], classes: list[str]) -> list[int]:
    chosen = []
    for i, (symbol, asset_class) in enumerate(zip(symbols, classes)):
        if asset_class != "equity" or not symbol or symbol[0] not in LETTERS or symbol in BANNED:
            continue
        chosen.append(i)
    return chosen


def complexity(genome: tuple) -> int:
    vol, regime, link, season, anomaly = genome[2], genome[3], genome[4], genome[5], genome[6]
    return int(vol != "off") + int(regime != "off") + int(link != "none") + int(season != "any") + int(anomaly != "off")


def _mask(dates: np.ndarray, bounds: tuple[int, int]) -> np.ndarray:
    return (dates >= bounds[0]) & (dates <= bounds[1])


def _prepare(market, names: list[int]):
    close = market.close[:, names]
    volume = market.volume[:, names]
    rets = np.zeros_like(close)
    rets[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    rets = np.where(np.abs(rets) >= 10.0, 0.0, rets)
    vol = rolling_std(rets, 21)
    t_len, n_assets = close.shape
    vol_med = np.full_like(vol, np.nan)
    for t in range(63, t_len):
        window = vol[t - 63 : t]
        with np.errstate(invalid="ignore"):
            vol_med[t] = np.nanmedian(window, axis=0)
    raw = {}
    for lookback in (5, 21, 63):
        trail = np.zeros(t_len)
        # per name
        block = np.zeros_like(close)
        block[lookback:] = close[lookback:] / np.maximum(close[:-lookback], 1e-12) - 1.0
        raw[lookback] = np.sign(block)
        del trail
    regime = np.nanmean(vol, axis=1)
    regime_med = np.full(t_len, np.nan)
    for t in range(252, t_len):
        hist = regime[t - 252 : t]
        hist = hist[np.isfinite(hist)]
        if hist.size >= 60:
            regime_med[t] = float(np.median(hist))
    link_sign = {}
    for key, symbol in LINKS.items():
        if symbol not in market.symbols:
            link_sign[key] = None
            continue
        series = market.close[:, market.symbols.index(symbol)]
        sign = np.zeros(t_len)
        sign[5:] = np.sign(series[5:] / np.maximum(series[:-5], 1e-12) - 1.0)
        link_sign[key] = sign
    allow_monday = np.zeros(t_len, dtype=bool)
    allow_tom = np.zeros(t_len, dtype=bool)
    months = market.utc_date // 100
    # session index within its month, and whether it is the last session
    order = np.zeros(t_len, dtype=int)
    is_last = np.zeros(t_len, dtype=bool)
    run = 0
    for t in range(t_len):
        if t > 0 and months[t] != months[t - 1]:
            run = 0
            is_last[t - 1] = True
        run += 1
        order[t] = run
    is_last[-1] = True
    tom_day = is_last | (order <= 3)
    allow_monday[:-1] = market.weekday[1:] == 0
    allow_tom[:-1] = tom_day[1:]
    spike = np.zeros((t_len, n_assets), dtype=bool)
    for t in range(60, t_len):
        hist = volume[t - 60 : t]
        if hist.shape[0] < 60:
            continue
        cutoff = np.quantile(hist, 0.95, axis=0)
        spike[t] = (volume[t] >= cutoff) & (np.abs(rets[t]) > 0.02)
    tradable = np.ones((t_len, n_assets), dtype=bool)
    if market.tradable is not None:
        tradable = market.tradable[:, names] > 0
    return {
        "vol": vol,
        "vol_med": vol_med,
        "raw": raw,
        "regime": regime,
        "regime_med": regime_med,
        "link_sign": link_sign,
        "allow_monday": allow_monday,
        "allow_tom": allow_tom,
        "spike": spike,
        "tradable": tradable,
        "classes": market.asset_classes,
        "close": market.close,
    }


def _weights(genome: tuple, prep: dict, n_assets_full: int, names: list[int]) -> np.ndarray:
    signal, lookback, vol_filter, regime, link, season, anomaly = genome
    raw = prep["raw"][int(lookback)]
    position = raw if signal == "momentum" else -raw
    if link != "none":
        link_sign = prep["link_sign"].get(link)
        if link_sign is None:
            position = np.zeros_like(position)
        else:
            want = link_sign[:, None]
            if signal == "momentum":
                position = np.where(np.sign(raw) == want, position, 0.0)
            else:
                position = np.where(np.sign(raw) == -want, position, 0.0)
            position = np.where(want == 0.0, 0.0, position)
    if anomaly == "fade_spike":
        position = np.where(prep["spike"], -position, position)
    vol = prep["vol"]
    med = prep["vol_med"]
    if vol_filter == "low":
        position = np.where(vol < med, position, 0.0)
    elif vol_filter == "high":
        position = np.where(vol > med, position, 0.0)
    regime_now = prep["regime"][:, None]
    regime_med = prep["regime_med"][:, None]
    if regime == "calm":
        position = np.where(regime_now < regime_med, position, 0.0)
    elif regime == "stress":
        position = np.where(regime_now > regime_med, position, 0.0)
    if season == "monday":
        position = np.where(prep["allow_monday"][:, None], position, 0.0)
    elif season == "tom":
        position = np.where(prep["allow_tom"][:, None], position, 0.0)
    position = np.where(prep["tradable"], position, 0.0)
    position = np.where(np.isfinite(position), position, 0.0)
    narrow = np.clip(position * 0.05, -0.10, 0.10)
    full = np.zeros((narrow.shape[0], n_assets_full))
    full[:, names] = narrow
    return cap_gross(full, 0.80)


def _daily(weights: np.ndarray, market) -> np.ndarray:
    costs = np.array([cost_for(name).one_way for name in market.asset_classes], dtype=float)
    return portfolio_returns(weights, market.close, costs)


def _mean(daily: np.ndarray, mask: np.ndarray) -> float | None:
    sample = daily[mask]
    if sample.size == 0:
        return None
    return float(sample.mean())


def _draw(rng: np.random.Generator) -> tuple:
    return tuple(GENE_SETS[i][int(rng.integers(0, len(GENE_SETS[i])))] for i in range(7))


def _mutate(rng: np.random.Generator, genome: tuple) -> tuple:
    slot = int(rng.integers(0, 7))
    options = [value for value in GENE_SETS[slot] if value != genome[slot]]
    chosen = options[int(rng.integers(0, len(options)))]
    out = list(genome)
    out[slot] = chosen
    return tuple(out)


def _crossover(rng: np.random.Generator, left: tuple, right: tuple) -> tuple:
    return tuple(left[i] if rng.random() < 0.5 else right[i] for i in range(7))


def _unique(rng: np.random.Generator, genome: tuple, seen: set[tuple]) -> tuple:
    child = genome
    for _ in range(5):
        if child not in seen:
            return child
        child = _mutate(rng, child)
    return child


def _active_days(weights: np.ndarray, mask: np.ndarray) -> int:
    gross = np.abs(weights).sum(axis=1)
    earned = np.zeros(weights.shape[0], dtype=bool)
    earned[1:] = gross[:-1] > 0
    return int(np.count_nonzero(earned & mask))


def _judge(daily: np.ndarray, weights: np.ndarray, hold_mask: np.ndarray, val_mask: np.ndarray, n_trials: int, pbo: float | None) -> dict:
    sample = daily[hold_mask]
    mean = float(sample.mean()) if sample.size else None
    t_stat = newey_west_t(sample, 5) if sample.size else None
    n_active = _active_days(weights, hold_mask)
    stat = bool(mean is not None and mean > 0.0 and n_active >= 60 and t_stat is not None and t_stat > 1.645)
    dsr = float(deflated_sharpe(daily[val_mask], n_trials)) if np.count_nonzero(val_mask) else 0.0
    pre = float(sharpe(daily[val_mask])) if np.count_nonzero(val_mask) else 0.0
    tail = float(sharpe(sample)) if sample.size else 0.0
    gates = bool(stat and dsr >= 0.95 and pbo is not None and pbo <= 0.20 and pre > 0.0 and tail > 0.0)
    return {
        "costed_mean": mean,
        "newey_west_t": t_stat,
        "n": n_active,
        "stat_pass": stat,
        "deflated_sharpe": dsr,
        "pre_holdout_sharpe": pre,
        "holdout_sharpe": tail,
        "funded": gates,
        "sleeve": "funded" if gates else "report-only",
        "complexity": None,
    }


def evaluate_ga(market) -> dict:
    if os.environ.get("NEXTTRADE_GA", "0") != "1":
        return {"ran": False, "reason": "NEXTTRADE_GA=0", "sleeve": "report-only"}
    names = ga_names(market.symbols, market.asset_classes)
    if not names:
        return {"ran": True, "names": 0, "trials": 0, "sleeve": "report-only", "reason": "no names"}
    prep = _prepare(market, names)
    dates = market.utc_date
    train_mask = _mask(dates, TRAIN)
    val_mask = _mask(dates, VAL)
    hold_mask = _mask(dates, HOLD)
    rng = np.random.default_rng(23)
    seen: set[tuple] = set()
    pop: list[tuple] = []
    while len(pop) < 8:
        genome = _unique(rng, _draw(rng), seen)
        seen.add(genome)
        pop.append(genome)
    cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def materialize(genome: tuple) -> tuple[np.ndarray, np.ndarray]:
        if genome not in cache:
            weights = _weights(genome, prep, market.n_assets, names)
            cache[genome] = (weights, _daily(weights, market))
        return cache[genome]

    def train_score(genome: tuple) -> float:
        _weights_g, daily = materialize(genome)
        raw = _mean(daily, train_mask)
        if raw is None:
            return -1e9
        return raw - 0.0001 * complexity(genome)

    for _generation in range(3):
        pop.sort(key=lambda genome: (-train_score(genome), complexity(genome), genome))
        elites = pop[:4]
        children = [
            _crossover(rng, elites[0], elites[1]),
            _crossover(rng, elites[0], elites[2]),
            _mutate(rng, elites[0]),
            _mutate(rng, elites[1]),
        ]
        born = []
        for child in children:
            child = _unique(rng, child, seen)
            seen.add(child)
            born.append(child)
        pop = elites + born
    candidates = list(seen)
    val_score = {}
    val_paths = []
    for genome in candidates:
        _w, daily = materialize(genome)
        raw = _mean(daily, val_mask)
        val_score[genome] = -1e9 if raw is None else raw - 0.0001 * complexity(genome)
        val_paths.append(daily[val_mask])
    ranked = sorted(candidates, key=lambda genome: (-val_score[genome], complexity(genome), genome))
    champion = ranked[0]
    top = ranked[:3]
    ensemble_w = sum(materialize(genome)[0] for genome in top) / float(len(top))
    ensemble_w = cap_gross(np.clip(ensemble_w, -0.10, 0.10), 0.80)
    ensemble_daily = _daily(ensemble_w, market)
    trials = len(candidates) + 1
    pbo = None
    kept_paths = collapse_candidate_paths(val_paths)
    if kept_paths and kept_paths[0].size >= 16 and len(kept_paths) >= 2:
        matrix = np.column_stack(kept_paths)
        blocks = 8 if matrix.shape[0] >= 16 else 4
        pbo = pbo_cscv(matrix, blocks=blocks) if matrix.shape[0] >= blocks * 2 else None
    champ_w, champ_daily = materialize(champion)
    champ = _judge(champ_daily, champ_w, hold_mask, val_mask, trials, pbo)
    champ["complexity"] = complexity(champion)
    ensemble = _judge(ensemble_daily, ensemble_w, hold_mask, val_mask, trials, pbo)
    ensemble["complexity"] = int(round(float(np.mean([complexity(genome) for genome in top]))))
    funded = champ["funded"] or ensemble["funded"]
    return {
        "ran": True,
        "names": len(names),
        "trials": trials,
        "pbo": pbo,
        "champion": champ,
        "ensemble": ensemble,
        "funded": funded,
        "sleeve": "funded" if funded else "report-only",
    }

"""Round-9 island search. Rules are docs/GA_R9.md. No free parameters."""

from __future__ import annotations

import os
import sys

import numpy as np

from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.fade_holdout import newey_west_t
from nexttrade.evaluation.metrics import deflated_sharpe, pbo_cscv, sharpe
from nexttrade.features.indicators import rolling_std

EXPLICIT = (
    "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "GC=F", "CL=F", "TSLA", "NVDA",
    "AMD", "GLD", "USO", "SMH", "XLE", "SPY", "QQQ", "IWM", "XLK", "XLF", "TLT",
)
SKIP_LETTERS = set("DEFQVWYZ")
SKIP_NAMES = {"DIA", "EEM", "SLV", "HYG", "EURUSD=X", "GBPUSD=X", "USDJPY=X"}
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
FOLDS = (2017, 2018, 2019, 2020)
ISLANDS = 4
ISLAND_SIZE = 64
ELITE = 32
GENERATIONS = 20


def scale_names(symbols: list[str], classes: list[str]) -> list[int]:
    chosen = []
    seen = set()
    for i, (symbol, asset_class) in enumerate(zip(symbols, classes)):
        if symbol in seen or symbol in SKIP_NAMES:
            continue
        explicit = symbol in EXPLICIT
        letter_ok = asset_class == "equity" and symbol and symbol[0] not in SKIP_LETTERS and symbol[0].isalpha()
        if explicit or letter_ok:
            chosen.append(i)
            seen.add(symbol)
    return chosen


def complexity(genome: tuple) -> int:
    return int(genome[2] != "off") + int(genome[3] != "off") + int(genome[4] != "none") + int(genome[5] != "any") + int(genome[6] != "off")


def _hamming(left: tuple, right: tuple) -> int:
    return sum(a != b for a, b in zip(left, right))


def _nearest(genome: tuple, members: list[tuple]) -> int:
    if not members:
        return 99
    return min(_hamming(genome, other) for other in members)


def _draw(rng: np.random.Generator) -> tuple:
    return tuple(GENE_SETS[i][int(rng.integers(0, len(GENE_SETS[i])))] for i in range(7))


def _mutate(rng: np.random.Generator, genome: tuple) -> tuple:
    slot = int(rng.integers(0, 7))
    options = [value for value in GENE_SETS[slot] if value != genome[slot]]
    out = list(genome)
    out[slot] = options[int(rng.integers(0, len(options)))]
    return tuple(out)


def _niche(rng: np.random.Generator, genome: tuple, island: int) -> tuple:
    out = list(genome)
    if island == 0:
        out[0] = "momentum"
    elif island == 1:
        out[0] = "reversal"
    elif island == 2:
        links = [value for value in GENE_SETS[4] if value != "none"]
        out[4] = links[int(rng.integers(0, len(links)))]
    else:
        if rng.random() < 0.5:
            out[5] = ("monday", "tom")[int(rng.integers(0, 2))]
        else:
            out[6] = "fade_spike"
    return tuple(out)


def _diverse(rng: np.random.Generator, genome: tuple, members: list[tuple]) -> tuple:
    child = genome
    for _ in range(8):
        if _nearest(child, members) >= 2:
            return child
        child = _mutate(rng, child)
    return child


def _year_masks(dates: np.ndarray) -> dict[int, np.ndarray]:
    years = dates // 10000
    return {year: years == year for year in FOLDS}


def _prepare(market, names: list[int]) -> dict:
    close = market.close[:, names]
    volume = np.maximum(market.volume[:, names], 0.0)
    rets = np.zeros_like(close)
    rets[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    rets = np.where(np.abs(rets) >= 10.0, 0.0, rets)
    vol = rolling_std(rets, 21)
    t_len, n_assets = close.shape
    vol_med = np.full_like(vol, np.nan)
    for t in range(84, t_len):
        with np.errstate(invalid="ignore"):
            vol_med[t] = np.median(vol[t - 63 : t], axis=0)
    raw = {}
    for lookback in (5, 21, 63):
        block = np.zeros_like(close)
        block[lookback:] = close[lookback:] / np.maximum(close[:-lookback], 1e-12) - 1.0
        raw[lookback] = np.sign(block)
    regime = np.nanmean(np.where(np.isfinite(vol), vol, np.nan), axis=1)
    regime_med = np.full(t_len, np.nan)
    for t in range(252 + 21, t_len):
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
        moved = series[5:] / np.maximum(series[:-5], 1e-12) - 1.0
        sign[5:] = np.sign(moved)
        link_sign[key] = sign
    allow_monday = np.zeros(t_len, dtype=bool)
    allow_tom = np.zeros(t_len, dtype=bool)
    months = market.utc_date // 100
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
    allow_monday[:-1] = market.weekday[1:] == 0
    allow_tom[:-1] = (is_last | (order <= 3))[1:]
    spike = np.zeros((t_len, n_assets), dtype=bool)
    for t in range(60, t_len):
        cutoff = np.quantile(volume[t - 60 : t], 0.95, axis=0)
        spike[t] = (volume[t] >= cutoff) & (np.abs(rets[t]) > 0.02)
    tradable = np.ones((t_len, n_assets), dtype=bool)
    if market.tradable is not None:
        tradable = market.tradable[:, names] > 0
    one_way = np.array([cost_for(market.asset_classes[i]).one_way for i in names], dtype=float)
    return {
        "rets": rets,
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
        "one_way": one_way,
    }


def _position(genome: tuple, prep: dict) -> np.ndarray:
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
    if vol_filter == "low":
        position = np.where(prep["vol"] < prep["vol_med"], position, 0.0)
    elif vol_filter == "high":
        position = np.where(prep["vol"] > prep["vol_med"], position, 0.0)
    if regime == "calm":
        position = np.where(prep["regime"][:, None] < prep["regime_med"][:, None], position, 0.0)
    elif regime == "stress":
        position = np.where(prep["regime"][:, None] > prep["regime_med"][:, None], position, 0.0)
    if season == "monday":
        position = np.where(prep["allow_monday"][:, None], position, 0.0)
    elif season == "tom":
        position = np.where(prep["allow_tom"][:, None], position, 0.0)
    position = np.where(prep["tradable"] & np.isfinite(position), position, 0.0)
    weights = np.clip(position * 0.05, -0.10, 0.10)
    gross = np.abs(weights).sum(axis=1, keepdims=True)
    scale = np.ones_like(gross)
    np.divide(0.80, gross, out=scale, where=gross > 0.80)
    return weights * scale


def _pnl(weights: np.ndarray, prep: dict) -> np.ndarray:
    held = np.zeros_like(weights)
    held[1:] = weights[:-1]
    previous = np.zeros_like(held)
    previous[1:] = held[:-1]
    turnover = np.abs(held - previous)
    return (held * prep["rets"]).sum(axis=1) - (turnover * prep["one_way"]).sum(axis=1)


def _fold_score(daily: np.ndarray, masks: dict[int, np.ndarray], genome: tuple) -> float:
    means = []
    for year in FOLDS:
        sample = daily[masks[year]]
        if sample.size == 0:
            return -1e9
        means.append(float(sample.mean()))
    return float(np.mean(means)) - 0.0001 * complexity(genome)


def _mean_on(daily: np.ndarray, mask: np.ndarray) -> float | None:
    sample = daily[mask]
    if sample.size == 0:
        return None
    return float(sample.mean())


def _active(daily_weights_gross: np.ndarray, mask: np.ndarray) -> int:
    return int(np.count_nonzero(daily_weights_gross & mask))


def _gross_earn(weights_abs_sum: np.ndarray) -> np.ndarray:
    earned = np.zeros(weights_abs_sum.shape[0], dtype=bool)
    earned[1:] = weights_abs_sum[:-1] > 0
    return earned


def evaluate_ga_big(market) -> dict:
    if os.environ.get("NEXTTRADE_GA_BIG", "0") != "1":
        return {"ran": False, "reason": "NEXTTRADE_GA_BIG=0", "sleeve": "report-only"}
    names = scale_names(market.symbols, market.asset_classes)
    if len(names) < 8:
        return {"ran": True, "names": len(names), "trials": 0, "sleeve": "report-only", "reason": "too few names"}
    prep = _prepare(market, names)
    dates = market.utc_date
    folds = _year_masks(dates)
    val_mask = (dates // 10000) == 2023
    hold_mask = (dates // 10000) == 2025
    rng = np.random.default_rng(29)
    scored: dict[tuple, np.ndarray] = {}
    train_score: dict[tuple, float] = {}

    def evaluate(genome: tuple) -> None:
        if genome in scored:
            return
        daily = _pnl(_position(genome, prep), prep)
        scored[genome] = daily
        train_score[genome] = _fold_score(daily, folds, genome)

    islands: list[list[tuple]] = []
    for island in range(ISLANDS):
        members: list[tuple] = []
        while len(members) < ISLAND_SIZE:
            genome = _diverse(rng, _niche(rng, _draw(rng), island), members)
            members.append(genome)
            evaluate(genome)
        islands.append(members)
    for generation in range(1, GENERATIONS + 1):
        for index, members in enumerate(islands):
            members.sort(key=lambda genome: (-train_score[genome], complexity(genome), genome))
            elites = members[:ELITE]
            children = []
            while len(children) < 16:
                picks = [members[int(i)] for i in rng.integers(0, len(members), size=3)]
                left = min(picks, key=lambda genome: (-train_score[genome], complexity(genome), genome))
                picks = [members[int(i)] for i in rng.integers(0, len(members), size=3)]
                right = min(picks, key=lambda genome: (-train_score[genome], complexity(genome), genome))
                child = tuple(left[i] if rng.random() < 0.5 else right[i] for i in range(7))
                children.append(_diverse(rng, child, elites + children))
            for parent in elites[:16]:
                children.append(_diverse(rng, _mutate(rng, parent), elites + children))
            islands[index] = elites + children
            for genome in children:
                evaluate(genome)
        if generation % 5 == 0:
            bests = [min(members, key=lambda genome: (-train_score[genome], complexity(genome), genome)) for members in islands]
            for index, best in enumerate(bests):
                dest = islands[(index + 1) % ISLANDS]
                if best in dest:
                    continue
                worst = max(range(len(dest)), key=lambda slot: (-train_score[dest[slot]], complexity(dest[slot]), dest[slot]))
                dest[worst] = best
        sys.stderr.write(f"ga_big generation {generation} trials {len(scored)}\n")
    ranked = sorted(scored, key=lambda genome: (-_penalized_val(scored[genome], val_mask, genome), complexity(genome), genome))
    champion = ranked[0]
    top = ranked[:5]
    ensemble_weights = sum(_position(genome, prep) for genome in top) / float(len(top))
    ensemble_daily = _pnl(ensemble_weights, prep)
    trials = len(scored) + 1
    val_paths = [scored[genome][val_mask] for genome in scored]
    kept = _collapse(val_paths)
    pbo = None
    if len(kept) >= 2 and kept[0].size >= 16:
        matrix = np.column_stack(kept)
        blocks = 8 if matrix.shape[0] >= 16 else 4
        if matrix.shape[0] >= blocks * 2:
            pbo = pbo_cscv(matrix, blocks=blocks)
    champ_weights = _position(champion, prep)
    champ = _judge(scored[champion], champ_weights, hold_mask, val_mask, trials, pbo, complexity(champion))
    ens = _judge(ensemble_daily, ensemble_weights, hold_mask, val_mask, trials, pbo, int(round(float(np.mean([complexity(g) for g in top])))))
    funded = champ["funded"] or ens["funded"]
    return {
        "ran": True,
        "names": len(names),
        "trials": trials,
        "pbo": None if pbo is None else float(pbo),
        "champion": champ,
        "ensemble": ens,
        "funded": funded,
        "sleeve": "funded" if funded else "report-only",
    }


def _penalized_val(daily: np.ndarray, mask: np.ndarray, genome: tuple) -> float:
    raw = _mean_on(daily, mask)
    if raw is None:
        return -1e9
    return raw - 0.0001 * complexity(genome)


def _mean_on(daily: np.ndarray, mask: np.ndarray) -> float | None:
    sample = daily[mask]
    if sample.size == 0:
        return None
    return float(sample.mean())


def _collapse(paths: list[np.ndarray]) -> list[np.ndarray]:
    """Drop flat paths and bit-identical copies. Same rule as the desk, without an n-squared scan."""
    kept = []
    seen: set[bytes] = set()
    for path in paths:
        if float(np.std(path)) < 1e-12:
            continue
        key = np.ascontiguousarray(path).tobytes()
        if key in seen:
            continue
        seen.add(key)
        kept.append(path)
    return kept


def _judge(daily: np.ndarray, weights: np.ndarray, hold_mask: np.ndarray, val_mask: np.ndarray, trials: int, pbo: float | None, gene_complexity: int) -> dict:
    sample = daily[hold_mask]
    mean = float(sample.mean()) if sample.size else None
    t_stat = newey_west_t(sample, 5) if sample.size else None
    gross = np.abs(weights).sum(axis=1)
    earned = np.zeros(daily.shape[0], dtype=bool)
    earned[1:] = gross[:-1] > 0.0
    n_active = int(np.count_nonzero(earned & hold_mask))
    stat = bool(mean is not None and mean > 0.0 and n_active >= 60 and t_stat is not None and t_stat > 1.645)
    selection = daily[val_mask]
    dsr = float(deflated_sharpe(selection, trials)) if selection.size else 0.0
    pre = float(sharpe(selection)) if selection.size else 0.0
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
        "complexity": gene_complexity,
    }

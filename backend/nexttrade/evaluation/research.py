"""Walk-forward research book, with an untouched holdout and a hard capital gate.

The research curve is a costed simulation. It is not a capital allocation.
Capital is released only when deflated Sharpe, walk-forward Sharpe, PBO, and
the holdout all clear. The 2%/day path is not an input to sizing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nexttrade.anomalies import detect
from nexttrade.config import Settings
from nexttrade.data import Market
from nexttrade.evaluation.backtest import portfolio_returns, trade_count
from nexttrade.evaluation.costs import cost_for, liquidity_scaled_costs
from nexttrade.evaluation.metrics import (
    aggregate_bars,
    compounded_annual,
    days_at_least,
    deflated_sharpe,
    equity_from_returns,
    longest_stretch_below,
    max_drawdown,
    observations_for_tstat,
    pct_days_at_least,
    pbo_cscv,
    profit_factor,
    rolling_compound,
    sharpe,
    sortino,
    t_stat_from_sharpe,
    target_annual,
    win_rate,
)
from nexttrade.evolution import EvolutionStep, Genome, IdFactory, TrialLog, evolve, initialize
from nexttrade.ideation import ideate
from nexttrade.features.indicators import cap_gross
from nexttrade.risk import apply_daily_skim
from nexttrade.sentiment.scoring import build_sentiment, default_sources
from nexttrade.strategies import FAMILY_LABELS, SignalContext, compute_signal

# Conventional daily-bar bookmarks: t = 3 at Sharpe 2 and Sharpe 1, 252-day year.
DAYS_FOR_T3_AT_SHARPE_2 = observations_for_tstat(2.0, 3.0, 252.0)
DAYS_FOR_T3_AT_SHARPE_1 = observations_for_tstat(1.0, 3.0, 252.0)


@dataclass
class StrategyView:
    genome: Genome
    eligible: bool
    fitness: float
    oos_sharpe: float
    is_sharpe: float
    dsr: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    hit_rate: float
    n_days: int
    n_trades: int
    holdout_sharpe: float | None
    spark: list[float]
    allocation_research: float
    funded: bool
    reasons: list[str]
    holdout_mean: float | None = None
    holdout_days: int = 0
    holdout_daily: list[float] = field(default_factory=list)


@dataclass
class ResearchResult:
    market: Market
    initial: float
    holdout_start: int
    total_path: np.ndarray
    core_path: np.ndarray
    sleeve_path: np.ndarray
    core_weights: np.ndarray
    sleeve_weights: np.ndarray
    population: list[Genome]
    strategies: list[StrategyView]
    generations: list[dict]
    trials: TrialLog
    pbo: float | None
    anomalies: list[dict]
    sources: list[dict]
    event_study: list[dict]
    feed: list[dict]
    curve: list[dict]
    daily_returns: np.ndarray
    funded_count: int
    population_reasons: list[str]
    ideas: list[dict] = field(default_factory=list)


def global_limits(settings: Settings) -> dict:
    return {
        "max_position_pct": settings.max_position_pct,
        "max_gross_pct": settings.max_gross_pct,
        "stop_loss_pct": settings.stop_loss_pct,
    }


def _context(market: Market, score: np.ndarray, intensity: np.ndarray, end: int | None = None, hype: np.ndarray | None = None) -> SignalContext:
    stop = market.n if end is None else end
    return SignalContext(
        symbols=market.symbols,
        high=market.high[:stop],
        low=market.low[:stop],
        hour_utc=market.hour_utc[:stop],
        ny_hour=market.ny_hour[:stop],
        ny_date=market.ny_date[:stop],
        utc_date=market.utc_date[:stop],
        funding=market.funding[:stop],
        sentiment=score[:stop],
        intensity=intensity[:stop],
        forecast=None if market.forecast is None else market.forecast[:stop],
        hype=None if hype is None else hype[:stop],
    )


def _signal(genome: Genome, market: Market, sentiment_score, intensity, end: int, settings: Settings, hype: np.ndarray | None = None) -> np.ndarray:
    ctx = _context(market, sentiment_score, intensity, end, hype)
    signal = compute_signal(
        genome.strategy_type,
        genome.params,
        genome.sizing,
        genome.risk,
        market.close[:end],
        market.hour_utc[:end],
        market.asset_classes,
        ctx,
        global_limits(settings),
    )
    if market.tradable is not None:
        signal = signal * market.tradable[:end]
    return signal


def _metrics_from_signal(signal: np.ndarray, close: np.ndarray, costs: np.ndarray, settings: Settings, n_trials: int) -> dict:
    rets = portfolio_returns(signal, close, costs)
    daily = aggregate_bars(rets, settings.bars_per_day)
    if daily.size == 0:
        daily = np.zeros(1)
    split = int(daily.size * (1.0 - settings.oos_fraction))
    split = min(max(split, 1), daily.size)
    is_r = daily[:split]
    oos_r = daily[split:] if split < daily.size else daily
    oos_eq = equity_from_returns(oos_r, 1.0)
    trades = trade_count(signal)
    pf = profit_factor(oos_r)
    spark_src = equity_from_returns(daily[-30:], 1.0) if daily.size else np.ones(1)
    return {
        "daily": daily,
        "oos": oos_r,
        "is_sharpe": sharpe(is_r),
        "oos_sharpe": sharpe(oos_r),
        "dsr": deflated_sharpe(oos_r, max(n_trials, 1)),
        "max_drawdown": max_drawdown(oos_eq),
        "win_rate": win_rate(oos_r),
        "profit_factor": pf,
        "hit_rate": pct_days_at_least(oos_r, settings.target_daily_return),
        "n_days": int(daily.size),
        "n_oos": int(oos_r.size),
        "n_trades": trades,
        "spark": [float(x) for x in spark_src],
    }


def _fitness(row: dict, settings: Settings) -> tuple[float, bool]:
    eligible = (
        row["n_days"] >= settings.min_history_days
        and row["n_oos"] >= settings.min_oos_days
        and row["n_trades"] >= settings.min_trades
    )
    if not eligible:
        return -1.0, False
    import math

    overfit = max(0.0, row["is_sharpe"] - row["oos_sharpe"])
    pf = row["profit_factor"]
    pf_term = 3.0 if not np.isfinite(pf) else pf
    fitness = (
        math.tanh(row["oos_sharpe"] / 2.0)
        + 0.15 * math.tanh(pf_term - 1.0)
        - 0.45 * row["max_drawdown"]
        - 0.25 * math.tanh(overfit / 2.0)
    )
    return float(fitness), True


def _allocate(population: list[Genome], views: dict[str, tuple[float, bool]], settings: Settings) -> dict[str, float]:
    alloc = {g.id: 0.0 for g in population}
    for book, budget in (("core", settings.max_gross_pct), ("sleeve", 1.0)):
        members = [g for g in population if g.book == book]
        raw = []
        for genome in members:
            fitness, eligible = views[genome.id]
            raw.append(max(0.0, fitness) if eligible else 0.0)
        total = float(sum(raw))
        if total <= 0:
            continue
        fractions = [value / total for value in raw]
        fractions = [min(0.20, value) for value in fractions]
        scale = sum(fractions)
        if scale > budget:
            fractions = [value * budget / scale for value in fractions]
        for genome, weight in zip(members, fractions):
            alloc[genome.id] = float(weight)
    return alloc


def _cap_slice(weights: np.ndarray, start: int, end: int, limit: float) -> None:
    block = weights[start:end]
    if block.size == 0:
        return
    weights[start:end] = cap_gross(block, limit)


def _simulate(core_w, sleeve_w, close, costs, initial, skim, bars_per_day):
    core_r = portfolio_returns(core_w, close, costs)
    sleeve_r = portfolio_returns(sleeve_w, close, costs)
    core_eq = float(initial)
    sleeve_eq = 0.0
    total = np.empty(len(core_r))
    core_path = np.empty(len(core_r))
    sleeve_path = np.empty(len(core_r))
    day_start = core_eq
    for t in range(len(core_r)):
        core_eq *= 1.0 + float(core_r[t])
        sleeve_eq *= 1.0 + float(sleeve_r[t])
        if bars_per_day and (t + 1) % bars_per_day == 0:
            core_eq, sleeve_eq, _moved = apply_daily_skim(core_eq, sleeve_eq, day_start, skim)
            day_start = core_eq
        core_path[t] = core_eq
        sleeve_path[t] = sleeve_eq
        total[t] = core_eq + sleeve_eq
    return total, core_path, sleeve_path


def _stamp(hour_index: int) -> str:
    from datetime import datetime, timedelta, timezone

    moment = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(hours=int(hour_index))
    return moment.date().isoformat()


def _reasons(view_metrics: dict, holdout_sharpe: float | None, pbo: float | None, settings: Settings) -> list[str]:
    reasons = []
    if view_metrics["n_days"] < settings.min_history_days or view_metrics["n_trades"] < settings.min_trades:
        reasons.append("Sample is below the minimum. No capital while it incubates.")
    if view_metrics["n_oos"] < settings.min_oos_days:
        reasons.append("Walk-forward slice is too short.")
    if view_metrics["dsr"] < settings.dsr_min:
        reasons.append(f"Deflated Sharpe {view_metrics['dsr']:.2f} is below {settings.dsr_min:.2f}.")
    if view_metrics["oos_sharpe"] <= 0:
        reasons.append("Walk-forward Sharpe is not positive.")
    if holdout_sharpe is None:
        reasons.append("Untouched holdout could not be scored.")
    elif holdout_sharpe <= 0:
        reasons.append("Untouched holdout Sharpe is not positive.")
    if pbo is None:
        reasons.append("PBO/CSCV could not be estimated, so the gate stays shut.")
    elif pbo > settings.pbo_max:
        reasons.append(f"PBO {pbo:.2f} is above {settings.pbo_max:.2f}.")
    return reasons


def run_research(market: Market, settings: Settings) -> ResearchResult:
    base_costs = np.array([cost_for(name).one_way for name in market.asset_classes], dtype=float)
    if settings.mode == "real":
        costs = liquidity_scaled_costs(market.close, market.volume, market.asset_classes)
    else:
        costs = base_costs
    from nexttrade.sentiment.scoring import Source

    sources = default_sources()
    archive_sources = {"gdelt", "yahoo_rss", "coindesk", "gdelt_export", "edgar", "hn"}
    if any(event.source in archive_sources for event in market.events):
        sources = sources + [
            Source("gdelt", "GDELT", "news", hits=6, trials=10),
            Source("gdelt_export", "GDELT daily files", "news", hits=6, trials=10),
            Source("yahoo_rss", "Yahoo headlines", "news", hits=6, trials=10),
            Source("coindesk", "CoinDesk", "news", hits=6, trials=10),
            Source("edgar", "SEC EDGAR 8-K", "news", hits=6, trials=10),
            Source("hn", "Hacker News", "news", hits=6, trials=10),
        ]
    sentiment = build_sentiment(market.events, sources, market.close, lookback=3, horizon=1)
    multiplier, hits = detect(
        market.symbols,
        market.asset_classes,
        market.venues,
        market.close,
        market.high,
        market.low,
        market.volume,
        market.prints,
        market.imbalance,
        sentiment.hype,
        sentiment.intensity,
    )
    limits = global_limits(settings)
    rng = np.random.default_rng(settings.seed + 17)
    ids = IdFactory()
    trials = TrialLog()
    population = initialize(rng, settings.resolved_population(), ids, limits, market.n_assets, trials)
    seen: list[Genome] = list(population)
    bpd = settings.bars_per_day
    holdout_start = market.n - settings.holdout_days * bpd
    burn = settings.burn_days * bpd
    fold = max(settings.fold_days * bpd, bpd)
    if holdout_start <= burn:
        raise ValueError("history is shorter than burn-in plus holdout")
    core_w = np.zeros_like(market.close)
    sleeve_w = np.zeros_like(market.close)
    generations: list[dict] = []
    idea_rows: list[dict] = []
    generation = 0
    t = burn
    best_seen = -1e9
    stagnant = 0
    while t < holdout_start:
        scored = _score_population(population, market, sentiment, multiplier, costs, t, settings, trials.n_trials)
        alloc = _allocate(population, {g.id: (s["fitness"], s["eligible"]) for g, s in scored}, settings)
        t1 = min(holdout_start, t + fold)
        _write_weights(population, alloc, market, sentiment, multiplier, core_w, sleeve_w, t, t1, settings)
        best = max((s["fitness"] for _g, s in scored), default=-1.0)
        med = float(np.median([s["fitness"] for _g, s in scored])) if scored else -1.0
        generations.append(
            {
                "generation": generation,
                "best_fitness": float(best),
                "median_fitness": med,
                "n": len(population),
                "born": 0,
                "culled": 0,
            }
        )
        t = t1
        if t < holdout_start:
            fitness = {g.id: s["fitness"] for g, s in scored}
            if best <= best_seen + 1e-4:
                stagnant += 1
            else:
                stagnant = 0
                best_seen = best
            ideas = None
            families_now = {g.strategy_type for g in population}
            if stagnant >= settings.stagnation_generations or len(families_now) < 4:
                slots = max(4, len(population) // 3)
                ideas, words = ideate(
                    rng, generation + 1, ids, limits, market.n_assets, settings, trials, t, slots
                )
                generations[-1]["words"] = words
                generations[-1]["ideation"] = True
                stagnant = 0
                for idea in ideas:
                    idea_rows.append({"id": idea.id, "words": list(idea.words), "family": idea.strategy_type})
            step: EvolutionStep = evolve(
                rng, population, fitness, generation + 1, ids, limits, market.n_assets, trials, bar=t, ideas=ideas
            )
            population = step.population
            known = {genome.id for genome in seen}
            for genome in population:
                if genome.id not in known:
                    seen.append(genome)
                    known.add(genome.id)
            generations[-1]["born"] = len(step.born_ids)
            generations[-1]["culled"] = len(step.culled_ids)
            generation += 1
    # Freeze. Rescore on the full selection window, then trade the holdout once.
    final_rows = _score_population(
        population, market, sentiment, multiplier, costs, holdout_start, settings, trials.n_trials
    )
    final_map = {g.id: row for g, row in final_rows}
    alloc = _allocate(population, {g.id: (row["fitness"], row["eligible"]) for g, row in final_rows}, settings)
    if holdout_start < market.n:
        _write_weights(
            population, alloc, market, sentiment, multiplier, core_w, sleeve_w, holdout_start, market.n, settings
        )
    total, core_path, sleeve_path = _simulate(
        core_w, sleeve_w, market.close, costs, settings.initial_equity, settings.sleeve_profit_share, bpd
    )
    pbo = _pbo(seen, population, market, sentiment, multiplier, costs, holdout_start, settings)
    strategies: list[StrategyView] = []
    funded = 0
    population_reasons: list[str] = []
    if pbo is None:
        population_reasons.append("PBO/CSCV was not estimated. Capital stays off.")
    elif pbo > settings.pbo_max:
        population_reasons.append(f"Selection PBO is {pbo:.2f}, above the {settings.pbo_max:.2f} gate.")
    for genome, _ignored in final_rows:
        row = final_map[genome.id]
        holdout = _holdout_detail(genome, market, sentiment, multiplier, costs, holdout_start, settings)
        holdout_sharpe = None if holdout is None else holdout["sharpe"]
        reasons = _reasons(row, holdout_sharpe, pbo, settings)
        is_funded = len(reasons) == 0
        if is_funded:
            funded += 1
        strategies.append(
            StrategyView(
                genome=genome,
                eligible=row["eligible"],
                fitness=row["fitness"],
                oos_sharpe=row["oos_sharpe"],
                is_sharpe=row["is_sharpe"],
                dsr=row["dsr"],
                max_drawdown=row["max_drawdown"],
                win_rate=row["win_rate"],
                profit_factor=row["profit_factor"] if np.isfinite(row["profit_factor"]) else float("inf"),
                hit_rate=row["hit_rate"],
                n_days=row["n_days"],
                n_trades=row["n_trades"],
                holdout_sharpe=holdout_sharpe,
                spark=row["spark"],
                allocation_research=alloc.get(genome.id, 0.0),
                funded=is_funded,
                reasons=reasons,
                holdout_mean=None if holdout is None else holdout["mean"],
                holdout_days=0 if holdout is None else holdout["days"],
                holdout_daily=[] if holdout is None else holdout["daily"],
            )
        )
    curve, daily_returns = _curve(market, total, settings.initial_equity, holdout_start, settings.target_daily_return, bpd)
    anomalies = _anomaly_feed(hits, market)
    feed = _feed(market, sentiment)
    return ResearchResult(
        market=market,
        initial=settings.initial_equity,
        holdout_start=holdout_start,
        total_path=total,
        core_path=core_path,
        sleeve_path=sleeve_path,
        core_weights=core_w,
        sleeve_weights=sleeve_w,
        population=population,
        strategies=strategies,
        generations=generations,
        trials=trials,
        pbo=pbo,
        anomalies=anomalies,
        sources=[source.public() for source in sentiment.sources],
        event_study=sentiment.study,
        feed=feed,
        curve=curve,
        daily_returns=daily_returns,
        funded_count=funded,
        population_reasons=population_reasons,
        ideas=idea_rows,
    )


def _score_population(population, market, sentiment, multiplier, costs, end, settings, n_trials):
    rows = []
    for genome in population:
        signal = _signal(genome, market, sentiment.score, sentiment.intensity, end, settings, sentiment.hype)
        signal = signal * multiplier[:end]
        metrics = _metrics_from_signal(signal, market.close[:end], costs, settings, n_trials)
        fitness, eligible = _fitness(metrics, settings)
        metrics["fitness"] = fitness
        metrics["eligible"] = eligible
        rows.append((genome, metrics))
    return rows


def _write_weights(population, alloc, market, sentiment, multiplier, core_w, sleeve_w, start, end, settings):
    if start >= end:
        return
    for genome in population:
        weight = alloc.get(genome.id, 0.0)
        if weight <= 0:
            continue
        signal = _signal(genome, market, sentiment.score, sentiment.intensity, end, settings, sentiment.hype)
        block = signal[start:end] * multiplier[start:end] * weight
        if genome.book == "core":
            core_w[start:end] += block
        else:
            sleeve_w[start:end] += block
    _cap_slice(core_w, start, end, settings.max_gross_pct)
    _cap_slice(sleeve_w, start, end, 1.0)


def _holdout_detail(genome, market, sentiment, multiplier, costs, holdout_start, settings) -> dict | None:
    if holdout_start >= market.n - settings.bars_per_day:
        return None
    signal = _signal(genome, market, sentiment.score, sentiment.intensity, market.n, settings, sentiment.hype)
    signal = signal * multiplier
    rets = portfolio_returns(signal, market.close, costs)
    daily = aggregate_bars(rets[holdout_start:], settings.bars_per_day)
    if daily.size < 3:
        return None
    return {
        "sharpe": sharpe(daily),
        "mean": float(np.mean(daily)),
        "days": int(daily.size),
        "daily": [float(value) for value in daily],
    }


def _pbo(seen, population, market, sentiment, multiplier, costs, holdout_start, settings) -> float | None:
    chosen: list[Genome] = list(population)
    seen_ids = {g.id for g in chosen}
    for genome in reversed(seen):
        if len(chosen) >= 32:
            break
        if genome.id not in seen_ids:
            chosen.append(genome)
            seen_ids.add(genome.id)
    columns = []
    for genome in chosen:
        signal = _signal(genome, market, sentiment.score, sentiment.intensity, holdout_start, settings, sentiment.hype)
        signal = signal * multiplier[:holdout_start]
        daily = aggregate_bars(portfolio_returns(signal, market.close[:holdout_start], costs), settings.bars_per_day)
        columns.append(daily)
    from nexttrade.evaluation.metrics import collapse_candidate_paths

    columns = collapse_candidate_paths(columns)
    if len(columns) < 2:
        return None
    length = min(col.size for col in columns)
    blocks = settings.pbo_blocks if length >= settings.pbo_blocks * 2 else 4
    if length < blocks * 2:
        return None
    matrix = np.column_stack([col[:length] for col in columns])
    return pbo_cscv(matrix, blocks=blocks)


def _curve(market, total, initial, holdout_start, daily_target, bars_per_day):
    points = []
    weekdays = 0
    last_equity = float(initial)
    points.append(
        {
            "t": _stamp(market.hour_index[0]),
            "research": float(initial),
            "funded": float(initial),
            "stretch": float(initial),
            "holdout": False,
        }
    )
    returns = []
    for end in range(bars_per_day - 1, market.n, bars_per_day):
        if int(market.weekday[end]) < 5:
            weekdays += 1
        equity = float(total[end])
        if last_equity > 0:
            returns.append(equity / last_equity - 1.0)
        last_equity = equity
        points.append(
            {
                "t": _stamp(market.hour_index[end]),
                "research": equity,
                "funded": float(initial),
                "stretch": float(initial * ((1.0 + daily_target) ** weekdays)),
                "holdout": bool(end >= holdout_start),
            }
        )
    return points, np.array(returns, dtype=float)


def _anomaly_feed(hits, market: Market) -> list[dict]:
    rows = []
    for hit in hits[-40:]:
        rows.append(
            {
                "time": _stamp(market.hour_index[min(hit.index, market.n - 1)]) + "T" + f"{int(market.hour_utc[min(hit.index, market.n - 1)]):02d}:00:00Z",
                "symbol": hit.symbol,
                "kind": hit.kind,
                "action": hit.action,
                "detail": hit.detail,
            }
        )
    return rows


def _feed(market: Market, sentiment) -> list[dict]:
    cred = {source.id: source.public() for source in sentiment.sources}
    rows = []
    for event in market.events[-30:]:
        source = cred.get(event.source, {})
        weight = max(0.0, (source.get("credibility", 0.5) - 0.5) * 2.0)
        rows.append(
            {
                "time": _stamp(market.hour_index[min(event.t, market.n - 1)]),
                "source": event.source,
                "display": source.get("name", event.source),
                "credibility": source.get("credibility", 0.5),
                "text": event.text,
                "assets": [market.symbols[event.asset]],
                "direction": event.direction,
                "weight": weight,
                "demo": True,
                "hype": event.hype,
            }
        )
    return rows


def benchmark_block(daily_returns: np.ndarray, settings: Settings) -> dict:
    returns = np.asarray(daily_returns, dtype=float)
    sharpe_ann = sharpe(returns)
    required = observations_for_tstat(sharpe_ann, 3.0, 252.0) if sharpe_ann > 0 else None
    n_days = int(returns.size)
    t_stat = t_stat_from_sharpe(sharpe_ann, n_days, 252.0) if n_days else 0.0
    fraction = 0.0
    if required:
        fraction = min(1.0, n_days / required)
    verdict = "meets_observation_bar" if required and n_days >= required else "engineering_check"
    stretch_multiple = target_annual(settings.target_daily_return, 252)
    return {
        "target_daily": settings.target_daily_return,
        "trading_days": 252,
        "stretch_multiple": (1.0 + settings.target_daily_return) ** 252,
        "stretch_return": stretch_multiple,
        "calendar_multiple": (1.0 + settings.target_daily_return) ** 365,
        "touch_count": days_at_least(returns, settings.target_daily_return),
        "days": n_days,
        "touch_rate": pct_days_at_least(returns, settings.target_daily_return),
        "longest_below": longest_stretch_below(returns, settings.target_daily_return),
        "compounded_annual": compounded_annual(returns),
        "sharpe": sharpe_ann,
        "sortino": sortino(returns),
        "max_drawdown": max_drawdown(equity_from_returns(returns, settings.initial_equity)) if n_days else 0.0,
        "profit_factor": profit_factor(returns),
        "win_rate": win_rate(returns),
        "rolling_30": rolling_compound(returns, 30),
        "rolling_60": rolling_compound(returns, 60),
        "rolling_90": rolling_compound(returns, 90),
        "confidence": {
            "n_days": n_days,
            "sharpe": sharpe_ann,
            "t_stat": t_stat,
            "days_for_t3_sharpe_2": DAYS_FOR_T3_AT_SHARPE_2,
            "days_for_t3_sharpe_1": DAYS_FOR_T3_AT_SHARPE_1,
            "days_for_t3_at_observed_sharpe": required,
            "fraction_of_bar": fraction,
            "verdict": verdict,
            "note": (
                "A t-statistic of 3 needs about 568 daily observations at a Sharpe of 2 "
                "and about 2,269 at a Sharpe of 1. A few weeks of paper trading is an "
                "engineering check, not proof of an edge."
            ),
        },
    }

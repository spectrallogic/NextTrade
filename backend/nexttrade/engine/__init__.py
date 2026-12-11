"""Desk: research result plus a paper book that does not get capital until the gates open."""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from nexttrade.broker import BookPair
from nexttrade.config import Settings, load_settings
from nexttrade.data.synthetic import DEMO_END, SyntheticTape
from nexttrade.evaluation.costs import cost_for
from nexttrade.evaluation.research import ResearchResult, benchmark_block, global_limits, run_research
from nexttrade.evolution import evolve
from nexttrade.monitor import ResourceMonitor
from nexttrade.risk import RiskManager
from nexttrade.sentiment import TwitterAdapter

UTC = timezone.utc


def _finite(value):
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_finite(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


class Desk:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.lock = threading.Lock()
        self.monitor = ResourceMonitor()
        self.twitter = TwitterAdapter(
            bearer_token="" if self.settings.mode == "demo" else self.settings.twitter_bearer_token,
            daily_reads=self.settings.twitter_daily_reads,
            per_minute=self.settings.twitter_per_minute,
            max_results=self.settings.twitter_max_results,
        )
        self.warnings: list[str] = [
            "Demo prices, posts, and fills are simulated. This is not a track record.",
            "The 2%/day line is a stretch, not a success criterion and not an input to sizing.",
            "Live trading, deposits, and withdrawals are hard-disabled.",
        ]
        self.risk = RiskManager(
            daily_loss_limit=self.settings.daily_loss_limit,
            sleeve_loss_limit=self.settings.sleeve_loss_limit,
            stop_loss_pct=self.settings.stop_loss_pct,
        )
        self.funded = BookPair.start(self.settings.initial_equity, self.settings.sleeve_profit_share)
        self.result: ResearchResult | None = None
        self.tape: SyntheticTape | None = None
        self.cursor = 0
        self.live_ticks = 0
        self.boot_ms = 0.0
        self._evolved_live = 0

    def bootstrap(self) -> None:
        started = time.perf_counter()
        settings = self.settings
        if settings.mode == "real":
            self._bootstrap_real(started)
            return
        history = settings.resolved_history_days() * settings.bars_per_day
        extra = 36
        if settings.mode == "paper":
            self.warnings = [
                "Paper mode still simulates fills. Use NEXTTRADE_MODE=real for the cached market panel.",
                "The 2%/day line is a stretch, not a success criterion and not an input to sizing.",
                "Live trading, deposits, and withdrawals are hard-disabled.",
            ]
        self.tape = SyntheticTape(history + extra, seed=settings.seed, end=DEMO_END)
        research_market = self.tape.market.prefix(history)
        self.result = run_research(research_market, settings)
        self.cursor = history
        self.monitor.bars = history
        self.boot_ms = (time.perf_counter() - started) * 1000.0
        self._sync_funded_targets()

    def _bootstrap_real(self, started: float) -> None:
        from nexttrade.config import apply_real_window
        from nexttrade.data.history import fetch_intraday_subset, load_real_market

        from nexttrade.data.news import attach_news

        market, meta = load_real_market()
        meta["news"] = attach_news(market)
        from nexttrade.evaluation.fade_holdout import evaluate_fade_holdout

        meta["fade_holdout"] = evaluate_fade_holdout(market)
        from nexttrade.evaluation.fresh_ideas import evaluate_fresh_ideas

        meta["fresh_ideas"] = evaluate_fresh_ideas(market)
        from nexttrade.evaluation.ga_search import evaluate_ga

        meta["ga_search"] = evaluate_ga(market)
        from nexttrade.evaluation.ga_scale import evaluate_ga_big

        meta["ga_big"] = evaluate_ga_big(market)
        from nexttrade.crowd.eval import evaluate_crowd

        meta["crowd"] = evaluate_crowd(market)
        from nexttrade.shortvol.eval import evaluate_shortvol

        meta["shortvol"] = evaluate_shortvol(market)
        self.settings = apply_real_window(self.settings, market.n)
        self.meta = meta
        self.warnings = [
            "Real daily prices. Fills are still paper. This is not a track record.",
            meta.get("survivorship", ""),
            meta.get("crypto_venue_note", ""),
            "The 2%/day line is a stretch, not an input to sizing. Live trading is hard-disabled.",
            "Social, opening-range, and 8:30am families have little to trade on daily bars.",
            "Evolved parameters and this run's numbers stay in data/private, which is gitignored.",
        ]
        self.tape = None
        baseline = run_research(market, self.settings)
        meta["baseline_book"] = _book_headlines(baseline, self.settings)
        meta["model_comparison"] = _attach_models(market, self.settings, baseline.trials.n_trials)
        meta["model_comparison"]["baseline_book"] = meta["baseline_book"]
        self.result = run_research(market, self.settings)
        self.cursor = market.n
        self.monitor.bars = market.n
        try:
            meta["intraday_symbols"] = fetch_intraday_subset(meta.get("paper_subset") or [])
        except Exception:
            meta["intraday_symbols"] = 0
        self.boot_ms = (time.perf_counter() - started) * 1000.0
        self._sync_funded_targets()
        self.intraday = _run_intraday_crypto(self.settings)
        if self.intraday:
            self.meta["intraday_crypto"] = _intraday_public(self.intraday)
        equity_book = _run_intraday_equity(self.settings)
        if equity_book:
            self.meta["intraday_equity"] = _intraday_public(equity_book)
        crypto_15 = _run_intraday_15m(self.settings)
        if crypto_15:
            self.meta["intraday_crypto_15m"] = _intraday_public(crypto_15)
        self._write_private()

    def _panel(self):
        if self.tape is not None:
            return self.tape.market
        assert self.result is not None
        return self.result.market

    def _prices(self) -> dict[str, float]:
        market = self._panel()
        bar = min(self.cursor, market.n) - 1
        close = market.close[bar]
        return {symbol: float(close[i]) for i, symbol in enumerate(market.symbols)}

    def _write_private(self) -> None:
        """Persist the run outside git. Never call this with a path inside the repo tree that is tracked."""
        import json
        from pathlib import Path

        assert self.result is not None
        folder = Path("data/private")
        folder.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        lockdown = snap.get("lockdown") or {}
        report = {
            "lockdown_triggered": bool(lockdown.get("triggered")),
            "lockdown_headline": lockdown.get("headline"),
            "milestones": snap.get("milestones"),
            "attribution": snap.get("attribution"),
            "universe": getattr(self, "meta", {}),
            "trials": self.result.trials.n_trials,
            "note": "Gitignored. Do not commit this file, the genomes, or the snapshot.",
        }
        # On a public CI runner, do not leave parameters or return paths behind.
        if os_github_actions() and lockdown.get("triggered"):
            report = {
                "lockdown_triggered": True,
                "withheld": True,
                "note": "Details withheld. Re-run on a private machine. Do not publish this alpha.",
            }
            (folder / "LOCKDOWN").write_text("withheld\n", encoding="utf-8")
        elif os_github_actions():
            (folder / "status.json").write_text(
                json.dumps(
                    {
                        "lockdown_triggered": bool(lockdown.get("triggered")),
                        "symbols": (getattr(self, "meta", {}) or {}).get("symbols"),
                        "withheld": True,
                        "note": "Public runner. Parameters and paths are not stored.",
                    }
                ),
                encoding="utf-8",
            )
        else:
            (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (folder / "snapshot.json").write_text(json.dumps(snap), encoding="utf-8")
            if not os_github_actions():
                genomes = [
                    {
                        "id": view.genome.id,
                        "family": view.genome.strategy_type,
                        "words": list(view.genome.words),
                        "params": view.genome.params,
                        "sizing": view.genome.sizing,
                        "risk": view.genome.risk,
                        "funded": view.funded,
                    }
                    for view in self.result.strategies
                ]
                (folder / "genomes.json").write_text(json.dumps(genomes), encoding="utf-8")

    def _sync_funded_targets(self) -> None:
        """Funded book stays in cash unless a strategy cleared every gate."""
        assert self.result is not None
        if self.result.funded_count <= 0:
            return
        prices = self._prices()
        costs = {symbol: cost_for(asset_class) for symbol, asset_class in zip(self.result.market.symbols, self.result.market.asset_classes)}
        core_targets: dict[str, float] = {}
        sleeve_targets: dict[str, float] = {}
        equity_core = self.funded.core.equity(prices)
        equity_sleeve = self.funded.sleeve.equity(prices)
        for view in self.result.strategies:
            if not view.funded:
                continue
            # Research allocation is a weight on that book. Funded uses the same
            # shape only after the gate, and still passes through the sizer caps.
            row = self.result.core_weights[-1] if view.genome.book == "core" else self.result.sleeve_weights[-1]
            book_equity = equity_core if view.genome.book == "core" else equity_sleeve
            targets = core_targets if view.genome.book == "core" else sleeve_targets
            for i, symbol in enumerate(self.result.market.symbols):
                targets[symbol] = targets.get(symbol, 0.0) + float(row[i]) * book_equity
        if self.risk.allow_core():
            realized = self.funded.core.rebalance(core_targets, prices, costs, reason="gated_allocation")
            self.funded.note_realized(realized)
        if self.risk.allow_sleeve() and equity_sleeve > 1:
            self.funded.sleeve.rebalance(sleeve_targets, prices, costs, reason="gated_allocation")

    def step(self) -> None:
        # The real-data desk is recomputed by the scheduler. It does not invent bars.
        if self.tape is None or self.result is None or self.settings.mode == "real":
            return
        if self.cursor >= self.tape.market.n:
            return
        full = self.tape.market
        prev = full.close[self.cursor - 1]
        price = full.close[self.cursor]
        asset_ret = price / np.maximum(prev, 1e-12) - 1.0
        core_w = self.result.core_weights[-1]
        sleeve_w = self.result.sleeve_weights[-1]
        costs = np.array([cost_for(name).one_way for name in full.asset_classes])
        core_ret = float(np.sum(core_w * asset_ret) - np.sum(np.abs(core_w) * 0.0))
        # Frozen weights: no extra turnover cost on a carry-forward bar.
        sleeve_ret = float(np.sum(sleeve_w * asset_ret))
        del costs
        last_total = float(self.result.total_path[-1])
        last_core = float(self.result.core_path[-1])
        last_sleeve = float(self.result.sleeve_path[-1])
        new_core = last_core * (1.0 + core_ret)
        new_sleeve = last_sleeve * (1.0 + sleeve_ret)
        self.result.total_path = np.append(self.result.total_path, new_core + new_sleeve)
        self.result.core_path = np.append(self.result.core_path, new_core)
        self.result.sleeve_path = np.append(self.result.sleeve_path, new_sleeve)
        self.cursor += 1
        self.live_ticks += 1
        self.monitor.bars += 1
        point = self.result.curve[-1]
        stamp = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(hours=int(full.hour_index[self.cursor - 1]))
        day = stamp.date().isoformat()
        weekdays = 0
        # Stretch keeps compounding only on NY weekdays, matching the 252-day definition.
        if int(full.weekday[self.cursor - 1]) < 5 and (len(self.result.curve) == 1 or self.result.curve[-1]["t"] != day):
            prior = [p for p in self.result.curve if p["t"] != day]
            # weekday count is already baked into the historical stretch; add one when the date rolls onto a weekday
            weekdays = 1 if prior and prior[-1]["t"] != day else 0
        stretch = point["stretch"]
        if weekdays:
            stretch = float(stretch * (1.0 + self.settings.target_daily_return))
        updated = {
            "t": day,
            "research": float(new_core + new_sleeve),
            "funded": float(self.funded.core.equity(self._prices()) + self.funded.sleeve.equity(self._prices())),
            "stretch": stretch,
            "holdout": False,
            "live": True,
        }
        if point["t"] == day and point.get("live"):
            self.result.curve[-1] = updated
        elif point["t"] == day and not point.get("live"):
            updated["stretch"] = point["stretch"]
            updated["live"] = True
            self.result.curve[-1] = updated
        else:
            self.result.curve.append(updated)
        if self.live_ticks % max(self.settings.demo_evolve_every_bars, 1) == 0:
            self._evolve_display_only()
        self._mark_risk()

    def _evolve_display_only(self) -> None:
        """New trials are logged. They do not receive capital and do not touch the holdout decision."""
        assert self.result is not None
        from nexttrade.evolution import IdFactory

        rng = np.random.default_rng(self.settings.seed + 1000 + self.live_ticks)
        ids = IdFactory()
        # Continue ids past the births already recorded so labels don't collide.
        ids._n = self.result.trials.n_trials
        fitness = {view.genome.id: view.fitness for view in self.result.strategies}
        step = evolve(
            rng,
            self.result.population,
            fitness,
            generation=len(self.result.generations),
            ids=ids,
            global_limits=global_limits(self.settings),
            n_assets=self.result.market.n_assets,
            log=self.result.trials,
            bar=self.cursor,
        )
        self.result.population = step.population
        self.result.generations.append(
            {
                "generation": step.generation,
                "best_fitness": max(fitness.values(), default=-1),
                "median_fitness": float(np.median(list(fitness.values()))) if fitness else -1,
                "n": len(step.population),
                "born": len(step.born_ids),
                "culled": len(step.culled_ids),
                "live": True,
            }
        )
        self._evolved_live += 1
        self.warnings_live = (
            "Live births are new trials. Funding stays frozen: the holdout was already used."
        )

    def _mark_risk(self) -> None:
        prices = self._prices()
        assert self.tape is not None
        stamp = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(hours=int(self.tape.market.hour_index[self.cursor - 1]))
        day = stamp.date().isoformat()
        self.risk.on_new_day(day, self.funded.core.equity(prices), self.funded.sleeve.equity(prices))
        if self.risk.trip_core(self.funded.core.equity(prices)):
            costs = {s: cost_for(c) for s, c in zip(self.tape.market.symbols, self.tape.market.asset_classes)}
            self.funded.core.halted = True
            self.funded.core.flatten(prices, costs, reason="daily_loss_kill")
        if self.risk.trip_sleeve(self.funded.sleeve.equity(prices)):
            costs = {s: cost_for(c) for s, c in zip(self.tape.market.symbols, self.tape.market.asset_classes)}
            self.funded.sleeve.halted = True
            self.funded.sleeve.flatten(prices, costs, reason="sleeve_halt")

    def manual_kill(self) -> None:
        self.risk.halt_manual()
        prices = self._prices()
        panel = self._panel()
        costs = {s: cost_for(c) for s, c in zip(panel.symbols, panel.asset_classes)}
        self.funded.core.halted = True
        self.funded.sleeve.halted = True
        self.funded.core.flatten(prices, costs, reason="manual_kill")
        self.funded.sleeve.flatten(prices, costs, reason="manual_kill")

    def manual_resume(self) -> None:
        self.risk.resume_manual()
        self.funded.core.halted = self.risk.core_killed
        self.funded.sleeve.halted = self.risk.sleeve_halted

    def set_power(self, level: str) -> None:
        self.settings.power_level = level

    def snapshot(self) -> dict:
        if self.result is None:
            return {"ready": False}
        result = self.result
        bench = benchmark_block(result.daily_returns, self.settings)
        prices = self._prices()
        funded_core = self.funded.core.equity(prices)
        funded_sleeve = self.funded.sleeve.equity(prices)
        research_total = float(result.total_path[-1])
        research_core = float(result.core_path[-1])
        research_sleeve = float(result.sleeve_path[-1])
        strategies = []
        for view in result.strategies:
            genome = view.genome
            pf = view.profit_factor
            strategies.append(
                {
                    "id": genome.id,
                    "type": genome.strategy_type,
                    "label": _family(genome.strategy_type),
                    "book": genome.book,
                    "generation": genome.generation,
                    "parents": list(genome.parent_ids),
                    "params": genome.params,
                    "sizing": genome.sizing,
                    "risk": genome.risk,
                    "eligible": view.eligible,
                    "fitness": view.fitness,
                    "allocation_research": view.allocation_research,
                    "allocation_funded": view.allocation_research if view.funded else 0.0,
                    "oos_sharpe": view.oos_sharpe,
                    "is_sharpe": view.is_sharpe,
                    "deflated_sharpe": view.dsr,
                    "max_drawdown": view.max_drawdown,
                    "win_rate": view.win_rate,
                    "profit_factor": None if not math.isfinite(pf) else pf,
                    "stretch_touch_rate": view.hit_rate,
                    "n_days": view.n_days,
                    "n_trades": view.n_trades,
                    "holdout_sharpe": view.holdout_sharpe,
                    "funded": view.funded,
                    "reasons": view.reasons,
                    "spark": view.spark,
                    "words": list(genome.words),
                    "holdout_mean": view.holdout_mean,
                    "holdout_days": view.holdout_days,
                }
            )
        power = self.settings.power()
        payload = {
            "ready": True,
            "mode": self.settings.mode,
            "live_trading": "hard_disabled",
            "demo_time": (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(hours=int(self._panel().hour_index[self.cursor - 1]))).isoformat(),
            "wall_time": datetime.now(UTC).isoformat(),
            "warnings": self.warnings,
            "power": {
                "level": power,
                "mode": self.settings.power_level,
                "population": self.settings.resolved_population(),
                "poll_seconds": self.settings.demo_poll_s if self.settings.mode == "demo" else 30,
            },
            "benchmark": {**bench, "daily_returns": result.daily_returns.tolist()},
            "gates": {
                "pbo": result.pbo,
                "pbo_max": self.settings.pbo_max,
                "dsr_min": self.settings.dsr_min,
                "n_trials": result.trials.n_trials,
                "holdout_days": self.settings.holdout_days,
                "funded_count": result.funded_count,
                "population_reasons": result.population_reasons,
                "frozen": True,
                "note": "Funding is decided once, after the untouched holdout. New live trials do not reopen it.",
            },
            "equity": {
                "research_total": research_total,
                "funded_total": funded_core + funded_sleeve,
                "research_core": research_core,
                "research_sleeve": research_sleeve,
                "funded_core": funded_core,
                "funded_sleeve": funded_sleeve,
                "funded_cash": self.funded.core.cash + self.funded.sleeve.cash,
                "initial": self.settings.initial_equity,
                "research_return": research_total / self.settings.initial_equity - 1.0,
                "curve": result.curve,
            },
            "strategies": strategies,
            "generations": result.generations,
            "anomalies": result.anomalies[-12:],
            "sentiment": list(reversed(result.feed[-18:])),
            "event_study": result.event_study,
            "sources": result.sources,
            "positions_research": _positions(result, prices, research_core, research_sleeve),
            "positions_funded": _funded_positions(self.funded, prices),
            "trades": _research_trades(result) + _funded_trades(self.funded),
            "risk": {
                "kill_switch": self.risk.core_killed or self.risk.manual_halt,
                "kill_reason": self.risk.kill_reason,
                "manual_halt": self.risk.manual_halt,
                "daily_loss_limit": self.settings.daily_loss_limit,
                "daily_loss_used": max(0.0, -self.risk.core_day_return(funded_core)),
                "gross_limit": self.settings.max_gross_pct,
                "max_position": self.settings.max_position_pct,
                "stop_loss": self.settings.stop_loss_pct,
                "sleeve_share": self.settings.sleeve_profit_share,
                "sleeve_equity": funded_sleeve,
                "skimmed_total": self.funded.skimmed_total,
                "leverage_cap": 1.0,
                "events": list(self.risk.events),
                "note": "Gross exposure stays at or under 1x. Genes cannot loosen the global stop, name cap, or gross cap. No martingale.",
            },
            "resources": self.monitor.snapshot(
                self.settings.llm_enabled,
                self.settings.llm_daily_budget_usd,
                self.settings.twitter_daily_reads,
            ),
            "correlation": _correlation(result.market),
            "markets": _markets(self._panel(), self.cursor - 1, limit=12 if self.settings.mode == "real" else None),
            "milestones": _milestones(self),
            "lockdown": _lockdown(self),
            "attribution": _attribution(self),
            "ideas": result.ideas,
            "universe": getattr(self, "meta", None),
            "model_comparison": (getattr(self, "meta", None) or {}).get("model_comparison"),
            "trials_total": result.trials.n_trials,
            "generation": result.generations[-1]["generation"] if result.generations else 0,
            "boot_ms": self.boot_ms,
            "venues": sorted(set(result.market.venues)),
        }
        payload["resources"]["twitter_reads"] = self.twitter.budget.used_today
        return _finite(payload)


def _book_headlines(result, settings) -> dict:
    from nexttrade.evaluation.attribution import paper_subset_daily
    from nexttrade.evaluation.milestones import evaluate_milestones

    sample = paper_subset_daily(result, settings)
    board = evaluate_milestones(sample, result.trials.n_trials, settings.lockdown_min_days)
    return {
        "research_return": float(result.total_path[-1] / settings.initial_equity - 1.0),
        "oos_mean_daily": board["mean_daily"],
        "oos_days": board["days"],
        "max_drawdown": board["max_drawdown"],
        "deflated_sharpe": board["deflated_sharpe"],
        "highest_checkpoint": board["highest_hit"],
        "funded_count": int(result.funded_count),
        "trials": int(result.trials.n_trials),
    }


def _attach_models(market, settings, n_trials: int) -> dict:
    import os

    comparison = {"news_embeddings": {"enabled": False, "model": "sentence-transformers/all-MiniLM-L6-v2", "license": "Apache-2.0"}}
    if os.environ.get("NEXTTRADE_MODELS", "1") == "0":
        comparison["skipped"] = True
        return comparison
    from nexttrade.model import pretrained_forecast, probe_news_encoder, score_signal_forecast, scratch_forecast

    try:
        scratch = scratch_forecast(market.close, market.symbols, settings.seed, settings.fold_days, settings.burn_days)
    except Exception as exc:
        comparison["scratch_signal"] = {"available": False, "reason": type(exc).__name__}
        scratch = None
    try:
        pretrained, note = pretrained_forecast(market.close, market.symbols, settings.fold_days, settings.burn_days)
    except Exception as exc:
        pretrained, note = None, type(exc).__name__
    if scratch is not None:
        comparison["scratch_signal"] = score_signal_forecast(
            market.close, scratch, market.tradable, market.volume, market.asset_classes, settings, n_trials
        )
        comparison["scratch_signal"]["encoder"] = "pytorch-tiny-transformer"
    if pretrained is None:
        comparison["pretrained_signal"] = {"available": False, "reason": note}
        market.forecast = scratch if scratch is not None else None
        comparison["model_used"] = "scratch-transformer" if scratch is not None else "none"
    else:
        comparison["pretrained_signal"] = score_signal_forecast(
            market.close, pretrained, market.tradable, market.volume, market.asset_classes, settings, n_trials
        )
        comparison["pretrained_signal"]["encoder"] = "amazon/chronos-bolt-tiny"
        comparison["pretrained_signal"]["license"] = "Apache-2.0"
        market.forecast = pretrained
        comparison["model_used"] = "chronos-bolt-tiny"
    comparison["news_embeddings"] = probe_news_encoder()
    return comparison


def os_github_actions() -> bool:
    import os

    return os.environ.get("GITHUB_ACTIONS") == "true"


def _intraday_public(book: dict) -> dict:
    keys = ("days", "mean_daily", "max_drawdown", "deflated_sharpe", "funded_count", "highest_hit", "symbols", "bars", "note")
    return {key: book[key] for key in keys if key in book}


def _run_separate_book(settings, market, bars_per_day: int, note: str, paper_only: bool = True):
    """A second paper book. Same DSR and PBO gates. Not mixed into the daily milestone."""
    from dataclasses import replace

    from nexttrade.data.news import attach_news
    from nexttrade.evaluation.attribution import paper_subset_daily
    from nexttrade.evaluation.milestones import evaluate_milestones

    if market is None:
        return {"note": note, "funded_count": 0}
    attach_news(market)
    days = max(1, market.n // max(int(bars_per_day), 1))
    holdout = 30
    burn = 40
    if burn + holdout >= days - 5:
        return {
            "days": days,
            "symbols": int(market.n_assets),
            "bars": int(market.n),
            "note": note + " Sample is shorter than the walk-forward window.",
            "funded_count": 0,
        }
    tuned = replace(
        settings,
        mode="real",
        bars_per_day=int(bars_per_day),
        history_days=days,
        holdout_days=holdout,
        burn_days=burn,
        fold_days=max(5, days // 12),
        min_history_days=30,
        min_oos_days=12,
        min_trades=5,
        population=8,
    )
    result = run_research(market, tuned)
    if paper_only:
        sample = paper_subset_daily(result, tuned)
    else:
        import numpy as np

        sample = np.asarray(result.daily_returns[tuned.burn_days :], dtype=float)
    board = evaluate_milestones(sample, result.trials.n_trials, settings.lockdown_min_days)
    return {
        "days": int(board["days"]),
        "mean_daily": board["mean_daily"],
        "max_drawdown": board["max_drawdown"],
        "deflated_sharpe": board["deflated_sharpe"],
        "funded_count": int(result.funded_count),
        "highest_hit": board["highest_hit"],
        "symbols": int(market.n_assets),
        "bars": int(market.n),
        "note": note,
    }


def _run_intraday_crypto(settings):
    from nexttrade.data.history import intraday_crypto_market

    return _run_separate_book(
        settings,
        intraday_crypto_market(),
        24,
        "Hourly Coinbase panel. Same deflated-Sharpe and PBO gates. Not mixed into the daily milestone.",
    )


def _run_intraday_equity(settings):
    from nexttrade.data.history import intraday_equity_market

    market = intraday_equity_market()
    bars = 7
    if market is not None and market.n:
        import numpy as np

        _, counts = np.unique(market.utc_date, return_counts=True)
        bars = max(1, int(np.median(counts))) if counts.size else 7
    return _run_separate_book(
        settings,
        market,
        bars,
        "Hourly Yahoo bars for focus equities and ETFs, about two years. Same gates. Not mixed into the daily milestone.",
        paper_only=False,
    )


def _run_intraday_15m(settings):
    from nexttrade.data.history import intraday_crypto_15m

    return _run_separate_book(
        settings,
        intraday_crypto_15m(),
        96,
        "15-minute Coinbase bars. Same gates. Not mixed into the daily milestone.",
        paper_only=False,
    )


def _milestones(desk: Desk) -> dict:
    from nexttrade.evaluation.attribution import paper_subset_daily
    from nexttrade.evaluation.milestones import evaluate_milestones

    assert desk.result is not None
    sample = paper_subset_daily(desk.result, desk.settings)
    return evaluate_milestones(sample, desk.result.trials.n_trials, desk.settings.lockdown_min_days)


def _lockdown(desk: Desk) -> dict:
    import numpy as np

    from nexttrade.evaluation.lockdown import book_lockdown, strategy_lockdown

    assert desk.result is not None
    rows = []
    for view in desk.result.strategies:
        report = strategy_lockdown(
            passed_capital_gates=view.funded,
            holdout_daily=np.asarray(view.holdout_daily, dtype=float),
            live_daily=None,
            n_trials=desk.result.trials.n_trials,
            dsr_min=desk.settings.dsr_min,
            min_daily=desk.settings.lockdown_daily_return,
            min_days=desk.settings.lockdown_min_days,
        )
        report["id"] = view.genome.id
        report["words"] = list(view.genome.words)
        report["family"] = view.genome.strategy_type
        if os_github_actions():
            report["mean_daily"] = None
            report["deflated_sharpe"] = None
            report["words"] = []
            report["withheld"] = True
        rows.append(report)
    summary = book_lockdown(rows)
    if os_github_actions() and summary["triggered"]:
        summary["strategies"] = [{"id": "withheld", "triggered": True}]
    return summary


def _attribution(desk: Desk) -> dict:
    from nexttrade.evaluation.attribution import attribute

    assert desk.result is not None
    payload = attribute(desk.result)
    if os_github_actions() and _lockdown(desk).get("triggered"):
        return {"withheld": True}
    return payload


def _family(name: str) -> str:
    from nexttrade.strategies import FAMILY_LABELS

    return FAMILY_LABELS.get(name, name)


def _positions(result: ResearchResult, prices: dict[str, float], core_equity: float, sleeve_equity: float) -> list[dict]:
    rows = []
    for book, weights, equity in (
        ("core", result.core_weights[-1], core_equity),
        ("sleeve", result.sleeve_weights[-1], sleeve_equity),
    ):
        for i, symbol in enumerate(result.market.symbols):
            weight = float(weights[i])
            if abs(weight) < 0.004 or equity <= 0:
                continue
            price = prices.get(symbol, float(result.market.close[-1, i]))
            notional = weight * equity
            rows.append(
                {
                    "symbol": symbol,
                    "book": book,
                    "weight": weight,
                    "notional": notional,
                    "price": price,
                    "qty": notional / price if price else 0.0,
                    "source": "research",
                }
            )
    rows.sort(key=lambda row: abs(row["notional"]), reverse=True)
    return rows


def _funded_positions(books: BookPair, prices: dict[str, float]) -> list[dict]:
    rows = []
    for broker in (books.core, books.sleeve):
        for symbol, pos in broker.positions.items():
            price = prices.get(symbol, pos.avg_price)
            notional = pos.qty * price
            rows.append(
                {
                    "symbol": symbol,
                    "book": broker.book,
                    "qty": pos.qty,
                    "avg_price": pos.avg_price,
                    "price": price,
                    "notional": notional,
                    "upl": (price - pos.avg_price) * pos.qty,
                    "source": "funded",
                }
            )
    return rows


def _research_trades(result: ResearchResult) -> list[dict]:
    weights = result.core_weights
    if weights.shape[0] < 2:
        return []
    symbols = result.market.symbols
    equity = float(result.core_path[-1])
    rows = []
    start = max(1, weights.shape[0] - 24 * 8)
    for t in range(weights.shape[0] - 1, start, -1):
        delta = weights[t] - weights[t - 1]
        for i, change in enumerate(delta):
            if abs(change) < 0.01:
                continue
            price = float(result.market.close[t, i])
            rows.append(
                {
                    "time": result.curve[min(len(result.curve) - 1, t // 24)].get("t", ""),
                    "symbol": symbols[i],
                    "book": "research",
                    "side": "buy" if change > 0 else "sell",
                    "weight_change": float(change),
                    "price": price,
                    "notional": float(change * equity),
                    "reason": "walk-forward",
                }
            )
            if len(rows) >= 24:
                return rows
    return rows


def _funded_trades(books: BookPair) -> list[dict]:
    rows = []
    for broker in (books.core, books.sleeve):
        for fill in list(broker.fills)[-12:]:
            rows.append(
                {
                    "symbol": fill.symbol,
                    "book": fill.book,
                    "side": fill.side,
                    "qty": fill.qty,
                    "price": fill.price,
                    "fee": fill.fee,
                    "reason": fill.reason,
                    "source": "funded",
                }
            )
    return rows


def _correlation(market) -> dict:
    width = min(12, market.close.shape[1])
    close = market.close[:, :width]
    symbols = market.symbols[:width]
    if close.shape[0] < 30:
        return {"symbols": symbols, "matrix": np.eye(len(symbols)).tolist()}
    step = 1 if market.hour_index.size > 2 and float(np.median(np.diff(market.hour_index.astype(float)))) > 12 else 24
    sampled = close[step - 1 :: step]
    rets = sampled[1:] / np.maximum(sampled[:-1], 1e-12) - 1.0
    tail = rets[-30:]
    if tail.shape[0] < 5 or width < 2:
        return {"symbols": symbols, "matrix": np.eye(max(len(symbols), 1)).tolist()}
    corr = np.corrcoef(tail.T)
    corr = np.nan_to_num(corr, nan=0.0)
    return {"symbols": symbols, "matrix": corr.round(2).tolist()}


def _markets(market, bar: int, limit: int | None = None) -> list[dict]:
    rows = []
    prev = max(0, bar - 24)
    for i, symbol in enumerate(market.symbols):
        price = float(market.close[bar, i])
        base = float(market.close[prev, i])
        change = price / base - 1.0 if base else 0.0
        window = market.close[max(0, bar - 23) : bar + 1, i]
        vol = float(np.std(np.diff(np.log(np.maximum(window, 1e-8))))) if window.size > 2 else 0.0
        if vol > 0.012:
            regime = "stress"
        elif abs(change) > 0.01:
            regime = "trend"
        else:
            regime = "chop"
        rows.append(
            {
                "symbol": symbol,
                "name": market.names[i],
                "class": market.asset_classes[i],
                "venue": market.venues[i],
                "reputable": market.venues[i] not in {"yahoo-composite"},
                "price": price,
                "change_24h": change,
                "regime": regime,
            }
        )
    if limit is not None and len(rows) > limit:
        from nexttrade.data.universe_wide import PAPER_SUBSET

        preferred = [row for row in rows if row["symbol"] in set(PAPER_SUBSET)]
        rows = (preferred or rows)[:limit]
    return rows

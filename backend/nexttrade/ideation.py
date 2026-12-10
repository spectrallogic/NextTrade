"""Offline random-word ideation.

A curated bank and a seeded RNG. No network call. An LLM hook exists and
returns immediately unless the operator turns it on and gives it a budget;
even then v1 does not call a model. Every genome this module builds is a
normal trial: it is logged, walked forward, and gated like any other birth.
"""

from __future__ import annotations

import numpy as np

from nexttrade.config import Settings
from nexttrade.evolution import Genome, IdFactory, TrialLog, random_genome
from nexttrade.strategies import FAMILIES, repair, repair_risk, repair_sizing

# Mix of market words and looser ones. The loose words are intentional.
WORD_BANK: tuple[str, ...] = (
    "tide", "herd", "echo", "pressure", "weekend", "dawn", "close", "monday",
    "rubber", "magnet", "fade", "snap", "river", "drift", "storm", "quiet",
    "whisper", "crowd", "rumor", "bridge", "shadow", "lag", "yield", "carry",
    "brake", "leash", "cushion", "fence", "season", "expiry", "gap", "wick",
    "auction", "inventory", "drought", "flood", "compass", "anchor", "kite",
    "pendulum", "friction", "momentum", "reversion", "calendar", "holiday",
    "overnight", "lunch", "bell", "spread", "basis", "roll", "contango",
    "backwardation", "coupon", "duration", "beta", "dispersion", "breadth",
    "leadership", "laggard", "cousin", "pair", "basket", "hedge", "collar",
    "floor", "ceiling", "mean", "variance", "skew", "tail", "jump", "noise",
    "signal", "filter", "window", "memory", "habit", "panic", "greed", "fear",
    "patience", "hurry", "crowd", "island", "harbor", "current", "eddy",
    "ripple", "wave", "stillness", "heat", "frost", "harvest", "planting",
    "rotation", "sector", "factor", "value", "growth", "quality", "size",
)

WORD_FAMILY: dict[str, str] = {
    "tide": "mean_reversion",
    "rubber": "mean_reversion",
    "magnet": "mean_reversion",
    "fade": "mean_reversion",
    "pendulum": "mean_reversion",
    "mean": "mean_reversion",
    "herd": "momentum",
    "river": "momentum",
    "drift": "momentum",
    "crowd": "momentum",
    "momentum": "momentum",
    "wave": "trend",
    "current": "trend",
    "trend": "trend",
    "leadership": "trend",
    "echo": "lead_lag",
    "shadow": "lead_lag",
    "lag": "lead_lag",
    "laggard": "lead_lag",
    "cousin": "pairs",
    "pair": "pairs",
    "spread": "pairs",
    "bridge": "pairs",
    "weekend": "opening_range_breakout",
    "dawn": "opening_range_breakout",
    "bell": "opening_range_breakout",
    "auction": "scheduled_event",
    "expiry": "scheduled_event",
    "calendar": "scheduled_event",
    "yield": "funding_carry",
    "carry": "funding_carry",
    "roll": "funding_carry",
    "coupon": "funding_carry",
    "inventory": "grid_dca",
    "harbor": "grid_dca",
    "anchor": "grid_dca",
    "rumor": "social_spike",
    "whisper": "social_spike",
    "panic": "social_spike",
    "spread": "relative_value",
    "basis": "relative_value",
    "cheap": "relative_value",
    "rich": "relative_value",
    "blend": "ensemble",
    "basket": "ensemble",
    "ensemble": "ensemble",
    "stack": "ensemble",
    "headline": "news_spike",
    "news": "news_spike",
    "fade": "contrarian_news",
    "contrarian": "contrarian_news",
    "reverse": "contrarian_news",
    "breadth": "cross_section",
    "rotation": "cross_section",
    "dispersion": "cross_section",
    "factor": "cross_section",
    "sector": "cross_section",
    "quality": "cross_section",
    "value": "cross_section",
    "growth": "cross_section",
    "size": "cross_section",
    "context": "context",
    "attention": "context",
    "memory": "context",
    "echoes": "context",
}


def draw_words(rng: np.random.Generator, n: int = 50) -> list[str]:
    bank = list(dict.fromkeys(WORD_BANK))
    rng.shuffle(bank)
    if n <= len(bank):
        return bank[:n]
    extra = [bank[int(i) % len(bank)] for i in rng.integers(0, len(bank), size=n - len(bank))]
    return bank + extra


def family_for(word: str) -> str:
    if word in WORD_FAMILY:
        return WORD_FAMILY[word]
    return FAMILIES[sum(ord(char) for char in word) % len(FAMILIES)]


def _nudge(params: dict, sizing: dict, risk: dict, word: str) -> None:
    """Small, bounded, deterministic twists. Repair clamps them afterward."""
    if word in {"pressure", "storm", "brake", "fear", "tail"}:
        risk["stop_pct"] = float(risk.get("stop_pct", 0.02)) * 0.8
        sizing["risk_budget"] = float(sizing.get("risk_budget", 0.5)) * 0.85
    if word in {"weekend", "monday", "dawn", "overnight", "lunch"} and "hold_bars" in params:
        params["hold_bars"] = max(1, int(params["hold_bars"]) - 1)
    if word in {"tide", "rubber", "fade", "snap"} and "entry_z" in params:
        params["entry_z"] = float(params["entry_z"]) * 0.9
    if word in {"herd", "river", "drift", "wave"} and "slow" in params:
        params["slow"] = int(params["slow"]) + 5
    if "lookback" in params and word in {"breadth", "rotation", "dispersion", "season", "duration"}:
        params["lookback"] = int(params["lookback"]) + 21
    if "lookback" in params and word in {"heat", "hurry", "snap"}:
        params["lookback"] = max(21, int(params["lookback"]) - 10)
    if "top_frac" in params and word in {"quality", "fence", "brake"}:
        params["top_frac"] = float(params["top_frac"]) * 0.8
    if word in {"echo", "shadow", "lag"} and "lag" in params:
        params["lag"] = int(params["lag"]) + 1
    if word in {"whisper", "quiet", "patience", "cushion"}:
        sizing["name_cap"] = float(sizing.get("name_cap", 0.05)) * 0.75
    if word in {"greed", "hurry", "heat"}:
        sizing["risk_budget"] = min(1.0, float(sizing.get("risk_budget", 0.5)) * 1.05)


def llm_expand_words(settings: Settings, words: list[str]) -> list[str]:
    """Optional hook. Off unless the LLM flag and a positive budget are set.

    v1 still does not call a provider. The hook is here so a later round can
    wire one without putting it on the order path.
    """
    if not settings.llm_enabled or settings.llm_daily_budget_usd <= 0:
        return words
    return words


def ideate(
    rng: np.random.Generator,
    generation: int,
    ids: IdFactory,
    global_limits: dict,
    n_assets: int,
    settings: Settings,
    log: TrialLog | None,
    bar: int,
    slots: int,
) -> tuple[list[Genome], list[str]]:
    """Draw 50 words and turn pairs of them into logged candidate genomes."""
    words = llm_expand_words(settings, draw_words(rng, 50))
    limits = {
        "max_position_pct": float(global_limits["max_position_pct"]),
        "max_gross_pct": float(global_limits["max_gross_pct"]),
        "stop_loss_pct": float(global_limits["stop_loss_pct"]),
    }
    genomes: list[Genome] = []
    pairs = list(zip(words[0::2], words[1::2]))
    for first, second in pairs:
        if len(genomes) >= max(slots, 1):
            break
        family = family_for(first)
        base = random_genome(rng, family, generation, ids, global_limits, n_assets)
        params = dict(base.params)
        sizing = dict(base.sizing)
        risk = dict(base.risk)
        _nudge(params, sizing, risk, first)
        _nudge(params, sizing, risk, second)
        params = repair(family, params, n_assets)
        sizing = repair_sizing(sizing, limits)
        risk = repair_risk(risk, limits)
        # random_genome already consumed an id and, if log is set, a trial.
        # Rebuild on the same id so the word seed is the trial, not a second one.
        if log is not None and base.id in log._seen:
            log._seen.discard(base.id)
            log.rows = [row for row in log.rows if row.get("id") != base.id]
        genome = Genome(
            id=base.id,
            strategy_type=family,
            book=base.book,
            params=params,
            sizing=sizing,
            risk=risk,
            generation=generation,
            parent_ids=(),
            words=(first, second),
        )
        if log is not None:
            log.record_birth(genome, bar=bar)
        genomes.append(genome)
    return genomes, words

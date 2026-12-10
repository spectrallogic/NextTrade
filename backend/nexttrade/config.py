"""Runtime configuration. Secrets come from the environment, never from the repo."""

from __future__ import annotations

import os
from dataclasses import dataclass


CONFIRMATION_PHRASE = "I_UNDERSTAND_REAL_CAPITAL_AT_RISK"

# Population, history, and poll cadence by power level. Auto picks a level from equity.
# Higher levels spend more CPU on a larger strategy population. They never add leverage.
POWER_TABLE: dict[int, dict[str, float | int]] = {
    1: {"population": 12, "poll_paper_s": 60, "history_days": 100},
    2: {"population": 18, "poll_paper_s": 45, "history_days": 120},
    3: {"population": 28, "poll_paper_s": 30, "history_days": 150},
    4: {"population": 40, "poll_paper_s": 20, "history_days": 180},
    5: {"population": 56, "poll_paper_s": 15, "history_days": 220},
}


def resolve_power(setting: str, equity: float) -> int:
    if setting and setting != "auto":
        try:
            return min(5, max(1, int(setting)))
        except ValueError:
            return 3
    if equity < 25_000:
        return 1
    if equity < 100_000:
        return 2
    if equity < 500_000:
        return 3
    if equity < 2_000_000:
        return 4
    return 5


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _as_bool(value: str) -> bool:
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    mode: str = "demo"  # demo | paper
    seed: int = 7
    initial_equity: float = 100_000.0
    target_daily_return: float = 0.02
    sleeve_profit_share: float = 0.10
    daily_loss_limit: float = 0.03
    sleeve_loss_limit: float = 0.50
    max_position_pct: float = 0.10
    max_gross_pct: float = 0.80
    stop_loss_pct: float = 0.03
    target_annual_vol: float = 0.18
    min_history_days: int = 30
    min_oos_days: int = 12
    min_trades: int = 8
    oos_fraction: float = 0.40
    fold_days: int = 8
    burn_days: int = 40
    holdout_days: int = 30
    bars_per_day: int = 24
    # Capital is off unless a strategy clears every gate. These are not targets.
    dsr_min: float = 0.95
    pbo_max: float = 0.20
    pbo_blocks: int = 8
    twitter_daily_reads: int = 1000
    twitter_per_minute: int = 30
    twitter_max_results: int = 10
    history_days: int | None = None
    population: int | None = None
    power_level: str = "auto"
    live_trading_enabled: bool = False
    live_confirmation: str = ""
    twitter_bearer_token: str = ""
    llm_enabled: bool = False
    llm_daily_budget_usd: float = 0.0
    host: str = "0.0.0.0"
    port: int = 8000
    demo_poll_s: float = 2.0
    # Research walk-forward uses fold_days. The live demo evolves faster so the
    # population is visibly alive; the equity curve itself is not rebuilt on that cadence.
    demo_evolve_every_bars: int = 12
    stagnation_generations: int = 3
    # Average daily return that, with the other lockdown gates, is treated as
    # better than a typical hedge-fund pace. 0.1% per trading day, net of costs.
    lockdown_daily_return: float = 0.001
    lockdown_min_days: int = 60

    def power(self) -> int:
        return resolve_power(self.power_level, self.initial_equity)

    def resolved_population(self) -> int:
        if self.population is not None:
            return int(self.population)
        return int(POWER_TABLE[self.power()]["population"])

    def resolved_history_days(self) -> int:
        if self.history_days is not None:
            return int(self.history_days)
        return int(POWER_TABLE[self.power()]["history_days"])


def apply_real_window(settings: Settings, n_bars: int) -> Settings:
    """Daily-bar window sized to the panel. Population stays small so the broad book is cheap."""
    from dataclasses import replace

    holdout = min(126, max(40, n_bars // 10))
    burn = min(252, max(60, n_bars // 5))
    while burn + holdout >= n_bars - 21 and burn > 30:
        burn -= 10
        holdout = max(21, holdout - 5)
    fold = max(21, (n_bars - burn - holdout) // 8)
    population = settings.population if settings.population is not None else 12
    return replace(
        settings,
        mode="real",
        bars_per_day=1,
        history_days=n_bars,
        holdout_days=holdout,
        burn_days=burn,
        fold_days=int(fold),
        min_history_days=min(120, max(20, burn // 2)),
        min_oos_days=min(40, max(10, max(burn // 6, 8))),
        min_trades=5,
        population=population,
        demo_evolve_every_bars=10**9,
    )


def load_settings() -> Settings:
    return Settings(
        mode=_env("NEXTTRADE_MODE", "demo"),
        seed=int(_env("NEXTTRADE_SEED", "7")),
        initial_equity=float(_env("NEXTTRADE_INITIAL_EQUITY", "100000")),
        target_daily_return=float(_env("NEXTTRADE_TARGET_DAILY_RETURN", "0.02")),
        sleeve_profit_share=float(_env("NEXTTRADE_SLEEVE_PROFIT_SHARE", "0.10")),
        daily_loss_limit=float(_env("NEXTTRADE_DAILY_LOSS_LIMIT", "0.03")),
        max_position_pct=float(_env("NEXTTRADE_MAX_POSITION_PCT", "0.10")),
        max_gross_pct=float(_env("NEXTTRADE_MAX_GROSS_PCT", "0.80")),
        stop_loss_pct=float(_env("NEXTTRADE_STOP_LOSS_PCT", "0.03")),
        power_level=_env("NEXTTRADE_POWER_LEVEL", "auto"),
        live_trading_enabled=_as_bool(_env("NEXTTRADE_LIVE_TRADING_ENABLED", "false")),
        live_confirmation=_env("NEXTTRADE_LIVE_CONFIRMATION", ""),
        twitter_bearer_token=_env("NEXTTRADE_TWITTER_BEARER_TOKEN", ""),
        llm_enabled=_as_bool(_env("NEXTTRADE_LLM_ENABLED", "false")),
        llm_daily_budget_usd=float(_env("NEXTTRADE_LLM_DAILY_BUDGET_USD", "0")),
        host=_env("NEXTTRADE_HOST", "0.0.0.0"),
        port=int(_env("NEXTTRADE_PORT", "8000")),
    )


class LiveTradingDisabled(RuntimeError):
    """Raised for any real-money path. v1 has no live execution."""


def assert_live_allowed(settings: Settings) -> None:
    """Gate for deposits, withdrawals, and broker adapters.

    v1 never returns. A matching confirmation phrase still does not enable
    live orders — the execution layer is intentionally absent.
    """
    if not settings.live_trading_enabled:
        raise LiveTradingDisabled(
            "Live trading is off. NextTrade v1 only runs a paper book. "
            "Deposits and withdrawals are disabled. See docs/GOING_LIVE.md."
        )
    if settings.live_confirmation != CONFIRMATION_PHRASE:
        raise LiveTradingDisabled(
            "Live trading was requested but the manual confirmation phrase does not match. "
            "Refusing. See docs/GOING_LIVE.md."
        )
    raise LiveTradingDisabled(
        "The confirmation phrase matched, but NextTrade v1 hard-disables live trading, "
        "real deposits, and real withdrawals. No adapter will send an order. "
        "See docs/GOING_LIVE.md."
    )

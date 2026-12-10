"""Position sizing and loss limits.

The 2%/day stretch is not an input. Sizing never increases after a loss and
never levers exposure above the configured gross cap. Strategy genes can only
be tighter than the global limits.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


def size_notionals(
    weights: dict[str, float],
    equity: float,
    max_position_pct: float,
    max_gross_pct: float,
    target_vol: float | None = None,
    portfolio_vol: float | None = None,
) -> dict[str, float]:
    """Convert strategy weights into dollar targets.

    If realized portfolio vol is above the target, shrink. If it is below the
    target, do nothing — low vol is not a reason to scale up toward the stretch.
    """
    if equity <= 0:
        return {symbol: 0.0 for symbol in weights}
    scale = 1.0
    if (
        target_vol is not None
        and portfolio_vol is not None
        and portfolio_vol > target_vol > 0
    ):
        scale = float(target_vol / portfolio_vol)
    scale = min(1.0, max(0.0, scale))
    out: dict[str, float] = {}
    name_cap = max_position_pct * equity
    for symbol, weight in weights.items():
        clipped = float(np.clip(weight, -1.0, 1.0))
        out[symbol] = float(np.clip(clipped * equity * scale, -name_cap, name_cap))
    gross = sum(abs(value) for value in out.values())
    limit = max_gross_pct * equity
    if gross > limit > 0:
        shrink = limit / gross
        out = {symbol: value * shrink for symbol, value in out.items()}
    return out


def apply_daily_skim(core_equity: float, sleeve_equity: float, day_start_core: float, share: float) -> tuple[float, float, float]:
    """Move `share` of the day's positive core pnl into the sleeve. Total is unchanged."""
    pnl = core_equity - day_start_core
    if pnl <= 0 or share <= 0:
        return core_equity, sleeve_equity, 0.0
    moved = pnl * share
    return core_equity - moved, sleeve_equity + moved, moved


@dataclass
class RiskManager:
    daily_loss_limit: float
    sleeve_loss_limit: float
    stop_loss_pct: float
    manual_halt: bool = False
    core_killed: bool = False
    sleeve_halted: bool = False
    kill_reason: str = ""
    day_key: str | None = None
    core_day_start: float | None = None
    sleeve_day_start: float | None = None
    events: deque = field(default_factory=lambda: deque(maxlen=40))

    def allow_core(self) -> bool:
        return not self.manual_halt and not self.core_killed

    def allow_sleeve(self) -> bool:
        return not self.manual_halt and not self.sleeve_halted

    def halt_manual(self) -> None:
        self.manual_halt = True
        self.kill_reason = "manual_halt"
        self.events.append({"kind": "manual_halt", "detail": "Operator flattened the paper book and blocked new entries."})

    def resume_manual(self) -> None:
        self.manual_halt = False
        if self.kill_reason == "manual_halt":
            self.kill_reason = ""
        self.events.append({"kind": "resume", "detail": "Manual halt cleared. Daily-loss halt still follows the clock."})

    def on_new_day(self, day_key: str, core_equity: float, sleeve_equity: float) -> None:
        if day_key == self.day_key:
            return
        self.day_key = day_key
        self.core_day_start = core_equity
        self.sleeve_day_start = sleeve_equity
        if self.core_killed and self.kill_reason == "daily_loss":
            self.core_killed = False
            self.kill_reason = ""
        if self.sleeve_halted:
            self.sleeve_halted = False

    def core_day_return(self, core_equity: float) -> float:
        if not self.core_day_start:
            return 0.0
        return (core_equity - self.core_day_start) / self.core_day_start

    def trip_core(self, core_equity: float) -> bool:
        if self.core_day_start is None or self.core_day_start <= 0:
            return False
        drawdown = (core_equity - self.core_day_start) / self.core_day_start
        if drawdown <= -self.daily_loss_limit and not self.core_killed:
            self.core_killed = True
            self.kill_reason = "daily_loss"
            self.events.append(
                {
                    "kind": "daily_loss",
                    "detail": f"Core day loss {drawdown:.2%} hit the {self.daily_loss_limit:.0%} limit. Core flattened. Sleeve left untouched.",
                }
            )
            return True
        return False

    def trip_sleeve(self, sleeve_equity: float) -> bool:
        if self.sleeve_day_start is None or self.sleeve_day_start <= 0:
            return False
        drawdown = (sleeve_equity - self.sleeve_day_start) / self.sleeve_day_start
        if drawdown <= -self.sleeve_loss_limit and not self.sleeve_halted:
            self.sleeve_halted = True
            self.events.append(
                {
                    "kind": "sleeve_halt",
                    "detail": "Sleeve hit its own loss limit and was flattened. Core capital was not used to refill it.",
                }
            )
            return True
        return False

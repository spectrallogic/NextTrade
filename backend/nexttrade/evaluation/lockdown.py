"""Flag a strategy that clears the capital gates and a hedge-fund pace.

Typical published hedge-fund net returns are well below 0.1% per trading day.
The alert fires only when a strategy has already passed the capital gates
(deflated Sharpe, walk-forward, PBO, holdout) and, on the untouched holdout
plus any live paper days, averages at least that pace for 60 or more days
with the deflated Sharpe still above the desk minimum. One day cannot do it.
"""

from __future__ import annotations

import numpy as np

from nexttrade.evaluation.metrics import deflated_sharpe


def strategy_lockdown(
    *,
    passed_capital_gates: bool,
    holdout_daily: np.ndarray | None,
    live_daily: np.ndarray | None,
    n_trials: int,
    dsr_min: float,
    min_daily: float = 0.001,
    min_days: int = 60,
) -> dict:
    parts = []
    if holdout_daily is not None and len(holdout_daily):
        parts.append(np.asarray(holdout_daily, dtype=float))
    if live_daily is not None and len(live_daily):
        parts.append(np.asarray(live_daily, dtype=float))
    sample = np.concatenate(parts) if parts else np.zeros(0)
    sample = sample[np.isfinite(sample)]
    n = int(sample.size)
    mean = float(np.mean(sample)) if n else 0.0
    dsr = deflated_sharpe(sample, max(n_trials, 1)) if n >= 5 else 0.0
    reasons = []
    if not passed_capital_gates:
        reasons.append("capital gates are not all open")
    if n < min_days:
        reasons.append(f"only {n} out-of-sample/paper days (need {min_days})")
    if mean < min_daily:
        reasons.append("average daily return is below 0.1%")
    if dsr < dsr_min:
        reasons.append("deflated Sharpe on that sample is below the desk minimum")
    triggered = not reasons
    return {
        "triggered": triggered,
        "days": n,
        "mean_daily": mean if triggered or n else None,
        "deflated_sharpe": dsr if n else None,
        "reasons": [] if triggered else reasons,
        "withheld": False,
    }


def book_lockdown(strategy_reports: list[dict]) -> dict:
    hits = [row for row in strategy_reports if row.get("triggered")]
    return {
        "triggered": bool(hits),
        "count": len(hits),
        "strategies": hits,
        "headline": (
            "LOCKDOWN — a strategy cleared the gates at a pace above a typical hedge fund. "
            "Do not publish the parameters or the path."
            if hits
            else "No lockdown. Nothing has cleared the gates at a 0.1%/day out-of-sample pace."
        ),
    }

"""Checkpoints on out-of-sample, holdout, and live paper days only.

A single green day does not count. The average is taken over the whole
eligible sample, net of the costs already in that sample, and only after
60 trading days. In-sample days are not in the sample.
"""

from __future__ import annotations

import numpy as np

from nexttrade.evaluation.metrics import deflated_sharpe, equity_from_returns, max_drawdown

CHECKPOINTS: tuple[tuple[str, float], ...] = (
    ("0.10%/day", 0.001),
    ("0.25%/day", 0.0025),
    ("0.50%/day", 0.005),
    ("1%/day", 0.01),  # Checkpoint 1
    ("2%/day", 0.02),  # stretch goal
)

MIN_DAYS = 60


def evaluate_milestones(
    oos_daily: np.ndarray,
    n_trials: int,
    min_days: int = MIN_DAYS,
) -> dict:
    """`oos_daily` must already exclude in-sample days."""
    returns = np.asarray(oos_daily, dtype=float)
    returns = returns[np.isfinite(returns)]
    n = int(returns.size)
    mean = float(np.mean(returns)) if n else 0.0
    equity = equity_from_returns(returns, 1.0) if n else np.ones(1)
    dd = max_drawdown(equity) if n else 0.0
    dsr = deflated_sharpe(returns, max(n_trials, 1)) if n >= 5 else 0.0
    enough = n >= min_days
    rows = []
    hit_name = None
    for label, level in CHECKPOINTS:
        hit = bool(enough and mean + 1e-15 >= level)
        rows.append(
            {
                "label": label,
                "level": level,
                "hit": hit,
                "checkpoint_1": label.startswith("1%"),
                "goal": label.startswith("2%"),
                "status": "hit" if hit else ("short_sample" if not enough else "below"),
            }
        )
        if hit:
            hit_name = label
    return {
        "days": n,
        "min_days": min_days,
        "mean_daily": mean,
        "max_drawdown": dd,
        "deflated_sharpe": dsr,
        "enough_days": enough,
        "highest_hit": hit_name,
        "checkpoints": rows,
        "sample": "out-of-sample walk-forward, holdout, and live paper days; costs included; in-sample excluded",
        "note": (
            "A checkpoint is the average over this whole sample, not the best day. "
            "Fewer than 60 trading days cannot hit anything. "
            "Drawdown and deflated Sharpe are reported beside the average; "
            "hitting a level is not a capital allocation and is not a lockdown."
        ),
    }

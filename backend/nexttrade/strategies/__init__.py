"""Ten strategy families plus sizing and risk genes.

Social and event families are short-horizon by construction: a gene cannot
hold a headline or a social spike for more than a few hours. Sizing genes
can only spend a fraction of capital. They cannot request leverage, and the
risk layer clamps them inside the global limits.

Families
--------
trend, mean_reversion, momentum, pairs, lead_lag
    Core book. Slower features.
opening_range_breakout, scheduled_event, funding_carry, grid_dca, social_spike
    Sleeve book. Higher turnover, hard hold caps, no martingale scale-in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nexttrade.features.calendar import liquidity_scale
from nexttrade.features.indicators import cap_gross, ema, returns, rolling_mean, rolling_std

FAMILIES: tuple[str, ...] = (
    "trend",
    "mean_reversion",
    "momentum",
    "pairs",
    "lead_lag",
    "cross_section",
    "relative_value",
    "ensemble",
    "context",
    "opening_range_breakout",
    "scheduled_event",
    "funding_carry",
    "grid_dca",
    "social_spike",
    "news_spike",
    "contrarian_news",
)

CORE_TYPES = (
    "trend",
    "mean_reversion",
    "momentum",
    "pairs",
    "lead_lag",
    "cross_section",
    "relative_value",
    "ensemble",
    "context",
)
SLEEVE_TYPES = (
    "opening_range_breakout",
    "scheduled_event",
    "funding_carry",
    "grid_dca",
    "social_spike",
    "news_spike",
    "contrarian_news",
)

FAMILY_LABELS = {
    "trend": "Trend",
    "mean_reversion": "Mean reversion",
    "momentum": "Momentum",
    "pairs": "Pairs residual",
    "lead_lag": "Cross-asset lead-lag",
    "cross_section": "Cross-sectional book",
    "relative_value": "Relative value",
    "ensemble": "Weak-signal ensemble",
    "context": "Context model",
    "opening_range_breakout": "Opening-range breakout",
    "scheduled_event": "Scheduled macro event",
    "funding_carry": "Funding-rate carry",
    "grid_dca": "Grid / fixed DCA",
    "social_spike": "Social spike (short hold)",
    "news_spike": "News spike (short hold)",
    "contrarian_news": "Contrarian news (1 bar)",
}

# (low, high, kind). Highs on risk genes are ceilings; the global config can only tighten them.
PARAM_SPEC: dict[str, dict[str, tuple]] = {
    "trend": {
        "fast": (4, 36, "int"),
        "slow": (24, 160, "int"),
        "band": (0.0008, 0.02, "float"),
    },
    "mean_reversion": {
        "window": (12, 96, "int"),
        "entry_z": (0.8, 2.5, "float"),
    },
    "momentum": {
        "lookback": (6, 72, "int"),
        "threshold": (0.002, 0.03, "float"),
    },
    "pairs": {
        "a": (0, 7, "int"),
        "b": (0, 7, "int"),
        "window": (24, 120, "int"),
        "entry_z": (1.0, 2.5, "float"),
    },
    "lead_lag": {
        "leader": (0, 7, "int"),
        "follower": (0, 7, "int"),
        "lag": (1, 3, "int"),
        "hold_bars": (1, 4, "int"),
        "threshold": (0.0015, 0.02, "float"),
    },
    "cross_section": {
        "lookback": (21, 252, "int"),
        "top_frac": (0.10, 0.30, "float"),
    },
    "relative_value": {
        "lookback": (21, 120, "int"),
        "entry_z": (1.0, 2.5, "float"),
    },
    "ensemble": {
        "lookback": (10, 63, "int"),
        "use_momentum": (0, 1, "int"),
        "use_reversion": (0, 1, "int"),
        "use_cross_section": (0, 1, "int"),
        "use_news": (0, 1, "int"),
    },
    "context": {
        "scale": (0.25, 1.0, "float"),
    },
    "opening_range_breakout": {
        "range_bars": (1, 2, "int"),
        "hold_bars": (1, 6, "int"),
    },
    "scheduled_event": {
        "hold_bars": (1, 3, "int"),
        "style": (0, 1, "int"),  # 0 follow the pre-event drift, 1 fade it
        "spillover": (0.0, 0.5, "float"),
    },
    "funding_carry": {
        "threshold": (0.00005, 0.001, "float"),
        "hold_bars": (1, 8, "int"),
    },
    "grid_dca": {
        "window": (12, 72, "int"),
        "max_weight": (0.04, 0.20, "float"),
    },
    "social_spike": {
        "threshold": (0.15, 0.8, "float"),
        "hold_bars": (1, 3, "int"),
    },
    "news_spike": {
        "threshold": (0.15, 0.8, "float"),
        "hold_bars": (1, 3, "int"),
    },
    "contrarian_news": {
        "threshold": (0.15, 0.8, "float"),
        "hold_bars": (1, 1, "int"),
    },
}

SIZING_SPEC = {
    "risk_budget": (0.15, 1.0, "float"),
    "name_cap": (0.04, 0.10, "float"),
}
RISK_SPEC = {
    "stop_pct": (0.01, 0.03, "float"),
    "gross_cap": (0.20, 0.80, "float"),
}

SHORT_HOLD_FAMILIES = {
    "social_spike": 3,
    "news_spike": 3,
    "contrarian_news": 1,
    "scheduled_event": 3,
    "lead_lag": 4,
    "funding_carry": 8,
    "opening_range_breakout": 6,
}


def book_for(strategy_type: str) -> str:
    if strategy_type in SLEEVE_TYPES:
        return "sleeve"
    if strategy_type in CORE_TYPES:
        return "core"
    raise KeyError(strategy_type)


def _clip_param(value, spec) -> float | int:
    lo, hi, kind = spec
    if kind == "int":
        return int(np.clip(int(round(float(value))), int(lo), int(hi)))
    return float(np.clip(float(value), float(lo), float(hi)))


def repair(strategy_type: str, params: dict, n_assets: int, global_limits: dict | None = None) -> dict:
    fixed = {key: _clip_param(params.get(key, spec[0]), spec) for key, spec in PARAM_SPEC[strategy_type].items()}
    if strategy_type == "trend" and fixed["fast"] >= fixed["slow"]:
        fixed["fast"] = max(int(PARAM_SPEC["trend"]["fast"][0]), int(fixed["slow"]) // 3)
    if strategy_type in {"pairs", "lead_lag"}:
        first = "a" if strategy_type == "pairs" else "leader"
        second = "b" if strategy_type == "pairs" else "follower"
        fixed[first] = int(fixed[first]) % n_assets
        fixed[second] = int(fixed[second]) % n_assets
        if fixed[first] == fixed[second]:
            fixed[second] = (fixed[first] + 1) % n_assets
    if strategy_type in SHORT_HOLD_FAMILIES and "hold_bars" in fixed:
        fixed["hold_bars"] = int(min(int(fixed["hold_bars"]), SHORT_HOLD_FAMILIES[strategy_type]))
    if global_limits:
        # Family params have no leverage knob. Global limits clamp sizing genes elsewhere.
        del global_limits
    return fixed


def repair_sizing(sizing: dict, global_limits: dict) -> dict:
    fixed = {key: _clip_param(sizing.get(key, spec[0]), spec) for key, spec in SIZING_SPEC.items()}
    fixed["risk_budget"] = float(min(1.0, fixed["risk_budget"]))
    fixed["name_cap"] = float(min(float(global_limits["max_position_pct"]), fixed["name_cap"]))
    return fixed


def repair_risk(risk: dict, global_limits: dict) -> dict:
    fixed = {key: _clip_param(risk.get(key, spec[0]), spec) for key, spec in RISK_SPEC.items()}
    fixed["stop_pct"] = float(min(float(global_limits["stop_loss_pct"]), fixed["stop_pct"]))
    fixed["gross_cap"] = float(min(float(global_limits["max_gross_pct"]), fixed["gross_cap"]))
    return fixed


def _finish(weights: np.ndarray, hours: np.ndarray, asset_classes: list[str], name_cap: float, gross_cap: float) -> np.ndarray:
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.clip(weights, -name_cap, name_cap)
    weights = weights * liquidity_scale(hours, asset_classes)
    weights = np.clip(weights, -name_cap, name_cap)
    return cap_gross(weights, min(1.0, gross_cap))


def _hold_impulses(impulse: np.ndarray, hold: int) -> np.ndarray:
    """Keep the last non-zero impulse for `hold` bars inclusive, then flat. No averaging down."""
    out = np.zeros_like(impulse)
    if impulse.ndim == 1:
        current = 0.0
        age = hold
        for i in range(impulse.shape[0]):
            if impulse[i] != 0.0:
                current = float(impulse[i])
                age = 0
            elif age >= hold:
                current = 0.0
            else:
                age += 1
            if age >= hold:
                current = 0.0
            out[i] = current
        return out
    current = np.zeros(impulse.shape[1])
    age = np.full(impulse.shape[1], hold)
    for i in range(impulse.shape[0]):
        fired = impulse[i] != 0.0
        age = np.where(fired, 0, age + 1)
        current = np.where(fired, impulse[i], current)
        current = np.where(age >= hold, 0.0, current)
        out[i] = current
    return out


def sig_trend(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    fast = ema(close, int(params["fast"]))
    slow = ema(close, int(params["slow"]))
    gap = (fast - slow) / np.maximum(close, 1e-12)
    band = float(params["band"])
    signal = np.where(gap > band, 1.0, np.where(gap < -band, -1.0, 0.0))
    signal[: int(params["slow"])] = 0.0
    window = int(params["slow"])
    move = np.zeros_like(close)
    move[window:] = close[window:] / np.maximum(close[:-window], 1e-12) - 1.0
    confidence = np.clip(np.abs(move) / 0.02, 0.0, 1.0)
    slot = sizing["name_cap"]
    return _finish(signal * confidence * slot, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_mean_reversion(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    window = int(params["window"])
    z = (close - rolling_mean(close, window)) / np.maximum(rolling_std(close, window), 1e-12)
    z = np.nan_to_num(z, nan=0.0)
    vol = rolling_std(returns(close), min(window, 24))
    baseline = rolling_mean(vol, max(window, 48))
    calm = np.where(np.isnan(baseline), 0.5, np.where(vol > baseline * 1.5, 0.25, 1.0))
    raw = np.clip(-z / float(params["entry_z"]), -1.0, 1.0) * calm * sizing["name_cap"]
    return _finish(raw, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_momentum(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    lookback = int(params["lookback"])
    mom = np.zeros_like(close)
    mom[lookback:] = close[lookback:] / np.maximum(close[:-lookback], 1e-12) - 1.0
    threshold = float(params["threshold"])
    signal = np.where(mom > threshold, 1.0, np.where(mom < -threshold, -1.0, 0.0))
    return _finish(signal * sizing["name_cap"], hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_pairs(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    n_assets = close.shape[1]
    a = int(params["a"]) % n_assets
    b = int(params["b"]) % n_assets
    if a == b:
        b = (a + 1) % n_assets
    window = int(params["window"])
    left = np.log(np.maximum(close[:, a], 1e-8))
    right = np.log(np.maximum(close[:, b], 1e-8))
    sum_r = rolling_mean(right, window) * window
    sum_l = rolling_mean(left, window) * window
    sum_rr = rolling_mean(right ** 2, window) * window
    sum_lr = rolling_mean(left * right, window) * window
    var_r = sum_rr - (sum_r ** 2) / np.maximum(window, 1)
    cov = sum_lr - (sum_l * sum_r) / np.maximum(window, 1)
    beta = np.where(np.abs(var_r) < 1e-8, 0.0, cov / np.maximum(var_r, 1e-8))
    beta = np.nan_to_num(beta, nan=0.0)
    spread = left - beta * right
    mu = rolling_mean(spread, window)
    sd = rolling_std(spread, window)
    z = np.nan_to_num((spread - mu) / np.maximum(sd, 1e-8), nan=0.0)
    leg = np.clip(-z / float(params["entry_z"]), -1.0, 1.0)
    weights = np.zeros_like(close)
    half = sizing["name_cap"] * 0.5
    weights[:, a] = leg * half
    weights[:, b] = -leg * half
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_lead_lag(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Follower takes the sign of the leader's recent return, then drops it within a few hours."""
    n_assets = close.shape[1]
    leader = int(params["leader"]) % n_assets
    follower = int(params["follower"]) % n_assets
    if leader == follower:
        follower = (leader + 1) % n_assets
    lag = int(params["lag"])
    hold = int(params["hold_bars"])
    series = close[:, leader]
    mom = np.zeros(close.shape[0])
    mom[lag:] = series[lag:] / np.maximum(series[:-lag], 1e-12) - 1.0
    impulse = np.zeros(close.shape[0])
    fired = np.abs(mom) > float(params["threshold"])
    impulse[fired] = np.sign(mom[fired])
    held = _hold_impulses(impulse, hold)
    weights = np.zeros_like(close)
    weights[:, follower] = held * sizing["name_cap"]
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_opening_range(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Break of the session's opening range, held only for `hold_bars` after the break.

    Equities and commodities use the 09:00 America/New_York bar (it contains the
    09:30 cash open on hourly data). Crypto uses the 00:00 UTC bar. Hourly bars
    cannot see the 09:30 print itself; that limit is intentional and documented.
    """
    high = ctx["high"]
    low = ctx["low"]
    ny_hour = ctx["ny_hour"]
    hour_utc = ctx["hour_utc"]
    ny_date = ctx["ny_date"]
    range_bars = int(params["range_bars"])
    hold = int(params["hold_bars"])
    weights = np.zeros_like(close)
    n_assets = close.shape[1]
    # Per asset session state.
    seen = np.zeros(n_assets, dtype=int)
    range_high = np.full(n_assets, np.nan)
    range_low = np.full(n_assets, np.nan)
    current = np.zeros(n_assets)
    age = np.full(n_assets, hold)
    session_key = np.empty(close.shape[0], dtype=np.int64)
    for j, asset_class in enumerate(classes):
        if asset_class == "crypto":
            session_key = ny_date * 0  # placeholder, set below per bar
        break
    for t in range(close.shape[0]):
        for j, asset_class in enumerate(classes):
            if asset_class == "crypto":
                key = int(ctx["utc_date"][t])
                opened = int(hour_utc[t]) == 0
                in_open = int(hour_utc[t]) < range_bars
            else:
                key = int(ny_date[t])
                opened = int(ny_hour[t]) == 9 and range_bars >= 1 and int(ny_hour[t]) == 9
                # Opening range is the 09:00 hour, plus the 10:00 hour when range_bars is 2.
                in_open = int(ny_hour[t]) >= 9 and int(ny_hour[t]) < 9 + range_bars
            # Reset when the session key changes. Tracked via seen counter and a side array.
            prev_key = int(ctx.setdefault("_skip", 0) or 0)
        # The loop above is the wrong shape. Use a vector reset below.
        break
    # Vector-friendly session keys.
    crypto = np.array([c == "crypto" for c in classes])
    utc_date = ctx["utc_date"]
    for t in range(close.shape[0]):
        for j in range(n_assets):
            if crypto[j]:
                key = int(utc_date[t])
                in_open = int(hour_utc[t]) < range_bars
            else:
                key = int(ny_date[t])
                in_open = 9 <= int(ny_hour[t]) < 9 + range_bars
            if ctx["session_keys"][t, j] != ctx["session_keys"][t - 1, j] if t else True:
                if t == 0 or ctx["session_keys"][t, j] != ctx["session_keys"][t - 1, j]:
                    seen[j] = 0
                    range_high[j] = np.nan
                    range_low[j] = np.nan
                    current[j] = 0.0
                    age[j] = hold
            if in_open:
                seen[j] += 1
                bar_high = high[t, j]
                bar_low = low[t, j]
                range_high[j] = bar_high if np.isnan(range_high[j]) else max(range_high[j], bar_high)
                range_low[j] = bar_low if np.isnan(range_low[j]) else min(range_low[j], bar_low)
                current[j] = 0.0
                age[j] = 0
                continue
            if seen[j] < 1 or np.isnan(range_high[j]):
                current[j] = 0.0
                continue
            if close[t, j] > range_high[j]:
                current[j] = sizing["name_cap"]
                age[j] = 0
            elif close[t, j] < range_low[j]:
                current[j] = -sizing["name_cap"]
                age[j] = 0
            else:
                age[j] += 1
                if age[j] >= hold:
                    current[j] = 0.0
            weights[t, j] = 0.0 if age[j] >= hold and not (close[t, j] > range_high[j] or close[t, j] < range_low[j]) else current[j]
            if age[j] >= hold:
                weights[t, j] = 0.0
            else:
                weights[t, j] = current[j]
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def _session_keys(ctx, classes: list[str]) -> np.ndarray:
    keys = np.zeros((ctx["utc_date"].shape[0], len(classes)), dtype=np.int64)
    for j, asset_class in enumerate(classes):
        if asset_class == "crypto":
            keys[:, j] = ctx["utc_date"]
        else:
            keys[:, j] = ctx["ny_date"]
    return keys


def sig_opening_range_clean(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    high = ctx["high"]
    low = ctx["low"]
    ny_hour = ctx["ny_hour"]
    hour_utc = ctx["hour_utc"]
    range_bars = int(params["range_bars"])
    hold = int(params["hold_bars"])
    keys = _session_keys(ctx, classes)
    t_len, n_assets = close.shape
    weights = np.zeros_like(close)
    seen = np.zeros(n_assets, dtype=int)
    range_high = np.full(n_assets, np.nan)
    range_low = np.full(n_assets, np.nan)
    current = np.zeros(n_assets)
    age = np.full(n_assets, hold + 1)
    armed = np.ones(n_assets, dtype=bool)
    crypto = np.array([c == "crypto" for c in classes])
    for t in range(t_len):
        new_session = np.ones(n_assets, dtype=bool) if t == 0 else keys[t] != keys[t - 1]
        if np.any(new_session):
            seen[new_session] = 0
            range_high[new_session] = np.nan
            range_low[new_session] = np.nan
            current[new_session] = 0.0
            age[new_session] = hold + 1
            armed[new_session] = True
        if crypto.any():
            in_open = np.zeros(n_assets, dtype=bool)
            in_open[crypto] = int(hour_utc[t]) < range_bars
            in_open[~crypto] = (int(ny_hour[t]) >= 9) and (int(ny_hour[t]) < 9 + range_bars)
        else:
            in_open = np.full(n_assets, 9 <= int(ny_hour[t]) < 9 + range_bars)
        building = in_open
        if np.any(building):
            seen[building] += 1
            rh = range_high[building]
            rl = range_low[building]
            bh = high[t, building]
            bl = low[t, building]
            range_high[building] = np.where(np.isnan(rh), bh, np.maximum(rh, bh))
            range_low[building] = np.where(np.isnan(rl), bl, np.minimum(rl, bl))
            current[building] = 0.0
            age[building] = 0
        trading = ~building & (seen >= 1) & np.isfinite(range_high)
        if np.any(trading):
            above = trading & (close[t] > range_high)
            below = trading & (close[t] < range_low)
            # One break per session. Staying outside the range does not refresh the hold.
            fresh = armed & (above | below)
            current = np.where(fresh & above, sizing["name_cap"], current)
            current = np.where(fresh & below, -sizing["name_cap"], current)
            age = np.where(fresh, 0, age)
            armed = np.where(fresh, False, armed)
            aging = trading & ~fresh & (current != 0.0)
            age = np.where(aging, age + 1, age)
            current = np.where(aging & (age >= hold), 0.0, current)
        live = (age < hold) & (current != 0.0)
        weights[t] = np.where(live, current, 0.0)
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_scheduled_event(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Position only across the 08:00 America/New_York hour, which contains 8:30 ET releases.

    Hold is capped at 3 hours. The book is flat the rest of the day. Direction
    follows or fades the prior 3-hour drift of gold, with a small spillover gene.
    """
    ny_hour = ctx["ny_hour"]
    gold = ctx["symbols"].index("GC=F") if "GC=F" in ctx["symbols"] else 0
    hold = int(params["hold_bars"])
    fade = int(params["style"]) == 1
    spill = float(params["spillover"])
    prior = np.zeros(close.shape[0])
    prior[3:] = close[3:, gold] / np.maximum(close[:-3, gold], 1e-12) - 1.0
    direction = np.sign(prior)
    direction = np.where(np.abs(prior) < 0.0005, 0.0, direction)
    if fade:
        direction = -direction
    impulse = np.zeros_like(close)
    event_bar = ny_hour == 8
    impulse[event_bar, gold] = direction[event_bar] * sizing["name_cap"]
    if spill > 0:
        impulse[event_bar, :] += direction[event_bar, None] * sizing["name_cap"] * spill
        impulse[event_bar, gold] = direction[event_bar] * sizing["name_cap"]
    held = _hold_impulses(impulse, hold)
    return _finish(held, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_funding(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Receive funding when it is crowded. Hold is at most one 8-hour funding window.

    Positive funding (longs pay shorts) maps to a short. There is no size increase
    if funding stays elevated past the hold cap; the position goes flat and must re-trigger.
    """
    funding = ctx["funding"]
    threshold = float(params["threshold"])
    hold = int(params["hold_bars"])
    impulse = np.zeros_like(close)
    crowded = np.abs(funding) > threshold
    # Fire only on the first bar of a crowded stretch so the hold cap is real.
    prev = np.zeros_like(crowded)
    prev[1:] = crowded[:-1]
    fresh = crowded & ~prev
    impulse[fresh] = -np.sign(funding[fresh]) * sizing["name_cap"]
    # Non-crypto funding is zero, so those columns never fire.
    held = _hold_impulses(impulse, hold)
    return _finish(held, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_grid_dca(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Fixed-fraction scale-in around a mean. Deeper dips do not buy more than two clips.

    This is not martingale. Each clip is `max_weight / 2`, and the sum is clipped
    at `max_weight`. A loss streak is not an input.
    """
    window = int(params["window"])
    max_weight = float(min(params["max_weight"], sizing["name_cap"]))
    mu = rolling_mean(close, window)
    sd = rolling_std(close, window)
    z = np.nan_to_num((close - mu) / np.maximum(sd, 1e-12), nan=0.0)
    weights = np.zeros_like(close)
    clip = max_weight / 2.0
    weights[z <= -1.0] = clip
    weights[z <= -2.0] = max_weight
    weights[z >= 1.0] = -clip
    weights[z >= 2.0] = -max_weight
    # A 10-sigma move stays at the same clip. The thresholds above already saturate.
    weights = np.clip(weights, -max_weight, max_weight)
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_social(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Trade a credibility-weighted social spike and drop it within 1–3 hours.

    The feature is a volatility/regime impulse, not a position to warehouse.
    Event-study tables elsewhere check that the signed edge is a 1-hour effect.
    """
    del close
    sentiment = ctx["sentiment"]
    intensity = ctx["intensity"]
    hold = int(params["hold_bars"])
    threshold = float(params["threshold"])
    impulse = np.zeros_like(sentiment)
    fired = (np.abs(sentiment) >= threshold) & (intensity >= 1.0)
    prev = np.zeros_like(fired)
    prev[1:] = fired[:-1]
    fresh = fired & ~prev
    impulse[fresh] = np.sign(sentiment[fresh]) * sizing["name_cap"] * 0.5
    held = _hold_impulses(impulse, hold)
    return _finish(held, hours, classes, sizing["name_cap"], sizing["gross_cap"])


RELATIVE_BASKETS: tuple[tuple[str, str], ...] = (
    ("GLD", "GC=F"),
    ("USO", "CL=F"),
    ("XLE", "CL=F"),
    ("NVDA", "SMH"),
    ("NVDA", "AMD"),
    ("BTC-USD", "ETH-USD"),
    ("TSLA", "DOGE-USD"),
)


def sig_relative_value(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Dollar-neutral spread between linked names. Long the cheap leg, short the rich leg.

    Gross is capped and the vol scaler never increases size. Missing names are skipped.
    """
    lookback = int(params["lookback"])
    entry = float(params["entry_z"])
    weights = np.zeros_like(close)
    index = {symbol: i for i, symbol in enumerate(ctx["symbols"])}
    slot = float(sizing["name_cap"]) * 0.5
    for left, right in RELATIVE_BASKETS:
        if left not in index or right not in index:
            continue
        ia, ib = index[left], index[right]
        ratio = np.log(np.maximum(close[:, ia], 1e-12)) - np.log(np.maximum(close[:, ib], 1e-12))
        mu = rolling_mean(ratio, lookback)
        sd = rolling_std(ratio, lookback)
        z = np.nan_to_num((ratio - mu) / np.maximum(sd, 1e-12), nan=0.0)
        rich = z >= entry
        cheap = z <= -entry
        weights[rich, ia] -= slot
        weights[rich, ib] += slot
        weights[cheap, ia] += slot
        weights[cheap, ib] -= slot
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def _rank_unit(close: np.ndarray, lookback: int) -> np.ndarray:
    trail = np.zeros_like(close)
    if close.shape[0] > lookback:
        trail[lookback:] = close[lookback:] / np.maximum(close[:-lookback], 1e-12) - 1.0
    order = np.argsort(np.argsort(trail, axis=1), axis=1).astype(float)
    span = max(close.shape[1] - 1, 1)
    unit = order / span * 2.0 - 1.0
    unit[:lookback] = 0.0
    return unit


def sig_ensemble(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Equal-weight blend of weak, causal signals. Inverse-vol shrinks, and never levers.

    The news leg is the sign of the already-lagged sentiment score. Turning every
    leg off leaves the book flat.
    """
    lookback = max(2, int(params["lookback"]))
    flags = (
        int(params["use_momentum"]),
        int(params["use_reversion"]),
        int(params["use_cross_section"]),
        int(params["use_news"]),
    )
    if sum(flags) == 0:
        return np.zeros_like(close)
    pieces = []
    rets = returns(close)
    if flags[0]:
        pieces.append(np.sign(np.nan_to_num(rolling_mean(rets, lookback), nan=0.0)))
    if flags[1]:
        mu = rolling_mean(close, lookback)
        sd = rolling_std(close, lookback)
        z = np.nan_to_num((close - mu) / np.maximum(sd, 1e-12), nan=0.0)
        pieces.append(np.clip(-z, -1.0, 1.0))
    if flags[2]:
        pieces.append(_rank_unit(close, lookback))
    if flags[3]:
        sentiment = np.asarray(ctx.get("sentiment"), dtype=float) if ctx.get("sentiment") is not None else None
        if sentiment is not None and sentiment.shape == close.shape:
            pieces.append(np.sign(sentiment))
    if not pieces:
        return np.zeros_like(close)
    blended = sum(pieces) / float(len(pieces))
    vol = rolling_std(rets, lookback)
    inv = 1.0 / np.maximum(np.nan_to_num(vol, nan=1.0), 1e-3)
    center = np.median(inv, axis=1, keepdims=True)
    shrink = np.clip(inv / np.maximum(center, 1e-8), 0.25, 1.0)
    shrink[:lookback] = 1.0
    weights = blended * float(sizing["name_cap"]) * 0.5 * shrink
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_news(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Follow a news spike for 1–3 bars. Hype bars are skipped, not chased.

    The sign is the polarity already stored on the bar. The event-study table
    is not an input.
    """
    del close
    sentiment = ctx["sentiment"]
    intensity = ctx["intensity"]
    hype = ctx.get("hype")
    if hype is None or np.shape(hype) != np.shape(sentiment):
        hype = np.zeros_like(sentiment)
    hold = int(params["hold_bars"])
    threshold = float(params["threshold"])
    impulse = np.zeros_like(sentiment)
    fired = (np.abs(sentiment) >= threshold) & (intensity >= 1.0) & (hype < 1.0)
    prev = np.zeros_like(fired)
    prev[1:] = fired[:-1]
    fresh = fired & ~prev
    impulse[fresh] = np.sign(sentiment[fresh]) * sizing["name_cap"] * 0.5
    held = _hold_impulses(impulse, hold)
    return _finish(held, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_contrarian(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Fade a news spike for one bar. The hold is not a gene.

    Same hype filter as the follow-the-headline family. The sign is the only change.
    Pre-registered in docs/CONTRARIAN.md. The 5-day and 24-day studies are not inputs.
    """
    del close
    sentiment = ctx["sentiment"]
    intensity = ctx["intensity"]
    hype = ctx.get("hype")
    if hype is None or np.shape(hype) != np.shape(sentiment):
        hype = np.zeros_like(sentiment)
    threshold = float(params["threshold"])
    impulse = np.zeros_like(sentiment)
    fired = (np.abs(sentiment) >= threshold) & (intensity >= 1.0) & (hype < 1.0)
    prev = np.zeros_like(fired)
    prev[1:] = fired[:-1]
    fresh = fired & ~prev
    impulse[fresh] = -np.sign(sentiment[fresh]) * sizing["name_cap"] * 0.5
    held = _hold_impulses(impulse, 1)
    return _finish(held, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def sig_context(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Trade a causal next-period forecast. Flat when no model was attached."""
    forecast = ctx.get("forecast")
    if forecast is None:
        return np.zeros_like(close)
    forecast = np.asarray(forecast, dtype=float)
    if forecast.shape != close.shape:
        return np.zeros_like(close)
    scale = float(params.get("scale", 1.0))
    raw = np.clip(forecast, -0.05, 0.05) / 0.05 * float(sizing["name_cap"]) * scale
    return _finish(raw, hours, classes, sizing["name_cap"], sizing["gross_cap"])


def stress_scale(close: np.ndarray) -> np.ndarray:
    """Cut risk when market vol is in the top quintile of the prior year. Never above 1."""
    market = returns(close).mean(axis=1)
    vol = rolling_std(market, 20)
    scale = np.ones(close.shape[0], dtype=float)
    window = 252
    for i in range(window, close.shape[0]):
        hist = vol[i - window : i]
        hist = hist[np.isfinite(hist)]
        if hist.size < 40 or not np.isfinite(vol[i]):
            continue
        if vol[i] >= np.quantile(hist, 0.80):
            scale[i] = 0.25
    return scale


def sig_cross_section(close, hours, classes, params, ctx, sizing) -> np.ndarray:
    """Long-only top slice inside each asset class. Gross is capped. No shorts, no leverage.

    A high-vol regime cuts the book to a quarter. It never scales the book up.
    """
    lookback = int(params["lookback"])
    top = float(params["top_frac"])
    trail = np.zeros_like(close)
    if close.shape[0] > lookback:
        trail[lookback:] = close[lookback:] / np.maximum(close[:-lookback], 1e-12) - 1.0
    weights = np.zeros_like(close)
    class_index: dict[str, np.ndarray] = {}
    for j, name in enumerate(classes):
        class_index.setdefault(name, []).append(j)
    class_index = {name: np.array(idx, dtype=int) for name, idx in class_index.items()}
    slot = float(sizing["name_cap"])
    for i in range(lookback, close.shape[0]):
        for idx in class_index.values():
            values = trail[i, idx]
            finite = np.isfinite(values)
            if int(finite.sum()) < 5:
                continue
            cutoff = np.quantile(values[finite], 1.0 - top)
            picked = finite & (values >= cutoff) & (values > 0)
            if not np.any(picked):
                continue
            chosen = idx[picked]
            weights[i, chosen] = slot / max(len(chosen), 1)
    weights = weights * stress_scale(close)[:, None]
    return _finish(weights, hours, classes, sizing["name_cap"], sizing["gross_cap"])


DISPATCH = {
    "trend": sig_trend,
    "mean_reversion": sig_mean_reversion,
    "momentum": sig_momentum,
    "pairs": sig_pairs,
    "lead_lag": sig_lead_lag,
    "cross_section": sig_cross_section,
    "relative_value": sig_relative_value,
    "ensemble": sig_ensemble,
    "context": sig_context,
    "opening_range_breakout": sig_opening_range_clean,
    "scheduled_event": sig_scheduled_event,
    "funding_carry": sig_funding,
    "grid_dca": sig_grid_dca,
    "social_spike": sig_social,
    "news_spike": sig_news,
    "contrarian_news": sig_contrarian,
}


@dataclass
class SignalContext:
    """Arrays the signal functions read. All of them are causal when sliced to t."""

    symbols: list[str]
    high: np.ndarray
    low: np.ndarray
    hour_utc: np.ndarray
    ny_hour: np.ndarray
    ny_date: np.ndarray
    utc_date: np.ndarray
    funding: np.ndarray
    sentiment: np.ndarray
    intensity: np.ndarray
    forecast: np.ndarray | None = None
    hype: np.ndarray | None = None

    def as_dict(self) -> dict:
        return {
            "symbols": self.symbols,
            "high": self.high,
            "low": self.low,
            "hour_utc": self.hour_utc,
            "ny_hour": self.ny_hour,
            "ny_date": self.ny_date,
            "utc_date": self.utc_date,
            "funding": self.funding,
            "sentiment": self.sentiment,
            "intensity": self.intensity,
            "forecast": self.forecast,
            "hype": self.hype,
        }


def compute_signal(
    strategy_type: str,
    params: dict,
    sizing: dict,
    risk: dict,
    close: np.ndarray,
    hours: np.ndarray,
    asset_classes: list[str],
    ctx: SignalContext,
    global_limits: dict,
) -> np.ndarray:
    """Family signal, then the sizing gene, then the risk gene.

    `risk_budget` and `gross_cap` only shrink risk. A gene cannot lever the book
    or loosen the global stop, name, or gross ceilings.
    """
    params = repair(strategy_type, params, close.shape[1])
    sizing = repair_sizing(sizing, global_limits)
    risk = repair_risk(risk, global_limits)
    applied = dict(sizing)
    applied["gross_cap"] = float(risk["gross_cap"])
    raw = DISPATCH[strategy_type](close, hours, asset_classes, params, ctx.as_dict(), applied)
    raw = raw * float(applied["risk_budget"])
    name_cap = float(applied["name_cap"])
    return cap_gross(np.clip(raw, -name_cap, name_cap), float(risk["gross_cap"]))

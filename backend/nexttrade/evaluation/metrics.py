"""Performance statistics.

Sharpe / Sortino are annualized from per-period simple returns.
The deflated Sharpe is the Bailey & López de Prado probability that the
observed Sharpe beats the expected maximum of `n_trials` null strategies.
It uses the non-annualized Sharpe; more trials lower the score.
"""

from __future__ import annotations

import math

import numpy as np

_EULER = 0.5772156649015329

# Acklam's inverse-normal approximation.
_PPF_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_PPF_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_PPF_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_PPF_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((_PPF_C[0] * q + _PPF_C[1]) * q + _PPF_C[2]) * q + _PPF_C[3]) * q + _PPF_C[4]) * q + _PPF_C[5])
            / ((((_PPF_D[0] * q + _PPF_D[1]) * q + _PPF_D[2]) * q + _PPF_D[3]) * q + 1.0)
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            (((((_PPF_C[0] * q + _PPF_C[1]) * q + _PPF_C[2]) * q + _PPF_C[3]) * q + _PPF_C[4]) * q + _PPF_C[5])
            / ((((_PPF_D[0] * q + _PPF_D[1]) * q + _PPF_D[2]) * q + _PPF_D[3]) * q + 1.0)
        )
    q = p - 0.5
    r = q * q
    return (
        (((((_PPF_A[0] * r + _PPF_A[1]) * r + _PPF_A[2]) * r + _PPF_A[3]) * r + _PPF_A[4]) * r + _PPF_A[5])
        * q
        / (((((_PPF_B[0] * r + _PPF_B[1]) * r + _PPF_B[2]) * r + _PPF_B[3]) * r + _PPF_B[4]) * r + 1.0)
    )


def _clean(returns: np.ndarray) -> np.ndarray:
    r = np.asarray(returns, dtype=float).reshape(-1)
    return r[np.isfinite(r)]


def sharpe(returns: np.ndarray, periods_per_year: float = 365.0) -> float:
    r = _clean(returns)
    if r.size < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(r) / sd * math.sqrt(periods_per_year))


def sortino(returns: np.ndarray, periods_per_year: float = 365.0) -> float:
    """Sortino vs a 0% target. Downside deviation is sqrt(mean(min(r, 0)^2))."""
    r = _clean(returns)
    if r.size < 2:
        return 0.0
    downside = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    if downside < 1e-12:
        return 0.0
    return float(np.mean(r) / downside * math.sqrt(periods_per_year))


def equity_from_returns(returns: np.ndarray, start: float = 1.0) -> np.ndarray:
    r = np.asarray(returns, dtype=float).reshape(-1)
    out = np.empty(r.size + 1, dtype=float)
    out[0] = start
    if r.size:
        out[1:] = start * np.cumprod(1.0 + r)
    return out


def max_drawdown(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=float).reshape(-1)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(peak, 1e-12)
    return float(np.max(dd))


def profit_factor(returns: np.ndarray) -> float:
    r = _clean(returns)
    gains = float(np.sum(r[r > 0]))
    losses = float(-np.sum(r[r < 0]))
    if losses < 1e-12:
        return math.inf if gains > 0 else 0.0
    return gains / losses


def win_rate(returns: np.ndarray) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    return float(np.mean(r > 0))


def pct_days_at_least(returns: np.ndarray, threshold: float) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    return float(np.mean(r >= threshold - 1e-15))


def days_at_least(returns: np.ndarray, threshold: float) -> int:
    r = _clean(returns)
    if r.size == 0:
        return 0
    return int(np.sum(r >= threshold - 1e-15))


def longest_stretch_below(returns: np.ndarray, threshold: float) -> int:
    r = _clean(returns)
    longest = 0
    current = 0
    for value in r:
        if value < threshold:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def rolling_compound(returns: np.ndarray, window: int) -> float | None:
    r = _clean(returns)
    if r.size < window or window <= 0:
        return None
    windowed = r[-window:]
    return float(np.prod(1.0 + windowed) - 1.0)


def compounded_growth(returns: np.ndarray) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    return float(np.prod(1.0 + r) - 1.0)


def compounded_annual(returns: np.ndarray, periods_per_year: float = 365.0) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return -1.0
    years = r.size / periods_per_year
    if years <= 0:
        return 0.0
    return float(growth ** (1.0 / years) - 1.0)


def target_annual(daily_target: float = 0.02, days: int = 365) -> float:
    """Compounded equivalent of hitting `daily_target` every day for `days` days."""
    return float((1.0 + daily_target) ** days - 1.0)


def aggregate_bars(returns: np.ndarray, bars_per_period: int) -> np.ndarray:
    """Compound `bars_per_period` simple returns into one return. Drops a trailing partial bucket."""
    r = np.asarray(returns, dtype=float).reshape(-1)
    n = (r.size // bars_per_period) * bars_per_period
    if n == 0:
        return np.zeros(0, dtype=float)
    grouped = r[:n].reshape(-1, bars_per_period)
    return np.prod(1.0 + grouped, axis=1) - 1.0


def _moments(returns: np.ndarray) -> tuple[float, float, float, int]:
    r = _clean(returns)
    n = int(r.size)
    if n < 4:
        return 0.0, 0.0, 3.0, n
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0, 0.0, 3.0, n
    z = (r - float(np.mean(r))) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # raw kurtosis; Gaussian is 3
    sr = float(np.mean(r) / sd)  # per-period, not annualized
    return sr, skew, kurt, n


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected maximum Sharpe under a null of zero skill, for N independent trials."""
    if n_trials <= 1 or sr_std <= 0:
        return 0.0
    p1 = min(max(1.0 - 1.0 / n_trials, 1e-12), 1.0 - 1e-12)
    p2 = min(max(1.0 - 1.0 / (n_trials * math.e), 1e-12), 1.0 - 1e-12)
    z = (1.0 - _EULER) * norm_ppf(p1) + _EULER * norm_ppf(p2)
    return float(sr_std * z)


def deflated_sharpe(returns: np.ndarray, n_trials: int) -> float:
    """Probability the true Sharpe exceeds the multiple-testing hurdle.

    Returns a value in [0, 1]. `n_trials` is the number of strategies ever tried,
    not the number still alive. Bailey & López de Prado, deflated Sharpe ratio.
    """
    sr, skew, kurt, n = _moments(returns)
    if n < 5 or n_trials < 1:
        return 0.0
    var_factor = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    var_factor = max(var_factor, 1e-8)
    sr_std = math.sqrt(var_factor / (n - 1))
    sr_star = expected_max_sharpe(max(n_trials, 1), sr_std)
    z = (sr - sr_star) / sr_std
    return float(min(1.0, max(0.0, norm_cdf(z))))


def t_stat_from_sharpe(sharpe_annual: float, n_days: int, periods_per_year: float = 252.0) -> float:
    """Approximate t-stat of an annualized Sharpe from daily observations.

    t ≈ SR_annual * sqrt(N / periods_per_year), using N-1 in the denominator
    via the same convention as `observations_for_tstat`.
    """
    if n_days < 2 or periods_per_year <= 0:
        return 0.0
    return float(sharpe_annual * math.sqrt((n_days - 1) / periods_per_year))


def observations_for_tstat(
    sharpe_annual: float,
    t_stat: float = 3.0,
    periods_per_year: float = 252.0,
) -> int | None:
    """Daily observations required for a t-stat.

    Solves SR * sqrt((N-1) / periods) = t. At t=3 this is 568 days for a
    Sharpe of 2 and 2,269 days for a Sharpe of 1 (252-day year).
    Returns None when Sharpe is not positive — there is no sample size that
    makes a non-positive Sharpe significant.
    """
    if sharpe_annual <= 1e-8 or t_stat <= 0 or periods_per_year <= 0:
        return None
    n_minus_1 = periods_per_year * (t_stat / sharpe_annual) ** 2
    return int(round(n_minus_1 + 1.0))


def collapse_candidate_paths(columns: list[np.ndarray]) -> list[np.ndarray]:
    """Drop exact duplicate paths and paths with no variance.

    Pre-registered in docs/CONTRARIAN.md. Clones and flat books were padding
    the CSCV median. This does not change the 0.20 threshold.
    """
    kept: list[np.ndarray] = []
    for column in columns:
        path = np.asarray(column, dtype=float).reshape(-1)
        if float(np.std(path)) < 1e-12:
            continue
        if any(previous.shape == path.shape and np.allclose(previous, path) for previous in kept):
            continue
        kept.append(path)
    return kept


def pbo_cscv(returns: np.ndarray, blocks: int = 8) -> float | None:
    """Probability of backtest overfitting via combinatorially symmetric CV.

    Bailey, Borwein, López de Prado, Zhu. `returns` is shaped (time, strategy),
    in the selection window only — never the untouched holdout.

    For every way to assign half the blocks to train, the strategy with the
    best train Sharpe is checked against the median test Sharpe. PBO is the
    fraction of splits where that in-sample winner lands below the test median.
    None means the sample is too short to estimate it (the capital gate then
    stays shut).
    """
    from itertools import combinations

    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        raise ValueError("returns must be (time, strategy)")
    t_len, n_strat = x.shape
    if n_strat < 2 or blocks < 2 or blocks % 2 != 0:
        return None
    size = t_len // blocks
    if size < 2:
        return None
    grouped = x[: size * blocks].reshape(blocks, size, n_strat)
    half = blocks // 2
    failures = 0
    total = 0
    for combo in combinations(range(blocks), half):
        mask = np.zeros(blocks, dtype=bool)
        mask[list(combo)] = True
        train = grouped[mask].reshape(-1, n_strat)
        test = grouped[~mask].reshape(-1, n_strat)
        train_sr = _column_sharpe(train)
        test_sr = _column_sharpe(test)
        if not np.isfinite(train_sr).any():
            continue
        best = int(np.nanargmax(train_sr))
        median = float(np.nanmedian(test_sr))
        best_test = float(test_sr[best])
        if not np.isfinite(best_test) or best_test < median:
            failures += 1
        total += 1
    if total == 0:
        return None
    return float(failures / total)


def _column_sharpe(returns: np.ndarray) -> np.ndarray:
    mu = returns.mean(axis=0)
    sd = returns.std(axis=0, ddof=1)
    out = np.zeros(returns.shape[1], dtype=float)
    np.divide(mu, sd, out=out, where=sd > 1e-12)
    return out

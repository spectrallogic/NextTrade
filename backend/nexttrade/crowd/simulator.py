"""A small heterogeneous market, used to name crowd regimes.

The trading rules are not fit here. docs/CROWD_R10.md.
"""

from __future__ import annotations

import numpy as np


def simulate(n: int = 4000, seed: int = 11) -> dict[str, np.ndarray]:
    """Retail chasers, cautious funds, momentum bots, three clocks, and a whale."""
    rng = np.random.default_rng(seed)
    returns = np.zeros(n)
    volume = np.zeros(n)
    sigma = 0.01
    last = 0.0
    for t in range(n):
        clock = t % 24
        asia = 1.0 if clock < 8 else 0.3
        europe = 1.0 if 8 <= clock < 13 else 0.3
        us = 1.0 if 13 <= clock < 21 else 0.3
        retail = 0.8 * np.tanh(last / max(sigma, 1e-4))
        funds = -0.4 * np.tanh(last / max(sigma, 1e-4))
        bots = 0.5 * np.sign(last) if abs(last) > sigma else 0.0
        regional = 0.15 * rng.normal() * (asia + europe + us) / 3.0
        whale = 0.0
        if rng.random() < 0.01:
            whale = float(rng.choice([-1.0, 1.0])) * (2.5 + rng.random())
        order = retail + funds + bots + regional + whale
        sigma = 0.008 + 0.90 * sigma + 0.08 * abs(order)
        shock = float(rng.normal())
        returns[t] = sigma * (order + 0.6 * shock)
        volume[t] = 1000.0 * (abs(order) + 0.2 * abs(shock) + 0.05)
        last = 0.7 * last + 0.3 * returns[t]
    return {"returns": returns, "volume": volume}


def stylized_facts(returns: np.ndarray, volume: np.ndarray) -> dict[str, float]:
    r = np.asarray(returns, dtype=float)
    v = np.asarray(volume, dtype=float)
    z = (r - r.mean()) / max(float(r.std()), 1e-12)
    kurtosis = float(np.mean(z ** 4))
    abs_r = np.abs(r)
    cluster = float(np.corrcoef(abs_r[1:], abs_r[:-1])[0, 1])
    link = float(np.corrcoef(abs_r, v)[0, 1])
    return {"kurtosis": kurtosis, "vol_cluster": cluster, "volume_vol": link}


def fingerprints_present(facts: dict[str, float]) -> bool:
    """Fat tails, clustered volatility, and volume that rises with moves."""
    return bool(facts["kurtosis"] > 4.0 and facts["vol_cluster"] > 0.05 and facts["volume_vol"] > 0.05)

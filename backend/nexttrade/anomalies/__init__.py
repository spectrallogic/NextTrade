"""Manipulation and tape-anomaly haircuts.

Crypto volume is only trusted from Binance, Coinbase, or Kraken. A bar tagged
with any other crypto venue is treated as more wash-prone, not as extra
information. Spoofs, pumps, and coordinated hype flatten the name. Other
anomalies cut size. Nothing here increases a position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nexttrade.features.indicators import returns, rolling_mean, rolling_std

REPUTABLE_CRYPTO_VENUES = frozenset({"binance", "coinbase", "kraken"})
REPUTABLE_TRADFI_VENUES = frozenset({"cme", "cme-proxy", "nasdaq", "nyse", "arca"})


def venue_is_reputable(venue: str, asset_class: str) -> bool:
    name = venue.strip().lower()
    if asset_class == "crypto":
        return name in REPUTABLE_CRYPTO_VENUES or name == "demo"
    return name in REPUTABLE_TRADFI_VENUES or name == "demo"


@dataclass
class AnomalyHit:
    index: int
    symbol: str
    kind: str
    action: str
    detail: str


def _z(x: np.ndarray, window: int) -> np.ndarray:
    mu = rolling_mean(x, window)
    sd = rolling_std(x, window)
    return np.nan_to_num((x - mu) / np.maximum(sd, 1e-12), nan=0.0)


def _prior_z(x: np.ndarray, window: int) -> np.ndarray:
    """Score this bar against the previous window so a spike is not in its own baseline."""
    mu = rolling_mean(x, window)
    sd = rolling_std(x, window)
    prev_mu = np.vstack([np.full(x.shape[1], np.nan), mu[:-1]])
    prev_sd = np.vstack([np.full(x.shape[1], np.nan), sd[:-1]])
    return np.nan_to_num((x - prev_mu) / np.maximum(prev_sd, 1e-12), nan=0.0)


def detect(
    symbols: list[str],
    asset_classes: list[str],
    venues: list[str],
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    prints: np.ndarray,
    imbalance: np.ndarray,
    hype: np.ndarray,
    intensity: np.ndarray,
    cooldown: int = 8,
) -> tuple[np.ndarray, list[AnomalyHit]]:
    """Return a (T, A) size multiplier in {0, 0.25, 1} and a de-duplicated log."""
    close = np.asarray(close, dtype=float)
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    volume = np.asarray(volume, dtype=float)
    prints = np.asarray(prints, dtype=float)
    imbalance = np.asarray(imbalance, dtype=float)
    hype = np.asarray(hype, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    t_len, n_assets = close.shape
    ret = returns(close)
    vol_z = _prior_z(volume, 48)
    print_z = _prior_z(prints, 48)
    bar_range = (high - low) / np.maximum(close, 1e-12)
    med_range = rolling_mean(bar_range, 48)
    med_range = np.where(np.isnan(med_range), bar_range, med_range)
    open_ = np.vstack([close[0], close[:-1]])
    upper = high - np.maximum(close, open_)
    lower = np.minimum(close, open_) - low
    wick = np.maximum(upper, lower)
    span = np.maximum(high - low, 1e-12)
    wick_ratio = wick / span
    prior_high = np.vstack([high[0], high[:-1]])
    prior_low = np.vstack([low[0], low[:-1]])
    inside_prior = (close <= prior_high) & (close >= prior_low)

    reputable = np.array([venue_is_reputable(v, c) for v, c in zip(venues, asset_classes)])
    wash_vol = np.where(reputable, 3.0, 2.0)
    wash = (vol_z > wash_vol) & (print_z > 2.2) & (bar_range < 0.45 * np.maximum(med_range, 1e-8))
    # Spoof: the book was extreme last bar, flipped, and price did not follow.
    prev_imbalance = np.vstack([np.zeros(n_assets), imbalance[:-1]])
    spoof = (np.abs(prev_imbalance) > 0.8) & (prev_imbalance * imbalance < 0) & (np.abs(ret) < 0.0015) & (np.abs(imbalance) > 0.4)
    pump = (ret > 2.5 * np.maximum(rolling_std(ret, 48), 1e-6)) & (hype >= 2.0)
    # Ret std can be nan early. nan comparison is false. Good.
    coordinated = hype >= 3.0
    stop_hunt = (wick_ratio > 0.72) & (bar_range > 2.2 * np.maximum(med_range, 1e-8)) & inside_prior
    no_news = (vol_z > 3.2) & (intensity < 0.5) & (hype < 1.0)
    basket = ret.mean(axis=1, keepdims=True)
    residual = _z(ret - basket, 48)
    corr_break = np.abs(residual) > 3.2

    multiplier = np.ones((t_len, n_assets), dtype=float)
    reduce = wash | no_news | corr_break
    flat = spoof | pump | coordinated | stop_hunt
    multiplier[reduce] = 0.25
    multiplier[flat] = 0.0

    kinds = (
        ("stop_hunt_wick", stop_hunt, "flat", "Wick took a stop zone and closed back inside the prior bar."),
        ("spoof", spoof, "flat", "Order-book imbalance flipped without a price follow-through."),
        ("pump_dump", pump, "flat", "Price spike lined up with low-credibility social pressure."),
        ("coordinated_hype", coordinated, "flat", "Several hype sources pushed the same name together."),
        ("wash_like", wash, "reduce", "High print count and volume with almost no range. Size cut."),
        ("volume_without_news", no_news, "reduce", "Volume spike with no accompanying news or social print."),
        ("correlation_break", corr_break, "reduce", "Move diverged from the rest of the book."),
    )
    hits: list[AnomalyHit] = []
    last_at = {symbol: {} for symbol in symbols}
    # Log the most recent hits by walking forward and keeping cooldown.
    for t in range(t_len):
        for j, symbol in enumerate(symbols):
            for kind, mask, action, detail in kinds:
                if not mask[t, j]:
                    continue
                previous = last_at[symbol].get(kind, -10_000)
                if t - previous < cooldown:
                    continue
                last_at[symbol][kind] = t
                venue = venues[j]
                extra = ""
                if kind == "wash_like" and not reputable[j]:
                    extra = f" Venue {venue} is not on the reputable crypto list, so the tape is discounted."
                elif asset_classes[j] == "crypto":
                    extra = f" Volume source {venue}."
                hits.append(AnomalyHit(t, symbol, kind, action, detail + extra))
    return multiplier, hits

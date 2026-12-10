"""Keyless public market data.

Crypto history comes from Binance, with Coinbase and Kraken as fallbacks.
Those are the only crypto venues this process will ask. Gold, oil, NVDA, and
TSLA go through yfinance when that optional package is installed (Apache-2.0).
Unregulated exchange volume is not requested.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nexttrade.universe import Asset

REPUTABLE_CRYPTO = ("binance", "coinbase", "kraken")


class DataError(RuntimeError):
    pass


def parse_binance_klines(rows: list[list[Any]]) -> dict[str, np.ndarray]:
    """Binance /api/v3/klines rows: [openTime, open, high, low, close, volume, ...]."""
    if not rows:
        raise DataError("empty binance response")
    return {
        "open_time": np.array([int(row[0]) for row in rows], dtype=np.int64),
        "open": np.array([float(row[1]) for row in rows], dtype=float),
        "high": np.array([float(row[2]) for row in rows], dtype=float),
        "low": np.array([float(row[3]) for row in rows], dtype=float),
        "close": np.array([float(row[4]) for row in rows], dtype=float),
        "volume": np.array([float(row[5]) for row in rows], dtype=float),
        "venue": "binance",
    }


def parse_coinbase_candles(rows: list[list[Any]]) -> dict[str, np.ndarray]:
    """Coinbase candles are [time, low, high, open, close, volume], newest first."""
    if not rows:
        raise DataError("empty coinbase response")
    ordered = list(reversed(rows))
    return {
        "open_time": np.array([int(row[0]) * 1000 for row in ordered], dtype=np.int64),
        "low": np.array([float(row[1]) for row in ordered], dtype=float),
        "high": np.array([float(row[2]) for row in ordered], dtype=float),
        "open": np.array([float(row[3]) for row in ordered], dtype=float),
        "close": np.array([float(row[4]) for row in ordered], dtype=float),
        "volume": np.array([float(row[5]) for row in ordered], dtype=float),
        "venue": "coinbase",
    }


def parse_kraken_ohlc(rows: list[list[Any]]) -> dict[str, np.ndarray]:
    """Kraken OHLC rows: [time, open, high, low, close, vwap, volume, count]."""
    if not rows:
        raise DataError("empty kraken response")
    return {
        "open_time": np.array([int(float(row[0])) * 1000 for row in rows], dtype=np.int64),
        "open": np.array([float(row[1]) for row in rows], dtype=float),
        "high": np.array([float(row[2]) for row in rows], dtype=float),
        "low": np.array([float(row[3]) for row in rows], dtype=float),
        "close": np.array([float(row[4]) for row in rows], dtype=float),
        "volume": np.array([float(row[6]) for row in rows], dtype=float),
        "venue": "kraken",
    }


def fetch_crypto_history(asset: Asset, limit: int = 500, client=None) -> dict[str, np.ndarray]:
    """Try reputable venues in order. `client` is an httpx-like object with `.get`."""
    if asset.asset_class != "crypto":
        raise DataError("crypto fetcher asked for a non-crypto asset")
    if client is None:
        import httpx

        client = httpx.Client(timeout=8.0, headers={"User-Agent": "NextTradeResearch/0.1"})
    errors: list[str] = []
    if asset.binance_symbol:
        try:
            response = client.get(
                "https://api.binance.com/api/v3/klines",
                params={"symbol": asset.binance_symbol, "interval": "1h", "limit": limit},
            )
            response.raise_for_status()
            return parse_binance_klines(response.json())
        except Exception as exc:  # network, parse, HTTP
            errors.append(f"binance: {type(exc).__name__}")
    if asset.coinbase_product:
        try:
            response = client.get(
                f"https://api.exchange.coinbase.com/products/{asset.coinbase_product}/candles",
                params={"granularity": 3600},
            )
            response.raise_for_status()
            return parse_coinbase_candles(response.json())
        except Exception as exc:
            errors.append(f"coinbase: {type(exc).__name__}")
    if asset.kraken_pair:
        try:
            response = client.get(
                "https://api.kraken.com/0/public/OHLC",
                params={"pair": asset.kraken_pair, "interval": 60},
            )
            response.raise_for_status()
            payload = response.json()
            result = payload.get("result", {})
            rows = next(value for key, value in result.items() if key != "last")
            return parse_kraken_ohlc(rows)
        except Exception as exc:
            errors.append(f"kraken: {type(exc).__name__}")
    raise DataError("no reputable crypto venue responded: " + "; ".join(errors))


def fetch_yfinance_history(asset: Asset, period: str = "120d", interval: str = "1h") -> dict[str, np.ndarray]:
    """Optional. yfinance is Apache-2.0 and is not installed by default."""
    if not asset.yfinance_symbol:
        raise DataError(f"{asset.symbol} has no yfinance symbol")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataError("yfinance is not installed") from exc
    frame = yf.download(
        asset.yfinance_symbol,
        period=period,
        interval=interval,
        progress=False,
        threads=False,
        auto_adjust=False,
    )
    if frame is None or len(frame) == 0:
        raise DataError(f"yfinance returned no rows for {asset.symbol}")
    # yfinance column layout differs by version; prefer the first level name.
    def col(name: str) -> np.ndarray:
        if name in frame.columns:
            series = frame[name]
        else:
            matches = [c for c in frame.columns if str(c).lower().startswith(name.lower())]
            if not matches:
                raise DataError(f"missing {name}")
            series = frame[matches[0]]
        values = np.asarray(series, dtype=float).reshape(-1)
        return values

    venue = "cme-proxy" if asset.asset_class == "commodity" else "nasdaq"
    return {
        "open": col("Open"),
        "high": col("High"),
        "low": col("Low"),
        "close": col("Close"),
        "volume": col("Volume") if "Volume" in getattr(frame, "columns", []) else np.ones(len(frame)),
        "venue": venue,
    }

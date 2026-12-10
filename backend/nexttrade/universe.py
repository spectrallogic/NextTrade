"""Tradable universe. Add an Asset here to extend the desk."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    symbol: str
    asset_class: str  # crypto | commodity | equity
    name: str
    binance_symbol: str | None = None
    coinbase_product: str | None = None
    kraken_pair: str | None = None
    yfinance_symbol: str | None = None


UNIVERSE: tuple[Asset, ...] = (
    Asset("BTC-USD", "crypto", "Bitcoin", "BTCUSDT", "BTC-USD", "XBTUSD"),
    Asset("ETH-USD", "crypto", "Ethereum", "ETHUSDT", "ETH-USD", "ETHUSD"),
    Asset("SOL-USD", "crypto", "Solana", "SOLUSDT", "SOL-USD", "SOLUSD"),
    Asset("DOGE-USD", "crypto", "Dogecoin", "DOGEUSDT", "DOGE-USD", "XDGUSD"),
    Asset("GC=F", "commodity", "Gold", yfinance_symbol="GC=F"),
    Asset("CL=F", "commodity", "WTI crude", yfinance_symbol="CL=F"),
    Asset("NVDA", "equity", "NVIDIA", yfinance_symbol="NVDA"),
    Asset("TSLA", "equity", "Tesla", yfinance_symbol="TSLA"),
)

SYMBOLS: tuple[str, ...] = tuple(asset.symbol for asset in UNIVERSE)
CLASS_BY_SYMBOL: dict[str, str] = {asset.symbol: asset.asset_class for asset in UNIVERSE}
NAME_BY_SYMBOL: dict[str, str] = {asset.symbol: asset.name for asset in UNIVERSE}


def asset_by_symbol(symbol: str) -> Asset:
    for asset in UNIVERSE:
        if asset.symbol == symbol:
            return asset
    raise KeyError(symbol)

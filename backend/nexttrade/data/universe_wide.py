"""Broad free-data universe.

The S&P 500 names are whatever the current public constituent file lists.
That is survivorship-biased: companies that left the index are missing.
Crypto is a current liquid list, not a point-in-time set of listings.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

from nexttrade.universe import Asset

SURVIVORSHIP_NOTE = (
    "Equity names are the current S&P 500 constituent list plus a fixed set of "
    "liquid ETFs. Companies that were removed from the index are absent, so "
    "results on this panel are survivorship-biased and are not a point-in-time "
    "backtest. Crypto is a current liquid universe; delisted pairs are missing. "
    "Futures are continuous Yahoo contracts, which embed a roll the desk does not model."
)

ETFS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "VEA", "VWO", "EFA", "EEM",
    "TLT", "IEF", "SHY", "HYG", "LQD", "TIP", "GLD", "SLV", "USO", "UNG",
    "DBA", "CPER", "PDBC", "VNQ", "XLF", "XLK", "XLE", "XLV", "XLI", "XLY",
    "XLP", "XLU", "XLB", "XLRE", "XLC", "SMH", "IBB", "KRE", "ARKK", "MTUM",
)

COMMODITIES: tuple[tuple[str, str], ...] = (
    ("GC=F", "Gold"),
    ("SI=F", "Silver"),
    ("CL=F", "WTI crude"),
    ("HG=F", "Copper"),
    ("NG=F", "Natural gas"),
    ("PL=F", "Platinum"),
    ("PA=F", "Palladium"),
    ("ZC=F", "Corn"),
    ("ZS=F", "Soybeans"),
    ("ZW=F", "Wheat"),
    ("KC=F", "Coffee"),
    ("CT=F", "Cotton"),
    ("SB=F", "Sugar"),
)

FX: tuple[tuple[str, str], ...] = (
    ("EURUSD=X", "Euro"),
    ("GBPUSD=X", "Sterling"),
    ("USDJPY=X", "Yen"),
    ("AUDUSD=X", "Aussie"),
    ("USDCHF=X", "Swiss franc"),
    ("USDCAD=X", "Canadian dollar"),
    ("NZDUSD=X", "Kiwi"),
)

# Current liquid USD pairs. Delistings are not reconstructed.
CRYPTO: tuple[tuple[str, str, str], ...] = (
    ("BTC-USD", "Bitcoin", "BTC-USD"),
    ("ETH-USD", "Ethereum", "ETH-USD"),
    ("SOL-USD", "Solana", "SOL-USD"),
    ("DOGE-USD", "Dogecoin", "DOGE-USD"),
    ("XRP-USD", "XRP", "XRP-USD"),
    ("ADA-USD", "Cardano", "ADA-USD"),
    ("AVAX-USD", "Avalanche", "AVAX-USD"),
    ("LINK-USD", "Chainlink", "LINK-USD"),
    ("LTC-USD", "Litecoin", "LTC-USD"),
    ("BCH-USD", "Bitcoin Cash", "BCH-USD"),
    ("DOT-USD", "Polkadot", "DOT-USD"),
    ("ATOM-USD", "Cosmos", "ATOM-USD"),
    ("UNI-USD", "Uniswap", "UNI7083-USD"),
    ("XLM-USD", "Stellar", "XLM-USD"),
    ("ETC-USD", "Ethereum Classic", "ETC-USD"),
    ("NEAR-USD", "NEAR", "NEAR-USD"),
    ("APT-USD", "Aptos", "APT-USD"),
    ("ARB-USD", "Arbitrum", "ARB-USD"),
    ("OP-USD", "Optimism", "OP-USD"),
    ("FIL-USD", "Filecoin", "FIL-USD"),
    ("ICP-USD", "Internet Computer", "ICP-USD"),
    ("HBAR-USD", "Hedera", "HBAR-USD"),
    ("VET-USD", "VeChain", "VET-USD"),
    ("ALGO-USD", "Algorand", "ALGO-USD"),
    ("AAVE-USD", "Aave", "AAVE-USD"),
    ("INJ-USD", "Injective", "INJ-USD"),
    ("SUI-USD", "Sui", "SUI-USD"),
    ("SEI-USD", "Sei", "SEI-USD"),
    ("TIA-USD", "Celestia", "TIA-USD"),
    ("GRT-USD", "The Graph", "GRT-USD"),
    ("SAND-USD", "The Sandbox", "SAND-USD"),
    ("MANA-USD", "Decentraland", "MANA-USD"),
    ("AXS-USD", "Axie Infinity", "AXS-USD"),
    ("EOS-USD", "EOS", "EOS-USD"),
    ("FTM-USD", "Fantom", "FTM-USD"),
    ("RUNE-USD", "THORChain", "RUNE-USD"),
    ("THETA-USD", "Theta", "THETA-USD"),
    ("XTZ-USD", "Tezos", "XTZ-USD"),
    ("FLOW-USD", "Flow", "FLOW-USD"),
    ("SNX-USD", "Synthetix", "SNX-USD"),
)

# The always-on paper loop marks and trades only this liquid slice.
# Research still sees the full panel.
PAPER_SUBSET: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "GLD", "SLV", "USO",
    "TLT", "HYG", "EEM", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
    "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD",
)

CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
)

# Used when the constituent file cannot be fetched. Still survivorship-biased.
FALLBACK_STOCKS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "JPM",
    "TSLA", "UNH", "XOM", "V", "MA", "COST", "HD", "PG", "JNJ", "ABBV",
    "NFLX", "BAC", "CRM", "KO", "PEP", "WMT", "CVX", "MRK", "AMD", "ORCL",
    "ACN", "LIN", "MCD", "CSCO", "ADBE", "IBM", "GE", "CAT", "NOW", "DIS",
    "INTC", "QCOM", "TXN", "AMAT", "BKNG", "ISRG", "TMO", "SPGI", "PFE", "BA",
)


@dataclass(frozen=True)
class Spec:
    symbol: str
    asset_class: str
    name: str
    venue: str
    coinbase: str | None = None


def parse_constituents_csv(text: str) -> list[str]:
    rows = csv.DictReader(io.StringIO(text))
    symbols = []
    for row in rows:
        symbol = (row.get("Symbol") or row.get("symbol") or "").strip().replace(".", "-")
        if symbol:
            symbols.append(symbol)
    return symbols


def fetch_constituents(client=None) -> tuple[list[str], str]:
    """Return (symbols, source). Source is 'current-constituents-file' or 'fallback-list'."""
    try:
        if client is None:
            import httpx

            client = httpx.Client(timeout=20.0, headers={"User-Agent": "NextTradeResearch/0.1"})
        response = client.get(CONSTITUENTS_URL)
        response.raise_for_status()
        symbols = parse_constituents_csv(response.text)
        if len(symbols) >= 100:
            return symbols, "current-constituents-file"
    except Exception:
        pass
    return list(FALLBACK_STOCKS), "fallback-list"


def build_specs(stocks: list[str]) -> list[Spec]:
    specs: list[Spec] = []
    seen: set[str] = set()

    def add(spec: Spec) -> None:
        if spec.symbol in seen:
            return
        seen.add(spec.symbol)
        specs.append(spec)

    for symbol in stocks:
        add(Spec(symbol, "equity", symbol, "yahoo"))
    for symbol in ETFS:
        add(Spec(symbol, "etf", symbol, "yahoo"))
    for symbol, name in COMMODITIES:
        add(Spec(symbol, "commodity", name, "yahoo"))
    for symbol, name in FX:
        add(Spec(symbol, "fx", name, "yahoo-fx"))
    for symbol, name, coinbase in CRYPTO:
        add(Spec(symbol, "crypto", name, "yahoo-composite", coinbase))
    return specs


def paper_mask(symbols: list[str]) -> list[bool]:
    wanted = set(PAPER_SUBSET)
    return [symbol in wanted for symbol in symbols]


def as_asset(spec: Spec) -> Asset:
    return Asset(
        spec.symbol,
        "crypto" if spec.asset_class == "crypto" else spec.asset_class,
        spec.name,
        coinbase_product=spec.coinbase,
        yfinance_symbol=spec.symbol,
    )

"""Map a post to assets, including indirect links (a handle, not just a ticker)."""

from __future__ import annotations

HANDLE_LINKS: dict[str, tuple[str, ...]] = {
    "elonmusk": ("TSLA", "DOGE-USD"),
    "federalreserve": ("GC=F",),
    "fedwatch": ("GC=F",),
    "opecsecretariat": ("CL=F",),
    "opec": ("CL=F",),
    "nvidia": ("NVDA",),
    "coindesk": ("BTC-USD", "ETH-USD"),
}

# Longer phrases first so "real yield" wins over a bare "gold" later in the same text.
KEYWORD_LINKS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("elon", "musk"), ("TSLA", "DOGE-USD")),
    (("fomc", "powell", "federal reserve", "rate cut", "rate hike", "real yield"), ("GC=F",)),
    (("opec", "crude", "brent", "oil supply", "wti"), ("CL=F",)),
    (("blackwell", "gpu", "cuda", "nvidia", "ai chip", "semiconductor"), ("NVDA",)),
    (("dogecoin", "doge"), ("DOGE-USD",)),
    (("bitcoin", "btc"), ("BTC-USD",)),
    (("ethereum", "eth"), ("ETH-USD",)),
    (("solana", "sol"), ("SOL-USD",)),
    (("tesla", "tsla"), ("TSLA",)),
    (("bullion", "gold"), ("GC=F",)),
)


def link_post(text: str, handle: str | None = None, universe: tuple[str, ...] | None = None) -> list[str]:
    """Return linked symbols. Handle links apply even when the text never names the ticker."""
    found: list[str] = []
    if handle:
        key = handle.strip().lstrip("@").lower()
        for symbol in HANDLE_LINKS.get(key, ()):
            if universe is None or symbol in universe:
                found.append(symbol)
    lowered = text.lower()
    for phrases, symbols in KEYWORD_LINKS:
        if any(phrase in lowered for phrase in phrases):
            for symbol in symbols:
                if universe is not None and symbol not in universe:
                    continue
                if symbol not in found:
                    found.append(symbol)
    return found

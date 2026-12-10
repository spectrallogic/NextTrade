"""Point-in-time S&P 500 membership from a public MIT-licensed history.

The file is Farrell Aultman's `sp500` repository: daily constituent snapshots
back to 1996. We never use a snapshot dated after the bar. Names that Yahoo
no longer lists are still absent, so a residual survivorship bias remains.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PIT_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
PIT_NOTE = (
    "Equity membership follows a public point-in-time S&P 500 file (MIT, snapshots "
    "since 1996). A name is tradable only on dates it was in that file. Companies "
    "that no longer have a Yahoo price series are still missing, so some bias remains. "
    "ETFs, futures, FX, and crypto are not in that file."
)


def parse_pit_csv(text: str) -> list[tuple[int, set[str]]]:
    rows: list[tuple[int, set[str]]] = []
    for line in text.splitlines():
        if not line or line.lower().startswith("date"):
            continue
        date, _, rest = line.partition(",")
        parts = date.strip().split("-")
        if len(parts) != 3:
            continue
        try:
            key = int(parts[0]) * 10000 + int(parts[1]) * 100 + int(parts[2])
        except ValueError:
            continue
        body = rest.strip().strip('"')
        tickers = set()
        for raw in body.split(","):
            symbol = raw.strip().replace(".", "-")
            if symbol:
                tickers.add(symbol)
        if tickers:
            rows.append((key, tickers))
    rows.sort(key=lambda item: item[0])
    return rows


def tickers_between(rows: list[tuple[int, set[str]]], start: int) -> list[str]:
    found: set[str] = set()
    for day, names in rows:
        if day < start:
            continue
        found.update(names)
    return sorted(found)


def membership_mask(
    bar_dates: np.ndarray,
    symbols: list[str],
    asset_classes: list[str],
    rows: list[tuple[int, set[str]]],
) -> np.ndarray:
    """1 if the name may be traded that day. Equities need a snapshot on or before the bar."""
    mask = np.ones((len(bar_dates), len(symbols)), dtype=float)
    if not rows:
        return mask
    cursor = 0
    current: set[str] = set()
    asof: list[set[str]] = []
    for day in bar_dates:
        while cursor < len(rows) and rows[cursor][0] <= int(day):
            current = rows[cursor][1]
            cursor += 1
        asof.append(current)
    for j, (symbol, asset_class) in enumerate(zip(symbols, asset_classes)):
        if asset_class != "equity":
            continue
        for i, members in enumerate(asof):
            if symbol not in members:
                mask[i, j] = 0.0
    return mask


def load_pit_rows(cache: Path | None = None, client=None) -> list[tuple[int, set[str]]]:
    path = cache or Path("data/cache/sp500_pit.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ""
    if path.exists() and path.stat().st_size > 1000:
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        import httpx

        own = client is None
        if own:
            client = httpx.Client(timeout=60.0, headers={"User-Agent": "NextTradeResearch/0.1"})
        try:
            response = client.get(PIT_URL)
            response.raise_for_status()
            text = response.text
            path.write_text(text, encoding="utf-8")
        except Exception:
            return []
        finally:
            if own:
                client.close()
    return parse_pit_csv(text)

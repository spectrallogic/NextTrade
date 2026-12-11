"""Free FINRA short-volume files and Yahoo prices. Missing files stay missing."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

UTC = timezone.utc
NAMES = ("SPY", "QQQ", "NVDA", "TSLA", "AMD", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "IWM", "XLE", "GLD", "USO", "SMH")
DAY_CACHE = Path("data/cache/finra_sv")
PRICE_CACHE = Path("data/cache/shortvol_px")
CNMS_START = 20180801
FIRST = datetime(2009, 8, 3)
LAST = datetime(2026, 12, 10)


def parse_short_file(text: str, wanted: set[str]) -> dict[str, tuple[float, float]]:
    """Short volume and total volume by header name. Older files omit the exempt column."""
    lines = text.splitlines()
    if not lines:
        return {}
    header = lines[0].split("|")
    try:
        symbol_at = header.index("Symbol")
        short_at = header.index("ShortVolume")
        total_at = header.index("TotalVolume")
    except ValueError:
        return {}
    found: dict[str, tuple[float, float]] = {}
    for line in lines[1:]:
        parts = line.split("|")
        if len(parts) <= max(symbol_at, short_at, total_at):
            continue
        symbol = parts[symbol_at]
        if symbol not in wanted:
            continue
        try:
            short_volume = float(parts[short_at])
            total = float(parts[total_at])
        except ValueError:
            continue
        if total <= 0:
            continue
        previous = found.get(symbol)
        if previous is None:
            found[symbol] = (short_volume, total)
        else:
            found[symbol] = (previous[0] + short_volume, previous[1] + total)
    return found


def weekdays() -> list[str]:
    day = FIRST
    out = []
    while day <= LAST:
        if day.weekday() < 5:
            out.append(day.strftime("%Y%m%d"))
        day += timedelta(days=1)
    return out


def ratios() -> dict[str, dict[int, float]]:
    """Symbol to date to short/total. Consolidated file from 2018-08-01, facility sum before."""
    _fill_days()
    out: dict[str, dict[int, float]] = {symbol: {} for symbol in NAMES}
    if not DAY_CACHE.exists():
        return out
    for path in DAY_CACHE.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        day = int(path.stem)
        for symbol, value in (payload.get("rows") or {}).items():
            if symbol in out:
                out[symbol][day] = float(value)
    return out


def prices() -> dict[str, dict[int, float]]:
    """Daily closes for the frozen names, SPY, and ^VIX. Cached. No network when the cache is full."""
    frames = {}
    for symbol in (*NAMES, "^VIX"):
        frames[symbol] = _price(symbol)
    return frames


def _price(symbol: str) -> dict[int, float]:
    safe = symbol.replace("^", "idx_")
    path = PRICE_CACHE / f"{safe}.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload:
                return {int(day): float(value) for day, value in payload.items()}
        except Exception:
            pass
    frame = _yahoo(symbol)
    if not frame:
        return {}
    try:
        PRICE_CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({str(day): value for day, value in frame.items()}), encoding="utf-8")
    except Exception:
        pass
    return frame


def _yahoo(symbol: str) -> dict[int, float]:
    import httpx

    from nexttrade.data.history import parse_yahoo_chart

    token = symbol.replace("^", "%5E")
    start = int(datetime(2009, 7, 1, tzinfo=UTC).timestamp())
    stop = int(datetime(2026, 12, 11, tzinfo=UTC).timestamp())
    try:
        response = httpx.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{token}",
            params={"interval": "1d", "period1": start, "period2": stop},
            timeout=30.0,
            headers={"User-Agent": "Mozilla/5.0 NextTradeResearch/0.1"},
        )
    except Exception:
        return {}
    if response.status_code != 200:
        return {}
    try:
        parsed = parse_yahoo_chart(response.json())
    except Exception:
        return {}
    if not parsed:
        return {}
    out: dict[int, float] = {}
    for day, close in zip(parsed["date"], parsed["close"]):
        out[int(day)] = float(close)
    return out


def _fill_days() -> None:
    import httpx
    from concurrent.futures import ThreadPoolExecutor, as_completed

    DAY_CACHE.mkdir(parents=True, exist_ok=True)
    pending = [day for day in weekdays() if not (DAY_CACHE / f"{day}.json").exists()]
    if not pending:
        return
    wanted = set(NAMES)

    def one(day: str) -> None:
        prefixes = ("CNMS",) if int(day) >= CNMS_START else ("FNSQ", "FNYX")
        summed: dict[str, tuple[float, float]] = {}
        saw_file = False
        saw_error = False
        with httpx.Client(timeout=25.0, headers={"User-Agent": "NextTradeResearch/0.1"}) as client:
            for prefix in prefixes:
                status, text = _fetch_text(client, prefix, day)
                if status == "ok" and text:
                    saw_file = True
                    for symbol, pair in parse_short_file(text, wanted).items():
                        previous = summed.get(symbol)
                        summed[symbol] = pair if previous is None else (previous[0] + pair[0], previous[1] + pair[1])
                elif status == "error":
                    saw_error = True
        if saw_error and not saw_file:
            return
        rows = {symbol: short / total for symbol, (short, total) in summed.items() if total > 0}
        (DAY_CACHE / f"{day}.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(one, day) for day in pending]
        done = 0
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 400 == 0 and not os.environ.get("GITHUB_ACTIONS"):
                print(f"finra_days {done}/{len(pending)}", flush=True)


def _fetch_text(client, prefix: str, day: str) -> tuple[str, str | None]:
    url = f"https://cdn.finra.org/equity/regsho/daily/{prefix}shvol{day}.txt"
    for _attempt in range(3):
        try:
            response = client.get(url)
        except Exception:
            continue
        if response.status_code == 200 and response.text.startswith("Date|"):
            return "ok", response.text
        if response.status_code in {403, 404}:
            return "missing", None
    return "error", None

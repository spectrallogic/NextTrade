"""Keyless daily history, cached as parquet under data/cache (gitignored).

Yahoo's chart endpoint is the bulk source because it is keyless and covers
stocks, ETFs, futures, FX, and crypto. Binance is attempted for crypto and
often returns HTTP 451 from US networks, including GitHub-hosted runners;
Coinbase and Kraken are the reputable fallbacks. Yahoo crypto volume is a
composite and is not treated as a single-venue print.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from nexttrade.data import Market, hour_index_of
from nexttrade.data.universe_wide import (
    SURVIVORSHIP_NOTE,
    Spec,
    build_specs,
    fetch_constituents,
    paper_mask,
)

CACHE_DIR = Path("data/cache")
UTC = timezone.utc


def cache_dir() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def parse_yahoo_chart(payload: dict) -> dict[str, np.ndarray] | None:
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        return None
    block = result[0]
    stamps = block.get("timestamp") or []
    quote = ((block.get("indicators") or {}).get("quote") or [{}])[0]
    if not stamps:
        return None
    dates, opens, highs, lows, closes, volumes, raw_stamps = [], [], [], [], [], [], []
    for i, stamp in enumerate(stamps):
        close = _at(quote.get("close"), i)
        if close is None or close <= 0:
            continue
        moment = datetime.fromtimestamp(int(stamp), tz=UTC)
        dates.append(moment.year * 10000 + moment.month * 100 + moment.day)
        opens.append(_at(quote.get("open"), i) or close)
        highs.append(_at(quote.get("high"), i) or close)
        lows.append(_at(quote.get("low"), i) or close)
        closes.append(close)
        volumes.append(_at(quote.get("volume"), i) or 0.0)
        raw_stamps.append(int(stamp))
    if not closes:
        return None
    return {
        "date": np.array(dates, dtype=np.int64),
        "stamp": np.array(raw_stamps, dtype=np.int64),
        "open": np.array(opens, dtype=np.float64),
        "high": np.array(highs, dtype=np.float64),
        "low": np.array(lows, dtype=np.float64),
        "close": np.array(closes, dtype=np.float64),
        "volume": np.array(volumes, dtype=np.float64),
    }


def _at(values, index: int):
    if not values or index >= len(values):
        return None
    value = values[index]
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def fetch_yahoo(symbol: str, interval: str = "1d", range_: str = "10y", client=None) -> dict[str, np.ndarray] | None:
    import httpx

    own = client is None
    if own:
        client = httpx.Client(timeout=25.0, headers={"User-Agent": "Mozilla/5.0 NextTradeResearch/0.1"})
    try:
        for attempt in range(4):
            response = client.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                params={"interval": interval, "range": range_},
            )
            if response.status_code == 200:
                return parse_yahoo_chart(response.json())
            if response.status_code not in {429, 500, 502, 503}:
                return None
            time.sleep(0.8 * (attempt + 1))
        return None
    except Exception:
        return None
    finally:
        if own:
            client.close()


def _cache_path(symbol: str) -> Path:
    safe = symbol.replace("/", "_").replace("=", "_")
    return cache_dir() / f"{safe}.parquet"


def _write_frame(path: Path, frame: dict[str, np.ndarray]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({key: pa.array(value) for key, value in frame.items()})
    pq.write_table(table, path)


def _read_frame(path: Path) -> dict[str, np.ndarray] | None:
    import pyarrow.parquet as pq

    if not path.exists():
        return None
    table = pq.read_table(path)
    return {name: table.column(name).to_numpy() for name in table.column_names}


def load_or_fetch(spec: Spec, refresh: bool = False) -> dict[str, np.ndarray] | None:
    path = _cache_path(spec.symbol)
    if not refresh:
        cached = _read_frame(path)
        if cached is not None and len(cached.get("close", [])) >= 30:
            return cached
    frame = fetch_yahoo(spec.symbol)
    if frame is None or len(frame["close"]) < 30:
        return _read_frame(path)
    _write_frame(path, frame)
    return frame


def fetch_panel(specs: list[Spec], workers: int = 8, refresh: bool = False) -> tuple[list[Spec], dict[str, dict[str, np.ndarray]], list[str]]:
    kept: list[Spec] = []
    frames: dict[str, dict[str, np.ndarray]] = {}
    failed: list[str] = []

    def one(spec: Spec):
        return spec, load_or_fetch(spec, refresh=refresh)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, spec) for spec in specs]
        for future in as_completed(futures):
            spec, frame = future.result()
            if frame is None:
                failed.append(spec.symbol)
                continue
            frames[spec.symbol] = frame
            kept.append(spec)
    kept.sort(key=lambda spec: specs.index(spec))
    return kept, frames, failed


def _ffill_with_mask(values: np.ndarray, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward-fill prices. Do not back-fill. Tradable is 1 only on real prints."""
    n = len(origin)
    filled = np.full(n, np.nan)
    tradable = np.zeros(n, dtype=np.float64)
    filled[:] = origin
    valid = np.isfinite(origin)
    if not valid.any():
        return filled, tradable
    first = int(np.argmax(valid))
    anchor = float(origin[first])
    last = anchor
    for i in range(first, n):
        if valid[i]:
            last = float(origin[i])
            tradable[i] = 1.0
        filled[i] = last
    filled[:first] = anchor
    return filled, tradable


def align_frames(specs: list[Spec], frames: dict[str, dict[str, np.ndarray]]) -> tuple[Market, dict]:
    """Align on the SPY calendar when SPY is present, else the densest series.

    Missing prints stay untradable. Prices are forward-filled only, never
    back-filled, so a later listing cannot leak into earlier dates.
    """
    anchor = "SPY" if "SPY" in frames else max(frames, key=lambda key: len(frames[key]["date"]))
    dates = list(dict.fromkeys(int(d) for d in frames[anchor]["date"]))
    dates.sort()
    index = {day: i for i, day in enumerate(dates)}
    n = len(dates)
    n_assets = len(specs)
    close = np.full((n, n_assets), np.nan)
    open_ = np.full((n, n_assets), np.nan)
    high = np.full((n, n_assets), np.nan)
    low = np.full((n, n_assets), np.nan)
    volume = np.zeros((n, n_assets))
    tradable = np.zeros((n, n_assets))
    for j, spec in enumerate(specs):
        frame = frames[spec.symbol]
        raw_close = np.full(n, np.nan)
        raw_open = np.full(n, np.nan)
        raw_high = np.full(n, np.nan)
        raw_low = np.full(n, np.nan)
        for k, day in enumerate(frame["date"]):
            slot = index.get(int(day))
            if slot is None:
                continue
            raw_close[slot] = frame["close"][k]
            raw_open[slot] = frame["open"][k]
            raw_high[slot] = frame["high"][k]
            raw_low[slot] = frame["low"][k]
            volume[slot, j] = frame["volume"][k]
        close[:, j], tradable[:, j] = _ffill_with_mask(raw_close, raw_close)
        open_[:, j], _ = _ffill_with_mask(raw_open, raw_open)
        high[:, j], _ = _ffill_with_mask(raw_high, raw_high)
        low[:, j], _ = _ffill_with_mask(raw_low, raw_low)
    # A bar at 21:00 UTC sits after the US cash close and is one hour-index per session.
    hour_index = np.array(
        [hour_index_of(datetime(day // 10000, (day // 100) % 100, day % 100, 21, tzinfo=UTC)) for day in dates],
        dtype=np.int64,
    )
    market = Market(
        symbols=[spec.symbol for spec in specs],
        names=[spec.name for spec in specs],
        asset_classes=[spec.asset_class for spec in specs],
        venues=[spec.venue for spec in specs],
        hour_index=hour_index,
        open=open_,
        high=np.maximum(high, np.maximum(open_, close)),
        low=np.minimum(low, np.minimum(open_, close)),
        close=close,
        volume=volume,
        prints=np.maximum(volume, 0.0),
        imbalance=np.zeros((n, n_assets)),
        funding=np.zeros((n, n_assets)),
        events=[],
        tradable=tradable,
    )
    classes: dict[str, int] = {}
    for spec in specs:
        classes[spec.asset_class] = classes.get(spec.asset_class, 0) + 1
    meta = {
        "anchor": anchor,
        "bars": n,
        "symbols": len(specs),
        "by_class": classes,
        "start": str(dates[0]) if dates else "",
        "end": str(dates[-1]) if dates else "",
        "survivorship": SURVIVORSHIP_NOTE,
        "paper_subset": [spec.symbol for spec in specs if spec.symbol in set(paper_mask(market.symbols) and [])],
    }
    meta["paper_subset"] = [symbol for symbol, flag in zip(market.symbols, paper_mask(market.symbols)) if flag]
    meta["intraday_note"] = (
        "Hourly bars are fetched only for the paper subset, where Yahoo exposes them "
        "for free (about 60 days). They are cached and are not mixed into the daily "
        "walk-forward, which is the book the gates and milestones use."
    )
    return market, meta


def load_real_market(refresh: bool = False, client=None) -> tuple[Market, dict]:
    from nexttrade.data.membership import PIT_NOTE, load_pit_rows, membership_mask, tickers_between

    pit = load_pit_rows()
    if pit:
        stocks = tickers_between(pit, 20140101)
        source = "point-in-time"
    else:
        stocks, source = fetch_constituents(client)
        pit = []
    specs = build_specs(stocks)
    kept, frames, failed = fetch_panel(specs, refresh=refresh)
    if len(kept) < 20:
        raise RuntimeError(f"real-data panel is too small ({len(kept)} symbols). Failures: {failed[:12]}")
    market, meta = align_frames(kept, frames)
    if pit:
        mask = membership_mask(market.utc_date, market.symbols, market.asset_classes, pit)
        if market.tradable is None:
            market.tradable = mask
        else:
            market.tradable = market.tradable * mask
        meta["survivorship"] = PIT_NOTE
        meta["pit_snapshots"] = len(pit)
    meta["constituent_source"] = source
    meta["failed"] = failed[:40]
    meta["failed_count"] = len(failed)
    meta["price_source"] = "yahoo-chart"
    meta["crypto_venue_note"] = (
        "Crypto prices in the broad panel come from Yahoo's composite series because "
        "Binance public REST returns HTTP 451 from this network and from typical US "
        "GitHub runners. Coinbase and Kraken remain the reputable fallbacks in the "
        "single-name fetcher. Composite crypto volume is not treated as exchange-clean."
    )
    _ = time.time
    return market, meta


def fetch_coinbase_candles(product: str, granularity: int = 3600, days: int = 180) -> dict[str, np.ndarray] | None:
    """Paginate Coinbase's public candles. 300 rows per call, no key. Cached."""
    from datetime import timedelta

    import httpx

    cache = cache_dir() / f"coinbase_{granularity}_{product.replace('-', '_')}.parquet"
    cached = _read_frame(cache)
    minimum = 24 * 20 if granularity >= 3600 else 96 * 10
    if cached is not None and len(cached.get("close", [])) >= minimum:
        return cached
    end = datetime.now(UTC)
    start = end - timedelta(days=days)
    step = timedelta(seconds=granularity * 290)
    rows: list[list] = []
    cursor = start
    try:
        with httpx.Client(timeout=20.0, headers={"User-Agent": "NextTradeResearch/0.1"}) as client:
            while cursor < end:
                chunk_end = min(end, cursor + step)
                response = client.get(
                    f"https://api.exchange.coinbase.com/products/{product}/candles",
                    params={
                        "granularity": granularity,
                        "start": cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "end": chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                )
                if response.status_code != 200:
                    break
                batch = response.json()
                if not isinstance(batch, list) or not batch:
                    cursor = chunk_end
                    continue
                rows.extend(batch)
                cursor = chunk_end
    except Exception:
        return cached
    if len(rows) < minimum:
        return cached
    frame = _coinbase_frame(rows)
    if frame is None:
        return cached
    _write_frame(cache, frame)
    return frame


def fetch_coinbase_hourly(product: str, days: int = 360) -> dict[str, np.ndarray] | None:
    """Hourly Coinbase candles. Default window is about a year, cached after the first pull."""
    return fetch_coinbase_candles(product, granularity=3600, days=days)


def _coinbase_frame(rows: list[list]) -> dict[str, np.ndarray] | None:
    # Coinbase rows are [time, low, high, open, close, volume], newest first.
    rows.sort(key=lambda item: item[0])
    deduped = []
    seen = set()
    for row in rows:
        stamp = int(row[0])
        if stamp in seen:
            continue
        seen.add(stamp)
        deduped.append(row)
    times = [int(row[0]) for row in deduped]
    return {
        "time": np.array(times, dtype=np.int64),
        "low": np.array([float(row[1]) for row in deduped]),
        "high": np.array([float(row[2]) for row in deduped]),
        "open": np.array([float(row[3]) for row in deduped]),
        "close": np.array([float(row[4]) for row in deduped]),
        "volume": np.array([float(row[5]) for row in deduped]),
    }


def intraday_crypto_market(products: list[tuple[str, str]] | None = None) -> Market | None:
    """Hourly Coinbase panel for a handful of USD books. Not mixed into the daily gates."""
    books = products or (
        ("BTC-USD", "Bitcoin"),
        ("ETH-USD", "Ethereum"),
        ("SOL-USD", "Solana"),
        ("DOGE-USD", "Dogecoin"),
        ("LTC-USD", "Litecoin"),
        ("LINK-USD", "Chainlink"),
    )
    frames = []
    for product, name in books:
        frame = fetch_coinbase_hourly(product)
        if frame is not None:
            frames.append((product, name, frame))
    if len(frames) < 2:
        return None
    # Inner join on hour timestamps so a missing hour is not filled from the future.
    common = set(frames[0][2]["time"].tolist())
    for _, _, frame in frames[1:]:
        common &= set(frame["time"].tolist())
    hours = sorted(common)
    if len(hours) < 24 * 50:
        return None
    index = {stamp: i for i, stamp in enumerate(hours)}
    n = len(hours)
    n_assets = len(frames)
    close = np.zeros((n, n_assets))
    open_ = np.zeros((n, n_assets))
    high = np.zeros((n, n_assets))
    low = np.zeros((n, n_assets))
    volume = np.zeros((n, n_assets))
    for j, (_, _, frame) in enumerate(frames):
        for k, stamp in enumerate(frame["time"]):
            slot = index.get(int(stamp))
            if slot is None:
                continue
            close[slot, j] = frame["close"][k]
            open_[slot, j] = frame["open"][k]
            high[slot, j] = frame["high"][k]
            low[slot, j] = frame["low"][k]
            volume[slot, j] = frame["volume"][k]
    hour_index = np.array([int(stamp // 3600) for stamp in hours], dtype=np.int64)
    return Market(
        symbols=[product for product, _, _ in frames],
        names=[name for _, name, _ in frames],
        asset_classes=["crypto"] * n_assets,
        venues=["coinbase"] * n_assets,
        hour_index=hour_index,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        prints=volume,
        imbalance=np.zeros((n, n_assets)),
        funding=np.zeros((n, n_assets)),
        events=[],
    )


EQUITY_HOURLY: tuple[tuple[str, str, str], ...] = (
    ("SPY", "SPY", "etf"),
    ("QQQ", "QQQ", "etf"),
    ("NVDA", "NVIDIA", "equity"),
    ("TSLA", "Tesla", "equity"),
    ("AMD", "AMD", "equity"),
    ("SMH", "Semiconductors", "etf"),
    ("GLD", "Gold ETF", "etf"),
    ("USO", "Oil ETF", "etf"),
    ("XLE", "Energy", "etf"),
)


def fetch_yahoo_hourly(symbol: str) -> dict[str, np.ndarray] | None:
    """Yahoo hourly bars. 730 days is the free window that endpoint actually returns."""
    cache = cache_dir() / f"hourly730_{symbol.replace('=', '_')}.parquet"
    cached = _read_frame(cache)
    if cached is not None and "stamp" in cached and len(cached["close"]) >= 200:
        return cached
    frame = fetch_yahoo(symbol, interval="1h", range_="730d")
    if frame is None or "stamp" not in frame or len(frame["close"]) < 200:
        return cached
    _write_frame(cache, frame)
    return frame


def _market_from_stamped(frames: list[tuple[str, str, str, dict]], min_bars: int, venue: str, bucket: int = 3600) -> Market | None:
    """Inner-join candles on a time bucket so a gap is not filled from the future."""
    if len(frames) < 2:
        return None
    keys = []
    for _, _, _, frame in frames:
        stamp = frame.get("stamp", frame.get("time"))
        keys.append({int(value) // bucket for value in stamp})
    common = set.intersection(*keys)
    ordered = sorted(common)
    if len(ordered) < min_bars:
        return None
    index = {stamp: i for i, stamp in enumerate(ordered)}
    n = len(ordered)
    n_assets = len(frames)
    close = np.zeros((n, n_assets))
    open_ = np.zeros((n, n_assets))
    high = np.zeros((n, n_assets))
    low = np.zeros((n, n_assets))
    volume = np.zeros((n, n_assets))
    for j, (_, _, _, frame) in enumerate(frames):
        stamp = frame.get("stamp", frame.get("time"))
        for k, raw in enumerate(stamp):
            slot = index.get(int(raw) // bucket)
            if slot is None:
                continue
            close[slot, j] = frame["close"][k]
            open_[slot, j] = frame["open"][k]
            high[slot, j] = frame["high"][k]
            low[slot, j] = frame["low"][k]
            volume[slot, j] = frame["volume"][k]
    hour_index = np.array([int(stamp * bucket // 3600) for stamp in ordered], dtype=np.int64)
    return Market(
        symbols=[symbol for symbol, _, _, _ in frames],
        names=[name for _, name, _, _ in frames],
        asset_classes=[asset_class for _, _, asset_class, _ in frames],
        venues=[venue] * n_assets,
        hour_index=hour_index,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        prints=volume,
        imbalance=np.zeros((n, n_assets)),
        funding=np.zeros((n, n_assets)),
        events=[],
    )


def intraday_equity_market() -> Market | None:
    """Hourly Yahoo bars for the focus equities and ETFs. Not mixed into the daily book."""
    frames = []
    for symbol, name, asset_class in EQUITY_HOURLY:
        frame = fetch_yahoo_hourly(symbol)
        if frame is not None:
            frames.append((symbol, name, asset_class, frame))
    return _market_from_stamped(frames, min_bars=200, venue="yahoo", bucket=3600)


def intraday_crypto_15m() -> Market | None:
    """15-minute Coinbase bars. Same gates as the hourly book when the window is long enough."""
    books = (
        ("BTC-USD", "Bitcoin"),
        ("ETH-USD", "Ethereum"),
        ("SOL-USD", "Solana"),
        ("DOGE-USD", "Dogecoin"),
    )
    frames = []
    for product, name in books:
        frame = fetch_coinbase_candles(product, granularity=900, days=90)
        if frame is None:
            continue
        stamped = dict(frame)
        stamped["stamp"] = frame["time"]
        frames.append((product, name, "crypto", stamped))
    return _market_from_stamped(frames, min_bars=96 * 15, venue="coinbase", bucket=900)


def fetch_intraday_subset(symbols: list[str]) -> int:
    """Cache hourly bars for the paper subset. Returns the number of symbols stored."""
    stored = 0
    for symbol in symbols:
        frame = fetch_yahoo(symbol, interval="1h", range_="60d")
        if frame is None:
            continue
        _write_frame(cache_dir() / f"intraday_{symbol.replace('=', '_')}.parquet", frame)
        stored += 1
    return stored

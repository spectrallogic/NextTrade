"""Free feeds for the crowd tests. Missing files stay missing."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

UTC = timezone.utc
FINRA_CACHE = Path("data/cache/finra_short.json")
WED_CACHE = Path("data/cache/gdelt_wednesday")
BTC_CACHE = Path("data/cache/btc_h11_hourly.parquet")
SHORT_NAMES = ("SPY", "QQQ", "NVDA", "TSLA", "AMD", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "IWM", "XLE", "GLD", "USO", "SMH")
CASCADE = ("BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "GC=F", "CL=F", "TSLA", "NVDA", "AMD", "GLD", "USO", "SMH", "XLE")


def wednesday_dates() -> list[str]:
    """Wednesday grid from 2016-01-06, kept only once a 20-file past exists for the holdout."""
    day = datetime(2016, 1, 6)
    stop = datetime(2024, 6, 26)
    keep_from = datetime(2023, 6, 1)
    out = []
    while day <= stop:
        if day >= keep_from:
            out.append(day.strftime("%Y%m%d"))
        day += timedelta(days=7)
    return out


def short_ratios() -> dict[str, dict[int, float]]:
    if FINRA_CACHE.exists():
        try:
            payload = json.loads(FINRA_CACHE.read_text(encoding="utf-8"))
            return {symbol: {int(day): float(value) for day, value in series.items()} for symbol, series in payload.items()}
        except Exception:
            pass
    try:
        payload = _fetch_finra()
    except Exception:
        return {}
    try:
        FINRA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        FINRA_CACHE.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass
    return {symbol: {int(day): float(value) for day, value in series.items()} for symbol, series in payload.items()}


def _fetch_finra() -> dict[str, dict[str, float]]:
    import httpx
    from concurrent.futures import ThreadPoolExecutor, as_completed

    wanted = set(SHORT_NAMES)
    start = datetime(2021, 12, 1)
    stop = datetime(2024, 6, 28)
    days = []
    cursor = start
    while cursor <= stop:
        if cursor.weekday() < 5:
            days.append(cursor.strftime("%Y%m%d"))
        cursor += timedelta(days=1)
    found: dict[str, dict[str, float]] = {symbol: {} for symbol in SHORT_NAMES}

    def one(day: str) -> dict[str, float]:
        url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day}.txt"
        try:
            response = httpx.get(url, timeout=20.0, headers={"User-Agent": "NextTradeResearch/0.1"})
        except Exception:
            return {}
        if response.status_code != 200:
            return {}
        rows = {}
        for line in response.text.splitlines()[1:]:
            parts = line.split("|")
            if len(parts) < 5 or parts[1] not in wanted:
                continue
            try:
                short_volume = float(parts[2])
                total = float(parts[4])
            except ValueError:
                continue
            if total <= 0:
                continue
            rows[parts[1]] = short_volume / total
        return rows

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(one, day): day for day in days}
        for future in as_completed(futures):
            day = futures[future]
            try:
                rows = future.result()
            except Exception:
                continue
            for symbol, ratio in rows.items():
                found[symbol][day] = ratio
    return found


def wednesday_counts() -> dict[str, list[tuple[int, int, float]]]:
    cache = Path("data/cache/gdelt_wednesday_counts.json")
    if cache.exists():
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            return {symbol: [tuple(row) for row in rows] for symbol, rows in payload.items()}
        except Exception:
            pass
    try:
        payload = _fetch_wednesday_counts()
    except Exception:
        return {}
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass
    return {symbol: [tuple(row) for row in rows] for symbol, rows in payload.items()}


def _fetch_wednesday_counts() -> dict[str, list[list]]:
    import httpx

    from nexttrade.data.archives import count_focus_rows

    out: dict[str, list[list]] = {}
    with httpx.Client(timeout=40.0, follow_redirects=True, headers={"User-Agent": "NextTradeResearch/0.1"}) as client:
        for day in wednesday_dates():
            url = f"https://data.gdeltproject.org/events/{day}.export.CSV.zip"
            try:
                response = client.get(url)
            except Exception:
                continue
            if response.status_code != 200:
                continue
            try:
                import zipfile
                from io import BytesIO

                with zipfile.ZipFile(BytesIO(response.content)) as bundle:
                    text = bundle.read(bundle.namelist()[0]).decode("latin1", errors="replace")
                counts = count_focus_rows(text)
            except Exception:
                continue
            for symbol, (count, tone) in counts.items():
                if symbol not in CASCADE:
                    continue
                out.setdefault(symbol, []).append([int(day), int(count), float(tone)])
    for symbol in out:
        out[symbol].sort()
    return out


def asia_btc_and_us() -> tuple[list[tuple[int, float]], dict[int, float]]:
    """Fade a large Asia-session bitcoin move into the next US session of SPY and QQQ."""
    btc = _btc_hours()
    spy = _yahoo_hours("SPY")
    qqq = _yahoo_hours("QQQ")
    if btc is None or spy is None or qqq is None:
        return [], {}
    # day -> list of (hour, ret) 
    asia: dict[int, float] = {}
    us_spy: dict[int, float] = {}
    us_qqq: dict[int, float] = {}
    _session_return(btc, 0, 8, asia)
    _session_return(spy, 13, 21, us_spy)
    _session_return(qqq, 13, 21, us_qqq)
    from nexttrade.evaluation.costs import cost_for

    equity_cost = 2.0 * float(cost_for("equity").one_way) * 0.05
    episodes: list[tuple[int, float]] = []
    by_date: dict[int, float] = {}
    for day, move in asia.items():
        if abs(move) <= 0.02 or day not in us_spy or day not in us_qqq:
            continue
        sign = -1 if move > 0.0 else 1
        basket = 0.5 * (us_spy[day] + us_qqq[day])
        value = sign * 0.05 * basket - equity_cost
        episodes.append((day, value))
        by_date[day] = value
    return episodes, by_date


def _session_return(frame: dict[str, np.ndarray], start_hour: int, end_hour: int, dest: dict[int, float]) -> None:
    stamps = frame["stamp"]
    close = frame["close"]
    buckets: dict[int, list[tuple[int, float]]] = {}
    for stamp, price in zip(stamps, close):
        moment = datetime.fromtimestamp(int(stamp), tz=UTC)
        if not (start_hour <= moment.hour < end_hour):
            continue
        day = moment.year * 10000 + moment.month * 100 + moment.day
        buckets.setdefault(day, []).append((moment.hour, float(price)))
    for day, rows in buckets.items():
        rows.sort()
        if len(rows) < 2 or rows[0][1] <= 0:
            continue
        dest[day] = rows[-1][1] / rows[0][1] - 1.0


def _btc_hours() -> dict[str, np.ndarray] | None:
    if BTC_CACHE.exists():
        return _read_parquet(BTC_CACHE)
    try:
        from nexttrade.data.history import fetch_coinbase_candles

        # A dedicated window. The long cache starts in late 2025 and does not cover the holdout.
        frame = _coinbase_range("BTC-USD", datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 7, 5, tzinfo=UTC))
    except Exception:
        return None
    if frame is None:
        return None
    frame["stamp"] = frame["time"]
    try:
        from nexttrade.data.history import _write_frame

        BTC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _write_frame(BTC_CACHE, {"stamp": frame["stamp"], "close": frame["close"]})
    except Exception:
        pass
    return {"stamp": frame["stamp"], "close": frame["close"]}


def _coinbase_range(product: str, start: datetime, end: datetime) -> dict[str, np.ndarray] | None:
    import httpx

    rows: list[list] = []
    cursor = start
    with httpx.Client(timeout=20.0, headers={"User-Agent": "NextTradeResearch/0.1"}) as client:
        while cursor < end:
            chunk_end = min(end, cursor + timedelta(hours=290))
            response = client.get(
                f"https://api.exchange.coinbase.com/products/{product}/candles",
                params={
                    "granularity": 3600,
                    "start": cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end": chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            if response.status_code != 200:
                break
            batch = response.json()
            if isinstance(batch, list):
                rows.extend(batch)
            cursor = chunk_end
            time.sleep(0.05)
    if len(rows) < 24:
        return None
    rows.sort(key=lambda item: item[0])
    seen = set()
    deduped = []
    for row in rows:
        stamp = int(row[0])
        if stamp in seen:
            continue
        seen.add(stamp)
        deduped.append(row)
    return {
        "time": np.array([int(row[0]) for row in deduped], dtype=np.int64),
        "close": np.array([float(row[4]) for row in deduped]),
    }


def _yahoo_hours(symbol: str) -> dict[str, np.ndarray] | None:
    path = Path("data/cache") / f"hourly730_{symbol}.parquet"
    frame = _read_parquet(path)
    if frame is not None and "stamp" in frame and int(frame["stamp"].min()) <= 1705400000:
        return frame
    try:
        from nexttrade.data.history import fetch_yahoo_hourly

        return fetch_yahoo_hourly(symbol)
    except Exception:
        return frame


def _read_parquet(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        return {name: table.column(name).to_numpy() for name in table.column_names}
    except Exception:
        return None


def panel_tape() -> dict:
    """Display readings from caches already on disk. Not a scored test."""
    out = {
        "short_ratio": None,
        "short_vs_median": None,
        "article_z": None,
        "hype_share": None,
        "duplicate_share": None,
        "correction_mentions": None,
        "tone_dispersion": None,
        "false_vs_true": "not scored; no free labeled false-news tape",
    }
    ratios = short_ratios() if FINRA_CACHE.exists() else {}
    latest = []
    versus = []
    for series in ratios.values():
        days = sorted(series)
        if len(days) < 20:
            continue
        hist = [series[day] for day in days[-61:-1]]
        if not hist:
            continue
        last = float(series[days[-1]])
        median = float(np.median(hist))
        latest.append(last)
        if median > 0:
            versus.append(last / median)
    if latest:
        out["short_ratio"] = float(np.median(latest))
    if versus:
        out["short_vs_median"] = float(np.median(versus))
    counts = wednesday_counts() if Path("data/cache/gdelt_wednesday_counts.json").exists() else {}
    zscores = []
    for rows in counts.values():
        if len(rows) < 21:
            continue
        prior = [float(row[1]) for row in rows[-21:-1]]
        center = sum(prior) / len(prior)
        variance = sum((value - center) ** 2 for value in prior) / len(prior)
        spread = variance ** 0.5
        zscores.append(0.0 if spread < 1e-9 else (float(rows[-1][1]) - center) / spread)
    if zscores:
        out["article_z"] = float(np.median(zscores))
    tape = _monday_tape_reading()
    out.update(tape)
    return out


def _monday_tape_reading() -> dict:
    """Hype, duplicate titles, and correction words on the existing Monday file cache."""
    folder = Path("data/cache/gdelt_week")
    empty = {"hype_share": None, "duplicate_share": None, "correction_mentions": None, "tone_dispersion": None}
    if not folder.exists():
        return empty
    from collections import Counter

    from nexttrade.data.news import lexicon_polarity

    titles: list[str] = []
    tones: list[float] = []
    hype = 0
    corrections = 0
    rows = 0
    markers = ("correct", "retract", "clarif")
    for path in folder.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            title = " ".join(str(item.get("title") or "").lower().split())
            if not title:
                continue
            rows += 1
            titles.append(title[:80])
            try:
                tones.append(float(item.get("polarity")))
            except (TypeError, ValueError):
                pass
            _tone, hyped = lexicon_polarity(title)
            hype += int(bool(hyped))
            if any(word in title for word in markers):
                corrections += 1
    if rows == 0:
        return empty
    counts = Counter(titles)
    duplicated = sum(count for count in counts.values() if count >= 2)
    center = sum(tones) / len(tones) if tones else 0.0
    variance = sum((tone - center) ** 2 for tone in tones) / len(tones) if tones else 0.0
    return {
        "hype_share": hype / rows,
        "duplicate_share": duplicated / rows,
        "correction_mentions": corrections,
        "tone_dispersion": variance ** 0.5,
    }


def form4_readings() -> dict:
    """Counts and, when one XML parses, the latest open-market code. Not a backtest."""
    cache = Path("data/cache/form4_readings.json")
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    import httpx

    ciks = {"TSLA": "0001318605", "NVDA": "0001045810", "AMD": "0000002488"}
    out = {"missing": ["13F bulk holdings", "labeled on-chain whale transfers"], "names": {}}
    headers = {"User-Agent": "NextTradeResearch/0.1 (local paper research)", "Accept": "application/json"}
    try:
        with httpx.Client(timeout=20.0, headers=headers, follow_redirects=True) as client:
            for symbol, cik in ciks.items():
                response = client.get(f"https://data.sec.gov/submissions/CIK{cik}.json")
                time.sleep(0.15)
                if response.status_code != 200:
                    out["names"][symbol] = {"filings": None, "last_code": None}
                    continue
                recent = response.json().get("filings", {}).get("recent") or {}
                forms = recent.get("form") or []
                accessions = recent.get("accessionNumber") or []
                count = sum(1 for form in forms if form == "4")
                code = None
                for form, accession in zip(forms, accessions):
                    if form == "4":
                        code = _one_form4_code(client, cik, accession)
                        break
                out["names"][symbol] = {"filings": count, "last_code": code}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out), encoding="utf-8")
    except Exception:
        out["error"] = "unavailable"
    return out


def _one_form4_code(client, cik: str, accession: str) -> str | None:
    acc = accession.replace("-", "")
    index = client.get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/index.json")
    time.sleep(0.15)
    if index.status_code != 200:
        return None
    name = ""
    for doc in ((index.json().get("directory") or {}).get("item") or []):
        label = str(doc.get("name") or "")
        if label.endswith(".xml") and "primary_doc" not in label:
            name = label
            break
    if not name:
        return None
    body = client.get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{name}")
    time.sleep(0.15)
    if body.status_code != 200:
        return None
    text = body.text
    for token in ("P", "S", "A", "D"):
        if f"<transactionCode>{token}</transactionCode>" in text:
            return token
    return None

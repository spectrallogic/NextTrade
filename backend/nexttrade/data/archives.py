"""Years of free, leakage-safe headlines. Rules are fixed in docs/CONTRARIAN.md.

GDELT 1.0 daily files every seven days, SEC 8-K text, and Hacker News story
titles. Google News and Reddit are not fetched. The public job never calls
this module because NEXTTRADE_NEWS=0.
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

UTC = timezone.utc
GDELT_DIR = Path("data/cache/gdelt_week")
EDGAR_CACHE = Path("data/cache/edgar_8k.json")
HN_CACHE = Path("data/cache/hn_stories.json")
UA_SEC = "NextTradeResearch/0.1 (local paper research)"

# Whole words only. Tags are the primary names; expand_symbols adds the indirect edges.
_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:TESLA|ELON|MUSK)\b"), ("TSLA",)),
    (re.compile(r"\bNVIDIA\b"), ("NVDA",)),
    (re.compile(r"\b(?:BITCOIN|BTC)\b"), ("BTC-USD",)),
    (re.compile(r"\bETHEREUM\b"), ("ETH-USD",)),
    (re.compile(r"\b(?:DOGECOIN|DOGE)\b"), ("DOGE-USD",)),
    (re.compile(r"\bSOLANA\b"), ("SOL-USD",)),
    (re.compile(r"\b(?:CRUDE|OPEC|WTI)\b"), ("CL=F",)),
    (re.compile(r"\b(?:BULLION|GOLD PRICE)\b"), ("GC=F",)),
)

EDGAR_TICKERS: dict[str, tuple[str, ...]] = {
    "TSLA": ("TSLA",),
    "NVDA": ("NVDA",),
    "AMD": ("AMD",),
    "AVGO": ("AVGO",),
    "XOM": ("XOM", "XLE", "CL=F", "USO"),
    "CVX": ("CVX", "XLE", "CL=F", "USO"),
}

HN_QUERIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nvidia", ("NVDA",)),
    ("tesla", ("TSLA",)),
    ("bitcoin", ("BTC-USD",)),
    ("ethereum", ("ETH-USD",)),
    ("dogecoin", ("DOGE-USD",)),
    ("crude oil", ("CL=F",)),
    ("gold price", ("GC=F",)),
)

_TAG = re.compile(r"<[^>]+>")


def weekly_gdelt_dates() -> list[str]:
    """Every seventh day from 2016-01-04 through 2026-11-30, as YYYYMMDD."""
    day = datetime(2016, 1, 4)
    stop = datetime(2026, 11, 30)
    out = []
    while day <= stop:
        out.append(day.strftime("%Y%m%d"))
        day += timedelta(days=7)
    return out


def count_focus_rows(text: str) -> dict[str, tuple[int, float]]:
    """Uncapped article counts and mean polarity. The 15-row cap is for the other tape."""
    buckets: dict[str, list[float]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 36:
            continue
        blob = f"{parts[6]} {parts[16]} {parts[-1]}".upper()
        try:
            tone = float(parts[34])
        except ValueError:
            continue
        if abs(tone) < 0.5:
            continue
        matched = False
        for pattern, tags in _RULES:
            if pattern.search(blob):
                matched = True
                for tag in tags:
                    buckets.setdefault(tag, []).append(max(-1.0, min(1.0, tone / 10.0)))
        if not matched:
            continue
    return {
        symbol: (len(tones), float(sum(tones) / len(tones)) if tones else 0.0)
        for symbol, tones in buckets.items()
    }


def parse_gdelt_day(text: str, file_date: str) -> list[dict]:
    """Keep focus rows. Seen-date is the file date, not SQLDATE."""
    buckets: dict[str, list[tuple[float, dict]]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 36:
            continue
        blob = f"{parts[6]} {parts[16]} {parts[-1]}".upper()
        try:
            tone = float(parts[34])
        except ValueError:
            continue
        if abs(tone) < 0.5:
            continue
        symbols: list[str] = []
        for pattern, tags in _RULES:
            if pattern.search(blob):
                for tag in tags:
                    if tag not in symbols:
                        symbols.append(tag)
        if not symbols:
            continue
        polarity = float(max(-1.0, min(1.0, tone / 10.0)))
        item = {
            "seen": f"{file_date[:4]}-{file_date[4:6]}-{file_date[6:8]}T12:00:00+00:00",
            "title": f"{parts[6]} {parts[16]}".strip()[:240],
            "url": parts[-1][:300],
            "source": "gdelt_export",
            "symbols": symbols,
            "polarity": polarity,
            "hype": False,
        }
        for symbol in symbols:
            buckets.setdefault(symbol, []).append((abs(tone), item))
    kept: list[dict] = []
    seen_urls: set[str] = set()
    for rows in buckets.values():
        rows.sort(key=lambda pair: pair[0], reverse=True)
        for _, item in rows[:15]:
            key = item["url"] or item["title"]
            if key in seen_urls:
                continue
            seen_urls.add(key)
            kept.append(item)
    return kept


def holdout_gdelt_dates() -> list[str]:
    """Thursday files, three days after each round-5 file. Never requested in that run."""
    day = datetime(2016, 1, 7)
    stop = datetime(2026, 12, 3)
    out = []
    while day <= stop:
        out.append(day.strftime("%Y%m%d"))
        day += timedelta(days=7)
    return out


def load_gdelt_weekly() -> tuple[list[dict], str]:
    return _load_gdelt_dates(weekly_gdelt_dates(), GDELT_DIR)


def load_gdelt_holdout() -> tuple[list[dict], str]:
    return _load_gdelt_dates(holdout_gdelt_dates(), Path("data/cache/gdelt_holdout"))


def _load_gdelt_dates(dates: list[str], folder: Path) -> tuple[list[dict], str]:
    folder.mkdir(parents=True, exist_ok=True)
    missing = [day for day in dates if not (folder / f"{day}.json").exists()]
    if missing:
        _fetch_gdelt_days(missing, folder)
    items: list[dict] = []
    have = 0
    for day in dates:
        path = folder / f"{day}.json"
        if not path.exists():
            continue
        have += 1
        try:
            items.extend(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return items, f"files_{have}_of_{len(dates)}"


def _fetch_gdelt_days(days: list[str], folder: Path | None = None) -> None:
    import httpx
    from concurrent.futures import ThreadPoolExecutor, as_completed

    folder = GDELT_DIR if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)

    def one(day: str) -> None:
        path = folder / f"{day}.json"
        url = f"https://data.gdeltproject.org/events/{day}.export.CSV.zip"
        for attempt in range(3):
            try:
                response = httpx.get(
                    url,
                    timeout=40.0,
                    follow_redirects=True,
                    headers={"User-Agent": "NextTradeResearch/0.1"},
                )
            except Exception:
                time.sleep(2 * (attempt + 1))
                continue
            if response.status_code == 404:
                path.write_text("[]", encoding="utf-8")
                return
            if response.status_code != 200:
                time.sleep(2 * (attempt + 1))
                continue
            try:
                with zipfile.ZipFile(BytesIO(response.content)) as bundle:
                    name = bundle.namelist()[0]
                    text = bundle.read(name).decode("latin1", errors="replace")
                hits = parse_gdelt_day(text, day)
            except Exception:
                return
            path.write_text(json.dumps(hits), encoding="utf-8")
            return

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one, day) for day in days]
        for future in as_completed(futures):
            future.result()


def _strip_html(raw: str) -> str:
    text = _TAG.sub(" ", raw)
    return " ".join(text.split())[:4000]


def load_edgar() -> tuple[list[dict], str]:
    if EDGAR_CACHE.exists():
        try:
            payload = json.loads(EDGAR_CACHE.read_text(encoding="utf-8"))
            if payload.get("items"):
                return list(payload["items"]), str(payload.get("status") or "cached")
        except Exception:
            pass
    try:
        items, status = _fetch_edgar()
    except Exception as exc:
        return [], type(exc).__name__
    try:
        EDGAR_CACHE.parent.mkdir(parents=True, exist_ok=True)
        EDGAR_CACHE.write_text(json.dumps({"status": status, "items": items}), encoding="utf-8")
    except Exception:
        pass
    return items, status


def _fetch_edgar() -> tuple[list[dict], str]:
    import httpx

    from nexttrade.data.news import lexicon_polarity

    headers = {"User-Agent": UA_SEC, "Accept": "application/json"}
    items: list[dict] = []
    with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
        tickers = client.get("https://www.sec.gov/files/company_tickers.json")
        tickers.raise_for_status()
        cik_of = {}
        for row in tickers.json().values():
            symbol = str(row.get("ticker") or "").upper()
            if symbol in EDGAR_TICKERS:
                cik_of[symbol] = str(int(row["cik_str"])).zfill(10)
        for symbol, cik in cik_of.items():
            filings = _edgar_filings(client, cik)
            filings = [row for row in filings if row["form"] == "8-K" and row["filingDate"] >= "2016-01-01"]
            filings = filings[:180]
            tags = list(EDGAR_TICKERS[symbol])
            for row in filings:
                text = _edgar_text(client, cik, row)
                tone, _hype = lexicon_polarity(text)
                if abs(tone) < 0.05:
                    continue
                seen = row.get("acceptanceDateTime") or f"{row['filingDate']}T21:00:00+00:00"
                if seen.endswith("Z"):
                    seen = seen[:-1] + "+00:00"
                items.append(
                    {
                        "seen": seen,
                        "title": text[:180],
                        "url": row.get("url") or "",
                        "source": "edgar",
                        "symbols": tags,
                        "polarity": float(tone),
                        "hype": False,
                    }
                )
                time.sleep(0.12)
    return items, f"filings_{len(items)}"


def _edgar_filings(client, cik: str) -> list[dict]:
    response = client.get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    time.sleep(0.12)
    if response.status_code != 200:
        return []
    payload = response.json()
    rows = _rows_from_recent(payload.get("filings", {}).get("recent") or {})
    for extra in payload.get("filings", {}).get("files") or []:
        name = extra.get("name")
        if not name:
            continue
        more = client.get(f"https://data.sec.gov/submissions/{name}")
        time.sleep(0.12)
        if more.status_code != 200:
            continue
        rows.extend(_rows_from_recent(more.json()))
    return rows


def _rows_from_recent(recent: dict) -> list[dict]:
    forms = recent.get("form") or []
    out = []
    for i, form in enumerate(forms):
        out.append(
            {
                "form": form,
                "filingDate": (recent.get("filingDate") or [""])[i],
                "acceptanceDateTime": (recent.get("acceptanceDateTime") or [""])[i],
                "accession": (recent.get("accessionNumber") or [""])[i],
                "primary": (recent.get("primaryDocument") or [""])[i],
            }
        )
    return out


def _edgar_text(client, cik: str, row: dict) -> str:
    accession = str(row.get("accession") or "").replace("-", "")
    if not accession:
        return ""
    index = client.get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/index.json")
    time.sleep(0.12)
    name = row.get("primary") or ""
    if index.status_code == 200:
        docs = ((index.json().get("directory") or {}).get("item") or [])
        for doc in docs:
            label = f"{doc.get('name', '')} {doc.get('description', '')}".upper()
            if "99.1" in label or "PRESS" in label:
                name = doc.get("name") or name
                break
    if not name:
        return ""
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{name}"
    row["url"] = url
    body = client.get(url)
    time.sleep(0.12)
    if body.status_code != 200:
        return ""
    return _strip_html(body.text)


def load_hn() -> tuple[list[dict], str]:
    if HN_CACHE.exists():
        try:
            payload = json.loads(HN_CACHE.read_text(encoding="utf-8"))
            if payload.get("items"):
                return list(payload["items"]), "cached"
        except Exception:
            pass
    try:
        items = _fetch_hn()
    except Exception as exc:
        return [], type(exc).__name__
    try:
        HN_CACHE.parent.mkdir(parents=True, exist_ok=True)
        HN_CACHE.write_text(json.dumps({"items": items}), encoding="utf-8")
    except Exception:
        pass
    return items, f"stories_{len(items)}"


def _fetch_hn() -> list[dict]:
    import httpx

    from nexttrade.data.news import lexicon_polarity

    items: list[dict] = []
    with httpx.Client(timeout=20.0, headers={"User-Agent": "NextTradeResearch/0.1"}) as client:
        for query, symbols in HN_QUERIES:
            for page in range(5):
                response = client.get(
                    "https://hn.algolia.com/api/v1/search_by_date",
                    params={"query": query, "tags": "story", "hitsPerPage": 50, "page": page},
                )
                if response.status_code != 200:
                    break
                hits = (response.json().get("hits") or [])
                if not hits:
                    break
                for hit in hits:
                    title = str(hit.get("title") or "").strip()
                    created = str(hit.get("created_at") or "")
                    if not title or not created:
                        continue
                    if created.endswith("Z"):
                        created = created[:-1] + "+00:00"
                    tone, hype = lexicon_polarity(title)
                    if abs(tone) < 0.05:
                        continue
                    items.append(
                        {
                            "seen": created,
                            "title": title[:240],
                            "url": f"https://news.ycombinator.com/item?id={hit.get('objectID')}",
                            "source": "hn",
                            "symbols": list(symbols),
                            "polarity": float(tone),
                            "hype": bool(hype),
                        }
                    )
                time.sleep(0.3)
    return items


def load_archives() -> tuple[list[dict], dict]:
    """GDELT weekly files, EDGAR 8-Ks, and HN titles. Empty when news is off."""
    from nexttrade.data.news import news_enabled

    if not news_enabled():
        return [], {"gdelt_export": "off", "edgar": "off", "hn": "off"}
    gdelt, gdelt_status = load_gdelt_weekly()
    edgar, edgar_status = load_edgar()
    hn, hn_status = load_hn()
    return gdelt + edgar + hn, {
        "gdelt_export": gdelt_status,
        "edgar": edgar_status,
        "hn": hn_status,
        "gdelt_rows": len(gdelt),
        "edgar_rows": len(edgar),
        "hn_rows": len(hn),
    }

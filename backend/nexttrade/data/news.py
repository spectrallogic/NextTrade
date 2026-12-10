"""Free headlines for the focus names, visible only on a later bar.

GDELT DOC 2.0 is the historical source. It covers about three months and asks
for one request every five seconds, so a 429 stops the rest of the GDELT
pull. Yahoo Finance and CoinDesk RSS add the current tape. Google News is
not used: its feed is limited to personal, non-commercial use.

A headline timestamped on date D can enter the signal on the first session
whose date is strictly after D. The signal then earns the bar after that, so
it cannot collect D's own close-to-close return.

Polarity is FinBERT and bge-small when NEXTTRADE_NEWS=1 and the weights load.
Otherwise a small lexicon is the score. The public job sets NEXTTRADE_NEWS=0
and does not download weights. The event-study table is descriptive. The
sign of the trade is the polarity known at publication, not the forward return.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np

from nexttrade.model import STATIC_LINKS
from nexttrade.sentiment.linker import link_post
from nexttrade.sentiment.scoring import Event

UTC = timezone.utc
CACHE = Path("data/cache/news_headlines.json")
MOTIVE_PATH = Path(__file__).with_name("motive_sha256.txt")
MOTIVE_END = datetime(2026, 12, 10, 23, 59, tzinfo=UTC)

# Query, symbols the query is already about. link_post and STATIC_LINKS add the rest.
QUERIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bitcoin OR BTC", ("BTC-USD",)),
    ("ethereum", ("ETH-USD",)),
    ("solana crypto", ("SOL-USD",)),
    ('dogecoin OR "elon musk"', ("DOGE-USD", "TSLA")),
    ("gold price OR bullion", ("GC=F", "GLD")),
    ('"crude oil" OR OPEC OR WTI', ("CL=F", "USO", "XLE")),
    ("nvidia OR semiconductor", ("NVDA", "AMD", "SMH")),
)

RSS_FEEDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD&region=US&lang=en-US", ("BTC-USD",)),
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=ETH-USD&region=US&lang=en-US", ("ETH-USD",)),
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=TSLA&region=US&lang=en-US", ("TSLA", "DOGE-USD")),
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA&region=US&lang=en-US", ("NVDA", "AMD", "SMH")),
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=GLD&region=US&lang=en-US", ("GLD", "GC=F")),
    ("https://feeds.finance.yahoo.com/rss/2.0/headline?s=USO&region=US&lang=en-US", ("USO", "CL=F", "XLE")),
    ("https://www.coindesk.com/arc/outboundfeeds/rss/", ("BTC-USD", "ETH-USD")),
)

_POS = (
    "rally", "beats", "surge", "upgrade", "record", "growth", "rate cut",
    "inflow", "approval", "breakout", "soar", "eases", "optimism",
)
_NEG = (
    "crash", "miss", "downgrade", "lawsuit", "default", "selloff", "hack",
    "ban", "fraud", "war", "plunge", "recession", "shortage", "investigation",
    "slump", "fear",
)
_HYPE = ("to the moon", "guaranteed", "100x", "get rich", "can't lose", "moonshot")


def motive_hashes() -> set[str]:
    if not MOTIVE_PATH.exists():
        return set()
    return {line.strip() for line in MOTIVE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}


def title_sha(title: str) -> str:
    normalized = " ".join(title.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def is_motive(item: dict) -> bool:
    """True for the closed PR #4 Yahoo sample. See docs/CONTRARIAN.md."""
    if title_sha(str(item.get("title") or "")) in motive_hashes():
        return True
    if str(item.get("source") or "") != "yahoo_rss":
        return False
    try:
        seen = datetime.fromisoformat(str(item.get("seen") or ""))
    except ValueError:
        return False
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=UTC)
    return seen <= MOTIVE_END


def news_enabled() -> bool:
    if os.environ.get("NEXTTRADE_NEWS", "1") == "0":
        return False
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return False
    return True


def parse_gdelt_time(value: str) -> datetime | None:
    text = (value or "").strip()
    if not text:
        return None
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def parse_gdelt_payload(payload: dict, symbols: tuple[str, ...]) -> list[dict]:
    rows = []
    for article in payload.get("articles") or []:
        seen = parse_gdelt_time(str(article.get("seendate") or ""))
        title = str(article.get("title") or "").strip()
        if seen is None or not title:
            continue
        rows.append(
            {
                "seen": seen.isoformat(),
                "title": title[:240],
                "url": str(article.get("url") or ""),
                "source": "gdelt",
                "symbols": list(symbols),
            }
        )
    return rows


def parse_rss(xml_text: str, symbols: tuple[str, ...], source: str) -> list[dict]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    rows = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        stamp = item.findtext("pubDate") or item.findtext("date") or ""
        if not title or not stamp:
            continue
        try:
            seen = parsedate_to_datetime(stamp)
        except (TypeError, ValueError):
            continue
        if seen.tzinfo is None:
            seen = seen.replace(tzinfo=UTC)
        rows.append(
            {
                "seen": seen.astimezone(UTC).isoformat(),
                "title": title[:240],
                "url": (item.findtext("link") or "").strip(),
                "source": source,
                "symbols": list(symbols),
            }
        )
    return rows


def first_visible_index(seen: datetime, utc_dates: np.ndarray) -> int | None:
    """First bar whose date is strictly after the headline's UTC date."""
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=UTC)
    else:
        seen = seen.astimezone(UTC)
    day = seen.year * 10000 + seen.month * 100 + seen.day
    hits = np.flatnonzero(np.asarray(utc_dates) > day)
    if hits.size == 0:
        return None
    return int(hits[0])


def expand_symbols(title: str, tagged: list[str]) -> list[str]:
    found: list[str] = []
    for symbol in list(tagged) + link_post(title):
        if symbol not in found:
            found.append(symbol)
    for symbol in list(found):
        for other in STATIC_LINKS.get(symbol, ()):
            if other not in found:
                found.append(other)
    return found


def lexicon_polarity(text: str) -> tuple[float, bool]:
    lowered = text.lower()
    pos = sum(phrase in lowered for phrase in _POS)
    neg = sum(phrase in lowered for phrase in _NEG)
    hype = any(phrase in lowered for phrase in _HYPE)
    if pos == 0 and neg == 0:
        return 0.0, hype
    return float(np.clip((pos - neg) / max(pos + neg, 1), -1.0, 1.0)), hype


def _finbert_polarity(texts: list[str]) -> np.ndarray | None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    model.eval()
    labels = [name.lower() for name in model.config.id2label.values()]
    pos = labels.index("positive") if "positive" in labels else 0
    neg = labels.index("negative") if "negative" in labels else min(1, len(labels) - 1)
    scores = np.zeros(len(texts), dtype=float)
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            tokens = tokenizer(batch, padding=True, truncation=True, max_length=96, return_tensors="pt")
            probs = torch.softmax(model(**tokens).logits, dim=-1).cpu().numpy()
            scores[start : start + len(batch)] = probs[:, pos] - probs[:, neg]
    return np.clip(scores, -1.0, 1.0)


def model_polarity(texts: list[str]) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """bge-small anchor similarity, averaged with FinBERT when both load."""
    if not texts or os.environ.get("NEXTTRADE_NEWS", "1") == "0":
        return None, None, "lexicon"
    notes: list[str] = []
    polarity = None
    hype = None
    try:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        vectors = np.asarray(encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False))
        anchors = np.asarray(
            encoder.encode(
                [
                    "risk on rally prices rising",
                    "risk off selloff prices falling",
                    "hype mania euphoria guaranteed gains",
                ],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
        polarity = np.clip((vectors @ anchors[0] - vectors @ anchors[1]) / 0.25, -1.0, 1.0)
        hype = vectors @ anchors[2] > 0.35
        notes.append("BAAI/bge-small-en-v1.5")
    except Exception as exc:
        notes.append(f"bge:{type(exc).__name__}")
    try:
        finbert = _finbert_polarity(texts)
    except Exception as exc:
        finbert = None
        notes.append(f"finbert:{type(exc).__name__}")
    if finbert is not None:
        polarity = finbert if polarity is None else 0.5 * (polarity + finbert)
        notes.append("ProsusAI/finbert")
    method = "+".join(notes) if polarity is not None else "lexicon"
    return polarity, hype, method


def score_items(items: list[dict]) -> str:
    texts = [item["title"] for item in items]
    polarity, hype, method = model_polarity(texts)
    for i, item in enumerate(items):
        if polarity is None:
            tone, hyped = lexicon_polarity(item["title"])
        else:
            tone = float(polarity[i])
            hyped = bool(hype[i]) if hype is not None else False
            if abs(tone) < 0.05:
                lex, lex_hype = lexicon_polarity(item["title"])
                if abs(lex) > abs(tone):
                    tone = lex
                hyped = hyped or lex_hype
        item["polarity"] = float(tone)
        item["hype"] = bool(hyped)
    return method


def fetch_gdelt(query: str, client) -> tuple[list[dict], str]:
    response = client.get(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={"query": query, "mode": "artlist", "maxrecords": 40, "format": "json", "timespan": "3m"},
    )
    if response.status_code == 429:
        return [], "http_429"
    if response.status_code != 200:
        return [], f"http_{response.status_code}"
    try:
        payload = response.json()
    except Exception:
        return [], "bad_json"
    return payload.get("articles") or [], "ok"


def fetch_rss_feed(url: str, client) -> str:
    response = client.get(url)
    if response.status_code != 200:
        return ""
    return response.text


def load_headlines() -> tuple[list[dict], dict]:
    """Cached scored headlines. Empty when news is off. Never raises."""
    if not news_enabled():
        return [], {"enabled": False, "embedding": "off", "reason": "NEXTTRADE_NEWS=0"}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():
        try:
            cached = json.loads(CACHE.read_text(encoding="utf-8"))
            age = time.time() - float(cached.get("fetched_at") or 0)
            if age < 18 * 3600 and cached.get("items"):
                return list(cached["items"]), {key: cached.get(key) for key in ("embedding", "gdelt", "rss", "enabled")}
        except Exception:
            pass
    import httpx

    items: list[dict] = []
    gdelt_status = "not_called"
    rss_count = 0
    try:
        with httpx.Client(timeout=20.0, headers={"User-Agent": "Mozilla/5.0 NextTradeResearch/0.1"}, follow_redirects=True) as client:
            for i, (query, symbols) in enumerate(QUERIES):
                if i:
                    time.sleep(6)
                try:
                    articles, gdelt_status = fetch_gdelt(query, client)
                    if gdelt_status == "http_429":
                        time.sleep(15)
                        articles, gdelt_status = fetch_gdelt(query, client)
                except Exception as exc:
                    gdelt_status = type(exc).__name__
                    break
                if gdelt_status != "ok":
                    break
                items.extend(parse_gdelt_payload({"articles": articles}, symbols))
            for url, symbols in RSS_FEEDS:
                source = "coindesk" if "coindesk" in url else "yahoo_rss"
                try:
                    xml_text = fetch_rss_feed(url, client)
                except Exception:
                    continue
                batch = parse_rss(xml_text, symbols, source)
                rss_count += len(batch)
                items.extend(batch)
    except Exception as exc:
        gdelt_status = type(exc).__name__
    deduped: list[dict] = []
    seen_urls: set[str] = set()
    for item in items:
        key = item.get("url") or item["title"]
        if key in seen_urls:
            continue
        seen_urls.add(key)
        deduped.append(item)
    deduped = deduped[:240]
    method = score_items(deduped) if deduped else "none"
    payload = {
        "fetched_at": time.time(),
        "enabled": True,
        "embedding": method,
        "gdelt": gdelt_status,
        "rss": rss_count,
        "items": deduped,
    }
    try:
        CACHE.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass
    return deduped, {"enabled": True, "embedding": method, "gdelt": gdelt_status, "rss": rss_count}


def headlines_to_events(items: list[dict], symbols: list[str], utc_dates: np.ndarray) -> list[Event]:
    index = {symbol: i for i, symbol in enumerate(symbols)}
    grouped: dict[tuple[int, int], list[dict]] = {}
    for item in items:
        try:
            seen = datetime.fromisoformat(item["seen"])
        except (TypeError, ValueError):
            continue
        bar = first_visible_index(seen, utc_dates)
        if bar is None:
            continue
        polarity = float(item.get("polarity") or 0.0)
        if abs(polarity) < 0.05:
            continue
        for symbol in expand_symbols(str(item.get("title") or ""), list(item.get("symbols") or [])):
            asset = index.get(symbol)
            if asset is None:
                continue
            grouped.setdefault((bar, asset), []).append(item)
    events: list[Event] = []
    for (bar, asset), group in grouped.items():
        group.sort(key=lambda row: abs(float(row.get("polarity") or 0.0)), reverse=True)
        for item in group[:2]:
            polarity = float(item.get("polarity") or 0.0)
            events.append(
                Event(
                    t=bar,
                    source=str(item.get("source") or "gdelt"),
                    asset=asset,
                    direction=1 if polarity > 0 else -1,
                    text=str(item.get("title") or "")[:180],
                    hype=bool(item.get("hype")),
                )
            )
    events.sort(key=lambda event: (event.t, event.asset))
    return events


def confirmation_report(events: list[Event], close: np.ndarray, asset_classes: list[str]) -> dict:
    """Pre-registered fade statistics. One position per entry bar and asset.

    H1 is the costed 1-day fade. H2 and H3 are the 5-day and 24-day means
    before costs. Horizons are measured from the entry bar.
    """
    from nexttrade.evaluation.costs import cost_for

    grouped: dict[tuple[int, int], list[int]] = {}
    for event in events:
        grouped.setdefault((event.t, event.asset), []).append(event.direction)
    fade = {1: [], 5: [], 24: []}
    costed: list[float] = []
    for (bar, asset), directions in grouped.items():
        total = sum(directions)
        if total == 0:
            continue
        sign = 1 if total > 0 else -1
        faded = -sign
        one_way = float(cost_for(asset_classes[asset]).one_way)
        for horizon in (1, 5, 24):
            nxt = bar + horizon
            if nxt >= close.shape[0] or bar < 0:
                continue
            forward = close[nxt, asset] / max(float(close[bar, asset]), 1e-12) - 1.0
            if abs(forward) >= 10.0:
                forward = 0.0
            fade[horizon].append(faded * float(forward))
        if bar + 1 < close.shape[0] and bar >= 0:
            forward = close[bar + 1, asset] / max(float(close[bar, asset]), 1e-12) - 1.0
            if abs(forward) >= 10.0:
                forward = 0.0
            weight = faded * 0.05
            costed.append(weight * float(forward) - 2.0 * one_way * abs(weight))

    def mean(values: list[float]) -> float | None:
        if not values:
            return None
        return float(sum(values) / len(values))

    return {
        "n": len(costed),
        "costed_fade_1": mean(costed),
        "fade_mean_1": mean(fade[1]),
        "fade_mean_5": mean(fade[5]),
        "fade_mean_24": mean(fade[24]),
    }


def attach_news(market) -> dict:
    """Write causal news events onto `market`. Safe to call when the network fails."""
    from nexttrade.data.archives import load_archives

    items, info = load_headlines()
    archives, archive_info = load_archives()
    items = [item for item in list(items) + list(archives) if not is_motive(item)]
    if not items:
        return {
            "enabled": bool(info.get("enabled")),
            "headline_count": 0,
            "event_count": 0,
            "embedding": info.get("embedding") or "off",
            "gdelt": info.get("gdelt"),
            "rss": info.get("rss"),
            "archives": archive_info,
            "note": "No confirmation headlines. The news families stay flat.",
        }
    events = headlines_to_events(items, market.symbols, market.utc_date)
    market.events = events
    dates = [item["seen"][:10] for item in items]
    labels = {
        "gdelt": "GDELT",
        "gdelt_export": "GDELT daily files",
        "yahoo_rss": "Yahoo headlines",
        "coindesk": "CoinDesk",
        "edgar": "SEC 8-K",
        "hn": "Hacker News",
    }
    present = sorted({str(item.get("source") or "") for item in items})
    report = confirmation_report(events, market.close, market.asset_classes)
    return {
        "enabled": True,
        "headline_count": len(items),
        "event_count": len(events),
        "embedding": info.get("embedding"),
        "gdelt": info.get("gdelt"),
        "rss": info.get("rss"),
        "archives": archive_info,
        "first": min(dates) if dates else "",
        "last": max(dates) if dates else "",
        "sources": ", ".join(labels.get(name, name) for name in present if name),
        "confirmation": report,
        "note": (
            "A headline is tradable on the next session only. "
            "The Yahoo sample through 2026-12-10 is excluded. "
            "The contrarian family fades the sign for one bar. "
            "The 5-day and 24-day columns do not choose the hold."
        ),
    }

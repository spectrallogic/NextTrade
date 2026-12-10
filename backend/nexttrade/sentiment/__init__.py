"""Outside text feeds. X/Twitter stays off until a token is set, and then it is budgeted.

The public X read budget modeled here is 1,000 reads/day and 30 requests/minute.
Demo mode never calls it. RSS and Reddit parsers are pure functions so tests
don't need the network.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field

from nexttrade.sentiment.linker import link_post


class ReadBudget:
    """Token bucket for a daily read cap plus a per-minute request cap."""

    def __init__(self, daily: int = 1000, per_minute: int = 30) -> None:
        self.daily = int(daily)
        self.per_minute = int(per_minute)
        self.used_today = 0
        self.day = time.strftime("%Y-%m-%d", time.gmtime())
        self._stamps: deque[float] = deque()

    def _roll(self, now: float) -> None:
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if day != self.day:
            self.day = day
            self.used_today = 0
            self._stamps.clear()
        cutoff = now - 60.0
        while self._stamps and self._stamps[0] < cutoff:
            self._stamps.popleft()

    def can_spend(self, reads: int, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        self._roll(now)
        if reads <= 0:
            return True
        if self.used_today + reads > self.daily:
            return False
        if len(self._stamps) >= self.per_minute:
            return False
        return True

    def spend(self, reads: int, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if not self.can_spend(reads, now):
            return False
        self.used_today += int(reads)
        self._stamps.append(now)
        return True


def parse_rss(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if title:
            items.append({"title": title, "link": link, "assets": link_post(title)})
    if items:
        return items
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("a:entry", ns):
        title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
        if title:
            items.append({"title": title, "link": "", "assets": link_post(title)})
    return items


def parse_reddit_listing(payload: dict) -> list[dict]:
    children = payload.get("data", {}).get("children", [])
    rows = []
    for child in children:
        title = (child.get("data", {}).get("title") or "").strip()
        if not title:
            continue
        rows.append({"title": title, "assets": link_post(title)})
    return rows


@dataclass
class TwitterAdapter:
    """Official recent-search shape. Disabled without a bearer token.

    Each call reserves `max_results` reads up front so a response cannot
    overshoot the daily budget. The token is never stored on the snapshot.
    """

    bearer_token: str = ""
    daily_reads: int = 1000
    per_minute: int = 30
    max_results: int = 10
    budget: ReadBudget = field(init=False)
    exhausted: bool = False
    calls: int = 0

    def __post_init__(self) -> None:
        self.budget = ReadBudget(self.daily_reads, self.per_minute)
        self.bearer_token = (self.bearer_token or "").strip()

    @property
    def enabled(self) -> bool:
        return bool(self.bearer_token)

    def fetch(self, handles: list[str], client=None, now: float | None = None) -> list[dict]:
        if not self.enabled or not handles:
            return []
        cost = min(self.max_results, max(0, self.budget.daily - self.budget.used_today))
        if cost <= 0 or not self.budget.can_spend(cost, now):
            self.exhausted = True
            return []
        if client is None:
            # No client injected and v1 does not open a socket from the trading loop
            # just because a token exists. Paper/demo ingestion calls `fetch` with a
            # client on its slow poll, outside the order path.
            self.exhausted = False
            return []
        if not self.budget.spend(cost, now):
            self.exhausted = True
            return []
        self.calls += 1
        query = " OR ".join(f"from:{handle.lstrip('@')}" for handle in handles)
        response = client.get(
            "https://api.twitter.com/2/tweets/search/recent",
            params={"query": query, "max_results": cost, "tweet.fields": "created_at,author_id"},
            headers={"Authorization": "Bearer " + self.bearer_token},
            timeout=8.0,
        )
        # Do not include the token in anything we return or raise.
        if getattr(response, "status_code", 200) >= 400:
            return []
        payload = response.json() if hasattr(response, "json") else {}
        rows = []
        for tweet in payload.get("data", []):
            text = tweet.get("text") or ""
            rows.append({"text": text, "assets": link_post(text), "id": tweet.get("id")})
        return rows

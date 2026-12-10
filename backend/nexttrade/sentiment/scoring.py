"""Credibility, causal sentiment scores, and a 1-hour vs 24-hour event study.

Social posts are scored on a one-bar horizon. A source that only "works" over
a day is not treated as a holding signal. Hype sources can raise intensity
without moving the signed score once their hit rate falls through the prior.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Source:
    id: str
    name: str
    kind: str  # news | account | hype
    handles: tuple[str, ...] = ()
    hits: float = 1.0
    trials: float = 2.0
    _skill: float = 0.5  # hidden simulator knob, never serialized

    @property
    def credibility(self) -> float:
        if self.trials <= 0:
            return 0.5
        return float(self.hits / self.trials)

    def public(self) -> dict:
        cred = self.credibility
        if self.trials < 8:
            status = "learning"
        elif cred < 0.48:
            status = "downweighted"
        elif cred >= 0.56:
            status = "kept"
        else:
            status = "neutral"
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "credibility": cred,
            "trials": self.trials,
            "status": status,
        }


@dataclass
class Event:
    t: int
    source: str
    asset: int
    direction: int
    text: str
    hype: bool = False


@dataclass
class SentimentState:
    score: np.ndarray
    intensity: np.ndarray
    hype: np.ndarray
    sources: list[Source]
    study: list[dict] = field(default_factory=list)


def default_sources() -> list[Source]:
    return [
        Source("fedwatch", "FedWatch", "news", ("fedwatch",), _skill=0.60),
        Source("reuters_cmd", "Reuters Commodities", "news", (), _skill=0.58),
        Source("semibrief", "SemiBrief", "news", (), _skill=0.61),
        Source("elonmusk", "Elon Musk", "account", ("elonmusk",), _skill=0.55),
        Source("coindesk", "CoinDesk", "news", ("coindesk",), _skill=0.53),
        Source("moonboy", "MoonBoy420", "hype", (), _skill=0.46),
        Source("tsla_parody", "TSLAParody", "hype", (), _skill=0.44),
        Source("oil_rumors", "OilRumors", "hype", (), _skill=0.47),
        Source("doge_army", "DogeArmy", "hype", (), _skill=0.45),
    ]


def _copy_sources(sources: list[Source]) -> list[Source]:
    return [
        Source(s.id, s.name, s.kind, s.handles, s.hits, s.trials, s._skill)
        for s in sources
    ]


def build_sentiment(
    events: list[Event],
    sources: list[Source],
    close: np.ndarray,
    lookback: int = 3,
    horizon: int = 1,
) -> SentimentState:
    """Walk the tape once. Credibility at time t does not include resolutions that land after t."""
    close = np.asarray(close, dtype=float)
    t_len, n_assets = close.shape
    working = _copy_sources(sources)
    by_id = {s.id: s for s in working}
    score = np.zeros((t_len, n_assets))
    intensity = np.zeros((t_len, n_assets))
    hype = np.zeros((t_len, n_assets))
    by_time: dict[int, list[Event]] = defaultdict(list)
    resolve_at: dict[int, list[Event]] = defaultdict(list)
    for event in events:
        if 0 <= event.t < t_len and 0 <= event.asset < n_assets:
            by_time[event.t].append(event)
            when = event.t + horizon
            if when < t_len:
                resolve_at[when].append(event)
    window: deque[tuple[int, int, int, str, bool]] = deque()
    for t in range(t_len):
        for event in resolve_at.get(t, ()):
            fwd = close[t, event.asset] / max(close[event.t, event.asset], 1e-12) - 1.0
            if abs(fwd) < 1e-10:
                continue
            source = by_id.get(event.source)
            if source is None:
                continue
            source.trials += 1.0
            if event.direction * fwd > 0:
                source.hits += 1.0
        for event in by_time.get(t, ()):
            window.append((t, event.asset, event.direction, event.source, event.hype))
        while window and window[0][0] <= t - lookback:
            window.popleft()
        for _et, asset, direction, source_id, is_hype in window:
            source = by_id.get(source_id)
            cred = 0.5 if source is None else source.credibility
            # Prior is 0.5. Below that, the signed score ignores the source.
            weight = max(0.0, (cred - 0.5) * 2.0)
            score[t, asset] += direction * weight
            intensity[t, asset] += 1.0
            learned_hype = source is not None and source.trials >= 8 and cred < 0.48
            if is_hype or learned_hype:
                hype[t, asset] += 1.0
    study = event_study(events, close, working, horizons=(1, 5, 24))
    return SentimentState(np.tanh(score), intensity, hype, working, study)


def event_study(
    events: list[Event],
    close: np.ndarray,
    sources: list[Source],
    horizons: tuple[int, ...] = (1, 24),
) -> list[dict]:
    """Mean direction-signed forward return at each horizon, per source.

    A social source earns its keep on the 1-hour column. The 24-hour column is
    the control that should not be larger if the effect is a short impulse.
    """
    close = np.asarray(close, dtype=float)
    t_len = close.shape[0]
    names = {s.id: s.name for s in sources}
    buckets: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for event in events:
        for horizon in horizons:
            nxt = event.t + horizon
            if event.t < 0 or nxt >= t_len or nxt < 0:
                continue
            fwd = close[nxt, event.asset] / max(close[event.t, event.asset], 1e-12) - 1.0
            buckets[event.source][horizon].append(event.direction * float(fwd))
    rows = []
    for source_id, columns in buckets.items():
        row = {
            "source": source_id,
            "name": names.get(source_id, source_id),
            "n": len(columns.get(horizons[0], [])),
        }
        for horizon in horizons:
            sample = columns.get(horizon, [])
            row[f"h{horizon}"] = float(np.mean(sample)) if sample else None
        h1 = row.get("h1")
        h24 = row.get("h24")
        row["decays"] = bool(h1 is not None and h24 is not None and h1 > h24)
        rows.append(row)
    rows.sort(key=lambda item: item["n"], reverse=True)
    return rows

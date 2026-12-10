"""Process and budget meters. LLM spend stays at zero unless a budgeted call is recorded."""

from __future__ import annotations

import os

import psutil


class ResourceMonitor:
    def __init__(self) -> None:
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(None)
        self.api_calls = 0
        self.api_errors = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.llm_spent_usd = 0.0
        self.loop_ms = 0.0
        self.bars = 0
        self.twitter_reads = 0

    def note_api(self, ok: bool, cached: bool = False) -> None:
        if cached:
            self.cache_hits += 1
            return
        self.api_calls += 1
        if not ok:
            self.api_errors += 1
        else:
            self.cache_misses += 1

    def snapshot(self, llm_enabled: bool, llm_budget: float, twitter_budget: int) -> dict:
        mem = self.proc.memory_info().rss / 1e6
        return {
            "cpu_pct": float(self.proc.cpu_percent(None)),
            "rss_mb": float(mem),
            "api_calls": self.api_calls,
            "api_errors": self.api_errors,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "llm_spent_usd": self.llm_spent_usd,
            "llm_budget_usd": llm_budget,
            "llm_enabled": llm_enabled,
            "loop_ms": self.loop_ms,
            "bars": self.bars,
            "twitter_reads": self.twitter_reads,
            "twitter_budget": twitter_budget,
        }

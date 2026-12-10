"""Run the real-data paper research and write gitignored output.

Public CI should not print paths, parameters, or returns. Local runs write
data/private/report.json, snapshot.json, and genomes.json.
"""

from __future__ import annotations

import os

from nexttrade.config import load_settings
from nexttrade.engine import Desk, os_github_actions


def main() -> None:
    os.environ.setdefault("NEXTTRADE_MODE", "real")
    settings = load_settings()
    settings.mode = "real"
    desk = Desk(settings)
    desk.bootstrap()
    if os_github_actions():
        triggered = bool((desk.snapshot().get("lockdown") or {}).get("triggered"))
        # One line, no numbers that would publish a result in a public log.
        print("nexttrade paper run finished; lockdown=" + ("yes" if triggered else "no") + "; details withheld from logs")
        return
    report = desk.snapshot()
    milestones = report.get("milestones") or {}
    universe = report.get("universe") or {}
    print(
        f"symbols={universe.get('symbols')} bars={universe.get('bars')} "
        f"lockdown={bool((report.get('lockdown') or {}).get('triggered'))} "
        f"highest_checkpoint={milestones.get('highest_hit')}"
    )
    print("wrote data/private/ (gitignored)")


if __name__ == "__main__":
    main()

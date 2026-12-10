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
    report = desk.snapshot()
    if os_github_actions():
        triggered = bool((report.get("lockdown") or {}).get("triggered"))
        # Public logs stay free of paths and parameters.
        print("nexttrade paper run finished; lockdown=" + ("yes" if triggered else "no") + "; details withheld from logs")
        return
    milestones = report.get("milestones") or {}
    universe = report.get("universe") or {}
    intra = universe.get("intraday_crypto") or {}
    print(
        "seed={seed} symbols={symbols} bars={bars} {start}->{end} "
        "research_return={ret:.4%} oos_mean_daily={mean:.4%} oos_days={days} "
        "max_dd={dd:.2%} dsr={dsr:.3f} highest_checkpoint={hit} "
        "funded={funded} lockdown={lock} "
        "intraday_crypto_mean_daily={intra_mean} intraday_days={intra_days} intraday_funded={intra_funded}".format(
            seed=desk.settings.seed,
            symbols=universe.get("symbols"),
            bars=universe.get("bars"),
            start=universe.get("start"),
            end=universe.get("end"),
            ret=float(report["equity"]["research_return"]),
            mean=float(milestones.get("mean_daily") or 0.0),
            days=milestones.get("days"),
            dd=float(milestones.get("max_drawdown") or 0.0),
            dsr=float(milestones.get("deflated_sharpe") or 0.0),
            hit=milestones.get("highest_hit"),
            funded=report["gates"]["funded_count"],
            lock=bool((report.get("lockdown") or {}).get("triggered")),
            intra_mean=None if intra.get("mean_daily") is None else round(float(intra["mean_daily"]), 6),
            intra_days=intra.get("days"),
            intra_funded=intra.get("funded_count"),
        )
    )
    models = report.get("model_comparison") or {}
    scratch = models.get("scratch_signal") or {}
    pre = models.get("pretrained_signal") or {}
    base = models.get("baseline_book") or {}
    print(
        "baseline_oos_mean_daily={bmean} baseline_dd={bdd} baseline_dsr={bdsr} baseline_checkpoint={bhit} "
        "scratch_oos_mean_daily={smean} scratch_dd={sdd} scratch_dsr={sdsr} scratch_checkpoint={shit} "
        "pretrained_oos_mean_daily={pmean} pretrained_dd={pdd} pretrained_dsr={pdsr} pretrained_checkpoint={phit} "
        "model_used={used} news={news}".format(
            bmean=None if base.get("oos_mean_daily") is None else round(float(base["oos_mean_daily"]), 6),
            bdd=None if base.get("max_drawdown") is None else round(float(base["max_drawdown"]), 4),
            bdsr=None if base.get("deflated_sharpe") is None else round(float(base["deflated_sharpe"]), 3),
            bhit=base.get("highest_checkpoint"),
            smean=None if scratch.get("oos_mean_daily") is None else round(float(scratch["oos_mean_daily"]), 6),
            sdd=None if scratch.get("max_drawdown") is None else round(float(scratch["max_drawdown"]), 4),
            sdsr=None if scratch.get("deflated_sharpe") is None else round(float(scratch["deflated_sharpe"]), 3),
            shit=scratch.get("highest_checkpoint"),
            pmean=None if pre.get("oos_mean_daily") is None else round(float(pre["oos_mean_daily"]), 6),
            pdd=None if pre.get("max_drawdown") is None else round(float(pre["max_drawdown"]), 4),
            pdsr=None if pre.get("deflated_sharpe") is None else round(float(pre["deflated_sharpe"]), 3),
            phit=pre.get("highest_checkpoint"),
            used=models.get("model_used"),
            news="on" if (models.get("news_embeddings") or {}).get("enabled") else "off",
        )
    )
    print("wrote data/private/ (gitignored). Re-run with NEXTTRADE_SEED=7 NEXTTRADE_MODELS=1 to reproduce.")


if __name__ == "__main__":
    main()

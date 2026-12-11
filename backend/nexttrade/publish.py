"""Run the real-data paper research and write gitignored output.

Public CI should not print paths, parameters, or returns. Local runs write
data/private/report.json, snapshot.json, and genomes.json.
"""

from __future__ import annotations

import os

from nexttrade.config import load_settings
from nexttrade.engine import Desk, os_github_actions


def _round_or_none(value, digits: int = 6):
    if value is None:
        return None
    return round(float(value), digits)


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
    equity = universe.get("intraday_equity") or {}
    minute = universe.get("intraday_crypto_15m") or {}
    news = universe.get("news") or {}
    fade = universe.get("fade_holdout") or {}
    print(
        "seed={seed} symbols={symbols} bars={bars} {start}->{end} "
        "research_return={ret:.4%} oos_mean_daily={mean:.4%} oos_days={days} "
        "max_dd={dd:.2%} dsr={dsr:.3f} highest_checkpoint={hit} "
        "funded={funded} lockdown={lock} "
        "intraday_crypto_mean_daily={intra_mean} intraday_days={intra_days} intraday_funded={intra_funded} "
        "equity_hourly_mean_daily={eq_mean} equity_hourly_days={eq_days} equity_hourly_funded={eq_funded} "
        "crypto_15m_mean_daily={m_mean} crypto_15m_days={m_days} crypto_15m_funded={m_funded} "
        "news_headlines={news_n} news_events={news_events} news_embedding={news_model} "
        "pbo={pbo} fade_n={fade_n} fade_costed_1={fade_1} fade_5={fade_5} fade_24={fade_24} "
        "h4_mean={h4_mean} h4_t={h4_t} h4_n={h4_n} h4_pass={h4_pass} "
        "h5_mean={h5_mean} h5_t={h5_t} h5_n={h5_n} h5_pass={h5_pass} "
        "h4_dsr={h4_dsr} h4_pbo={h4_pbo} h4_sleeve={h4_sleeve}".format(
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
            eq_mean=None if equity.get("mean_daily") is None else round(float(equity["mean_daily"]), 6),
            eq_days=equity.get("days"),
            eq_funded=equity.get("funded_count"),
            m_mean=None if minute.get("mean_daily") is None else round(float(minute["mean_daily"]), 6),
            m_days=minute.get("days"),
            m_funded=minute.get("funded_count"),
            news_n=news.get("headline_count"),
            news_events=news.get("event_count"),
            news_model=news.get("embedding"),
            pbo=None if (report.get("gates") or {}).get("pbo") is None else round(float(report["gates"]["pbo"]), 3),
            fade_n=(news.get("confirmation") or {}).get("n"),
            fade_1=_round_or_none((news.get("confirmation") or {}).get("costed_fade_1")),
            fade_5=_round_or_none((news.get("confirmation") or {}).get("fade_mean_5")),
            fade_24=_round_or_none((news.get("confirmation") or {}).get("fade_mean_24")),
            h4_mean=_round_or_none((fade.get("h4") or {}).get("costed_mean")),
            h4_t=_round_or_none((fade.get("h4") or {}).get("newey_west_t"), 3),
            h4_n=(fade.get("h4") or {}).get("n_nonoverlapping"),
            h4_pass=(fade.get("h4") or {}).get("stat_pass"),
            h5_mean=_round_or_none((fade.get("h5") or {}).get("costed_mean")),
            h5_t=_round_or_none((fade.get("h5") or {}).get("newey_west_t"), 3),
            h5_n=(fade.get("h5") or {}).get("n_nonoverlapping"),
            h5_pass=(fade.get("h5") or {}).get("stat_pass"),
            h4_dsr=_round_or_none((fade.get("gates") or {}).get("deflated_sharpe"), 3),
            h4_pbo=_round_or_none((fade.get("gates") or {}).get("pbo"), 3),
            h4_sleeve=fade.get("sleeve"),
        )
    )
    ideas = universe.get("fresh_ideas") or {}
    parts = []
    for row in ideas.get("hypotheses") or []:
        parts.append(
            "{name} n={n} mean={mean} t={t} holm={holm} stat={stat} sleeve={sleeve}".format(
                name=row.get("name"),
                n=row.get("n"),
                mean=_round_or_none(row.get("costed_mean")),
                t=_round_or_none(row.get("newey_west_t"), 3),
                holm=row.get("holm"),
                stat=row.get("stat_pass"),
                sleeve=row.get("sleeve"),
            )
        )
    if parts:
        print(
            "fresh_names={names} fresh_pbo={pbo} fresh_sleeve={sleeve} {rows}".format(
                names=ideas.get("names"),
                pbo=_round_or_none(ideas.get("pbo"), 3),
                sleeve=ideas.get("sleeve"),
                rows=" | ".join(parts),
            )
        )
    ga = universe.get("ga_search") or {}
    if ga:
        champ = ga.get("champion") or {}
        ens = ga.get("ensemble") or {}
        print(
            "ga_ran={ran} ga_names={names} ga_trials={trials} ga_pbo={pbo} ga_sleeve={sleeve} "
            "champion_mean={cmean} champion_t={ct} champion_n={cn} champion_pass={cpass} champion_dsr={cdsr} "
            "ensemble_mean={emean} ensemble_t={et} ensemble_n={en} ensemble_pass={epass}".format(
                ran=ga.get("ran"),
                names=ga.get("names"),
                trials=ga.get("trials"),
                pbo=_round_or_none(ga.get("pbo"), 3),
                sleeve=ga.get("sleeve"),
                cmean=_round_or_none(champ.get("costed_mean")),
                ct=_round_or_none(champ.get("newey_west_t"), 3),
                cn=champ.get("n"),
                cpass=champ.get("stat_pass"),
                cdsr=_round_or_none(champ.get("deflated_sharpe"), 3),
                emean=_round_or_none(ens.get("costed_mean")),
                et=_round_or_none(ens.get("newey_west_t"), 3),
                en=ens.get("n"),
                epass=ens.get("stat_pass"),
            )
        )
    big = universe.get("ga_big") or {}
    if big:
        champ = big.get("champion") or {}
        ens = big.get("ensemble") or {}
        print(
            "ga_big_ran={ran} ga_big_names={names} ga_big_trials={trials} ga_big_pbo={pbo} ga_big_sleeve={sleeve} "
            "big_champion_mean={cmean} big_champion_t={ct} big_champion_n={cn} big_champion_pass={cpass} big_champion_dsr={cdsr} "
            "big_ensemble_mean={emean} big_ensemble_t={et} big_ensemble_n={en} big_ensemble_pass={epass}".format(
                ran=big.get("ran"),
                names=big.get("names"),
                trials=big.get("trials"),
                pbo=_round_or_none(big.get("pbo"), 3),
                sleeve=big.get("sleeve"),
                cmean=_round_or_none(champ.get("costed_mean")),
                ct=_round_or_none(champ.get("newey_west_t"), 3),
                cn=champ.get("n"),
                cpass=champ.get("stat_pass"),
                cdsr=_round_or_none(champ.get("deflated_sharpe"), 3),
                emean=_round_or_none(ens.get("costed_mean")),
                et=_round_or_none(ens.get("newey_west_t"), 3),
                en=ens.get("n"),
                epass=ens.get("stat_pass"),
            )
        )
    crowd = universe.get("crowd") or {}
    if crowd.get("ran"):
        bits = []
        for row in crowd.get("hypotheses") or []:
            bits.append(
                "{name} n={n} mean={mean} t={t} holm={holm} stat={stat} sleeve={sleeve}".format(
                    name=row.get("name"),
                    n=row.get("n"),
                    mean=_round_or_none(row.get("costed_mean")),
                    t=_round_or_none(row.get("newey_west_t"), 3),
                    holm=row.get("holm"),
                    stat=row.get("stat_pass"),
                    sleeve=row.get("sleeve"),
                )
            )
        print(
            "crowd_sleeve={sleeve} crowd_pbo={pbo} sim_ok={sim} {rows}".format(
                sleeve=crowd.get("sleeve"),
                pbo=_round_or_none(crowd.get("pbo"), 3),
                sim=crowd.get("simulator_ok"),
                rows=" | ".join(bits),
            )
        )
    shortvol = universe.get("shortvol") or {}
    if shortvol.get("ran"):
        bits = []
        for row in shortvol.get("hypotheses") or []:
            bits.append(
                "{name} n={n} mean={mean} t={t} holm={holm} stat={stat} sleeve={sleeve} dsr={dsr} wf={wf} hold={hold}".format(
                    name=row.get("name"),
                    n=row.get("n"),
                    mean=_round_or_none(row.get("costed_mean")),
                    t=_round_or_none(row.get("newey_west_t"), 3),
                    holm=row.get("holm"),
                    stat=row.get("stat_pass"),
                    sleeve=row.get("sleeve"),
                    dsr=_round_or_none(row.get("deflated_sharpe"), 3),
                    wf=_round_or_none(row.get("pre_holdout_sharpe"), 3),
                    hold=_round_or_none(row.get("holdout_sharpe"), 3),
                )
            )
        print(
            "shortvol_sleeve={sleeve} shortvol_pbo={pbo} {rows}".format(
                sleeve=shortvol.get("sleeve"),
                pbo=_round_or_none(shortvol.get("pbo"), 3),
                rows=" | ".join(bits),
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
        "model_used={used} minilm_probe={news}".format(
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

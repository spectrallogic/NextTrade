import numpy as np

from nexttrade.config import Settings
from nexttrade.evolution import IdFactory, TrialLog, evolve, initialize, mutate
from nexttrade.strategies import FAMILIES, repair_risk, repair_sizing


LIMITS = {"max_position_pct": 0.10, "max_gross_pct": 0.80, "stop_loss_pct": 0.02}


def test_seed_covers_every_family_and_logs_each_birth():
    rng = np.random.default_rng(4)
    ids = IdFactory()
    log = TrialLog()
    pop = initialize(rng, len(FAMILIES), ids, LIMITS, n_assets=8, log=log)
    assert len(pop) == len(FAMILIES)
    assert set(FAMILIES) <= {g.strategy_type for g in pop}
    assert log.n_trials == len(FAMILIES)
    assert all(g.sizing["risk_budget"] <= 1.0 for g in pop)
    assert all(g.risk["stop_pct"] <= 0.02 for g in pop)
    assert all(g.risk["gross_cap"] <= 0.80 for g in pop)


def test_genes_cannot_loosen_global_risk_or_ask_for_leverage():
    sizing = repair_sizing({"risk_budget": 5, "name_cap": 0.9}, LIMITS)
    risk = repair_risk({"stop_pct": 0.5, "gross_cap": 3}, LIMITS)
    assert sizing["risk_budget"] <= 1.0
    assert sizing["name_cap"] <= 0.10
    assert risk["stop_pct"] <= 0.02
    assert risk["gross_cap"] <= 0.80


def test_evolution_culls_the_worst_keeps_the_best_and_counts_the_child():
    rng = np.random.default_rng(5)
    ids = IdFactory()
    log = TrialLog()
    pop = initialize(rng, len(FAMILIES), ids, LIMITS, n_assets=8, log=log)
    assert set(FAMILIES) <= {g.strategy_type for g in pop}
    fitness = {g.id: float(i) for i, g in enumerate(sorted(pop, key=lambda g: g.id))}
    worst = min(pop, key=lambda g: fitness[g.id])
    best = max(pop, key=lambda g: fitness[g.id])
    step = evolve(rng, pop, fitness, generation=1, ids=ids, global_limits=LIMITS, n_assets=8, log=log, bar=10)
    ids_after = {g.id for g in step.population}
    assert worst.id in step.culled_ids
    assert worst.id not in ids_after
    assert best.id in ids_after
    assert len([g for g in step.population if g.book == "core"]) == len([g for g in pop if g.book == "core"])
    assert log.n_trials == len(FAMILIES) + len(step.born_ids)
    assert len({g.strategy_type for g in step.population}) >= 8
    child = next(g for g in step.population if g.parent_ids)
    assert child.generation == 1


def test_mutation_stays_inside_bounds():
    rng = np.random.default_rng(6)
    ids = IdFactory()
    parent = initialize(rng, 10, ids, LIMITS, 8)[0]
    for _ in range(15):
        child = mutate(rng, parent, 2, ids, LIMITS, 8, p_type=0.0, force_param=True)
        assert child.parent_ids == (parent.id,)
        assert child.sizing["risk_budget"] <= 1.0
        assert child.risk["stop_pct"] <= LIMITS["stop_loss_pct"]
        assert child.id != parent.id


def test_settings_default_to_paper_demo_and_live_off():
    settings = Settings()
    assert settings.mode == "demo"
    assert settings.live_trading_enabled is False
    assert settings.llm_enabled is False
    assert settings.sleeve_profit_share == 0.10

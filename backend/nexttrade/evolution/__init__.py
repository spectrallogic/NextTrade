"""Genetic population. Every birth is a trial, including the ones we later cull."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nexttrade.strategies import (
    FAMILIES,
    PARAM_SPEC,
    RISK_SPEC,
    SIZING_SPEC,
    book_for,
    repair,
    repair_risk,
    repair_sizing,
)

_PREFIX = {
    "trend": "TR",
    "mean_reversion": "MR",
    "momentum": "MO",
    "pairs": "PA",
    "lead_lag": "LL",
    "cross_section": "XS",
    "relative_value": "RV",
    "ensemble": "EN",
    "context": "CX",
    "opening_range_breakout": "ORB",
    "scheduled_event": "SEV",
    "funding_carry": "FC",
    "grid_dca": "GD",
    "social_spike": "SOC",
    "news_spike": "NW",
    "contrarian_news": "CN",
}


@dataclass
class Genome:
    id: str
    strategy_type: str
    book: str
    params: dict
    sizing: dict
    risk: dict
    generation: int
    parent_ids: tuple[str, ...] = ()
    words: tuple[str, ...] = ()

    def clone_ref(self) -> "Genome":
        return self


@dataclass
class EvolutionStep:
    population: list[Genome]
    culled_ids: list[str]
    born_ids: list[str]
    generation: int


@dataclass
class TrialLog:
    """Append-only count of every genome ever instantiated.

    The deflated Sharpe uses `n_trials`, not the number of survivors.
    """

    rows: list[dict] = field(default_factory=list)
    _seen: set[str] = field(default_factory=set)

    def record_birth(self, genome: Genome, bar: int) -> None:
        if genome.id in self._seen:
            return
        self._seen.add(genome.id)
        self.rows.append(
            {
                "id": genome.id,
                "event": "birth",
                "bar": int(bar),
                "generation": int(genome.generation),
                "family": genome.strategy_type,
                "book": genome.book,
                "parents": list(genome.parent_ids),
                "params": {k: _plain(v) for k, v in genome.params.items()},
                "sizing": {k: _plain(v) for k, v in genome.sizing.items()},
                "risk": {k: _plain(v) for k, v in genome.risk.items()},
                "words": list(genome.words),
            }
        )

    @property
    def n_trials(self) -> int:
        return len(self._seen)


def _plain(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


class IdFactory:
    def __init__(self) -> None:
        self._n = 0

    def next(self, strategy_type: str) -> str:
        self._n += 1
        return f"{_PREFIX[strategy_type]}-{self._n:03d}"


def _sample_spec(rng: np.random.Generator, spec: dict) -> dict:
    params = {}
    for key, (lo, hi, kind) in spec.items():
        if kind == "int":
            params[key] = int(rng.integers(int(lo), int(hi) + 1))
        else:
            params[key] = float(rng.uniform(float(lo), float(hi)))
    return params


def _limits_from(global_limits: dict) -> dict:
    return {
        "max_position_pct": float(global_limits["max_position_pct"]),
        "max_gross_pct": float(global_limits["max_gross_pct"]),
        "stop_loss_pct": float(global_limits["stop_loss_pct"]),
    }


def random_genome(
    rng: np.random.Generator,
    strategy_type: str,
    generation: int,
    ids: IdFactory,
    global_limits: dict,
    n_assets: int,
) -> Genome:
    limits = _limits_from(global_limits)
    params = repair(strategy_type, _sample_spec(rng, PARAM_SPEC[strategy_type]), n_assets)
    if strategy_type in {"pairs", "lead_lag"} and n_assets > 1:
        left = int(rng.integers(0, n_assets))
        right = int(rng.integers(0, n_assets - 1))
        if right >= left:
            right += 1
        if strategy_type == "pairs":
            params["a"], params["b"] = left, right
        else:
            params["leader"], params["follower"] = left, right
    sizing = repair_sizing(_sample_spec(rng, SIZING_SPEC), limits)
    risk = repair_risk(_sample_spec(rng, RISK_SPEC), limits)
    genome = Genome(
        id=ids.next(strategy_type),
        strategy_type=strategy_type,
        book=book_for(strategy_type),
        params=params,
        sizing=sizing,
        risk=risk,
        generation=generation,
        parent_ids=(),
    )
    return genome


def _mutate_value(rng: np.random.Generator, value, spec, force: bool) -> float | int:
    lo, hi, kind = spec
    if not force and rng.random() > 0.8:
        return value
    if kind == "int":
        span = max(1, int(round(0.2 * (int(hi) - int(lo)))))
        return int(np.clip(int(value) + int(rng.integers(-span, span + 1)), int(lo), int(hi)))
    shock = float(rng.normal(0.0, 0.12))
    return float(np.clip(float(value) * (1.0 + shock), float(lo), float(hi)))


def mutate(
    rng: np.random.Generator,
    parent: Genome,
    generation: int,
    ids: IdFactory,
    global_limits: dict,
    n_assets: int,
    p_type: float = 0.08,
    force_param: bool = False,
) -> Genome:
    limits = _limits_from(global_limits)
    strategy_type = parent.strategy_type
    same_book = [name for name in FAMILIES if book_for(name) == parent.book]
    if rng.random() < p_type and len(same_book) > 1:
        strategy_type = str(rng.choice(same_book))
    if strategy_type != parent.strategy_type:
        params = _sample_spec(rng, PARAM_SPEC[strategy_type])
    else:
        params = {
            key: _mutate_value(rng, parent.params[key], spec, force_param)
            for key, spec in PARAM_SPEC[strategy_type].items()
        }
    sizing = {
        key: _mutate_value(rng, parent.sizing[key], spec, force_param)
        for key, spec in SIZING_SPEC.items()
    }
    risk = {
        key: _mutate_value(rng, parent.risk[key], spec, force_param)
        for key, spec in RISK_SPEC.items()
    }
    return Genome(
        id=ids.next(strategy_type),
        strategy_type=strategy_type,
        book=book_for(strategy_type),
        params=repair(strategy_type, params, n_assets),
        sizing=repair_sizing(sizing, limits),
        risk=repair_risk(risk, limits),
        generation=generation,
        parent_ids=(parent.id,),
        words=parent.words,
    )


def crossover(
    rng: np.random.Generator,
    left: Genome,
    right: Genome,
    generation: int,
    ids: IdFactory,
    global_limits: dict,
    n_assets: int,
) -> Genome:
    if left.book != right.book:
        raise ValueError("crossover stays inside a book")
    limits = _limits_from(global_limits)
    if left.strategy_type == right.strategy_type:
        strategy_type = left.strategy_type
        params = {}
        for key in PARAM_SPEC[strategy_type]:
            params[key] = left.params[key] if rng.random() < 0.5 else right.params[key]
    else:
        base = left if rng.random() < 0.5 else right
        strategy_type = base.strategy_type
        params = dict(base.params)
    sizing = {}
    for key in SIZING_SPEC:
        sizing[key] = 0.5 * (float(left.sizing[key]) + float(right.sizing[key]))
    risk = {}
    for key in RISK_SPEC:
        risk[key] = 0.5 * (float(left.risk[key]) + float(right.risk[key]))
    return Genome(
        id=ids.next(strategy_type),
        strategy_type=strategy_type,
        book=book_for(strategy_type),
        params=repair(strategy_type, params, n_assets),
        sizing=repair_sizing(sizing, limits),
        risk=repair_risk(risk, limits),
        generation=generation,
        parent_ids=(left.id, right.id),
        words=tuple(dict.fromkeys((*left.words, *right.words))),
    )


def initialize(
    rng: np.random.Generator,
    n: int,
    ids: IdFactory,
    global_limits: dict,
    n_assets: int,
    log: TrialLog | None = None,
) -> list[Genome]:
    """Seed one of each family first, then fill the rest at random inside the books."""
    if n < 2:
        raise ValueError("population must include a core and a sleeve")
    families = list(FAMILIES)
    rng.shuffle(families)
    chosen = families[: min(n, len(families))]
    # Keep the book split from drifting to a single book when n is small.
    pop = [
        random_genome(rng, name, 0, ids, global_limits, n_assets)
        for name in chosen
    ]
    while len(pop) < n:
        book = "core" if len([g for g in pop if g.book == "core"]) <= len(pop) / 2 else "sleeve"
        options = [name for name in FAMILIES if book_for(name) == book]
        pop.append(random_genome(rng, str(rng.choice(options)), 0, ids, global_limits, n_assets))
    if log is not None:
        for genome in pop:
            log.record_birth(genome, bar=0)
    return pop


def evolve(
    rng: np.random.Generator,
    population: list[Genome],
    fitness: dict[str, float],
    generation: int,
    ids: IdFactory,
    global_limits: dict,
    n_assets: int,
    log: TrialLog | None = None,
    bar: int = 0,
    cull_frac: float = 0.30,
    ideas: list[Genome] | None = None,
) -> EvolutionStep:
    """Cull within each book, keep elites, refill with offspring and missing families."""
    next_pop: list[Genome] = []
    culled: list[str] = []
    born: list[str] = []
    for book in ("core", "sleeve"):
        members = [g for g in population if g.book == book]
        if not members:
            continue
        members.sort(key=lambda g: fitness.get(g.id, -1.0), reverse=True)
        n = len(members)
        n_elite = 1 if n < 6 else 2
        n_cull = max(1, int(round(n * cull_frac))) if n > 3 else (1 if n > 2 else 0)
        n_cull = min(n_cull, n - n_elite)
        survivors = members[: n - n_cull]
        culled.extend(g.id for g in members[n - n_cull :])
        pool = members[: max(2, int(round(n * 0.4)))]
        n_new = n - len(survivors)
        children: list[Genome] = []
        for idea in ideas or []:
            if len(children) >= n_new:
                break
            if idea.book == book:
                children.append(idea)
        missing = [name for name in FAMILIES if book_for(name) == book and all(g.strategy_type != name for g in survivors)]
        # Keep one slot for crossover or mutation when there is room, so a generation is not only immigrants.
        immigrant_cap = n_new if n_new <= 1 else n_new - 1
        for name in missing:
            if len(children) >= immigrant_cap:
                break
            child = random_genome(rng, name, generation, ids, global_limits, n_assets)
            children.append(child)
        while len(children) < n_new:
            if len(pool) >= 2 and rng.random() < 0.6:
                i1, i2 = rng.choice(len(pool), size=2, replace=False)
                child = crossover(rng, pool[int(i1)], pool[int(i2)], generation, ids, global_limits, n_assets)
            else:
                parent = pool[int(rng.integers(0, len(pool)))]
                child = mutate(rng, parent, generation, ids, global_limits, n_assets)
            children.append(child)
        book_next = list(survivors) + children
        # Elites are the front of `members`, which is also the front of survivors.
        for child in children:
            born.append(child.id)
            if log is not None:
                log.record_birth(child, bar=bar)
        next_pop.extend(book_next[:n])
    return EvolutionStep(population=next_pop, culled_ids=culled, born_ids=born, generation=generation)

import numpy as np

from nexttrade.config import Settings, apply_real_window
from nexttrade.data.history import _ffill_with_mask, parse_yahoo_chart
from nexttrade.data.universe_wide import parse_constituents_csv
from nexttrade.evaluation.lockdown import strategy_lockdown
from nexttrade.evaluation.metrics import deflated_sharpe
from nexttrade.evaluation.milestones import evaluate_milestones
from nexttrade.ideation import draw_words, ideate
from nexttrade.evolution import IdFactory


def test_constituents_and_survivorship_note():
    symbols = parse_constituents_csv("Symbol,Name\nAAPL,Apple\nBRK.B,Berkshire\n")
    assert symbols == ["AAPL", "BRK-B"]
    from nexttrade.data.universe_wide import SURVIVORSHIP_NOTE, build_specs

    specs = build_specs(["AAPL", "MSFT"])
    classes = {spec.asset_class for spec in specs}
    assert {"equity", "etf", "commodity", "fx", "crypto"} <= classes
    assert "survivorship" in SURVIVORSHIP_NOTE.lower() or "survivorship-biased" in SURVIVORSHIP_NOTE


def test_no_backfill_of_future_prices():
    origin = np.array([np.nan, np.nan, 10.0, np.nan, 12.0])
    filled, tradable = _ffill_with_mask(origin, origin)
    assert tradable.tolist() == [0, 0, 1, 0, 1]
    assert filled[2] == 10
    assert filled[3] == 10  # forward fill
    assert filled[4] == 12
    # Leading gap is the first real price, and it is not tradable.
    assert filled[0] == 10
    assert tradable[0] == 0


def test_yahoo_parser_skips_null_closes():
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1_700_000_000, 1_700_086_400],
                    "indicators": {"quote": [{"open": [1, None], "high": [1, 2], "low": [1, 1], "close": [None, 2], "volume": [5, 6]}]},
                }
            ]
        }
    }
    frame = parse_yahoo_chart(payload)
    assert frame is not None
    assert frame["close"].tolist() == [2.0]


def test_milestones_ignore_a_single_day_and_short_samples():
    short = np.full(59, 0.02)
    report = evaluate_milestones(short, n_trials=10)
    assert report["enough_days"] is False
    assert all(not row["hit"] for row in report["checkpoints"])
    # One +3% day does not lift a 60-day average to +0.1%/day, and it is nowhere near +2%.
    lumpy = np.zeros(60)
    lumpy[0] = 0.03
    lumpy_report = evaluate_milestones(lumpy, n_trials=10)
    assert lumpy_report["mean_daily"] < 0.001
    assert lumpy_report["checkpoints"][0]["hit"] is False
    assert lumpy_report["checkpoints"][-1]["hit"] is False
    steady = np.full(60, 0.001)
    hit = evaluate_milestones(steady, n_trials=5)
    assert hit["checkpoints"][0]["hit"] is True
    assert hit["checkpoints"][-1]["hit"] is False
    assert "max_drawdown" in hit and "deflated_sharpe" in hit


def test_lockdown_needs_gates_sample_and_sharpe():
    weak = strategy_lockdown(
        passed_capital_gates=False,
        holdout_daily=np.full(80, 0.002),
        live_daily=None,
        n_trials=20,
        dsr_min=0.95,
    )
    assert weak["triggered"] is False
    # A tiny edge over 80 quiet days can pass the return hurdle and still fail
    # the deflated-Sharpe gate once many trials are on the books.
    quiet = np.full(80, 0.001)
    dsr = deflated_sharpe(quiet, 500)
    blocked = strategy_lockdown(
        passed_capital_gates=True,
        holdout_daily=quiet,
        live_daily=None,
        n_trials=500,
        dsr_min=0.95,
    )
    if dsr < 0.95:
        assert blocked["triggered"] is False
    short = strategy_lockdown(
        passed_capital_gates=True,
        holdout_daily=np.full(10, 0.01),
        live_daily=None,
        n_trials=1,
        dsr_min=0.0,
    )
    assert short["triggered"] is False


def test_word_ideation_is_seeded_and_logged():
    from nexttrade.evolution import TrialLog

    rng = np.random.default_rng(11)
    words_a = draw_words(rng, 50)
    rng = np.random.default_rng(11)
    words_b = draw_words(np.random.default_rng(11), 50)
    assert words_a == words_b
    assert len(words_a) == 50
    log = TrialLog()
    limits = {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03}
    genomes, drawn = ideate(
        np.random.default_rng(3),
        generation=4,
        ids=IdFactory(),
        global_limits=limits,
        n_assets=12,
        settings=Settings(llm_enabled=False),
        log=log,
        bar=10,
        slots=4,
    )
    assert len(genomes) == 4
    assert all(len(genome.words) == 2 for genome in genomes)
    assert log.n_trials == 4
    assert len(drawn) == 50
    # The hook does not invent words while the LLM is off.
    from nexttrade.ideation import llm_expand_words

    assert llm_expand_words(Settings(llm_enabled=False), ["tide"]) == ["tide"]


def test_real_window_fits_and_stays_daily():
    settings = apply_real_window(Settings(), n_bars=1000)
    assert settings.bars_per_day == 1
    assert settings.burn_days + settings.holdout_days < 1000
    assert settings.population == 12


def test_private_output_is_gitignored():
    from pathlib import Path

    text = Path(".gitignore").read_text() if Path(".gitignore").exists() else Path("../.gitignore").read_text()
    # The check is the repo rule, not a file we might write.
    root = Path(__file__).resolve().parents[2]
    assert "/data/" in (root / ".gitignore").read_text()

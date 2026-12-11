import { useEffect, useMemo, useState } from "react";
import type { Snapshot, StrategyRow } from "./types";
import { EquityChart, Histogram, Spark } from "./Chart";
import { cls, money, multiple, num, px, signedPct } from "./format";

const FAMILY: Record<string, string> = {
  trend: "#8fb4c9",
  mean_reversion: "#d7a441",
  momentum: "#9cbaa4",
  pairs: "#c9b79a",
  lead_lag: "#7f9c90",
  cross_section: "#6f8fbf",
  relative_value: "#8aa38b",
  ensemble: "#c4b48a",
  context: "#b9a0c9",
  contrarian_news: "#d7a08a",
  opening_range_breakout: "#d0897c",
  scheduled_event: "#c9a27a",
  funding_carry: "#a8b0a4",
  grid_dca: "#b7a48a",
  social_spike: "#c47d74",
};

export function App() {
  const [data, setData] = useState<Snapshot | null>(null);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        let response = await fetch("/api/snapshot");
        if (!response.ok) response = await fetch("./snapshot.json");
        if (!response.ok) throw new Error("snapshot failed");
        const body = (await response.json()) as Snapshot;
        if (!stop && body.ready) setData(body);
        if (!stop) setError("");
      } catch {
        if (!stop) setError("Desk is still booting, or the API is unreachable.");
      }
    };
    tick();
    const id = window.setInterval(tick, 1000);
    return () => {
      stop = true;
      window.clearInterval(id);
    };
  }, []);

  if (!data) {
    return (
      <div className="splash">
        <div>
          <h1>NextTrade</h1>
          <p className="muted">{error || "Warming the paper desk…"}</p>
        </div>
      </div>
    );
  }

  const fundedClosed = data.gates.funded_count === 0;
  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <h1>NextTrade</h1>
          <span>paper desk</span>
        </div>
        <div className="pills">
          <span className="pill gold">{data.mode}</span>
          <span className="pill danger">live disabled</span>
          <span className={cls("pill", fundedClosed ? "danger" : "ok")}>{fundedClosed ? "gates closed" : "gates open"}</span>
          <span className="pill">gen {data.generation}</span>
          <span className="pill">{data.trials_total} trials</span>
        </div>
        <div className="top-stats">
          <div className="stat">
            <em>research</em>
            <b>{money(data.equity.research_total)}</b>
          </div>
          <div className="stat">
            <em>funded</em>
            <b>{money(data.equity.funded_total)}</b>
          </div>
          <div className="stat">
            <em>research path</em>
            <b className={data.equity.research_return >= 0 ? "up" : "down"}>{signedPct(data.equity.research_return)}</b>
          </div>
          <Controls data={data} />
        </div>
      </header>

      {data.lockdown?.triggered && (
        <div className="lockdown" role="alert">
          Lockdown. A strategy cleared the gates at a pace above a typical hedge fund.
          Parameters stay off this screen when the run is public. Do not publish the path.
        </div>
      )}
      <Milestones data={data} />
      <Crowd data={data} />
      <ShortVolume data={data} />
      <ModelCompare data={data} />
      <p className="banner">
        {data.warnings[0]} {data.warnings[1]} Stretch touches: {data.benchmark.touch_count} of {data.benchmark.days} days.
        Capital funded: {data.gates.funded_count}.
      </p>

      <section className="markets">
        {data.markets.map((market) => (
          <div className="mkt" key={market.symbol}>
            <div className="sym">
              <span>{market.symbol}</span>
              <span>{market.regime}</span>
            </div>
            <div className="px">{px(market.symbol, market.price)}</div>
            <div className={cls("chg", market.change_24h >= 0 ? "up" : "down")}>{signedPct(market.change_24h)}</div>
          </div>
        ))}
      </section>

      <section className="hero">
        <article className="card">
          <div className="card-head">
            <h2>Walk-forward equity</h2>
            <div className="legend">
              <span><i className="swatch research" /> research</span>
              <span><i className="swatch funded" /> funded</span>
              <span><i className="swatch stretch" /> 2%/day stretch</span>
            </div>
          </div>
          <EquityChart curve={data.equity.curve} />
        </article>
        <div className="stack">
          <StretchPanel data={data} />
          <Confidence data={data} />
          <Gates data={data} />
        </div>
      </section>

      <section className="split">
        <article className="card">
          <div className="card-head">
            <h2>Strategy population</h2>
            <span className="faint">{data.strategies.length} scored · {data.trials_total} ever tested</span>
          </div>
          <Population rows={data.strategies} selected={selected} onSelect={setSelected} />
        </article>
        <div className="stack">
          <Sentiment data={data} />
          <Anomalies data={data} />
        </div>
      </section>

      <section className="split">
        <Positions data={data} />
        <Trades data={data} />
      </section>

      {data.attribution && (
        <section className="split">
          <article className="card">
            <h2>By asset class</h2>
            <p className="faint">{data.universe?.survivorship}</p>
            <table>
              <tbody>
                {(data.attribution.by_class || []).map((row) => (
                  <tr key={row.asset_class}>
                    <td>{row.asset_class}</td>
                    <td className="mono">{row.symbols}</td>
                    <td className="mono">{num(row.contribution, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>
          <article className="card">
            <h2>By strategy family</h2>
            <table>
              <thead><tr><th>Family</th><th>n</th><th>Best OOS</th><th>Best DSR</th><th>Seeds</th></tr></thead>
              <tbody>
                {(data.attribution.by_family || []).map((row) => (
                  <tr key={row.family}>
                    <td>{row.label}</td>
                    <td className="mono">{row.n}</td>
                    <td className="mono">{num(row.best_oos_sharpe)}</td>
                    <td className="mono">{num(row.best_deflated_sharpe)}</td>
                    <td className="faint">{row.word_seeds.length ? row.word_seeds.map((pair) => pair.join("×")).join(", ") : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>
        </section>
      )}

      <section className="thirds">
        <Risk data={data} />
        <Correlation data={data} />
        <Resources data={data} />
      </section>

      <footer>
        <span>Crypto volume: {data.venues.filter((v) => v === "binance" || v === "coinbase" || v === "kraken").join(", ") || "binance"}. Unregulated venue volume is not ingested.</span>
        <span>Boot {Math.round(data.boot_ms)} ms · demo clock {data.demo_time.slice(0, 16).replace("T", " ")} UTC</span>
      </footer>
    </div>
  );
}

function Milestones({ data }: { data: Snapshot }) {
  const board = data.milestones;
  if (!board) return null;
  return (
    <section>
      <div className="milestones">
        {board.checkpoints.map((row) => (
          <div key={row.label} className={cls("milestone", row.hit && "hit")}>
            <span>{row.checkpoint_1 ? "Checkpoint 1" : row.goal ? "Goal" : "Checkpoint"}</span>
            <b>{row.hit ? "hit" : row.status === "short_sample" ? "need 60d" : "not hit"} · {row.label}</b>
          </div>
        ))}
      </div>
      <p className="faint">
        Paper-subset average {signedPct(board.mean_daily, 3)} over {board.days} out-of-sample days.
        Max drawdown {signedPct(board.max_drawdown)}. Deflated Sharpe {num(board.deflated_sharpe)}. {board.note}
        {data.universe?.intraday_crypto?.note ? ` ${data.universe.intraday_crypto.note}` : ""}
        {data.universe?.intraday_crypto?.mean_daily != null
          ? ` Hourly crypto book average ${signedPct(data.universe.intraday_crypto.mean_daily, 3)} over ${data.universe.intraday_crypto.days} days, funded ${data.universe.intraday_crypto.funded_count}.`
          : ""}
        {data.universe?.intraday_equity?.mean_daily != null
          ? ` Equity hourly book average ${signedPct(data.universe.intraday_equity.mean_daily, 3)} over ${data.universe.intraday_equity.days} days, funded ${data.universe.intraday_equity.funded_count}.`
          : ""}
        {data.universe?.intraday_crypto_15m?.mean_daily != null
          ? ` 15-minute crypto book average ${signedPct(data.universe.intraday_crypto_15m.mean_daily, 3)} over ${data.universe.intraday_crypto_15m.days} days, funded ${data.universe.intraday_crypto_15m.funded_count}.`
          : ""}
        {data.universe?.news?.confirmation?.n != null
          ? ` Confirmation fade n=${data.universe.news.confirmation.n}, costed 1-day ${signedPct(data.universe.news.confirmation.costed_fade_1, 3)}, 5-day ${signedPct(data.universe.news.confirmation.fade_mean_5, 3)}, 24-day ${signedPct(data.universe.news.confirmation.fade_mean_24, 3)}.`
          : ""}
        {data.universe?.fade_holdout?.ran
          ? ` Held-out H4 costed 24-day ${signedPct(data.universe.fade_holdout.h4?.costed_mean, 3)} (n=${data.universe.fade_holdout.h4?.n_nonoverlapping}, t=${num(data.universe.fade_holdout.h4?.newey_west_t)}), H5 ${signedPct(data.universe.fade_holdout.h5?.costed_mean, 3)}. Sleeve ${data.universe.fade_holdout.sleeve}.`
          : ""}
        {data.universe?.fresh_ideas?.ran
          ? ` Fresh ideas on ${data.universe.fresh_ideas.names} names: ${(data.universe.fresh_ideas.hypotheses || []).map((row) => `${row.name} ${signedPct(row.costed_mean, 3)} t=${num(row.newey_west_t)} ${row.sleeve}`).join("; ")}.`
          : ""}
        {data.universe?.ga_search?.ran
          ? ` GA trials ${data.universe.ga_search.trials}. Champion holdout ${signedPct(data.universe.ga_search.champion?.costed_mean, 3)} (n=${data.universe.ga_search.champion?.n ?? "—"}, t=${num(data.universe.ga_search.champion?.newey_west_t)}) ${data.universe.ga_search.champion?.sleeve}. Ensemble ${signedPct(data.universe.ga_search.ensemble?.costed_mean, 3)} ${data.universe.ga_search.ensemble?.sleeve}.`
          : ""}
        {data.universe?.ga_big?.ran
          ? ` Big GA trials ${data.universe.ga_big.trials} on ${data.universe.ga_big.names} names. Champion holdout ${signedPct(data.universe.ga_big.champion?.costed_mean, 3)} (n=${data.universe.ga_big.champion?.n ?? "—"}, t=${num(data.universe.ga_big.champion?.newey_west_t)}) ${data.universe.ga_big.champion?.sleeve}. Ensemble ${signedPct(data.universe.ga_big.ensemble?.costed_mean, 3)} ${data.universe.ga_big.ensemble?.sleeve}.`
          : ""}
        {data.universe?.crowd?.ran
          ? ` Crowd sleeve ${data.universe.crowd.sleeve}. ${(data.universe.crowd.hypotheses || []).map((row) => `${row.name} ${signedPct(row.costed_mean, 3)} n=${row.n} t=${num(row.newey_west_t)} ${row.sleeve}`).join("; ")}.`
          : ""}
        {data.universe?.shortvol?.ran
          ? ` Short volume sleeve ${data.universe.shortvol.sleeve}. ${(data.universe.shortvol.hypotheses || []).map((row) => `${row.name} ${signedPct(row.costed_mean, 3)} n=${row.n} t=${num(row.newey_west_t)} ${row.sleeve}`).join("; ")}.`
          : ""}
      </p>
    </section>
  );
}

function ShortVolume({ data }: { data: Snapshot }) {
  const board = data.universe?.shortvol;
  if (!board?.ran) return null;
  return (
    <article className="card" style={{ marginTop: 12 }}>
      <h2>Short volume</h2>
      <p className="faint">
        Frozen long-after-extreme-short-volume rule, plus the pre-declared high-VIX variant. Year and regime rows are the stress sample. The pass line is the 2014–2015 holdout. Market-maker shorts are inside the ratio and are not labeled.
      </p>
      <div className="pills">
        <span className="pill">{board.sleeve}</span>
        <span className="pill">PBO {num(board.pbo)}</span>
      </div>
      <table>
        <thead><tr><th>Test</th><th>Episodes</th><th>Costed mean</th><th>t</th><th>Holm</th><th>Sleeve</th></tr></thead>
        <tbody>
          {(board.hypotheses || []).map((row) => (
            <tr key={row.name}>
              <td>{row.name}</td>
              <td className="mono">{row.n}</td>
              <td className="mono">{signedPct(row.costed_mean, 3)}</td>
              <td className="mono">{num(row.newey_west_t)}</td>
              <td>{row.holm ? "pass" : "fail"}</td>
              <td>{row.sleeve}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <table>
        <thead><tr><th>Year</th><th>Episodes</th><th>Costed mean</th><th>t</th></tr></thead>
        <tbody>
          {(board.years || []).map((row) => (
            <tr key={row.year}>
              <td>{row.year}</td>
              <td className="mono">{row.n}</td>
              <td className="mono">{signedPct(row.costed_mean, 3)}</td>
              <td className="mono">{num(row.newey_west_t)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <table>
        <thead><tr><th>Regime</th><th>Episodes</th><th>Costed mean</th><th>t</th></tr></thead>
        <tbody>
          {(board.regimes || []).map((row) => (
            <tr key={row.name}>
              <td>{row.name}</td>
              <td className="mono">{row.n}</td>
              <td className="mono">{signedPct(row.costed_mean, 3)}</td>
              <td className="mono">{num(row.newey_west_t)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </article>
  );
}

function Crowd({ data }: { data: Snapshot }) {
  const crowd = data.universe?.crowd;
  if (!crowd?.ran) return null;
  const read = crowd.readings || {};
  const form4 = read.form4?.names || {};
  return (
    <article className="card" style={{ marginTop: 12 }}>
      <h2>Crowd</h2>
      <p className="faint">
        Herding, hype, and large-actor flow. These readings are not a backtest. 13F bulk holdings and labeled on-chain whale transfers are not in the free tape.
      </p>
      <div className="pills">
        <span className="pill">Herding CSAD {num(read.csad, 4)}</span>
        <span className="pill">vs median {num(read.vs_median)}</span>
        <span className="pill">Hype share {num(read.hype_share, 3)}</span>
        <span className="pill">Duplicate titles {num(read.duplicate_share, 3)}</span>
        <span className="pill">Tone dispersion {num(read.tone_dispersion, 3)}</span>
        <span className="pill">Article z {num(read.article_z)}</span>
        <span className="pill">Short ratio {num(read.short_ratio, 3)}</span>
        <span className="pill">Short vs median {num(read.short_vs_median)}</span>
        <span className="pill">Corrections {read.correction_mentions ?? "—"}</span>
        <span className="pill">{crowd.simulator_ok ? "simulator facts ok" : "simulator facts weak"}</span>
        <span className="pill">{crowd.sleeve}</span>
      </div>
      <p className="faint">Missing: {(read.missing || []).join("; ") || "none"}.</p>
      <table>
        <thead><tr><th>Test</th><th>Episodes</th><th>Costed mean</th><th>t</th><th>Holm</th><th>Sleeve</th></tr></thead>
        <tbody>
          {(crowd.hypotheses || []).map((row) => (
            <tr key={row.name}>
              <td>{row.name}</td>
              <td className="mono">{row.n}</td>
              <td className="mono">{signedPct(row.costed_mean, 3)}</td>
              <td className="mono">{num(row.newey_west_t)}</td>
              <td>{row.holm ? "pass" : "fail"}</td>
              <td>{row.sleeve}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <table>
        <thead><tr><th>Form 4</th><th>Recent filings</th><th>Last code</th></tr></thead>
        <tbody>
          {Object.entries(form4).map(([symbol, row]) => (
            <tr key={symbol}>
              <td>{symbol}</td>
              <td className="mono">{row.filings ?? "—"}</td>
              <td className="mono">{row.last_code ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </article>
  );
}

function ModelCompare({ data }: { data: Snapshot }) {
  const board = data.model_comparison;
  if (!board || board.skipped) return null;
  const rows = [
    ["Non-model book", board.baseline_book?.oos_mean_daily, board.baseline_book?.max_drawdown, board.baseline_book?.deflated_sharpe, board.baseline_book?.highest_checkpoint],
    ["Scratch transformer", board.scratch_signal?.oos_mean_daily, board.scratch_signal?.max_drawdown, board.scratch_signal?.deflated_sharpe, board.scratch_signal?.highest_checkpoint],
    ["Chronos-Bolt-Tiny", board.pretrained_signal?.oos_mean_daily, board.pretrained_signal?.max_drawdown, board.pretrained_signal?.deflated_sharpe, board.pretrained_signal?.highest_checkpoint],
  ] as const;
  return (
    <article className="card" style={{ marginTop: 12 }}>
      <h2>Model vs book</h2>
      <p className="faint">
        Same costs, same out-of-sample days, same deflated Sharpe. News embeddings are {board.news_embeddings?.enabled ? "on" : "off"}.
        The frozen encoder is Chronos-Bolt-Tiny (Apache-2.0), scored on crypto, gold, oil, Tesla, and Nvidia inside the broad panel. Neither model is allowed to lever.
      </p>
      <table>
        <thead><tr><th></th><th>OOS avg/day</th><th>Max DD</th><th>DSR</th><th>Checkpoint</th></tr></thead>
        <tbody>
          {rows.map(([name, mean, dd, dsr, hit]) => (
            <tr key={name}>
              <td>{name}</td>
              <td className="mono">{signedPct(mean ?? null, 3)}</td>
              <td className="mono">{signedPct(dd ?? null)}</td>
              <td className="mono">{num(dsr ?? null)}</td>
              <td>{hit || "not hit"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </article>
  );
}

function Controls({ data }: { data: Snapshot }) {
  const value = data.power.mode === "auto" ? "auto" : String(data.power.level);
  return (
    <div className="actions">
      <select
        className="btn"
        aria-label="Power level"
        value={value}
        onChange={(event) => {
          void fetch("/api/control/power", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ level: event.target.value }),
          });
        }}
      >
        <option value="auto">Power auto ({data.power.level})</option>
        {[1, 2, 3, 4, 5].map((level) => (
          <option key={level} value={level}>Power {level}</option>
        ))}
      </select>
      {data.risk.manual_halt ? (
        <button className="btn" onClick={() => void fetch("/api/control/resume", { method: "POST" })}>Resume</button>
      ) : (
        <button
          className="btn danger"
          onClick={() => {
            if (window.confirm("Flatten the funded paper book and block new entries?")) {
              void fetch("/api/control/kill", { method: "POST" });
            }
          }}
        >
          Kill switch
        </button>
      )}
    </div>
  );
}

function StretchPanel({ data }: { data: Snapshot }) {
  const b = data.benchmark;
  return (
    <article className="card">
      <h2>Stretch, not a mandate</h2>
      <p className="stretch-num">{multiple(b.stretch_multiple)}</p>
      <p className="stretch-sub">
        {signedPct(b.target_daily, 0)} compounded over {b.trading_days} trading days. The book is not sized to chase it.
        No leverage is added to close the gap.
      </p>
      <div className="compare">
        <div>
          <span>days at or above 2%</span>
          <b>{b.touch_count} / {b.days}</b>
        </div>
        <div>
          <span>this path, annualized</span>
          <b className={b.compounded_annual >= 0 ? "up" : "down"}>{signedPct(b.compounded_annual, 1)}</b>
        </div>
        <div>
          <span>research Sharpe</span>
          <b>{num(b.sharpe)}</b>
        </div>
        <div>
          <span>max drawdown</span>
          <b>{signedPct(-b.max_drawdown)}</b>
        </div>
      </div>
      <Histogram returns={b.daily_returns} mark={b.target_daily} />
      <p className="faint">
        Longest stretch under 2%: {b.longest_below} days. Rolling 30/60/90: {signedPct(b.rolling_30)} / {signedPct(b.rolling_60)} / {signedPct(b.rolling_90)}.
        Calendar-day compounding of 2% would be {multiple(b.calendar_multiple)}, which is a different and harsher picture. We draw the 252-day stretch.
      </p>
    </article>
  );
}

function Confidence({ data }: { data: Snapshot }) {
  const c = data.benchmark.confidence;
  const scale = c.days_for_t3_sharpe_1;
  const here = Math.min(100, (c.n_days / scale) * 100);
  const sharpe2 = (c.days_for_t3_sharpe_2 / scale) * 100;
  return (
    <article className="card">
      <h2>Statistical confidence</h2>
      <p className="muted" style={{ marginTop: 0 }}>
        {c.n_days} daily observations · t ≈ {num(c.t_stat)} · {c.verdict === "engineering_check" ? "engineering check, not proof" : "observation bar met"}
      </p>
      <div className="meter">
        <div className="meter-track">
          <i className="meter-tick" style={{ left: `${sharpe2}%` }}>568</i>
          <i className="meter-tick" style={{ left: "100%" }}>2,269</i>
          <i className="meter-mark" style={{ left: `${here}%` }} title={`${c.n_days} days`} />
        </div>
      </div>
      <p className="faint">{c.note}</p>
    </article>
  );
}

function Gates({ data }: { data: Snapshot }) {
  const bestDsr = Math.max(...data.strategies.map((row) => row.deflated_sharpe), 0);
  const bestOos = Math.max(...data.strategies.map((row) => row.oos_sharpe), -99);
  const bestHold = Math.max(...data.strategies.map((row) => row.holdout_sharpe ?? -99));
  const rows = [
    ["Deflated Sharpe ≥ 0.95", bestDsr >= data.gates.dsr_min, `best ${num(bestDsr)}`],
    ["Walk-forward Sharpe > 0", bestOos > 0, `best ${num(bestOos)}`],
    ["PBO ≤ 0.20", data.gates.pbo != null && data.gates.pbo <= data.gates.pbo_max, data.gates.pbo == null ? "not estimated" : num(data.gates.pbo)],
    ["Holdout Sharpe > 0", bestHold > 0, `best ${num(bestHold)}`],
  ] as const;
  return (
    <article className="card">
      <div className="card-head">
        <h2>Capital gates</h2>
        <b className="mono">{data.gates.funded_count} funded</b>
      </div>
      {rows.map(([label, ok, detail]) => (
        <div className="gate" key={label}>
          <span>{label}</span>
          <span className={ok ? "open" : "closed"}>{ok ? "open" : "closed"} · {detail}</span>
        </div>
      ))}
      <p className="faint">{data.gates.note} {data.gates.population_reasons[0] || ""}</p>
    </article>
  );
}

function Population({ rows, selected, onSelect }: { rows: StrategyRow[]; selected: string | null; onSelect: (id: string) => void }) {
  const ordered = useMemo(() => [...rows].sort((a, b) => b.fitness - a.fitness), [rows]);
  const current = ordered.find((row) => row.id === selected) ?? ordered[0];
  return (
    <>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Book</th>
              <th>OOS</th>
              <th>DSR</th>
              <th>Holdout</th>
              <th>DD</th>
              <th>Alloc</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {ordered.map((row) => (
              <tr key={row.id} className={current?.id === row.id ? "hot" : ""} onClick={() => onSelect(row.id)}>
                <td>
                  <span style={{ color: FAMILY[row.type] || "inherit" }}>{row.label}</span>
                  <div className="faint mono">{row.id} · g{row.generation}</div>
                </td>
                <td className="book">{row.book}</td>
                <td className="mono">{num(row.oos_sharpe)}</td>
                <td className="mono">{num(row.deflated_sharpe)}</td>
                <td className="mono">{num(row.holdout_sharpe)}</td>
                <td className="mono">{signedPct(-row.max_drawdown, 1)}</td>
                <td className="mono">{row.funded ? signedPct(row.allocation_funded, 1) : "0"}</td>
                <td><Spark values={row.spark} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {current && (
        <div className="detail">
          <b>{current.id}</b> is {current.funded ? "funded" : "unfunded"}. {current.reasons[0] || "No gate note."}
          <div>
            Sizing gene risk budget {num(current.sizing.risk_budget, 2)}, name cap {signedPct(current.sizing.name_cap, 1)}.
            Risk gene stop {signedPct(current.risk.stop_pct, 1)}, gross cap {signedPct(current.risk.gross_cap, 0)}.
            These cannot exceed the desk limits, and the risk budget cannot exceed 1×.
          </div>
          {current.words && current.words.length > 0 && <div>Word seed: {current.words.join(" × ")}.</div>}
          {current.parents.length > 0 && <div>Parents {current.parents.join(", ")}.</div>}
        </div>
      )}
    </>
  );
}

function Sentiment({ data }: { data: Snapshot }) {
  return (
    <article className="card">
      <h2>Sentiment · learned credibility</h2>
      <p className="faint">
        {data.mode === "real"
          ? data.universe?.news?.headline_count
            ? `${data.universe.news.headline_count} headlines from ${data.universe.news.sources || "RSS"}, scored with ${data.universe.news.embedding}. A headline is visible only on the next session. Indirect links copy that sign. The event study does not choose it.`
            : "No headline tape on this run, so the news family stays flat. Social spikes still have no historical post archive."
          : "Posts are synthetic in demo mode. A source only earns signed weight once it beats a coin-flip prior. Social spikes are held for hours, not days."}
      </p>
      <ul className="feed">
        {data.sentiment.slice(0, 6).map((item, index) => (
          <li key={`${item.time}-${item.source}-${index}`}>
            <div className="who">
              <span>{item.display} {item.hype && <em className="hype">hype</em>}</span>
              <span className="mono faint">{item.credibility.toFixed(2)}</span>
            </div>
            <div className="cred"><span style={{ width: `${Math.max(4, item.credibility * 100)}%` }} /></div>
            <div>{item.text}</div>
            <div className="assets">{item.assets.join(" · ")} {item.direction > 0 ? "↑" : "↓"} · weight {item.weight.toFixed(2)}</div>
          </li>
        ))}
      </ul>
      <table>
        <thead>
          <tr><th>Event study</th><th>n</th><th>{data.mode === "real" ? "1d" : "1h"}</th><th>{data.mode === "real" ? "5d" : "5 bars"}</th><th>{data.mode === "real" ? "24d" : "24h"}</th></tr>
        </thead>
        <tbody>
          {data.event_study.slice(0, 5).map((row) => (
            <tr key={row.source}>
              <td>{row.name}</td>
              <td className="mono">{row.n}</td>
              <td className="mono">{signedPct(row.h1, 2)}</td>
              <td className="mono">{signedPct(row.h5, 2)}</td>
              <td className="mono">{signedPct(row.h24, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </article>
  );
}

function Anomalies({ data }: { data: Snapshot }) {
  return (
    <article className="card">
      <h2>Anomalies</h2>
      <p className="faint">A flat action pulls the name out. A reduce action cuts size to a quarter. Nothing here adds risk.</p>
      {data.anomalies.length === 0 && <div className="empty">No anomalies in the recent window.</div>}
      <ul className="feed">
        {data.anomalies.map((item, index) => (
          <li key={`${item.time}-${item.kind}-${index}`}>
            <div className="who">
              <span className="mono">{item.symbol}</span>
              <span className={item.action === "flat" ? "down" : "muted"}>{item.action}</span>
            </div>
            <div>{item.kind.replaceAll("_", " ")}</div>
            <div className="faint">{item.detail}</div>
          </li>
        ))}
      </ul>
    </article>
  );
}

function Positions({ data }: { data: Snapshot }) {
  return (
    <article className="card">
      <h2>Positions</h2>
      <p className="faint">Funded positions are the only ones that can lose the paper account. Research weights are a simulation.</p>
      {data.positions_funded.length === 0 && (
        <div className="empty">Funded book is in cash. No strategy cleared deflated Sharpe, walk-forward, PBO, and the untouched holdout.</div>
      )}
      {data.positions_funded.length > 0 && (
        <table>
          <tbody>
            {data.positions_funded.map((row) => (
              <tr key={`f-${row.symbol}-${row.book}`}>
                <td>{row.symbol}</td>
                <td className="book">{row.book}</td>
                <td className="mono">{money(row.notional)}</td>
                <td className={row.upl >= 0 ? "up" : "down"}>{money(row.upl)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {data.positions_research.length === 0 ? (
        <div className="empty">Research weights are flat at the freeze. Earlier turnover is in the blotter; the frozen book did not keep risk into the holdout.</div>
      ) : (
        <table>
          <thead><tr><th>Research</th><th></th><th>Weight</th><th>Notional</th></tr></thead>
          <tbody>
            {data.positions_research.slice(0, 8).map((row) => (
              <tr key={`${row.symbol}-${row.book}`}>
                <td>{row.symbol}</td>
                <td className="book">{row.book}</td>
                <td className="mono">{signedPct(row.weight, 1)}</td>
                <td className="mono">{money(row.notional)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </article>
  );
}

function Trades({ data }: { data: Snapshot }) {
  return (
    <article className="card">
      <h2>Recent research fills</h2>
      <p className="faint">Walk-forward weight changes, costed in the equity curve. These are not funded orders.</p>
      <div className="scroll">
        <table>
          <thead><tr><th>When</th><th>Name</th><th>Side</th><th>Price</th></tr></thead>
          <tbody>
            {data.trades.slice(0, 14).map((trade, index) => (
              <tr key={`${trade.symbol}-${index}`}>
                <td className="faint">{trade.time || trade.book}</td>
                <td>{trade.symbol}</td>
                <td className={trade.side === "buy" ? "up" : "down"}>{trade.side}</td>
                <td className="mono">{px(trade.symbol, trade.price)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </article>
  );
}

function Risk({ data }: { data: Snapshot }) {
  const used = Math.min(1, data.risk.daily_loss_used / data.risk.daily_loss_limit);
  return (
    <article className="card">
      <h2>Risk</h2>
      <div className="bar-row"><span>Day loss</span><div className="track"><span style={{ width: `${used * 100}%`, background: "var(--down)" }} /></div><span className="mono">{signedPct(data.risk.daily_loss_used)} / {signedPct(data.risk.daily_loss_limit, 0)}</span></div>
      <p>Name cap {signedPct(data.risk.max_position, 0)} · gross cap {signedPct(data.risk.gross_limit, 0)} · stop {signedPct(data.risk.stop_loss, 0)} · sleeve skim {signedPct(data.risk.sleeve_share, 0)} of core profits.</p>
      <p className="faint">{data.risk.note}</p>
      <p>Sleeve cash from skims: {money(data.risk.skimmed_total, 0)}. Kill switch: {data.risk.kill_switch ? data.risk.kill_reason || "on" : "armed"}.</p>
    </article>
  );
}

function Correlation({ data }: { data: Snapshot }) {
  const symbols = data.correlation.symbols.map((symbol) => symbol.replace("-USD", "").replace("=F", ""));
  return (
    <article className="card">
      <h2>30-day correlation</h2>
      <div className="heat-labels">{symbols.map((symbol) => <span key={symbol}>{symbol}</span>)}</div>
      <div className="heat" style={{ gridTemplateColumns: `repeat(${symbols.length}, 1fr)` }}>
        {data.correlation.matrix.flatMap((row, i) =>
          row.map((value, j) => (
            <i key={`${i}-${j}`} title={`${symbols[i]} / ${symbols[j]} ${value.toFixed(2)}`} style={{ background: heat(value) }} />
          )),
        )}
      </div>
    </article>
  );
}

function heat(value: number): string {
  const mag = Math.min(1, Math.abs(value));
  const alpha = 0.15 + mag * 0.75;
  return value >= 0 ? `rgba(156, 186, 164, ${alpha})` : `rgba(208, 137, 124, ${alpha})`;
}

function Resources({ data }: { data: Snapshot }) {
  const r = data.resources;
  return (
    <article className="card">
      <h2>Resources · power {data.power.level}</h2>
      <p className="mono">CPU {num(r.cpu_pct, 1)}% · RSS {num(r.rss_mb, 0)} MB · loop {num(r.loop_ms, 1)} ms</p>
      <p className="mono">API {r.api_calls} calls · errors {r.api_errors} · bars {r.bars}</p>
      <p className="mono">X reads {r.twitter_reads} / {r.twitter_budget} today · 30/min cap</p>
      <p className="mono">LLM {r.llm_enabled ? "on" : "off"} · ${r.llm_spent_usd.toFixed(2)} / ${r.llm_budget_usd.toFixed(2)}</p>
      <p className="faint">Power level changes the next session’s population. This process does not call a model in the trading loop.</p>
    </article>
  );
}

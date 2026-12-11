export type CurvePoint = {
  t: string;
  research: number;
  funded: number;
  stretch: number;
  holdout: boolean;
  live?: boolean;
};

export type StrategyRow = {
  id: string;
  type: string;
  label: string;
  book: string;
  generation: number;
  parents: string[];
  params: Record<string, number>;
  sizing: Record<string, number>;
  risk: Record<string, number>;
  eligible: boolean;
  fitness: number;
  allocation_research: number;
  allocation_funded: number;
  oos_sharpe: number;
  is_sharpe: number;
  deflated_sharpe: number;
  max_drawdown: number;
  win_rate: number;
  profit_factor: number | null;
  stretch_touch_rate: number;
  n_days: number;
  n_trades: number;
  holdout_sharpe: number | null;
  funded: boolean;
  reasons: string[];
  spark: number[];
  words?: string[];
  holdout_mean?: number | null;
  holdout_days?: number;
};

export type Snapshot = {
  ready: boolean;
  mode: string;
  live_trading: string;
  demo_time: string;
  wall_time: string;
  warnings: string[];
  power: { level: number; mode: string; population: number; poll_seconds: number };
  benchmark: {
    target_daily: number;
    trading_days: number;
    stretch_multiple: number;
    stretch_return: number;
    calendar_multiple: number;
    touch_count: number;
    days: number;
    touch_rate: number;
    longest_below: number;
    compounded_annual: number;
    sharpe: number;
    sortino: number;
    max_drawdown: number;
    profit_factor: number | null;
    win_rate: number;
    rolling_30: number | null;
    rolling_60: number | null;
    rolling_90: number | null;
    daily_returns: number[];
    confidence: {
      n_days: number;
      sharpe: number;
      t_stat: number;
      days_for_t3_sharpe_2: number;
      days_for_t3_sharpe_1: number;
      days_for_t3_at_observed_sharpe: number | null;
      fraction_of_bar: number;
      verdict: string;
      note: string;
    };
  };
  gates: {
    pbo: number | null;
    pbo_max: number;
    dsr_min: number;
    n_trials: number;
    holdout_days: number;
    funded_count: number;
    population_reasons: string[];
    frozen: boolean;
    note: string;
  };
  equity: {
    research_total: number;
    funded_total: number;
    research_core: number;
    research_sleeve: number;
    funded_core: number;
    funded_sleeve: number;
    funded_cash: number;
    initial: number;
    research_return: number;
    curve: CurvePoint[];
  };
  strategies: StrategyRow[];
  generations: { generation: number; best_fitness: number; median_fitness: number; born: number; culled: number; live?: boolean }[];
  anomalies: { time: string; symbol: string; kind: string; action: string; detail: string }[];
  sentiment: { time: string; source: string; display: string; credibility: number; text: string; assets: string[]; direction: number; weight: number; demo: boolean; hype: boolean }[];
  event_study: { source: string; name: string; n: number; h1: number | null; h5?: number | null; h24: number | null; decays: boolean }[];
  sources: { id: string; name: string; kind: string; credibility: number; trials: number; status: string }[];
  positions_research: { symbol: string; book: string; weight: number; notional: number; price: number; qty: number; source: string }[];
  positions_funded: { symbol: string; book: string; qty: number; avg_price: number; price: number; notional: number; upl: number; source: string }[];
  trades: { time?: string; symbol: string; book: string; side: string; price: number; notional?: number; qty?: number; fee?: number; reason: string; source?: string; weight_change?: number }[];
  risk: {
    kill_switch: boolean;
    kill_reason: string;
    manual_halt: boolean;
    daily_loss_limit: number;
    daily_loss_used: number;
    gross_limit: number;
    max_position: number;
    stop_loss: number;
    sleeve_share: number;
    sleeve_equity: number;
    skimmed_total: number;
    leverage_cap: number;
    events: { kind: string; detail: string }[];
    note: string;
  };
  resources: {
    cpu_pct: number;
    rss_mb: number;
    api_calls: number;
    api_errors: number;
    cache_hits: number;
    cache_misses: number;
    llm_spent_usd: number;
    llm_budget_usd: number;
    llm_enabled: boolean;
    loop_ms: number;
    bars: number;
    twitter_reads: number;
    twitter_budget: number;
  };
  correlation: { symbols: string[]; matrix: number[][] };
  markets: { symbol: string; name: string; class: string; venue: string; reputable: boolean; price: number; change_24h: number; regime: string }[];
  trials_total: number;
  generation: number;
  boot_ms: number;
  venues: string[];
  milestones?: {
    days: number;
    min_days: number;
    mean_daily: number;
    max_drawdown: number;
    deflated_sharpe: number;
    enough_days: boolean;
    highest_hit: string | null;
    sample: string;
    note: string;
    checkpoints: { label: string; level: number; hit: boolean; status: string; checkpoint_1?: boolean; goal?: boolean }[];
  };
  lockdown?: { triggered: boolean; count: number; headline: string };
  attribution?: {
    by_class: { asset_class: string; symbols: number; contribution: number }[];
    by_family: { family: string; label: string; n: number; funded: number; research_alloc: number; best_oos_sharpe: number; best_deflated_sharpe: number; word_seeds: string[][] }[];
  };
  ideas?: { id: string; words: string[]; family: string }[];
  model_comparison?: {
    skipped?: boolean;
    model_used?: string;
    baseline_book?: {
      research_return: number;
      oos_mean_daily: number;
      max_drawdown: number;
      deflated_sharpe: number;
      highest_checkpoint: string | null;
      funded_count: number;
    };
    scratch_signal?: {
      oos_mean_daily: number;
      max_drawdown: number;
      deflated_sharpe: number;
      highest_checkpoint: string | null;
      oos_days: number;
    };
    pretrained_signal?: {
      available?: boolean;
      reason?: string;
      encoder?: string;
      oos_mean_daily?: number;
      max_drawdown?: number;
      deflated_sharpe?: number;
      highest_checkpoint?: string | null;
      oos_days?: number;
    };
    news_embeddings?: { enabled: boolean; model?: string };
  } | null;
  universe?: {
    symbols?: number;
    bars?: number;
    survivorship?: string;
    by_class?: Record<string, number>;
    intraday_crypto?: IntradayBook;
    intraday_equity?: IntradayBook;
    intraday_crypto_15m?: IntradayBook;
    crowd?: {
      ran?: boolean;
      sleeve?: string;
      pbo?: number | null;
      simulator_ok?: boolean;
      hypotheses?: {
        name: string;
        n: number;
        costed_mean: number | null;
        newey_west_t: number | null;
        deflated_sharpe?: number | null;
        holm: boolean;
        sleeve: string;
      }[];
      readings?: {
        csad?: number | null;
        vs_median?: number | null;
        short_ratio?: number | null;
        short_vs_median?: number | null;
        article_z?: number | null;
        hype_share?: number | null;
        duplicate_share?: number | null;
        correction_mentions?: number | null;
        tone_dispersion?: number | null;
        missing?: string[];
        form4?: { names?: Record<string, { filings: number | null; last_code: string | null }> };
      };
    };
    shortvol?: {
      ran?: boolean;
      sleeve?: string;
      pbo?: number | null;
      hypotheses?: {
        name: string;
        n: number;
        costed_mean: number | null;
        newey_west_t: number | null;
        holm?: boolean;
        sleeve?: string;
      }[];
      years?: { year: string; n: number; costed_mean: number | null; newey_west_t: number | null }[];
      regimes?: { name: string; n: number; costed_mean: number | null; newey_west_t: number | null }[];
    };
    ga_big?: {
      ran?: boolean;
      names?: number;
      trials?: number;
      sleeve?: string;
      pbo?: number | null;
      champion?: { costed_mean?: number | null; newey_west_t?: number | null; n?: number; stat_pass?: boolean; sleeve?: string; deflated_sharpe?: number };
      ensemble?: { costed_mean?: number | null; newey_west_t?: number | null; n?: number; stat_pass?: boolean; sleeve?: string };
    };
    ga_search?: {
      ran?: boolean;
      names?: number;
      trials?: number;
      sleeve?: string;
      pbo?: number | null;
      champion?: { costed_mean?: number | null; newey_west_t?: number | null; n?: number; stat_pass?: boolean; sleeve?: string; deflated_sharpe?: number };
      ensemble?: { costed_mean?: number | null; newey_west_t?: number | null; n?: number; stat_pass?: boolean; sleeve?: string };
    };
    fresh_ideas?: {
      ran?: boolean;
      names?: number;
      sleeve?: string;
      pbo?: number | null;
      hypotheses?: { name: string; n: number; costed_mean: number | null; newey_west_t: number | null; holm: boolean; stat_pass: boolean; sleeve: string }[];
    };
    fade_holdout?: {
      ran?: boolean;
      sleeve?: string;
      funded?: boolean;
      headlines?: number;
      events?: number;
      h4?: { n_nonoverlapping?: number; costed_mean?: number | null; newey_west_t?: number | null; stat_pass?: boolean };
      h5?: { n_nonoverlapping?: number; costed_mean?: number | null; newey_west_t?: number | null; stat_pass?: boolean };
      gates?: { deflated_sharpe?: number; pbo?: number | null; pre_holdout_sharpe?: number; holdout_sharpe?: number; gates_pass?: boolean };
    };
    news?: {
      headline_count?: number;
      event_count?: number;
      embedding?: string;
      sources?: string;
      gdelt?: string;
      note?: string;
      confirmation?: {
        n?: number;
        costed_fade_1?: number | null;
        fade_mean_1?: number | null;
        fade_mean_5?: number | null;
        fade_mean_24?: number | null;
      };
    };
  } | null;
};

type IntradayBook = {
  note?: string;
  mean_daily?: number | null;
  days?: number;
  funded_count?: number;
  max_drawdown?: number;
  deflated_sharpe?: number;
  highest_hit?: string | null;
};

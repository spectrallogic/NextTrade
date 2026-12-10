# Going live

NextTrade v1 will not send a live order, deposit, or withdrawal. That is a hard disable in code, not a comment. `NEXTTRADE_LIVE_TRADING_ENABLED=true` plus the confirmation phrase `I_UNDERSTAND_REAL_CAPITAL_AT_RISK` still raises `LiveTradingDisabled` before any adapter runs. The Alpaca paper and Coinbase sandbox adapters are stubs with the same gate. The paper broker's `deposit` and `withdraw` methods raise as well. Starting cash exists only as a simulated constructor argument.

This document is the checklist for a future version. It is not an implementation.

## What would have to be true first

1. A separate security review of the order path, the secret store, and the kill switch. The research loop in this repo is not that review.
2. The statistical gates (deflated Sharpe, walk-forward, PBO/CSCV, and a fresh untouched holdout) would need to be treated as necessary but not sufficient. Weeks of paper trading are an engineering check. A t-statistic of 3 needs on the order of 568 daily observations at a Sharpe of 2 and 2,269 at a Sharpe of 1.
3. The 2%/day stretch would stay a reporting line. It must not become a reason to add leverage, martingale sizing, or a looser stop.
4. Legal and brokerage agreements for the actual account, in the owner's name, with the owner present for any enablement. An agent or a config flag is not authorization.

## Keys

Future live broker keys must be **trade-only**.

- Create the key on the venue with trading permission only.
- Withdrawals, transfers, and funding scopes stay off. `assert_trade_only_scopes` refuses a key that includes `withdraw`, `transfer`, `funding`, `send`, or `wallet:withdrawal`, and a future adapter must call that check before the hard disable is ever lifted.
- The key must not be able to change the account's withdrawal address.
- Store it in a secret manager or, on a single VPS, in an untracked environment file. Never commit it. `.env` is gitignored; `.env.example` holds empty placeholders.
- Prefer a venue IP allowlist limited to the host that runs the desk.
- Use a separate read-only key for any reporting process.
- Rotate the trade key on a schedule and immediately if the host is suspect.

Even a trade-only key can lose money. It must not be able to move the balance off the venue. Withdrawals, if they ever exist, belong on a different key, a different process, and a manual approval that this codebase does not provide.

## What the code would still need

- An audited order adapter with explicit timeouts, idempotency keys, and reconciliation against venue fills.
- The same fee, spread, and slippage assumptions replaced by actual fill reports.
- A kill switch that flattens through the venue, not only the paper book, and a daily loss limit that cannot be widened by a strategy gene.
- A new untouched holdout after any change to the population or the cost model. Re-using the holdout that already failed (or passed) is not a second test.
- No LLM in the order path. The current budget hook stays out of the hot loop.

Until those exist, leave `NEXTTRADE_LIVE_TRADING_ENABLED` false and do not point this process at a funded account.

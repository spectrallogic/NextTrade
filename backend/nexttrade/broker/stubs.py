"""Broker adapters that do not trade.

v1 refuses every live and sandbox order. A future implementation must also
refuse any key that can withdraw.
"""

from __future__ import annotations

from nexttrade.config import LiveTradingDisabled, Settings, assert_live_allowed

# Scopes that can move funds off a venue. Trade-only keys must not include these.
WITHDRAWAL_SCOPES = frozenset(
    {
        "withdraw",
        "withdrawal",
        "transfer",
        "wallet:withdrawal",
        "wallet:withdrawals",
        "funding",
        "send",
    }
)


def assert_trade_only_scopes(scopes: set[str] | list[str] | tuple[str, ...]) -> None:
    """Reject keys that can withdraw. Call this before any future live adapter runs."""
    normalized = {str(scope).strip().lower() for scope in scopes}
    blocked = sorted(WITHDRAWAL_SCOPES.intersection(normalized))
    if blocked:
        raise LiveTradingDisabled(
            "Broker key includes withdrawal scope "
            f"{blocked}. NextTrade refuses keys that can move funds off the venue. "
            "Provision a trade-only key with withdrawals disabled at the exchange, "
            "and keep that key out of the repo."
        )


class DisabledAdapter:
    """Stub for Alpaca paper, Coinbase sandbox, and anything else that could send an order."""

    def __init__(self, name: str) -> None:
        self.name = name

    def submit_order(self, settings: Settings, order: dict, scopes: set[str] | None = None) -> None:
        del order
        if scopes is not None:
            assert_trade_only_scopes(scopes)
        assert_live_allowed(settings)
        raise LiveTradingDisabled(f"{self.name} has no execution path in v1.")

    def withdraw(self, settings: Settings, amount: float, scopes: set[str] | None = None) -> None:
        del amount
        if scopes is not None:
            assert_trade_only_scopes(scopes)
        assert_live_allowed(settings)
        raise LiveTradingDisabled(f"{self.name} cannot withdraw in v1.")


def alpaca_paper() -> DisabledAdapter:
    return DisabledAdapter("alpaca-paper")


def coinbase_sandbox() -> DisabledAdapter:
    return DisabledAdapter("coinbase-sandbox")

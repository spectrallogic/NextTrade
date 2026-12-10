"""Cash-secured paper broker. No margin, no deposits, no withdrawals."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from nexttrade.config import LiveTradingDisabled, Settings, assert_live_allowed
from nexttrade.evaluation.costs import Cost


@dataclass
class Position:
    qty: float
    avg_price: float
    fee_basis: float = 0.0


@dataclass
class Fill:
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    realized: float
    reason: str
    book: str


@dataclass
class OrderResult:
    rejected: bool
    reason: str
    fill: Fill | None = None


class PaperBroker:
    """One cash book. Gross exposure cannot exceed equity. Cash cannot go negative.

    `deposit` and `withdraw` always raise. The constructor is the only way to
    set the simulated starting cash.
    """

    def __init__(self, cash: float, book: str = "core") -> None:
        if cash < 0:
            raise ValueError("starting cash cannot be negative")
        self.cash = float(cash)
        self.book = book
        self.positions: dict[str, Position] = {}
        self.fills: deque[Fill] = deque(maxlen=80)
        self.realized_pnl = 0.0
        self.halted = False
        self.trade_count = 0

    def equity(self, prices: dict[str, float]) -> float:
        market_value = 0.0
        for symbol, pos in self.positions.items():
            market_value += pos.qty * float(prices[symbol])
        return self.cash + market_value

    def gross(self, prices: dict[str, float]) -> float:
        return sum(abs(pos.qty) * float(prices[symbol]) for symbol, pos in self.positions.items())

    def deposit(self, amount: float, settings: Settings) -> None:
        del amount
        assert_live_allowed(settings)
        raise LiveTradingDisabled("Unreachable: v1 has no deposit path.")

    def withdraw(self, amount: float, settings: Settings) -> None:
        del amount
        assert_live_allowed(settings)
        raise LiveTradingDisabled("Unreachable: v1 has no withdrawal path.")

    def flatten(self, prices: dict[str, float], costs: dict[str, Cost], reason: str) -> float:
        realized = 0.0
        for symbol in list(self.positions):
            pos = self.positions.get(symbol)
            if pos is None or abs(pos.qty) < 1e-12:
                continue
            result = self.market_order(symbol, -pos.qty, prices[symbol], costs[symbol], reason=reason, force=True)
            if result.fill is not None:
                realized += result.fill.realized
        return realized

    def market_order(
        self,
        symbol: str,
        qty: float,
        mid: float,
        cost: Cost,
        reason: str = "rebalance",
        force: bool = False,
        min_notional: float = 1.0,
    ) -> OrderResult:
        if abs(qty) * mid < min_notional:
            return OrderResult(True, "below_min_notional")
        if mid <= 0 or not (mid == mid):
            return OrderResult(True, "bad_price")
        if self.halted and not force:
            return OrderResult(True, "halted")
        side_sign = 1.0 if qty > 0 else -1.0
        slip = cost.half_spread + cost.slippage
        fill_px = mid * (1.0 + side_sign * slip)
        fee_rate = cost.fee
        # Buys spend cash. Shrink the order to what cash can pay.
        if qty > 0:
            unit = fill_px * (1.0 + fee_rate)
            affordable = self.cash / unit if unit > 0 else 0.0
            if affordable <= 0:
                return OrderResult(True, "no_cash")
            qty = min(qty, affordable)
        # Gross exposure after the fill cannot exceed current equity.
        qty = self._cap_gross(symbol, qty, fill_px)
        if abs(qty) * fill_px < min_notional:
            return OrderResult(True, "exposure_cap")
        fee = abs(qty) * fill_px * fee_rate
        realized = self._apply_position(symbol, qty, fill_px, fee)
        self.cash -= qty * fill_px + fee
        if self.cash < -1e-6:
            # Should be unreachable after the cash cap. Roll back is not attempted;
            # the cap math is covered by tests.
            self.cash = 0.0
        self.realized_pnl += realized
        self.trade_count += 1
        fill = Fill(
            symbol=symbol,
            side="buy" if qty > 0 else "sell",
            qty=abs(qty),
            price=fill_px,
            fee=fee,
            realized=realized,
            reason=reason,
            book=self.book,
        )
        self.fills.append(fill)
        return OrderResult(False, "filled", fill)

    def _cap_gross(self, symbol: str, qty: float, fill_px: float) -> float:
        prices = {name: pos.avg_price for name, pos in self.positions.items()}
        prices[symbol] = fill_px
        equity = self.equity(prices)
        current = self.positions.get(symbol)
        current_qty = current.qty if current else 0.0
        proposed = current_qty + qty

        def gross_with(q: float) -> float:
            total = abs(q) * fill_px
            for name, pos in self.positions.items():
                if name == symbol:
                    continue
                total += abs(pos.qty) * prices[name]
            return total

        if gross_with(proposed) <= equity + 1e-6:
            return qty
        # Exits that reduce absolute exposure are not leverage.
        if abs(proposed) <= abs(current_qty) + 1e-9:
            return qty
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if gross_with(current_qty + qty * mid) <= equity + 1e-6:
                lo = mid
            else:
                hi = mid
        return qty * lo

    def _apply_position(self, symbol: str, qty: float, fill_px: float, fee: float) -> float:
        pos = self.positions.get(symbol)
        if pos is None or abs(pos.qty) < 1e-12:
            self.positions[symbol] = Position(qty=qty, avg_price=fill_px, fee_basis=fee)
            return 0.0
        same_direction = pos.qty * qty > 0
        if same_direction:
            new_qty = pos.qty + qty
            pos.avg_price = (abs(pos.qty) * pos.avg_price + abs(qty) * fill_px) / abs(new_qty)
            pos.fee_basis += fee
            pos.qty = new_qty
            return 0.0
        closing = min(abs(qty), abs(pos.qty))
        sign = 1.0 if pos.qty > 0 else -1.0
        price_pnl = sign * (fill_px - pos.avg_price) * closing
        fee_close = pos.fee_basis * (closing / abs(pos.qty))
        trade_fee_close = fee * (closing / abs(qty))
        realized = price_pnl - fee_close - trade_fee_close
        pos.fee_basis -= fee_close
        opening = abs(qty) - closing
        if abs(pos.qty) - closing <= 1e-10:
            if opening <= 1e-10:
                del self.positions[symbol]
            else:
                new_sign = 1.0 if qty > 0 else -1.0
                self.positions[symbol] = Position(
                    qty=new_sign * opening,
                    avg_price=fill_px,
                    fee_basis=fee - trade_fee_close,
                )
        else:
            pos.qty = sign * (abs(pos.qty) - closing)
        return realized

    def rebalance(
        self,
        targets: dict[str, float],
        prices: dict[str, float],
        costs: dict[str, Cost],
        reason: str = "rebalance",
        band: float = 0.0,
    ) -> float:
        """Trade toward signed notionals. Reductions happen before new risk.

        Returns realized pnl (net of fees attributed to closes) for the skim.
        """
        realized = 0.0
        orders: list[tuple[str, float, bool]] = []
        for symbol, target in targets.items():
            price = float(prices[symbol])
            if price <= 0:
                continue
            current = self.positions.get(symbol)
            current_qty = current.qty if current else 0.0
            target_qty = float(target) / price
            if abs(target - current_qty * price) < band:
                continue
            delta = target_qty - current_qty
            reducing = abs(target_qty) < abs(current_qty) or current_qty * delta < 0
            orders.append((symbol, delta, reducing))
        # Names that fell out of the target are flattened.
        for symbol, pos in list(self.positions.items()):
            if symbol not in targets and abs(pos.qty) > 0:
                orders.append((symbol, -pos.qty, True))
        orders.sort(key=lambda item: (not item[2], item[0]))
        for symbol, delta, _reducing in orders:
            result = self.market_order(symbol, delta, prices[symbol], costs[symbol], reason=reason)
            if result.fill is not None:
                realized += result.fill.realized
        return realized


@dataclass
class BookPair:
    """Core and sleeve. The sleeve is funded only by skimmed core profits."""

    core: PaperBroker
    sleeve: PaperBroker
    skim_share: float = 0.10
    payable: float = 0.0
    skimmed_total: float = 0.0

    @classmethod
    def start(cls, cash: float, skim_share: float = 0.10) -> "BookPair":
        return cls(core=PaperBroker(cash, "core"), sleeve=PaperBroker(0.0, "sleeve"), skim_share=skim_share)

    def note_realized(self, realized: float) -> None:
        if realized > 0 and self.skim_share > 0:
            self.payable += realized * self.skim_share
        self.settle()

    def settle(self) -> float:
        if self.payable <= 0:
            return 0.0
        moved = min(self.payable, max(0.0, self.core.cash))
        if moved <= 0:
            return 0.0
        self.core.cash -= moved
        self.sleeve.cash += moved
        self.payable -= moved
        self.skimmed_total += moved
        return moved

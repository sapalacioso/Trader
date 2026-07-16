"""Portfolio state: equity, open positions, and drawdown circuit breaker."""

from __future__ import annotations

import logging
from typing import Any

import alpaca_trade_api as tradeapi

logger = logging.getLogger(__name__)


class Portfolio:
    """Tracks account equity, open positions, and peak-equity drawdown risk."""

    MAX_DRAWDOWN_FRACTION: float = 0.10  # Halt if equity falls >10% from peak

    def __init__(self, api: tradeapi.REST) -> None:
        """
        Args:
            api: Authenticated Alpaca REST client.
        """
        self.api = api
        self.peak_equity: float | None = None
        self.halt_trading: bool = False

    def get_equity(self) -> float:
        """
        Fetch current total account equity and update the peak high-water mark.

        Returns:
            Current equity as a float.
        """
        account = self.api.get_account()
        equity = float(account.equity)

        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity

        return equity

    def get_positions(self) -> dict[str, dict[str, Any]]:
        """
        Fetch currently open positions as a symbol-keyed dictionary.

        Returns:
            Mapping of symbol -> position details including ``qty``, ``side``,
            ``market_value``, ``avg_entry_price``, and ``unrealized_pl``.
        """
        positions = self.api.list_positions()
        result: dict[str, dict[str, Any]] = {}

        for position in positions:
            symbol = str(position.symbol)
            qty = float(position.qty)
            result[symbol] = {
                "qty": qty,
                "side": "long" if qty > 0 else "short",
                "market_value": float(position.market_value),
                "avg_entry_price": float(position.avg_entry_price),
                "unrealized_pl": float(position.unrealized_pl),
                "current_price": float(position.current_price),
            }

        return result

    def check_circuit_breaker(self) -> bool:
        """
        Halt trading if equity has dropped more than 10% from peak equity.

        Peak equity is tracked across calls to :meth:`get_equity`. Once the
        breaker trips, ``halt_trading`` stays ``True`` until reset externally.

        Returns:
            ``True`` if trading must be halted; ``False`` otherwise.
        """
        if self.halt_trading:
            return True

        equity = self.get_equity()

        if self.peak_equity is None:
            return False

        drawdown = (self.peak_equity - equity) / self.peak_equity
        if drawdown > self.MAX_DRAWDOWN_FRACTION:
            self.halt_trading = True
            logger.warning(
                "Circuit breaker tripped: equity=%.2f peak=%.2f drawdown=%.2f%%",
                equity,
                self.peak_equity,
                drawdown * 100,
            )
            return True

        return False

    def reset_circuit_breaker(self) -> None:
        """Clear the halt flag (does not reset peak equity)."""
        self.halt_trading = False

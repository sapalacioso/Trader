"""Portfolio state: equity, open positions, and drawdown circuit breaker."""

from __future__ import annotations

import logging
from typing import Any

import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import APIError

logger = logging.getLogger(__name__)


def _symbol_candidates(symbol: str) -> list[str]:
    """Return unique ticker forms (slash vs compact crypto symbols)."""
    candidates = [symbol, symbol.replace("/", ""), symbol.replace("-", "/")]
    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique.append(candidate)
    return unique


def _is_missing_position(exc: APIError) -> bool:
    """True when Alpaca reports no open position for the queried symbol."""
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    text = str(exc).lower()
    return "not found" in text or "does not exist" in text


def _position_payload(position: Any) -> dict[str, Any]:
    """Normalize an Alpaca Position object into the bot's dict shape."""
    qty = float(position.qty)
    return {
        "qty": qty,
        "side": "long" if qty > 0 else "short",
        "market_value": float(position.market_value),
        "avg_entry_price": float(position.avg_entry_price),
        "unrealized_pl": float(position.unrealized_pl),
        "current_price": float(position.current_price),
    }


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

    def get_position(self, symbol: str) -> dict[str, Any] | None:
        """
        Fetch the live Alpaca position for one symbol.

        Queries ``GET /v2/positions/{symbol}`` (not the bulk list). Tries slash
        and compact crypto tickers (``BTC/USD`` vs ``BTCUSD``). Returns
        ``None`` when Alpaca reports no open position (HTTP 404).

        Args:
            symbol: Strategy ticker, e.g. ``QQQ`` or ``BTC/USD``.

        Returns:
            Position details including ``qty``, or ``None`` if flat.
        """
        last_missing: APIError | None = None
        for candidate in _symbol_candidates(symbol):
            try:
                position = self.api.get_position(candidate)
            except APIError as exc:
                if _is_missing_position(exc):
                    last_missing = exc
                    continue
                raise
            return _position_payload(position)

        if last_missing is not None:
            logger.debug("No Alpaca position for %s: %s", symbol, last_missing)
        return None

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

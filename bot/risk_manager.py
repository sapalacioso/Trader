"""Risk management: ATR volatility, position sizing, and correlation filters."""

from __future__ import annotations

import logging
from typing import Any, Mapping

import pandas as pd

logger = logging.getLogger(__name__)


class RiskManager:
    """Enforces volatility-based sizing and cross-asset correlation constraints."""

    ATR_PERIOD: int = 14
    RISK_FRACTION: float = 0.01  # 1% of equity per 1 ATR adverse move
    # Hard portfolio ceiling: min(20% of equity, $20k) notional per trade.
    MAX_ALLOCATION_FRACTION: float = 0.20
    MAX_POSITION_NOTIONAL_USD: float = 20_000.0
    # Alpaca fractional-share minimum for equity orders.
    MIN_FRACTIONAL_QTY: float = 0.01
    QTY_PRECISION: int = 4

    # Symbols treated as equivalent for the BTC long correlation gate.
    _BTC_SYMBOLS: frozenset[str] = frozenset({"BTC/USD", "BTCUSD", "BTC-USD"})

    def calculate_atr(
        self,
        df: pd.DataFrame,
        period: int = ATR_PERIOD,
    ) -> float:
        """
        Compute the period-length Average True Range from OHLCV history.

        Expects a DataFrame with ``high``, ``low``, and ``close`` columns
        (case-insensitive). Uses a simple rolling mean of True Range.

        Args:
            df: Historical bars with at least ``period + 1`` rows.
            period: ATR lookback window (default 14).

        Returns:
            The most recent ATR value as a float.

        Raises:
            ValueError: If required columns are missing, data is insufficient,
                or the computed ATR is non-positive / NaN.
        """
        if df is None or df.empty:
            raise ValueError("Historical dataframe is empty.")

        columns = {str(c).lower(): c for c in df.columns}
        required = ("high", "low", "close")
        missing = [name for name in required if name not in columns]
        if missing:
            raise ValueError(
                f"Dataframe missing required columns for ATR: {missing}"
            )

        high = df[columns["high"]].astype(float)
        low = df[columns["low"]].astype(float)
        close = df[columns["close"]].astype(float)

        previous_close = close.shift(1)
        true_range = pd.concat(
            [
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        atr_series = true_range.rolling(window=period, min_periods=period).mean()
        latest_atr = atr_series.iloc[-1]

        if pd.isna(latest_atr) or float(latest_atr) <= 0:
            raise ValueError(
                f"Unable to compute a valid {period}-period ATR "
                f"(need at least {period + 1} bars with valid OHLC)."
            )

        return float(latest_atr)

    def calculate_position_size(
        self,
        equity: float,
        atr: float,
        price: float,
    ) -> float:
        """
        Size a position so that a 1 ATR move against it equals 1% of equity,
        then enforce a hard notional ceiling per trade.

        Formula::

            qty = (RISK_FRACTION * equity) / atr
            max_allocation = min(equity * MAX_ALLOCATION_FRACTION,
                                 MAX_POSITION_NOTIONAL_USD)
            if qty * price > max_allocation:
                qty = max_allocation / price
            qty = round(qty, QTY_PRECISION)

        Fractional shares are supported (never truncated to ``int``). Sizes
        below Alpaca's ``MIN_FRACTIONAL_QTY`` (0.01) are skipped.

        Args:
            equity: Total account equity in quote currency.
            atr: Current ATR of the instrument (same units as price).
            price: Current instrument price (quote currency per unit).

        Returns:
            Position size in instrument units (shares / coins), rounded to
            4 decimal places, or ``0.0`` when below the fractional minimum.

        Raises:
            ValueError: If equity, ATR, or price are not positive.
        """
        if equity <= 0:
            raise ValueError("Equity must be positive for position sizing.")
        if atr <= 0:
            raise ValueError("ATR must be positive for position sizing.")
        if price <= 0:
            raise ValueError("Price must be positive for position sizing.")

        risk_amount = equity * self.RISK_FRACTION
        qty = risk_amount / atr

        max_allocation = min(
            equity * self.MAX_ALLOCATION_FRACTION,
            self.MAX_POSITION_NOTIONAL_USD,
        )
        notional = qty * price
        if notional > max_allocation:
            capped_qty = max_allocation / price
            logger.warning(
                "Position size capped by risk ceiling: "
                "ATR qty=%.6f notional=$%.2f exceeds max_allocation=$%.2f "
                "(equity=$%.2f, %.0f%% / $%.0f hard cap) → qty=%.6f",
                qty,
                notional,
                max_allocation,
                equity,
                self.MAX_ALLOCATION_FRACTION * 100,
                self.MAX_POSITION_NOTIONAL_USD,
                capped_qty,
            )
            qty = capped_qty

        qty = round(float(qty), self.QTY_PRECISION)
        if qty < self.MIN_FRACTIONAL_QTY:
            logger.warning(
                "Position size below fractional threshold (0.01 shares); "
                "skipping trade"
            )
            return 0.0

        return qty

    def correlation_filter(
        self,
        instrument: str,
        direction: str,
        open_positions: Mapping[str, Any],
    ) -> bool:
        """
        Block new BTC/USD long signals when already long SPY and QQQ.

        Doubled risk-on exposure (equity index longs + BTC long) is rejected.
        All other instrument/direction combinations are allowed.

        Args:
            instrument: Proposed trade symbol (e.g. ``BTC/USD``).
            direction: Proposed side (``long`` / ``buy`` or ``short`` / ``sell``).
            open_positions: Mapping of symbol -> position payload. Each value
                may be a dict with ``qty`` / ``quantity`` / ``side``, or an
                object exposing those attributes.

        Returns:
            ``False`` if the signal must be rejected; ``True`` if allowed.
        """
        normalized_instrument = self._normalize_symbol(instrument)
        normalized_direction = direction.strip().lower()

        is_btc_long = (
            normalized_instrument in self._BTC_SYMBOLS
            and normalized_direction in {"long", "buy"}
        )
        if not is_btc_long:
            return True

        long_symbols = {
            self._normalize_symbol(symbol)
            for symbol, position in open_positions.items()
            if self._is_long_position(position)
        }

        if "SPY" in long_symbols and "QQQ" in long_symbols:
            return False

        return True

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        """Uppercase and unify common crypto separators to a slash form."""
        cleaned = symbol.strip().upper().replace("-", "/")
        if cleaned == "BTCUSD":
            return "BTC/USD"
        return cleaned

    @staticmethod
    def _is_long_position(position: Any) -> bool:
        """Return True when a position payload represents a net long."""
        if isinstance(position, Mapping):
            side = str(position.get("side", "")).lower()
            qty = position.get("qty", position.get("quantity", 0))
        else:
            side = str(getattr(position, "side", "")).lower()
            qty = getattr(position, "qty", getattr(position, "quantity", 0))

        try:
            quantity = float(qty)
        except (TypeError, ValueError):
            return False

        if side == "long":
            return quantity != 0
        if side == "short":
            return False
        return quantity > 0

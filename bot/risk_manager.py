"""Risk management: ATR volatility, position sizing, and correlation filters."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd


class RiskManager:
    """Enforces volatility-based sizing and cross-asset correlation constraints."""

    ATR_PERIOD: int = 14
    RISK_FRACTION: float = 0.01  # 1% of equity per 1 ATR adverse move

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

    def calculate_position_size(self, equity: float, atr: float) -> float:
        """
        Size a position so that a 1 ATR move against it equals 1% of equity.

        Formula::

            position_size = (RISK_FRACTION * equity) / atr

        Args:
            equity: Total account equity in quote currency.
            atr: Current ATR of the instrument (same units as price).

        Returns:
            Position size in instrument units (shares / coins).

        Raises:
            ValueError: If equity or ATR are not positive.
        """
        if equity <= 0:
            raise ValueError("Equity must be positive for position sizing.")
        if atr <= 0:
            raise ValueError("ATR must be positive for position sizing.")

        risk_amount = equity * self.RISK_FRACTION
        return risk_amount / atr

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

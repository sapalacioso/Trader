"""Mean-reversion strategy for SPY & QQQ on 15-minute bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MeanReversionStrategy:
    """
    Bollinger-style mean reversion around a 50-period SMA.

    Both SPY and QQQ use a 3.0σ band (grid-search optimum). Entries fire when
    price closes outside the band; exits fire when price crosses back to the SMA.
    """

    PERIOD: int = 50
    THRESHOLDS: dict[str, float] = {
        "SPY": 3.0,
        "QQQ": 3.0,
    }

    def generate_signals(self, df: pd.DataFrame, symbol: str) -> str:
        """
        Evaluate the latest completed candle and return an actionable signal.

        Args:
            df: OHLCV dataframe with at least ``close`` (case-insensitive).
            symbol: Instrument ticker (``SPY`` or ``QQQ``).

        Returns:
            One of ``LONG``, ``SHORT``, ``EXIT_LONG``, ``EXIT_SHORT``, ``HOLD``.
        """
        series = self.generate_signal_series(df, symbol)
        if series.empty:
            return "HOLD"
        return str(series.iloc[-1])

    def generate_signal_series(self, df: pd.DataFrame, symbol: str) -> pd.Series:
        """
        Return the actionable signal for every bar (single indicator pass).

        Used by the live bot (via the last value) and by the backtest engine.
        """
        normalized = self._normalize_symbol(symbol)
        threshold = self.THRESHOLDS.get(normalized)
        if threshold is None:
            return pd.Series("HOLD", index=df.index, dtype=object)

        close = self._extract_close(df)
        if close is None or len(close) < self.PERIOD + 1:
            return pd.Series("HOLD", index=df.index, dtype=object)

        sma = close.rolling(window=self.PERIOD, min_periods=self.PERIOD).mean()
        std = close.rolling(window=self.PERIOD, min_periods=self.PERIOD).std(ddof=0)
        lower = sma - threshold * std
        upper = sma + threshold * std

        close_vals = close.to_numpy(dtype=float)
        sma_vals = sma.to_numpy(dtype=float)
        lower_vals = lower.to_numpy(dtype=float)
        upper_vals = upper.to_numpy(dtype=float)
        valid = ~(
            np.isnan(sma_vals)
            | np.isnan(lower_vals)
            | np.isnan(upper_vals)
        )

        signals: list[str] = []
        position: str | None = None
        for i in range(len(close_vals)):
            if not valid[i]:
                signals.append("HOLD")
                continue
            signal = self._signal_for_bar(
                price=close_vals[i],
                mean=sma_vals[i],
                lower=lower_vals[i],
                upper=upper_vals[i],
                position=position,
            )
            position = self._next_position(position, signal)
            signals.append(signal)

        return pd.Series(signals, index=df.index, dtype=object)

    @staticmethod
    def _signal_for_bar(
        price: float,
        mean: float,
        lower: float,
        upper: float,
        position: str | None,
    ) -> str:
        """Resolve entry/exit priority for a single bar given open position."""
        if position == "LONG" and price >= mean:
            return "EXIT_LONG"
        if position == "SHORT" and price <= mean:
            return "EXIT_SHORT"
        if position is None and price < lower:
            return "LONG"
        if position is None and price > upper:
            return "SHORT"
        return "HOLD"

    @staticmethod
    def _next_position(position: str | None, signal: str) -> str | None:
        if signal == "LONG":
            return "LONG"
        if signal == "SHORT":
            return "SHORT"
        if signal in {"EXIT_LONG", "EXIT_SHORT"}:
            return None
        return position

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        return symbol.strip().upper()

    @staticmethod
    def _extract_close(df: pd.DataFrame) -> pd.Series | None:
        if df is None or df.empty:
            return None
        columns = {str(c).lower(): c for c in df.columns}
        if "close" not in columns:
            return None
        return df[columns["close"]].astype(float)

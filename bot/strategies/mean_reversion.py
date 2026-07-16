"""Mean-reversion strategy for SPY & QQQ on 15-minute bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MeanReversionStrategy:
    """
    Bollinger-style mean reversion around a 20-period SMA.

    SPY uses a 1.5σ band; QQQ uses a 1.8σ band. Entries fire when price
    closes outside the band; exits fire when price crosses back to the SMA.
    """

    PERIOD: int = 20
    THRESHOLDS: dict[str, float] = {
        "SPY": 1.5,
        "QQQ": 1.8,
    }

    def generate_signals(self, df: pd.DataFrame, symbol: str) -> str:
        """
        Evaluate the latest completed candle and return an actionable signal.

        Indicators are computed with vectorized pandas operations. Position
        state is replayed through history so EXIT_* depends on the active
        side; the emitted signal is taken from ``df.iloc[-1]``.

        Args:
            df: OHLCV dataframe with at least ``close`` (case-insensitive).
            symbol: Instrument ticker (``SPY`` or ``QQQ``).

        Returns:
            One of ``LONG``, ``SHORT``, ``EXIT_LONG``, ``EXIT_SHORT``, ``HOLD``.
        """
        normalized = self._normalize_symbol(symbol)
        threshold = self.THRESHOLDS.get(normalized)
        if threshold is None:
            return "HOLD"

        close = self._extract_close(df)
        if close is None or len(close) < self.PERIOD + 1:
            return "HOLD"

        sma = close.rolling(window=self.PERIOD, min_periods=self.PERIOD).mean()
        # Population std matches classic Bollinger-band convention.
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

        # Position entering the last bar = replay of all prior completed bars.
        position = self._replay_position(
            close_vals[:-1],
            sma_vals[:-1],
            lower_vals[:-1],
            upper_vals[:-1],
            valid[:-1],
        )

        # Emit the actionable signal for the most recent completed candle.
        i = len(df) - 1  # df.iloc[-1]
        if not bool(valid[i]):
            return "HOLD"

        return self._signal_for_bar(
            price=float(close_vals[i]),
            mean=float(sma_vals[i]),
            lower=float(lower_vals[i]),
            upper=float(upper_vals[i]),
            position=position,
        )

    def _replay_position(
        self,
        close_vals: np.ndarray,
        sma_vals: np.ndarray,
        lower_vals: np.ndarray,
        upper_vals: np.ndarray,
        valid: np.ndarray,
    ) -> str | None:
        """Walk bars and return the open side after the final bar, if any."""
        position: str | None = None
        for i in range(len(close_vals)):
            if not valid[i]:
                continue
            signal = self._signal_for_bar(
                price=close_vals[i],
                mean=sma_vals[i],
                lower=lower_vals[i],
                upper=upper_vals[i],
                position=position,
            )
            position = self._next_position(position, signal)
        return position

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

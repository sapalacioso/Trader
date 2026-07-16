"""Trend-following strategy for GLD & USO on 4-hour bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TrendFollowingStrategy:
    """
    Dual-EMA crossover trend follower (50 EMA vs 200 EMA).

    A strict cross of the fast EMA above the slow EMA enters long; a strict
    cross below enters short or exits an existing long.
    """

    FAST_PERIOD: int = 50
    SLOW_PERIOD: int = 200
    SUPPORTED_SYMBOLS: frozenset[str] = frozenset({"GLD", "USO"})

    def generate_signals(self, df: pd.DataFrame, symbol: str) -> str:
        """
        Evaluate the latest completed candle and return an actionable signal.

        EMA series are computed with vectorized ``ewm``. The crossover is
        assessed on ``df.iloc[-1]`` relative to the prior bar.

        Args:
            df: OHLCV dataframe with at least ``close`` (case-insensitive).
            symbol: Instrument ticker (``GLD`` or ``USO``).

        Returns:
            One of ``LONG``, ``SHORT``, ``EXIT_LONG``, ``EXIT_SHORT``, ``HOLD``.
        """
        if self._normalize_symbol(symbol) not in self.SUPPORTED_SYMBOLS:
            return "HOLD"

        close = self._extract_close(df)
        min_bars = self.SLOW_PERIOD + 1
        if close is None or len(close) < min_bars:
            return "HOLD"

        ema_fast = close.ewm(span=self.FAST_PERIOD, adjust=False).mean()
        ema_slow = close.ewm(span=self.SLOW_PERIOD, adjust=False).mean()

        fast_vals = ema_fast.to_numpy(dtype=float)
        slow_vals = ema_slow.to_numpy(dtype=float)

        # Strict crosses on each bar (vectorized boolean masks).
        bullish_cross = (fast_vals[:-1] <= slow_vals[:-1]) & (
            fast_vals[1:] > slow_vals[1:]
        )
        bearish_cross = (fast_vals[:-1] >= slow_vals[:-1]) & (
            fast_vals[1:] < slow_vals[1:]
        )

        # Align cross flags to bar index 1..n-1; pad index 0 as False.
        bull_flags = np.concatenate(([False], bullish_cross))
        bear_flags = np.concatenate(([False], bearish_cross))

        # Ignore crosses during EMA warmup (slow span not yet representative).
        warmup = self.SLOW_PERIOD - 1
        bull_flags[:warmup] = False
        bear_flags[:warmup] = False
        valid = ~(np.isnan(fast_vals) | np.isnan(slow_vals))
        valid[:warmup] = False

        position = self._replay_position(
            bull_flags[:-1],
            bear_flags[:-1],
            valid[:-1],
        )

        # Emit the actionable signal for the most recent completed candle.
        i = len(df) - 1  # df.iloc[-1]
        if not bool(valid[i]):
            return "HOLD"

        return self._signal_for_bar(
            bullish_cross=bool(bull_flags[i]),
            bearish_cross=bool(bear_flags[i]),
            position=position,
        )

    def _replay_position(
        self,
        bull_flags: np.ndarray,
        bear_flags: np.ndarray,
        valid: np.ndarray,
    ) -> str | None:
        """Walk bars and return the open side after the final bar, if any."""
        position: str | None = None
        for i in range(len(bull_flags)):
            if not valid[i]:
                continue
            signal = self._signal_for_bar(
                bullish_cross=bool(bull_flags[i]),
                bearish_cross=bool(bear_flags[i]),
                position=position,
            )
            position = self._next_position(position, signal)
        return position

    @staticmethod
    def _signal_for_bar(
        bullish_cross: bool,
        bearish_cross: bool,
        position: str | None,
    ) -> str:
        """
        Resolve crossover signal for one bar.

        Bullish cross -> ``LONG``. Bearish cross while long -> ``EXIT_LONG``;
        otherwise ``SHORT``.
        """
        if bullish_cross:
            if position == "LONG":
                return "HOLD"
            return "LONG"

        if bearish_cross:
            if position == "LONG":
                return "EXIT_LONG"
            if position == "SHORT":
                return "HOLD"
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

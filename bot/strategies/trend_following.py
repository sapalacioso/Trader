"""Trend-following strategy for GLD & USO on 4-hour bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TrendFollowingStrategy:
    """
    Dual-EMA crossover trend follower with per-symbol EMA spans.

    Grid-search optima:
        GLD -> fast=20, slow=100
        USO -> fast=9,  slow=50

    A strict cross of the fast EMA above the slow EMA enters long; a strict
    cross below enters short or exits an existing long.
    """

    SUPPORTED_SYMBOLS: frozenset[str] = frozenset({"GLD", "USO"})

    def __init__(self, fast_ema: int = 20, slow_ema: int = 100) -> None:
        """
        Args:
            fast_ema: Fast EMA span (must be strictly less than ``slow_ema``).
            slow_ema: Slow EMA span used for crossover and warmup.
        """
        if fast_ema >= slow_ema:
            raise ValueError(
                f"fast_ema ({fast_ema}) must be strictly less than slow_ema ({slow_ema})"
            )
        self.FAST_PERIOD = int(fast_ema)
        self.SLOW_PERIOD = int(slow_ema)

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
        series = self.generate_signal_series(df, symbol)
        if series.empty:
            return "HOLD"
        return str(series.iloc[-1])

    def generate_signal_series(self, df: pd.DataFrame, symbol: str) -> pd.Series:
        """Return the actionable signal for every bar (single indicator pass)."""
        if self._normalize_symbol(symbol) not in self.SUPPORTED_SYMBOLS:
            return pd.Series("HOLD", index=df.index, dtype=object)

        close = self._extract_close(df)
        min_bars = self.SLOW_PERIOD + 1
        if close is None or len(close) < min_bars:
            return pd.Series("HOLD", index=df.index, dtype=object)

        ema_fast = close.ewm(span=self.FAST_PERIOD, adjust=False).mean()
        ema_slow = close.ewm(span=self.SLOW_PERIOD, adjust=False).mean()

        fast_vals = ema_fast.to_numpy(dtype=float)
        slow_vals = ema_slow.to_numpy(dtype=float)

        bullish_cross = (fast_vals[:-1] <= slow_vals[:-1]) & (
            fast_vals[1:] > slow_vals[1:]
        )
        bearish_cross = (fast_vals[:-1] >= slow_vals[:-1]) & (
            fast_vals[1:] < slow_vals[1:]
        )

        bull_flags = np.concatenate(([False], bullish_cross))
        bear_flags = np.concatenate(([False], bearish_cross))

        warmup = self.SLOW_PERIOD - 1
        bull_flags[:warmup] = False
        bear_flags[:warmup] = False
        valid = ~(np.isnan(fast_vals) | np.isnan(slow_vals))
        valid[:warmup] = False

        signals: list[str] = []
        position: str | None = None
        for i in range(len(fast_vals)):
            if not valid[i]:
                signals.append("HOLD")
                continue
            signal = self._signal_for_bar(
                bullish_cross=bool(bull_flags[i]),
                bearish_cross=bool(bear_flags[i]),
                position=position,
            )
            position = self._next_position(position, signal)
            signals.append(signal)

        return pd.Series(signals, index=df.index, dtype=object)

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

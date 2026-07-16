"""Momentum breakout strategy for BTC/USD on 1-hour bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MomentumBreakoutStrategy:
    """
    Donchian-style breakout with a volume confirmation filter.

    A 20-period channel (prior highs/lows) and 20-period average volume
    define entries. Trailing stops (e.g. 2x ATR) are deferred to RiskManager.
    """

    PERIOD: int = 20
    VOLUME_MULTIPLIER: float = 1.5
    _BTC_SYMBOLS: frozenset[str] = frozenset({"BTC/USD", "BTCUSD", "BTC-USD"})

    def generate_signals(self, df: pd.DataFrame, symbol: str) -> str:
        """
        Evaluate the latest completed candle and return an actionable signal.

        Long: close strictly above the prior 20-period high with volume
        confirmation. Short / exit-long: close strictly below the prior
        20-period low with volume confirmation.

        Args:
            df: OHLCV dataframe with ``high``, ``low``, ``close``, ``volume``.
            symbol: Instrument ticker (``BTC/USD`` or equivalent).

        Returns:
            One of ``LONG``, ``SHORT``, ``EXIT_LONG``, ``EXIT_SHORT``, ``HOLD``.
        """
        if self._normalize_symbol(symbol) not in self._BTC_SYMBOLS:
            return "HOLD"

        frame = self._normalize_ohlcv(df)
        if frame is None or len(frame) < self.PERIOD + 2:
            return "HOLD"

        # Prior channel / volume so the current bar can break them (no lookahead).
        rolling_high = (
            frame["high"]
            .rolling(window=self.PERIOD, min_periods=self.PERIOD)
            .max()
            .shift(1)
        )
        rolling_low = (
            frame["low"]
            .rolling(window=self.PERIOD, min_periods=self.PERIOD)
            .min()
            .shift(1)
        )
        avg_volume = (
            frame["volume"]
            .rolling(window=self.PERIOD, min_periods=self.PERIOD)
            .mean()
            .shift(1)
        )

        close = frame["close"].to_numpy(dtype=float)
        volume = frame["volume"].to_numpy(dtype=float)
        high_ch = rolling_high.to_numpy(dtype=float)
        low_ch = rolling_low.to_numpy(dtype=float)
        avg_vol = avg_volume.to_numpy(dtype=float)

        volume_ok = volume >= (self.VOLUME_MULTIPLIER * avg_vol)
        breakout_long = (close > high_ch) & volume_ok
        breakout_short = (close < low_ch) & volume_ok
        valid = ~(np.isnan(high_ch) | np.isnan(low_ch) | np.isnan(avg_vol))

        position = self._replay_position(
            breakout_long[:-1],
            breakout_short[:-1],
            valid[:-1],
        )

        # Emit the actionable signal for the most recent completed candle.
        i = len(df) - 1  # df.iloc[-1]
        if not bool(valid[i]):
            return "HOLD"

        return self._signal_for_bar(
            breakout_long=bool(breakout_long[i]),
            breakout_short=bool(breakout_short[i]),
            position=position,
        )

    def _replay_position(
        self,
        breakout_long: np.ndarray,
        breakout_short: np.ndarray,
        valid: np.ndarray,
    ) -> str | None:
        """Walk bars and return the open side after the final bar, if any."""
        position: str | None = None
        for i in range(len(breakout_long)):
            if not valid[i]:
                continue
            signal = self._signal_for_bar(
                breakout_long=bool(breakout_long[i]),
                breakout_short=bool(breakout_short[i]),
                position=position,
            )
            position = self._next_position(position, signal)
        return position

    @staticmethod
    def _signal_for_bar(
        breakout_long: bool,
        breakout_short: bool,
        position: str | None,
    ) -> str:
        """
        Resolve structural entry/exit for one bar.

        Upside breakout -> ``LONG``. Downside breakout while long ->
        ``EXIT_LONG``; otherwise ``SHORT``.
        """
        if breakout_long:
            if position == "LONG":
                return "HOLD"
            return "LONG"

        if breakout_short:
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
        cleaned = symbol.strip().upper().replace("-", "/")
        if cleaned == "BTCUSD":
            return "BTC/USD"
        return cleaned

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame | None:
        if df is None or df.empty:
            return None
        columns = {str(c).lower(): c for c in df.columns}
        required = ("high", "low", "close", "volume")
        if any(name not in columns for name in required):
            return None
        return pd.DataFrame(
            {
                "high": df[columns["high"]].astype(float).to_numpy(),
                "low": df[columns["low"]].astype(float).to_numpy(),
                "close": df[columns["close"]].astype(float).to_numpy(),
                "volume": df[columns["volume"]].astype(float).to_numpy(),
            },
            index=df.index,
        )

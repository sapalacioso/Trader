"""Bot entrypoint: data fetch, signal evaluation, risk checks, and order execution."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import alpaca_trade_api as tradeapi
import pandas as pd
from alpaca_trade_api.rest import APIError, TimeFrame, TimeFrameUnit
from dotenv import load_dotenv

try:
    from portfolio import Portfolio
    from risk_manager import RiskManager
    from strategies import (
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        TrendFollowingStrategy,
    )
except ImportError:  # python -m bot.main / package import
    from bot.portfolio import Portfolio
    from bot.risk_manager import RiskManager
    from bot.strategies import (
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        TrendFollowingStrategy,
    )

logger = logging.getLogger(__name__)

# Working directory is the project root when launched via `python bot/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRADES_CSV = PROJECT_ROOT / "trades.csv"
DAILY_PNL_CSV = PROJECT_ROOT / "daily_pnl.csv"

TRADES_COLUMNS = [
    "timestamp",
    "instrument",
    "direction",
    "entry price",
    "exit price",
    "profit/loss",
    "position size",
]
DAILY_PNL_COLUMNS = [
    "date",
    "equity",
    "daily_pnl",
    "cumulative_pnl",
]

# Strategy warmups (bars): GLD slow EMA=100, USO=50, SPY/QQQ SMA=50, BTC=40.
# Fetch enough trailing bars for the longest lookback plus ATR buffer.
MAX_STRATEGY_WARMUP = 100  # GLD TrendFollowing slow EMA
ATR_BUFFER_BARS = 20
BAR_LOOKBACK = MAX_STRATEGY_WARMUP + ATR_BUFFER_BARS + 30  # 150 bars
# Calendar window so get_bars returns history even at midnight / off-session.
# ~150 four-hour equity bars ≈ several months of RTH sessions.
BAR_LOOKBACK_DAYS = 180
LOOP_SLEEP_SECONDS = 60
ERROR_BACKOFF_SECONDS = 120

ENTRY_SIGNALS = frozenset({"LONG", "SHORT"})
EXIT_SIGNALS = frozenset({"EXIT_LONG", "EXIT_SHORT"})
ACTIONABLE_SIGNALS = ENTRY_SIGNALS | EXIT_SIGNALS


def ensure_csv_logs(
    trades_path: Path = TRADES_CSV,
    daily_pnl_path: Path = DAILY_PNL_CSV,
) -> None:
    """
    Create ``trades.csv`` and ``daily_pnl.csv`` with headers if they are absent.

    Args:
        trades_path: Path to the trade blotter CSV.
        daily_pnl_path: Path to the daily P&L CSV.
    """
    _ensure_csv_with_header(trades_path, TRADES_COLUMNS)
    _ensure_csv_with_header(daily_pnl_path, DAILY_PNL_COLUMNS)
    logger.info("CSV logs ready: %s, %s", trades_path, daily_pnl_path)


def _ensure_csv_with_header(path: Path, columns: list[str]) -> None:
    """Write a CSV header row when the file does not already exist."""
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()


def append_trade_log(
    instrument: str,
    direction: str,
    entry_price: float | None,
    exit_price: float | None,
    profit_loss: float | None,
    position_size: float,
    trades_path: Path = TRADES_CSV,
) -> None:
    """Append one executed trade row to ``trades.csv``."""
    with trades_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRADES_COLUMNS)
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "instrument": instrument,
                "direction": direction,
                "entry price": "" if entry_price is None else f"{entry_price:.6f}",
                "exit price": "" if exit_price is None else f"{exit_price:.6f}",
                "profit/loss": "" if profit_loss is None else f"{profit_loss:.4f}",
                "position size": f"{position_size:.6f}",
            }
        )
        handle.flush()


def _read_last_daily_pnl_row(
    daily_pnl_path: Path = DAILY_PNL_CSV,
) -> dict[str, str] | None:
    """Return the last data row from ``daily_pnl.csv``, or ``None`` if empty."""
    if not daily_pnl_path.exists():
        return None

    with daily_pnl_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        last_row: dict[str, str] | None = None
        for row in reader:
            if any(str(value).strip() for value in row.values()):
                last_row = {str(k): str(v) for k, v in row.items()}
        return last_row


def _parse_daily_pnl_timestamp(raw_date: str) -> datetime:
    """Parse a ``daily_pnl.csv`` date cell into an aware UTC datetime."""
    text = raw_date.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        parsed = datetime.strptime(text[:10], "%Y-%m-%d")

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def load_last_daily_pnl_log_time(
    daily_pnl_path: Path = DAILY_PNL_CSV,
) -> datetime | None:
    """Return the UTC timestamp of the most recent daily PnL row, if any."""
    last_row = _read_last_daily_pnl_row(daily_pnl_path)
    if last_row is None:
        return None
    raw = last_row.get("date", "").strip()
    if not raw:
        return None
    return _parse_daily_pnl_timestamp(raw)


def append_daily_pnl_log(
    equity: float,
    daily_pnl: float,
    cumulative_pnl: float,
    *,
    when: datetime | None = None,
    daily_pnl_path: Path = DAILY_PNL_CSV,
) -> None:
    """
    Append one equity snapshot to ``daily_pnl.csv`` and flush to disk.

    Columns: ``date,equity,daily_pnl,cumulative_pnl``.
    """
    stamp = when or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    else:
        stamp = stamp.astimezone(timezone.utc)

    daily_pnl_path.parent.mkdir(parents=True, exist_ok=True)
    with daily_pnl_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DAILY_PNL_COLUMNS)
        writer.writerow(
            {
                "date": stamp.date().isoformat(),
                "equity": f"{equity:.4f}",
                "daily_pnl": f"{daily_pnl:.4f}",
                "cumulative_pnl": f"{cumulative_pnl:.4f}",
            }
        )
        handle.flush()
        os.fsync(handle.fileno())


def should_log_daily_pnl(last_logged_at: datetime | None, now: datetime) -> bool:
    """True when no prior log, a new UTC calendar day started, or 24h elapsed."""
    if last_logged_at is None:
        return True
    if now.date() > last_logged_at.astimezone(timezone.utc).date():
        return True
    return (now - last_logged_at) >= timedelta(hours=24)


def log_daily_pnl_snapshot(
    portfolio: Portfolio,
    *,
    when: datetime | None = None,
    daily_pnl_path: Path = DAILY_PNL_CSV,
) -> datetime:
    """
    Fetch latest Alpaca equity and append a daily PnL row.

    ``daily_pnl`` is the change vs the previous logged equity.
    ``cumulative_pnl`` is the running sum of daily PnL (0 on the first row).
    """
    stamp = when or datetime.now(timezone.utc)
    equity = float(portfolio.get_equity())

    last_row = _read_last_daily_pnl_row(daily_pnl_path)
    if last_row is None:
        daily_pnl = 0.0
        cumulative_pnl = 0.0
    else:
        prev_equity = float(last_row.get("equity") or 0.0)
        prev_cumulative = float(last_row.get("cumulative_pnl") or 0.0)
        daily_pnl = equity - prev_equity
        cumulative_pnl = prev_cumulative + daily_pnl

    append_daily_pnl_log(
        equity,
        daily_pnl,
        cumulative_pnl,
        when=stamp,
        daily_pnl_path=daily_pnl_path,
    )
    logger.info(
        "Logged daily PnL: date=%s equity=%.4f daily_pnl=%.4f cumulative_pnl=%.4f",
        stamp.date().isoformat(),
        equity,
        daily_pnl,
        cumulative_pnl,
    )
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def maybe_log_daily_pnl(
    portfolio: Portfolio,
    last_logged_at: datetime | None,
    *,
    daily_pnl_path: Path = DAILY_PNL_CSV,
    force: bool = False,
) -> datetime | None:
    """
    Append a daily equity row when due (or when ``force`` is True).

    Returns the updated last-log timestamp when a row is written; otherwise
    returns ``last_logged_at`` unchanged.
    """
    now = datetime.now(timezone.utc)
    if not force and not should_log_daily_pnl(last_logged_at, now):
        return last_logged_at
    return log_daily_pnl_snapshot(
        portfolio,
        when=now,
        daily_pnl_path=daily_pnl_path,
    )


def _normalize_base_url(raw_url: str) -> str:
    """Strip a trailing ``/v2`` so alpaca_trade_api can append the API version."""
    url = raw_url.rstrip("/")
    if url.endswith("/v2"):
        url = url[:-3]
    return url


def create_alpaca_client() -> tradeapi.REST:
    """
    Load Alpaca credentials from the environment and build a REST client.

    Required env vars: ``ALPACA_API_KEY``, ``ALPACA_SECRET_KEY``,
    ``ALPACA_BASE_URL``.
    """
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    base_url = os.getenv("ALPACA_BASE_URL")

    missing = [
        name
        for name, value in (
            ("ALPACA_API_KEY", api_key),
            ("ALPACA_SECRET_KEY", secret_key),
            ("ALPACA_BASE_URL", base_url),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}"
        )

    assert api_key is not None
    assert secret_key is not None
    assert base_url is not None

    return tradeapi.REST(
        key_id=api_key,
        secret_key=secret_key,
        base_url=_normalize_base_url(base_url),
        api_version="v2",
    )


def build_universe(
    mean_reversion: MeanReversionStrategy,
    momentum: MomentumBreakoutStrategy,
    trend_gld: TrendFollowingStrategy,
    trend_uso: TrendFollowingStrategy,
) -> dict[str, dict[str, Any]]:
    """
    Map each tradable symbol to its timeframe, strategy, and asset class.

    Timeframes:
        SPY / QQQ  -> 15Min
        BTC/USD    -> 1Hour
        GLD / USO  -> 4Hour

    TrendFollowing uses distinct EMA pairs: GLD (20, 100), USO (9, 50).
    """
    tf_15min = TimeFrame(15, TimeFrameUnit.Minute)
    tf_1hour = TimeFrame.Hour
    tf_4hour = TimeFrame(4, TimeFrameUnit.Hour)

    return {
        "SPY": {
            "timeframe": tf_15min,
            "strategy": mean_reversion,
            "crypto": False,
            "min_bars": mean_reversion.PERIOD + ATR_BUFFER_BARS,
        },
        "QQQ": {
            "timeframe": tf_15min,
            "strategy": mean_reversion,
            "crypto": False,
            "min_bars": mean_reversion.PERIOD + ATR_BUFFER_BARS,
        },
        "BTC/USD": {
            "timeframe": tf_1hour,
            "strategy": momentum,
            "crypto": True,
            "min_bars": momentum.PERIOD + ATR_BUFFER_BARS,
        },
        "GLD": {
            "timeframe": tf_4hour,
            "strategy": trend_gld,
            "crypto": False,
            "min_bars": trend_gld.SLOW_PERIOD + ATR_BUFFER_BARS,
        },
        "USO": {
            "timeframe": tf_4hour,
            "strategy": trend_uso,
            "crypto": False,
            "min_bars": trend_uso.SLOW_PERIOD + ATR_BUFFER_BARS,
        },
    }


def _broker_symbol(symbol: str) -> str:
    """Alpaca position/order symbol form (crypto often without slash)."""
    return symbol.replace("/", "")


def _bars_start_iso(lookback_days: int) -> str:
    """UTC RFC3339 start timestamp for Alpaca bar queries."""
    start = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    return start.strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_bars_df(bars_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize an Alpaca bars ``.df`` into a flat OHLCV frame."""
    if bars_df is None or bars_df.empty:
        return pd.DataFrame()

    df = bars_df
    # Multi-symbol responses are MultiIndexed by (symbol, timestamp).
    if isinstance(df.index, pd.MultiIndex):
        level0 = df.index.get_level_values(0)
        for candidate in (symbol, _broker_symbol(symbol)):
            if candidate in set(level0):
                df = df.xs(candidate)
                break
        else:
            df = df.xs(level0[0])

    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{symbol}: bar data missing columns {sorted(missing)}")

    return df[["open", "high", "low", "close", "volume"]].dropna(how="any")


def fetch_ohlcv(
    api: tradeapi.REST,
    symbol: str,
    timeframe: TimeFrame,
    *,
    crypto: bool,
    limit: int = BAR_LOOKBACK,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int = BAR_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    Fetch trailing OHLCV bars and return a normalized pandas DataFrame.

    Always sends an explicit ``start``/``end`` window (default: now − 60 days
    through now) so Alpaca returns history near midnight / outside RTH.

    Important: Alpaca's ``limit`` counts forward from ``start``, so we request
    a large page for the full calendar window and then keep only the trailing
    ``limit`` rows client-side.

    Uses ``get_crypto_bars`` for BTC/USD and ``get_bars`` for equities.
    """
    if start is None:
        start = _bars_start_iso(lookback_days)
    if end is None:
        end = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Request the full lookback window; truncate to the newest bars afterward.
    request_limit = 10_000
    kwargs: dict[str, Any] = {
        "start": start,
        "end": end,
        "limit": request_limit,
    }

    if crypto:
        bars = api.get_crypto_bars(symbol, timeframe, **kwargs)
    else:
        # Free / paper keys typically cannot query recent SIP; use IEX.
        bars = api.get_bars(symbol, timeframe, feed="iex", **kwargs)

    df = normalize_bars_df(bars.df, symbol)
    if df.empty:
        return df

    # Keep the most recent ``limit`` bars (live bot) or full page (backtest).
    if limit is not None and len(df) > limit:
        df = df.iloc[-limit:].copy()

    return df


def _lookup_position(
    positions: dict[str, dict[str, Any]],
    symbol: str,
) -> dict[str, Any] | None:
    """Find an open position under either ``BTC/USD`` or ``BTCUSD`` keys."""
    for key in (symbol, _broker_symbol(symbol), symbol.replace("-", "/")):
        if key in positions:
            return positions[key]
    return None


def _held_qty(portfolio: Portfolio, symbol: str) -> float:
    """Live share count for ``symbol`` from Alpaca (0.0 if flat / 404)."""
    position = portfolio.get_position(symbol)
    if position is None:
        return 0.0
    try:
        return float(position.get("qty") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _should_ignore_long(portfolio: Portfolio, symbol: str) -> bool:
    """
    Block a LONG when the book is not flat for this instrument.

    A new buy is allowed only when Alpaca reports exactly 0 shares.
    """
    qty = _held_qty(portfolio, symbol)
    if qty == 0.0:
        return False
    logger.info("Already holding position for %s, ignoring LONG signal.", symbol)
    return True


def _has_open_buy_order(api: tradeapi.REST, symbol: str) -> bool:
    """True when a working buy order already exists for ``symbol``."""
    wanted = {symbol, _broker_symbol(symbol), symbol.replace("-", "/")}
    wanted |= {item.replace("/", "") for item in wanted}
    try:
        orders = api.list_orders(status="open", nested=False)
    except APIError as exc:
        logger.warning("Could not list open orders for %s: %s", symbol, exc)
        return False

    for order in orders:
        order_side = str(getattr(order, "side", "")).lower()
        if order_side != "buy":
            continue
        order_symbol = str(getattr(order, "symbol", ""))
        compact = order_symbol.replace("/", "")
        if order_symbol in wanted or compact in wanted:
            return True
    return False


def _format_qty(qty: float, *, crypto: bool) -> float:
    """Round order quantity to broker-acceptable precision (fractional OK)."""
    if qty <= 0:
        return 0.0
    if crypto:
        return float(f"{qty:.6f}")
    # Equities: Alpaca fractional shares (min 0.01); never truncate to int.
    sized = round(float(qty), 4)
    if sized < 0.01:
        return 0.0
    return sized


def execute_signal(
    api: tradeapi.REST,
    portfolio: Portfolio,
    risk_manager: RiskManager,
    symbol: str,
    signal: str,
    df: pd.DataFrame,
    *,
    crypto: bool,
) -> None:
    """
    Apply circuit-breaker / correlation gates, then enter or exit a position.

    Entry: live Alpaca position check (qty must be 0) + ATR-based sizing +
    market order. Exit: ``close_position`` for the symbol.
    """
    if signal not in ACTIONABLE_SIGNALS:
        return

    # 1) Global kill-switch: >10% drawdown from peak equity.
    if portfolio.check_circuit_breaker():
        logger.warning(
            "%s %s blocked — circuit breaker halted trading",
            symbol,
            signal,
        )
        return

    open_positions = portfolio.get_positions()

    # 2) Flat-book gate: never evaluate/submit a LONG while already long.
    if signal == "LONG" and _should_ignore_long(portfolio, symbol):
        return

    # 3) Correlation filter: block BTC longs when already long SPY + QQQ.
    if symbol in RiskManager._BTC_SYMBOLS and signal == "LONG":
        if not risk_manager.correlation_filter(symbol, "long", open_positions):
            logger.warning(
                "%s LONG blocked by correlation filter (long SPY+QQQ)",
                symbol,
            )
            return

    broker_symbol = _broker_symbol(symbol) if crypto else symbol

    if signal in ENTRY_SIGNALS:
        _execute_entry(
            api=api,
            portfolio=portfolio,
            risk_manager=risk_manager,
            symbol=symbol,
            broker_symbol=broker_symbol,
            signal=signal,
            df=df,
            crypto=crypto,
            open_positions=open_positions,
        )
    else:
        _execute_exit(
            api=api,
            symbol=symbol,
            broker_symbol=broker_symbol,
            signal=signal,
            open_positions=open_positions,
        )


def _execute_entry(
    api: tradeapi.REST,
    portfolio: Portfolio,
    risk_manager: RiskManager,
    symbol: str,
    broker_symbol: str,
    signal: str,
    df: pd.DataFrame,
    *,
    crypto: bool,
    open_positions: dict[str, dict[str, Any]],
) -> None:
    """Size and submit a market entry order, then log the fill intent."""
    # Re-query Alpaca immediately before sizing so a still-active LONG
    # cannot stack another lot on the next 60s loop.
    live_qty = _held_qty(portfolio, symbol)
    if signal == "LONG":
        if live_qty != 0.0:
            logger.info(
                "Already holding position for %s, ignoring LONG signal.",
                symbol,
            )
            return
        if _has_open_buy_order(api, symbol):
            logger.info(
                "Open buy order already exists for %s, ignoring LONG signal.",
                symbol,
            )
            return
    else:
        existing = _lookup_position(open_positions, symbol)
        snapshot_qty = 0.0
        if existing is not None:
            try:
                snapshot_qty = float(existing.get("qty") or 0.0)
            except (TypeError, ValueError):
                snapshot_qty = 0.0
        held = live_qty if live_qty != 0.0 else snapshot_qty
        if held != 0.0:
            logger.info(
                "%s %s skipped — position already open (qty=%s)",
                symbol,
                signal,
                held,
            )
            return

    equity = portfolio.get_equity()
    atr = risk_manager.calculate_atr(df)
    price = float(df["close"].iloc[-1])
    raw_qty = risk_manager.calculate_position_size(equity, atr, price)
    qty = _format_qty(raw_qty, crypto=crypto)

    if qty <= 0:
        logger.warning(
            "%s %s skipped — sized qty too small (raw=%.6f, atr=%.6f, equity=%.2f)",
            symbol,
            signal,
            raw_qty,
            atr,
            equity,
        )
        return

    side = "buy" if signal == "LONG" else "sell"
    time_in_force = "gtc" if crypto else "day"
    # Pass qty as a float string so fractional shares serialize cleanly
    # (avoids binary float artifacts in the Alpaca JSON payload).
    qty_payload = f"{qty:.6f}" if crypto else f"{qty:.4f}"

    logger.info(
        "Submitting %s %s qty=%s (ATR=%.6f, equity=%.2f)",
        signal,
        broker_symbol,
        qty_payload,
        atr,
        equity,
    )
    # Crypto data uses BTC/USD; trading endpoints often accept BTCUSD.
    order_symbol = broker_symbol if crypto else symbol

    # Final flat-book gate: a buy is legal only with exactly 0 shares.
    if side == "buy":
        live_qty = _held_qty(portfolio, symbol)
        if live_qty != 0.0:
            logger.info(
                "Already holding position for %s, ignoring LONG signal.",
                symbol,
            )
            return

    order = api.submit_order(
        symbol=order_symbol,
        qty=qty_payload,
        side=side,
        type="market",
        time_in_force=time_in_force,
    )

    entry_price = float(df["close"].iloc[-1])
    # Prefer broker-reported fill price when available.
    filled = getattr(order, "filled_avg_price", None)
    if filled not in (None, "", "0"):
        try:
            entry_price = float(filled)
        except (TypeError, ValueError):
            pass

    append_trade_log(
        instrument=symbol,
        direction=signal,
        entry_price=entry_price,
        exit_price=None,
        profit_loss=None,
        position_size=qty,
    )
    logger.info("Logged ENTRY %s %s qty=%s @ %.6f", signal, symbol, qty, entry_price)


def _execute_exit(
    api: tradeapi.REST,
    symbol: str,
    broker_symbol: str,
    signal: str,
    open_positions: dict[str, dict[str, Any]],
) -> None:
    """Close an open position and log realized-style P&L from the open lot."""
    existing = _lookup_position(open_positions, symbol)
    if existing is None:
        logger.info("%s %s skipped — no open position to close", symbol, signal)
        return

    entry_price = float(existing.get("avg_entry_price", 0.0))
    exit_price = float(existing.get("current_price", 0.0))
    profit_loss = float(existing.get("unrealized_pl", 0.0))
    qty = abs(float(existing.get("qty", 0.0)))

    # Try slash and compact crypto symbols for close_position.
    close_candidates = [symbol, broker_symbol]
    last_error: Exception | None = None
    for candidate in dict.fromkeys(close_candidates):  # preserve order, unique
        try:
            api.close_position(candidate)
            last_error = None
            break
        except APIError as exc:
            last_error = exc
            continue

    if last_error is not None:
        raise last_error

    append_trade_log(
        instrument=symbol,
        direction=signal,
        entry_price=entry_price,
        exit_price=exit_price,
        profit_loss=profit_loss,
        position_size=qty,
    )
    logger.info(
        "Logged EXIT %s %s qty=%s entry=%.6f exit=%.6f pnl=%.4f",
        signal,
        symbol,
        qty,
        entry_price,
        exit_price,
        profit_loss,
    )


def process_symbol(
    api: tradeapi.REST,
    portfolio: Portfolio,
    risk_manager: RiskManager,
    symbol: str,
    config: dict[str, Any],
) -> None:
    """Fetch bars, evaluate the strategy, and optionally execute the signal."""
    strategy = config["strategy"]
    timeframe = config["timeframe"]
    crypto = bool(config["crypto"])

    try:
        df = fetch_ohlcv(api, symbol, timeframe, crypto=crypto, limit=BAR_LOOKBACK)
    except (APIError, ConnectionError, TimeoutError, OSError) as exc:
        logger.error("%s data fetch failed: %s", symbol, exc)
        return

    min_bars = int(config.get("min_bars", MAX_STRATEGY_WARMUP + ATR_BUFFER_BARS))
    if df.empty or len(df) < min_bars:
        logger.warning(
            "%s insufficient bar history (%s rows, need >= %s)",
            symbol,
            len(df),
            min_bars,
        )
        return

    signal = strategy.generate_signals(df, symbol)
    logger.info("%s signal=%s bars=%s", symbol, signal, len(df))

    if signal not in ACTIONABLE_SIGNALS:
        return

    try:
        execute_signal(
            api,
            portfolio,
            risk_manager,
            symbol,
            signal,
            df,
            crypto=crypto,
        )
    except (APIError, ConnectionError, TimeoutError, OSError, ValueError) as exc:
        logger.error("%s execution failed for %s: %s", symbol, signal, exc)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line flags for the live bot entrypoint."""
    parser = argparse.ArgumentParser(
        description="Live paper/live trading bot entrypoint.",
    )
    parser.add_argument(
        "--test-pnl-log",
        action="store_true",
        help=(
            "Fetch current Alpaca equity, append one test row to daily_pnl.csv, "
            "and exit."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Initialize strategies/services and run the continuous execution loop."""
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    ensure_csv_logs()
    api = create_alpaca_client()
    portfolio = Portfolio(api)

    if args.test_pnl_log:
        log_daily_pnl_snapshot(portfolio)
        logger.info(
            "Wrote test daily PnL row to %s; exiting (--test-pnl-log).",
            DAILY_PNL_CSV,
        )
        return

    risk_manager = RiskManager()

    # Optimized strategy instances (grid-search defaults hardcoded in classes /
    # constructors). GLD and USO need distinct EMA pairs.
    mean_reversion = MeanReversionStrategy()
    momentum = MomentumBreakoutStrategy()
    trend_gld = TrendFollowingStrategy(fast_ema=20, slow_ema=100)
    trend_uso = TrendFollowingStrategy(fast_ema=9, slow_ema=50)
    universe = build_universe(mean_reversion, momentum, trend_gld, trend_uso)

    last_daily_pnl_log_at = load_last_daily_pnl_log_time(DAILY_PNL_CSV)

    logger.info(
        "Initialized %s symbols | ATR risk=%.0f%% | lookback=%s bars "
        "(max warmup=%s: GLD EMA %s/%s, USO EMA %s/%s, MR SMA=%s, MOM=%s)",
        len(universe),
        risk_manager.RISK_FRACTION * 100,
        BAR_LOOKBACK,
        MAX_STRATEGY_WARMUP,
        trend_gld.FAST_PERIOD,
        trend_gld.SLOW_PERIOD,
        trend_uso.FAST_PERIOD,
        trend_uso.SLOW_PERIOD,
        mean_reversion.PERIOD,
        momentum.PERIOD,
    )

    while True:
        try:
            logger.info("Bot running and monitoring...")

            last_daily_pnl_log_at = maybe_log_daily_pnl(
                portfolio,
                last_daily_pnl_log_at,
            )

            for symbol, config in universe.items():
                process_symbol(api, portfolio, risk_manager, symbol, config)

            # Pace requests to stay under Alpaca rate limits.
            time.sleep(LOOP_SLEEP_SECONDS)

        except APIError as exc:
            logger.error(
                "Alpaca API error (disconnect/rate limit): %s — backing off %ss",
                exc,
                ERROR_BACKOFF_SECONDS,
            )
            time.sleep(ERROR_BACKOFF_SECONDS)
        except (ConnectionError, TimeoutError, OSError) as exc:
            logger.error(
                "Network/API disconnect: %s — backing off %ss",
                exc,
                ERROR_BACKOFF_SECONDS,
            )
            time.sleep(ERROR_BACKOFF_SECONDS)
        except KeyboardInterrupt:
            logger.info("Shutdown requested; exiting main loop.")
            break
        except Exception:
            logger.exception(
                "Unexpected error in main loop — backing off %ss",
                ERROR_BACKOFF_SECONDS,
            )
            time.sleep(ERROR_BACKOFF_SECONDS)


if __name__ == "__main__":
    main()

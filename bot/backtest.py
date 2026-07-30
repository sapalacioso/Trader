"""Historical backtest engine for the three live trading strategies."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from alpaca_trade_api.rest import TimeFrame

try:
    from main import build_universe, create_alpaca_client, fetch_ohlcv
    from risk_manager import RiskManager
    from strategies import (
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        TrendFollowingStrategy,
    )
except ImportError:
    from bot.main import build_universe, create_alpaca_client, fetch_ohlcv
    from bot.risk_manager import RiskManager
    from bot.strategies import (
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        TrendFollowingStrategy,
    )

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EQUITY_CHART_PATH = PROJECT_ROOT / "backtest_results.png"

HISTORY_DAYS = 180  # ~6 months
INITIAL_EQUITY = 100_000.0
SLIPPAGE_PCT = 0.0005  # 0.05% per trade side
COMMISSION = 0.0


@dataclass
class Trade:
    """Closed round-trip trade record."""

    symbol: str
    strategy: str
    direction: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    qty: float
    pnl: float


@dataclass
class SymbolBacktestResult:
    """Backtest output for a single instrument."""

    symbol: str
    strategy: str
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    metrics: dict[str, float] = field(default_factory=dict)


def fetch_history(
    api: Any,
    symbol: str,
    timeframe: TimeFrame,
    *,
    crypto: bool,
    days: int = HISTORY_DAYS,
) -> pd.DataFrame:
    """Pull ``days`` of OHLCV history, paging when Alpaca hits the row cap."""
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    start = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    frames: list[pd.DataFrame] = []
    cursor = start
    page_limit = 10_000

    while True:
        df = fetch_ohlcv(
            api,
            symbol,
            timeframe,
            crypto=crypto,
            limit=page_limit,
            start=cursor,
            end=end,
            lookback_days=days,
        )
        if df.empty:
            break

        frames.append(df)
        last_ts = pd.Timestamp(df.index[-1])
        if len(df) < page_limit:
            break

        next_start = (last_ts + pd.Timedelta(milliseconds=1))
        if next_start.tzinfo is None:
            next_start = next_start.tz_localize("UTC")
        else:
            next_start = next_start.tz_convert("UTC")
        cursor = next_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        if next_start.to_pydatetime() >= end_dt:
            break

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _apply_slippage(price: float, *, side: str, is_entry: bool) -> float:
    """Worsen the fill by ``SLIPPAGE_PCT`` against the trader."""
    if side == "LONG":
        return price * (1.0 + SLIPPAGE_PCT) if is_entry else price * (1.0 - SLIPPAGE_PCT)
    return price * (1.0 - SLIPPAGE_PCT) if is_entry else price * (1.0 + SLIPPAGE_PCT)


def run_symbol_backtest(
    symbol: str,
    strategy_name: str,
    strategy: Any,
    df: pd.DataFrame,
    risk_manager: RiskManager,
    initial_equity: float = INITIAL_EQUITY,
) -> SymbolBacktestResult:
    """
    Simulate one instrument with strategy signals, ATR sizing, and slippage.

    Signals come from ``generate_signal_series`` (same logic as live
    ``generate_signals``). Commissions are $0; slippage is 0.05%/side.
    """
    result = SymbolBacktestResult(symbol=symbol, strategy=strategy_name)
    if df.empty:
        result.equity_curve = pd.Series(dtype=float)
        result.metrics = _empty_metrics()
        return result

    signals = strategy.generate_signal_series(df, symbol)
    closes = df["close"].astype(float)

    equity = float(initial_equity)
    position: dict[str, Any] | None = None
    equity_points: list[tuple[pd.Timestamp, float]] = []
    trades: list[Trade] = []

    for i in range(len(df)):
        ts = pd.Timestamp(df.index[i])
        mark = float(closes.iloc[i])
        signal = str(signals.iloc[i])
        window = df.iloc[: i + 1]

        # Mark-to-market open position.
        if position is not None:
            if position["side"] == "LONG":
                unrealized = (mark - position["entry_price"]) * position["qty"]
            else:
                unrealized = (position["entry_price"] - mark) * position["qty"]
            mtm_equity = position["equity_at_entry"] + unrealized
        else:
            mtm_equity = equity

        # Determine whether this bar closes the open position.
        exit_side: str | None = None
        if position is not None:
            if position["side"] == "LONG" and signal in {"EXIT_LONG", "SHORT"}:
                exit_side = "LONG"
            elif position["side"] == "SHORT" and signal in {"EXIT_SHORT", "LONG"}:
                exit_side = "SHORT"

        if exit_side is not None and position is not None:
            exit_px = _apply_slippage(mark, side=exit_side, is_entry=False)
            if exit_side == "LONG":
                pnl = (exit_px - position["entry_price"]) * position["qty"]
            else:
                pnl = (position["entry_price"] - exit_px) * position["qty"]
            pnl -= COMMISSION
            equity = position["equity_at_entry"] + pnl
            trades.append(
                Trade(
                    symbol=symbol,
                    strategy=strategy_name,
                    direction=exit_side,
                    entry_time=position["entry_time"],
                    exit_time=ts,
                    entry_price=position["entry_price"],
                    exit_price=exit_px,
                    qty=position["qty"],
                    pnl=pnl,
                )
            )
            position = None
            mtm_equity = equity

        # Entries only when flat.
        entry_side: str | None = None
        if position is None:
            if signal == "LONG":
                entry_side = "LONG"
            elif signal == "SHORT":
                entry_side = "SHORT"

        if entry_side is not None:
            try:
                atr = risk_manager.calculate_atr(window)
                qty = risk_manager.calculate_position_size(equity, atr, mark)
            except ValueError:
                qty = 0.0

            if qty > 0:
                entry_px = _apply_slippage(mark, side=entry_side, is_entry=True)
                notional = entry_px * qty
                if notional > equity > 0:
                    qty = equity / entry_px
                if qty > 0:
                    position = {
                        "side": entry_side,
                        "entry_price": entry_px,
                        "qty": qty,
                        "entry_time": ts,
                        "equity_at_entry": equity,
                    }
                    mtm_equity = equity

        equity_points.append((ts, float(mtm_equity)))

    # Force-flat at end of sample for realized stats.
    if position is not None:
        mark = float(closes.iloc[-1])
        exit_px = _apply_slippage(mark, side=position["side"], is_entry=False)
        if position["side"] == "LONG":
            pnl = (exit_px - position["entry_price"]) * position["qty"]
        else:
            pnl = (position["entry_price"] - exit_px) * position["qty"]
        pnl -= COMMISSION
        equity = position["equity_at_entry"] + pnl
        trades.append(
            Trade(
                symbol=symbol,
                strategy=strategy_name,
                direction=position["side"],
                entry_time=position["entry_time"],
                exit_time=pd.Timestamp(df.index[-1]),
                entry_price=position["entry_price"],
                exit_price=exit_px,
                qty=position["qty"],
                pnl=pnl,
            )
        )
        if equity_points:
            equity_points[-1] = (equity_points[-1][0], float(equity))

    curve = pd.Series({ts: val for ts, val in equity_points}, dtype=float).sort_index()
    result.trades = trades
    result.equity_curve = curve
    result.metrics = compute_metrics(trades, curve, initial_equity)
    return result


def _empty_metrics() -> dict[str, float]:
    return {
        "total_trades": 0.0,
        "win_rate": 0.0,
        "average_win": 0.0,
        "average_loss": 0.0,
        "profit_factor": 0.0,
        "max_drawdown": 0.0,
        "sharpe_ratio": 0.0,
        "total_return": 0.0,
    }


def compute_metrics(
    trades: list[Trade],
    equity_curve: pd.Series,
    initial_equity: float,
) -> dict[str, float]:
    """Compute standard performance statistics from trades + equity curve."""
    metrics = _empty_metrics()
    if equity_curve is None or equity_curve.empty:
        return metrics

    pnls = np.array([t.pnl for t in trades], dtype=float)
    metrics["total_trades"] = float(len(trades))

    if len(pnls) > 0:
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        metrics["win_rate"] = float(len(wins) / len(pnls))
        metrics["average_win"] = float(wins.mean()) if len(wins) else 0.0
        metrics["average_loss"] = float(losses.mean()) if len(losses) else 0.0
        gross_profit = float(wins.sum()) if len(wins) else 0.0
        gross_loss = float(-losses.sum()) if len(losses) else 0.0
        if gross_loss > 0:
            metrics["profit_factor"] = gross_profit / gross_loss
        elif gross_profit > 0:
            metrics["profit_factor"] = float("inf")
        else:
            metrics["profit_factor"] = 0.0

    running_peak = equity_curve.cummax()
    drawdown = (equity_curve - running_peak) / running_peak.replace(0, np.nan)
    metrics["max_drawdown"] = float(drawdown.min()) if len(drawdown) else 0.0

    final_equity = float(equity_curve.iloc[-1])
    metrics["total_return"] = (final_equity / initial_equity) - 1.0

    daily = equity_curve.resample("1D").last().dropna().pct_change().dropna()
    if len(daily) > 1 and float(daily.std()) > 0:
        metrics["sharpe_ratio"] = float(daily.mean() / daily.std() * np.sqrt(252))
    else:
        metrics["sharpe_ratio"] = 0.0

    return metrics


def aggregate_strategy_results(
    results: list[SymbolBacktestResult],
) -> dict[str, dict[str, float]]:
    """Collapse per-symbol results into per-strategy aggregates."""
    by_strategy: dict[str, list[SymbolBacktestResult]] = {}
    for res in results:
        by_strategy.setdefault(res.strategy, []).append(res)

    summary: dict[str, dict[str, float]] = {}
    for name, group in by_strategy.items():
        trades = [t for r in group for t in r.trades]
        normalized: list[pd.Series] = []
        for r in group:
            if r.equity_curve.empty:
                continue
            normalized.append(r.equity_curve / float(r.equity_curve.iloc[0]))
        if normalized:
            aligned = pd.concat(normalized, axis=1, sort=True).ffill().dropna(how="all")
            curve = aligned.mean(axis=1) * INITIAL_EQUITY
        else:
            curve = pd.Series(dtype=float)
        summary[name] = compute_metrics(trades, curve, INITIAL_EQUITY)
    return summary


def print_summary_table(
    per_symbol: list[SymbolBacktestResult],
    per_strategy: dict[str, dict[str, float]],
) -> None:
    """Pretty-print performance tables and flag negative-Sharpe strategies."""
    headers = [
        "Name",
        "Trades",
        "WinRate",
        "AvgWin",
        "AvgLoss",
        "ProfitFactor",
        "MaxDD",
        "Sharpe",
        "TotalRet",
    ]

    def _fmt_row(name: str, m: dict[str, float]) -> list[str]:
        pf = m["profit_factor"]
        pf_s = "inf" if np.isinf(pf) else f"{pf:.2f}"
        return [
            name,
            f"{int(m['total_trades'])}",
            f"{m['win_rate'] * 100:.1f}%",
            f"{m['average_win']:.2f}",
            f"{m['average_loss']:.2f}",
            pf_s,
            f"{m['max_drawdown'] * 100:.2f}%",
            f"{m['sharpe_ratio']:.2f}",
            f"{m['total_return'] * 100:.2f}%",
        ]

    print("\n=== Per-Instrument Backtest (6 months) ===")
    _print_table(headers, [_fmt_row(r.symbol, r.metrics) for r in per_symbol])

    print("\n=== Per-Strategy Aggregate ===")
    _print_table(
        headers,
        [_fmt_row(name, metrics) for name, metrics in per_strategy.items()],
    )

    flagged = [
        name
        for name, metrics in per_strategy.items()
        if metrics.get("sharpe_ratio", 0.0) < 0
    ]
    if flagged:
        print("\n*** NEGATIVE SHARPE FLAG ***")
        for name in flagged:
            print(
                f"  - {name}: Sharpe={per_strategy[name]['sharpe_ratio']:.2f} "
                "(negative over the 6-month sample)"
            )
    else:
        print("\nNo strategies flagged for negative Sharpe over the 6-month window.")


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    print(fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def save_equity_chart(
    results: list[SymbolBacktestResult],
    path: Path = EQUITY_CHART_PATH,
) -> Path:
    """Plot combined + per-symbol equity curves and save as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))

    combined_parts: list[pd.Series] = []
    for res in results:
        if res.equity_curve.empty:
            continue
        ax.plot(
            res.equity_curve.index,
            res.equity_curve.values,
            alpha=0.7,
            label=f"{res.symbol} ({res.strategy})",
        )
        combined_parts.append(res.equity_curve / float(res.equity_curve.iloc[0]))

    if combined_parts:
        aligned = pd.concat(combined_parts, axis=1, sort=True).ffill().dropna(how="all")
        combined = aligned.mean(axis=1) * INITIAL_EQUITY
        ax.plot(
            combined.index,
            combined.values,
            color="black",
            linewidth=2.0,
            label="Equal-weight combined",
        )

    ax.set_title("Backtest Equity Curves (6 months)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity ($)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved equity chart to %s", path)
    return path


def strategy_name_for(symbol: str, universe: dict[str, dict[str, Any]]) -> str:
    """Human-readable strategy label for reporting."""
    strategy = universe[symbol]["strategy"]
    return strategy.__class__.__name__.replace("Strategy", "")


def run_backtest() -> list[SymbolBacktestResult]:
    """Fetch 6 months of data for all instruments and simulate strategies."""
    api = create_alpaca_client()
    risk_manager = RiskManager()
    universe = build_universe(
        MeanReversionStrategy(),
        MomentumBreakoutStrategy(),
        TrendFollowingStrategy(fast_ema=20, slow_ema=100),
        TrendFollowingStrategy(fast_ema=9, slow_ema=50),
    )

    results: list[SymbolBacktestResult] = []

    for symbol, config in universe.items():
        logger.info("Fetching ~%s days of history for %s ...", HISTORY_DAYS, symbol)
        df = fetch_history(
            api,
            symbol,
            config["timeframe"],
            crypto=bool(config["crypto"]),
            days=HISTORY_DAYS,
        )
        logger.info("%s: %s bars loaded", symbol, len(df))
        if df.empty:
            logger.warning("Skipping %s — no historical bars returned", symbol)
            continue

        name = strategy_name_for(symbol, universe)
        logger.info("Simulating %s / %s ...", name, symbol)
        result = run_symbol_backtest(
            symbol=symbol,
            strategy_name=name,
            strategy=config["strategy"],
            df=df,
            risk_manager=risk_manager,
            initial_equity=INITIAL_EQUITY,
        )
        results.append(result)
        logger.info(
            "%s done: trades=%s sharpe=%.2f return=%.2f%%",
            symbol,
            int(result.metrics["total_trades"]),
            result.metrics["sharpe_ratio"],
            result.metrics["total_return"] * 100,
        )

    return results


def main() -> None:
    """CLI entrypoint for the 6-month strategy backtest."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    results = run_backtest()
    if not results:
        logger.error("No backtest results produced — check API credentials / data feed.")
        sys.exit(1)

    per_strategy = aggregate_strategy_results(results)
    print_summary_table(results, per_strategy)
    chart_path = save_equity_chart(results)
    print(f"\nEquity curve saved to: {chart_path}")


if __name__ == "__main__":
    main()

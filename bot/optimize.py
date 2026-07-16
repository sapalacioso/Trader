"""
Grid-search parameter optimizer for the three live strategies.

Fetches the same ~6-month Alpaca history used by ``backtest.py``, then
evaluates parameter combinations in parallel. Base strategy classes are not
modified — parameters are applied on per-run instances only.
"""

from __future__ import annotations

import itertools
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import pandas as pd

try:
    from backtest import (
        HISTORY_DAYS,
        INITIAL_EQUITY,
        fetch_history,
        run_symbol_backtest,
    )
    from main import build_universe, create_alpaca_client
    from risk_manager import RiskManager
    from strategies import (
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        TrendFollowingStrategy,
    )
except ImportError:
    from bot.backtest import (
        HISTORY_DAYS,
        INITIAL_EQUITY,
        fetch_history,
        run_symbol_backtest,
    )
    from bot.main import build_universe, create_alpaca_client
    from bot.risk_manager import RiskManager
    from bot.strategies import (
        MeanReversionStrategy,
        MomentumBreakoutStrategy,
        TrendFollowingStrategy,
    )

logger = logging.getLogger(__name__)

TOP_N = 3

# Per-worker shared OHLCV (set once via ProcessPoolExecutor initializer).
_WORKER_DF: pd.DataFrame | None = None

# --- Search grids (from research brief) ------------------------------------

MEAN_REVERSION_GRID = {
    "sma_period": [10, 20, 30, 50],
    "std_mult": [1.5, 2.0, 2.5, 3.0],
}

MOMENTUM_GRID = {
    "lookback": [10, 20, 40, 60],
    "volume_mult": [1.0, 1.5, 2.0],
}

TREND_GRID = {
    "fast_ema": [9, 20, 50],
    "slow_ema": [50, 100, 200],
}

INSTRUMENT_STRATEGY: dict[str, str] = {
    "SPY": "mean_reversion",
    "QQQ": "mean_reversion",
    "BTC/USD": "momentum",
    "GLD": "trend",
    "USO": "trend",
}


@dataclass(frozen=True)
class TrialResult:
    """One completed parameter trial for a single instrument."""

    symbol: str
    strategy: str
    params: dict[str, float | int]
    sharpe_ratio: float
    total_return: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    profit_factor: float


def _param_product(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand a dict-of-lists into a list of parameter dicts via ``product``."""
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def build_trial_params(symbol: str) -> list[dict[str, Any]]:
    """Return the valid parameter combinations for ``symbol``."""
    kind = INSTRUMENT_STRATEGY[symbol]

    if kind == "mean_reversion":
        return _param_product(MEAN_REVERSION_GRID)

    if kind == "momentum":
        return _param_product(MOMENTUM_GRID)

    # Trend: require strictly faster < slower EMA spans.
    combos = _param_product(TREND_GRID)
    return [c for c in combos if c["fast_ema"] < c["slow_ema"]]


def make_strategy(kind: str, params: dict[str, Any], symbol: str) -> Any:
    """
    Instantiate a strategy and override parameters on the instance only.

    Leaves class-level defaults untouched for the live bot.
    """
    del symbol  # reserved for symbol-specific wiring later
    if kind == "mean_reversion":
        strategy = MeanReversionStrategy()
        strategy.PERIOD = int(params["sma_period"])
        mult = float(params["std_mult"])
        strategy.THRESHOLDS = {"SPY": mult, "QQQ": mult}
        return strategy

    if kind == "momentum":
        strategy = MomentumBreakoutStrategy()
        strategy.PERIOD = int(params["lookback"])
        strategy.VOLUME_MULTIPLIER = float(params["volume_mult"])
        return strategy

    if kind == "trend":
        return TrendFollowingStrategy(
            fast_ema=int(params["fast_ema"]),
            slow_ema=int(params["slow_ema"]),
        )

    raise ValueError(f"Unknown strategy kind: {kind}")


def _init_worker(index_iso: list[str], records: list[dict[str, float]]) -> None:
    """Load the shared OHLCV frame once into each worker process."""
    global _WORKER_DF
    df = pd.DataFrame.from_records(records)
    df.index = pd.to_datetime(index_iso, utc=True)
    _WORKER_DF = df[["open", "high", "low", "close", "volume"]]


def _evaluate_trial(payload: dict[str, Any]) -> TrialResult:
    """
    Worker entrypoint: run one backtest for one (symbol, params) pair.

    Must stay a top-level function so ``ProcessPoolExecutor`` can pickle it.
    """
    if _WORKER_DF is None or _WORKER_DF.empty:
        raise RuntimeError("Worker OHLCV frame was not initialized")

    symbol: str = payload["symbol"]
    kind: str = payload["kind"]
    params: dict[str, Any] = payload["params"]

    strategy = make_strategy(kind, params, symbol)
    risk_manager = RiskManager()
    result = run_symbol_backtest(
        symbol=symbol,
        strategy_name=kind,
        strategy=strategy,
        df=_WORKER_DF,
        risk_manager=risk_manager,
        initial_equity=INITIAL_EQUITY,
    )
    metrics = result.metrics
    return TrialResult(
        symbol=symbol,
        strategy=kind,
        params=dict(params),
        sharpe_ratio=float(metrics["sharpe_ratio"]),
        total_return=float(metrics["total_return"]),
        max_drawdown=float(metrics["max_drawdown"]),
        win_rate=float(metrics["win_rate"]),
        total_trades=int(metrics["total_trades"]),
        profit_factor=float(metrics["profit_factor"]),
    )


def _serialize_frame(df: pd.DataFrame) -> tuple[list[str], list[dict[str, float]]]:
    """Convert OHLCV to plain Python structures for the pool initializer."""
    frame = df[["open", "high", "low", "close", "volume"]].copy()
    index_iso = [pd.Timestamp(ts).isoformat() for ts in frame.index]
    records = frame.astype(float).to_dict("records")
    return index_iso, records


def optimize_symbol(
    symbol: str,
    df: pd.DataFrame,
    *,
    max_workers: int | None = None,
) -> list[TrialResult]:
    """
    Grid-search one instrument; return all trials sorted by Sharpe, then return.
    """
    kind = INSTRUMENT_STRATEGY[symbol]
    param_sets = build_trial_params(symbol)
    if df.empty:
        logger.warning("%s: empty history — skipping optimization", symbol)
        return []

    index_iso, records = _serialize_frame(df)
    jobs = [
        {"symbol": symbol, "kind": kind, "params": params}
        for params in param_sets
    ]

    workers = max_workers or min(os.cpu_count() or 2, len(jobs))
    logger.info(
        "%s: evaluating %s combinations with %s workers",
        symbol,
        len(jobs),
        workers,
    )

    results: list[TrialResult] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(index_iso, records),
    ) as pool:
        futures = [pool.submit(_evaluate_trial, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception:
                logger.exception("%s: trial failed", symbol)

    results.sort(key=lambda r: (r.sharpe_ratio, r.total_return), reverse=True)
    return results


def _format_params(params: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def print_top_results(symbol: str, ranked: list[TrialResult], top_n: int = TOP_N) -> None:
    """Pretty-print the top-N trials for one instrument."""
    kind = INSTRUMENT_STRATEGY[symbol]
    print(f"\n=== {symbol} ({kind}) — Top {top_n} ===")
    if not ranked:
        print("  (no results)")
        return

    for i, trial in enumerate(ranked[:top_n], start=1):
        pf = trial.profit_factor
        pf_s = "inf" if pf == float("inf") else f"{pf:.2f}"
        print(
            f"  #{i}  {_format_params(trial.params)}\n"
            f"       Sharpe={trial.sharpe_ratio:7.3f}  "
            f"Return={trial.total_return * 100:7.2f}%  "
            f"MaxDD={trial.max_drawdown * 100:6.2f}%  "
            f"WinRate={trial.win_rate * 100:5.1f}%  "
            f"Trades={trial.total_trades:4d}  "
            f"PF={pf_s}"
        )


def print_optimal_summary(best_by_symbol: dict[str, TrialResult]) -> None:
    """Print a clear console block with the single best params per instrument."""
    print("\n" + "=" * 72)
    print("OPTIMAL PARAMETERS (best Sharpe, then Total Return)")
    print("=" * 72)

    for symbol, trial in best_by_symbol.items():
        kind = INSTRUMENT_STRATEGY[symbol]
        print(f"\n{symbol}  [{kind}]")
        print(f"  params : {_format_params(trial.params)}")
        print(
            f"  metrics: Sharpe={trial.sharpe_ratio:.3f} | "
            f"Return={trial.total_return * 100:.2f}% | "
            f"MaxDD={trial.max_drawdown * 100:.2f}% | "
            f"Trades={trial.total_trades}"
        )

    print("\n" + "-" * 72)
    print("Copy-ready defaults (for later strategy wiring):")
    print("-" * 72)

    spy = best_by_symbol.get("SPY")
    qqq = best_by_symbol.get("QQQ")
    btc = best_by_symbol.get("BTC/USD")
    gld = best_by_symbol.get("GLD")
    uso = best_by_symbol.get("USO")

    if spy and qqq:
        print("MeanReversionStrategy:")
        print(f"  SPY -> PERIOD={spy.params['sma_period']}, std_mult={spy.params['std_mult']}")
        print(f"  QQQ -> PERIOD={qqq.params['sma_period']}, std_mult={qqq.params['std_mult']}")
    if btc:
        print("MomentumBreakoutStrategy:")
        print(
            f"  PERIOD={btc.params['lookback']}, "
            f"VOLUME_MULTIPLIER={btc.params['volume_mult']}"
        )
    if gld:
        print("TrendFollowingStrategy (GLD):")
        print(
            f"  FAST_PERIOD={gld.params['fast_ema']}, "
            f"SLOW_PERIOD={gld.params['slow_ema']}"
        )
    if uso:
        print("TrendFollowingStrategy (USO):")
        print(
            f"  FAST_PERIOD={uso.params['fast_ema']}, "
            f"SLOW_PERIOD={uso.params['slow_ema']}"
        )
    print()


def load_all_history() -> dict[str, pd.DataFrame]:
    """Download 6-month OHLCV once per instrument (shared across the grid)."""
    api = create_alpaca_client()
    universe = build_universe(
        MeanReversionStrategy(),
        MomentumBreakoutStrategy(),
        TrendFollowingStrategy(fast_ema=20, slow_ema=100),
        TrendFollowingStrategy(fast_ema=9, slow_ema=50),
    )
    history: dict[str, pd.DataFrame] = {}
    for symbol, config in universe.items():
        logger.info("Fetching ~%s days for %s ...", HISTORY_DAYS, symbol)
        df = fetch_history(
            api,
            symbol,
            config["timeframe"],
            crypto=bool(config["crypto"]),
            days=HISTORY_DAYS,
        )
        logger.info("%s: %s bars", symbol, len(df))
        history[symbol] = df
    return history


def run_optimization(*, max_workers: int | None = None) -> dict[str, list[TrialResult]]:
    """
    Full optimization pipeline: fetch once, grid-search each symbol in parallel.
    """
    history = load_all_history()
    all_ranked: dict[str, list[TrialResult]] = {}

    for symbol in INSTRUMENT_STRATEGY:
        ranked = optimize_symbol(symbol, history[symbol], max_workers=max_workers)
        all_ranked[symbol] = ranked
        print_top_results(symbol, ranked, top_n=TOP_N)

    best = {sym: trials[0] for sym, trials in all_ranked.items() if trials}
    if best:
        print_optimal_summary(best)
    else:
        logger.error("Optimization produced no successful trials.")

    return all_ranked


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    run_optimization(max_workers=None)


if __name__ == "__main__":
    main()

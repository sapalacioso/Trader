"""Daily portfolio reporter — posts a JSON digest to an n8n webhook."""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

try:
    from main import TRADES_CSV, DAILY_PNL_CSV, PROJECT_ROOT, create_alpaca_client
    from portfolio import Portfolio
    from risk_manager import RiskManager
except ImportError:
    from bot.main import TRADES_CSV, DAILY_PNL_CSV, PROJECT_ROOT, create_alpaca_client
    from bot.portfolio import Portfolio
    from bot.risk_manager import RiskManager

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 30


def _load_env() -> str:
    """Load ``.env`` and return the configured n8n webhook URL."""
    load_dotenv(PROJECT_ROOT / ".env")
    webhook = os.getenv("N8N_WEBHOOK_URL", "").strip()
    if not webhook:
        raise RuntimeError(
            "N8N_WEBHOOK_URL is not set. Add it to the project .env file."
        )
    return webhook


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV if present; otherwise return an empty DataFrame."""
    if not path.exists():
        logger.warning("CSV not found: %s", path)
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to read %s: %s", path, exc)
        return pd.DataFrame()


def _parse_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize trades.csv column names and types."""
    if trades_df.empty:
        return trades_df

    df = trades_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    rename = {
        "entry price": "entry_price",
        "exit price": "exit_price",
        "profit/loss": "profit_loss",
        "position size": "position_size",
    }
    df = df.rename(columns=rename)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

    for col in ("entry_price", "exit_price", "profit_loss", "position_size"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _closed_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Rows that represent completed trades with a P&L figure."""
    if trades_df.empty or "profit_loss" not in trades_df.columns:
        return pd.DataFrame()
    closed = trades_df.dropna(subset=["profit_loss"]).copy()
    # Prefer explicit EXIT rows when direction is present.
    if "direction" in closed.columns:
        exits = closed[
            closed["direction"].astype(str).str.upper().str.startswith("EXIT")
        ]
        if not exits.empty:
            return exits
    return closed


def _pnl_for_date(daily_pnl: pd.DataFrame, target: datetime.date) -> float | None:
    """Lookup total/daily P&L for a calendar date from daily_pnl.csv."""
    if daily_pnl.empty:
        return None

    df = daily_pnl.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" not in df.columns:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    row = df.loc[df["date"] == target]
    if row.empty:
        return None

    for col in ("daily_pnl", "pnl", "total_pnl"):
        if col in row.columns:
            value = pd.to_numeric(row.iloc[0][col], errors="coerce")
            if pd.notna(value):
                return float(value)
    return None


def _estimate_day_pnl_from_trades(
    trades_df: pd.DataFrame,
    target: datetime.date,
) -> float:
    """Sum realized P&L of closed trades whose timestamp falls on ``target``."""
    closed = _closed_trades(trades_df)
    if closed.empty or "timestamp" not in closed.columns:
        return 0.0
    mask = closed["timestamp"].dt.date == target
    return float(closed.loc[mask, "profit_loss"].fillna(0.0).sum())


def _seven_day_win_rate(trades_df: pd.DataFrame, now: datetime) -> float | None:
    """Win rate of closed trades over the trailing 7 days."""
    closed = _closed_trades(trades_df)
    if closed.empty or "timestamp" not in closed.columns:
        return None

    cutoff = now - timedelta(days=7)
    recent = closed.loc[closed["timestamp"] >= cutoff]
    if recent.empty:
        return None

    wins = (recent["profit_loss"] > 0).sum()
    return float(wins / len(recent))


def _best_worst_trades(trades_df: pd.DataFrame) -> tuple[dict | None, dict | None]:
    """Return best and worst closed trade detail dicts."""
    closed = _closed_trades(trades_df)
    if closed.empty:
        return None, None

    best_idx = closed["profit_loss"].idxmax()
    worst_idx = closed["profit_loss"].idxmin()

    def _row_to_dict(idx: Any) -> dict[str, Any]:
        row = closed.loc[idx]
        ts = row["timestamp"] if "timestamp" in closed.columns else None
        return {
            "timestamp": ts.isoformat() if pd.notna(ts) else None,
            "instrument": row.get("instrument"),
            "direction": row.get("direction"),
            "entry_price": _safe_float(row.get("entry_price")),
            "exit_price": _safe_float(row.get("exit_price")),
            "profit_loss": _safe_float(row.get("profit_loss")),
            "position_size": _safe_float(row.get("position_size")),
        }

    return _row_to_dict(best_idx), _row_to_dict(worst_idx)


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _open_positions_payload(portfolio: Portfolio) -> list[dict[str, Any]]:
    """Serialize live Alpaca positions for the webhook body."""
    positions = portfolio.get_positions()
    payload: list[dict[str, Any]] = []
    for symbol, pos in positions.items():
        payload.append(
            {
                "symbol": symbol,
                "side": pos.get("side"),
                "qty": pos.get("qty"),
                "entry_price": pos.get("avg_entry_price"),
                "current_price": pos.get("current_price"),
                "unrealized_pl": pos.get("unrealized_pl"),
                "market_value": pos.get("market_value"),
            }
        )
    return payload


def _risk_flags(portfolio: Portfolio, risk_manager: RiskManager) -> dict[str, Any]:
    """
    Build risk alert flags: circuit-breaker drawdown and BTC correlation block.
    """
    halted = portfolio.check_circuit_breaker()
    equity = portfolio.get_equity()
    peak = portfolio.peak_equity or equity
    drawdown = 0.0 if peak <= 0 else (peak - equity) / peak

    positions = portfolio.get_positions()
    btc_long_allowed = risk_manager.correlation_filter("BTC/USD", "long", positions)
    long_symbols = {
        sym.upper()
        for sym, pos in positions.items()
        if float(pos.get("qty", 0)) > 0 or str(pos.get("side", "")).lower() == "long"
    }

    flags = {
        "circuit_breaker_halted": bool(halted),
        "drawdown_alert": bool(drawdown > portfolio.MAX_DRAWDOWN_FRACTION),
        "current_drawdown_pct": round(drawdown * 100, 4),
        "peak_equity": peak,
        "correlation_block_btc_long": not btc_long_allowed,
        "long_spy_and_qqq": ("SPY" in long_symbols and "QQQ" in long_symbols),
        "alerts": [],
    }

    if flags["circuit_breaker_halted"] or flags["drawdown_alert"]:
        flags["alerts"].append(
            f"Drawdown alert: equity is {flags['current_drawdown_pct']:.2f}% below peak"
        )
    if flags["correlation_block_btc_long"]:
        flags["alerts"].append(
            "Correlation block active: BTC/USD LONG would be rejected (long SPY+QQQ)"
        )

    return flags


def build_report_payload(
    portfolio: Portfolio,
    risk_manager: RiskManager,
    trades_path: Path = TRADES_CSV,
    daily_pnl_path: Path = DAILY_PNL_CSV,
) -> dict[str, Any]:
    """Assemble the full JSON payload for the automation webhook."""
    now = datetime.now(timezone.utc)
    today = now.date()
    yesterday = today - timedelta(days=1)

    trades_df = _parse_trades(_read_csv(trades_path))
    daily_pnl_df = _read_csv(daily_pnl_path)

    today_pnl = _pnl_for_date(daily_pnl_df, today)
    yesterday_pnl = _pnl_for_date(daily_pnl_df, yesterday)
    if today_pnl is None:
        today_pnl = _estimate_day_pnl_from_trades(trades_df, today)
    if yesterday_pnl is None:
        yesterday_pnl = _estimate_day_pnl_from_trades(trades_df, yesterday)

    best_trade, worst_trade = _best_worst_trades(trades_df)
    win_rate_7d = _seven_day_win_rate(trades_df, now)
    equity = portfolio.get_equity()

    return {
        "generated_at": now.isoformat(),
        "current_equity": equity,
        "open_positions": _open_positions_payload(portfolio),
        "pnl": {
            "today": today_pnl,
            "yesterday": yesterday_pnl,
        },
        "trailing_7d_win_rate": win_rate_7d,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "risk_flags": _risk_flags(portfolio, risk_manager),
        "sources": {
            "trades_csv": str(trades_path),
            "daily_pnl_csv": str(daily_pnl_path),
        },
    }


def post_webhook(webhook_url: str, payload: dict[str, Any]) -> bool:
    """
    POST ``payload`` to the n8n webhook.

    Returns True on HTTP 2xx; logs and returns False on failure.
    """
    try:
        response = requests.post(
            webhook_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        if 200 <= response.status_code < 300:
            logger.info(
                "Webhook delivered (%s) bytes=%s",
                response.status_code,
                len(response.content),
            )
            return True

        logger.error(
            "Webhook POST failed: status=%s body=%s",
            response.status_code,
            response.text[:500],
        )
        return False
    except requests.Timeout:
        logger.error("Webhook POST timed out after %ss", REQUEST_TIMEOUT_SECONDS)
        return False
    except requests.RequestException as exc:
        logger.error("Webhook POST error: %s", exc)
        return False


def main() -> int:
    """Cron-friendly entrypoint: build report and POST to n8n."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    try:
        webhook_url = _load_env()
        api = create_alpaca_client()
        portfolio = Portfolio(api)
        risk_manager = RiskManager()
        payload = build_report_payload(portfolio, risk_manager)
    except Exception:
        logger.exception("Failed to build report payload")
        return 1

    logger.info(
        "Report ready: equity=%.2f positions=%s alerts=%s",
        payload["current_equity"],
        len(payload["open_positions"]),
        len(payload["risk_flags"].get("alerts", [])),
    )

    ok = post_webhook(webhook_url, payload)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())

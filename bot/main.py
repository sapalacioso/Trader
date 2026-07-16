"""Bot entrypoint: Alpaca client bootstrap, CSV logging, and monitoring loop."""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from pathlib import Path

import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import APIError
from dotenv import load_dotenv

try:
    from portfolio import Portfolio
    from risk_manager import RiskManager
except ImportError:  # python -m bot.main / package import
    from bot.portfolio import Portfolio
    from bot.risk_manager import RiskManager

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

LOOP_SLEEP_SECONDS = 60
ERROR_BACKOFF_SECONDS = 120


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

    Returns:
        Configured :class:`alpaca_trade_api.REST` instance.

    Raises:
        RuntimeError: If any required environment variable is missing.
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


def main() -> None:
    """Initialize services and run the continuous monitoring loop."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    ensure_csv_logs()
    api = create_alpaca_client()
    portfolio = Portfolio(api)
    risk_manager = RiskManager()

    logger.info(
        "Initialized Portfolio and RiskManager (ATR period=%s, risk=%.0f%%/ATR)",
        risk_manager.ATR_PERIOD,
        risk_manager.RISK_FRACTION * 100,
    )

    while True:
        try:
            # Strategy execution will be wired here in a later iteration.
            logger.info("Bot running and monitoring...")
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

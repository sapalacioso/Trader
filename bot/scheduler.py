"""Lightweight scheduler — runs the daily reporter at fixed times."""

from __future__ import annotations

import logging
import subprocess
import time

import schedule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_reporter() -> None:
    """Execute bot/reporter.py as a subprocess."""
    logger.info("Running daily reporter...")
    result = subprocess.run(["python", "bot/reporter.py"], check=False)
    if result.returncode != 0:
        logger.error("Reporter exited with code %s", result.returncode)
    else:
        logger.info("Reporter finished successfully")


def main() -> None:
    # VPS clock is UTC; schedule times below are UTC equivalents of America/Bogota (UTC-5).
    schedule.every().day.at("12:00").do(run_reporter)  # 07:00 AM UTC-5 / Bogota
    schedule.every().day.at("02:00").do(run_reporter)  # 09:00 PM UTC-5 / Bogota
    logger.info(
        "Scheduler started — reporter will run daily at 12:00 UTC (07:00 Bogota) "
        "and 02:00 UTC (21:00 Bogota)"
    )

    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    main()

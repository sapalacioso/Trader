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
    schedule.every().day.at("07:00").do(run_reporter)
    schedule.every().day.at("21:00").do(run_reporter)
    logger.info("Scheduler started — reporter will run daily at 07:00 and 21:00")

    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    main()

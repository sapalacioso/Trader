"""Edge-case checks for fractional share position sizing ($1k accounts)."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

# Allow `python tests/test_fractional_sizing.py` from the Trader root.
_TRADER_ROOT = Path(__file__).resolve().parent.parent
_BOT_DIR = _TRADER_ROOT / "bot"
for _path in (_TRADER_ROOT, _BOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from risk_manager import RiskManager  # noqa: E402


def _load_format_qty():
    """Load ``_format_qty`` from main.py without importing Alpaca deps."""
    source = (_BOT_DIR / "main.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_format_qty":
            ns: dict = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), "main.py", "exec"), ns)
            return ns["_format_qty"]
    raise RuntimeError("_format_qty not found in bot/main.py")


class TestFractionalSizing(unittest.TestCase):
    """Verify small-capital accounts receive fractional, not truncated, sizes."""

    def test_atr_risk_qty_is_fractional_not_truncated(self) -> None:
        """$1,000 equity / $650 price / $15 ATR → ~0.6667 ATR shares, not 0."""
        risk_manager = RiskManager()
        equity = 1_000.0
        atr = 15.0
        price = 650.0

        # Raw ATR risk size before the notional ceiling.
        atr_qty = round((risk_manager.RISK_FRACTION * equity) / atr, 4)
        self.assertEqual(atr_qty, 0.6667)
        self.assertNotEqual(int(atr_qty), atr_qty)

        qty = risk_manager.calculate_position_size(equity, atr, price)

        self.assertIsInstance(qty, float)
        self.assertGreater(qty, 0.0)
        # Must never collapse to whole-share truncation (int(0.x) == 0).
        self.assertNotEqual(qty, float(int(qty)))
        # 20% equity ceiling caps notional at $200 → 200/650 ≈ 0.3077.
        self.assertEqual(qty, 0.3077)
        self.assertGreaterEqual(qty, RiskManager.MIN_FRACTIONAL_QTY)

    def test_format_qty_preserves_equity_fractions(self) -> None:
        """Live order path must not int()-truncate equity quantities."""
        format_qty = _load_format_qty()
        self.assertEqual(format_qty(0.6667, crypto=False), 0.6667)
        self.assertEqual(format_qty(0.3077, crypto=False), 0.3077)
        self.assertEqual(format_qty(0.009, crypto=False), 0.0)
        # Guard against regressions to float(int(qty)).
        self.assertNotEqual(format_qty(0.6667, crypto=False), 0.0)

    def test_below_fractional_threshold_returns_zero(self) -> None:
        """Sizes under Alpaca's 0.01 share minimum are skipped."""
        risk_manager = RiskManager()
        # (0.01 * 1000) / 2000 = 0.005 → below 0.01 after rounding.
        qty = risk_manager.calculate_position_size(
            equity=1_000.0,
            atr=2_000.0,
            price=650.0,
        )
        self.assertEqual(qty, 0.0)


if __name__ == "__main__":
    unittest.main()

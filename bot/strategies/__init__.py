"""Signal-generation strategies for SPY/QQQ, BTC/USD, and GLD/USO."""

from .mean_reversion import MeanReversionStrategy
from .momentum_breakout import MomentumBreakoutStrategy
from .trend_following import TrendFollowingStrategy

__all__ = [
    "MeanReversionStrategy",
    "MomentumBreakoutStrategy",
    "TrendFollowingStrategy",
]

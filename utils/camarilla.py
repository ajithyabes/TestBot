"""
utils/camarilla.py — Camarilla Pivot Levels  ✅ NEW in v4

PURPOSE:
    Pre-compute intraday S/R levels from previous day OHLC.
    Camarilla levels are respected by BANKNIFTY and large-cap stocks
    ~60-65% of the time — free, high-accuracy intraday reference points.

LEVELS:
    H4 / L4 — Breakout zones: above H4=strong bullish, below L4=strong bearish
    H3 / L3 — Reversal zones: touch H3 from below → expect resistance
    H1/H2/L1/L2 — Mid-range support/resistance (less critical intraday)

USAGE:
    from utils.camarilla import CamarillaLevels
    levels = CamarillaLevels.compute(prev_high=22500, prev_low=22200, prev_close=22400)
    boost = levels.confidence_boost(current_price=22510, signal="BUY")
    # → 0.10 if price just broke above H3/H4 in BUY direction

INTEGRATION with ConfidenceFactors:
    confidence += camarilla_levels.confidence_boost(ltp, signal)
"""

from dataclasses import dataclass
from typing import Optional
from loguru import logger


@dataclass
class CamarillaLevels:
    """Camarilla pivot levels for one symbol (computed daily)."""

    prev_high:  float
    prev_low:   float
    prev_close: float

    # Computed levels (set by compute())
    H4: float = 0.0
    H3: float = 0.0
    H2: float = 0.0
    H1: float = 0.0
    L1: float = 0.0
    L2: float = 0.0
    L3: float = 0.0
    L4: float = 0.0

    @classmethod
    def compute(
        cls,
        prev_high:  float,
        prev_low:   float,
        prev_close: float,
    ) -> "CamarillaLevels":
        """
        Standard Camarilla formula:
            H4 = close + (high - low) × 1.1 / 2
            H3 = close + (high - low) × 1.1 / 4
            H2 = close + (high - low) × 1.1 / 6
            H1 = close + (high - low) × 1.1 / 12
            L1-L4 mirror of H1-H4
        """
        rng = prev_high - prev_low
        obj = cls(prev_high=prev_high, prev_low=prev_low, prev_close=prev_close)
        obj.H4 = round(prev_close + rng * 1.1 / 2,  2)
        obj.H3 = round(prev_close + rng * 1.1 / 4,  2)
        obj.H2 = round(prev_close + rng * 1.1 / 6,  2)
        obj.H1 = round(prev_close + rng * 1.1 / 12, 2)
        obj.L1 = round(prev_close - rng * 1.1 / 12, 2)
        obj.L2 = round(prev_close - rng * 1.1 / 6,  2)
        obj.L3 = round(prev_close - rng * 1.1 / 4,  2)
        obj.L4 = round(prev_close - rng * 1.1 / 2,  2)
        logger.debug(
            f"Camarilla | H4={obj.H4} H3={obj.H3} L3={obj.L3} L4={obj.L4}"
        )
        return obj

    def confidence_boost(
        self,
        price:       float,
        signal:      str,          # "BUY" or "SELL"
        boost_amount: float = 0.10,
        tolerance_pct: float = 0.002,   # within 0.2% of level counts as "at level"
    ) -> float:
        """
        Returns a confidence boost when the trade direction aligns with
        a Camarilla breakout or bounce.

        BUY boost conditions:
            • Price just broke above H3 (bullish breakout from resistance → support)
            • Price bouncing off L3 (reversal at support)
            • Price broke above H4 (strong breakout)

        SELL boost conditions:
            • Price just broke below L3 (bearish breakout)
            • Price reversing at H3 (resistance rejection)
            • Price broke below L4 (strong breakdown)
        """
        if self.H3 == 0:
            return 0.0

        def near(level: float) -> bool:
            return abs(price - level) / level <= tolerance_pct

        above_h3 = price > self.H3
        below_l3 = price < self.L3
        above_h4 = price > self.H4
        below_l4 = price < self.L4

        if signal == "BUY":
            if above_h4:
                # Strongest breakout — full boost
                return boost_amount
            if above_h3 or near(self.L3):
                return boost_amount
        elif signal == "SELL":
            if below_l4:
                return boost_amount
            if below_l3 or near(self.H3):
                return boost_amount

        return 0.0

    def nearest_support(self, price: float) -> float:
        """Return the nearest S/R level below the current price."""
        levels = sorted([self.H4, self.H3, self.H2, self.H1,
                         self.L1, self.L2, self.L3, self.L4], reverse=True)
        below = [l for l in levels if l < price]
        return below[0] if below else self.L4

    def nearest_resistance(self, price: float) -> float:
        """Return the nearest S/R level above the current price."""
        levels = sorted([self.H4, self.H3, self.H2, self.H1,
                         self.L1, self.L2, self.L3, self.L4])
        above = [l for l in levels if l > price]
        return above[0] if above else self.H4

    def summary(self) -> str:
        return (
            f"Camarilla | H4={self.H4} H3={self.H3} H2={self.H2} H1={self.H1} | "
            f"L1={self.L1} L2={self.L2} L3={self.L3} L4={self.L4}"
        )

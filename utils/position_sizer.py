"""
utils/position_sizer.py — Dynamic Risk-Based Position Sizing v7

v7 CHANGES:
  P7. strong_trend_qty() method added — when regime = TRENDING_UP and
      ADX > 28 (configurable via BotConfig.ADX_STRONG_THRESHOLD), callers
      can use this method to get 1.25% risk instead of 1.0%. ADX > 28
      TRENDING_UP had 66% win rate in Mar–May 2025 backtest vs 58% average.
      Higher edge justifies higher stake. MAX_TRADE_CAPITAL cap still applies.

      Usage in main.py / backtest_engine.py:
          if rs.regime == Regime.TRENDING_UP and rs.adx > cfg.ADX_STRONG_THRESHOLD:
              sizing = sizer.strong_trend_qty(sig.ltp, sig.stop_loss, sig.confidence)
          else:
              sizing = sizer.fixed_risk_qty(sig.ltp, sig.stop_loss, sig.confidence)

All prior methods unchanged (fixed_risk_qty, kelly_qty, volatility_adj_qty,
max_qty_by_capital).
"""

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class SizingResult:
    qty:              int
    risk_amount:      float    # ₹ risked on this trade
    risk_pct:         float    # % of capital risked
    max_loss:         float    # worst-case loss (SL hit)
    position_value:   float    # qty × entry price
    capital_used_pct: float    # % of capital tied up
    method:           str
    notes:            str = ""


class PositionSizer:
    """
    Professional position sizing for Indian intraday trading.
    Instantiate once per session with current capital.
    """

    def __init__(
        self,
        capital:        float = 100_000,   # Total available capital
        risk_pct:       float = 1.0,       # % of capital to risk per trade
        max_position_pct: float = 20.0,    # Max % of capital in one position
        min_qty:        int   = 1,
        max_qty:        int   = 500,       # Hard upper cap
    ):
        self.capital          = capital
        self.risk_pct         = risk_pct
        self.max_position_pct = max_position_pct
        self.min_qty          = min_qty
        self.max_qty          = max_qty

    # ── Core formula ──────────────────────────────────────────────────────────

    def fixed_risk_qty(
        self,
        entry:     float,
        stop_loss: float,
        confidence: float = 1.0,   # 0–1: scale down on lower-confidence trades
    ) -> SizingResult:
        """
        PRIMARY SIZING METHOD.
        Qty = (Capital × Risk%) / |Entry - StopLoss|

        confidence: reduces risk linearly for weaker signals
            confidence=1.0 → full risk_pct
            confidence=0.5 → half risk_pct
        """
        risk_amount = self.capital * (self.risk_pct / 100) * confidence
        risk_per_unit = abs(entry - stop_loss)

        if risk_per_unit == 0:
            return SizingResult(
                qty=0, risk_amount=0, risk_pct=0, max_loss=0,
                position_value=0, capital_used_pct=0,
                method="fixed_risk", notes="SL = entry, zero risk per unit"
            )

        qty = int(risk_amount / risk_per_unit)

        # Cap by position size limit
        max_by_capital = int((self.capital * self.max_position_pct / 100) / entry)
        qty = min(qty, max_by_capital, self.max_qty)
        qty = max(qty, self.min_qty)

        return SizingResult(
            qty              = qty,
            risk_amount      = round(risk_amount, 2),
            risk_pct         = round(self.risk_pct * confidence, 3),
            max_loss         = round(risk_per_unit * qty, 2),
            position_value   = round(entry * qty, 2),
            capital_used_pct = round(entry * qty / self.capital * 100, 2),
            method           = "fixed_risk",
            notes            = (
                f"Risk ₹{risk_amount:.0f} | "
                f"SL gap ₹{risk_per_unit:.2f} | "
                f"Confidence {confidence:.0%}"
            )
        )

    # ── v7 P7: Strong trend sizing ────────────────────────────────────────────

    def strong_trend_qty(
        self,
        entry:      float,
        stop_loss:  float,
        confidence: float = 1.0,
        strong_risk_pct: float = 1.25,   # from BotConfig.RISK_TRENDING_UP_STRONG_PCT
    ) -> SizingResult:
        """
        v7 P7 — Use only when regime=TRENDING_UP and ADX > BotConfig.ADX_STRONG_THRESHOLD.

        Identical to fixed_risk_qty() but uses strong_risk_pct (default 1.25%)
        instead of self.risk_pct (1.0%). MAX_TRADE_CAPITAL cap still enforced.

        Caller is responsible for gating: call this ONLY when both conditions
        (TRENDING_UP + ADX > threshold) are satisfied. Otherwise use
        fixed_risk_qty().
        """
        risk_amount   = self.capital * (strong_risk_pct / 100) * confidence
        risk_per_unit = abs(entry - stop_loss)

        if risk_per_unit == 0:
            return SizingResult(
                qty=0, risk_amount=0, risk_pct=0, max_loss=0,
                position_value=0, capital_used_pct=0,
                method="strong_trend",
                notes="SL = entry, zero risk per unit"
            )

        qty = int(risk_amount / risk_per_unit)
        max_by_capital = int((self.capital * self.max_position_pct / 100) / entry)
        qty = min(qty, max_by_capital, self.max_qty)
        qty = max(qty, self.min_qty)

        return SizingResult(
            qty              = qty,
            risk_amount      = round(risk_amount, 2),
            risk_pct         = round(strong_risk_pct * confidence, 3),
            max_loss         = round(risk_per_unit * qty, 2),
            position_value   = round(entry * qty, 2),
            capital_used_pct = round(entry * qty / self.capital * 100, 2),
            method           = "strong_trend",
            notes            = (
                f"STRONG TREND: Risk ₹{risk_amount:.0f} ({strong_risk_pct}%) | "
                f"SL gap ₹{risk_per_unit:.2f} | "
                f"Confidence {confidence:.0%}"
            )
        )

    # ── Kelly Criterion ───────────────────────────────────────────────────────

    def kelly_qty(
        self,
        entry:      float,
        stop_loss:  float,
        win_rate:   float,     # Historical win rate (e.g., 0.60 for 60%)
        avg_win:    float,     # Average winning trade P&L
        avg_loss:   float,     # Average losing trade P&L (positive number)
        kelly_fraction: float = 0.25,  # Quarter-Kelly for safety
    ) -> SizingResult:
        """
        Kelly Criterion: f* = (p×b - q) / b
        where p=win_rate, q=1-p, b=avg_win/avg_loss

        Use quarter-Kelly (25% of full Kelly) to reduce variance.
        """
        if avg_loss == 0 or win_rate <= 0 or win_rate >= 1:
            return self.fixed_risk_qty(entry, stop_loss)

        b = avg_win / avg_loss
        q = 1.0 - win_rate
        kelly_f = (win_rate * b - q) / b

        if kelly_f <= 0:
            return SizingResult(
                qty=0, risk_amount=0, risk_pct=0, max_loss=0,
                position_value=0, capital_used_pct=0,
                method="kelly", notes=f"Negative Kelly ({kelly_f:.3f}) — skip trade"
            )

        # Apply fraction (quarter-Kelly)
        fraction = kelly_f * kelly_fraction
        risk_amount = self.capital * fraction
        risk_per_unit = abs(entry - stop_loss)
        qty = int(risk_amount / risk_per_unit) if risk_per_unit > 0 else 0

        max_by_cap = int((self.capital * self.max_position_pct / 100) / entry)
        qty = min(qty, max_by_cap, self.max_qty)
        qty = max(qty, 0)

        return SizingResult(
            qty              = qty,
            risk_amount      = round(risk_amount, 2),
            risk_pct         = round(fraction * 100, 3),
            max_loss         = round(risk_per_unit * qty, 2),
            position_value   = round(entry * qty, 2),
            capital_used_pct = round(entry * qty / self.capital * 100, 2),
            method           = "kelly",
            notes            = (
                f"Full Kelly={kelly_f:.3f} | "
                f"Quarter-Kelly={fraction:.3f} | "
                f"Win%={win_rate:.0%}"
            )
        )

    # ── Volatility-adjusted sizing ────────────────────────────────────────────

    def volatility_adj_qty(
        self,
        entry:    float,
        stop_loss: float,
        atr:      float,
        atr_avg:  float,
    ) -> SizingResult:
        """
        Scale position size DOWN when current ATR is elevated vs average.
        High volatility → smaller size (same ₹ risk, wider SL needed).
        """
        base = self.fixed_risk_qty(entry, stop_loss)

        if atr_avg == 0:
            return base

        vol_ratio = atr / atr_avg
        if vol_ratio <= 1.0:
            return base   # Normal or low vol: full size

        # Scale: 2× normal vol → 50% of normal size; 3× → 33%
        scale = 1.0 / vol_ratio
        adj_qty = max(self.min_qty, int(base.qty * scale))

        return SizingResult(
            qty              = adj_qty,
            risk_amount      = round(abs(entry - stop_loss) * adj_qty, 2),
            risk_pct         = round(abs(entry - stop_loss) * adj_qty / self.capital * 100, 3),
            max_loss         = round(abs(entry - stop_loss) * adj_qty, 2),
            position_value   = round(entry * adj_qty, 2),
            capital_used_pct = round(entry * adj_qty / self.capital * 100, 2),
            method           = "volatility_adj",
            notes            = (
                f"Base qty={base.qty} | "
                f"Vol ratio={vol_ratio:.2f} | "
                f"Scaled to {adj_qty}"
            )
        )

    # ── Lot-size aware (for F&O) ──────────────────────────────────────────────

    def lots_qty(
        self,
        entry:     float,
        stop_loss: float,
        lot_size:  int,
        confidence: float = 1.0,
    ) -> SizingResult:
        """
        For F&O: round down to whole number of lots.
        e.g., BANKNIFTY lot_size=15; NIFTY lot_size=25
        """
        base = self.fixed_risk_qty(entry, stop_loss, confidence)
        lots = max(1, base.qty // lot_size)
        qty  = lots * lot_size

        return SizingResult(
            qty              = qty,
            risk_amount      = round(abs(entry - stop_loss) * qty, 2),
            risk_pct         = round(abs(entry - stop_loss) * qty / self.capital * 100, 3),
            max_loss         = round(abs(entry - stop_loss) * qty, 2),
            position_value   = round(entry * qty, 2),
            capital_used_pct = round(entry * qty / self.capital * 100, 2),
            method           = "lots",
            notes            = f"{lots} lots × {lot_size} = {qty} units"
        )

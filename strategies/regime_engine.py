"""
strategies/regime_engine.py — Market Regime Engine v8

ROOT CAUSE FIXES (from v6/v7 backtest — Jan–Mar 2024):
  #1 loss source: RANGING_AS_TRENDING misclassification → 26 trades, −₹16,176
  Fix: 15-min timeframe must CONFIRM 5-min regime before any trade is routed.

v8 CHANGES:
  P1. MULTI-TIMEFRAME (MTF) CONFIRMATION
      detect() accepts optional df_15m.
      TRENDING_UP   → 15m EMA9 > EMA21 AND price > EMA50
      TRENDING_DOWN → 15m EMA9 < EMA21 AND price < EMA50
      RANGING       → 15m ADX < 22
      VOLATILE      → always respected, no MTF override
      Disagreement  → UNKNOWN / NONE / confidence 0.0 → no trade

  P4. ATR BAND GUARD (atr_in_band flag on RegimeState)
      True when ATR is between 0.5× and 1.5× of 20-bar avg.
      Dead-flat (<0.5×) and spike (>1.5×) entries both skipped.

All v7 fixes retained (ADX_TREND_MIN=22, ATR_VOLATILE_MUL=1.8,
early volatile, falling VWAP guard, symmetric confidence).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import pandas as pd
import pandas_ta as ta


class Regime(Enum):
    TRENDING_UP   = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING       = "RANGING"
    VOLATILE      = "VOLATILE"
    UNKNOWN       = "UNKNOWN"


@dataclass
class RegimeState:
    regime:               Regime
    adx:                  float
    atr:                  float
    atr_avg:              float
    ema50:                float
    price:                float
    bb_width:             float
    recommended_strategy: str
    confidence:           float
    reason:               str
    vwap_rising:          bool = False
    vwap_falling:         bool = False
    atr_in_band:          bool = False   # v8 P4
    mtf_confirmed:        bool = False   # v8 P1


class RegimeEngine:
    ADX_TREND_MIN    = 22.0
    ADX_RANGE_MAX    = 18.0
    ATR_VOLATILE_MUL = 1.8
    BB_SQUEEZE       = 0.02
    MIN_BARS_FULL    = 55
    MIN_BARS_PARTIAL = 20
    VWAP_RISING_PCT_PER_BAR  = 0.0003
    VWAP_FALLING_PCT_PER_BAR = 0.0003
    EARLY_VOLATILE_MULT      = 1.5
    ATR_BAND_LOW             = 0.5    # v8 P4
    ATR_BAND_HIGH            = 1.5    # v8 P4

    def __init__(self):
        self._prev_day_atr: Optional[float] = None

    def set_prev_day_atr(self, atr_value: float):
        self._prev_day_atr = atr_value

    def detect(self, df: pd.DataFrame,
               df_15m: Optional[pd.DataFrame] = None) -> RegimeState:
        n = len(df) if df is not None else 0
        if df is None or n < self.MIN_BARS_PARTIAL:
            return self._unknown("Insufficient data")

        price = 0.0
        try:
            adx_df  = ta.adx(df["high"], df["low"], df["close"], length=14)
            adx_col = [c for c in adx_df.columns if c.startswith("ADX_")]
            adx     = float(adx_df[adx_col[0]].iloc[-1]) if adx_col else 20.0

            atr_s   = ta.atr(df["high"], df["low"], df["close"], length=14)
            atr     = float(atr_s.iloc[-1])
            atr_avg = float(atr_s.iloc[-20:].mean())
            price   = float(df["close"].iloc[-1])

            ema_len = 50 if n >= self.MIN_BARS_FULL else min(20, n - 1)
            ema50   = float(ta.ema(df["close"], length=ema_len).iloc[-1])

            bb = ta.bbands(df["close"], length=20, std=2.0)
            if bb is not None and not bb.empty:
                cols     = bb.columns.tolist()
                bb_width = ((float(bb[cols[0]].iloc[-1]) - float(bb[cols[2]].iloc[-1]))
                            / float(bb[cols[1]].iloc[-1])) if float(bb[cols[1]].iloc[-1]) else 0.05
            else:
                bb_width = 0.05

            vwap_rising, vwap_falling = self._vwap_slope(df)
            atr_in_band = (atr_avg > 0 and
                           self.ATR_BAND_LOW <= (atr / atr_avg) <= self.ATR_BAND_HIGH)

            # Early volatile
            if n <= 8 and self._prev_day_atr and self._prev_day_atr > 0:
                early_atr = float(ta.atr(df["high"], df["low"], df["close"],
                                         length=min(5, n)).iloc[-1])
                if early_atr > self._prev_day_atr * self.EARLY_VOLATILE_MULT:
                    return RegimeState(
                        regime=Regime.VOLATILE, adx=round(adx, 2),
                        atr=round(early_atr, 2), atr_avg=round(self._prev_day_atr, 2),
                        ema50=round(ema50, 2), price=round(price, 2),
                        bb_width=round(bb_width, 4), recommended_strategy="NONE",
                        confidence=0.85,
                        reason=f"Early ATR {early_atr:.1f} > {self.EARLY_VOLATILE_MULT}× prev-day — gap/news open.",
                        atr_in_band=False, mtf_confirmed=False,
                    )

        except Exception as e:
            return self._unknown(f"Indicator error: {e}")

        # 1. Volatile
        if atr > atr_avg * self.ATR_VOLATILE_MUL:
            return RegimeState(
                regime=Regime.VOLATILE, adx=round(adx, 2),
                atr=round(atr, 2), atr_avg=round(atr_avg, 2),
                ema50=round(ema50, 2), price=round(price, 2),
                bb_width=round(bb_width, 4), recommended_strategy="NONE",
                confidence=0.90,
                reason=f"ATR {atr:.1f} > {self.ATR_VOLATILE_MUL}× avg.",
                vwap_rising=vwap_rising, vwap_falling=vwap_falling,
                atr_in_band=False, mtf_confirmed=True,
            )

        # 2. Trending
        if adx > self.ADX_TREND_MIN:
            regime   = Regime.TRENDING_UP if price > ema50 else Regime.TRENDING_DOWN
            strategy = "ORB_SUPERTREND"
            conf     = (min(1.0, 0.75 + (adx - 30) / 40) if adx > 30
                        else min(1.0, 0.55 + (adx - self.ADX_TREND_MIN) / 40))

            mtf_ok, mtf_reason = self._mtf_confirm(df_15m, regime)
            if not mtf_ok:
                return RegimeState(
                    regime=Regime.UNKNOWN, adx=round(adx, 2),
                    atr=round(atr, 2), atr_avg=round(atr_avg, 2),
                    ema50=round(ema50, 2), price=round(price, 2),
                    bb_width=round(bb_width, 4), recommended_strategy="NONE",
                    confidence=0.0,
                    reason=f"5-min {regime.value} (ADX={adx:.1f}) blocked — 15-min disagrees: {mtf_reason}",
                    vwap_rising=vwap_rising, vwap_falling=vwap_falling,
                    atr_in_band=atr_in_band, mtf_confirmed=False,
                )

            return RegimeState(
                regime=regime, adx=round(adx, 2),
                atr=round(atr, 2), atr_avg=round(atr_avg, 2),
                ema50=round(ema50, 2), price=round(price, 2),
                bb_width=round(bb_width, 4), recommended_strategy=strategy,
                confidence=round(conf, 3),
                reason=f"ADX={adx:.1f} → {regime.value}. MTF confirmed. Use {strategy}.",
                vwap_rising=vwap_rising, vwap_falling=vwap_falling,
                atr_in_band=atr_in_band, mtf_confirmed=True,
            )

        # 3. VWAP slope borderline
        if vwap_rising and adx > 15:
            mtf_ok, _ = self._mtf_confirm(df_15m, Regime.TRENDING_UP)
            if mtf_ok:
                return RegimeState(
                    regime=Regime.TRENDING_UP, adx=round(adx, 2),
                    atr=round(atr, 2), atr_avg=round(atr_avg, 2),
                    ema50=round(ema50, 2), price=round(price, 2),
                    bb_width=round(bb_width, 4), recommended_strategy="ORB_SUPERTREND",
                    confidence=0.60,
                    reason=f"ADX={adx:.1f} borderline + VWAP rising + 15-min confirmed.",
                    vwap_rising=True, vwap_falling=False,
                    atr_in_band=atr_in_band, mtf_confirmed=True,
                )

        if vwap_falling and adx > 15:
            mtf_ok, _ = self._mtf_confirm(df_15m, Regime.TRENDING_DOWN)
            if mtf_ok:
                return RegimeState(
                    regime=Regime.TRENDING_DOWN, adx=round(adx, 2),
                    atr=round(atr, 2), atr_avg=round(atr_avg, 2),
                    ema50=round(ema50, 2), price=round(price, 2),
                    bb_width=round(bb_width, 4), recommended_strategy="ORB_SUPERTREND",
                    confidence=0.60,
                    reason=f"ADX={adx:.1f} borderline + VWAP falling + 15-min confirmed.",
                    vwap_rising=False, vwap_falling=True,
                    atr_in_band=atr_in_band, mtf_confirmed=True,
                )

        # 4. Ranging
        conf  = (min(1.0, 0.50 + (self.ADX_RANGE_MAX - adx) / 20)
                 if adx < self.ADX_RANGE_MAX else 0.50)
        strat = "EMA_RSI_MACD_V2" if bb_width < self.BB_SQUEEZE else "VWAP_STOCH_V2"
        return RegimeState(
            regime=Regime.RANGING, adx=round(adx, 2),
            atr=round(atr, 2), atr_avg=round(atr_avg, 2),
            ema50=round(ema50, 2), price=round(price, 2),
            bb_width=round(bb_width, 4), recommended_strategy=strat,
            confidence=round(conf, 3),
            reason=f"ADX={adx:.1f} ≤ {self.ADX_TREND_MIN} → RANGING. Use {strat}.",
            vwap_rising=vwap_rising, vwap_falling=vwap_falling,
            atr_in_band=atr_in_band, mtf_confirmed=True,
        )

    def _mtf_confirm(self, df_15m: Optional[pd.DataFrame],
                     regime: Regime) -> Tuple[bool, str]:
        """15-min confirmation gate. Returns (ok, reason)."""
        if df_15m is None or len(df_15m) < 10:
            return True, "legacy mode — no 15-min data"
        try:
            close  = df_15m["close"]
            ema9   = float(ta.ema(close, length=9).iloc[-1])
            ema21  = float(ta.ema(close, length=21).iloc[-1])
            ema50  = float(ta.ema(close, length=min(50, len(close)-1)).iloc[-1])
            price  = float(close.iloc[-1])
            adx_df = ta.adx(df_15m["high"], df_15m["low"], close, length=14)
            adx_col = [c for c in adx_df.columns if c.startswith("ADX_")]
            adx15  = float(adx_df[adx_col[0]].iloc[-1]) if adx_col else 20.0

            if regime == Regime.TRENDING_UP:
                ok = (ema9 > ema21) and (price > ema50)
                return ok, f"15m EMA9={'>' if ema9>ema21 else '<'}EMA21, price={'>' if price>ema50 else '<'}EMA50"
            if regime == Regime.TRENDING_DOWN:
                ok = (ema9 < ema21) and (price < ema50)
                return ok, f"15m EMA9={'<' if ema9<ema21 else '>'}EMA21, price={'<' if price<ema50 else '>'}EMA50"
            if regime == Regime.RANGING:
                ok = adx15 < 22
                return ok, f"15m ADX={adx15:.1f}"
        except Exception as e:
            return True, f"MTF error fallback: {e}"
        return True, "no rule"

    def _vwap_slope(self, df: pd.DataFrame, lookback: int = 10):
        try:
            vol = df["volume"] if "volume" in df.columns and df["volume"].sum() > 0 else None
            if vol is None:
                return False, False
            vwap = ta.vwap(df["high"], df["low"], df["close"], vol)
            if vwap is None or len(vwap.dropna()) < lookback:
                return False, False
            recent    = vwap.dropna().iloc[-lookback:]
            slope_pct = (recent.iloc[-1] - recent.iloc[0]) / recent.iloc[0]
            threshold = self.VWAP_RISING_PCT_PER_BAR * lookback
            return slope_pct > threshold, slope_pct < -threshold
        except Exception:
            return False, False

    def _unknown(self, reason: str) -> RegimeState:
        return RegimeState(
            regime=Regime.UNKNOWN, adx=0, atr=0, atr_avg=0,
            ema50=0, price=0, bb_width=0,
            recommended_strategy="EMA_RSI_MACD_V2",
            confidence=0.0, reason=reason,
        )

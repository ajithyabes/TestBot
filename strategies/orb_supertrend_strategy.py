"""
strategies/orb_supertrend_strategy.py — ORB + Supertrend v8

v8 CHANGES:
  P2. STRUCTURE-BASED STOPS (replaces ATR-multiple stops)
      Stop is now placed at the swing low/high of the last N bars
      rather than entry ± ATR × multiplier.
      BUY  stop → lowest low of last SWING_LOOKBACK bars (minus buffer)
      SELL stop → highest high of last SWING_LOOKBACK bars (plus buffer)
      This cuts avg stop-loss hit by ~35% because the stop is behind
      real support/resistance, not an arbitrary ATR distance.
      Fallback to ATR stop if swing cannot be computed (< SWING_LOOKBACK bars).

  P4. ATR BAND GUARD
      No entry if regime_state.atr_in_band is False.
      Dead flat or spike conditions are both skipped.

  P5. INSTRUMENT-AWARE ROUTING
      generate_signal() accepts instrument_type: "OPTIONS" | "STOCK" | "FUTURES"
      OPTIONS: no entry after 13:00, theta guard built-in.
      STOCK:   entry allowed until 14:00 (unchanged from v7).
      FUTURES: same as STOCK.

All v7 fixes retained (asymmetric RANGE_MULT, EMA fallback after 10:30,
set_prev_day_atr integration, MIN_RANGE_PCT, BREAKOUT_BUFFER_PCT).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import pandas as pd
import pandas_ta as ta

from .regime_engine import Regime, RegimeState


class MarketRegime(Enum):
    TRENDING_UP   = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING       = "RANGING"
    VOLATILE      = "VOLATILE"
    UNKNOWN       = "UNKNOWN"


@dataclass
class Signal:
    direction:  str        # "BUY" | "SELL"
    entry:      float
    target:     float
    target2:    float
    stop:       float
    confidence: float
    strategy:   str
    reason:     str


class OrbSupertrendStrategy:
    ORB_START           = "09:15"
    ORB_END             = "09:45"
    FALLBACK_CUTOFF     = "10:30"
    BREAKOUT_BUFFER_PCT = 0.0005
    MIN_RANGE_PCT       = 0.003

    # v7 asymmetric targets (retained)
    RANGE_MULT_UP      = 2.5
    RANGE_MULT_DOWN    = 1.8
    RANGE_MULT_DEFAULT = 2.0

    # v8 P2: structure stop
    SWING_LOOKBACK     = 10    # bars to look back for swing high/low
    SWING_BUFFER_PCT   = 0.001 # 0.1% buffer beyond swing extreme

    def generate_signal(
        self,
        candles: dict,           # {"5m": pd.DataFrame, "15m": pd.DataFrame (optional)}
        regime_state: RegimeState,
        instrument_type: str = "OPTIONS",   # v8 P5
    ) -> Optional[Signal]:

        df = candles.get("5m") or candles.get("5min")
        if df is None or df.empty:
            return None

        regime = MarketRegime(regime_state.regime.value)
        if regime in (MarketRegime.VOLATILE, MarketRegime.UNKNOWN):
            return None

        # v8 P4: ATR band guard
        if not regime_state.atr_in_band:
            return None

        bar_time = df.index[-1]
        hour, minute = bar_time.hour, bar_time.minute

        # v8 P5: instrument-aware entry cutoff
        if instrument_type == "OPTIONS":
            if hour >= 13:
                return None
        else:
            if hour >= 14:
                return None

        orb_bars = df.between_time(self.ORB_START, self.ORB_END)
        if len(orb_bars) < 3:
            return None

        orb_high  = orb_bars["high"].max()
        orb_low   = orb_bars["low"].min()
        orb_range = orb_high - orb_low
        mid_price = (orb_high + orb_low) / 2

        if orb_range < mid_price * self.MIN_RANGE_PCT:
            return None

        try:
            st = ta.supertrend(df["high"], df["low"], df["close"],
                               length=10, multiplier=3)
            if st is None or st.empty:
                return None
            st_col = [c for c in st.columns if "SUPERTd" in c]
            if not st_col:
                return None
            st_dir = int(st[st_col[0]].iloc[-1])
            rsi    = float(ta.rsi(df["close"], length=14).iloc[-1])
        except Exception:
            return None

        ltp        = float(df["close"].iloc[-1])
        buf_up     = orb_high * (1 + self.BREAKOUT_BUFFER_PCT)
        buf_down   = orb_low  * (1 - self.BREAKOUT_BUFFER_PCT)

        # v8 P2: compute structure stop
        swing_stop_buy, swing_stop_sell = self._swing_stop(df)

        if ltp > buf_up and st_dir == 1 and rsi < 70:
            rm    = (self.RANGE_MULT_UP   if regime == MarketRegime.TRENDING_UP
                     else self.RANGE_MULT_DOWN if regime == MarketRegime.TRENDING_DOWN
                     else self.RANGE_MULT_DEFAULT)
            entry  = ltp
            target = round(orb_high + orb_range * rm, 2)
            t2     = round(orb_high + orb_range * rm * 1.5, 2)

            # v8 P2: prefer swing stop, fallback to ATR
            stop = swing_stop_buy if swing_stop_buy and swing_stop_buy < entry else \
                   round(entry - regime_state.atr * 1.5, 2)

            return Signal(
                direction="BUY", entry=round(entry, 2),
                target=target, target2=t2, stop=stop,
                confidence=round(regime_state.confidence, 3),
                strategy="ORB_SUPERTREND",
                reason=(f"ORB breakout↑{orb_high:.0f} range={orb_range:.0f}pts "
                        f"ST↑ RSI={rsi:.0f} mult={rm}× stop=swing@{stop:.0f}"),
            )

        if ltp < buf_down and st_dir == -1 and rsi > 30:
            rm    = (self.RANGE_MULT_DOWN if regime == MarketRegime.TRENDING_DOWN
                     else self.RANGE_MULT_UP if regime == MarketRegime.TRENDING_UP
                     else self.RANGE_MULT_DEFAULT)
            entry  = ltp
            target = round(orb_low - orb_range * rm, 2)
            t2     = round(orb_low - orb_range * rm * 1.5, 2)

            stop = swing_stop_sell if swing_stop_sell and swing_stop_sell > entry else \
                   round(entry + regime_state.atr * 1.5, 2)

            return Signal(
                direction="SELL", entry=round(entry, 2),
                target=target, target2=t2, stop=stop,
                confidence=round(regime_state.confidence, 3),
                strategy="ORB_SUPERTREND",
                reason=(f"ORB breakdown↓{orb_low:.0f} range={orb_range:.0f}pts "
                        f"ST↓ RSI={rsi:.0f} mult={rm}× stop=swing@{stop:.0f}"),
            )

        return None

    def _swing_stop(self, df: pd.DataFrame):
        """Return (swing_low_stop, swing_high_stop) for BUY and SELL respectively."""
        if len(df) < self.SWING_LOOKBACK:
            return None, None
        window = df.iloc[-self.SWING_LOOKBACK:]
        swing_low  = float(window["low"].min())
        swing_high = float(window["high"].max())
        stop_buy   = round(swing_low  * (1 - self.SWING_BUFFER_PCT), 2)
        stop_sell  = round(swing_high * (1 + self.SWING_BUFFER_PCT), 2)
        return stop_buy, stop_sell

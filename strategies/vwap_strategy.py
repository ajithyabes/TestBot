"""
strategies/vwap_strategy.py — VWAP + Stochastic v8

v8 CHANGES:
  P2. STRUCTURE-BASED STOPS
      Stop at swing high/low (last 8 bars) instead of ATR multiple.

  P4. ATR BAND GUARD
      No entry when regime_state.atr_in_band is False.

  P5. INSTRUMENT-AWARE CUTOFF
      OPTIONS: no entry after 13:00.
      STOCK/FUTURES: no entry after 14:00.

All v7 fixes retained (falling VWAP BUY block, cost-adjusted min target,
ATR_TP_MULT=3.0, RANGING-aware ATR_BAND_MULT=0.75).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import pandas_ta as ta

from .regime_engine import Regime, RegimeState

TRANSACTION_COST_PER_LOT = 83.0
LOT_SIZE = 50


@dataclass
class Signal:
    direction:  str
    entry:      float
    target:     float
    stop:       float
    confidence: float
    strategy:   str
    reason:     str


class VwapStrategy:
    ATR_TP_MULT           = 3.0
    ATR_BAND_MULT         = 1.0
    ATR_BAND_MULT_RANGING = 0.75   # v7 P3: tighter on ranging days
    SWING_LOOKBACK        = 8
    SWING_BUFFER          = 0.001
    MIN_REWARD_X          = 3

    def generate_signal(
        self,
        candles: dict,
        regime_state: RegimeState,
        instrument_type: str = "OPTIONS",
    ) -> Optional[Signal]:

        df = candles.get("5m") or candles.get("5min")
        if df is None or len(df) < 25:
            return None

        # v8 P4: ATR band guard
        if not regime_state.atr_in_band:
            return None

        bar_time = df.index[-1]
        hour = bar_time.hour
        if instrument_type == "OPTIONS":
            if hour >= 13:
                return None
        else:
            if hour >= 14:
                return None

        try:
            vol  = df["volume"]
            vwap = ta.vwap(df["high"], df["low"], df["close"], vol)
            if vwap is None or vwap.dropna().empty:
                return None

            stoch = ta.stoch(df["high"], df["low"], df["close"])
            if stoch is None or stoch.empty:
                return None
            stk_col = [c for c in stoch.columns if "STOCHk" in c]
            std_col = [c for c in stoch.columns if "STOCHd" in c]
            if not stk_col or not std_col:
                return None

            atr      = float(ta.atr(df["high"], df["low"], df["close"], length=14).iloc[-1])
            ltp      = float(df["close"].iloc[-1])
            vwap_val = float(vwap.dropna().iloc[-1])
            stk      = float(stoch[stk_col[0]].iloc[-1])
            std_v    = float(stoch[std_col[0]].iloc[-1])

            regime  = regime_state.regime
            bm      = (self.ATR_BAND_MULT_RANGING if regime == Regime.RANGING
                       else self.ATR_BAND_MULT)

            below_band = ltp < vwap_val - atr * bm
            above_band = ltp > vwap_val + atr * bm
            min_move   = self.MIN_REWARD_X * TRANSACTION_COST_PER_LOT / LOT_SIZE

            swing_low, swing_high = self._swing_stops(df)

        except Exception:
            return None

        vwap_falling = regime_state.vwap_falling

        if (below_band and stk < 30 and stk > std_v and
                regime != Regime.TRENDING_DOWN and not vwap_falling):
            entry  = ltp
            target = round(entry + atr * self.ATR_TP_MULT, 2)
            if (target - entry) < min_move:
                return None
            stop = (swing_low if swing_low and swing_low < entry
                    else round(entry - atr * 1.2, 2))
            return Signal(
                direction="BUY", entry=round(entry, 2), target=target, stop=stop,
                confidence=round(min(1.0, (30 - stk) / 30 + 0.3), 3),
                strategy="VWAP_STOCH",
                reason=f"VWAP BUY: ltp<VWAP-band STK={stk:.0f} stop=swing@{stop:.0f}",
            )

        if above_band and stk > 70 and stk < std_v and regime != Regime.TRENDING_UP:
            entry  = ltp
            target = round(entry - atr * self.ATR_TP_MULT, 2)
            if (entry - target) < min_move:
                return None
            stop = (swing_high if swing_high and swing_high > entry
                    else round(entry + atr * 1.2, 2))
            return Signal(
                direction="SELL", entry=round(entry, 2), target=target, stop=stop,
                confidence=round(min(1.0, (stk - 70) / 30 + 0.3), 3),
                strategy="VWAP_STOCH",
                reason=f"VWAP SELL: ltp>VWAP+band STK={stk:.0f} stop=swing@{stop:.0f}",
            )

        return None

    def _swing_stops(self, df: pd.DataFrame):
        if len(df) < self.SWING_LOOKBACK:
            return None, None
        w = df.iloc[-self.SWING_LOOKBACK:]
        low  = round(float(w["low"].min())  * (1 - self.SWING_BUFFER), 2)
        high = round(float(w["high"].max()) * (1 + self.SWING_BUFFER), 2)
        return low, high

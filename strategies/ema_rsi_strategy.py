"""
strategies/ema_rsi_strategy.py — EMA-RSI-MACD Strategy v8

v8 CHANGES:
  P2. STRUCTURE-BASED STOPS
      Stop placed at swing low/high (last 8 bars) not ATR multiple.
      Fallback to 1.5× ATR if swing unavailable.

  P4. ATR BAND GUARD
      No entry when regime_state.atr_in_band is False.

  P5. INSTRUMENT-AWARE CUTOFF
      OPTIONS: no entry after 13:00.
      STOCK/FUTURES: no entry after 14:00.

All v7 logic retained (RSI upper 65, candles dict interface, 3.5× ATR target,
MIN_REWARD cost check, MACD confirmation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import pandas_ta as ta

from .regime_engine import RegimeState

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


class EmaRsiStrategy:
    RSI_LOWER      = 35
    RSI_UPPER      = 65   # v7 P4: tightened from 68
    ATR_TP_MULT    = 3.5
    ATR_SL_MULT    = 1.5  # fallback only (v8: prefer swing stop)
    SWING_LOOKBACK = 8
    SWING_BUFFER   = 0.001
    MIN_REWARD_X   = 3    # target must be > 3× transaction cost

    def generate_signal(
        self,
        candles: dict,
        regime_state: RegimeState,
        instrument_type: str = "OPTIONS",
    ) -> Optional[Signal]:

        df = candles.get("5m") or candles.get("5min")
        if df is None or len(df) < 30:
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
            ema9  = ta.ema(df["close"], length=9)
            ema21 = ta.ema(df["close"], length=21)
            ema50 = ta.ema(df["close"], length=min(50, len(df) - 1))
            rsi   = ta.rsi(df["close"], length=14)
            macd_df = ta.macd(df["close"])
            if macd_df is None:
                return None

            macd_col  = [c for c in macd_df.columns if c.startswith("MACD_")][0]
            macds_col = [c for c in macd_df.columns if c.startswith("MACDs_")][0]

            bull_cross  = (float(ema9.iloc[-1]) > float(ema21.iloc[-1]) and
                           float(ema9.iloc[-2]) <= float(ema21.iloc[-2]))
            bear_cross  = (float(ema9.iloc[-1]) < float(ema21.iloc[-1]) and
                           float(ema9.iloc[-2]) >= float(ema21.iloc[-2]))
            macd_up     = float(macd_df[macd_col].iloc[-1]) > float(macd_df[macds_col].iloc[-1])
            rsi_val     = float(rsi.iloc[-1])
            above_trend = float(df["close"].iloc[-1]) > float(ema50.iloc[-1])

            atr    = float(ta.atr(df["high"], df["low"], df["close"], length=14).iloc[-1])
            ltp    = float(df["close"].iloc[-1])

            min_move = self.MIN_REWARD_X * TRANSACTION_COST_PER_LOT / LOT_SIZE
            swing_low, swing_high = self._swing_stops(df)

        except Exception:
            return None

        if bull_cross and macd_up and self.RSI_LOWER < rsi_val < self.RSI_UPPER and above_trend:
            entry  = ltp
            target = round(entry + atr * self.ATR_TP_MULT, 2)
            if (target - entry) < min_move:
                return None
            stop = (swing_low if swing_low and swing_low < entry
                    else round(entry - atr * self.ATR_SL_MULT, 2))
            return Signal(
                direction="BUY", entry=round(entry, 2), target=target, stop=stop,
                confidence=round(min(1.0, (self.RSI_UPPER - rsi_val) / 30), 3),
                strategy="EMA_RSI_MACD",
                reason=f"EMA bull-cross RSI={rsi_val:.0f} MACD↑ stop=swing@{stop:.0f}",
            )

        if bear_cross and not macd_up and rsi_val < 65 and not above_trend:
            entry  = ltp
            target = round(entry - atr * self.ATR_TP_MULT, 2)
            if (entry - target) < min_move:
                return None
            stop = (swing_high if swing_high and swing_high > entry
                    else round(entry + atr * self.ATR_SL_MULT, 2))
            return Signal(
                direction="SELL", entry=round(entry, 2), target=target, stop=stop,
                confidence=round(min(1.0, (rsi_val - self.RSI_LOWER) / 30), 3),
                strategy="EMA_RSI_MACD",
                reason=f"EMA bear-cross RSI={rsi_val:.0f} MACD↓ stop=swing@{stop:.0f}",
            )

        return None

    def _swing_stops(self, df: pd.DataFrame):
        if len(df) < self.SWING_LOOKBACK:
            return None, None
        w = df.iloc[-self.SWING_LOOKBACK:]
        low  = round(float(w["low"].min())  * (1 - self.SWING_BUFFER), 2)
        high = round(float(w["high"].max()) * (1 + self.SWING_BUFFER), 2)
        return low, high

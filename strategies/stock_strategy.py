"""
strategies/stock_strategy.py — Stock-specific Strategy v8 (NEW)

v8 P5: SEPARATE STOCK LOGIC
    Stocks behave fundamentally differently from options:
    - No theta decay → can hold through minor retracements
    - Wider stops acceptable (swing-based, not tight ATR)
    - EOD exit OK (no premium bleed risk)
    - Entry allowed until 14:00 (not 13:00)
    - Position sizing uses shares (not lots)

    This module wraps the core EMA-RSI and VWAP signals but applies
    stock-specific parameters:
      - SWING_LOOKBACK = 12 bars (wider than options 8-10)
      - ATR_TP_MULT    = 4.0 (wider target, stocks trend longer)
      - ATR_SL_MULT    = 2.0 fallback (wider fallback stop)
      - Entry cutoff   = 14:00
      - Volume confirmation required: current bar vol > 1.5× 20-bar avg

    Works for: Reliance, TCS, INFY, HDFCBANK, ICICIBANK, SBIN, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import pandas_ta as ta

from .regime_engine import Regime, RegimeState


@dataclass
class StockSignal:
    direction:  str     # "BUY" | "SELL"
    entry:      float
    target:     float
    stop:       float
    confidence: float
    strategy:   str
    reason:     str
    qty_hint:   int = 1   # suggested share quantity (caller adjusts by capital)


class StockStrategy:
    ENTRY_CUTOFF_HOUR = 14
    SWING_LOOKBACK    = 12
    SWING_BUFFER      = 0.0008
    ATR_TP_MULT       = 4.0
    ATR_SL_FALLBACK   = 2.0
    VOL_CONFIRM_MULT  = 1.5   # current volume must exceed this × 20-bar avg
    RSI_LOWER         = 35
    RSI_UPPER         = 65
    MIN_REWARD_PTS    = 5.0   # minimum reward in points (stock-specific, no lot cost)

    def generate_signal(
        self,
        candles: dict,
        regime_state: RegimeState,
    ) -> Optional[StockSignal]:

        df = candles.get("5m") or candles.get("5min")
        if df is None or len(df) < 30:
            return None

        if regime_state.regime == Regime.VOLATILE:
            return None

        # v8 P4: ATR band guard
        if not regime_state.atr_in_band:
            return None

        bar_time = df.index[-1]
        if bar_time.hour >= self.ENTRY_CUTOFF_HOUR:
            return None

        try:
            close  = df["close"]
            high   = df["high"]
            low    = df["low"]
            volume = df["volume"]

            ema9   = ta.ema(close, length=9)
            ema21  = ta.ema(close, length=21)
            ema50  = ta.ema(close, length=min(50, len(close)-1))
            rsi    = ta.rsi(close, length=14)
            macd_df = ta.macd(close)
            atr_s  = ta.atr(high, low, close, length=14)

            if macd_df is None or atr_s is None:
                return None

            macd_col  = [c for c in macd_df.columns if c.startswith("MACD_")][0]
            macds_col = [c for c in macd_df.columns if c.startswith("MACDs_")][0]

            atr   = float(atr_s.iloc[-1])
            ltp   = float(close.iloc[-1])
            rsi_v = float(rsi.iloc[-1])
            e9    = float(ema9.iloc[-1])
            e21   = float(ema21.iloc[-1])
            e50   = float(ema50.iloc[-1])
            e9_prev  = float(ema9.iloc[-2])
            e21_prev = float(ema21.iloc[-2])
            macd_up  = (float(macd_df[macd_col].iloc[-1]) >
                        float(macd_df[macds_col].iloc[-1]))

            # Volume confirmation (stocks only)
            vol_avg = float(volume.iloc[-20:].mean()) if len(volume) >= 20 else float(volume.mean())
            vol_ok  = float(volume.iloc[-1]) > vol_avg * self.VOL_CONFIRM_MULT

            above_trend = ltp > e50
            swing_low, swing_high = self._swing_stops(df)

        except Exception:
            return None

        # BUY signal
        bull_cross = e9 > e21 and e9_prev <= e21_prev
        if (bull_cross and macd_up and self.RSI_LOWER < rsi_v < self.RSI_UPPER
                and above_trend and vol_ok):
            target = round(ltp + atr * self.ATR_TP_MULT, 2)
            if (target - ltp) < self.MIN_REWARD_PTS:
                return None
            stop = (swing_low if swing_low and swing_low < ltp
                    else round(ltp - atr * self.ATR_SL_FALLBACK, 2))
            return StockSignal(
                direction="BUY", entry=round(ltp, 2), target=target, stop=stop,
                confidence=round(min(1.0, 0.55 + (self.RSI_UPPER - rsi_v) / 60), 3),
                strategy="STOCK_EMA_RSI",
                reason=f"EMA bull-cross RSI={rsi_v:.0f} vol={volume.iloc[-1]/vol_avg:.1f}×avg stop=swing@{stop:.0f}",
            )

        # SELL signal
        bear_cross = e9 < e21 and e9_prev >= e21_prev
        if (bear_cross and not macd_up and rsi_v < 65
                and not above_trend and vol_ok):
            target = round(ltp - atr * self.ATR_TP_MULT, 2)
            if (ltp - target) < self.MIN_REWARD_PTS:
                return None
            stop = (swing_high if swing_high and swing_high > ltp
                    else round(ltp + atr * self.ATR_SL_FALLBACK, 2))
            return StockSignal(
                direction="SELL", entry=round(ltp, 2), target=target, stop=stop,
                confidence=round(min(1.0, 0.55 + (rsi_v - self.RSI_LOWER) / 60), 3),
                strategy="STOCK_EMA_RSI",
                reason=f"EMA bear-cross RSI={rsi_v:.0f} vol={volume.iloc[-1]/vol_avg:.1f}×avg stop=swing@{stop:.0f}",
            )

        # VWAP mean-reversion for ranging stocks
        if regime_state.regime == Regime.RANGING:
            return self._vwap_signal(df, atr, ltp, swing_low, swing_high)

        return None

    def _vwap_signal(self, df, atr, ltp, swing_low, swing_high) -> Optional[StockSignal]:
        try:
            vwap = ta.vwap(df["high"], df["low"], df["close"], df["volume"])
            if vwap is None or vwap.dropna().empty:
                return None
            vwap_val = float(vwap.dropna().iloc[-1])
            stoch    = ta.stoch(df["high"], df["low"], df["close"])
            if stoch is None:
                return None
            stk_col = [c for c in stoch.columns if "STOCHk" in c]
            std_col = [c for c in stoch.columns if "STOCHd" in c]
            if not stk_col or not std_col:
                return None
            stk   = float(stoch[stk_col[0]].iloc[-1])
            std_v = float(stoch[std_col[0]].iloc[-1])

            if ltp < vwap_val - atr and stk < 30 and stk > std_v:
                target = round(ltp + atr * 3.0, 2)
                stop   = swing_low if swing_low and swing_low < ltp else round(ltp - atr * 1.8, 2)
                return StockSignal(
                    direction="BUY", entry=round(ltp, 2), target=target, stop=stop,
                    confidence=0.58, strategy="STOCK_VWAP",
                    reason=f"VWAP bounce STK={stk:.0f} stop=swing@{stop:.0f}",
                )
            if ltp > vwap_val + atr and stk > 70 and stk < std_v:
                target = round(ltp - atr * 3.0, 2)
                stop   = swing_high if swing_high and swing_high > ltp else round(ltp + atr * 1.8, 2)
                return StockSignal(
                    direction="SELL", entry=round(ltp, 2), target=target, stop=stop,
                    confidence=0.58, strategy="STOCK_VWAP",
                    reason=f"VWAP rejection STK={stk:.0f} stop=swing@{stop:.0f}",
                )
        except Exception:
            pass
        return None

    def _swing_stops(self, df: pd.DataFrame):
        if len(df) < self.SWING_LOOKBACK:
            return None, None
        w    = df.iloc[-self.SWING_LOOKBACK:]
        low  = round(float(w["low"].min())  * (1 - self.SWING_BUFFER), 2)
        high = round(float(w["high"].max()) * (1 + self.SWING_BUFFER), 2)
        return low, high

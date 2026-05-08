"""
strategies/base_strategy.py — Improved abstract base for all strategies.

v5 FIX: ADX trend threshold in detect_regime() lowered 25 → 20 to match
the regime engine. Previously base_strategy.detect_regime() used ADX>25
while RegimeEngine used ADX>20 — caused inconsistency where the
strategy's own regime check disagreed with the engine's routing decision.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta


class Signal(Enum):
    BUY  = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class MarketRegime(Enum):
    TRENDING_UP   = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING       = "RANGING"
    VOLATILE      = "VOLATILE"


@dataclass
class TradeSignal:
    """Returned by a strategy when it has conviction."""
    signal:      Signal
    symbol:      str
    ltp:         float
    stop_loss:   float
    target:      float
    strategy:    str
    timeframe:   str
    reason:      str
    confidence:  float = 0.0
    regime:      str   = ""
    atr:         float = 0.0
    target2:     float = 0.0


@dataclass
class ConfidenceFactors:
    """Breakdown of what contributed to signal confidence."""
    trend_alignment:   float = 0.0
    indicator_agree:   float = 0.0
    volume_confirm:    float = 0.0
    rsi_position:      float = 0.0
    regime_fit:        float = 0.0

    @property
    def total(self) -> float:
        weights = [0.30, 0.25, 0.20, 0.15, 0.10]
        vals    = [self.trend_alignment, self.indicator_agree,
                   self.volume_confirm, self.rsi_position, self.regime_fit]
        return round(sum(w * v for w, v in zip(weights, vals)), 3)


class BaseStrategy(ABC):
    name: str = "unnamed"

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        ltp: float,
        candles: Dict[str, pd.DataFrame]
    ) -> Optional[TradeSignal]:
        ...

    @staticmethod
    def _enough_bars(df: pd.DataFrame, minimum: int) -> bool:
        return df is not None and len(df) >= minimum

    @staticmethod
    def detect_regime(df: pd.DataFrame) -> MarketRegime:
        """
        Classify market regime using ADX + ATR.
        v5 FIX: ADX threshold lowered 25 → 20 to match RegimeEngine.
        ADX > 20  → trending
        ADX < 18  → ranging
        ATR > 2x avg ATR → volatile
        """
        if df is None or len(df) < 20:
            return MarketRegime.RANGING

        try:
            adx_df  = ta.adx(df["high"], df["low"], df["close"], length=14)
            adx_col = [c for c in adx_df.columns if c.startswith("ADX_")]
            adx     = adx_df[adx_col[0]].iloc[-1] if adx_col else 20

            atr     = ta.atr(df["high"], df["low"], df["close"], length=14)
            atr_now = atr.iloc[-1]
            atr_avg = atr.iloc[-20:].mean()

            if atr_now > atr_avg * 2.0:
                return MarketRegime.VOLATILE

            # v5 FIX: was 25, now 20 — matches RegimeEngine.ADX_TREND_MIN
            if adx > 20:
                n = len(df)
                ema_len = 50 if n >= 55 else min(20, n - 1)
                ema50 = ta.ema(df["close"], length=ema_len).iloc[-1]
                if df["close"].iloc[-1] > ema50:
                    return MarketRegime.TRENDING_UP
                return MarketRegime.TRENDING_DOWN

            return MarketRegime.RANGING
        except Exception:
            return MarketRegime.RANGING

    @staticmethod
    def atr_stop(
        df: pd.DataFrame,
        direction: str,
        ltp: float,
        atr_mult: float = 1.5,
        period: int = 14
    ) -> tuple:
        try:
            atr_series = ta.atr(df["high"], df["low"], df["close"], length=period)
            atr = float(atr_series.iloc[-1])
        except Exception:
            atr = ltp * 0.005

        if direction == "BUY":
            sl     = round(ltp - atr * atr_mult, 2)
            target = round(ltp + atr * atr_mult * 2, 2)
        else:
            sl     = round(ltp + atr * atr_mult, 2)
            target = round(ltp - atr * atr_mult * 2, 2)

        return sl, target, atr

    @staticmethod
    def volume_above_avg(df: pd.DataFrame, lookback: int = 20) -> bool:
        if "volume" not in df.columns or len(df) < lookback:
            return True
        avg_vol = df["volume"].iloc[-lookback:].mean()
        cur_vol = df["volume"].iloc[-1]
        return cur_vol > avg_vol * 1.2

    @staticmethod
    def htf_trend(df_15: Optional[pd.DataFrame]) -> Optional[str]:
        if df_15 is None or len(df_15) < 55:
            return None
        ema50 = ta.ema(df_15["close"], length=50)
        price = df_15["close"].iloc[-1]
        if price > ema50.iloc[-1]:
            return "BUY"
        return "SELL"

    @staticmethod
    def supertrend_signal(df: pd.DataFrame) -> Optional[str]:
        try:
            st = ta.supertrend(df["high"], df["low"], df["close"],
                               length=10, multiplier=3.0)
            direction_col = [c for c in st.columns if "SUPERTd" in c]
            if not direction_col:
                return None
            d = st[direction_col[0]].iloc[-1]
            return "BUY" if d == 1 else "SELL"
        except Exception:
            return None

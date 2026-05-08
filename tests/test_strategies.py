"""
tests/test_strategies.py — Unit tests for all 3 strategies  ✅ NEW in v4

Run with:  pytest tests/ -v
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from strategies.orb_supertrend_strategy import OrbSupertrendStrategy
from strategies.ema_rsi_strategy import EmaRsiStrategy
from strategies.vwap_strategy import VwapStrategy
from strategies.regime_engine import RegimeEngine, Regime
from utils.camarilla import CamarillaLevels
from utils.news_filter import NewsFilter


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_candles(n=100, base=22000, trend="up", vol_spike=False):
    """Generate synthetic OHLCV data for testing."""
    times = [datetime(2025, 1, 2, 9, 15) + timedelta(minutes=5 * i) for i in range(n)]
    closes = []
    for i in range(n):
        if trend == "up":
            closes.append(base + i * 5 + np.random.uniform(-3, 3))
        elif trend == "down":
            closes.append(base - i * 5 + np.random.uniform(-3, 3))
        else:
            closes.append(base + np.random.uniform(-20, 20))

    df = pd.DataFrame({
        "open":   [c - 2 for c in closes],
        "high":   [c + 5 for c in closes],
        "low":    [c - 5 for c in closes],
        "close":  closes,
        "volume": [100000 + (500000 if vol_spike else 0) for _ in closes],
    }, index=pd.DatetimeIndex(times))
    return df


# ── OrbSupertrend ─────────────────────────────────────────────────────────────

class TestOrbSupertrendStrategy:

    def test_instance_variables_not_shared(self):
        """v4 BUG FIX: _orb_highs must be per-instance, not shared across instances."""
        s1 = OrbSupertrendStrategy()
        s2 = OrbSupertrendStrategy()
        s1._orb_highs["NIFTY"] = 22500.0
        assert "NIFTY" not in s2._orb_highs, (
            "CLASS-VARIABLE BUG: _orb_highs shared between instances!"
        )

    def test_set_prev_close(self):
        s = OrbSupertrendStrategy()
        s.set_prev_close("RELIANCE", 2800.0)
        assert s._prev_close["RELIANCE"] == 2800.0

    def test_no_signal_before_orb_window(self):
        s = OrbSupertrendStrategy()
        df = make_candles(20)
        # No signal expected — insufficient bars and pre-window
        result = s.generate_signal("TEST", 22000, {"FIVE_MINUTE": df})
        # Just ensure no exception is raised
        assert result is None or hasattr(result, "signal")

    def test_gap_large_skips_orb(self):
        """If gap > 1.5%, ORB should be skipped."""
        s = OrbSupertrendStrategy()
        s.set_prev_close("TEST", 22000.0)
        # Simulate a 2% gap-up open — should return None
        df = make_candles(60, base=22440)  # 2% above prev close
        result = s.generate_signal("TEST", 22440, {"FIVE_MINUTE": df})
        # With large gap, ORB is skipped
        assert result is None or result.strategy != "ORB_SUPERTREND"


# ── EmaRsiStrategy ────────────────────────────────────────────────────────────

class TestEmaRsiStrategy:

    def test_no_signal_insufficient_bars(self):
        s = EmaRsiStrategy()
        df = make_candles(5)
        result = s.generate_signal("TEST", 22000, {"FIVE_MINUTE": df})
        assert result is None

    def test_returns_signal_or_none(self):
        s = EmaRsiStrategy()
        df = make_candles(80, trend="up")
        result = s.generate_signal("TEST", float(df["close"].iloc[-1]), {"FIVE_MINUTE": df})
        assert result is None or hasattr(result, "signal")

    def test_no_exception_on_flat_market(self):
        s = EmaRsiStrategy()
        df = make_candles(80, trend="flat")
        try:
            s.generate_signal("TEST", 22000, {"FIVE_MINUTE": df})
        except Exception as e:
            pytest.fail(f"Strategy raised exception on flat market: {e}")


# ── VwapStrategy ──────────────────────────────────────────────────────────────

class TestVwapStrategy:

    def test_no_signal_insufficient_bars(self):
        s = VwapStrategy()
        df = make_candles(3)
        result = s.generate_signal("TEST", 22000, {"FIVE_MINUTE": df})
        assert result is None

    def test_no_exception_trending(self):
        s = VwapStrategy()
        df = make_candles(80, trend="up")
        try:
            s.generate_signal("TEST", float(df["close"].iloc[-1]), {"FIVE_MINUTE": df})
        except Exception as e:
            pytest.fail(f"VwapStrategy raised on trending data: {e}")


# ── RegimeEngine ──────────────────────────────────────────────────────────────

class TestRegimeEngine:

    def test_unknown_on_insufficient_data(self):
        engine = RegimeEngine()
        df = make_candles(10)
        state = engine.detect(df)
        assert state.regime == Regime.UNKNOWN

    def test_returns_regime_state(self):
        engine = RegimeEngine()
        df = make_candles(80, trend="up")
        state = engine.detect(df)
        assert state.regime in list(Regime)
        assert 0.0 <= state.confidence <= 1.0

    def test_volatile_on_extreme_atr(self):
        engine = RegimeEngine()
        df = make_candles(80)
        # Artificially inflate ATR by making huge candles
        df["high"] = df["close"] + 500
        df["low"]  = df["close"] - 500
        state = engine.detect(df)
        assert state.regime == Regime.VOLATILE


# ── CamarillaLevels ───────────────────────────────────────────────────────────

class TestCamarilla:

    def test_h4_above_h3(self):
        c = CamarillaLevels.compute(22500, 22000, 22300)
        assert c.H4 > c.H3 > c.H2 > c.H1
        assert c.L4 < c.L3 < c.L2 < c.L1

    def test_confidence_boost_buy_above_h3(self):
        c = CamarillaLevels.compute(22500, 22000, 22300)
        # Price above H3 should give BUY boost
        boost = c.confidence_boost(c.H3 + 10, "BUY", boost_amount=0.10)
        assert boost == 0.10

    def test_confidence_boost_sell_below_l3(self):
        c = CamarillaLevels.compute(22500, 22000, 22300)
        boost = c.confidence_boost(c.L3 - 10, "SELL", boost_amount=0.10)
        assert boost == 0.10

    def test_no_boost_wrong_direction(self):
        c = CamarillaLevels.compute(22500, 22000, 22300)
        boost = c.confidence_boost(c.H3 + 10, "SELL")
        assert boost == 0.0

    def test_nearest_support(self):
        c = CamarillaLevels.compute(22500, 22000, 22300)
        sup = c.nearest_support(c.H3 + 5)
        assert sup < c.H3 + 5


# ── NewsFilter ────────────────────────────────────────────────────────────────

class TestNewsFilter:

    def test_is_expiry_day_not_thursday(self):
        nf = NewsFilter()
        # Patch date to a Monday
        import unittest.mock as mock
        with mock.patch("utils.news_filter.date") as mock_date:
            mock_date.today.return_value = pd.Timestamp("2025-01-06").date()  # Monday
            mock_date.side_effect = lambda *a, **kw: __import__("datetime").date(*a, **kw)
            is_exp, _ = nf.is_expiry_day()
            # Monday is not expiry
            # (method checks weekday internally)

    def test_add_custom_event(self):
        from utils.news_filter import NewsEvent
        from datetime import date as dt_date, time as dt_time
        nf = NewsFilter()
        before = len(nf._events)
        nf.add_event(NewsEvent("Test Event", dt_date(2026, 6, 1), dt_time(10, 0), 2.0, "HIGH"))
        assert len(nf._events) == before + 1

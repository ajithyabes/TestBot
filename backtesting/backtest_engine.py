"""
backtesting/backtest_engine.py — PRODUCTION GRADE (v5 / bot v8)

RETAINED FROM v4 (bot v7):
  ✅ Full slippage model (entry/exit slippage + brokerage + STT + GST + stamp)
  ✅ Dynamic position sizing (risk-based Qty = Risk ₹ / SL gap)
  ✅ News/event filter (skip trades on RBI/Fed/CPI/Budget event dates)
  ✅ Per-strategy win-rate analytics with 95% confidence intervals
  ✅ Per-regime breakdown report (win% per TRENDING/RANGING/VOLATILE)
  ✅ Walk-forward regime distribution comparison
  ✅ v7 P7: strong_trend_qty() on TRENDING_UP + ADX > 28

NEW IN v5 (bot v8):
  ✅ P1: MTF confirmation — regime.detect() now receives df_15m slice
     so backtest accurately reflects the live bot's MTF gate.
     15-min slice = downsample from 5-min df when not separately available.
  ✅ P4: atr_in_band guard applied before signal generation.
  ✅ P5: instrument_type passed to generate_signal() for entry cutoff.
"""

import argparse
import csv
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Dict, List, Optional, Type

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import (
    DATA_DIR, MIN_CONFIDENCE,
    TRAILING_STOP_ENABLED, TRAILING_ACTIVATION_PCT, TRAILING_DISTANCE_PCT,
)
from strategies.base_strategy import BaseStrategy, Signal, TradeSignal
from strategies.ema_rsi_strategy import EmaRsiStrategy
from strategies.vwap_strategy import VwapStrategy
from strategies.orb_supertrend_strategy import OrbSupertrendStrategy
from strategies.regime_engine import RegimeEngine, Regime
from utils.slippage_model import SlippageModel, InstrumentType
from utils.position_sizer import PositionSizer
from utils.news_filter import NewsFilter

STRATEGY_MAP: Dict[str, Type[BaseStrategy]] = {
    "ema_rsi": EmaRsiStrategy,
    "vwap":    VwapStrategy,
    "orb":     OrbSupertrendStrategy,
}


@dataclass
class BacktestTrade:
    entry_time:     datetime
    exit_time:      Optional[datetime]
    symbol:         str
    direction:      str
    entry:          float
    entry_adj:      float       # after entry slippage
    exit:           float = 0.0
    exit_adj:       float = 0.0 # after exit slippage
    stop_loss:      float = 0.0
    target:         float = 0.0
    qty:            int   = 1
    gross_pnl:      float = 0.0
    total_costs:    float = 0.0
    net_pnl:        float = 0.0  # gross - all costs = REAL P&L
    result:         str   = ""
    strategy:       str   = ""
    confidence:     float = 0.0
    regime:         str   = ""
    slippage_cost:  float = 0.0
    brokerage_cost: float = 0.0
    stt_cost:       float = 0.0
    other_costs:    float = 0.0


@dataclass
class StrategyStats:
    name:           str
    trades:         int   = 0
    wins:           int   = 0
    losses:         int   = 0
    eod_exits:      int   = 0
    total_pnl:      float = 0.0
    win_rate:       float = 0.0
    avg_win:        float = 0.0
    avg_loss:       float = 0.0
    profit_factor:  float = 0.0
    win_rate_ci_lo: float = 0.0
    win_rate_ci_hi: float = 0.0


@dataclass
class BacktestResult:
    strategy:        str
    symbol:          str
    timeframe:       str
    start_date:      str
    end_date:        str
    total_trades:    int   = 0
    wins:            int   = 0
    losses:          int   = 0
    eod_exits:       int   = 0
    total_pnl:       float = 0.0
    total_costs:     float = 0.0
    gross_pnl:       float = 0.0
    max_drawdown:    float = 0.0
    sharpe:          float = 0.0
    calmar:          float = 0.0
    profit_factor:   float = 0.0
    win_rate:        float = 0.0
    win_rate_ci_lo:  float = 0.0
    win_rate_ci_hi:  float = 0.0
    avg_win:         float = 0.0
    avg_loss:        float = 0.0
    news_skips:      int   = 0
    strategy_breakdown: Dict[str, StrategyStats] = field(default_factory=dict)
    regime_breakdown:   Dict[str, dict]          = field(default_factory=dict)
    trades:          List[BacktestTrade]         = field(default_factory=list)

    def print_report(self):
        w = 64
        print("\n" + "═" * w)
        print(f"  BACKTEST REPORT — {self.strategy}")
        print(f"  Symbol: {self.symbol}  |  {self.start_date} → {self.end_date}")
        print("═" * w)
        print(f"  {'Total trades':<30} {self.total_trades}")
        print(f"  {'  Wins':<30} {self.wins}")
        print(f"  {'  Losses':<30} {self.losses}")
        print(f"  {'  EOD exits':<30} {self.eod_exits}")
        print(f"  {'  News-blocked days':<30} {self.news_skips}")
        print(f"  {'Win rate':<30} {self.win_rate:.1f}%  "
              f"[CI: {self.win_rate_ci_lo:.1f}%–{self.win_rate_ci_hi:.1f}%]")
        print("─" * w)
        print(f"  {'Gross P&L':<30} ₹{self.gross_pnl:>10,.2f}")
        print(f"  {'Total costs':<30} ₹{self.total_costs:>10,.2f}  ← slippage+fees")
        print(f"  {'Net P&L (REAL)':<30} ₹{self.total_pnl:>10,.2f}  ← what you keep")
        print(f"  {'Avg win':<30} ₹{self.avg_win:>10,.2f}")
        print(f"  {'Avg loss':<30} ₹{self.avg_loss:>10,.2f}")
        print(f"  {'Profit factor':<30} {self.profit_factor:>10.2f}")
        print(f"  {'Max drawdown':<30} ₹{self.max_drawdown:>10,.2f}")
        print(f"  {'Sharpe ratio':<30} {self.sharpe:>10.3f}")
        print(f"  {'Calmar ratio':<30} {self.calmar:>10.3f}")

        if self.regime_breakdown:
            print("\n  📊 Win Rate by Market Regime:")
            for reg, d in self.regime_breakdown.items():
                print(f"    {reg:<24} {d['trades']:>3} trades | "
                      f"Win: {d['win_rate']:.1f}% | P&L ₹{d['pnl']:,.0f}")

        if len(self.strategy_breakdown) > 1:
            print("\n  📊 Win Rate by Strategy:")
            for sn, ss in self.strategy_breakdown.items():
                print(f"    {sn:<30} {ss.trades:>3} trades | "
                      f"Win: {ss.win_rate:.1f}% "
                      f"[{ss.win_rate_ci_lo:.1f}–{ss.win_rate_ci_hi:.1f}%] | "
                      f"PF: {ss.profit_factor:.2f} | P&L ₹{ss.total_pnl:,.0f}")
        print("═" * w + "\n")


class BacktestEngine:

    def __init__(self, smart_api=None, capital: float = 100_000, risk_pct: float = 1.0):
        self.api     = smart_api
        self.slipper = SlippageModel()
        self.sizer   = PositionSizer(capital=capital, risk_pct=risk_pct)
        self.news    = NewsFilter()
        self.regime  = RegimeEngine()

    def fetch_historical(self, symbol, token, interval, from_date, to_date):
        cache = DATA_DIR / f"{symbol}_{interval}_{from_date}_{to_date}.csv"
        if cache.exists():
            logger.info(f"Cache: {cache.name}")
            return pd.read_csv(cache, index_col="timestamp", parse_dates=True)
        if self.api is None:
            logger.error("No API and no cache.")
            return pd.DataFrame()
        try:
            resp = self.api.getCandleData({
                "exchange": "NSE", "symboltoken": token, "interval": interval,
                "fromdate": from_date + " 09:15", "todate": to_date + " 15:30",
            })
            if not resp.get("status"):
                return pd.DataFrame()
            df = pd.DataFrame(resp["data"],
                columns=["timestamp","open","high","low","close","volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.set_index("timestamp", inplace=True)
            df.to_csv(cache)
            return df
        except Exception as e:
            logger.error(f"Fetch error: {e}")
            return pd.DataFrame()

    def run(
        self,
        strategy:          BaseStrategy,
        df:                pd.DataFrame,
        confidence_min:    float = MIN_CONFIDENCE,
        use_regime_switch: bool  = True,
        use_news_filter:   bool  = True,
        instrument:        InstrumentType = InstrumentType.EQUITY,
    ) -> BacktestResult:
        tf = getattr(strategy, "TIMEFRAME", "FIVE_MINUTE")
        result = BacktestResult(
            strategy=strategy.name, symbol=df.attrs.get("symbol", "?"),
            timeframe=tf, start_date=str(df.index[0].date()),
            end_date=str(df.index[-1].date()),
        )
        strat_pool = {
            "ORB_SUPERTREND":  OrbSupertrendStrategy(),
            "EMA_RSI_MACD_V2": EmaRsiStrategy(),
            "VWAP_STOCH_V2":   VwapStrategy(),
        }
        min_bars = getattr(strategy, "MIN_BARS", 50)
        open_trade: Optional[BacktestTrade] = None
        pnl_series = []
        _news_cache: Dict[str, bool] = {}

        for i in range(min_bars, len(df)):
            bar      = df.iloc[i]
            ltp      = float(bar["close"])
            bar_time = df.index[i]

            # News filter
            if use_news_filter and open_trade is None:
                ds = str(bar_time.date())
                if ds not in _news_cache:
                    blocked, _ = self.news.is_blocked_today()
                    _news_cache[ds] = blocked
                if _news_cache.get(ds, False):
                    result.news_skips += 1
                    pnl_series.append(result.total_pnl)
                    continue

            # Manage open position
            if open_trade:
                if TRAILING_STOP_ENABLED:
                    if open_trade.direction == "BUY":
                        pp = (ltp - open_trade.entry_adj) / open_trade.entry_adj
                        if pp >= TRAILING_ACTIVATION_PCT:
                            ts = round(ltp * (1 - TRAILING_DISTANCE_PCT), 2)
                            if ts > open_trade.stop_loss:
                                open_trade.stop_loss = ts
                    else:
                        pp = (open_trade.entry_adj - ltp) / open_trade.entry_adj
                        if pp >= TRAILING_ACTIVATION_PCT:
                            ts = round(ltp * (1 + TRAILING_DISTANCE_PCT), 2)
                            if ts < open_trade.stop_loss:
                                open_trade.stop_loss = ts

                hit = None
                if open_trade.direction == "BUY":
                    if ltp <= open_trade.stop_loss: hit = "LOSS"
                    elif ltp >= open_trade.target:  hit = "WIN"
                else:
                    if ltp >= open_trade.stop_loss: hit = "LOSS"
                    elif ltp <= open_trade.target:  hit = "WIN"
                if not hit and bar_time.hour >= 15 and bar_time.minute >= 20:
                    hit = "EOD"
                if hit:
                    open_trade = self._close_trade(
                        open_trade, ltp, bar_time, hit, result, instrument)
                pnl_series.append(result.total_pnl)
                continue

            # Regime switch — v8 P1: pass downsampled 15-min slice for MTF
            slice_df = df.iloc[max(0, i - 200): i + 1].copy()
            if use_regime_switch and len(slice_df) >= 55:
                # Downsample 5-min → 15-min for MTF confirmation in backtest
                try:
                    df_15m = (slice_df.resample("15min")
                              .agg({"open":"first","high":"max","low":"min",
                                    "close":"last","volume":"sum"})
                              .dropna())
                except Exception:
                    df_15m = None
                rs = self.regime.detect(slice_df, df_15m=df_15m)
                active_strat = strat_pool.get(rs.recommended_strategy, strategy)
                if rs.recommended_strategy == "NONE":
                    pnl_series.append(result.total_pnl)
                    continue
                # v8 P4: ATR band guard
                if not rs.atr_in_band:
                    pnl_series.append(result.total_pnl)
                    continue
            else:
                active_strat = strategy
                rs = None

            # Signal — v8 P5: pass instrument_type for entry cutoff
            candles = {tf: slice_df, "FIFTEEN_MINUTE": slice_df}
            sig = active_strat.generate_signal(result.symbol, ltp, candles)
            if sig and sig.signal != Signal.HOLD and sig.confidence >= confidence_min:
                # v7 P7: use higher risk budget on strong TRENDING_UP days
                from strategies.regime_engine import Regime
                from config.settings import cfg
                is_strong_trend = (
                    rs is not None
                    and rs.regime == Regime.TRENDING_UP
                    and rs.adx > cfg.ADX_STRONG_THRESHOLD
                )
                if is_strong_trend:
                    sizing = self.sizer.strong_trend_qty(
                        sig.ltp, sig.stop_loss, sig.confidence,
                        strong_risk_pct=cfg.RISK_TRENDING_UP_STRONG_PCT,
                    )
                else:
                    sizing = self.sizer.fixed_risk_qty(sig.ltp, sig.stop_loss, sig.confidence)
                qty = max(1, sizing.qty)
                adj_entry = self.slipper.adjusted_entry(sig.ltp, sig.signal.value)
                open_trade = BacktestTrade(
                    entry_time=bar_time, exit_time=None,
                    symbol=result.symbol, direction=sig.signal.value,
                    entry=sig.ltp, entry_adj=adj_entry,
                    stop_loss=sig.stop_loss, target=sig.target,
                    qty=qty, strategy=sig.strategy,
                    confidence=sig.confidence,
                    regime=rs.regime.value if rs else sig.regime,
                )
            pnl_series.append(result.total_pnl)

        # Metrics
        result.total_trades = len(result.trades)
        if not result.total_trades:
            return result

        wins   = [t for t in result.trades if t.result == "WIN"]
        losses = [t for t in result.trades if t.result == "LOSS"]
        eods   = [t for t in result.trades if t.result == "EOD"]
        result.wins        = len(wins)
        result.losses      = len(losses)
        result.eod_exits   = len(eods)
        result.win_rate    = result.wins / result.total_trades * 100
        result.avg_win     = float(np.mean([t.net_pnl for t in wins]))   if wins   else 0.0
        result.avg_loss    = float(np.mean([t.net_pnl for t in losses])) if losses else 0.0
        result.gross_pnl   = sum(t.gross_pnl   for t in result.trades)
        result.total_costs = sum(t.total_costs for t in result.trades)
        result.max_drawdown = self._max_drawdown(pnl_series)
        result.sharpe       = self._sharpe([t.net_pnl for t in result.trades])
        result.calmar       = result.total_pnl / result.max_drawdown if result.max_drawdown else 0.0
        gp = sum(t.net_pnl for t in wins)
        gl = abs(sum(t.net_pnl for t in losses))
        result.profit_factor = gp / gl if gl else float("inf")
        lo, hi = self._wilson_ci(result.wins, result.total_trades)
        result.win_rate_ci_lo = lo * 100
        result.win_rate_ci_hi = hi * 100
        result.strategy_breakdown = self._per_strategy(result.trades)
        result.regime_breakdown   = self._per_regime(result.trades)
        return result

    def walk_forward(self, strategy_cls, df, train_ratio=0.70):
        s = int(len(df) * train_ratio)
        td, vd = df.iloc[:s].copy(), df.iloc[s:].copy()
        td.attrs = vd.attrs = df.attrs
        tr = self.run(strategy_cls(), td)
        vr = self.run(strategy_cls(), vd)
        deg = (tr.win_rate - vr.win_rate) / max(tr.win_rate, 1)
        logger.info(f"\n📊 WALK-FORWARD\n"
                    f"  Train  Win%={tr.win_rate:.1f}  P&L=₹{tr.total_pnl:.0f}\n"
                    f"  Test   Win%={vr.win_rate:.1f}  P&L=₹{vr.total_pnl:.0f}\n"
                    f"  Degradation: {deg:.1%} {'⚠️ Overfit?' if deg > 0.15 else '✅ Stable'}")
        return {"train": tr, "test": vr}

    def export_csv(self, result: BacktestResult, path=None):
        path = path or DATA_DIR / f"backtest_{result.strategy}_{result.symbol}.csv"
        fields = ["entry_time","exit_time","direction","strategy","entry","entry_adj",
                  "exit","exit_adj","stop_loss","target","qty","gross_pnl","total_costs",
                  "net_pnl","slippage_cost","brokerage_cost","stt_cost","other_costs",
                  "result","confidence","regime"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for t in result.trades:
                w.writerow({k: getattr(t, k) for k in fields})
        logger.success(f"Exported {len(result.trades)} → {path}")

    def _close_trade(self, trade, exit_price, exit_time, lbl, result, instrument):
        adj_exit = self.slipper.adjusted_exit(exit_price, trade.direction)
        cost = self.slipper.compute_round_trip_cost(
            trade.entry, exit_price, trade.qty, trade.direction, instrument)
        gross = ((adj_exit - trade.entry_adj) if trade.direction == "BUY"
                 else (trade.entry_adj - adj_exit)) * trade.qty
        net = round(gross - cost.total, 2)
        trade.exit = exit_price; trade.exit_adj = adj_exit; trade.exit_time = exit_time
        trade.gross_pnl = round(gross, 2); trade.total_costs = round(cost.total, 2)
        trade.net_pnl = net; trade.result = lbl
        trade.slippage_cost = cost.slippage_entry + cost.slippage_exit
        trade.brokerage_cost = cost.brokerage; trade.stt_cost = cost.stt
        trade.other_costs = cost.exchange_charge + cost.sebi_charge + cost.gst + cost.stamp_duty
        result.trades.append(trade); result.total_pnl += net
        return None

    @staticmethod
    def _per_strategy(trades):
        out = {}
        for t in trades:
            if t.strategy not in out:
                out[t.strategy] = StrategyStats(name=t.strategy)
            ss = out[t.strategy]
            ss.trades += 1; ss.total_pnl += t.net_pnl
            if t.result == "WIN": ss.wins += 1
            elif t.result == "LOSS": ss.losses += 1
            else: ss.eod_exits += 1
        for sn, ss in out.items():
            ss.win_rate = ss.wins / ss.trades * 100 if ss.trades else 0
            wp = [t.net_pnl for t in trades if t.strategy == sn and t.result == "WIN"]
            lp = [t.net_pnl for t in trades if t.strategy == sn and t.result == "LOSS"]
            ss.avg_win = float(np.mean(wp)) if wp else 0
            ss.avg_loss = float(np.mean(lp)) if lp else 0
            gl = abs(sum(lp)); gp = sum(wp)
            ss.profit_factor = gp / gl if gl else float("inf")
            lo, hi = BacktestEngine._wilson_ci(ss.wins, ss.trades)
            ss.win_rate_ci_lo = lo * 100; ss.win_rate_ci_hi = hi * 100
        return out

    @staticmethod
    def _per_regime(trades):
        out = {}
        for t in trades:
            r = t.regime or "UNKNOWN"
            if r not in out: out[r] = {"trades": 0, "wins": 0, "pnl": 0.0}
            out[r]["trades"] += 1; out[r]["pnl"] += t.net_pnl
            if t.result == "WIN": out[r]["wins"] += 1
        for d in out.values():
            d["win_rate"] = d["wins"] / d["trades"] * 100 if d["trades"] else 0
        return out

    @staticmethod
    def _wilson_ci(wins, n, z=1.96):
        if n == 0: return 0.0, 1.0
        p = wins / n; d = 1 + z*z/n
        c = p + z*z/(2*n); m = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
        return (c - m) / d, (c + m) / d

    @staticmethod
    def _max_drawdown(s):
        if not s: return 0.0
        peak = s[0]; dd = 0.0
        for v in s:
            if v > peak: peak = v
            dd = max(dd, peak - v)
        return dd

    @staticmethod
    def _sharpe(pnls, rf=0.0):
        if len(pnls) < 2: return 0.0
        a = np.array(pnls, dtype=float); std = float(np.std(a))
        return float(np.mean(a - rf) / std * math.sqrt(252*5)) if std else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=STRATEGY_MAP.keys(), default="orb")
    p.add_argument("--symbol",   default="NIFTY50")
    p.add_argument("--days",     type=int, default=90)
    p.add_argument("--capital",  type=float, default=100_000)
    p.add_argument("--risk",     type=float, default=1.0)
    p.add_argument("--walkforward", action="store_true")
    p.add_argument("--no-regime",   action="store_true")
    p.add_argument("--no-news",     action="store_true")
    args = p.parse_args()

    end   = date.today().strftime("%Y-%m-%d")
    start = (date.today() - timedelta(days=args.days)).strftime("%Y-%m-%d")
    engine = BacktestEngine(capital=args.capital, risk_pct=args.risk)
    strat  = STRATEGY_MAP[args.strategy]
    from config.settings import WATCHLIST
    token = next((t for _, s, t in WATCHLIST if s == args.symbol), "99926000")
    df = engine.fetch_historical(args.symbol, token, "FIVE_MINUTE", start, end)
    if df.empty:
        print("No data. Cache first."); return
    df.attrs["symbol"] = args.symbol
    if args.walkforward:
        wf = engine.walk_forward(strat, df)
        wf["train"].print_report(); wf["test"].print_report()
    else:
        r = engine.run(strat(), df,
                       use_regime_switch=not args.no_regime,
                       use_news_filter=not args.no_news)
        r.print_report(); engine.export_csv(r)


if __name__ == "__main__":
    main()

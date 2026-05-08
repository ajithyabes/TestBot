"""
main.py — AngelOne TradingBot PRO v8

v8 CHANGES:
  P1. MTF CONFIRMATION: passes candles["15m"] to RegimeEngine.detect()
  P3. OPTIONS THETA GUARD: separate entry cutoff for options (13:00)
  P5. INSTRUMENT ROUTING: OPTIONS → OptionsFilter + orb/ema/vwap
                           STOCK   → StockStrategy
                           FUTURES → same as STOCK
  P6. CONFIDENCE THRESHOLDS: separate bars for options vs stocks
"""

import sys
import time
import signal
import os
from datetime import datetime, date, timedelta
from typing import Dict, Set, Optional
from collections import defaultdict

import schedule
from loguru import logger

from config.settings import (
    MARKET_OPEN_TIME, MARKET_CLOSE_TIME, PRE_MARKET_TIME,
    LOG_DIR, WATCHLIST, cfg,
)
from utils.angel_auth import AngelAuth
from utils.telegram_alert import send_alert
from utils.news_filter import NewsFilter
from utils.trade_db import TradeDB
from utils.camarilla import CamarillaLevels
from data.live_feed import LiveFeed
from execution.order_manager import OrderManager
from strategies.ema_rsi_strategy import EmaRsiStrategy
from strategies.vwap_strategy import VwapStrategy
from strategies.orb_supertrend_strategy import OrbSupertrendStrategy
from strategies.stock_strategy import StockStrategy
from strategies.options_filter import OptionsFilter
from strategies.regime_engine import RegimeEngine, Regime

log_file = LOG_DIR / f"bot_{datetime.now().strftime('%Y%m%d')}.log"
logger.add(log_file, rotation="1 day", retention="30 days", level="INFO")
logger.add(sys.stderr, level="DEBUG")

NSE_HOLIDAYS: Set[date] = {
    date(2025, 1, 26), date(2025, 2, 26), date(2025, 3, 14),
    date(2025, 4, 14), date(2025, 4, 18), date(2025, 5,  1),
    date(2025, 8, 15), date(2025, 8, 27), date(2025, 10, 2),
    date(2025, 10, 24), date(2025, 11, 5), date(2025, 11, 15),
    date(2025, 12, 25),
    date(2026, 1, 26), date(2026, 2,  1),
    date(2026, 3, 19), date(2026, 4,  3), date(2026, 4, 14),
    date(2026, 5,  1), date(2026, 8, 15), date(2026, 10, 2),
    date(2026, 10, 23), date(2026, 11, 14), date(2026, 12, 25),
}

SIGNAL_COOLDOWN_MIN = 10


def is_trading_day() -> bool:
    today = date.today()
    return today.weekday() < 5 and today not in NSE_HOLIDAYS


class TradingBot:

    def __init__(self):
        self.auth    = AngelAuth()
        self.feed:   Optional[LiveFeed]     = None
        self.orders: Optional[OrderManager] = None
        self._db     = TradeDB()

        self._orb    = OrbSupertrendStrategy()
        self._ema    = EmaRsiStrategy()
        self._vwap   = VwapStrategy()
        self._stock  = StockStrategy()
        self._options_filter = OptionsFilter()

        self._options_strategies = {
            "ORB_SUPERTREND":  self._orb,
            "EMA_RSI_MACD_V2": self._ema,
            "VWAP_STOCH_V2":   self._vwap,
        }

        self._regime_engine      = RegimeEngine()
        self._news_filter        = NewsFilter()
        self._running            = False
        self._paper_trade        = os.getenv("PAPER_TRADE", "true").lower() == "true"
        self._regime_cache:      Dict[str, object]   = {}
        self._regime_last_ts:    Dict[str, float]    = defaultdict(float)
        self._camarilla:         Dict[str, object]   = {}
        self._last_signal:       Dict[str, datetime] = defaultdict(lambda: datetime.min)
        self._daily_trade_count: Dict[str, int]      = defaultdict(int)

        logger.info(f"TradingBot PRO v8 | paper={self._paper_trade}")

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def pre_market(self):
        if not is_trading_day():
            return
        self.auth.login()
        self.feed   = LiveFeed(self.auth)
        self.orders = OrderManager(self.auth, paper=self._paper_trade)
        self._fetch_prev_closes()
        self._compute_camarilla()
        self._daily_trade_count.clear()
        send_alert("🌅 v8 Pre-market ready. Paper=" + str(self._paper_trade))

    def market_open(self):
        if not is_trading_day() or not self.feed:
            return
        self._running = True
        self.feed.start(self._on_tick)
        send_alert("🔔 v8 Market open — bot active.")

    def market_close(self):
        self._running = False
        if self.orders:
            self.orders.close_all_positions()

    def end_of_day(self):
        self._send_daily_summary()
        self.auth.logout()
        send_alert("🌙 v8 session ended.")
        schedule.clear()

    # ── Tick handler ──────────────────────────────────────────────────────────

    def _on_tick(self, symbol: str, ltp: float, candles: Dict, instrument_type: str = "STOCK"):
        if not self._running:
            return
        if self.orders:
            self.orders.update_positions(symbol, ltp)

        blocked, reason = self._news_filter.is_blocked_now()
        if blocked:
            return

        if self._daily_trade_count[symbol] >= cfg.MAX_TRADES_PER_DAY:
            return

        elapsed = (datetime.now() - self._last_signal[symbol]).total_seconds() / 60
        if elapsed < SIGNAL_COOLDOWN_MIN:
            return

        # v8 P1: both timeframes
        df_5m  = candles.get("FIVE_MINUTE") or candles.get("5m")
        df_15m = candles.get("FIFTEEN_MINUTE") or candles.get("15m")
        if df_5m is None or len(df_5m) < 20:
            return

        now_ts = time.time()
        regime_state = self._regime_cache.get(symbol)
        if now_ts - self._regime_last_ts[symbol] >= cfg.REGIME_RECOMPUTE_SECONDS:
            regime_state = self._regime_engine.detect(
                df_5m,
                df_15m=df_15m if cfg.MTF_ENABLED else None,
            )
            self._regime_cache[symbol]   = regime_state
            self._regime_last_ts[symbol] = now_ts
            logger.debug(
                f"Regime [{symbol}]: {regime_state.regime.value} "
                f"MTF={regime_state.mtf_confirmed} "
                f"ATRband={regime_state.atr_in_band} "
                f"→ {regime_state.recommended_strategy}"
            )

        if regime_state is None:
            return
        if regime_state.regime == Regime.VOLATILE:
            return
        if not regime_state.atr_in_band:
            return

        candles_dict = {"5m": df_5m, "15m": df_15m}
        try:
            if instrument_type == "OPTIONS":
                self._handle_options(symbol, ltp, candles_dict, regime_state)
            else:
                self._handle_stock(symbol, ltp, candles_dict, regime_state)
        except Exception as e:
            logger.error(f"Strategy error on {symbol}: {e}", exc_info=True)

    def _handle_options(self, symbol, ltp, candles_dict, regime_state):
        now      = datetime.now()
        dte      = int(os.getenv("CURRENT_DTE", "2"))
        iv_rank  = float(os.getenv("CURRENT_IV_RANK", "45"))
        instrument = "BANKNIFTY" if "BANKNIFTY" in symbol else "NIFTY"

        decision = self._options_filter.evaluate(regime_state, now, dte, iv_rank, instrument)
        if not decision.allowed:
            logger.debug(f"Options blocked [{symbol}]: {decision.reason}")
            return

        active = self._options_strategies.get(regime_state.recommended_strategy, self._ema)
        sig    = active.generate_signal(candles_dict, regime_state, instrument_type="OPTIONS")
        if sig is None or sig.confidence < cfg.MIN_CONFIDENCE_OPTIONS:
            return

        self._emit_signal(symbol, ltp, sig, regime_state,
                          extra=f"Strike={decision.strike_type} Dir={decision.direction}")

    def _handle_stock(self, symbol, ltp, candles_dict, regime_state):
        sig = self._stock.generate_signal(candles_dict, regime_state)
        if sig is None or sig.confidence < cfg.MIN_CONFIDENCE_STOCK:
            return
        self._emit_signal(symbol, ltp, sig, regime_state)

    def _emit_signal(self, symbol, ltp, sig, regime_state, extra=""):
        logger.info(
            f"SIGNAL v8: {symbol} {sig.direction} | {sig.strategy} "
            f"Conf={sig.confidence:.0%} {regime_state.regime.value} {extra}"
        )
        if self._paper_trade:
            send_alert(
                f"📄 PAPER v8\n{symbol} {sig.direction} | {sig.strategy}\n"
                f"Entry ₹{sig.entry} | SL ₹{sig.stop} | T1 ₹{sig.target}\n"
                f"Conf: {sig.confidence:.0%} | {regime_state.regime.value} {extra}\n"
                f"Reason: {sig.reason}"
            )
        else:
            placed = self.orders.process_signal(sig)
            if placed:
                self._last_signal[symbol] = datetime.now()
                self._daily_trade_count[symbol] += 1

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _fetch_prev_closes(self):
        yesterday = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
        for entry in WATCHLIST:
            exchange, symbol, token = entry[0], entry[1], entry[2]
            try:
                resp = self.auth.api.getCandleData({
                    "exchange": exchange, "symboltoken": token,
                    "interval": "ONE_DAY",
                    "fromdate": f"{yesterday} 09:15",
                    "todate":   f"{yesterday} 15:30",
                })
                rows = resp.get("data") or []
                if rows:
                    self._orb.set_prev_close(symbol, float(rows[-1][4]))
            except Exception as e:
                logger.warning(f"Prev close failed {symbol}: {e}")

    def _compute_camarilla(self):
        yesterday = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
        for entry in WATCHLIST:
            exchange, symbol, token = entry[0], entry[1], entry[2]
            try:
                resp = self.auth.api.getCandleData({
                    "exchange": exchange, "symboltoken": token,
                    "interval": "ONE_DAY",
                    "fromdate": f"{yesterday} 09:15",
                    "todate":   f"{yesterday} 15:30",
                })
                rows = resp.get("data") or []
                if rows:
                    ph, pl, pc = float(rows[-1][2]), float(rows[-1][3]), float(rows[-1][4])
                    self._camarilla[symbol] = CamarillaLevels.compute(ph, pl, pc)
                else:
                    self._camarilla[symbol] = None
            except Exception as e:
                self._camarilla[symbol] = None

    def _send_daily_summary(self):
        try:
            today_df  = self._db.today_trades()
            strat_df  = self._db.strategy_stats(days=1)
            daily_pnl = self._db.daily_pnl()
            if today_df.empty:
                send_alert("📊 No trades today.")
                return
            total    = len(today_df)
            wins     = int((today_df["pnl"] > 0).sum())
            win_rate = wins / total * 100 if total else 0
            strat_lines = ""
            if not strat_df.empty:
                strat_lines = "\n".join(
                    f"  {r['strategy']}: {r['trades']} trades | "
                    f"Win={r['win_rate']:.0f}% | ₹{r['net_pnl']:,.0f}"
                    for _, r in strat_df.iterrows()
                )
            send_alert(
                f"📊 DAILY SUMMARY v8 — {date.today()}\n"
                f"Trades: {total} | Win%: {win_rate:.1f}%\n"
                f"Daily P&L: ₹{daily_pnl:,.2f}\n\n"
                f"By Strategy:\n{strat_lines}\n\n"
                f"Best:  ₹{today_df['pnl'].max():,.0f}\n"
                f"Worst: ₹{today_df['pnl'].min():,.0f}"
                + ("\n📄 Paper trade session" if self._paper_trade else "")
            )
        except Exception as e:
            logger.error(f"Daily summary error: {e}")


# ── Scheduler ─────────────────────────────────────────────────────────────────

def main():
    bot = TradingBot()

    def shutdown(sig, frame):
        logger.warning("Shutdown received.")
        bot.market_close()
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    schedule.every().day.at(PRE_MARKET_TIME).do(bot.pre_market)
    schedule.every().day.at(MARKET_OPEN_TIME).do(bot.market_open)
    schedule.every().day.at(MARKET_CLOSE_TIME).do(bot.market_close)
    schedule.every().day.at("15:30").do(bot.end_of_day)

    logger.info(f"AngelOne TradingBot PRO v8 | Trading today: {is_trading_day()}")
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()

"""
execution/order_manager.py — IMPROVED: Trailing Stop + Partial Booking + Confidence Filter v7

v7 CHANGES:
  P5. Trailing stop comment updated — TRAILING_ACTIVATION_PCT now 1.0% (set in settings.py).
  P7. _position_size() accepts optional strong_trend=True flag — uses 1.25% risk
      instead of base 1.0% when called on strong TRENDING_UP days (ADX > 28).
      process_signal() reads regime/adx from signal and gates automatically.

ORIGINAL PROBLEMS FIXED (all retained):
  1. No trailing stop → gave back profits even when trade was well in profit
  2. No partial profit booking → all-or-nothing exits
  3. No confidence filter → placed trades even on weak signals
  4. Commission calc missing from P&L updates
  5. No daily target → kept trading even after hitting profit goal
  6. No max-positions limit → could pile into too many trades
  7. No trade count limit → overtraded on busy days

IMPROVEMENTS (all retained):
  ✅ Trailing stop: activates after 1.0% profit (v7), trails at 0.4% from HWM
  ✅ Partial booking at T1 (50% qty), hold rest for T2
  ✅ Minimum confidence threshold (skips low-quality signals)
  ✅ Daily profit target kill-switch (stop after target hit)
  ✅ Max open positions guard (MAX_OPEN_POSITIONS from settings)
  ✅ Max daily trades guard (MAX_TRADES_PER_DAY)
  ✅ Brokerage deducted from real-time P&L
  ✅ Trade log includes strategy, confidence, regime
"""

import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Dict, List, Optional

from loguru import logger

from config.settings import (
    MAX_DAILY_LOSS_INR, MAX_TRADE_CAPITAL,
    RISK_PER_TRADE_PCT, ORDER_TYPE,
    PRODUCT_TYPE, VARIETY,
    MAX_OPEN_POSITIONS, MAX_TRADES_PER_DAY,
    DAILY_TARGET_INR, MIN_CONFIDENCE,
    TRAILING_STOP_ENABLED, TRAILING_ACTIVATION_PCT, TRAILING_DISTANCE_PCT
)
from strategies.base_strategy import Signal, TradeSignal
from utils.telegram_alert import send_alert

COMMISSION_PER_TRADE = 20.0   # ₹20 flat fee per leg


@dataclass
class OpenPosition:
    symbol:      str
    direction:   str       # BUY | SELL
    entry:       float
    stop_loss:   float
    target:      float
    target2:     float     # second target for partial booking
    qty:         int
    order_id:    str
    strategy:    str
    confidence:  float
    atr:         float
    pnl:         float        = 0.0
    # Trailing stop state
    hwm:         float        = 0.0   # High Water Mark (for trailing)
    lwm:         float        = 0.0   # Low Water Mark (for short trailing)
    trailing_active: bool     = False
    partial_booked:  bool     = False


class OrderManager:
    """Handles order lifecycle and enforces capital protection rules."""

    def __init__(self, smart_api):
        self.api             = smart_api
        self.positions:  Dict[str, OpenPosition] = {}
        self.daily_pnl:  float = 0.0
        self.trade_log:  List[dict] = []
        self._kill_switch   = False
        self._trade_date    = date.today()
        self._trades_today  = 0

    # ── Public interface ──────────────────────────────────────────────────────

    def process_signal(self, signal: TradeSignal) -> bool:
        self._reset_daily_if_new_day()

        # ── Pre-trade guards ──────────────────────────────────────────────────
        if self._kill_switch:
            logger.warning("Kill switch active — no new trades today.")
            return False

        if signal.symbol in self.positions:
            logger.info(f"Already in position for {signal.symbol}, skipping.")
            return False

        if len(self.positions) >= MAX_OPEN_POSITIONS:
            logger.info(f"Max open positions ({MAX_OPEN_POSITIONS}) reached.")
            return False

        if self._trades_today >= MAX_TRADES_PER_DAY:
            logger.info(f"Max daily trades ({MAX_TRADES_PER_DAY}) reached.")
            return False

        if self.daily_pnl <= -MAX_DAILY_LOSS_INR:
            self._activate_kill_switch()
            return False

        if self.daily_pnl >= DAILY_TARGET_INR:
            logger.info(f"Daily target ₹{DAILY_TARGET_INR} reached. No new trades.")
            return False

        # ── Confidence gate ───────────────────────────────────────────────────
        if signal.confidence < MIN_CONFIDENCE:
            logger.info(
                f"Signal rejected: {signal.symbol} confidence {signal.confidence:.2f} "
                f"< threshold {MIN_CONFIDENCE}"
            )
            return False

        # v7 P7: check if this is a strong TRENDING_UP day to unlock higher risk
        from strategies.regime_engine import Regime
        from config.settings import cfg
        _is_strong_trend = (
            hasattr(signal, "regime")
            and signal.regime == Regime.TRENDING_UP.value
            and hasattr(signal, "adx")
            and (signal.adx or 0) > cfg.ADX_STRONG_THRESHOLD
        )
        qty = self._position_size(signal.ltp, signal.stop_loss, strong_trend=_is_strong_trend)
        if qty == 0:
            logger.warning(f"Qty=0 for {signal.symbol}, skipping.")
            return False

        order_id = self._place_order(signal, qty)
        if order_id:
            pos = OpenPosition(
                symbol    = signal.symbol,
                direction = signal.signal.value,
                entry     = signal.ltp,
                stop_loss = signal.stop_loss,
                target    = signal.target,
                target2   = signal.target2 or signal.target,
                qty       = qty,
                order_id  = order_id,
                strategy  = signal.strategy,
                confidence= signal.confidence,
                atr       = signal.atr,
                hwm       = signal.ltp,   # init HWM = entry
                lwm       = signal.ltp,   # init LWM = entry
            )
            self.positions[signal.symbol] = pos
            self._trades_today += 1

            msg = (
                f"✅ ORDER PLACED\n"
                f"Symbol: {signal.symbol} | {signal.signal.value}\n"
                f"Price: ₹{signal.ltp} | Qty: {qty}\n"
                f"SL: ₹{signal.stop_loss}  T1: ₹{signal.target}  T2: ₹{signal.target2}\n"
                f"Strategy: {signal.strategy} | Conf: {signal.confidence:.0%}\n"
                f"Regime: {signal.regime} | ATR: ₹{signal.atr}\n"
                f"Reason: {signal.reason}"
            )
            send_alert(msg)
            logger.success(msg)
            return True
        return False

    def update_positions(self, symbol: str, ltp: float):
        """Called on every tick. Handles SL, trailing stop, partial & full exits."""
        pos = self.positions.get(symbol)
        if not pos:
            return

        # ── Update HWM / LWM ──────────────────────────────────────────────────
        if pos.direction == "BUY":
            pos.hwm = max(pos.hwm, ltp)
        else:
            pos.lwm = min(pos.lwm, ltp)

        # ── Trailing stop logic ───────────────────────────────────────────────
        if TRAILING_STOP_ENABLED:
            if pos.direction == "BUY":
                profit_pct = (ltp - pos.entry) / pos.entry
                if profit_pct >= TRAILING_ACTIVATION_PCT:
                    trail_sl = round(pos.hwm * (1 - TRAILING_DISTANCE_PCT), 2)
                    if trail_sl > pos.stop_loss:
                        pos.stop_loss = trail_sl
                        if not pos.trailing_active:
                            pos.trailing_active = True
                            logger.info(f"Trailing stop activated for {symbol} @ ₹{trail_sl}")
            else:  # SELL
                profit_pct = (pos.entry - ltp) / pos.entry
                if profit_pct >= TRAILING_ACTIVATION_PCT:
                    trail_sl = round(pos.lwm * (1 + TRAILING_DISTANCE_PCT), 2)
                    if trail_sl < pos.stop_loss:
                        pos.stop_loss = trail_sl
                        if not pos.trailing_active:
                            pos.trailing_active = True
                            logger.info(f"Trailing stop activated for {symbol} @ ₹{trail_sl}")

        # ── Partial booking at T1 ─────────────────────────────────────────────
        if not pos.partial_booked and pos.qty > 1:
            t1_hit = (pos.direction == "BUY"  and ltp >= pos.target) or \
                     (pos.direction == "SELL" and ltp <= pos.target)
            if t1_hit:
                half_qty = pos.qty // 2
                self._partial_square_off(symbol, pos, ltp, half_qty)
                pos.partial_booked = True
                pos.qty -= half_qty
                # Move SL to breakeven after T1
                pos.stop_loss = pos.entry
                logger.info(f"Partial booked {half_qty} of {symbol} @ ₹{ltp}. SL → BE")
                return

        # ── Full exit conditions ───────────────────────────────────────────────
        hit = None
        pnl = 0.0
        if pos.direction == "BUY":
            if ltp <= pos.stop_loss:
                hit, pnl = "STOP-LOSS", (ltp - pos.entry) * pos.qty - COMMISSION_PER_TRADE * 2
            elif ltp >= pos.target2:
                hit, pnl = "TARGET-2",  (ltp - pos.entry) * pos.qty - COMMISSION_PER_TRADE * 2
        else:
            if ltp >= pos.stop_loss:
                hit, pnl = "STOP-LOSS", (pos.entry - ltp) * pos.qty - COMMISSION_PER_TRADE * 2
            elif ltp <= pos.target2:
                hit, pnl = "TARGET-2",  (pos.entry - ltp) * pos.qty - COMMISSION_PER_TRADE * 2

        if hit:
            self._square_off(symbol, pos, ltp, hit, pnl)

    def square_off_all(self, reason: str = "EOD"):
        """Square off every open position (called at 3:20 PM)."""
        for symbol in list(self.positions.keys()):
            pos = self.positions[symbol]
            pnl = (
                (pos.entry - pos.entry) * pos.qty - COMMISSION_PER_TRADE * 2
            )   # 0 since we use market
            self._square_off(symbol, pos, pos.entry, reason, pnl)
        logger.info("All positions squared off.")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _place_order(self, signal: TradeSignal, qty: int) -> Optional[str]:
        try:
            transaction = "BUY" if signal.signal == Signal.BUY else "SELL"
            order_params = {
                "variety":         VARIETY,
                "tradingsymbol":   signal.symbol,
                "symboltoken":     self._get_token(signal.symbol),
                "transactiontype": transaction,
                "exchange":        "NSE",
                "ordertype":       ORDER_TYPE,
                "producttype":     PRODUCT_TYPE,
                "duration":        "DAY",
                "price":           "0",
                "squareoff":       "0",
                "stoploss":        "0",
                "quantity":        str(qty),
            }
            response = self.api.placeOrder(order_params)
            order_id = response.get("data", {}).get("orderid", "")
            logger.info(f"Order placed | ID: {order_id}")
            return order_id or None
        except Exception as e:
            logger.error(f"Order placement error: {e}")
            return None

    def _partial_square_off(
        self, symbol: str, pos: OpenPosition, ltp: float, qty: int
    ):
        """Book partial quantity."""
        try:
            self.api.placeOrder({
                "variety":         VARIETY,
                "tradingsymbol":   symbol,
                "symboltoken":     self._get_token(symbol),
                "transactiontype": "SELL" if pos.direction == "BUY" else "BUY",
                "exchange":        "NSE",
                "ordertype":       "MARKET",
                "producttype":     PRODUCT_TYPE,
                "duration":        "DAY",
                "price":           "0",
                "squareoff":       "0",
                "stoploss":        "0",
                "quantity":        str(qty),
            })
        except Exception as e:
            logger.error(f"Partial square-off error for {symbol}: {e}")

        if pos.direction == "BUY":
            partial_pnl = (ltp - pos.entry) * qty - COMMISSION_PER_TRADE
        else:
            partial_pnl = (pos.entry - ltp) * qty - COMMISSION_PER_TRADE

        self.daily_pnl += partial_pnl
        send_alert(
            f"📤 PARTIAL BOOKING — {symbol}\n"
            f"Booked {qty} lots @ ₹{ltp} | P&L: ₹{partial_pnl:.2f}\n"
            f"Holding {pos.qty - qty} lots | SL moved to breakeven ₹{pos.entry}"
        )

    def _square_off(
        self, symbol: str, pos: OpenPosition,
        ltp: float, reason: str, pnl: float,
    ):
        try:
            self.api.placeOrder({
                "variety":         VARIETY,
                "tradingsymbol":   symbol,
                "symboltoken":     self._get_token(symbol),
                "transactiontype": "SELL" if pos.direction == "BUY" else "BUY",
                "exchange":        "NSE",
                "ordertype":       "MARKET",
                "producttype":     PRODUCT_TYPE,
                "duration":        "DAY",
                "price":           "0",
                "squareoff":       "0",
                "stoploss":        "0",
                "quantity":        str(pos.qty),
            })
        except Exception as e:
            logger.error(f"Square-off error for {symbol}: {e}")

        self.daily_pnl += pnl
        emoji = "🟢" if pnl >= 0 else "🔴"
        trail = " (Trailing)" if pos.trailing_active else ""
        msg = (
            f"{emoji} POSITION CLOSED — {reason}{trail}\n"
            f"Symbol: {symbol} | {pos.direction}\n"
            f"Entry: ₹{pos.entry}  Exit: ₹{ltp}\n"
            f"P&L: ₹{pnl:.2f}  |  Daily P&L: ₹{self.daily_pnl:.2f}\n"
            f"Strategy: {pos.strategy} | Conf: {pos.confidence:.0%}"
        )
        send_alert(msg)
        logger.info(msg)

        self.trade_log.append({
            "date":      date.today().isoformat(),
            "time":      datetime.now().strftime("%H:%M:%S"),
            "symbol":    symbol,
            "direction": pos.direction,
            "entry":     pos.entry,
            "exit":      ltp,
            "qty":       pos.qty,
            "pnl":       round(pnl, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "reason":    reason,
            "strategy":  pos.strategy,
            "confidence":pos.confidence,
            "atr":       pos.atr,
            "trailing":  pos.trailing_active,
        })
        del self.positions[symbol]

        if self.daily_pnl <= -MAX_DAILY_LOSS_INR:
            self._activate_kill_switch()
        elif self.daily_pnl >= DAILY_TARGET_INR:
            logger.info(f"🎯 Daily target ₹{DAILY_TARGET_INR} hit! No more new trades.")
            send_alert(f"🎯 Daily target ₹{DAILY_TARGET_INR} achieved! Bot on standby.")

    def _position_size(self, price: float, stop_loss: float, strong_trend: bool = False) -> int:
        # v7 P7: use higher risk budget on confirmed strong TRENDING_UP days
        from config.settings import cfg
        risk_pct    = cfg.RISK_TRENDING_UP_STRONG_PCT if strong_trend else RISK_PER_TRADE_PCT
        risk_amount   = MAX_TRADE_CAPITAL * (risk_pct / 100)
        risk_per_unit = abs(price - stop_loss)
        if risk_per_unit == 0:
            return 0
        qty     = int(risk_amount / risk_per_unit)
        max_qty = int(MAX_TRADE_CAPITAL / price)
        return min(qty, max_qty)

    def _activate_kill_switch(self):
        self._kill_switch = True
        msg = f"🚨 KILL SWITCH ACTIVATED\nDaily loss limit hit: ₹{abs(self.daily_pnl):.2f}"
        send_alert(msg)
        logger.critical(msg)
        self.square_off_all("Kill switch")

    def _reset_daily_if_new_day(self):
        today = date.today()
        if today != self._trade_date:
            self._trade_date  = today
            self.daily_pnl    = 0.0
            self._kill_switch = False
            self._trades_today = 0
            logger.info("Daily state reset.")

    @staticmethod
    def _get_token(symbol: str) -> str:
        from config.settings import WATCHLIST
        for _, s, t in WATCHLIST:
            if s == symbol:
                return t
        return ""

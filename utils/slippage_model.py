"""
utils/slippage_model.py — Realistic Transaction Cost Model NEW

PURPOSE:
    The single biggest gap between backtest P&L and live P&L is ignoring
    transaction costs. This module provides a complete cost model that
    makes backtest results match live trading closely.

COSTS MODELLED:
    1. Entry slippage  — market order fills slightly worse than last price
    2. Exit slippage   — same, opposite direction
    3. Brokerage       — ₹20 flat per order (Angel One / Zerodha style)
    4. STT             — 0.025% on sell side (equity delivery: 0.1%)
    5. Exchange txn    — 0.00325% both sides
    6. SEBI charge     — ₹10 per crore
    7. GST             — 18% on (brokerage + exchange + SEBI)
    8. Stamp duty      — 0.015% on buy side
    9. Option spread   — bid-ask spread modelled for options trades

USAGE:
    from utils.slippage_model import SlippageModel, InstrumentType
    sm = SlippageModel()
    adj_entry, cost = sm.entry_cost(price=500.0, qty=10, instrument=InstrumentType.EQUITY)
    adj_exit,  cost = sm.exit_cost(price=510.0, qty=10, instrument=InstrumentType.EQUITY)
    net_pnl = (adj_exit - adj_entry) * qty - total_costs
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class InstrumentType(Enum):
    EQUITY  = "equity"
    FUTURES = "futures"
    OPTIONS = "options"


@dataclass
class TradeCost:
    slippage_entry:   float = 0.0
    slippage_exit:    float = 0.0
    brokerage:        float = 0.0
    stt:              float = 0.0
    exchange_charge:  float = 0.0
    sebi_charge:      float = 0.0
    gst:              float = 0.0
    stamp_duty:       float = 0.0
    option_spread:    float = 0.0

    @property
    def total(self) -> float:
        return (
            self.slippage_entry + self.slippage_exit +
            self.brokerage + self.stt + self.exchange_charge +
            self.sebi_charge + self.gst + self.stamp_duty +
            self.option_spread
        )


class SlippageModel:
    """
    Realistic cost model for Indian intraday trading.
    All rates as of 2025.

    Constructor parameters let you override defaults for different brokers.
    """

    def __init__(
        self,
        slippage_pct:       float = 0.0005,    # 0.05% per leg
        brokerage_per_order: float = 20.0,     # ₹20 flat (Angel One / Zerodha)
        stt_sell_pct:       float = 0.00025,   # 0.025% sell (MIS intraday equity)
        exchange_pct:       float = 0.0000325, # 0.00325% both sides
        sebi_per_crore:     float = 10.0,      # ₹10 per crore
        gst_rate:           float = 0.18,      # 18% on regulatory charges
        stamp_buy_pct:      float = 0.00015,   # 0.015% buy side
        option_spread_pts:  float = 1.0,       # typical BN option spread in ₹
    ):
        self.slippage_pct        = slippage_pct
        self.brokerage_per_order = brokerage_per_order
        self.stt_sell_pct        = stt_sell_pct
        self.exchange_pct        = exchange_pct
        self.sebi_per_crore      = sebi_per_crore
        self.gst_rate            = gst_rate
        self.stamp_buy_pct       = stamp_buy_pct
        self.option_spread_pts   = option_spread_pts

    # ── Adjusted Prices ────────────────────────────────────────────────────────

    def adjusted_entry(self, price: float, direction: str = "BUY") -> float:
        """
        Market order entry will fill slightly worse than LTP.
        BUY  → fills slightly HIGHER (you pay more)
        SELL → fills slightly LOWER  (you receive less)
        """
        if direction == "BUY":
            return round(price * (1 + self.slippage_pct), 2)
        return round(price * (1 - self.slippage_pct), 2)

    def adjusted_exit(self, price: float, direction: str = "BUY") -> float:
        """
        Exit fills slightly worse.
        BUY position exits as SELL → fills slightly LOWER
        SELL position exits as BUY → fills slightly HIGHER
        """
        if direction == "BUY":
            return round(price * (1 - self.slippage_pct), 2)
        return round(price * (1 + self.slippage_pct), 2)

    # ── Full cost breakdown ───────────────────────────────────────────────────

    def compute_round_trip_cost(
        self,
        entry_price:  float,
        exit_price:   float,
        qty:          int,
        direction:    str = "BUY",
        instrument:   InstrumentType = InstrumentType.EQUITY,
        option_premium: float = 0.0,   # premium per unit (for options spread)
    ) -> TradeCost:
        """
        Full round-trip cost for one trade.
        Returns TradeCost with itemised breakdown.
        """
        # Adjusted prices
        adj_entry = self.adjusted_entry(entry_price, direction)
        adj_exit  = self.adjusted_exit(exit_price, direction)

        # Trade values
        entry_value = adj_entry * qty
        exit_value  = adj_exit  * qty

        # Slippage (price impact only, not cost — reflected in adj prices above)
        slip_entry = abs(adj_entry - entry_price) * qty
        slip_exit  = abs(adj_exit  - exit_price)  * qty

        # Brokerage (both legs)
        brokerage = self.brokerage_per_order * 2

        # STT — charged on sell side only (MIS intraday)
        sell_value = exit_value if direction == "BUY" else entry_value
        stt = round(sell_value * self.stt_sell_pct, 2)

        # Exchange transaction charge (both sides)
        exchange = round((entry_value + exit_value) * self.exchange_pct, 2)

        # SEBI charges (₹10 per crore turnover)
        turnover    = (entry_value + exit_value) / 1e7   # convert to crores
        sebi_charge = round(turnover * self.sebi_per_crore, 4)

        # GST on brokerage + exchange + SEBI
        gst = round((brokerage + exchange + sebi_charge) * self.gst_rate, 2)

        # Stamp duty — on buy side only
        buy_value = entry_value if direction == "BUY" else exit_value
        stamp     = round(buy_value * self.stamp_buy_pct, 2)

        # Option spread — if options, model bid-ask spread cost
        opt_spread = 0.0
        if instrument == InstrumentType.OPTIONS:
            # Spread = 1–2 points per lot for liquid BANKNIFTY options
            opt_spread = self.option_spread_pts * qty

        return TradeCost(
            slippage_entry   = round(slip_entry, 2),
            slippage_exit    = round(slip_exit,  2),
            brokerage        = round(brokerage,  2),
            stt              = stt,
            exchange_charge  = exchange,
            sebi_charge      = round(sebi_charge, 4),
            gst              = gst,
            stamp_duty       = stamp,
            option_spread    = round(opt_spread, 2),
        )

    def net_pnl(
        self,
        entry_price:  float,
        exit_price:   float,
        qty:          int,
        direction:    str = "BUY",
        instrument:   InstrumentType = InstrumentType.EQUITY,
    ) -> Tuple[float, TradeCost]:
        """
        Returns (net_pnl_after_costs, TradeCost breakdown).
        This is what you ACTUALLY make after all charges.
        """
        adj_entry = self.adjusted_entry(entry_price, direction)
        adj_exit  = self.adjusted_exit(exit_price, direction)

        if direction == "BUY":
            gross = (adj_exit - adj_entry) * qty
        else:
            gross = (adj_entry - adj_exit) * qty

        cost   = self.compute_round_trip_cost(
            entry_price, exit_price, qty, direction, instrument
        )
        net    = round(gross - cost.total, 2)
        return net, cost

    def breakeven_move_pct(
        self,
        price: float,
        qty:   int,
        instrument: InstrumentType = InstrumentType.EQUITY,
    ) -> float:
        """
        Minimum % price move needed to break even after all costs.
        Use this as minimum viable target in strategy settings.
        """
        cost = self.compute_round_trip_cost(price, price, qty, "BUY", instrument)
        return round(cost.total / (price * qty) * 100, 4)

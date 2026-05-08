"""
utils/trade_db.py — SQLite trade log  ✅ NEW in v4

PURPOSE:
    Replace the EOD CSV dump with a write-on-close SQLite database.
    If the bot crashes at 2pm, every trade is already persisted.
    Enables daily/weekly P&L queries without parsing CSVs.

USAGE:
    from utils.trade_db import TradeDB
    db = TradeDB()               # creates trades.db on first run
    db.insert(trade_dict)        # called immediately on position close
    df = db.today_trades()       # returns DataFrame
    db.daily_pnl()               # returns float
"""

import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

from config.settings import DB_PATH


CREATE_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date  TEXT    NOT NULL,
    trade_time  TEXT    NOT NULL,
    symbol      TEXT    NOT NULL,
    direction   TEXT    NOT NULL,
    entry       REAL    NOT NULL,
    exit        REAL    NOT NULL,
    qty         INTEGER NOT NULL,
    pnl         REAL    NOT NULL,
    daily_pnl   REAL    NOT NULL,
    reason      TEXT,
    strategy    TEXT,
    confidence  REAL,
    atr         REAL,
    trailing    INTEGER,
    regime      TEXT,
    gap_pct     REAL,
    created_at  TEXT    DEFAULT (datetime('now','localtime'))
);
CREATE INDEX IF NOT EXISTS idx_date ON trades(trade_date);
"""


class TradeDB:
    """Thread-safe SQLite wrapper for trade persistence."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(CREATE_SQL)
        logger.info(f"TradeDB ready at {self.db_path}")

    def insert(self, trade: Dict) -> int:
        """
        Insert a closed trade. Returns the new row id.
        trade dict keys: date, time, symbol, direction, entry, exit, qty,
                         pnl, daily_pnl, reason, strategy, confidence,
                         atr, trailing, regime, gap_pct (all optional except core)
        """
        sql = """
        INSERT INTO trades
            (trade_date, trade_time, symbol, direction, entry, exit, qty,
             pnl, daily_pnl, reason, strategy, confidence, atr, trailing,
             regime, gap_pct)
        VALUES
            (:date, :time, :symbol, :direction, :entry, :exit, :qty,
             :pnl, :daily_pnl, :reason, :strategy, :confidence, :atr,
             :trailing, :regime, :gap_pct)
        """
        row = {
            "date":       trade.get("date",      date.today().isoformat()),
            "time":       trade.get("time",      datetime.now().strftime("%H:%M:%S")),
            "symbol":     trade.get("symbol",    ""),
            "direction":  trade.get("direction", ""),
            "entry":      trade.get("entry",     0.0),
            "exit":       trade.get("exit",      0.0),
            "qty":        trade.get("qty",       0),
            "pnl":        trade.get("pnl",       0.0),
            "daily_pnl":  trade.get("daily_pnl", 0.0),
            "reason":     trade.get("reason",    ""),
            "strategy":   trade.get("strategy",  ""),
            "confidence": trade.get("confidence",0.0),
            "atr":        trade.get("atr",       0.0),
            "trailing":   int(trade.get("trailing", False)),
            "regime":     trade.get("regime",    ""),
            "gap_pct":    trade.get("gap_pct",   0.0),
        }
        try:
            with self._conn() as conn:
                cur = conn.execute(sql, row)
                logger.debug(f"TradeDB: inserted trade #{cur.lastrowid} {row['symbol']} ₹{row['pnl']:.2f}")
                return cur.lastrowid
        except Exception as e:
            logger.error(f"TradeDB insert error: {e}")
            return -1

    def today_trades(self) -> pd.DataFrame:
        """Return all trades for today as a DataFrame."""
        sql = "SELECT * FROM trades WHERE trade_date = ? ORDER BY trade_time"
        with self._conn() as conn:
            rows = conn.execute(sql, (date.today().isoformat(),)).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def daily_pnl(self, for_date: Optional[date] = None) -> float:
        """Sum of net P&L for a given date (default: today)."""
        d = (for_date or date.today()).isoformat()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(pnl), 0.0) FROM trades WHERE trade_date = ?", (d,)
            ).fetchone()
        return float(row[0]) if row else 0.0

    def weekly_summary(self) -> pd.DataFrame:
        """Return per-day P&L for the last 7 trading days."""
        sql = """
        SELECT trade_date,
               COUNT(*) AS trades,
               SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
               SUM(pnl) AS net_pnl,
               AVG(confidence) AS avg_confidence
        FROM trades
        WHERE trade_date >= date('now', '-7 days')
        GROUP BY trade_date
        ORDER BY trade_date DESC
        """
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def strategy_stats(self, days: int = 30) -> pd.DataFrame:
        """Win rate and P&L breakdown per strategy over last N days."""
        sql = f"""
        SELECT strategy,
               COUNT(*) AS trades,
               SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
               ROUND(100.0 * SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) AS win_rate,
               ROUND(SUM(pnl), 2) AS net_pnl,
               ROUND(AVG(pnl), 2) AS avg_pnl
        FROM trades
        WHERE trade_date >= date('now', '-{days} days')
        GROUP BY strategy
        ORDER BY net_pnl DESC
        """
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def export_csv(self, output_path: Optional[Path] = None) -> Path:
        """Export all trades to CSV for external analysis."""
        df = pd.read_sql("SELECT * FROM trades ORDER BY trade_date, trade_time",
                         self._conn())
        path = output_path or Path(f"trades_export_{date.today()}.csv")
        df.to_csv(path, index=False)
        logger.info(f"Exported {len(df)} trades to {path}")
        return path

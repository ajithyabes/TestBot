"""
config/settings.py — AngelOne TradingBot PRO v8

v8 CHANGES vs v7 (root-cause fixes from Jan-Mar 2024 backtest):

  P1. MTF CONFIRMATION
      NO_NEW_TRADE_AFTER_OPTIONS = "13:00"  (hard gate for options theta)
      REGIME_RECOMPUTE_SECONDS kept at 300 (5-min bar boundary)
      RegimeEngine now requires df_15m for confirmation — live_feed must
      pass candles["15m"] alongside candles["5m"] on every tick.

  P2. STRUCTURE-BASED STOPS
      SWING_LOOKBACK_BARS = 10  (used by all three strategies)
      SWING_BUFFER_PCT    = 0.001
      ATR_SL_FALLBACK_MULT = 1.5  (fallback only when no swing available)

  P3. THETA GUARD (options)
      OPTIONS_LAST_ENTRY    = "13:00"
      OPTIONS_EXPIRY_CUTOFF = "11:30"
      IV_RANK_NO_BUY        = 80
      IV_RANK_SPREAD_PREF   = 20

  P4. ATR BAND GUARD
      ATR_BAND_LOW  = 0.5   (skip dead-flat days)
      ATR_BAND_HIGH = 1.5   (skip spike conditions)

  P5. SEPARATE INSTRUMENT ROUTING
      INSTRUMENT_TYPE per watchlist entry: "OPTIONS" | "STOCK" | "FUTURES"
      WATCHLIST extended with instrument_type column.

  P6. WIN-RATE TARGET
      Need 37-40% WR to beat FD/SIP (from backtest simulation).
      MIN_CONFIDENCE raised to 0.65 (was 0.62).
      MAX_TRADES_PER_DAY reduced to 6 — fewer, higher-quality signals.

All v7 settings retained unless overridden above.
"""

import os
import pathlib
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# ── Credentials (from .env) ──────────────────────────────────────────────────
ANGEL_API_KEY      = os.getenv("ANGEL_API_KEY", "")
ANGEL_CLIENT_ID    = os.getenv("ANGEL_CLIENT_ID", "")
ANGEL_PASSWORD     = os.getenv("ANGEL_PASSWORD", "")
ANGEL_TOTP_SECRET  = os.getenv("ANGEL_TOTP_SECRET", "")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Market timing ────────────────────────────────────────────────────────────
MARKET_OPEN_TIME      = "09:15"
MARKET_CLOSE_TIME     = "15:20"
PRE_MARKET_TIME       = "09:00"
NO_TRADE_WINDOW_START = "09:15"
NO_TRADE_WINDOW_END   = "09:30"

# v8 P1/P3: separate cutoff per instrument type
NO_NEW_TRADE_AFTER         = "14:00"    # stocks / futures
NO_NEW_TRADE_AFTER_OPTIONS = "13:00"    # options (theta guard)
OPTIONS_EXPIRY_CUTOFF      = "11:30"    # options on expiry day

# ── Risk / position limits ───────────────────────────────────────────────────
MAX_DAILY_LOSS_INR  = float(os.getenv("MAX_DAILY_LOSS",      "2000"))
MAX_TRADE_CAPITAL   = float(os.getenv("MAX_TRADE_CAPITAL",   "10000"))
RISK_PER_TRADE_PCT  = float(os.getenv("RISK_PER_TRADE_PCT",  "1.0"))
MAX_OPEN_POSITIONS  = int(os.getenv("MAX_OPEN_POSITIONS",    "3"))
MAX_TRADES_PER_DAY  = int(os.getenv("MAX_TRADES_PER_DAY",   "6"))     # v8 P6: 8→6
DAILY_TARGET_INR    = float(os.getenv("DAILY_TARGET_INR",    "3000"))
MIN_CONFIDENCE      = float(os.getenv("MIN_CONFIDENCE",      "0.65"))  # v8 P6: 0.62→0.65

# ── Watchlist ────────────────────────────────────────────────────────────────
# Format: (exchange, symbol, token, instrument_type)
# instrument_type: "STOCK" | "OPTIONS" | "FUTURES"
WATCHLIST = [
    ("NSE", "RELIANCE-EQ",  "2885",      "STOCK"),
    ("NSE", "TCS-EQ",       "11536",     "STOCK"),
    ("NSE", "INFY-EQ",      "1594",      "STOCK"),
    ("NSE", "HDFCBANK-EQ",  "1333",      "STOCK"),
    ("NSE", "ICICIBANK-EQ", "4963",      "STOCK"),
    ("NSE", "SBIN-EQ",      "3045",      "STOCK"),
    ("NFO", "NIFTY",        "99926000",  "OPTIONS"),
    ("NFO", "BANKNIFTY",    "99926009",  "OPTIONS"),
]

# Candle intervals fetched from AngelOne API
CANDLE_INTERVALS = ["ONE_MINUTE", "FIVE_MINUTE", "FIFTEEN_MINUTE"]

# ── Indicator parameters ─────────────────────────────────────────────────────
EMA_SHORT   = 9
EMA_LONG    = 21
EMA_TREND   = 50
RSI_PERIOD  = 14
RSI_OVERSOLD   = 30
RSI_OVERBOUGHT = 70
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9
ATR_PERIOD  = 14
SUPERTREND_PERIOD = 10
SUPERTREND_MULT   = 3.0
BB_PERIOD   = 20
BB_STD      = 2.0
STOCH_K     = 14
STOCH_D     = 3

# ── Order config ─────────────────────────────────────────────────────────────
ORDER_TYPE   = "MARKET"
PRODUCT_TYPE = "MIS"
VARIETY      = "NORMAL"

# ── Trailing stop ────────────────────────────────────────────────────────────
TRAILING_STOP_ENABLED   = True
TRAILING_ACTIVATION_PCT = 0.010   # v7 P5: retained
TRAILING_DISTANCE_PCT   = 0.004   # unchanged

# ── v8 P2: Structure-based stops ─────────────────────────────────────────────
SWING_LOOKBACK_BARS  = 10
SWING_BUFFER_PCT     = 0.001
ATR_SL_FALLBACK_MULT = 1.5

# ── v8 P4: ATR band guard ─────────────────────────────────────────────────────
ATR_BAND_LOW  = 0.5
ATR_BAND_HIGH = 1.5

# ── v8 P3: Options IV gates ───────────────────────────────────────────────────
IV_RANK_NO_BUY     = 80    # don't buy premium above this IV rank
IV_RANK_SPREAD_PREF = 20   # prefer spreads below this IV rank

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = pathlib.Path(__file__).parent.parent
LOG_DIR  = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data_cache"
LOG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# ── BotConfig dataclass ───────────────────────────────────────────────────────
@dataclass
class BotConfig:
    # Regime engine
    REGIME_RECOMPUTE_SECONDS:    int   = 300
    ADX_TREND_THRESHOLD:         float = 22.0
    ADX_STRONG_THRESHOLD:        float = 28.0

    # Camarilla
    CAMARILLA_CONFIDENCE_BOOST:  float = 0.05

    # VIX
    INDIA_VIX_HIGH_THRESHOLD:    float = 18.0

    # Strategy multipliers
    VWAP_TP_MULT:                float = 3.0
    EMA_TP_MULT:                 float = 3.5
    EARLY_VOLATILE_MULT:         float = 1.5
    COST_MIN_REWARD_RATIO:       float = 3.0

    # Position sizing
    MAX_TRADES_PER_DAY:          int   = 6       # v8 P6
    RISK_TRENDING_UP_STRONG_PCT: float = 1.25    # v7 P7: retained
    MIN_CONFIDENCE_OPTIONS:      float = 0.68    # v8: higher bar for options
    MIN_CONFIDENCE_STOCK:        float = 0.65    # v8: standard bar for stocks

    # v8 P1: MTF
    MTF_ENABLED:                 bool  = True    # set False for legacy/paper without 15m feed

    # v8 P4: ATR band
    ATR_BAND_LOW:                float = 0.5
    ATR_BAND_HIGH:               float = 1.5


cfg = BotConfig()

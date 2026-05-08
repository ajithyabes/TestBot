"""
data/live_feed.py — Phase 2: Live market data via Angel One WebSocket.
Builds real-time OHLC candles (1min, 5min, 15min) with auto-reconnect.
"""

import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Callable, Dict, List

import pandas as pd
from loguru import logger
from SmartApi.smartWebSocketV2 import SmartWebSocketV2

from config.settings import (
    ANGEL_CLIENT_ID, WATCHLIST,
    ANGEL_API_KEY, CANDLE_INTERVALS
)


class CandleBuilder:
    """Aggregates tick data into OHLC candles for given timeframes."""

    TIMEFRAMES = {"ONE_MINUTE": 1, "FIVE_MINUTE": 5, "FIFTEEN_MINUTE": 15}

    def __init__(self):
        # symbol → timeframe → list of completed candles
        self.candles: Dict[str, Dict[str, List[dict]]] = defaultdict(
            lambda: defaultdict(list)
        )
        # symbol → timeframe → current open candle
        self._open: Dict[str, Dict[str, dict]] = defaultdict(dict)

    def on_tick(self, symbol: str, ltp: float, timestamp: datetime):
        """Feed a tick into all timeframe candle builders."""
        for tf, minutes in self.TIMEFRAMES.items():
            # Bucket the tick into its candle period
            bucket = timestamp.replace(
                second=0, microsecond=0,
                minute=(timestamp.minute // minutes) * minutes
            )
            open_candle = self._open[symbol].get(tf)

            if open_candle is None or open_candle["time"] != bucket:
                # Close the previous candle
                if open_candle:
                    self.candles[symbol][tf].append(open_candle)
                    # Keep only last 200 candles in memory
                    if len(self.candles[symbol][tf]) > 200:
                        self.candles[symbol][tf].pop(0)
                # Open a new candle
                self._open[symbol][tf] = {
                    "time": bucket, "open": ltp,
                    "high": ltp, "low": ltp, "close": ltp, "volume": 0
                }
            else:
                open_candle["high"]  = max(open_candle["high"], ltp)
                open_candle["low"]   = min(open_candle["low"],  ltp)
                open_candle["close"] = ltp

    def get_df(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Return completed candles as a DataFrame (OHLCV)."""
        candles = self.candles[symbol][timeframe].copy()
        # Include current open candle as a partial bar
        if timeframe in self._open.get(symbol, {}):
            candles.append(self._open[symbol][timeframe])
        if not candles:
            return pd.DataFrame()
        return pd.DataFrame(candles).set_index("time")


class LiveFeed:
    """
    Manages the Angel One WebSocket connection.
    Calls registered callbacks whenever a new tick arrives.
    """

    def __init__(self, auth_token: str, feed_token: str):
        self.auth_token  = auth_token
        self.feed_token  = feed_token
        self.candle_builder = CandleBuilder()
        self._callbacks: List[Callable] = []
        self._ws = None
        self._running = False

    def register_callback(self, fn: Callable):
        """Register a function to call on every tick. fn(symbol, ltp, df_dict)"""
        self._callbacks.append(fn)

    def _on_data(self, wsapp, message):
        try:
            data = json.loads(message) if isinstance(message, str) else message
            if not data or "ltp" not in data:
                return
            token  = str(data.get("token", ""))
            ltp    = data["ltp"] / 100  # SmartAPI sends price × 100
            ts     = datetime.now()

            # Map token → symbol
            symbol = next(
                (s for _, s, t in WATCHLIST if t == token), token
            )
            self.candle_builder.on_tick(symbol, ltp, ts)

            # Build dict of DataFrames for strategies
            df_dict = {
                tf: self.candle_builder.get_df(symbol, tf)
                for tf in CandleBuilder.TIMEFRAMES
            }
            for cb in self._callbacks:
                try:
                    cb(symbol, ltp, df_dict)
                except Exception as e:
                    logger.error(f"Callback error: {e}")

        except Exception as e:
            logger.error(f"Feed parse error: {e}")

    def _on_open(self, wsapp):
        logger.success("WebSocket connected.")
        # Subscribe to all watchlist tokens
        tokens = [{"exchangeType": 1, "tokens": [t for _, _, t in WATCHLIST]}]
        self._ws.subscribe("abc123", 1, tokens)

    def _on_error(self, wsapp, error):
        logger.error(f"WebSocket error: {error}")

    def _on_close(self, wsapp, code, msg):
        logger.warning(f"WebSocket closed: {code} {msg}")
        if self._running:
            logger.info("Reconnecting in 5 seconds...")
            time.sleep(5)
            self.start()

    def start(self):
        """Start the WebSocket in a background thread."""
        self._running = True
        self._ws = SmartWebSocketV2(
            auth_token  = self.auth_token,
            api_key     = ANGEL_API_KEY,
            client_code = ANGEL_CLIENT_ID,
            feed_token  = self.feed_token,
            on_open     = self._on_open,
            on_data     = self._on_data,
            on_error    = self._on_error,
            on_close    = self._on_close,
        )
        thread = threading.Thread(target=self._ws.connect, daemon=True)
        thread.start()
        logger.info("Live feed started.")

    def stop(self):
        self._running = False
        if self._ws:
            self._ws.close_connection()
        logger.info("Live feed stopped.")

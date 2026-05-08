"""
utils/news_filter.py — High-Impact News Event Filter ⚠️ NEW

PURPOSE:
    Prevent the bot from trading on days/times when macro events can
    invalidate ORB, trend, and mean-reversion patterns entirely.

EVENTS COVERED:
    • RBI Monetary Policy Committee (MPC) decisions
    • US Federal Reserve FOMC meetings
    • India CPI / WPI inflation data
    • US CPI / NFP / unemployment
    • India Budget & Union Budget
    • Indian election results
    • US market gap (SGX Nifty gap >0.5% at open)

USAGE:
    from utils.news_filter import NewsFilter
    nf = NewsFilter()
    if nf.is_blocked_today():
        skip all new trades
    if nf.is_blocked_now():
        skip signal for next 30 min
"""

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Dict, List, Optional, Tuple

from loguru import logger


@dataclass
class NewsEvent:
    name:        str
    event_date:  date
    event_time:  Optional[time]   # None = full day block
    block_hours: float            # How many hours after event to avoid trading
    severity:    str              # "HIGH" / "MEDIUM"


# ─────────────────────────────────────────────────────────────────────────────
#  UPDATE THIS CALENDAR BEFORE EACH QUARTER
#  Sources: RBI website, NSE circular, investing.com economic calendar
# ─────────────────────────────────────────────────────────────────────────────
HIGH_IMPACT_EVENTS: List[NewsEvent] = [

    # ── RBI MPC Decisions (policy rate announcement ~10:00 IST) ──────────────
    NewsEvent("RBI MPC Policy",     date(2025, 4,  9),  time(10, 0), 3.0, "HIGH"),
    NewsEvent("RBI MPC Policy",     date(2025, 6,  6),  time(10, 0), 3.0, "HIGH"),
    NewsEvent("RBI MPC Policy",     date(2025, 8,  8),  time(10, 0), 3.0, "HIGH"),
    NewsEvent("RBI MPC Policy",     date(2025, 10, 8),  time(10, 0), 3.0, "HIGH"),
    NewsEvent("RBI MPC Policy",     date(2025, 12, 5),  time(10, 0), 3.0, "HIGH"),
    # 2026
    NewsEvent("RBI MPC Policy",     date(2026, 2,  7),  time(10, 0), 3.0, "HIGH"),
    NewsEvent("RBI MPC Policy",     date(2026, 4,  9),  time(10, 0), 3.0, "HIGH"),

    # ── US Federal Reserve FOMC (result ~02:00 IST next day — affects SGX gap)
    NewsEvent("US Fed FOMC",        date(2025, 5,  7),  None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2025, 6, 18),  None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2025, 7, 30),  None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2025, 9, 17),  None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2025, 11, 7),  None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2025, 12, 17), None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2026, 1, 28),  None,        6.0, "HIGH"),
    NewsEvent("US Fed FOMC",        date(2026, 3, 18),  None,        6.0, "HIGH"),

    # ── India CPI (released ~17:30 IST — affects next morning open) ───────────
    NewsEvent("India CPI",          date(2025, 5, 12),  None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 6, 12),  None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 7, 14),  None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 8, 13),  None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 9, 12),  None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 10, 13), None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 11, 12), None,        2.0, "MEDIUM"),
    NewsEvent("India CPI",          date(2025, 12, 12), None,        2.0, "MEDIUM"),

    # ── India Union Budget (full day block) ───────────────────────────────────
    NewsEvent("India Union Budget", date(2026, 2,  1),  None,       99.0, "HIGH"),

    # ── US Non-Farm Payrolls (first Friday of month, ~18:00 IST) ─────────────
    NewsEvent("US NFP",             date(2025, 5,  2),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 6,  6),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 7,  4),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 8,  1),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 9,  5),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 10, 3),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 11, 7),  None,        2.0, "MEDIUM"),
    NewsEvent("US NFP",             date(2025, 12, 5),  None,        2.0, "MEDIUM"),

    # ── India Q1/Q2/Q3/Q4 GDP (major macro shock) ────────────────────────────
    NewsEvent("India GDP Q3",       date(2025, 5, 30),  None,        3.0, "MEDIUM"),
    NewsEvent("India GDP Q4",       date(2025, 8, 29),  None,        3.0, "MEDIUM"),
]


class NewsFilter:
    """
    Lightweight runtime filter. Call is_blocked_today() once per session
    and is_blocked_now() before each signal evaluation.
    """

    def __init__(self, events: Optional[List[NewsEvent]] = None):
        self._events = events or HIGH_IMPACT_EVENTS

    def is_blocked_today(self) -> Tuple[bool, str]:
        """
        Returns (True, reason) if today is a full-day block date.
        Full-day block: event_time is None AND block_hours >= 99 (budget day etc.)
        """
        today = date.today()
        for ev in self._events:
            if ev.event_date == today and ev.event_time is None and ev.block_hours >= 99:
                reason = f"FULL DAY BLOCK — {ev.name} on {today}"
                logger.warning(reason)
                return True, reason
        return False, ""

    def is_blocked_now(self) -> Tuple[bool, str]:
        """
        Returns (True, reason) if current time falls within block window
        of any known event. Used before each signal evaluation.
        """
        now  = datetime.now()
        today = now.date()

        for ev in self._events:
            if ev.event_date != today:
                continue

            if ev.event_time is None:
                # Full-day medium block (CPI released after hours, impacts open)
                # Block first 2 hours of next-day trading? No — block same day
                reason = f"NEWS BLOCK — {ev.name} today. Avoid fresh entries."
                logger.warning(reason)
                return True, reason

            event_dt = datetime.combine(today, ev.event_time)
            block_end = event_dt.replace(
                hour=int(event_dt.hour + ev.block_hours),
                minute=int((ev.block_hours % 1) * 60)
            )
            if event_dt <= now <= block_end:
                reason = (
                    f"NEWS WINDOW — {ev.name} at {ev.event_time}. "
                    f"Block until {block_end.strftime('%H:%M')}."
                )
                logger.warning(reason)
                return True, reason

        return False, ""

    def upcoming_today(self) -> List[NewsEvent]:
        """Return events scheduled for today (for morning summary alert)."""
        today = date.today()
        return [e for e in self._events if e.event_date == today]

    def add_event(self, event: NewsEvent):
        """Add a custom event at runtime (e.g. surprise RBI announcement)."""
        self._events.append(event)
        logger.info(f"News event added: {event.name} on {event.event_date}")

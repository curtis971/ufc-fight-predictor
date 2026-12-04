"""How fresh the app's data is, and how long ago each fighter last fought.

All functions take the dates they compare ("today", the "Stats as of" date), so
nothing here depends on the computer's clock and tests can use fixed dates.
A fighter can't have a known fight after the data's end date, so nothing is ever
said about fights after it.
"""

import datetime as dt

import pandas as pd

STALE_DAYS = 21                 # older than 3 weeks: newer fights aren't in the ratings
LAYOFF_MONTHS = 18
STALE_NOTE = "Data is more than 3 weeks old: newer fights are not in the ratings. Run the refresh."
LAYOFF_NOTE = "long layoff: rating less certain"


def _date(d) -> dt.date:
    return pd.Timestamp(d).date()


def days_old(data_end, today) -> int:
    return (_date(today) - _date(data_end)).days


def freshness_text(data_end, today) -> str:
    """'Data up to 21 Nov 2026 (8 days ago)'."""
    d, n = _date(data_end), days_old(data_end, today)
    ago = "today" if n == 0 else "1 day ago" if n == 1 else f"{n} days ago"
    return f"Data up to {d.day} {d:%b %Y} ({ago})"


def is_stale(data_end, today, limit: int = STALE_DAYS) -> bool:
    """More than `limit` days between the data's last fight and today."""
    return days_old(data_end, today) > limit


def last_fought_text(last_fight) -> str:
    if last_fight is None or pd.isna(last_fight):
        return "no earlier UFC fight"
    d = _date(last_fight)
    return f"last fought {d.day} {d:%b %Y}"


def long_layoff(last_fight, as_of, months: int = LAYOFF_MONTHS) -> bool:
    """True if the last fight was more than `months` months before `as_of`."""
    if last_fight is None or pd.isna(last_fight):
        return False
    return pd.Timestamp(last_fight) + pd.DateOffset(months=months) < pd.Timestamp(as_of)

"""Data freshness and layoff flags (src/freshness.py). Fixed dates only, never today's.

Run from the project folder:  python -m pytest tests/test_freshness.py
"""

import datetime as dt

import pandas as pd
import pytest

from src import freshness as fr

END = pd.Timestamp("2026-11-21")


@pytest.mark.parametrize("today, days, text", [
    (dt.date(2026, 11, 21), 0, "Data up to 21 Nov 2026 (today)"),
    (dt.date(2026, 11, 22), 1, "Data up to 21 Nov 2026 (1 day ago)"),
    (dt.date(2026, 11, 29), 8, "Data up to 21 Nov 2026 (8 days ago)"),
    (dt.date(2027, 1, 1), 41, "Data up to 21 Nov 2026 (41 days ago)"),
    (dt.date(2028, 11, 21), 731, "Data up to 21 Nov 2026 (731 days ago)"),      # across a leap year
])
def test_day_maths_and_text(today, days, text):
    assert fr.days_old(END, today) == days
    assert fr.freshness_text(END, today) == text


def test_21_day_threshold():
    assert not fr.is_stale(END, dt.date(2026, 12, 12))      # exactly 21 days: not yet stale
    assert fr.is_stale(END, dt.date(2026, 12, 13))          # 22 days
    assert fr.STALE_NOTE == ("Data is more than 3 weeks old: newer fights are not in the ratings. "
                             "Run the refresh.")


def test_layoff_flag_over_18_months():
    last = pd.Timestamp("2025-05-20")
    assert not fr.long_layoff(last, dt.date(2026, 11, 20))  # 18 months to the day: not over
    assert fr.long_layoff(last, dt.date(2026, 11, 21))      # one day more
    assert not fr.long_layoff(pd.Timestamp("2026-10-01"), dt.date(2026, 11, 29))
    assert not fr.long_layoff(None, dt.date(2026, 11, 29)) and not fr.long_layoff(pd.NaT, dt.date(2026, 11, 29))
    assert fr.LAYOFF_NOTE == "long layoff: rating less certain"


def test_last_fought_text():
    assert fr.last_fought_text(pd.Timestamp("2026-08-15")) == "last fought 15 Aug 2026"
    assert fr.last_fought_text(pd.NaT) == "no earlier UFC fight"


@pytest.mark.needs_data
def test_app_shows_freshness_on_the_predict_tab_and_in_every_footer(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    for tab in at.tabs:
        assert any(c.value.startswith("Data up to ") for c in tab.caption), tab.label
    assert any(c.value.startswith("last fought ") for c in at.tabs[0].caption)

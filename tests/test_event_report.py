"""The shareable event report: self-contained HTML with every fight and the real tier numbers.

Run from the project folder:  python -m pytest tests/test_event_report.py
"""

import datetime as dt
import re

import pandas as pd
import pytest

from src import event_report as er
from src import fight_card as fc
from src import scorecard


def card(names=(("Ann Alpha", "Bea Beta"), ("Cat <Gamma>", "Dee & Delta"), ("Eve Eps", "Fay Zeta"))):
    rows = []
    for i, (a, b) in enumerate(names, start=1):
        p = 0.5 + 0.08 * i
        rows.append({"Fight #": i, "Fighter A": a, "Fighter B": b, "A win chance": p, "B win chance": 1 - p,
                     "Range (A / B)": f"{p - 0.02:.0%}–{p + 0.02:.0%} / {0.98 - p:.0%}–{1.02 - p:.0%}",
                     "Pick": a, "Confidence": fc.confidence(p), "Goes the distance": 0.5,
                     "Flags": "less reliable (little data)" if i == 2 else ""})
    return fc.card_table(rows)


@pytest.fixture(scope="module")
def report():
    track = er.load_track_record()
    return er.build(card(), "UFC Test Night: Alpha vs. Beta", dt.date(2026, 12, 5), pd.Timestamp("2026-11-21"),
                    track), track


def test_self_contained(report):
    page, _ = report
    assert "<script" not in page.lower()
    assert not re.search(r"(https?:|//[a-z0-9.-]+\.[a-z]{2,}/|src=|href=|@import|url\()", page, re.IGNORECASE)
    assert "@page{size:A4" in page and "@media print" in page


def test_every_fight_is_listed_and_names_are_escaped(report):
    page, _ = report
    for a, b in (("Ann Alpha", "Bea Beta"), ("Cat &lt;Gamma&gt;", "Dee &amp; Delta"), ("Eve Eps", "Fay Zeta")):
        assert f"<td>{a}</td><td>{b}</td>" in page
    assert "<Gamma>" not in page
    assert page.count("<tr><td class=num>") == 3
    assert "UFC Test Night: Alpha vs. Beta" in page and "Event date 5 Dec 2026" in page
    assert "Data up to 21 Nov 2026" in page


@pytest.mark.needs_data
def test_tier_numbers_equal_the_report_files(report):
    page, track = report
    p = pd.read_csv(er.WALK_FORWARD_PREDICTIONS)
    tiers = scorecard.tier_table(scorecard.favourite_view(p["p_a"], p["a_won"]))
    pd.testing.assert_frame_equal(track["tiers"], tiers)
    for r in tiers.itertuples():
        row = (f"<td class=num>{r.fights:,}</td><td class=num>{r.accuracy:.1%}</td>"
               f"<td class=num>{r.low:.1%} – {r.high:.1%}</td>")
        assert row in page
    wf = track["wf"]
    assert f"won {wf['accuracy']:.1%} of {wf['fights']:,} fights" in page


def test_honest_note_and_tier_explanation(report):
    page, _ = report
    assert "not betting advice; coin-flip picks are coin flips" in page
    assert "<b>coin flip</b> under 55%, <b>lean</b> 55–65%,\n<b>strong</b> over 65%" in page


def test_works_without_the_predictions_file(tmp_path):
    track = er.load_track_record(pred_path=tmp_path / "missing.csv")
    page = er.build(card(), "", dt.date(2026, 12, 5), "2026-11-21", track)
    assert track["tiers"] is None and "<h1>Fight card</h1>" in page and "run python src/evaluate.py" in page


@pytest.mark.needs_data
def test_app_offers_the_report_download(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.features import load_processed
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "p.csv"))
    fights, fighters = load_processed()
    _, _, sample = fc.sample_card(fights, fighters.set_index("fighter_id")["name"])
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    next(t for t in at.text_area if t.label == "Matchups, one per line").set_value(sample).run()
    assert not at.exception, at.exception
    labels = [b.label for b in at.get("download_button")]
    assert "Download event report" in labels
    assert not (tmp_path / "p.csv").exists()

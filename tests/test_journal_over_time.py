"""Journal over time: running accuracy with a Wilson band, and your hit rate by tier.

Synthetic temporary journals only (UFC_JOURNAL_PATH); the real journal is never touched.
Run from the project folder:  python -m pytest tests/test_journal_over_time.py
"""

import numpy as np
import pandas as pd
import pytest

from src import journal
from src import scorecard as sc


def make_log(rows):
    """rows: (fight_date, p_a, winner) with winner 'A', 'B', 'draw' or '' (pending)."""
    out = []
    for i, (date, p, w) in enumerate(rows):
        a, b = f"A{i}", f"B{i}"
        out.append({"saved_at": f"2026-01-01T00:00:{i:02d}", "fighter_a": a, "fighter_b": b, "fight_date": date,
                    "p_a": p, "p_b": round(1 - p, 4), "model_version": "v1",
                    "actual_winner": {"A": a, "B": b, "draw": journal.DRAW, "": ""}[w]})
    return pd.DataFrame(out, columns=journal.COLUMNS)


ROWS = [("2030-01-10", 0.70, "A"), ("2030-01-10", 0.40, "A"), ("2030-01-10", 0.60, "draw"),
        ("2030-02-01", 0.80, "B"), ("2030-02-01", 0.55, ""), ("2030-03-05", 0.30, "B"),
        ("2030-03-05", 0.50, "A"), ("2030-01-20", 0.62, "A")]


def test_running_accuracy_equals_a_direct_calculation():
    log = make_log(ROWS)
    run = sc.running_accuracy(log)
    # Direct: scored rows only (draws and pending left out), favourite right = 1, 50% = 0.5.
    scored = [(d, p, w) for d, p, w in ROWS if w in ("A", "B")]
    for date in sorted({d for d, _, _ in scored}):
        upto = [(p, w) for d, p, w in scored if d <= date]
        right = sum(0.5 if p == 0.5 else float((p > 0.5) == (w == "A")) for p, w in upto)
        r = run[run["date"] == pd.Timestamp(date)].iloc[0]
        assert (r["fights"], r["correct"]) == (len(upto), right)
        assert r["accuracy"] == pytest.approx(right / len(upto))
        assert (r["low"], r["high"]) == pytest.approx(sc.wilson(right, len(upto)))
    assert run["date"].tolist() == [pd.Timestamp(d) for d in ("2030-01-10", "2030-01-20", "2030-02-01", "2030-03-05")]
    assert run["fights"].iloc[-1] == 6                       # 8 rows - 1 draw - 1 pending


def test_draws_and_pending_rows_are_excluded():
    only_draws = make_log([("2030-01-01", 0.7, "draw"), ("2030-01-02", 0.6, "")])
    assert sc.running_accuracy(only_draws).empty
    assert sc.hit_rate_by_tier(only_draws)["Scored"].tolist() == [0, 0, 0]


def test_tiers_follow_the_favourites_chance_at_save_time():
    # 0.30 for A = 70% for B: strong; 0.45 = 55% for B: lean; 0.52: coin flip; 0.65: lean; 0.66: strong.
    log = make_log([("2030-01-01", p, "A") for p in (0.30, 0.45, 0.52, 0.65, 0.66)])
    d = sc.journal_scored(log)
    assert d["tier"].tolist() == ["strong", "lean", "coin flip", "lean", "strong"]
    t = sc.hit_rate_by_tier(log, min_fights=1).set_index("Tier")
    assert t["Scored"].tolist() == [1, 2, 2]
    assert t["Right"].tolist() == ["1", "1", "1"]            # A won each time: right only when A was the pick


def test_too_few_to_say_under_10_per_tier():
    rng = np.random.default_rng(0)
    rows = [("2030-01-%02d" % (1 + i % 28), 0.75, "A" if rng.random() < 0.7 else "B") for i in range(12)]
    rows += [("2030-02-01", 0.6, "A")] * 3
    t = sc.hit_rate_by_tier(make_log(rows)).set_index("Tier")
    assert t.loc["strong (over 65%)", "Hit rate"] != sc.TOO_FEW_TIER
    assert t.loc["lean (55–65%)", "Hit rate"] == sc.TOO_FEW_TIER
    assert t.loc["coin flip (under 55%)", "Hit rate"] == sc.TOO_FEW_TIER


def _tab(tmp_path, monkeypatch, log):
    from streamlit.testing.v1 import AppTest
    path = tmp_path / "predictions.csv"
    journal.save(log, path)
    before = path.read_bytes()
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    assert path.read_bytes() == before
    return at.tabs[3]


def scored_rows(n):
    return [(f"2025-{1 + i // 28:02d}-{1 + i % 28:02d}", 0.7, "A" if i % 3 else "B") for i in range(n)]


@pytest.mark.needs_data
def test_app_below_10_shows_a_message_not_the_chart(tmp_path, monkeypatch):
    tab = _tab(tmp_path, monkeypatch, make_log(scored_rows(9)))
    assert any("The running chart appears from 10 scored predictions (you have 9)" in c.value for c in tab.caption)
    assert not any("Solid blue line" in c.value for c in tab.caption)


@pytest.mark.needs_data
def test_app_from_10_shows_the_chart_and_keeps_the_30_rule(tmp_path, monkeypatch):
    tab = _tab(tmp_path, monkeypatch, make_log(scored_rows(10)))
    assert any("Solid blue line" in c.value for c in tab.caption)
    assert [i.value for i in tab.info] == ["Too few scored predictions to judge (10 of 30 needed)"]
    hit = next(d.value for d in tab.dataframe if "Hit rate" in d.value.columns)
    assert hit.set_index("Tier").loc["strong (over 65%)", "Scored"] == 10

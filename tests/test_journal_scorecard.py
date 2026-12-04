"""Tests for the Journal scorecard. Each test writes a synthetic journal to a
temporary path (UFC_JOURNAL_PATH); the real data/predictions.csv is never touched.

Run from the project folder:  python -m pytest tests/test_journal_scorecard.py
"""

import pytest
import numpy as np
import pandas as pd

from src import journal
from src import scorecard as sc


def synthetic_journal(n_scored: int, n_other: int = 3, seed: int = 0) -> pd.DataFrame:
    """n_scored predictions with a winner, plus draws and not-yet-decided rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_scored + n_other):
        p = float(rng.uniform(0.2, 0.8))
        a, b = f"Test Fighter {2 * i}", f"Test Fighter {2 * i + 1}"
        if i < n_scored:
            winner = a if rng.random() < p else b
        else:
            winner = journal.DRAW if i % 2 else ""
        rows.append({"saved_at": "2026-01-01T00:00:00", "fighter_a": a, "fighter_b": b,
                     "fight_date": "2026-01-10", "p_a": round(p, 4), "p_b": round(1 - p, 4),
                     "model_version": "git test", "actual_winner": winner})
    return pd.DataFrame(rows, columns=journal.COLUMNS)


def test_journal_view_scores_the_same_fights_as_journal_score():
    log = synthetic_journal(12)
    v = sc.journal_view(log)
    assert len(v) == journal.score(log)["finished"] == 12
    assert (v["p_fav"] >= 0.5).all()


def test_journal_view_is_corner_neutral():
    log = synthetic_journal(20)
    swapped = log.rename(columns={"fighter_a": "fighter_b", "fighter_b": "fighter_a"}).assign(
        p_a=lambda d: (1 - d["p_a"]).round(4))
    pd.testing.assert_frame_equal(sc.journal_view(log).reset_index(drop=True),
                                  sc.journal_view(swapped).reset_index(drop=True), atol=1e-9)


def test_log_loss_verdict_wording():
    assert "better than a coin flip" in sc.log_loss_verdict(0.6, 0.64)
    assert "better than the model's walk-forward test" in sc.log_loss_verdict(0.6, 0.64)
    assert "no better than a coin flip" in sc.log_loss_verdict(0.7, 0.64)
    assert "worse than the model's" in sc.log_loss_verdict(0.7, 0.64)
    assert sc.too_few(7) == "Too few scored predictions to judge (7 of 30 needed)"


def _journal_tab(tmp_path, monkeypatch, log):
    from streamlit.testing.v1 import AppTest
    path = tmp_path / "predictions.csv"
    journal.save(log, path)
    before = path.read_bytes()
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    assert path.read_bytes() == before                  # viewing never changes the journal
    return at.tabs[3]


@pytest.mark.needs_data
def test_app_journal_below_30_shows_too_few_and_no_verdict(tmp_path, monkeypatch):
    tab = _journal_tab(tmp_path, monkeypatch, synthetic_journal(12))
    assert [i.value for i in tab.info] == ["Too few scored predictions to judge (12 of 30 needed)"]
    text = " ".join(m.value for m in tab.markdown)
    assert "Accuracy by confidence tier" in text
    assert "log loss (" not in text and "strong picks won" not in text      # no verdict
    assert any("Wilson" in c.value for c in tab.caption)
    assert [m.label for m in tab.metric][-3:] == ["Your log loss", "Coin flip", "Model's walk-forward test"]


@pytest.mark.needs_data
def test_app_journal_from_30_shows_the_verdict_and_calibration(tmp_path, monkeypatch):
    tab = _journal_tab(tmp_path, monkeypatch, synthetic_journal(30))
    assert not any("Too few" in i.value for i in tab.info)
    text = " ".join(m.value for m in tab.markdown)
    assert "Your scored predictions' log loss" in text
    assert "Calibration (your scored predictions)" in text

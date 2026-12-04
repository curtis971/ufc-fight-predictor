"""Tests for the prediction/explanation logic and an app smoke test.

Run from the project folder:  python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from src.features import PROCESSED, current_stats, load_processed
from src.predict import explain, intercept, load_model, low_data_reasons, matchup, top_factors_sentence


@pytest.fixture(scope="module")
def setup():
    fights, fighters = load_processed()
    stats = current_stats(fights, fighters, fights["date"].max() + pd.Timedelta(days=1)).set_index("fighter_id")
    return load_model(), stats


@pytest.mark.needs_data
def test_explanation_matches_model(setup):
    """Adding up the per-stat pushes must give exactly the model's own probability."""
    bundle, stats = setup
    rng = np.random.default_rng(1)
    for _ in range(25):
        ia, ib = rng.choice(len(stats), 2, replace=False)
        X = matchup(stats.iloc[ia], stats.iloc[ib], bundle["features"])
        p, table = explain(bundle, X)
        assert np.isclose(p, bundle["model"].predict_proba(X)[0, 1])
        assert np.isclose(table["push"].sum(), np.log(p / (1 - p)))


@pytest.mark.needs_data
def test_contributions_plus_intercept_equal_log_odds(setup):
    """Why-panel bars + intercept must equal the fitted model's own log-odds."""
    bundle, stats = setup
    rng = np.random.default_rng(2)
    for _ in range(25):
        ia, ib = rng.choice(len(stats), 2, replace=False)
        X = matchup(stats.iloc[ia], stats.iloc[ib], bundle["features"])
        _, table = explain(bundle, X)
        assert len(table) == len(bundle["features"])
        assert np.isclose(table["push"].sum() + intercept(bundle), bundle["model"].decision_function(X)[0])


def test_top_factors_sentence():
    table = pd.DataFrame({"feature": ["Glicko rating", "Reach", "Age"], "push": [0.5, -0.2, 0.1]})
    assert top_factors_sentence(table, "Ann", "Bea") == (
        "The biggest factors are glicko rating (favours Ann) and reach (favours Bea).")
    zero = table.assign(push=0.0)
    assert "even" in top_factors_sentence(zero, "Ann", "Bea")


def test_low_data_reasons():
    ok = pd.Series({"n_fights": 3, "days_since_last": 365})
    assert low_data_reasons(ok) == []
    few = pd.Series({"n_fights": 2, "days_since_last": 100})
    assert len(low_data_reasons(few)) == 1 and "2 prior UFC fights" in low_data_reasons(few)[0]
    both = pd.Series({"n_fights": 1, "days_since_last": 400})
    assert len(low_data_reasons(both)) == 2


@pytest.mark.needs_data
def test_swapping_fighters_swaps_probabilities(setup):
    bundle, stats = setup
    a, b = stats.iloc[10], stats.iloc[20]
    p_ab, _ = explain(bundle, matchup(a, b, bundle["features"]))
    p_ba, _ = explain(bundle, matchup(b, a, bundle["features"]))
    assert np.isclose(p_ab, 1 - p_ba)


@pytest.mark.needs_data
def test_app_runs(tmp_path, monkeypatch):
    """Start the Streamlit app headlessly and check it renders a prediction."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))  # never touch the real journal

    # Path is relative to this test file, so go up one folder to the project root.
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception, at.exception
    metrics = at.tabs[0].metric
    values = [m.value for m in metrics if m.label != "Goes the distance"]
    assert len(values) == 2
    assert sum(int(v.rstrip("%")) for v in values) in (99, 100, 101)  # rounding
    assert len(at.tabs) == 5

    # "How it might end": a goes-the-distance headline and the three method chances.
    assert any(h.value == "How it might end" for h in at.tabs[0].subheader)
    distance = next(m for m in metrics if m.label == "Goes the distance")
    line = next(m.value for m in at.tabs[0].markdown if m.value.startswith("**KO/TKO**"))
    parts = [int(x.split("** ")[1].rstrip("%")) for x in line.split("  ·  ")]
    assert len(parts) == 3 and sum(parts) in (99, 100, 101)
    assert distance.value == f"{parts[2]}%"
    assert any("not on who wins" in c.value for c in at.tabs[0].caption)
    next(s for s in at.selectbox if s.label == "Scheduled rounds").set_value(5).run()
    next(c for c in at.checkbox if c.label == "Title fight").check().run()
    assert not at.exception, at.exception


@pytest.mark.needs_data
def test_app_same_fighter_twice_warns_without_stopping_the_page(tmp_path, monkeypatch):
    """Picking one fighter as both A and B: a one-line warning, no prediction, and the
    Fight card, Fighters, Journal and model tabs still render."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    boxes = {s.label: s for s in at.selectbox}
    boxes["Fighter B"].set_value(boxes["Fighter A"].value).run()
    assert not at.exception, at.exception

    predict, card, fighters, journal_tab, perf = at.tabs
    assert [w.value for w in predict.warning] == [
        "Fighter A and Fighter B are the same fighter: pick two different fighters to see a prediction."]
    assert len(predict.metric) == 0                              # no prediction shown
    assert not any(b.label == "Save this prediction" for b in at.button)
    assert any(t.label == "Matchups, one per line" for t in card.text_area)
    assert [m.label for m in fighters.metric][:3] == ["Division (latest fight)", "UFC record (W-L-D)", "Glicko rating"]
    assert any("Rank" in d.value.columns for d in fighters.dataframe)   # the leaderboard
    assert any("No saved predictions yet" in i.value for i in journal_tab.info)
    assert any("Headline" in m.value for m in perf.markdown)


# ------------------------------------------------- app ("Stats as of") vs batch pipeline
def past_fights(n: int = 12) -> pd.DataFrame:
    """Recent past fights from features.csv (the batch pipeline) where both fighters
    have earlier UFC fights and neither fought twice that night."""
    feats = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    ok = (feats.r_n_fights > 0) & (feats.b_n_fights > 0) & feats.r_win.notna()
    long = pd.concat([feats[["date", "r_id"]].set_axis(["date", "fid"], axis=1),
                      feats[["date", "b_id"]].set_axis(["date", "fid"], axis=1)])
    twice = long[long.duplicated(keep=False)]
    for s in ("r", "b"):
        ok &= ~feats.set_index(["date", f"{s}_id"]).index.isin(twice.set_index(["date", "fid"]).index)
    recent = feats[ok & (feats.date >= "2024-01-01")]
    # A few whole fight nights, so each "Stats as of" date is built once.
    nights = recent.date.drop_duplicates().sample(4, random_state=3)
    return recent[recent.date.isin(nights)].groupby("date").head(n // 4)


@pytest.mark.needs_data
def test_app_prediction_equals_batch_prediction_for_past_fights(setup):
    """Stats as of a past fight's date -> the app's prediction must equal the batch
    pipeline's prediction for that fight (features.csv row + the same model), and
    the app's Glicko ratings must be the pre-fight ones from features.csv."""
    bundle, _ = setup
    fights, fighters = load_processed()
    cols = bundle["features"]
    sample = past_fights()
    assert len(sample) >= 8
    for date, night in sample.groupby("date"):
        stats = current_stats(fights, fighters, date).set_index("fighter_id")
        for row in night.itertuples():
            a, b = stats.loc[row.r_id], stats.loc[row.b_id]
            assert a["glicko"] == pytest.approx(row.r_glicko) and b["glicko"] == pytest.approx(row.b_glicko)
            X_app = matchup(a, b, cols)
            X_batch = pd.DataFrame([[getattr(row, c) for c in cols]], columns=cols, dtype=float)
            np.testing.assert_allclose(X_app.to_numpy(), X_batch.to_numpy(), rtol=1e-9, atol=1e-9)
            p_app, _ = explain(bundle, X_app)
            p_batch = bundle["model"].predict_proba(X_batch)[0, 1]
            assert p_app == pytest.approx(p_batch, abs=1e-12), row.fight_id


@pytest.mark.needs_data
def test_app_glicko_uses_only_fights_before_stats_date():
    """Changing results on or after the "Stats as of" date must not move anyone's rating."""
    fights, fighters = load_processed()
    as_of = pd.Timestamp("2025-03-01")
    before = current_stats(fights, fighters, as_of).set_index("fighter_id")["glicko"]
    later = fights.date >= as_of
    s = fights.copy()
    w = later & fights.winner_id.notna()
    s.loc[w, "winner_id"] = np.where(fights.loc[w, "winner_id"] == fights.loc[w, "r_id"],
                                     fights.loc[w, "b_id"], fights.loc[w, "r_id"])
    after = current_stats(s, fighters, as_of).set_index("fighter_id")["glicko"]
    pd.testing.assert_series_equal(before, after)
    assert before.notna().all()
    # ...but a later date does see them.
    moved = current_stats(s, fighters, as_of + pd.Timedelta(days=200)).set_index("fighter_id")["glicko"]
    assert not moved.reindex(before.index).equals(
        current_stats(fights, fighters, as_of + pd.Timedelta(days=200)).set_index("fighter_id")["glicko"]
        .reindex(before.index))


@pytest.mark.needs_data
def test_app_shows_batch_prediction_for_a_past_fight(setup, tmp_path, monkeypatch):
    """End to end: set the app's "Stats as of" to a past fight's date, pick its two
    fighters, and check the displayed percentages are the batch prediction's."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    bundle, _ = setup
    fights, fighters = load_processed()
    names = fighters.set_index("fighter_id")["name"]
    row = past_fights().iloc[0]
    p_batch = bundle["model"].predict_proba(pd.DataFrame([row[bundle["features"]]], dtype=float))[0, 1]

    at = AppTest.from_file("../app.py", default_timeout=180).run()
    at.sidebar.date_input[0].set_value(row["date"].date()).run()
    boxes = {s.label: s for s in at.selectbox}
    for label, fid in (("Fighter A", row["r_id"]), ("Fighter B", row["b_id"])):
        opts = [o for o in boxes[label].options if o.startswith(names[fid] + "  ·  ")]
        assert len(opts) == 1, (names[fid], opts)
        boxes[label].set_value(opts[0])
    at.run()
    assert not at.exception, at.exception
    assert [m.value for m in at.tabs[0].metric if m.label != "Goes the distance"] == [f"{p_batch:.0%}", f"{1 - p_batch:.0%}"]

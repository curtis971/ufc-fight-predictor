"""Error analysis (descriptive): grouping, small-group flags, reproducible bootstrap.

Synthetic data; the real report files are only read by the app test.
Run from the project folder:  python -m pytest tests/test_error_analysis.py
"""

import pytest
import numpy as np
import pandas as pd

from src import error_analysis as ea


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"f{i}" for i in range(n)]
    preds = pd.DataFrame({"date": pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 365 * 3, n), "D"),
                          "fight_id": ids, "fighter_a_id": "a", "fighter_b_id": "b",
                          "p_a": rng.uniform(0.2, 0.8, n), "a_won": rng.integers(0, 2, n)})
    classes = np.array(["Flyweight", "Lightweight", "Heavyweight", "Catch Weight",
                        "Ultimate Fighter 32 Middleweight Tournament"])
    features = pd.DataFrame({
        "fight_id": ids, "weight_class": classes[np.arange(n) % 5],
        "title_fight": (np.arange(n) % 10 == 0).astype(int),
        "r_n_fights": np.arange(n) % 9, "b_n_fights": (np.arange(n) * 7) % 11,
        "r_days_since_last": np.where(np.arange(n) % 13 == 0, np.nan, (np.arange(n) * 37) % 900),
        "b_days_since_last": np.where(np.arange(n) % 13 == 0, np.nan, 100.0)})
    fights = pd.DataFrame({"fight_id": ids, "method": np.where(np.arange(n) % 2 == 0, "KO/TKO",
                                                               "Decision - Unanimous")})
    return ea.add_groups(preds, features, fights), features


def test_group_helpers():
    assert [ea.experience_group(n) for n in (0, 2, 3, 5, 6, 20, np.nan)] == ["0-2", "0-2", "3-5", "3-5", "6+", "6+", "0-2"]
    assert ea.layoff_group(100, np.nan) == "under 6 months"
    assert ea.layoff_group(100, 200) == "6-18 months"
    assert ea.layoff_group(548, 10) == "6-18 months" and ea.layoff_group(549, 10) == "over 18 months"
    assert ea.layoff_group(np.nan, np.nan) == "both debuting"
    assert ea.ending_group("Decision - Split") == "decision" and ea.ending_group("Submission") == "finish"


def test_groups_are_counted_correctly():
    df, features = synthetic()
    table = ea.analyse(df, n_boot=50)
    count = table.set_index(["dimension", "group"])["fights"]
    n = len(df)
    assert count[("All test fights", "all")] == n
    for dim in ea.DIMENSIONS:                                     # every slice covers every fight once
        assert table.loc[table["dimension"] == dim, "fights"].sum() == n
    wg = count["Weight class group"]
    assert (wg["lighter"], wg["middle"], wg["heavy"], wg["other"]) == (n / 5, 2 * n / 5, n / 5, n / 5)
    assert count[("Title fight", "title fight")] == n / 10
    exp = np.minimum(features["r_n_fights"], features["b_n_fights"]).map(ea.experience_group)
    assert count[("Experience (fewer fights)", "6+")] == (exp == "6+").sum()
    assert count[("Layoff (longer of the two)", "both debuting")] == (np.arange(n) % 13 == 0).sum()
    assert count[("How it ended", "finish")] == n / 2


def test_small_groups_are_flagged():
    df, _ = synthetic()
    table = ea.analyse(df, n_boot=50)
    small = table[table["fights"] < 100]
    assert len(small) and (small["note"] == ea.TOO_FEW).all()
    assert (table.loc[table["fights"] >= 100, "note"] == "").all()
    shown = ea.display_table(table)
    assert (shown.loc[table["fights"] < 100, "Accuracy (95% interval)"] == ea.TOO_FEW).all()
    # Small groups never appear in the plain readings.
    for g in small["group"]:
        assert all(f" {g} (" not in s for s in ea.readings(table))


def test_bootstrap_is_reproducible_with_the_seed():
    rng = np.random.default_rng(3)
    p, y = rng.uniform(0.5, 0.9, 300), rng.integers(0, 2, 300).astype(float)
    a, b = ea.bootstrap(p, y, n_boot=500, seed=ea.SEED), ea.bootstrap(p, y, n_boot=500, seed=ea.SEED)
    assert a == b
    c = ea.bootstrap(p, y, n_boot=500, seed=1)
    assert c["accuracy"] == a["accuracy"] and (c["acc_low"], c["ll_high"]) != (a["acc_low"], a["ll_high"])
    assert a["acc_low"] <= a["accuracy"] <= a["acc_high"] and a["ll_low"] <= a["log_loss"] <= a["ll_high"]


def test_readings_only_claim_non_overlapping_differences():
    t = pd.DataFrame([
        {"dimension": "Year", "group": "2022", "log_loss": 0.70, "ll_low": 0.68, "ll_high": 0.72, "note": ""},
        {"dimension": "Year", "group": "2023", "log_loss": 0.60, "ll_low": 0.58, "ll_high": 0.62, "note": ""},
        {"dimension": "Title fight", "group": "title fight", "log_loss": 0.70, "ll_low": 0.60, "ll_high": 0.80,
         "note": ""},
        {"dimension": "Title fight", "group": "other fight", "log_loss": 0.63, "ll_low": 0.62, "ll_high": 0.64,
         "note": ""}])
    said = {s.split(":**")[0].strip("*"): s for s in ea.readings(t)}
    assert "2022 (0.700" in said["Year"] and "was harder than 2023" in said["Year"]
    assert "no clear difference" in said["Title fight"]


def test_report_has_the_warning(tmp_path):
    df, _ = synthetic()
    table = ea.analyse(df, n_boot=50)
    ea.write_report(table, tmp_path / "e.md", tmp_path / "e.csv")
    text = (tmp_path / "e.md").read_text(encoding="utf-8")
    assert ea.WARNING in text and "too few to say" in text
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "e.csv", keep_default_na=False, dtype={"group": str}).drop(
        columns="note"), table.drop(columns="note").astype({"group": str}), check_dtype=False)


@pytest.mark.needs_data
def test_app_shows_the_compact_table_and_warning():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    tab = at.tabs[4]
    assert any(h.value == "Where it is weaker (descriptive only)" for h in tab.subheader)
    assert any(ea.WARNING in w.value for w in tab.warning)
    shown = next(d.value for d in tab.dataframe if "Log loss (95% interval)" in d.value.columns)
    assert len(shown) == len(pd.read_csv(ea.REPORT_CSV))

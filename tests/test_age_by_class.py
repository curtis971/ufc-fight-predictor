"""Tests for the age x weight-class candidate (src/age_by_class.py). Synthetic data only.

Run from the project folder:  python -m pytest tests/test_age_by_class.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import age_by_class as abc
from src.train import FEATURE_COLS

DIVS = ["Flyweight", "Bantamweight", "Featherweight", "Women's Strawweight", "Women's Flyweight",
        "Women's Bantamweight", "Lightweight", "Welterweight", "Middleweight", "Light Heavyweight",
        "Heavyweight", "Women's Featherweight", "Other"]


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    df["weight_class"] = rng.choice(DIVS, n)
    df.loc[rng.integers(0, n, 30), "diff_age"] = np.nan
    heavy = df["weight_class"].map(abc.weight_group).eq("heavy")
    z = 0.8 * df["diff_glicko"] - np.where(heavy, 0.9, 0.3) * df["diff_age"].fillna(0)
    df["r_win"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    df["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 2000, n), unit="D")
    df["fight_id"] = [f"f{i}" for i in range(n)]
    return df


def test_group_mapping_matches_the_preregistration():
    text = Path("reports/preregistration_age_by_weight_class.md").read_text(encoding="utf-8")
    for group in ("lighter", "middle", "heavy"):
        row = re.search(rf"^\| {group} \| (.+) \|$", text, flags=re.M).group(1)
        listed = [d.strip() for d in row.split(",")]
        assert sorted(listed) == sorted(d for d, g in abc.GROUP_OF.items() if g == group), group
    for other in ("Other", "Women's Featherweight", "Catch Weight", "", None, np.nan):
        assert abc.weight_group(other) == "other"


def test_interaction_columns():
    df = synthetic(200)
    X = abc.with_interactions(df)
    assert list(X.columns) == abc.COLUMNS == FEATURE_COLS + ["diff_age_x_lighter", "diff_age_x_heavy",
                                                             "diff_age_x_other"]
    groups = df["weight_class"].map(abc.weight_group)
    known = df["diff_age"].notna()
    for g in abc.INTERACTED:
        col = X[f"diff_age_x_{g}"]
        assert np.allclose(col[known & (groups == g)], df.loc[known & (groups == g), "diff_age"])
        assert (col[known & (groups != g)] == 0).all()
        assert col[~known].isna().all()                         # unknown age stays unknown


def test_corner_swap_gives_the_other_side_exactly():
    df = synthetic()
    predict = abc.fit(df)
    swapped = df.copy()
    swapped[FEATURE_COLS] = -swapped[FEATURE_COLS]
    assert np.allclose(predict(swapped), 1 - predict(df), atol=1e-12)


def test_walk_forward_candidate_only_sees_earlier_fights():
    import src.evaluate as ev
    df = synthetic(3000)
    df["date"] = pd.Timestamp("2015-01-01") + pd.to_timedelta(np.arange(3000) * 1.0, unit="D")
    seen = []
    pred = ev.walk_forward(lambda train: (seen.append(train), abc.fit(train))[1], df)
    for (year, start, _, _), train in zip(ev.folds(df), seen):
        assert train["date"].max() < start
        assert set(pred[pred.fold == year].fight_id).isdisjoint(train.fight_id)


def test_descriptive_finds_the_planted_heavier_age_effect():
    df = synthetic(4000, seed=1)
    d = abc.descriptive(df, n_boot=30, seed=3).set_index("group")
    assert d["fights"].sum() == len(df)
    assert d.loc["heavy", "weight"] < d.loc["middle", "weight"] < 0     # planted: -0.9 vs -0.3 per SD
    assert (d["low"] <= d["weight"]).all() and (d["weight"] <= d["high"]).all()


def test_strict_rule_is_used():
    assert abc.fit.min_year_wins == 4 == abc.MIN_YEAR_WINS

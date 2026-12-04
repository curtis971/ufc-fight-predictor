"""Leakage, corner-neutrality and formula tests for the rating variants in
src/elo_variants.py (including elo_k64, the old Elo model), and their harness candidates.

Run from the project folder:  python -m pytest
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src.elo_variants import (
    GLICKO_C, RATING_COL, RD_START, SIDE_COLS, SOURCES, VARIANTS, debut_k, decay_rating, glicko_update,
    inflate_rd, variant_columns, variant_features, variant_ratings,
)
from src.features import ELO_K, elo_ratings, glicko_ratings, load_processed

ALL = list(VARIANTS)
DIFFS = variant_columns(ALL)
SIDES = [f"{s}_{c}" for s in ("r", "b") for v in SOURCES for c in SIDE_COLS[v]]
ELO_V1_DATA_END = "2026-08-08"   # last fight date in the data of tag model-elo-v1


def saved_metrics() -> dict:
    """models/metrics.json as train.py wrote it."""
    return json.loads((ev.MODELS / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    fights, _ = load_processed()
    return fights, variant_features(fights, ALL).merge(fights[["fight_id", "date", "r_id", "b_id"]],
                                                       on="fight_id")


def _past_unchanged(original, rebuilt, ids):
    pd.testing.assert_frame_equal(original.set_index("fight_id").loc[ids, SIDES + DIFFS],
                                  rebuilt.set_index("fight_id").loc[ids, SIDES + DIFFS])


# --------------------------------------------------------------------- formulas
def test_formulas():
    assert debut_k(0) == 2 * ELO_K
    assert debut_k(3) == pytest.approx(ELO_K * 1.5)
    assert debut_k(30) == pytest.approx(ELO_K * (1 + 1 / 11))

    assert decay_rating(1700, 365) == 1700
    assert decay_rating(1700, 729) == 1700           # one full year: nothing beyond the first
    assert decay_rating(1700, 730) == pytest.approx(1680)   # 10% of the way back
    assert decay_rating(1300, 3 * 365) == pytest.approx(1500 - 200 * 0.81)

    assert inflate_rd(50, 5 * 365.25) == pytest.approx(350)
    assert inflate_rd(100, 365.25) == pytest.approx(math.sqrt(100 ** 2 + GLICKO_C ** 2))
    assert inflate_rd(340, 3000) == RD_START


def test_glicko_matches_glickman_example():
    """Glickman (1999) worked example: 1500/200 beats 1400/30, loses to 1550/100 and 1700/300."""
    r, rd = glicko_update(1500, 200, [(1400, 30, 1), (1550, 100, 0), (1700, 300, 0)])
    assert r == pytest.approx(1464, abs=0.5)
    assert rd == pytest.approx(151.4, abs=0.2)


@pytest.mark.needs_data
def test_engine_with_plain_k_matches_baseline_elo(data):
    """margin_k only differs from the baseline Elo on finishes: on data with no
    finishes it must reproduce features.elo_ratings exactly."""
    fights, _ = data
    no_finish = fights.assign(method="Decision - Unanimous")
    got = variant_ratings(no_finish, "margin_k")["elo_margin"]
    want = elo_ratings(no_finish)[0].reindex(got.index)
    assert np.allclose(got.to_numpy(), want.to_numpy())


def test_small_history_by_hand():
    d = pd.Timestamp
    fights = pd.DataFrame({
        "fight_id": ["f1", "f2", "f3"], "date": [d("2010-01-01"), d("2010-01-01"), d("2013-06-01")],
        "r_id": ["A", "A", "A"], "b_id": ["B", "C", "B"], "winner_id": ["A", "A", "B"],
        "result_status": ["win", "win", "win"], "method": ["KO/TKO", "Decision - Split", "Submission"],
    })
    m = variant_ratings(fights, "margin_k")["elo_margin"]
    assert m[("A", d("2010-01-01"))] == 1500 and m[("C", d("2010-01-01"))] == 1500
    assert m[("A", d("2013-06-01"))] == pytest.approx(1500 + 80 * 0.5 + 64 * 0.5)  # pre-night both

    k = variant_ratings(fights, "debut_k")["elo_debut"]
    assert k[("B", d("2013-06-01"))] == pytest.approx(1500 - 128 * 0.5)
    assert k[("A", d("2013-06-01"))] == pytest.approx(1500 + 2 * 128 * 0.5)  # n=0 for both bouts

    dec = variant_ratings(fights, "decay")["elo_decay"]
    after = 1500 + 64
    days = (d("2013-06-01") - d("2010-01-01")).days  # 1247 -> 3 full years, 2 beyond the first
    assert dec[("A", d("2013-06-01"))] == pytest.approx(1500 + (after - 1500) * 0.9 ** 2)
    assert days // 365 == 3

    u = variant_ratings(fights, "uncertainty")
    assert u.loc[("A", d("2010-01-01")), "glicko_rd"] == RD_START
    assert u.loc[("A", d("2010-01-01")), "glicko_debut"] == 1
    assert u.loc[("A", d("2013-06-01")), "glicko_debut"] == 0
    r_a, rd_a = glicko_update(1500, 350, [(1500, 350, 1), (1500, 350, 1)])
    assert u.loc[("A", d("2013-06-01")), "glicko"] == pytest.approx(r_a)
    assert u.loc[("A", d("2013-06-01")), "glicko_rd"] == pytest.approx(inflate_rd(rd_a, days))


def test_round2_by_hand():
    d = pd.Timestamp
    fights = pd.DataFrame({
        "fight_id": ["f1", "f2", "f3"], "date": [d("2010-01-01"), d("2010-01-01"), d("2011-01-01")],
        "r_id": ["A", "A", "A"], "b_id": ["B", "C", "B"], "winner_id": ["A", "A", "B"],
        "result_status": ["win", "win", "win"], "method": ["KO/TKO", "Decision - Split", "Submission"],
    })
    k = variant_ratings(fights, "debut_margin_k")["elo_debut_margin"]
    # Both debuts (K = 128): finish x 80/64 = 160, decision 128; E = 0.5 for all pre-night.
    assert k[("A", d("2011-01-01"))] == pytest.approx(1500 + 160 * 0.5 + 128 * 0.5)
    assert k[("B", d("2011-01-01"))] == pytest.approx(1500 - 160 * 0.5)

    g = variant_features(fights, ["glicko_only", "elo_plus_rd", "uncertainty"]).set_index("fight_id")
    u = variant_ratings(fights, "uncertainty")
    assert g.loc["f3", "diff_glicko"] == pytest.approx(u.loc[("A", d("2011-01-01")), "glicko"]
                                                       - u.loc[("B", d("2011-01-01")), "glicko"])
    assert g.loc["f3", "diff_glicko_rd"] != 0 and (g.loc[["f1", "f2"], "diff_glicko_rd"] == 0).all()


def test_round2_columns():
    assert VARIANTS["glicko_only"] == ["diff_glicko"] == [RATING_COL]
    assert VARIANTS["elo_plus_rd"] == ["diff_elo", "diff_glicko_rd"] and VARIANTS["k64"] == ["diff_elo"]
    assert variant_columns(["uncertainty", "glicko_only", "elo_plus_rd"]) == [
        "diff_glicko", "diff_glicko_rd", "diff_elo"]
    with pytest.raises(ValueError):
        variant_features(pd.DataFrame(columns=["fight_id", "date", "r_id", "b_id"]), ["nope"])


@pytest.mark.slow
@pytest.mark.needs_data
def test_elo_plus_rd_inputs_leakage_and_corner_safe(data):
    """elo_plus_rd's two inputs: the old Elo (features.elo_ratings, K = 64) and the RD diff."""
    fights, g = data

    def inputs(f):
        pre = elo_ratings(f)[0]
        v = variant_features(f, ["elo_plus_rd"]).set_index("fight_id")
        out = f[["fight_id"]].copy()
        out["diff_elo"] = (pre.reindex(pd.MultiIndex.from_arrays([f.r_id, f.date])).to_numpy()
                           - pre.reindex(pd.MultiIndex.from_arrays([f.b_id, f.date])).to_numpy())
        out = out.set_index("fight_id")
        assert np.allclose(v.loc[out.index, "diff_elo"], out["diff_elo"])  # variant run = features.elo_ratings
        return out.join(v[["diff_glicko_rd"]])

    full = inputs(fights)
    cols = ["diff_elo", "diff_glicko_rd"]
    assert np.allclose(full["diff_glicko_rd"], g.set_index("fight_id").loc[full.index, "diff_glicko_rd"])
    cutoff = pd.Timestamp(np.sort(fights.date.unique())[len(fights.date.unique()) // 2])
    kept = fights[fights.date <= cutoff]
    pd.testing.assert_frame_equal(full.loc[kept.fight_id, cols], inputs(kept).loc[kept.fight_id, cols])
    swapped = fights.rename(columns=lambda c: "b_" + c[2:] if c.startswith("r_")
                            else "r_" + c[2:] if c.startswith("b_") else c)
    sw = inputs(swapped).loc[full.index]
    for c in cols:
        assert np.allclose(sw[c], -full[c]), c


# ----------------------------------------------------------------------- leakage
@pytest.mark.needs_data
def test_same_night_bouts_use_pre_night_ratings(data):
    fights, g = data
    long = pd.concat([g[["date", "r_id", *[f"r_{c}" for v in SOURCES for c in SIDE_COLS[v]]]]
                      .set_axis(["date", "fid", *[c for v in SOURCES for c in SIDE_COLS[v]]], axis=1),
                      g[["date", "b_id", *[f"b_{c}" for v in SOURCES for c in SIDE_COLS[v]]]]
                      .set_axis(["date", "fid", *[c for v in SOURCES for c in SIDE_COLS[v]]], axis=1)])
    multi = long[long.duplicated(["fid", "date"], keep=False)]
    assert len(multi) > 0
    spread = multi.groupby(["fid", "date"]).nunique(dropna=False).max()
    assert (spread <= 1).all(), spread[spread > 1]


@pytest.mark.slow
@pytest.mark.needs_data
def test_removing_later_fights_does_not_change_the_past(data):
    fights, g = data
    dates = np.sort(fights.date.unique())
    for cutoff in (pd.Timestamp(dates[len(dates) // 3]), pd.Timestamp(dates[-40])):
        kept = fights[fights.date <= cutoff]
        _past_unchanged(g, variant_features(kept, ALL), kept.fight_id)


@pytest.mark.slow
@pytest.mark.needs_data
def test_altering_later_fights_does_not_change_the_past(data):
    fights, g = data
    dates = np.sort(fights.date.unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])
    future = (fights.date >= cutoff).to_numpy()   # includes the cutoff night itself
    rng = np.random.default_rng(2)

    s = fights.copy()
    w = future & fights.winner_id.notna().to_numpy()
    s.loc[w, "winner_id"] = np.where(fights.loc[w, "winner_id"] == fights.loc[w, "r_id"],
                                     fights.loc[w, "b_id"], fights.loc[w, "r_id"])
    s.loc[future, "method"] = rng.choice(["KO/TKO", "Submission", "Decision - Unanimous"], future.sum())
    pick = future & (rng.random(len(s)) < 0.2)
    s.loc[pick, "winner_id"] = np.nan
    s.loc[pick, "result_status"] = rng.choice(["draw", "no_contest"], size=pick.sum())
    s.loc[future, "date"] = s.loc[future, "date"] + pd.to_timedelta(rng.integers(0, 400, future.sum()), "D")
    rebuilt = variant_features(s, ALL)
    _past_unchanged(g, rebuilt, g.fight_id[(g.date < cutoff).to_numpy()])

    # The cutoff night's own results must not change that night's ratings.
    on = fights.date == cutoff
    s2 = fights.copy()
    s2.loc[on, "winner_id"] = np.where(fights.loc[on, "winner_id"] == fights.loc[on, "r_id"],
                                       fights.loc[on, "b_id"], fights.loc[on, "r_id"])
    s2.loc[on, "method"] = "KO/TKO"
    _past_unchanged(g, variant_features(s2, ALL), fights.fight_id[on])

    # Not trivially passing: later fights SHOULD change, for every variant.
    later = g.fight_id[(g.date > cutoff).to_numpy()]
    a, b = g.set_index("fight_id").loc[later], rebuilt.set_index("fight_id").loc[later]
    for col in DIFFS:
        assert not np.allclose(a[col], b[col]), col


# ------------------------------------------------------------- corner neutrality
@pytest.mark.needs_data
def test_corner_neutral(data):
    fights, g = data
    swapped = fights.rename(columns=lambda c: "b_" + c[2:] if c.startswith("r_")
                            else "r_" + c[2:] if c.startswith("b_") else c)
    swapped["r_win"] = 1 - fights["r_win"]
    rebuilt = variant_features(swapped, ALL).set_index("fight_id").loc[g.fight_id]
    orig = g.set_index("fight_id")
    for col in DIFFS:
        assert np.allclose(rebuilt[col], -orig[col]), col
        assert orig[col].notna().all(), f"{col} has blanks"
    for c in (c for v in SOURCES for c in SIDE_COLS[v]):
        pd.testing.assert_series_equal(rebuilt[f"r_{c}"], orig[f"b_{c}"], check_names=False)


@pytest.mark.needs_data
def test_rd_difference_zero_for_debuts(data):
    _, g = data
    either = (g.r_glicko_debut == 1) | (g.b_glicko_debut == 1)
    assert either.any() and (~either).any()
    assert (g.loc[either, "diff_glicko_rd"] == 0).all()
    assert (g.loc[g.r_glicko_debut == 1, "r_glicko_rd"] == RD_START).all()
    assert (g.loc[~either, "diff_glicko_rd"] != 0).any()


# ------------------------------------------------------------------ harness side
@pytest.fixture(scope="module")
def df_elo():
    return ev.load_data(elo_variants=ALL)


@pytest.mark.needs_data
def test_baseline_unchanged_with_variant_columns(df_elo):
    got = ev.old_split_check(df_elo)
    want = ev.old_split_expected()
    assert got["test_fights"] == want["test_fights"] == saved_metrics()["test_fights"]
    for k in ("accuracy", "log_loss", "brier"):
        assert got[k] == pytest.approx(want[k], abs=1e-9), k


@pytest.mark.needs_data
def test_variant_glicko_is_the_feature_glicko(df_elo):
    """The harness's Glicko (variant run) and the model's Glicko (features.csv) are one engine."""
    fights, _ = load_processed()
    pd.testing.assert_frame_equal(variant_ratings(fights, "uncertainty"), glicko_ratings(fights)[0])
    feats = pd.read_csv(ev.PROCESSED / "features.csv", usecols=["fight_id", "diff_glicko"])
    g = variant_features(fights, ["glicko_only"]).merge(feats, on="fight_id", suffixes=("", "_csv"))
    assert np.allclose(g["diff_glicko"], g["diff_glicko_csv"])


@pytest.mark.needs_data
def test_elo_k64_reproduces_old_model(df_elo):
    """elo_k64 is the previous baseline (tag model-elo-v1): same inputs and the same
    single-split result as its metrics.json (64.85% / 0.6320 / 0.2209), on the data
    that model had (fights up to 8 Aug 2026; later refreshes don't change those rows)."""
    import src.train as tr
    cand = ev.resolve("elo_k64")
    assert sorted(cand.columns) == sorted(c if c != "diff_glicko" else "diff_elo" for c in tr.FEATURE_COLS)
    old = df_elo[df_elo["date"] <= ELO_V1_DATA_END]
    start = old["date"].max() - pd.DateOffset(years=tr.TEST_YEARS)
    train, test = old[old.date < start], old[old.date >= start]
    got = tr.scores(test["r_win"].to_numpy(int), cand(train)(test))
    assert len(test) == 1027
    assert got["accuracy"] == pytest.approx(0.6484907497565725, abs=1e-9)
    assert got["log_loss"] == pytest.approx(0.6319592931650762, abs=1e-7)
    assert got["brier"] == pytest.approx(0.2208939991159059, abs=1e-7)


@pytest.mark.parametrize("variant", ALL)
@pytest.mark.needs_data
def test_variant_candidate_replaces_rating_and_is_corner_neutral(df_elo, variant):
    cand = ev.resolve(f"elo_{variant}")
    assert (RATING_COL in cand.columns) == (RATING_COL in VARIANTS[variant])
    assert set(VARIANTS[variant]) <= set(cand.columns)
    assert len(cand.columns) == len(ev.FEATURE_COLS) - 1 + len(VARIANTS[variant])
    assert cand.min_year_wins == 4
    start = pd.Timestamp("2025-01-01")
    predict = cand(df_elo[df_elo.date < start])
    X = df_elo[df_elo.date >= start][cand.columns]
    assert np.allclose(predict(-X), 1 - predict(X))
    assert np.allclose(predict(pd.DataFrame(0.0, index=[0], columns=cand.columns)), 0.5)


def test_year_wins_rule():
    b = pd.DataFrame({"log_loss": [0.6, 0.6, 0.6, 0.6, 0.6, 0.6]}, index=[1, 2, 3, 4, 5, "pooled"])
    c = pd.DataFrame({"log_loss": [0.5, 0.5, 0.5, 0.7, 0.6, 0.5]}, index=[1, 2, 3, 4, 5, "pooled"])
    assert ev.year_wins(b, c) == 3   # a tie is not a win

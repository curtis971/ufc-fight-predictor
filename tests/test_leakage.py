"""Leakage tests: features may only use fights from EARLIER dates.

Run from the project folder:  python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from src.features import (
    ELO_K, ELO_START, FEATURES, GLICKO_START, RD_START, build_features, elo_ratings, glicko_update, inflate_rd,
    load_processed,
)

FEATURE_COLS = [f"{s}_{f}" for s in ("r", "b") for f in FEATURES] + \
               [f"diff_{f}" for f in FEATURES] + ["diff_stance_edge"]


@pytest.fixture(scope="module")
def data():
    fights, fighters = load_processed()
    return fights, fighters, build_features(fights, fighters)


def brute_force(fights: pd.DataFrame, fighter_id: str, date: pd.Timestamp) -> dict:
    """The slow, obvious way: look only at this fighter's fights before `date`."""
    prior = fights[((fights.r_id == fighter_id) | (fights.b_id == fighter_id)) & (fights.date < date)]
    is_r = (prior.r_id == fighter_id).to_numpy()

    def mine(stat):
        return np.where(is_r, prior[f"r_{stat}"], prior[f"b_{stat}"])

    def theirs(stat):
        return np.where(is_r, prior[f"b_{stat}"], prior[f"r_{stat}"])

    won = (prior.winner_id == fighter_id).to_numpy()
    lost = (prior.winner_id.notna() & (prior.winner_id != fighter_id)).to_numpy()
    has = prior.has_stats.to_numpy(bool)
    minutes = prior.seconds_fought.to_numpy()[has].sum() / 60
    opp_landed, opp_atmp = theirs("sig_landed")[has].sum(), theirs("sig_atmp")[has].sum()
    opp_td, opp_td_atmp = theirs("td_success")[has].sum(), theirs("td_atmp")[has].sum()

    # Streak: walk through fights in date order (wins before a loss on the same night).
    order = np.lexsort((lost, prior.date.to_numpy()))
    s = 0
    for w, l in zip(won[order], lost[order]):
        if w:
            s = s + 1 if s >= 0 else 1
        elif l:
            s = s - 1 if s <= 0 else -1

    nan = float("nan")
    return {
        "n_fights": len(prior),
        "win_rate": won.sum() / (won.sum() + lost.sum()) if (won.sum() + lost.sum()) else nan,
        "streak": s,
        "days_since_last": (date - prior.date.max()).days if len(prior) else nan,
        "slpm": mine("sig_landed")[has].sum() / minutes if minutes else nan,
        "str_def": 1 - opp_landed / opp_atmp if opp_atmp else nan,
        "td_def": 1 - opp_td / opp_td_atmp if opp_td_atmp else nan,
    }


@pytest.mark.needs_data
def test_matches_brute_force(data):
    fights, _, feats = data
    sample = feats.sample(50, random_state=42)
    # Add fights where a fighter fought more than once that night (early tournaments).
    long = pd.concat([feats[["fight_id", "date", "r_id"]].rename(columns={"r_id": "fid"}),
                      feats[["fight_id", "date", "b_id"]].rename(columns={"b_id": "fid"})])
    same_night = long[long.duplicated(["fid", "date"], keep=False)].fight_id.unique()
    assert len(same_night) > 0, "expected some same-night tournament fights"
    sample = pd.concat([sample, feats[feats.fight_id.isin(same_night[:10])]])

    for _, row in sample.iterrows():
        for side in ("r", "b"):
            expected = brute_force(fights, row[f"{side}_id"], row["date"])
            for name, want in expected.items():
                got = row[f"{side}_{name}"]
                assert np.isclose(got, want, equal_nan=True), (
                    f"{row.fight_id} {side}_{name}: features.py={got}, brute force={want}")


def brute_force_elo(fights: pd.DataFrame, fighter_id: str, date: pd.Timestamp) -> float:
    """Replay every fight BEFORE `date`, one night at a time, and return the rating."""
    ratings: dict = {}
    earlier = fights[fights.date < date]
    for night in np.sort(earlier.date.unique()):
        before_night = dict(ratings)  # everyone that night uses pre-night ratings
        for _, f in earlier[earlier.date == night].iterrows():
            if f.result_status == "no_contest":
                continue
            ra = before_night.get(f.r_id, ELO_START)
            rb = before_night.get(f.b_id, ELO_START)
            expected = 1 / (1 + 10 ** ((rb - ra) / 400))
            actual = 1.0 if f.winner_id == f.r_id else 0.0 if f.winner_id == f.b_id else 0.5
            ratings[f.r_id] = ratings.get(f.r_id, ELO_START) + ELO_K * (actual - expected)
            ratings[f.b_id] = ratings.get(f.b_id, ELO_START) - ELO_K * (actual - expected)
    return ratings.get(fighter_id, ELO_START)


def rating_sample(feats: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Random fights, early same-night tournament bouts, and a recent fight (long history)."""
    long = pd.concat([feats[["fight_id", "date", "r_id"]].rename(columns={"r_id": "fid"}),
                      feats[["fight_id", "date", "b_id"]].rename(columns={"b_id": "fid"})])
    same_night = long[long.duplicated(["fid", "date"], keep=False)].fight_id.unique()
    return pd.concat([feats.sample(n, random_state=seed), feats[feats.fight_id.isin(same_night[:6])],
                      feats.tail(1)])


@pytest.mark.slow
@pytest.mark.needs_data
def test_old_elo_matches_brute_force(data):
    """The old model's Elo (kept for the harness candidate elo_k64)."""
    fights, _, feats = data
    pre = elo_ratings(fights)[0]
    for _, row in rating_sample(feats, 12, 7).iterrows():
        for side in ("r", "b"):
            want = brute_force_elo(fights, row[f"{side}_id"], row["date"])
            got = pre[(row[f"{side}_id"], row["date"])]
            assert np.isclose(got, want), f"{row.fight_id} {side} Elo: features.py={got}, replay={want}"


def brute_force_glicko(fights: pd.DataFrame, fighter_id: str, date: pd.Timestamp) -> float:
    """Replay every fight BEFORE `date`, one night (= one Glicko rating period) at a time."""
    r: dict = {}
    rd: dict = {}
    last: dict = {}
    earlier = fights[fights.date < date]
    for night, bouts in earlier.groupby("date", sort=True):
        ids = set(bouts.r_id) | set(bouts.b_id)
        pre = {f: (r.get(f, GLICKO_START),
                   inflate_rd(rd[f], (night - last[f]).days) if f in last else RD_START) for f in ids}
        games: dict = {f: [] for f in ids}
        for f in bouts.itertuples():
            if f.result_status == "no_contest":
                continue
            s = 1.0 if f.winner_id == f.r_id else 0.0 if f.winner_id == f.b_id else 0.5
            games[f.r_id].append((*pre[f.b_id], s))
            games[f.b_id].append((*pre[f.r_id], 1 - s))
        for f in ids:
            r[f], rd[f] = glicko_update(*pre[f], games[f])
            last[f] = night
    return r.get(fighter_id, GLICKO_START)


@pytest.mark.slow
@pytest.mark.needs_data
def test_glicko_matches_brute_force(data):
    fights, _, feats = data
    for _, row in rating_sample(feats, 12, 11).iterrows():
        for side in ("r", "b"):
            want = brute_force_glicko(fights, row[f"{side}_id"], row["date"])
            got = row[f"{side}_glicko"]
            assert np.isclose(got, want), f"{row.fight_id} {side}_glicko: features.py={got}, replay={want}"
        assert np.isclose(row["diff_glicko"], row["r_glicko"] - row["b_glicko"])


@pytest.mark.needs_data
def test_glicko_ignores_that_nights_results(data):
    """Flipping every result on one night must not change that night's ratings."""
    fights, fighters, feats = data
    night = fights.date.sort_values().iloc[len(fights) // 2]
    on = (fights.date == night) & fights.winner_id.notna()
    s = fights.copy()
    s.loc[on, "winner_id"] = np.where(fights.loc[on, "winner_id"] == fights.loc[on, "r_id"],
                                      fights.loc[on, "b_id"], fights.loc[on, "r_id"])
    rebuilt = build_features(s, fighters)
    cols = ["r_glicko", "b_glicko", "diff_glicko"]
    keep = (feats.date <= night).to_numpy()
    pd.testing.assert_frame_equal(feats.loc[keep, cols], rebuilt.loc[keep, cols])
    assert not feats.loc[~keep, cols].equals(rebuilt.loc[~keep, cols])


@pytest.mark.needs_data
def test_glicko_corner_neutral(data):
    """Swapping every fight's corners swaps the per-fighter ratings and negates diff_glicko."""
    fights, fighters, feats = data
    swapped = fights.rename(columns=lambda c: "b_" + c[2:] if c.startswith("r_")
                            else "r_" + c[2:] if c.startswith("b_") else c)
    swapped["r_win"] = 1 - fights["r_win"]
    rebuilt = build_features(swapped, fighters).set_index("fight_id").loc[feats.fight_id]
    orig = feats.set_index("fight_id")
    assert orig["diff_glicko"].notna().all()
    assert np.allclose(rebuilt["diff_glicko"], -orig["diff_glicko"])
    assert np.allclose(rebuilt["r_glicko"], orig["b_glicko"])
    assert np.allclose(rebuilt["b_glicko"], orig["r_glicko"])


@pytest.mark.needs_data
def test_changing_the_future_does_not_change_the_past(data):
    fights, fighters, feats = data
    dates = np.sort(fights.date.unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])
    future = fights.date >= cutoff  # includes the cutoff night itself

    rng = np.random.default_rng(0)
    scrambled = fights.copy()
    stat_cols = [c for c in fights.columns
                 if c.startswith(("r_", "b_")) and c not in ("r_id", "b_id", "r_win")]
    scrambled.loc[future, stat_cols] = rng.integers(0, 300, size=(future.sum(), len(stat_cols)))
    scrambled.loc[future, "seconds_fought"] = rng.integers(10, 1500, size=future.sum())
    scrambled.loc[future, "has_stats"] = True
    scrambled.loc[future, "method"] = "KO/TKO"
    # Flip every future winner.
    w = future & fights.winner_id.notna()
    scrambled.loc[w, "winner_id"] = np.where(fights.loc[w, "winner_id"] == fights.loc[w, "r_id"],
                                             fights.loc[w, "b_id"], fights.loc[w, "r_id"])

    rebuilt = build_features(scrambled, fighters)
    past = (feats.date <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(feats.loc[past, FEATURE_COLS].reset_index(drop=True),
                                  rebuilt.loc[past, FEATURE_COLS].reset_index(drop=True))
    # Make sure the test isn't trivially passing: later fights SHOULD change.
    later = (feats.date > cutoff).to_numpy()
    assert not feats.loc[later, FEATURE_COLS].equals(rebuilt.loc[later, FEATURE_COLS])


@pytest.mark.needs_data
def test_debut_has_no_history(data):
    _, _, feats = data
    long = pd.concat([
        feats[["date", "r_id", "r_n_fights", "r_slpm", "r_win_rate", "r_days_since_last", "r_glicko"]]
        .set_axis(["date", "fid", "n", "slpm", "wr", "days", "glicko"], axis=1),
        feats[["date", "b_id", "b_n_fights", "b_slpm", "b_win_rate", "b_days_since_last", "b_glicko"]]
        .set_axis(["date", "fid", "n", "slpm", "wr", "days", "glicko"], axis=1),
    ])
    debuts = long[long.date == long.groupby("fid").date.transform("min")]
    assert (debuts.n == 0).all()
    assert (debuts.glicko == GLICKO_START).all(), "a debut fighter's Glicko rating must be the starting rating"
    assert debuts[["slpm", "wr", "days"]].isna().all().all()


@pytest.mark.parametrize("raw, expected", [
    ("Light Heavyweight", "Light Heavyweight"),
    ("Heavyweight", "Heavyweight"),
    ("Ultimate Fighter 19 Light Heavyweight Tournament", "Light Heavyweight"),
    ("Ultimate Fighter 18 Women's Bantamweight Tournament", "Women's Bantamweight"),
    ("Women's Strawweight", "Women's Strawweight"),
    ("Lightweight", "Lightweight"),
    ("Super Heavyweight", "Other"),
    ("Open Weight", "Other"),
    ("3 Tournament", "Other"),
])
def test_weight_class_names(raw, expected):
    from src.features import normalize_weight_class
    assert normalize_weight_class(raw) == expected


@pytest.mark.needs_data
def test_no_same_fight_columns(data):
    fights, _, feats = data
    allowed = {"fight_id", "date", "event_name", "weight_class", "title_fight",
               "r_id", "b_id", "r_win", "result_status"}
    leaked = (set(feats.columns) & set(fights.columns)) - allowed
    assert not leaked, f"columns describing the fight itself leaked into features: {leaked}"

"""Leakage and corner-neutrality tests for the round-2 feature groups
(damage, grappling_style, matchup) in src/features.py. Reads data only; every
change is made to in-memory copies.

Run from the project folder:  python -m pytest tests/test_feature_round_2.py
"""

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src.features import (
    FEATURE_GROUPS, KO_DAYS_CAP, KO_METHODS, ROUND2_GROUPS, ROUND2_PRIOR_FIGHTS,
    group_columns, group_features, load_processed,
)

GROUPS = list(ROUND2_GROUPS)
COLS = [c for g in GROUPS for c in FEATURE_GROUPS[g]]
DIFFS = group_columns(GROUPS)
SIDES = [f"{s}_{c}" for s in ("r", "b") for c in COLS]


@pytest.fixture(scope="module")
def data():
    fights, fighters = load_processed()
    g = group_features(fights, fighters, GROUPS).merge(fights[["fight_id", "date", "r_id", "b_id"]], on="fight_id")
    return fights, fighters, g


# ------------------------------------------------------------------ brute force
def _counts(rows: pd.DataFrame, me: str) -> dict:
    """Totals from these fights for the fighter in corner `me` of each row (per-row arrays)."""
    op = "b" if me == "r" else "r"
    has = rows.has_stats.astype(bool)
    st = lambda c: rows[c].where(has, 0).fillna(0)
    return {"stat_seconds": rows.seconds_fought.where(has, 0).fillna(0), "stat_fights": has.astype(int),
            "opp_sig_landed": st(f"{op}_sig_landed"), "opp_kd": st(f"{op}_kd"),
            "td_atmp": st(f"{me}_td_atmp"), "ctrl_seconds": st(f"{me}_ctrl_seconds"),
            "sub_att": st(f"{me}_sub_att"), "dist_landed": st(f"{me}_sig_str_landed_distance"),
            "sig_landed": st(f"{me}_sig_landed"), "opp_td_success": st(f"{op}_td_success"),
            "fights": pd.Series(1, index=rows.index)}


def brute_force(fights, fid, date) -> dict:
    """The slow, obvious way: this fighter's earlier fights and everyone's earlier fights."""
    earlier = fights[fights.date < date]
    mine = {k: 0.0 for k in _counts(earlier.head(0), "r")}
    for me in ("r", "b"):
        rows = earlier[earlier[f"{me}_id"] == fid]
        for k, v in _counts(rows, me).items():
            mine[k] += float(v.sum())
    glob = {k: float(_counts(earlier, "r")[k].sum() + _counts(earlier, "b")[k].sum()) for k in mine}
    k = ROUND2_PRIOR_FIGHTS

    def rate(num, den, scale):
        return scale * (mine[num] + k * glob[num] / glob["fights"]) / (mine[den] + k * glob[den] / glob["fights"])

    mine_rows = earlier[(earlier.r_id == fid) | (earlier.b_id == fid)]
    lost = mine_rows[(mine_rows.winner_id.notna()) & (mine_rows.winner_id != fid)
                     & mine_rows.method.isin(KO_METHODS)]
    days = (date - lost.date.max()).days if len(lost) else KO_DAYS_CAP
    return {"dmg_sapm": rate("opp_sig_landed", "stat_seconds", 60),
            "kd_suffered_pf": rate("opp_kd", "stat_fights", 1),
            "td_att15": rate("td_atmp", "stat_seconds", 900),
            "ctrl_share": rate("ctrl_seconds", "stat_seconds", 1),
            "sub_att15": rate("sub_att", "stat_seconds", 900),
            "distance_share": rate("dist_landed", "sig_landed", 1),
            "slpm_s": rate("sig_landed", "stat_seconds", 60),
            "td_conceded15": rate("opp_td_success", "stat_seconds", 900),
            "ko_losses": float(len(lost)), "days_since_ko_loss": float(min(days, KO_DAYS_CAP))}


@pytest.mark.needs_data
def test_matches_brute_force(data):
    fights, _, g = data
    sample = pd.concat([g[g.date >= "2005-01-01"].sample(25, random_state=5), g.tail(3)])
    for _, row in sample.iterrows():
        want = {s: brute_force(fights, row[f"{s}_id"], row.date) for s in ("r", "b")}
        for s, o in (("r", "b"), ("b", "r")):
            for c in FEATURE_GROUPS["damage"] + FEATURE_GROUPS["grappling_style"]:
                assert np.isclose(row[f"{s}_{c}"], want[s][c]), (row.fight_id, s, c)
            assert np.isclose(row[f"{s}_td_matchup"], want[s]["td_att15"] * want[o]["td_conceded15"])
            assert np.isclose(row[f"{s}_strike_matchup"], want[s]["slpm_s"] * want[o]["dmg_sapm"])


# ------------------------------------------------------------------ leakage
def _past_unchanged(original, rebuilt, ids):
    a = original.set_index("fight_id").loc[ids, SIDES + DIFFS]
    b = rebuilt.set_index("fight_id").loc[ids, SIDES + DIFFS]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.needs_data
def test_deleting_later_fights_does_not_change_the_past(data, group):
    fights, fighters, g = data
    dates = np.sort(fights.date.unique())
    cols = [f"{s}_{c}" for s in ("r", "b") for c in FEATURE_GROUPS[group]] + group_columns([group])
    for cutoff in (pd.Timestamp(dates[len(dates) // 3]), pd.Timestamp(dates[-40])):
        kept = fights[fights.date < cutoff]
        rebuilt = group_features(kept, fighters, [group]).set_index("fight_id").loc[kept.fight_id, cols]
        pd.testing.assert_frame_equal(rebuilt, g.set_index("fight_id").loc[kept.fight_id, cols])


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.needs_data
def test_altering_later_fights_does_not_change_the_past(data, group):
    fights, fighters, g = data
    dates = np.sort(fights.date.unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])
    future = (fights.date >= cutoff).to_numpy()
    rng = np.random.default_rng(7)
    s = fights.copy()
    w = future & fights.winner_id.notna().to_numpy()
    s.loc[w, "winner_id"] = np.where(fights.loc[w, "winner_id"] == fights.loc[w, "r_id"],
                                     fights.loc[w, "b_id"], fights.loc[w, "r_id"])
    s.loc[future, "method"] = rng.choice(["KO/TKO", "Submission", "Decision - Unanimous"], future.sum())
    for c in ["r_sig_landed", "b_sig_landed", "r_kd", "b_kd", "r_td_atmp", "b_td_atmp", "r_td_success",
              "b_td_success", "r_ctrl_seconds", "b_ctrl_seconds", "r_sub_att", "b_sub_att",
              "r_sig_str_landed_distance", "b_sig_str_landed_distance", "seconds_fought"]:
        s.loc[future, c] = s.loc[future, c] * 2 + 3
    drop = future & (rng.random(len(s)) < 0.2)
    s = s[~drop]
    cols = [f"{x}_{c}" for x in ("r", "b") for c in FEATURE_GROUPS[group]] + group_columns([group])
    rebuilt = group_features(s, fighters, [group]).set_index("fight_id")
    past = fights.fight_id[(fights.date < cutoff).to_numpy()]
    pd.testing.assert_frame_equal(rebuilt.loc[past, cols], g.set_index("fight_id").loc[past, cols])
    # The cutoff night itself uses pre-night information only.
    night = fights.fight_id[(fights.date == cutoff) & ~pd.Series(drop, index=fights.index)]
    pd.testing.assert_frame_equal(rebuilt.loc[night, cols], g.set_index("fight_id").loc[night, cols])
    # Not trivially passing: later fights do change.
    later = s.fight_id[s.date > cutoff]
    assert not rebuilt.loc[later, cols].equals(g.set_index("fight_id").loc[later, cols])


# ------------------------------------------------------------------ corner-neutral
@pytest.mark.needs_data
def test_swapping_corners_flips_every_diff(data):
    fights, fighters, g = data
    swapped = fights.rename(columns=lambda c: "b_" + c[2:] if c.startswith("r_")
                            else "r_" + c[2:] if c.startswith("b_") else c)
    swapped["r_win"] = 1 - fights["r_win"]
    rebuilt = group_features(swapped, fighters, GROUPS).set_index("fight_id").loc[g.fight_id]
    orig = g.set_index("fight_id")
    for col in DIFFS:
        assert orig[col].notna().all(), col
        assert np.allclose(rebuilt[col], -orig[col]), col
    for c in COLS:
        pd.testing.assert_series_equal(rebuilt[f"r_{c}"], orig[f"b_{c}"], check_names=False)


@pytest.mark.needs_data
def test_missing_counts_as_no_difference(data):
    _, _, g = data
    # The very first night has no earlier nights: every smoothed rate is blank, diff 0.
    first = g[g.date == g.date.min()]
    assert first["r_dmg_sapm"].isna().all()
    assert (first[[d for d in DIFFS if d not in ("diff_ko_losses", "diff_days_since_ko_loss")]] == 0).all().all()
    # A fighter with no earlier KO/TKO loss counts as the cap.
    assert (g.loc[g.r_ko_losses == 0, "r_days_since_ko_loss"] == KO_DAYS_CAP).all()
    assert g.r_days_since_ko_loss.max() == KO_DAYS_CAP


@pytest.mark.parametrize("name", GROUPS)
@pytest.mark.needs_data
def test_candidate_corner_neutral(name):
    df = ev.load_data([name])
    cand = ev.resolve(name)
    train, test = df[df.date < "2025-01-01"], df[df.date >= "2025-01-01"]
    predict = cand(train)
    X = test[cand.columns]
    assert np.allclose(predict(-X), 1 - predict(X))
    assert set(group_columns([name])) <= set(cand.columns)

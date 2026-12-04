"""Pre-declared rating variants, tested as candidates in src/evaluate.py.

Each variant replaces the model's rating input (diff_glicko since Nov 2026,
diff_elo before that) with its own column(s). Every constant is fixed by hand;
nothing is fitted or tuned.

  elo_k64          The old model's rating (tag model-elo-v1): plain Elo, K = 64,
                   exactly features.elo_ratings. Kept so earlier results stay
                   reproducible: elo_k64 is the previous baseline model.

Round 1:
  elo_margin_k     K = 64 for decisions (and draws, DQs, etc.), 80 for KO/TKO
                   (including doctor's stoppage) and submission finishes.
  elo_debut_k      Each fighter's own K = 64 * (1 + 1 / (1 + n/3)), n = that
                   fighter's previous fights (all bouts on earlier dates), so
                   new fighters move faster. K = 128 on debut, ~64 for veterans.
  elo_decay        K = 64. Going into a fight after a layoff of more than 365
                   days, the rating is pulled 10% of the way back to 1500 for
                   each full year of layoff beyond the first:
                   r = 1500 + (r - 1500) * 0.9 ** (floor(days / 365) - 1).
                   (So the first pull happens at 730 days.)
  elo_uncertainty  Glicko-1 (Glickman 1999): rating r and deviation RD per
                   fighter, RD starts at 350, standard rating/RD update after
                   each fight night, and RD grows with time out:
                   RD = min(sqrt(RD^2 + c^2 * years), 350), c = sqrt((350^2 - 50^2) / 5),
                   i.e. a fighter at RD 50 is back to 350 after 5 years out.
                   Model inputs: diff_glicko (r) and diff_glicko_rd (RD), the
                   latter set to 0 when either fighter is making their debut.
                   The Glicko engine lives in src/features.py (glicko_ratings),
                   since its rating is now the model's own input.

Round 2 (same constants, built from the runs above):
  elo_glicko_only     uncertainty's Glicko rating difference alone, no RD input.
                      PROMOTED in Nov 2026: it is now the baseline model.
  elo_elo_plus_rd     the old diff_elo (K = 64), plus uncertainty's
                      diff_glicko_rd (0 when either fighter debuts).
  elo_debut_margin_k  each fighter's K = debut_k(n), times 80/64 for KO/TKO
                      (incl. doctor's stoppage) and submission finishes.

THE RULE (same as features.py): ratings going into a fight use only fights on
EARLIER dates. All fights on one date use the ratings from before that night,
and that night's changes are applied together afterwards. No contests don't
change ratings (but do count as a previous fight for n and layoff).

Run from the project folder:  python src/evaluate.py compare elo_margin_k
"""

import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Glicko names are re-exported here so older imports keep working.
from src.features import (  # noqa: E402,F401
    ELO_K, ELO_START, GLICKO_C, Q, RD_FLOOR_REF, RD_RESET_YEARS, RD_START,
    elo_ratings, glicko_ratings, glicko_update, inflate_rd,
)

# margin_k
FINISH_K = 80.0
K_FINISH_METHODS = {"KO/TKO", "TKO - Doctor's Stoppage", "Submission"}
# debut_k
DEBUT_N_SCALE = 3.0
# decay
DECAY_AFTER_DAYS = 365
DECAY_PER_YEAR = 0.10

# The model's rating input, which every variant replaces.
RATING_COL = "diff_glicko"

# Variant name -> the model columns that take the place of RATING_COL. Each list
# is the variant's whole rating input, so a variant scores the same whichever
# rating the baseline happens to use.
VARIANTS: dict[str, list[str]] = {
    # The previous baseline (model-elo-v1)
    "k64": ["diff_elo"],
    # Round 1
    "margin_k": ["diff_elo_margin"],
    "debut_k": ["diff_elo_debut"],
    "decay": ["diff_elo_decay"],
    "uncertainty": ["diff_glicko", "diff_glicko_rd"],
    # Round 2
    "glicko_only": ["diff_glicko"],                  # promoted: the baseline's own input now
    "elo_plus_rd": ["diff_elo", "diff_glicko_rd"],   # old Elo (K = 64) + uncertainty's RD difference
    "debut_margin_k": ["diff_elo_debut_margin"],
}
# Rating runs each variant's columns come from (one run can feed several variants).
SOURCE = {"k64": ["k64"], "margin_k": ["margin_k"], "debut_k": ["debut_k"], "decay": ["decay"],
          "uncertainty": ["uncertainty"], "glicko_only": ["uncertainty"],
          "elo_plus_rd": ["k64", "uncertainty"], "debut_margin_k": ["debut_margin_k"]}
SOURCES = list(dict.fromkeys(s for runs in SOURCE.values() for s in runs))
# Per-fighter values (r_*/b_*) each rating run produces.
SIDE_COLS = {"k64": ["elo"], "margin_k": ["elo_margin"], "debut_k": ["elo_debut"], "decay": ["elo_decay"],
             "uncertainty": ["glicko", "glicko_rd", "glicko_debut"],
             "debut_margin_k": ["elo_debut_margin"]}


def debut_k(n_previous: float) -> float:
    return ELO_K * (1 + 1 / (1 + n_previous / DEBUT_N_SCALE))


def decay_rating(r: float, days: float) -> float:
    if not days > DECAY_AFTER_DAYS:
        return r
    years_beyond_first = math.floor(days / DECAY_AFTER_DAYS) - 1
    return ELO_START + (r - ELO_START) * (1 - DECAY_PER_YEAR) ** years_beyond_first


def variant_ratings(fights: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Values going INTO each (fighter_id, date) for one rating run (see SIDE_COLS)."""
    if variant not in SIDE_COLS:
        raise ValueError(f"unknown Elo rating run {variant!r}; choose from {list(SIDE_COLS)}")
    if variant == "uncertainty":   # the model's own Glicko engine (src/features.py)
        return glicko_ratings(fights)[0]
    if variant == "k64":           # the old model's Elo, exactly as it was built
        return elo_ratings(fights)[0].to_frame("elo")
    rating: dict = {}
    n_prev: dict = {}
    last: dict = {}
    rows: dict = {}
    for date, day in fights.sort_values("date", kind="mergesort").groupby("date", sort=True):
        ids = pd.unique(day[["r_id", "b_id"]].to_numpy().ravel())
        # 1. Pre-night values: only earlier dates (plus time out, known in advance).
        pre_r = {}
        for f in ids:
            r = rating.get(f, ELO_START)
            days = (date - last[f]).days if f in last else None
            if variant == "decay" and days is not None:
                r = decay_rating(r, days)
                rating[f] = r
            pre_r[f] = r
            rows[(f, date)] = r

        # 2. That night's results, all from pre-night values.
        change: dict = {}
        for r_id, b_id, winner, status, method in zip(day["r_id"], day["b_id"], day["winner_id"],
                                                       day["result_status"], day["method"]):
            if status == "no_contest":
                continue
            a = 1.0 if winner == r_id else 0.0 if winner == b_id else 0.5
            e = 1 / (1 + 10 ** ((pre_r[b_id] - pre_r[r_id]) / 400))
            if variant == "margin_k":
                k_r = k_b = FINISH_K if method in K_FINISH_METHODS else ELO_K
            elif variant == "debut_k":
                k_r, k_b = debut_k(n_prev.get(r_id, 0)), debut_k(n_prev.get(b_id, 0))
            elif variant == "debut_margin_k":
                m = FINISH_K / ELO_K if method in K_FINISH_METHODS else 1.0
                k_r, k_b = m * debut_k(n_prev.get(r_id, 0)), m * debut_k(n_prev.get(b_id, 0))
            else:
                k_r = k_b = ELO_K
            change[r_id] = change.get(r_id, 0.0) + k_r * (a - e)
            change[b_id] = change.get(b_id, 0.0) - k_b * (a - e)

        # 3. Apply together, after the night.
        for f, c in change.items():
            rating[f] = pre_r[f] + c
        for f in ids:
            last[f] = date
        for r_id, b_id in zip(day["r_id"], day["b_id"]):
            n_prev[r_id] = n_prev.get(r_id, 0) + 1
            n_prev[b_id] = n_prev.get(b_id, 0) + 1

    index = pd.MultiIndex.from_tuples(rows.keys(), names=["fighter_id", "date"])
    return pd.DataFrame({SIDE_COLS[variant][0]: list(rows.values())}, index=index, dtype=float)


def variant_features(fights: pd.DataFrame, variants) -> pd.DataFrame:
    """One row per fight: fight_id plus r_*, b_* and diff_* for the given variants
    (each underlying rating run is computed once)."""
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown Elo variant(s) {sorted(unknown)}; choose from {list(VARIANTS)}")
    out = fights[["fight_id", "date", "r_id", "b_id"]].copy()
    for v in dict.fromkeys(s for name in variants for s in SOURCE[name]):
        pre = variant_ratings(fights, v)
        for s in ("r", "b"):
            key = pd.MultiIndex.from_arrays([out[f"{s}_id"], out["date"]])
            for c in SIDE_COLS[v]:
                out[f"{s}_{c}"] = pre[c].reindex(key).to_numpy()
        if v == "uncertainty":
            out["diff_glicko"] = out["r_glicko"] - out["b_glicko"]
            either = (out["r_glicko_debut"] == 1) | (out["b_glicko_debut"] == 1)
            out["diff_glicko_rd"] = (out["r_glicko_rd"] - out["b_glicko_rd"]).where(~either, 0.0)
        else:
            c = SIDE_COLS[v][0]
            out[f"diff_{c}"] = out[f"r_{c}"] - out[f"b_{c}"]
    return out.drop(columns=["date", "r_id", "b_id"])


def variant_columns(variants) -> list[str]:
    return list(dict.fromkeys(c for v in variants for c in VARIANTS[v]))

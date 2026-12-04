"""How well predictions did, read from the favourite's side (each fight once).

Shared by the app's "How good is the model?" tab (walk-forward predictions) and
its Journal tab (your own scored predictions):
  * favourite_view: each fight once, from the side given the higher chance, so
    the corner (or the order the fighters were listed in) doesn't matter;
  * tier_table: accuracy (with a 95% Wilson interval) and log loss per
    confidence tier, using the app's own tiers (fight_card.confidence);
  * calibration_bins: predicted chance in 10-point bins vs how often that side won;
  * strong_vs_lean: one plain sentence, read from the numbers.
"""

import numpy as np
import pandas as pd

from src.fight_card import confidence

TIERS = ["coin flip", "lean", "strong"]
TIER_RULES = {"coin flip": "under 55%", "lean": "55–65%", "strong": "over 65%"}
COIN_FLIP_LOG_LOSS = float(np.log(2))       # 0.693
EPS = 1e-15


def favourite_view(p_a, a_won) -> pd.DataFrame:
    """One row per fight: the favourite's chance (>= 0.5) and whether it won (1/0).
    A dead-even 50% fight has no favourite: it counts as half right (0.5), whichever
    way round the fighters are listed; its log loss is 0.693 either way."""
    p_a = np.asarray(p_a, dtype=float)
    a_won = np.asarray(a_won, dtype=float)
    fav_won = np.where(p_a > 0.5, a_won, np.where(p_a < 0.5, 1 - a_won, 0.5))
    return pd.DataFrame({"p_fav": np.maximum(p_a, 1 - p_a), "fav_won": fav_won})


def wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (k may include a half for a 50% fight)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def per_fight_log_loss(p_fav, fav_won) -> np.ndarray:
    p = np.clip(np.asarray(p_fav, float), EPS, 1 - EPS)
    w = np.asarray(fav_won, float)
    return -(w * np.log(p) + (1 - w) * np.log(1 - p))


def summary(view: pd.DataFrame) -> dict:
    n = len(view)
    k = float(view["fav_won"].sum())
    lo, hi = wilson(k, n)
    return {"fights": n, "accuracy": k / n if n else np.nan, "low": lo, "high": hi,
            "log_loss": float(per_fight_log_loss(view["p_fav"], view["fav_won"]).mean()) if n else np.nan}


def tier_table(view: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (95% interval) and log loss per confidence tier; every tier listed."""
    tier = view["p_fav"].map(confidence)
    rows = []
    for t in TIERS:
        s = summary(view[tier == t])
        rows.append({"Tier": f"{t} ({TIER_RULES[t]})", "tier": t, **s})
    return pd.DataFrame(rows)


def calibration_bins(view: pd.DataFrame) -> pd.DataFrame:
    """Favourite's predicted chance in 10-point bins (50-60% ... 90-100%) vs how
    often the favourite won, with the number of fights per bin (empty bins dropped)."""
    edges = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    labels = ["50–60%", "60–70%", "70–80%", "80–90%", "90–100%"]
    b = pd.cut(view["p_fav"].clip(upper=1 - 1e-12), edges, right=False, labels=labels)
    t = view.assign(bin=b).groupby("bin", observed=True).agg(
        predicted=("p_fav", "mean"), actual=("fav_won", "mean"), fights=("fav_won", "size"))
    return t.reset_index()


def tier_display(table: pd.DataFrame) -> pd.DataFrame:
    """The tier table as text, with "–" where a tier has no fights."""
    def pct(v):
        return "–" if pd.isna(v) else f"{v:.1%}"
    return pd.DataFrame({
        "Confidence tier": table["Tier"],
        "Fights": table["fights"].map(lambda n: f"{n:,}"),
        "Accuracy": table["accuracy"].map(pct),
        "95% interval": [("–" if pd.isna(lo) else f"{lo:.1%} – {hi:.1%}")
                         for lo, hi in zip(table["low"], table["high"])],
        "Log loss": table["log_loss"].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}"),
    })


MIN_JOURNAL = 30            # scored journal predictions needed before any verdict


def journal_view(log: pd.DataFrame) -> pd.DataFrame:
    """The journal's scored predictions (a winner recorded; draws / no contests
    left out, as in journal.score) from the favourite's side."""
    winner = log["actual_winner"].fillna("")
    a_won = winner.eq(log["fighter_a"])
    done = a_won | winner.eq(log["fighter_b"])
    return favourite_view(log.loc[done, "p_a"].astype(float), a_won[done].astype(int))


def too_few(n: int) -> str:
    return f"Too few scored predictions to judge ({n} of {MIN_JOURNAL} needed)"


def log_loss_verdict(ll: float, model_ll: float) -> str:
    """Plain comparison of the journal's log loss with a coin flip and the model's walk-forward test."""
    vs_coin = "better than" if ll < COIN_FLIP_LOG_LOSS else "no better than"
    vs_model = "better than" if ll < model_ll else "worse than" if ll > model_ll else "the same as"
    return (f"Your scored predictions' log loss ({ll:.3f}) is {vs_coin} a coin flip "
            f"({COIN_FLIP_LOG_LOSS:.3f}) and {vs_model} the model's walk-forward test ({model_ll:.3f}). "
            "Lower is better.")


def strong_vs_lean(table: pd.DataFrame) -> str:
    """One plain sentence: were strong picks more accurate than leans? Read from the data."""
    t = table.set_index("tier")
    s, l = t.loc["strong"], t.loc["lean"]
    if s["fights"] == 0 or l["fights"] == 0:
        return "There are not enough strong picks and leans to compare them."
    overlap = s["low"] <= l["high"] and l["low"] <= s["high"]
    detail = (f"strong picks won {s['accuracy']:.1%} of {s['fights']:,} fights, "
              f"leans {l['accuracy']:.1%} of {l['fights']:,}")
    if s["accuracy"] > l["accuracy"]:
        return (f"Yes: {detail}. " + ("Their 95% intervals overlap, so the gap could partly be chance."
                                      if overlap else "Their 95% intervals don't overlap."))
    if s["accuracy"] == l["accuracy"]:
        return f"No: {detail}, the same accuracy."
    return f"No: {detail}, so strong picks were not more accurate than leans here."


# ---------------------------------------------------------------- journal over time
MIN_RUNNING = 10            # scored predictions needed before the running chart
MIN_TIER = 10               # scored predictions in a tier before its hit rate is shown
TOO_FEW_TIER = "too few to say"


def journal_scored(log: pd.DataFrame) -> pd.DataFrame:
    """The scored journal rows (a fighter recorded as winner; draws, no contests and
    pending rows left out) in time order (fight date, then save time, then file order),
    each with the favourite's chance at save time, whether the favourite won (a 50%
    fight counts half, as in favourite_view) and its tier."""
    winner = log["actual_winner"].fillna("").astype(str)
    a_won = winner.eq(log["fighter_a"])
    done = a_won | winner.eq(log["fighter_b"])
    d = log.loc[done].assign(_order=np.arange(int(done.sum())))
    view = favourite_view(d["p_a"].astype(float), a_won[done].astype(int))
    d = d.assign(p_fav=view["p_fav"].to_numpy(), fav_won=view["fav_won"].to_numpy(),
                 tier=view["p_fav"].map(confidence).to_numpy())
    return d.sort_values(["fight_date", "saved_at", "_order"], kind="mergesort").reset_index(drop=True)


def running_accuracy(log: pd.DataFrame) -> pd.DataFrame:
    """Cumulative accuracy after each fight date (all scored fights up to and including
    that date), with its 95% Wilson interval: date, fights, correct, accuracy, low, high."""
    d = journal_scored(log)
    cols = ["date", "fights", "correct", "accuracy", "low", "high"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.assign(fights=np.arange(1, len(d) + 1), correct=d["fav_won"].cumsum())
    last = d.groupby("fight_date", sort=True).tail(1)
    out = pd.DataFrame({"date": pd.to_datetime(last["fight_date"]).to_numpy(),
                        "fights": last["fights"].to_numpy(), "correct": last["correct"].to_numpy()})
    out["accuracy"] = out["correct"] / out["fights"]
    bounds = [wilson(k, n) for k, n in zip(out["correct"], out["fights"])]
    out["low"], out["high"] = [b[0] for b in bounds], [b[1] for b in bounds]
    return out[cols]


def hit_rate_by_tier(log: pd.DataFrame, min_fights: int = MIN_TIER) -> pd.DataFrame:
    """Your hit rate per tier (tier from the favourite's chance at save time), as text:
    "too few to say" below `min_fights` scored predictions in that tier."""
    d = journal_scored(log)
    rows = []
    for t in TIERS:
        part = d[d["tier"] == t]
        n, k = len(part), float(part["fav_won"].sum())
        right = f"{k:g}"
        rate = TOO_FEW_TIER if n < min_fights else f"{k / n:.0%}"
        rows.append({"Tier": f"{t} ({TIER_RULES[t]})", "Scored": n, "Right": right, "Hit rate": rate})
    return pd.DataFrame(rows)

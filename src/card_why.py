""""Why the model picks who it picks" for each fight on a card.

Uses the contributions ("pushes") from predict.explain, the same exact per-input
breakdown as the Predict tab's "Why this prediction" chart: intercept + the sum of
all pushes = the model's log-odds. fight_card.predict_fight keeps them, turned to
face fighter A; here they are turned to face the model's pick (the favourite),
the top inputs for and against are chosen, and each gets a plain label such as
"age: younger by 4 years". Nothing is recomputed differently.
"""

import numpy as np
import pandas as pd

N_FOR, N_AGAINST = 3, 1


def toward_favourite(pushes_a: pd.DataFrame, favourite_is_a: bool) -> pd.DataFrame:
    """The A-facing table (columns column, feature, difference, push) turned to face the
    favourite: for fighter B every difference and push changes sign (exactly)."""
    if favourite_is_a:
        return pushes_a.copy()
    return pushes_a.assign(difference=-pushes_a["difference"], push=-pushes_a["push"])


def split(fav: pd.DataFrame, n_for: int = N_FOR, n_against: int = N_AGAINST
          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(top inputs for the favourite, top inputs against, everything else).
    The three parts hold every input exactly once."""
    pos = fav[fav["push"] > 0].sort_values("push", ascending=False, kind="mergesort").head(n_for)
    neg = fav[fav["push"] < 0].sort_values("push", ascending=True, kind="mergesort").head(n_against)
    rest = fav.drop(index=pos.index.union(neg.index))
    return pos, neg, rest


def _num(x: float, dp: int = 1) -> str:
    return f"{x:.{dp}f}".rstrip("0").rstrip(".") if dp else f"{x:.0f}"


def plain_label(column: str, d: float) -> str:
    """A plain description of the favourite-minus-opponent difference `d`."""
    key = column.removeprefix("diff_")
    if pd.isna(d):
        return f"{key.replace('_', ' ')}: unknown for one fighter"
    more = d > 0
    a = abs(d)
    pts = _num(a * 100, 0)
    match key:
        case "age":
            return f"age: {'older' if more else 'younger'} by {_num(a)} years"
        case "height":
            return f"height: {'taller' if more else 'shorter'} by {_num(a)} in"
        case "reach":
            return f"reach: {'longer' if more else 'shorter'} by {_num(a)} in"
        case "days_since_last":
            return f"time since last fight: {_num(a, 0)} days {'longer' if more else 'shorter'}"
        case "glicko":
            return f"rating: {_num(a, 0)} points {'higher' if more else 'lower'}"
        case "finish_rate":
            return f"finish rate: {pts} points {'higher' if more else 'lower'}"
        case "slpm":
            return f"strikes landed: {_num(a, 2)} {'more' if more else 'fewer'} per minute"
        case "sapm":
            return f"strikes absorbed: {_num(a, 2)} {'more' if more else 'fewer'} per minute"
        case "str_acc":
            return f"striking accuracy: {pts} points {'higher' if more else 'lower'}"
        case "str_def":
            return f"striking defence: {pts} points {'higher' if more else 'lower'}"
        case "td_per15":
            return f"takedowns: {_num(a, 2)} {'more' if more else 'fewer'} per 15 minutes"
        case "td_acc":
            return f"takedown accuracy: {pts} points {'higher' if more else 'lower'}"
        case "td_def":
            return f"takedown defence: {pts} points {'higher' if more else 'lower'}"
        case "stance_edge":
            return ("stance: southpaw against an orthodox opponent" if more
                    else "stance: orthodox against a southpaw opponent")
    return f"{key.replace('_', ' ')}: {'higher' if more else 'lower'} by {_num(a, 2)}"


def fight_reasons(row: dict) -> dict:
    """For one predict_fight row: the pick, its chance, and the plain reasons."""
    favourite_is_a = row["A win chance"] >= row["B win chance"]
    fav = toward_favourite(row["_pushes_a"], favourite_is_a)
    pos, neg, _ = split(fav)
    pick, other = ((row["Fighter A"], row["Fighter B"]) if favourite_is_a
                   else (row["Fighter B"], row["Fighter A"]))
    return {"number": row["Fight #"], "pick": pick, "other": other,
            "chance": max(row["A win chance"], row["B win chance"]),
            "for": [plain_label(c, d) for c, d in zip(pos["column"], pos["difference"])],
            "against": [plain_label(c, d) for c, d in zip(neg["column"], neg["difference"])]}


def markdown(rows: list[dict]) -> str:
    """One short paragraph per fight, in card order."""
    out = []
    for r in sorted((fight_reasons(x) for x in rows), key=lambda r: r["number"]):
        line = f"**{r['number']}. {r['pick']}** over {r['other']} ({r['chance']:.0%})  \n"
        line += "For: " + ("; ".join(r["for"]) if r["for"] else "nothing clearly") + ".  \n"
        line += "Against: " + ("; ".join(r["against"]) if r["against"] else "nothing") + "."
        out.append(line)
    return "\n\n".join(out)


def log_odds(p: float) -> float:
    return float(np.log(p / (1 - p)))

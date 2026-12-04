"""Where does the model go wrong? A DESCRIPTIVE look at the walk-forward test fights.

    python src/error_analysis.py      # writes reports/error_analysis.md and .csv

Reads reports/walk_forward_predictions.csv (the model's out-of-sample chances,
2022 to 21 Nov 2026) and, for grouping only, data/processed/features.csv and
fights.csv. All three are read only. Nothing is fitted, tested or promoted.

For each slice: accuracy (from the favourite's side, a 50% fight counting half)
and log loss, each with a 95% bootstrap interval (2,000 resamples of the fights in
that group, seed 20261129). Groups with fewer than 100 fights are marked "too few
to say". Slicing many ways will produce some striking numbers by chance: nothing
here is a finding until it is pre-registered and retested on new fights.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import scorecard  # noqa: E402
from src.features import normalize_weight_class  # noqa: E402

PREDICTIONS = ROOT / "reports" / "walk_forward_predictions.csv"
PROCESSED = ROOT / "data" / "processed"
REPORT_MD = ROOT / "reports" / "error_analysis.md"
REPORT_CSV = ROOT / "reports" / "error_analysis.csv"
SEED, N_BOOT, MIN_FIGHTS = 20261129, 2000, 100
TOO_FEW = "too few to say"
WARNING = ("Descriptive only. Slicing the same test fights many ways will produce some striking numbers "
           "by chance, so nothing here is a finding until it is pre-registered and retested on new fights.")

DIMENSIONS = {  # dimension -> (column, groups in display order)
    "Weight class group": ("weight_group", ["lighter", "middle", "heavy", "other"]),
    "Experience (fewer fights)": ("experience", ["0-2", "3-5", "6+"]),
    "Layoff (longer of the two)": ("layoff", ["under 6 months", "6-18 months", "over 18 months",
                                                     "both debuting"]),
    "Title fight": ("title", ["title fight", "other fight"]),
    "How it ended": ("ending", ["finish", "decision"]),
    "Year": ("year", None),
}


# ------------------------------------------------------------------ grouping
def experience_group(n) -> str:
    n = 0 if pd.isna(n) else int(n)
    return "0-2" if n <= 2 else "3-5" if n <= 5 else "6+"


def layoff_group(r_days, b_days) -> str:
    """The longer of the two layoffs; a debut has no layoff and is ignored, unless both debut."""
    days = [d for d in (r_days, b_days) if pd.notna(d)]
    if not days:
        return "both debuting"
    d = max(days)
    return "under 6 months" if d < 183 else "6-18 months" if d <= 548 else "over 18 months"


def ending_group(method) -> str:
    """Decision (unanimous, split, majority) or finish (KO/TKO, submission, doctor stoppage, DQ)."""
    return "decision" if str(method).startswith("Decision") else "finish"


def add_groups(preds: pd.DataFrame, features: pd.DataFrame, fights: pd.DataFrame) -> pd.DataFrame:
    """The walk-forward predictions with one column per dimension (and the favourite's view)."""
    # Imported here, not at the top: age_by_class pulls in the whole evaluation harness,
    # which the app (it only shows the saved table) doesn't need at start-up.
    from src.age_by_class import weight_group
    f = features[["fight_id", "weight_class", "title_fight", "r_n_fights", "b_n_fights",
                  "r_days_since_last", "b_days_since_last"]]
    df = preds.merge(f, on="fight_id", how="left", validate="one_to_one").merge(
        fights[["fight_id", "method"]], on="fight_id", how="left", validate="one_to_one")
    view = scorecard.favourite_view(df["p_a"], df["a_won"])
    return df.assign(
        p_fav=view["p_fav"].to_numpy(), fav_won=view["fav_won"].to_numpy(),
        weight_group=df["weight_class"].map(lambda w: weight_group(normalize_weight_class(str(w)))),
        experience=np.minimum(df["r_n_fights"].fillna(0), df["b_n_fights"].fillna(0)).map(experience_group),
        layoff=[layoff_group(r, b) for r, b in zip(df["r_days_since_last"], df["b_days_since_last"])],
        title=np.where(df["title_fight"].eq(1), "title fight", "other fight"),
        ending=df["method"].map(ending_group),
        year=pd.to_datetime(df["date"]).dt.year.astype(str))


# ------------------------------------------------------------------ numbers
def bootstrap(p_fav: np.ndarray, fav_won: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Accuracy and log loss with 95% percentile intervals. Each group gets its own
    generator with the same seed, so a group's numbers don't depend on the others."""
    n = len(p_fav)
    ll = scorecard.per_fight_log_loss(p_fav, fav_won)
    out = {"fights": n, "accuracy": float(np.mean(fav_won)) if n else np.nan,
           "log_loss": float(np.mean(ll)) if n else np.nan}
    if n == 0:
        return {**out, "acc_low": np.nan, "acc_high": np.nan, "ll_low": np.nan, "ll_high": np.nan}
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    acc_b, ll_b = np.asarray(fav_won)[idx].mean(axis=1), ll[idx].mean(axis=1)
    return {**out, "acc_low": float(np.percentile(acc_b, 2.5)), "acc_high": float(np.percentile(acc_b, 97.5)),
            "ll_low": float(np.percentile(ll_b, 2.5)), "ll_high": float(np.percentile(ll_b, 97.5))}


def analyse(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED, min_fights: int = MIN_FIGHTS) -> pd.DataFrame:
    """One row per (dimension, group), plus an "All test fights" row first."""
    rows = [{"dimension": "All test fights", "group": "all",
             **bootstrap(df["p_fav"].to_numpy(), df["fav_won"].to_numpy(), n_boot, seed)}]
    for dim, (col, order) in DIMENSIONS.items():
        groups = order if order is not None else sorted(df[col].unique())
        for g in groups:
            part = df[df[col] == g]
            rows.append({"dimension": dim, "group": g,
                         **bootstrap(part["p_fav"].to_numpy(), part["fav_won"].to_numpy(), n_boot, seed)})
    out = pd.DataFrame(rows)
    out["note"] = np.where(out["fights"] < min_fights, TOO_FEW, "")
    return out


# ------------------------------------------------------------------ readings
def readings(table: pd.DataFrame) -> list[str]:
    """Plain sentences that only say what the intervals support: a difference is
    mentioned only when two groups' log loss intervals don't overlap at all
    (groups marked too few to say are left out); otherwise 'no clear difference'."""
    out = []
    for dim in DIMENSIONS:
        t = table[(table["dimension"] == dim) & (table["note"] == "")]
        pairs = [(a, b) for _, a in t.iterrows() for _, b in t.iterrows() if a["ll_low"] > b["ll_high"]]
        if not pairs:
            out.append(f"**{dim}:** the log loss intervals overlap: no clear difference between groups.")
            continue
        said = "; ".join(f"{a['group']} ({a['log_loss']:.3f}, {a['ll_low']:.3f}–{a['ll_high']:.3f}) was harder "
                         f"than {b['group']} ({b['log_loss']:.3f}, {b['ll_low']:.3f}–{b['ll_high']:.3f})"
                         for a, b in pairs)
        out.append(f"**{dim}:** {said}. The intervals don't overlap, so this difference is clear in these "
                   "test fights; it still needs a retest on new fights before it counts.")
    return out


def display_table(table: pd.DataFrame) -> pd.DataFrame:
    """The table as text for the report and the app."""
    def acc(r):
        return TOO_FEW if r["note"] else f"{r['accuracy']:.1%} ({r['acc_low']:.1%}–{r['acc_high']:.1%})"

    def ll(r):
        return TOO_FEW if r["note"] else f"{r['log_loss']:.3f} ({r['ll_low']:.3f}–{r['ll_high']:.3f})"
    return pd.DataFrame({"Slice": table["dimension"], "Group": table["group"],
                         "Fights": table["fights"].map("{:,}".format),
                         "Accuracy (95% interval)": table.apply(acc, axis=1),
                         "Log loss (95% interval)": table.apply(ll, axis=1)})


def to_markdown(t: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(t.columns) + " |", "|---|---|---:|---:|---:|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return lines


def write_report(table: pd.DataFrame, path: Path = REPORT_MD, csv_path: Path = REPORT_CSV) -> None:
    table.to_csv(csv_path, index=False)
    n = int(table.iloc[0]["fights"])
    lines = [
        "# Where does the model go wrong? (descriptive only)", "",
        f"> **{WARNING}**", "",
        f"The {n:,} walk-forward test fights (2022 to 21 Nov 2026) from `reports/walk_forward_predictions.csv`, "
        "sliced six ways. Code: `src/error_analysis.py` (reads the predictions, `data/processed/features.csv` "
        "and `fights.csv`; writes only this report and `error_analysis.csv`).", "",
        "- **Accuracy:** how often the favourite won. A fight at exactly 50% has no favourite and counts "
        "half, so the overall figure can differ by a hair from the headline accuracy in "
        "`walk_forward.json`, which scores that fight as a whole pick (right or wrong).",
        "- **Log loss:** lower is better; a coin flip scores 0.693.",
        f"- **Intervals:** 95% bootstrap intervals ({N_BOOT:,} resamples within each group, seed {SEED}).",
        f"- **Small groups:** a group with fewer than {MIN_FIGHTS} fights is marked \"{TOO_FEW}\".", "",
        *to_markdown(display_table(table)), "",
        "## How the slices are made", "",
        "- **Weight class group:** the same groups as the age x weight class test (lighter = Fly-, Bantam-, "
        "Featherweight and the three women's divisions below featherweight; middle = Light-, Welter-, "
        "Middleweight; heavy = Light Heavyweight and Heavyweight; other = catch weight, Women's Featherweight "
        "and anything else).",
        "- **Experience (fewer fights):** UFC fights before this one of the less experienced fighter.",
        "- **Layoff (longer of the two):** the longer of the two fighters' gaps since their last UFC fight (6 months = 183 days, "
        "18 months = 548 days). A debut has no gap and is ignored; \"both debuting\" = neither had one.",
        "- **How it ended:** decision (unanimous, split, majority) or finish (KO/TKO, submission, doctor "
        "stoppage, and the 4 DQs). This is only known after the fight, so it describes outcomes rather than "
        "anything the model could use.", "",
        "## What the intervals support", "",
        *[f"- {s}" for s in readings(table)], "",
        "Comparing every pair of groups in six slices is many comparisons, so even a clear-looking gap "
        "can be chance. Treat any of these only as an idea for a pre-registered test.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def load(pred_path: Path = PREDICTIONS, processed: Path = PROCESSED) -> pd.DataFrame:
    preds = pd.read_csv(pred_path)
    features = pd.read_csv(processed / "features.csv", usecols=[
        "fight_id", "weight_class", "title_fight", "r_n_fights", "b_n_fights",
        "r_days_since_last", "b_days_since_last"])
    fights = pd.read_csv(processed / "fights.csv", usecols=["fight_id", "method"])
    return add_groups(preds, features, fights)


def main() -> None:
    table = analyse(load())
    write_report(table)
    print(display_table(table).to_string(index=False))
    print(f"Wrote {REPORT_MD} and {REPORT_CSV}")


if __name__ == "__main__":
    main()

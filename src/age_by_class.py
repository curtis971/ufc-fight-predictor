"""Pre-registered candidate: age x weight-class group (reports/preregistration_age_by_weight_class.md).

    python src/age_by_class.py     # the one walk-forward run + descriptive age effects

The current model (train.py's FEATURE_COLS, make_model) plus diff_age interactions
for the lighter, heavy and other weight-class groups; middle is the reference (its
age weight is diff_age's). Run through the harness (src/evaluate.py's compare) with
the strict rule: whole 95% interval below 0 AND lower log loss in >= 4 of 5 years.
Never promoted automatically; the app and saved model are not changed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as ev  # noqa: E402
from src.train import FEATURE_COLS, both_corners, make_model  # noqa: E402

NAME = "age_by_weight_class"
REPORT = ev.REPORTS / "age_by_weight_class.md"
MIN_YEAR_WINS = 4
GROUP_OF = {
    "Flyweight": "lighter", "Bantamweight": "lighter", "Featherweight": "lighter",
    "Women's Strawweight": "lighter", "Women's Flyweight": "lighter", "Women's Bantamweight": "lighter",
    "Lightweight": "middle", "Welterweight": "middle", "Middleweight": "middle",
    "Light Heavyweight": "heavy", "Heavyweight": "heavy",
}                                   # anything else (Other, Women's Featherweight, blank) -> "other"
GROUPS = ["lighter", "middle", "heavy", "other"]
INTERACTED = ["lighter", "heavy", "other"]          # middle = reference
AGE_X = [f"diff_age_x_{g}" for g in INTERACTED]
COLUMNS = FEATURE_COLS + AGE_X
DESCRIPTIVE_BOOT, DESCRIPTIVE_SEED = 200, 20261126


def weight_group(weight_class) -> str:
    return GROUP_OF.get(weight_class, "other") if isinstance(weight_class, str) else "other"


def with_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """df's model inputs plus the three diff_age x group columns (NaN age stays NaN)."""
    group = df["weight_class"].map(weight_group)
    X = df[FEATURE_COLS].copy()
    for g, col in zip(INTERACTED, AGE_X):
        X[col] = np.where(group == g, df["diff_age"], 0.0)
        X.loc[df["diff_age"].isna(), col] = np.nan
    return X


def fit(train: pd.DataFrame):
    model = make_model().fit(*both_corners(with_interactions(train), train["r_win"].to_numpy(int)))

    def predict(X: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(with_interactions(X))[:, 1]

    predict.model = model
    return predict


fit.columns = COLUMNS
fit.min_year_wins = MIN_YEAR_WINS


# ------------------------------------------------------------- descriptive part
def age_weights(model) -> dict[str, float]:
    """Each group's age weight per year of age difference (log-odds, raw units)."""
    w = model.named_steps["logreg"].coef_[0] / model.named_steps["scale"].scale_
    w = dict(zip(COLUMNS, w))
    base = w["diff_age"]
    return {"middle": base, **{g: base + w[f"diff_age_x_{g}"] for g in INTERACTED}}


def descriptive(df: pd.DataFrame, n_boot: int = DESCRIPTIVE_BOOT, seed: int = DESCRIPTIVE_SEED) -> pd.DataFrame:
    """Age weight per group in a fit on all of df, with a bootstrap 95% interval."""
    y = df["r_win"].to_numpy(int)
    point = age_weights(make_model().fit(*both_corners(with_interactions(df), y)))
    rng = np.random.default_rng(seed)
    draws = {g: [] for g in GROUPS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        s = df.iloc[idx].reset_index(drop=True)
        wb = age_weights(make_model().fit(*both_corners(with_interactions(s), y[idx])))
        for g in GROUPS:
            draws[g].append(wb[g])
    groups = df["weight_class"].map(weight_group)
    rows = []
    for g in GROUPS:
        lo, hi = np.percentile(draws[g], [2.5, 97.5])
        rows.append({"group": g, "fights": int((groups == g).sum()), "weight": point[g], "low": lo, "high": hi})
    return pd.DataFrame(rows)


def write_report(r: dict, desc: pd.DataFrame, path: Path = REPORT) -> None:
    b, base, cand = r["log_loss_diff"], r["baseline_scores"], r["candidate_scores"]
    years = [y for y in base.index if y != "pooled"]
    lines = [
        "# Age x weight class (pre-registered)", "",
        "Rules: `reports/preregistration_age_by_weight_class.md` (committed before this run). "
        "Code: `src/age_by_class.py`. Run once.", "",
        "## Walk-forward result", "",
        "| | Fights | Accuracy | Log loss | Brier |", "|---|---:|---:|---:|---:|",
        *[f"| {name} | {int(t.at['pooled', 'fights']):,} | {t.at['pooled', 'accuracy']:.2%} | "
          f"{t.at['pooled', 'log_loss']:.4f} | {t.at['pooled', 'brier']:.4f} |"
          for name, t in (("Current model (baseline)", base), ("age_by_weight_class", cand))], "",
        "| Test year | Fights | Baseline log loss | Candidate log loss | Candidate better |",
        "|---|---:|---:|---:|---|",
        *[f"| {y} | {int(base.at[y, 'fights'])} | {base.at[y, 'log_loss']:.4f} | {cand.at[y, 'log_loss']:.4f} | "
          f"{'yes' if cand.at[y, 'log_loss'] < base.at[y, 'log_loss'] else 'no'} |" for y in years], "",
        f"Log loss difference (candidate − baseline, negative = candidate better): **{b['mean']:+.5f}**, "
        f"95% interval **[{b['ci_low']:+.5f}, {b['ci_high']:+.5f}]** (paired bootstrap, {b['n_boot']:,} "
        f"resamples, seed {b['seed']}). Better in **{r['year_wins']} of {len(years)}** test years.", "",
        f"Rule: {r['rule']}.", "",
        f"**Verdict: {r['verdict']}.**", "",
    ]
    if r["verdict"] != "PROMOTE":
        lines += ["This is a **null result**: a separate age weight per weight-class group did not clearly "
                  "predict better than one age weight for all divisions. That is a useful finding: the "
                  "model's single age input already captures what these test years can show.", ""]
    else:
        lines += ["Even so, the test years are shared with every earlier experiment, so this only means "
                  "\"worth retesting on fresh fights\", not \"proven\". Nothing was promoted.", ""]
    lines += [
        "## Age effect per group (descriptive only, not part of the test)", "",
        f"Fit on all {int(desc['fights'].sum()):,} training fights (data to 21 Nov 2026). Weight = change in "
        "log-odds per year of age difference (negative = the older fighter is less likely to win). "
        f"95% interval from {DESCRIPTIVE_BOOT} bootstrap resamples (seed {DESCRIPTIVE_SEED}). Odds "
        "multiplier = how the odds change for being 5 years younger.", "",
        "| Group | Fights | Age weight / year | 95% interval | Odds × for 5 years younger |",
        "|---|---:|---:|---|---:|",
        *[f"| {d.group} | {d.fights:,} | {d.weight:+.4f} | {d.low:+.4f} to {d.high:+.4f} | "
          f"{np.exp(-5 * d.weight):.2f} |" for d in desc.itertuples()], "",
        "Groups: lighter = Flyweight, Bantamweight, Featherweight, Women's Strawweight, Women's Flyweight, "
        "Women's Bantamweight; middle = Lightweight, Welterweight, Middleweight; heavy = Light "
        "Heavyweight, Heavyweight; other = Other (no named division) and Women's Featherweight.", "",
        "The app and the saved model are unchanged.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = ev.load_data()
    ev.old_split_check(df)
    r = ev.compare(fit, NAME, df, min_year_wins=MIN_YEAR_WINS)
    desc = descriptive(df)
    write_report(r, desc)
    b = r["log_loss_diff"]
    print(f"{NAME}: diff {b['mean']:+.5f} [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}], "
          f"better in {r['year_wins']} of 5 years -> {r['verdict']}")
    print(desc.to_string(index=False))
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()

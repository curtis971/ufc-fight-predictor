"""Feature ablation of the current Glicko model (a report, not a promotion test).

For each input group of train.py's FEATURE_COLS, a candidate is the current
recipe (corner-neutral logistic regression, no intercept) refit WITHOUT that
group. One more candidate keeps only the rating group. Each is scored with the
harness (src/evaluate.py: same walk-forward folds, paired bootstrap of the
per-fight log loss difference against the current model).

Run from the project folder:  python src/ablation.py
Writes reports/feature_ablation.md and rows in reports/experiments.csv
(verdict "ABLATION (not a promotion test)"). Changes no model, data or app file.
"""

import datetime
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.evaluate as ev  # noqa: E402
from src.features import FEATURE_LABELS  # noqa: E402
from src.train import FEATURE_COLS, RATING_FEATURE, both_corners, make_model  # noqa: E402

VERDICT = "ABLATION (not a promotion test)"
REPORT = ev.REPORTS / "feature_ablation.md"
# The rating and any companion columns count as one group. The rating deviation
# is not a model input, so the group is the rating alone.
RATING_GROUP = [c for c in FEATURE_COLS if c == RATING_FEATURE or c.startswith(f"{RATING_FEATURE}_")]
GROUPS: dict[str, list[str]] = {"glicko": RATING_GROUP, **{
    c.removeprefix("diff_"): [c] for c in FEATURE_COLS if c not in RATING_GROUP}}
ADDS_NOTHING = 0.001  # |difference| below this AND interval includes 0


def with_columns(cols: list[str]) -> ev.Candidate:
    """The current recipe on a subset of its columns (order kept)."""
    def fit(train: pd.DataFrame) -> ev.Predict:
        model = make_model().fit(*both_corners(train[cols], train["r_win"].to_numpy(int)))
        return lambda X: model.predict_proba(X[cols])[:, 1]

    fit.columns = cols
    return fit


def without(group: str) -> ev.Candidate:
    return with_columns([c for c in FEATURE_COLS if c not in GROUPS[group]])


def candidates() -> dict[str, ev.Candidate]:
    out = {f"ablate_{g}": without(g) for g in GROUPS}
    out["ablate_all_but_glicko"] = with_columns(RATING_GROUP)
    return out


def label(name: str) -> str:
    g = name.removeprefix("ablate_")
    if g == "all_but_glicko":
        return "Everything except the Glicko rating"
    return FEATURE_LABELS[GROUPS[g][0].removeprefix("diff_")]


def reading(row) -> str:
    if row.name == "ablate_all_but_glicko":
        return "–"
    if abs(row["diff"]) < ADDS_NOTHING and row["ci_low"] <= 0 <= row["ci_high"]:
        return "adds nothing"
    if row["ci_low"] > 0:
        return "matters (removing it clearly hurts)"
    return "small, uncertain"


def run(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = ev.load_data() if df is None else df
    rows, base_ll, base_acc = {}, None, None
    for name, cand in candidates().items():
        r = ev.compare(cand, name, df, out_dir=None)
        b, cs = r["log_loss_diff"], r["candidate_scores"]
        base_ll = r["baseline_scores"].loc["pooled", "log_loss"]
        base_acc = r["baseline_scores"].loc["pooled", "accuracy"]
        rows[name] = {"removed": label(name), "inputs": len(cand.columns),
                      "log_loss": cs.loc["pooled", "log_loss"], "diff": b["mean"],
                      "ci_low": b["ci_low"], "ci_high": b["ci_high"], "years_better": r["year_wins"],
                      "accuracy": cs.loc["pooled", "accuracy"]}
        ev.log_experiment({**r, "candidate": name, "verdict": VERDICT})
    t = pd.DataFrame(rows).T
    t["reading"] = t.apply(reading, axis=1)
    t.attrs.update(base_log_loss=base_ll, base_accuracy=base_acc)
    return t


def write_report(t: pd.DataFrame, path: Path = REPORT) -> None:
    one = t.drop(index="ablate_all_but_glicko").sort_values("diff", ascending=False)
    rows = [f"| {r.removed} | {r.log_loss:.4f} | {r['diff']:+.4f} | {r.ci_low:+.4f} to {r.ci_high:+.4f} "
            f"| {r.years_better} | {r.accuracy:.2%} | {r.reading} |" for _, r in one.iterrows()]
    a = t.loc["ablate_all_but_glicko"]
    path.write_text(f"""# Feature ablation of the current Glicko model

Date: {datetime.date.today().isoformat()}. Code: `src/ablation.py` (`python src/ablation.py`).
This is a report, **not a promotion test**: nothing was removed from the real model.

Each row refits the current recipe (corner-neutral logistic regression, no
intercept, trained on both corner orderings) without one input. It is scored on
the same walk-forward folds (2022 to Aug 2026, 2,357 fights) and compared with
the current model by paired bootstrap (2,000 resamples, seed 20261126). Each was
run once.

- **Difference** = log loss without the feature minus the current model's
  {t.attrs['base_log_loss']:.4f}. **Positive = removing it hurts**, so the feature helps.
- **Years better** = test years (of 5) where the model *without* it had lower log loss.
- **"Adds nothing"** = the difference is under {ADDS_NOTHING} in size AND the 95% interval includes 0.
- The rating group is the Glicko rating alone: its rating deviation is not a model input.

Current model: log loss {t.attrs['base_log_loss']:.4f}, accuracy {t.attrs['base_accuracy']:.2%}.

## Remove one feature

| Removed | Log loss | Difference | 95% interval | Years better | Accuracy | Reading |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

## Keep only the Glicko rating

| Model | Log loss | Difference | 95% interval | Years better | Accuracy |
|---|---|---|---|---|---|
| Glicko rating alone | {a.log_loss:.4f} | {a['diff']:+.4f} | {a.ci_low:+.4f} to {a.ci_high:+.4f} | {a.years_better} | {a.accuracy:.2%} |

<!-- The reading below was written by hand after the single run; rerunning this script overwrites the whole file, so the reading must be added again. -->
""", encoding="utf-8")


def main() -> None:
    t = run()
    write_report(t)
    pd.set_option("display.width", 200)
    print(t.to_string(float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()

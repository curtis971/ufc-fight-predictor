"""Pre-registered candidate: slope-only Platt scaling (reports/preregistration_calibration.md).

    python src/calibration_test.py     # the one walk-forward run

For each walk-forward fold: the baseline model (fitted on all fights before the test
year), and one slope `a` fitted on out-of-fold log-odds from the 5 calendar years
before the test year (each predicted by a model trained only on fights before that
year), slope only, no intercept, both corner orders. Prediction: sigmoid(a * z),
computed from |z| and mirrored so swapping corners gives exactly 1 - p.
Strict rule: whole 95% interval below 0 AND lower log loss in >= 4 of 5 years.
Never promoted automatically; the app and saved model are not changed. Not a
candidate in the pre-registered retest.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as ev  # noqa: E402
from src.train import FEATURE_COLS, both_corners, make_model  # noqa: E402

NAME = "platt_slope"
REPORT = ev.REPORTS / "calibration_test.md"
CAL_YEARS = 5
MIN_YEAR_WINS = 4


def test_year_of(train: pd.DataFrame) -> int:
    """The fold's test year: training holds every fight before 1 January of it."""
    return int(train["date"].max().year) + 1


def fit_base(train: pd.DataFrame):
    return make_model().fit(*both_corners(train[FEATURE_COLS], train["r_win"].to_numpy(int)))


def calibration_data(train: pd.DataFrame, n_years: int = CAL_YEARS) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Out-of-fold log-odds and results for the n_years calendar years before the test
    year, each predicted by a base model trained only on fights before that year."""
    year = test_year_of(train)
    zs, ys, years = [], [], []
    for k in range(year - n_years, year):
        start, end = pd.Timestamp(year=k, month=1, day=1), pd.Timestamp(year=k + 1, month=1, day=1)
        before, inside = train[train["date"] < start], train[(train["date"] >= start) & (train["date"] < end)]
        if len(inside) == 0 or len(before) == 0:
            continue
        zs.append(fit_base(before).decision_function(inside[FEATURE_COLS]))
        ys.append(inside["r_win"].to_numpy(int))
        years.append(k)
    return np.concatenate(zs), np.concatenate(ys), years


def fit_slope(z: np.ndarray, y: np.ndarray) -> float:
    """Slope a of p = sigmoid(a z), no intercept, both corner orders, a in [0.05, 10]."""
    return ev.fit_temperature(z, y)


def symmetric_sigmoid(a: float, z: np.ndarray) -> np.ndarray:
    """sigmoid(a z) from |z|, mirrored: swapping corners (z -> -z) gives exactly 1 - p."""
    z = np.asarray(z, dtype=float)
    q = 1 / (1 + np.exp(-a * np.abs(z)))
    return np.where(z >= 0, q, 1 - q)


def fit(train: pd.DataFrame):
    model = fit_base(train)
    z_cal, y_cal, years = calibration_data(train)
    a = fit_slope(z_cal, y_cal)

    def predict(X: pd.DataFrame) -> np.ndarray:
        return symmetric_sigmoid(a, model.decision_function(X[FEATURE_COLS]))

    predict.slope, predict.cal_fights, predict.cal_years = a, len(y_cal), years
    predict.test_year = test_year_of(train)
    return predict


fit.columns = FEATURE_COLS
fit.min_year_wins = MIN_YEAR_WINS


# ------------------------------------------------------------- report
def plain_words(a: float) -> str:
    seventy = float(symmetric_sigmoid(a, np.log(0.7 / 0.3)))
    if abs(a - 1) < 0.02:
        verdict = "about right: no real change"
    elif a < 1:
        verdict = "slightly over-confident" if a > 0.9 else "over-confident"
    else:
        verdict = "slightly under-confident" if a < 1.1 else "under-confident"
    return f"{verdict} (a 70% pick becomes {seventy:.1%})"


def write_report(r: dict, slopes: list[dict], path: Path = REPORT) -> None:
    b, base, cand = r["log_loss_diff"], r["baseline_scores"], r["candidate_scores"]
    years = [y for y in base.index if y != "pooled"]
    lines = [
        "# Calibration test: slope-only Platt scaling (pre-registered)", "",
        "Rules: `reports/preregistration_calibration.md` (committed before this code was written). "
        "Code: `src/calibration_test.py`. Run once.", "",
        "## Walk-forward result", "",
        "| | Fights | Accuracy | Log loss | Brier |", "|---|---:|---:|---:|---:|",
        *[f"| {name} | {int(t.at['pooled', 'fights']):,} | {t.at['pooled', 'accuracy']:.2%} | "
          f"{t.at['pooled', 'log_loss']:.4f} | {t.at['pooled', 'brier']:.4f} |"
          for name, t in (("Current model (baseline)", base), ("platt_slope", cand))], "",
        "| Test year | Fights | Baseline log loss | Candidate log loss | Candidate better |",
        "|---|---:|---:|---:|---|",
        *[f"| {y} | {int(base.at[y, 'fights'])} | {base.at[y, 'log_loss']:.4f} | {cand.at[y, 'log_loss']:.4f} | "
          f"{'yes' if cand.at[y, 'log_loss'] < base.at[y, 'log_loss'] else 'no'} |" for y in years], "",
        f"Log loss difference (candidate − baseline, negative = candidate better): **{b['mean']:+.5f}**, "
        f"95% interval **[{b['ci_low']:+.5f}, {b['ci_high']:+.5f}]** (paired bootstrap, {b['n_boot']:,} "
        f"resamples, seed {b['seed']}). Better in **{r['year_wins']} of {len(years)}** test years.", "",
        f"Rule: {r['rule']}.", "",
        f"**Verdict: {r['verdict']}.**", "",
        "## Fitted slope per fold", "",
        "`a` < 1 = the model was over-confident on the calibration years (its chances get pulled "
        "towards 50%); `a` > 1 = under-confident.", "",
        "| Test year | Calibration years | Calibration fights | Slope a | In plain words |",
        "|---|---|---:|---:|---|",
        *[f"| {s['test_year']} | {min(s['years'])}-{max(s['years'])} | {s['fights']:,} | {s['slope']:.3f} | "
          f"{plain_words(s['slope'])} |" for s in slopes], "",
    ]
    if r["verdict"] != "PROMOTE":
        lines += ["This is a **null result**: rescaling the model's log-odds did not clearly improve its "
                  "probabilities. That is a useful finding: it supports reading the model's percentages at "
                  "face value.", ""]
    else:
        lines += ["Even so, the test years are shared with every earlier experiment, so this only means "
                  "\"worth retesting on fresh fights\", not \"proven\". Nothing was promoted.", ""]
    lines += ["A slope can't change which fighter is favoured, so accuracy is the same as the baseline's "
              "except for exact 50% fights. The app and the saved model are unchanged.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = ev.load_data()
    ev.old_split_check(df)
    slopes = []

    def recording(train: pd.DataFrame):
        p = fit(train)
        slopes.append({"test_year": p.test_year, "years": p.cal_years, "fights": p.cal_fights, "slope": p.slope})
        return p

    recording.min_year_wins = MIN_YEAR_WINS
    r = ev.compare(recording, NAME, df, min_year_wins=MIN_YEAR_WINS)
    write_report(r, slopes)
    b = r["log_loss_diff"]
    print(f"{NAME}: diff {b['mean']:+.5f} [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}], "
          f"better in {r['year_wins']} of 5 years -> {r['verdict']}")
    for s in slopes:
        print(f"  {s['test_year']}: slope {s['slope']:.3f} on {s['fights']:,} fights ({plain_words(s['slope'])})")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()

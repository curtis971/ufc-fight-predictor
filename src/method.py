"""How will the fight end? A corner-neutral model of the finish method.

Classes (decided fights only; draws, no contests and the few DQs are left out):
  KO/TKO      (includes doctor's stoppage)
  Submission
  Decision    (unanimous, split and majority)

This describes how the FIGHT ends, not who wins, so it is corner-neutral by
construction: every input is symmetric in the two fighters, either
  sum_<stat>  = red + blue          or
  gap_<stat>  = |red - blue|
of the leakage-safe pre-fight stats in features.csv (features.py: each fight only
sees fights on earlier dates), plus the weight-class group, scheduled rounds
(5 vs 3) and the title-fight flag. Swapping the fighters cannot change any input.

Model: multinomial logistic regression (blanks filled with the training median,
inputs standardized, C = 1, nothing tuned). Evaluated with the same walk-forward
folds as the win model (src/evaluate.py: test 2022-2026, train on every fight
before 1 Jan of the test year) against two baselines:
  (a) overall base rates of the training fold
  (b) base rates by weight-class group x scheduled rounds of the training fold,
      smoothed toward (a) with PRIOR_STRENGTH pseudo-fights so small cells never
      give a 0% class.
PROMOTE only if the whole 95% paired-bootstrap interval of (model - b) log loss
is below 0 AND the model beats (b) in at least 4 of 5 test years.

Run from the project folder:  python src/method.py
Writes models/method_model.joblib, models/method_metrics.json, a row in
reports/experiments.csv and reports/method_model.md. It does not touch the win
model (train.py, model.joblib, features.csv, metrics.json).
"""

import datetime
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import FEATURES, PROCESSED, normalize_weight_class  # noqa: E402

# The harness (src/evaluate.py, which pulls in train.py) is imported only where it is
# used, so the app can load this module without it.
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 20261126
N_FOLDS = 5
MODEL_PATH = MODELS / "method_model.joblib"
METRICS_PATH = MODELS / "method_metrics.json"
REPORT_PATH = REPORTS / "method_model.md"
CANDIDATE_NAME = "method_model_vs_class_rounds_rates"

CLASSES = ["KO/TKO", "Submission", "Decision"]
DISTANCE = CLASSES.index("Decision")
METHOD_CLASS = {
    "KO/TKO": "KO/TKO", "TKO - Doctor's Stoppage": "KO/TKO",
    "Submission": "Submission",
    "Decision - Unanimous": "Decision", "Decision - Split": "Decision", "Decision - Majority": "Decision",
}
# Women's featherweight has too few fights to stand alone (29 in all).
GROUP_MERGE = {"Women's Featherweight": "Women's Bantamweight"}
WEIGHT_GROUPS = ["Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight", "Lightweight",
                 "Featherweight", "Bantamweight", "Flyweight", "Women's Bantamweight",
                 "Women's Flyweight", "Women's Strawweight", "Other"]
STATS = list(FEATURES)  # every per-fighter pre-fight stat in features.csv
PRIOR_STRENGTH = 10.0   # baseline (b): pseudo-fights at the overall rates per cell
MIN_YEAR_WINS = 4
N_BOOT = 2000
EPS = 1e-15

SYMMETRIC_COLS = [f"sum_{s}" for s in STATS] + [f"gap_{s}" for s in STATS]
INPUT_COLS = (SYMMETRIC_COLS + ["no_stats_count", "five_rounds", "title_fight"]
              + [f"wc_{g}" for g in WEIGHT_GROUPS])


# --------------------------------------------------------------------------- data
def weight_group(name) -> str:
    """features.csv's normalized weight class -> the model's group."""
    g = normalize_weight_class(str(name))
    g = GROUP_MERGE.get(g, g)
    return g if g in WEIGHT_GROUPS else "Other"


def five_rounds(time_format) -> int:
    return int(str(time_format).startswith("5 Rnd"))


def method_frame(features: pd.DataFrame, fights: pd.DataFrame) -> pd.DataFrame:
    """Decided fights from the unified-rules era with a method class.

    `features` = features.csv (or build_features output); `fights` supplies the
    target (method) and the scheduled format. Nothing else from the fight is used.
    """
    from src.train import TRAIN_FROM
    df = features.merge(fights[["fight_id", "method", "time_format"]], on="fight_id",
                        how="left", validate="one_to_one")
    df["method_class"] = df["method"].map(METHOD_CLASS)
    keep = (df["result_status"] == "win") & df["method_class"].notna() & (df["date"] >= TRAIN_FROM)
    df = df[keep].sort_values(["date", "fight_id"]).reset_index(drop=True)
    df["y"] = df["method_class"].map(CLASSES.index).astype(int)
    df["weight_group"] = df["weight_class"].map(weight_group)
    df["five_rounds"] = df["time_format"].map(five_rounds)
    return df


def load_method_data(processed: Path = PROCESSED) -> pd.DataFrame:
    feats = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    fights = pd.read_csv(processed / "fights.csv", parse_dates=["date"])
    return method_frame(feats, fights)


def symmetric_inputs(r: pd.DataFrame, b: pd.DataFrame, weight_groups, rounds5, title) -> pd.DataFrame:
    """The model's inputs from two aligned tables of per-fighter stats (columns = STATS).
    Only sums and absolute differences, so swapping r and b gives identical inputs."""
    r = r[STATS].astype(float).reset_index(drop=True)
    b = b[STATS].astype(float).reset_index(drop=True)
    X = pd.concat([(r + b).add_prefix("sum_"), (r - b).abs().add_prefix("gap_")], axis=1)
    # A fighter with no fight minutes yet has blank rates: count them (0, 1 or 2).
    X["no_stats_count"] = r["slpm"].isna().astype(int) + b["slpm"].isna().astype(int)
    X["five_rounds"] = np.asarray(rounds5, dtype=float)
    X["title_fight"] = np.asarray(title, dtype=float)
    wg = pd.Series(np.asarray(weight_groups, dtype=object))
    for g in WEIGHT_GROUPS:
        X[f"wc_{g}"] = (wg == g).astype(float).to_numpy()
    return X[INPUT_COLS]


def inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for rows of method_frame (r_<stat> / b_<stat> columns)."""
    r = df[[f"r_{s}" for s in STATS]].set_axis(STATS, axis=1)
    b = df[[f"b_{s}" for s in STATS]].set_axis(STATS, axis=1)
    return symmetric_inputs(r, b, df["weight_group"], df["five_rounds"], df["title_fight"])


# ------------------------------------------------------------------------- models
def make_model() -> Pipeline:
    return Pipeline([
        ("fill_blanks", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(C=1.0, max_iter=5000)),  # lbfgs: multinomial
    ])


def fit_model(train: pd.DataFrame) -> Pipeline:
    return make_model().fit(inputs(train), train["y"].to_numpy())


def predict_model(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(inputs(df))


def overall_rates(train: pd.DataFrame) -> np.ndarray:
    return np.bincount(train["y"], minlength=len(CLASSES)) / len(train)


def fit_base_rates_overall(train: pd.DataFrame):
    p = overall_rates(train)
    return lambda df: np.tile(p, (len(df), 1))


def fit_base_rates_cell(train: pd.DataFrame, prior: float = PRIOR_STRENGTH):
    """Baseline (b): class rates per (weight group, scheduled rounds), smoothed toward overall."""
    overall = overall_rates(train)
    counts = (pd.crosstab([train["weight_group"], train["five_rounds"]], train["y"])
              .reindex(columns=range(len(CLASSES)), fill_value=0))
    rates = (counts + prior * overall).div(counts.sum(axis=1) + prior, axis=0)

    def predict(df: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([df["weight_group"], df["five_rounds"]])
        out = rates.reindex(keys).to_numpy(dtype=float, copy=True)
        missing = np.isnan(out).any(axis=1)
        out[missing] = overall
        return out

    predict.table = rates
    return predict


# ---------------------------------------------------------------------- scoring
def per_fight_log_loss(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], EPS, 1))


def scores(y: np.ndarray, P: np.ndarray) -> dict:
    return {"log_loss": float(per_fight_log_loss(y, P).mean()),
            "accuracy": float(np.mean(P.argmax(axis=1) == y))}


def distance_calibration(y: np.ndarray, P: np.ndarray) -> pd.DataFrame:
    """10 equal-width bins of P(goes the distance) vs how often it did."""
    p = P[:, DISTANCE]
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    t = pd.DataFrame({"pred": p, "went": (y == DISTANCE).astype(float), "bin": bins}).groupby(
        "bin", observed=False).agg(predicted=("pred", "mean"), actual=("went", "mean"),
                                   fights=("went", "size"))
    t.index = t.index.astype(str)
    return t


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    """One row per test fight: fold, y, and each method's three probabilities."""
    from src.evaluate import folds
    parts = []
    for year, start, train, test in folds(df):
        preds = {"model": predict_model(fit_model(train), test),
                 "base_overall": fit_base_rates_overall(train)(test),
                 "base_class_rounds": fit_base_rates_cell(train)(test)}
        part = pd.DataFrame({"fight_id": test["fight_id"].to_numpy(), "date": test["date"].to_numpy(),
                             "fold": year, "y": test["y"].to_numpy(),
                             "train_fights": len(train), "train_last": train["date"].max()})
        for name, P in preds.items():
            for k, c in enumerate(CLASSES):
                part[f"{name}:{c}"] = P[:, k]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


METHODS = ["model", "base_overall", "base_class_rounds"]


def probs(pred: pd.DataFrame, name: str) -> np.ndarray:
    return pred[[f"{name}:{c}" for c in CLASSES]].to_numpy()


def evaluate(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    from src.evaluate import paired_bootstrap
    pred = walk_forward(df)
    table = {}
    for name in METHODS:
        rows = {int(yr): {"fights": len(g), **scores(g.y.to_numpy(), probs(g, name))}
                for yr, g in pred.groupby("fold")}
        rows["pooled"] = {"fights": len(pred), **scores(pred.y.to_numpy(), probs(pred, name))}
        table[name] = rows
    y = pred.y.to_numpy()
    diff = per_fight_log_loss(y, probs(pred, "model")) - per_fight_log_loss(y, probs(pred, "base_class_rounds"))
    boot = paired_bootstrap(diff, n_boot, seed)
    years = [k for k in table["model"] if k != "pooled"]
    wins = sum(table["model"][k]["log_loss"] < table["base_class_rounds"][k]["log_loss"] for k in years)
    verdict = "PROMOTE" if boot["ci_high"] < 0 and wins >= MIN_YEAR_WINS else "DON'T PROMOTE"
    calib = pd.concat({n: distance_calibration(y, probs(pred, n)) for n in METHODS}, axis=1)
    actual = np.bincount(y, minlength=len(CLASSES)) / len(y)
    return {"pred": pred, "scores": table, "log_loss_diff": boot, "year_wins": wins,
            "years": len(years), "verdict": verdict, "calibration": calib,
            "test_class_shares": dict(zip(CLASSES, actual.round(4).tolist())),
            "rule": ("PROMOTE only if the whole 95% interval of (model - baseline b) log loss is below 0 "
                     f"AND the model has lower log loss than baseline (b) in at least {MIN_YEAR_WINS} "
                     f"of {N_FOLDS} test years")}


# --------------------------------------------------------------------- app helper
def matchup_inputs(a: pd.Series, b: pd.Series, weight_class: str, rounds5: bool, title: bool) -> pd.DataFrame:
    """Inputs for one hypothetical fight. a, b: rows of features.current_stats()."""
    r = pd.DataFrame([a[STATS]]).astype(float)
    bb = pd.DataFrame([b[STATS]]).astype(float)
    return symmetric_inputs(r, bb, [weight_group(weight_class)], [int(rounds5)], [int(title)])


def matchup_weight_class(a: pd.Series, b: pd.Series) -> str:
    """Symmetric choice for the app: their shared latest division, else 'Other' (a catchweight-like bout)."""
    return a["division"] if a["division"] == b["division"] else "Other"


def predict_method(bundle: dict, a: pd.Series, b: pd.Series, weight_class: str,
                   rounds5: bool = False, title: bool = False) -> dict:
    """{'KO/TKO': p, 'Submission': p, 'Decision': p} for one matchup."""
    P = bundle["model"].predict_proba(matchup_inputs(a, b, weight_class, rounds5, title))[0]
    return dict(zip(bundle["classes"], P.tolist()))


def load_method_model(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


# ------------------------------------------------------------------------- report
def _table_md(res: dict) -> str:
    s, lines = res["scores"], []
    lines.append("| Test year | Fights | Model log loss | (a) overall | (b) class × rounds | Model − (b) "
                 "| Model acc. | (a) acc. | (b) acc. |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for k in s["model"]:
        m, a, b = s["model"][k], s["base_overall"][k], s["base_class_rounds"][k]
        label = "**Pooled**" if k == "pooled" else str(k)
        lines.append(f"| {label} | {m['fights']:,} | {m['log_loss']:.4f} | {a['log_loss']:.4f} | "
                     f"{b['log_loss']:.4f} | {m['log_loss'] - b['log_loss']:+.4f} | {m['accuracy']:.1%} | "
                     f"{a['accuracy']:.1%} | {b['accuracy']:.1%} |")
    return "\n".join(lines)


def _calib_md(res: dict) -> str:
    c = res["calibration"]
    lines = ["| P(goes the distance) | Fights | Model predicted | Actually went the distance |",
             "|---|---|---|---|"]
    for bin_, row in c["model"].iterrows():
        if row["fights"] == 0:
            continue
        lines.append(f"| {bin_} | {int(row['fights']):,} | {row['predicted']:.1%} | {row['actual']:.1%} |")
    return "\n".join(lines)


def write_report(res: dict, bundle: dict, path: Path = REPORT_PATH, date: str | None = None) -> None:
    b = res["log_loss_diff"]
    date = date or datetime.date.today().isoformat()
    shares = ", ".join(f"{k} {v:.1%}" for k, v in res["test_class_shares"].items())
    promoted = res["verdict"] == "PROMOTE"
    path.write_text(f"""# How will the fight end? (method model)

Date: {date}. Code: `src/method.py` (`python src/method.py`). Model file:
`models/method_model.joblib`; metrics: `models/method_metrics.json`.

## What it predicts

For a decided fight: **KO/TKO** (including doctor's stoppage), **Submission**
or **Decision** (all types). Draws, no contests and disqualifications are left
out. It describes how the fight ends, **not who wins**.

## Inputs (corner-neutral by construction)

- For each of the {len(STATS)} pre-fight stats in `features.csv` (finish rate,
  strikes landed/absorbed per minute, striking and takedown accuracy/defense,
  knockdowns, takedowns and sub attempts per 15 min, Glicko rating, age, height,
  reach, prior fights, win rate, streak, layoff): the **sum** of the two fighters
  and the **absolute difference**. Never red minus blue, so swapping the fighters
  gives exactly the same inputs.
- How many of the two fighters have no fight minutes yet (0, 1, 2).
- Weight-class group (Women's featherweight merged into women's bantamweight;
  catch weight, open weight and the rest = Other), scheduled rounds (5 vs 3),
  title fight.
- All stats are the leakage-safe pre-fight values (each fight only sees fights
  on earlier dates). Nothing from the fight itself is used except the target.

Model: multinomial logistic regression, blanks filled with the training median,
inputs standardized, C = 1. Nothing was tuned.

## Evaluation

Same walk-forward folds as the win model: each test year 2022–2026 is predicted
by a model trained on every decided fight from 2001 up to 1 Jan of that year.
Test fights: {res['scores']['model']['pooled']['fights']:,} (class shares: {shares}).
That is the win model's test set minus its disqualifications, which have no method class.

Baselines, refit inside every fold:

- **(a)** overall base rates of the training data;
- **(b)** base rates by weight-class group × scheduled rounds, smoothed toward
  (a) with {PRIOR_STRENGTH:.0f} pseudo-fights per cell (so a small cell never says 0%).

Log loss is the multiclass log loss (a uniform guess scores {np.log(3):.4f});
accuracy is how often the most likely class happened.

{_table_md(res)}

**Model − (b), pooled:** {b['mean']:+.4f} log loss, 95% interval
[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] (paired bootstrap, {b['n_boot']:,}
resamples of {b['fights']:,} fights, seed {b['seed']}). The model beats (b) in
**{res['year_wins']} of {res['years']}** test years.

Rule: {res['rule']}.

## Verdict: {res['verdict']}

{"The app shows the model's three probabilities and a 'goes the distance' headline on the Predict tab, and a 'Goes the distance' column on the Fight card tab." if promoted else "The app is unchanged."}

## Calibration of "goes the distance" (pooled test fights, model)

{_calib_md(res)}

## Final model

Refit on all {bundle['fights']:,} decided fights from {bundle['trained_on']}.
""", encoding="utf-8")


def main() -> None:
    from src.evaluate import log_experiment
    df = load_method_data()
    res = evaluate(df)
    final = fit_model(df)
    bundle = {"model": final, "classes": CLASSES, "inputs": INPUT_COLS, "stats": STATS,
              "weight_groups": WEIGHT_GROUPS, "verdict": res["verdict"],
              "trained_on": f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}",
              "fights": len(df)}
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "classes": CLASSES, "verdict": res["verdict"], "rule": res["rule"],
        "log_loss_diff_vs_class_rounds": res["log_loss_diff"], "year_wins": res["year_wins"],
        "years": res["years"], "prior_strength": PRIOR_STRENGTH,
        "test_class_shares": res["test_class_shares"],
        "scores": {n: {str(k): v for k, v in t.items()} for n, t in res["scores"].items()},
        "distance_calibration": {n: res["calibration"][n].reset_index(names="bin").to_dict(orient="records")
                                 for n in METHODS},
        "final_model": {"trained_on": bundle["trained_on"], "fights": len(df)},
    }, indent=2, default=float), encoding="utf-8")
    s = res["scores"]
    log_experiment({"candidate": CANDIDATE_NAME, "verdict": res["verdict"], "log_loss_diff": res["log_loss_diff"],
                    "candidate_scores": pd.DataFrame(s["model"]).T,
                    "baseline_scores": pd.DataFrame(s["base_class_rounds"]).T}, REPORTS / "experiments.csv")
    write_report(res, bundle)

    print(_table_md(res))
    b = res["log_loss_diff"]
    print(f"\nModel - (b) pooled: {b['mean']:+.5f}  95% interval [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}]  "
          f"({b['n_boot']} resamples, seed {b['seed']}); wins {res['year_wins']} of {res['years']} years")
    print("\nGoes-the-distance calibration (model):")
    print(res["calibration"]["model"].to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nVERDICT: {res['verdict']}")


if __name__ == "__main__":
    main()

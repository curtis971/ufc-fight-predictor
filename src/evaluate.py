"""Evaluation harness: walk-forward testing and candidate-vs-baseline comparison.

Walk-forward: for each of the last 5 calendar years with at least 200 fights
(the current partial year counts if it qualifies), train on every fight before
1 Jan of that year and test on that year. The scaler and model are refit inside
every fold, using the same leakage-safe features and corner-neutral logistic
regression as train.py.

A *candidate* is a function ``fit(train_df) -> predict`` where
``predict(X) -> p(red wins)``. It only ever receives the fold's training rows,
so it cannot see the test year.

Run from the project folder:
  python src/evaluate.py                     # walk-forward baseline + sanity check;
                                             # writes reports/walk_forward.json (app headline)
                                             # and reports/walk_forward_predictions.csv
  python src/evaluate.py compare temperature # candidate vs baseline, verdict, reports/
  python src/evaluate.py compare my_module:my_fit   # any importable candidate
  python src/evaluate.py compare layoff      # feature groups: layoff, age_curve, form,
                                             # or several joined by '+'
  python src/evaluate.py compare elo_decay   # rating variants: elo_k64 (the old Elo model),
                                             # elo_margin_k, elo_debut_k, elo_decay, elo_uncertainty,
                                             # elo_glicko_only, elo_elo_plus_rd, elo_debut_margin_k
  python src/evaluate.py compare gradient_boosting   # src/gradient_boosting.py (strict 4-of-5 rule)

The baseline is the current model (train.py's FEATURE_COLS, Glicko rating since
Nov 2026). The previous Elo model (tag model-elo-v1) is the candidate elo_k64.

This file does not change train.py, model.joblib, features.csv or metrics.json.
"""

import argparse
import datetime
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.elo_variants import (  # noqa: E402
    RATING_COL, VARIANTS as ELO_VARIANTS, variant_columns, variant_features,
)
from src import gradient_boosting  # noqa: E402
from src.features import FEATURE_GROUPS, group_columns, group_features, load_processed  # noqa: E402
from src.train import (  # noqa: E402
    FEATURE_COLS, MODELS, PROCESSED, TEST_YEARS, TRAIN_FROM, both_corners, make_model, scores,
)

REPORTS = ROOT / "reports"
N_FOLDS = 5
MIN_FIGHTS_PER_YEAR = 200
N_BOOT = 2000
SEED = 20261126
CALIB_MONTHS = 12
EPS = 1e-15



def old_split_expected(path: Path = MODELS / "metrics.json") -> dict:
    """The current model's single-split result (test = last 2 years), as written
    by train.py to metrics.json. The harness's baseline must reproduce it."""
    m = json.loads(path.read_text(encoding="utf-8"))
    return {"test_fights": m["test_fights"], **{k: m["results"]["model (test)"][k]
                                                 for k in ("accuracy", "log_loss", "brier")}}


OLD_SPLIT = old_split_expected()

Predict = Callable[[pd.DataFrame], np.ndarray]
Candidate = Callable[[pd.DataFrame], Predict]


# --------------------------------------------------------------------------- data
def load_data(groups=(), elo_variants=()) -> pd.DataFrame:
    """Same rows train.py uses: fights with a result, from the unified-rules era.

    `groups` / `elo_variants`: candidate feature groups and Elo variants to add as
    extra columns. They are built from the full fight history (same pre-fight
    rule as features.csv) and merged by fight_id, so rows and baseline columns
    are unchanged.
    """
    df = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    if groups or elo_variants:
        fights, fighters = load_processed()
    if groups:
        extra = group_features(fights, fighters, groups)
        df = df.merge(extra[["fight_id", *group_columns(groups)]], on="fight_id",
                      how="left", validate="one_to_one")
    if elo_variants:
        extra = variant_features(fights, elo_variants)
        # A variant column that is already a features.csv column (diff_glicko) is
        # not added again; it must be the same numbers.
        cols = variant_columns(elo_variants)
        for c in (c for c in cols if c in df.columns):
            same = df[["fight_id", c]].merge(extra[["fight_id", c]], on="fight_id", suffixes=("", "_v"))
            assert np.allclose(same[c], same[f"{c}_v"], equal_nan=True), f"{c} differs from features.csv"
        new = [c for c in cols if c not in df.columns]
        df = df.merge(extra[["fight_id", *new]], on="fight_id", how="left", validate="one_to_one")
    return df[df["r_win"].notna() & (df["date"] >= TRAIN_FROM)].reset_index(drop=True)


def fold_years(df: pd.DataFrame, n: int = N_FOLDS, min_fights: int = MIN_FIGHTS_PER_YEAR) -> list[int]:
    counts = df.groupby(df["date"].dt.year).size()
    return sorted(counts[counts >= min_fights].index[-n:].tolist())


def folds(df: pd.DataFrame, n: int = N_FOLDS, min_fights: int = MIN_FIGHTS_PER_YEAR):
    """Yield (year, test_start, train_df, test_df) for each walk-forward fold."""
    for year in fold_years(df, n, min_fights):
        start = pd.Timestamp(year=year, month=1, day=1)
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < start + pd.DateOffset(years=1))]
        yield year, start, train, test


# ----------------------------------------------------------------------- candidates
def baseline(train: pd.DataFrame) -> Predict:
    """The current model: corner-neutral logistic regression, refit on this fold."""
    model = make_model().fit(*both_corners(train[FEATURE_COLS], train["r_win"].to_numpy(int)))
    return lambda X: model.predict_proba(X[FEATURE_COLS])[:, 1]


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One multiplier T on the logit, no intercept: p = sigmoid(T * z).

    Fitted on both corners (z, y) and (-z, 1-y); with no intercept that gives the
    same T as one corner, but keeps the fit visibly corner-neutral.
    """
    z = np.concatenate([logits, -logits])
    t = np.concatenate([y, 1 - y])

    def nll(T):
        p = np.clip(1 / (1 + np.exp(-T * z)), EPS, 1 - EPS)
        return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))

    return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)


def calibration_split(train: pd.DataFrame, months: int = CALIB_MONTHS):
    """Split a fold's training data into (fit part, final `months` months)."""
    cut = train["date"].max().normalize() + pd.Timedelta(days=1) - pd.DateOffset(months=months)
    return train[train["date"] < cut], train[train["date"] >= cut]


def temperature(train: pd.DataFrame) -> Predict:
    """Baseline + temperature scaling.

    T is fitted on the final 12 months of the fold's training data, using a model
    trained on the data before that. The model is then refit on the full training
    set and T is applied to its logits. The test year is never seen.
    """
    inner, calib = calibration_split(train)
    m_inner = make_model().fit(*both_corners(inner[FEATURE_COLS], inner["r_win"].to_numpy(int)))
    T = fit_temperature(m_inner.decision_function(calib[FEATURE_COLS]), calib["r_win"].to_numpy(int))
    full = make_model().fit(*both_corners(train[FEATURE_COLS], train["r_win"].to_numpy(int)))

    def predict(X: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-T * full.decision_function(X[FEATURE_COLS])))

    predict.temperature = T
    return predict


def with_groups(*groups: str) -> Candidate:
    """Baseline recipe with the given feature groups' columns added."""
    cols = FEATURE_COLS + group_columns(groups)

    def fit(train: pd.DataFrame) -> Predict:
        model = make_model().fit(*both_corners(train[cols], train["r_win"].to_numpy(int)))
        return lambda X: model.predict_proba(X[cols])[:, 1]

    fit.groups = tuple(groups)
    fit.columns = cols
    return fit


# The Elo-variant round tests four candidates at once, so its rule is stricter:
# the interval must be below 0 AND the candidate must win at least 4 of 5 years.
ELO_MIN_YEAR_WINS = 4


def with_elo_variant(variant: str) -> Candidate:
    """Baseline recipe with its rating input (RATING_COL) replaced by the variant's
    column(s), appended last (the order these candidates were first run with)."""
    cols = [c for c in FEATURE_COLS if c != RATING_COL] + variant_columns([variant])

    def fit(train: pd.DataFrame) -> Predict:
        model = make_model().fit(*both_corners(train[cols], train["r_win"].to_numpy(int)))
        return lambda X: model.predict_proba(X[cols])[:, 1]

    fit.elo_variants = (variant,)
    fit.columns = cols
    fit.min_year_wins = ELO_MIN_YEAR_WINS
    return fit


# The lean model (reports/preregistration_after_refresh.md): the current recipe
# with only age, the Glicko rating, strikes absorbed per minute and takedowns per
# 15 minutes. Defined for the pre-registered retest only.
LEAN_COLS = ["diff_age", "diff_glicko", "diff_sapm", "diff_td_per15"]


def lean(train: pd.DataFrame) -> Predict:
    model = make_model().fit(*both_corners(train[LEAN_COLS], train["r_win"].to_numpy(int)))
    return lambda X: model.predict_proba(X[LEAN_COLS])[:, 1]


lean.columns = LEAN_COLS

CANDIDATES: dict[str, Candidate] = {"baseline": baseline, "temperature": temperature,
                                    "gradient_boosting": gradient_boosting.fit,
                                    **{f"elo_{v}": with_elo_variant(v) for v in ELO_VARIANTS},
                                    "lean": lean}
EXPERIMENTS = REPORTS / "experiments.csv"


def resolve(name: str) -> Candidate:
    if name in CANDIDATES:
        return CANDIDATES[name]
    parts = name.split("+")
    if all(p in FEATURE_GROUPS for p in parts):
        return with_groups(*parts)
    module, _, attr = name.partition(":")
    if not attr:
        raise SystemExit(f"Unknown candidate {name!r}. Built in: {', '.join(CANDIDATES)}; "
                         f"feature groups {', '.join(FEATURE_GROUPS)} (join with '+'); "
                         "or give module:function.")
    return getattr(importlib.import_module(module), attr)


# ----------------------------------------------------------------------- evaluation
def walk_forward(candidate: Candidate, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pooled out-of-sample predictions: one row per test fight."""
    df = load_data() if df is None else df
    parts = []
    for year, start, train, test in folds(df):
        predict = candidate(train)
        parts.append(pd.DataFrame({
            "fight_id": test["fight_id"].to_numpy(), "date": test["date"].to_numpy(),
            "fold": year, "y": test["r_win"].to_numpy(int), "p": predict(test),
            "train_fights": len(train), "train_last": train["date"].max(),
            "temperature": getattr(predict, "temperature", np.nan),
        }))
    return pd.concat(parts, ignore_index=True)


def fold_scores(pred: pd.DataFrame) -> pd.DataFrame:
    rows = {year: {"fights": len(g), **scores(g.y.to_numpy(), g.p.to_numpy())}
            for year, g in pred.groupby("fold")}
    rows["pooled"] = {"fights": len(pred), **scores(pred.y.to_numpy(), pred.p.to_numpy())}
    return pd.DataFrame(rows).T


def old_split_check(df: pd.DataFrame | None = None, tol: float = 1e-4) -> dict:
    """Reproduce train.py's split (metrics.json) with the baseline; raise if it doesn't match."""
    df = load_data() if df is None else df
    start = df["date"].max() - pd.DateOffset(years=TEST_YEARS)
    train, test = df[df["date"] < start], df[df["date"] >= start]
    got = {"test_fights": len(test), **scores(test["r_win"].to_numpy(int), baseline(train)(test))}
    bad = [k for k in ("accuracy", "log_loss", "brier") if abs(got[k] - OLD_SPLIT[k]) > tol + 5e-5]
    if got["test_fights"] != OLD_SPLIT["test_fights"] or bad:
        raise SystemExit(f"Sanity check FAILED: old split gives {got}, expected about {OLD_SPLIT}. "
                         "The harness does not reproduce train.py; stopping.")
    return got


def per_fight_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_bootstrap(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of per-fight differences and a 95% percentile interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": n_boot, "seed": seed, "fights": int(len(diff))}


def calibration_bins(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """10 equal-width bins, both corners (so it doesn't depend on who was red)."""
    p_all, y_all = np.concatenate([p, 1 - p]), np.concatenate([y, 1 - y])
    bins = pd.cut(p_all, np.linspace(0, 1, 11), include_lowest=True)
    t = pd.DataFrame({"pred": p_all, "won": y_all, "bin": bins}).groupby("bin", observed=False).agg(
        predicted=("pred", "mean"), actual=("won", "mean"), fights=("won", "size"))
    t.index = t.index.astype(str)
    return t


def year_wins(base_scores: pd.DataFrame, cand_scores: pd.DataFrame) -> int:
    """Number of test years where the candidate's log loss is below the baseline's."""
    years = [i for i in base_scores.index if i != "pooled"]
    return int((cand_scores.loc[years, "log_loss"] < base_scores.loc[years, "log_loss"]).sum())


def compare(candidate: Candidate, name: str = "candidate", df: pd.DataFrame | None = None,
            n_boot: int = N_BOOT, seed: int = SEED, out_dir: Path | None = REPORTS,
            min_year_wins: int | None = None) -> dict:
    """Candidate vs baseline on the same pooled walk-forward fights.

    PROMOTE needs the whole 95% interval below 0 and, if `min_year_wins` is
    given, a lower log loss than the baseline in at least that many test years.
    """
    df = load_data() if df is None else df
    base, cand = walk_forward(baseline, df), walk_forward(candidate, df)
    assert (base.fight_id.to_numpy() == cand.fight_id.to_numpy()).all(), "fights differ"
    y = base.y.to_numpy()
    diff = per_fight_log_loss(y, cand.p.to_numpy()) - per_fight_log_loss(y, base.p.to_numpy())
    boot = paired_bootstrap(diff, n_boot, seed)
    base_scores, cand_scores = fold_scores(base), fold_scores(cand)
    wins = year_wins(base_scores, cand_scores)
    ok = boot["ci_high"] < 0 and (min_year_wins is None or wins >= min_year_wins)
    verdict = "PROMOTE" if ok else "DON'T PROMOTE"
    rule = "PROMOTE only if the whole 95% interval of (candidate - baseline) log loss is below 0"
    if min_year_wins is not None:
        rule += f" AND the candidate has lower log loss in at least {min_year_wins} of {N_FOLDS} test years"
    calib = pd.concat({"baseline": calibration_bins(y, base.p.to_numpy()),
                       name: calibration_bins(y, cand.p.to_numpy())}, axis=1)
    result = {"candidate": name, "baseline_scores": base_scores, "candidate_scores": cand_scores,
              "log_loss_diff": boot, "year_wins": wins, "rule": rule, "verdict": verdict,
              "calibration": calib}
    if out_dir is not None:
        out_dir.mkdir(exist_ok=True)
        calib.columns = [f"{m}_{c}" for m, c in calib.columns]
        calib.to_csv(out_dir / f"calibration_{name}_vs_baseline.csv", index_label="bin", float_format="%.4f")
        (out_dir / f"compare_{name}.json").write_text(json.dumps({
            "candidate": name, "verdict": verdict, "log_loss_diff": boot,
            "year_wins": wins, "years": N_FOLDS, "rule": rule,
            "baseline": result["baseline_scores"].to_dict(orient="index"),
            name: result["candidate_scores"].to_dict(orient="index"),
        }, indent=2, default=str), encoding="utf-8")
        log_experiment(result, out_dir / EXPERIMENTS.name)
    return result


def log_experiment(result: dict, path: Path = EXPERIMENTS, date: str | None = None) -> pd.DataFrame:
    """Add (or replace, for the same candidate and date) one row in experiments.csv."""
    b = result["log_loss_diff"]
    row = pd.DataFrame([{
        "candidate": result["candidate"],
        "pooled_log_loss": round(float(result["candidate_scores"].loc["pooled", "log_loss"]), 5),
        "baseline_log_loss": round(float(result["baseline_scores"].loc["pooled", "log_loss"]), 5),
        "diff": round(b["mean"], 5), "ci_low": round(b["ci_low"], 5), "ci_high": round(b["ci_high"], 5),
        "verdict": result["verdict"], "date": date or datetime.date.today().isoformat(),
    }])
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str})
        old = old[~((old["candidate"] == row.at[0, "candidate"]) & (old["date"] == row.at[0, "date"]))]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(path, index=False)
    return row


WALK_FORWARD = REPORTS / "walk_forward.json"
WALK_FORWARD_PREDICTIONS = REPORTS / "walk_forward_predictions.csv"


def save_walk_forward_predictions(pred: pd.DataFrame, df: pd.DataFrame,
                                  path: Path = WALK_FORWARD_PREDICTIONS) -> pd.DataFrame:
    """The baseline's walk-forward predictions, one row per test fight: fighter A is
    the red corner in the data, p_a its predicted win chance, a_won the result (1/0).
    (The app reads each fight from the favourite's side, so the corner doesn't matter.)"""
    ids = df.set_index("fight_id")[["r_id", "b_id"]]
    out = pd.DataFrame({
        "date": pd.to_datetime(pred["date"]).dt.strftime("%Y-%m-%d"),
        "fight_id": pred["fight_id"].to_numpy(),
        "fighter_a_id": ids.loc[pred["fight_id"], "r_id"].to_numpy(),
        "fighter_b_id": ids.loc[pred["fight_id"], "b_id"].to_numpy(),
        "p_a": pred["p"].round(6).to_numpy(),
        "a_won": pred["y"].astype(int).to_numpy(),
    })
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    return out


def save_walk_forward(pred: pd.DataFrame, path: Path = WALK_FORWARD) -> dict:
    """The baseline's pooled walk-forward result (read by the app's headline)."""
    t = fold_scores(pred)
    out = {"fights": int(t.at["pooled", "fights"]),
           "accuracy": float(t.at["pooled", "accuracy"]),
           "log_loss": float(t.at["pooled", "log_loss"]),
           "brier": float(t.at["pooled", "brier"]),
           "first_test_date": f"{pred['date'].min():%Y-%m-%d}",
           "last_test_date": f"{pred['date'].max():%Y-%m-%d}",
           "years": {str(y): {k: (int(v) if k == "fights" else float(v)) for k, v in t.loc[y].items()}
                     for y in t.index if y != "pooled"},
           "written": datetime.date.today().isoformat()}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def retest_peek_guard(name: str, cand: Candidate, df: pd.DataFrame, experiments: Path | None = None) -> None:
    """Stop `compare` of a candidate in the pre-registered retest
    (reports/preregistration_after_refresh.md) once the data has fights after its
    cutoff and the retest hasn't been run: the walk-forward would score it on retest
    fights before the retest, which the pre-registration forbids."""
    from src import retest_after_refresh as rt
    experiments = EXPERIMENTS if experiments is None else experiments
    parts = set(name.split("+"))
    is_retest = bool(parts & set(rt.CANDIDATE_NAMES)) or cand in (gradient_boosting.fit, lean)
    if not is_retest or df["date"].max() <= rt.CUTOFF or rt.already_run(Path(experiments)):
        return
    raise SystemExit(
        f"STOPPED: {name} is a candidate in the pre-registered retest, and the data now has fights after "
        f"{rt.CUTOFF:%d %b %Y}. Comparing it now would score it on retest fights before the retest. "
        "Run python src/retest_after_refresh.py (once 300 decided fights are in) instead.")


# ------------------------------------------------------------------------------ CLI
def _fmt(t: pd.DataFrame) -> str:
    t = t.copy()
    t["fights"] = t["fights"].astype(int)
    return t.to_string(formatters={"accuracy": "{:.2%}".format, "log_loss": "{:.4f}".format,
                                   "brier": "{:.4f}".format})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("compare", help="compare a candidate against the baseline")
    c.add_argument("candidate", help=f"built in ({', '.join(CANDIDATES)}) or module:function")
    c.add_argument("--n-boot", type=int, default=N_BOOT)
    c.add_argument("--seed", type=int, default=SEED)
    c.add_argument("--min-year-wins", type=int, default=None,
                   help="also require lower log loss in this many test years "
                        f"(Elo variants default to {ELO_MIN_YEAR_WINS})")
    args = ap.parse_args(argv)

    cand = resolve(args.candidate) if args.cmd == "compare" else baseline
    df = load_data(getattr(cand, "groups", ()), getattr(cand, "elo_variants", ()))
    if args.cmd == "compare":
        retest_peek_guard(args.candidate, cand, df)
    old = old_split_check(df)
    print(f"Sanity check (old split, {old['test_fights']:,} fights): accuracy {old['accuracy']:.2%}, "
          f"log loss {old['log_loss']:.4f}, Brier {old['brier']:.4f}  -> matches metrics.json\n")

    if args.cmd != "compare":
        pred = walk_forward(baseline, df)
        print("Walk-forward, baseline (train on everything before 1 Jan, test on that year):")
        print(_fmt(fold_scores(pred)))
        save_walk_forward(pred, WALK_FORWARD)
        save_walk_forward_predictions(pred, df, WALK_FORWARD_PREDICTIONS)
        print(f"\nSaved {WALK_FORWARD.relative_to(ROOT)} (the app's headline numbers) and "
              f"{WALK_FORWARD_PREDICTIONS.relative_to(ROOT)} (one row per test fight)")
        return

    min_wins = args.min_year_wins if args.min_year_wins is not None else getattr(cand, "min_year_wins", None)
    r = compare(cand, args.candidate, df, args.n_boot, args.seed, min_year_wins=min_wins)
    print("Baseline, walk-forward:")
    print(_fmt(r["baseline_scores"]))
    print(f"\n{args.candidate}, walk-forward:")
    print(_fmt(r["candidate_scores"]))
    b = r["log_loss_diff"]
    print(f"\nLog loss, {args.candidate} - baseline (negative = candidate better), "
          f"paired bootstrap over {b['fights']:,} fights, {b['n_boot']:,} resamples, seed {b['seed']}:")
    print(f"  mean {b['mean']:+.5f}   95% interval [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}]")
    print(f"  lower log loss than baseline in {r['year_wins']} of {N_FOLDS} test years")
    print(f"  rule: {r['rule']}")
    print("\nCalibration (pooled, both corners):")
    print(r["calibration"].to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved reports/calibration_{args.candidate}_vs_baseline.csv, reports/compare_{args.candidate}.json "
          f"and a row in reports/{EXPERIMENTS.name}")
    print(f"\nVERDICT: {r['verdict']}")


if __name__ == "__main__":
    main()

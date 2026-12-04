"""Prediction + explanation for one matchup (used by app.py and the tests).

For logistic regression the explanation is exact, not an approximation:
    push of each stat = weight x (A-minus-B difference, filled and scaled)
    score (log-odds)  = intercept + sum of all pushes   (intercept is 0: corner-neutral model)
    P(A wins)         = 1 / (1 + e^-score)       (the S-curve)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import FEATURE_LABELS, stance_edge

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"


def load_model(path: Path = MODEL_PATH) -> dict:
    """The bundle saved by train.py: {'model', 'features', 'trained_on', 'fights'}."""
    return joblib.load(path)


def matchup(a: pd.Series, b: pd.Series, features: list[str]) -> pd.DataFrame:
    """One row of A-minus-B differences, in the model's column order.
    a and b are rows from features.current_stats()."""
    row = {}
    for col in features:
        key = col.removeprefix("diff_")
        if key == "stance_edge":
            row[col] = stance_edge(pd.Series([a["stance"]]), pd.Series([b["stance"]])).iloc[0]
        else:
            row[col] = a[key] - b[key]  # NaN if either is unknown; the model fills it with 0
    return pd.DataFrame([row], columns=features, dtype=float)


def intercept(bundle: dict) -> float:
    """The model's baseline log-odds before any stat (0 here: fit_intercept=False)."""
    return float(np.ravel(bundle["model"].named_steps["logreg"].intercept_)[0])


def explain(bundle: dict, X: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """P(A wins) and each stat's push on the prediction (+ favours A, - favours B).
    intercept(bundle) + table["push"].sum() is the model's log-odds for A."""
    model, features = bundle["model"], bundle["features"]
    filled = model.named_steps["fill_blanks"].transform(X)[0]
    scaled = filled / model.named_steps["scale"].scale_
    pushes = model.named_steps["logreg"].coef_[0] * scaled
    p = float(1 / (1 + np.exp(-(pushes.sum() + intercept(bundle)))))
    table = pd.DataFrame({
        "column": features,
        "feature": [FEATURE_LABELS[c.removeprefix("diff_")] for c in features],
        "difference": X.iloc[0].to_numpy(),   # raw A - B (NaN = unknown)
        "push": pushes,
    }).sort_values("push", key=np.abs, ascending=False, ignore_index=True)
    return p, table


def top_factors_sentence(table: pd.DataFrame, a_name: str, b_name: str) -> str:
    """One plain-English sentence naming the two biggest pushes (table from explain)."""
    top = table[table["push"] != 0].head(2)
    if top.empty:
        return "No stat separates these two fighters, so the model calls it even."
    parts = [f"{r.feature.lower()} (favours {a_name if r.push > 0 else b_name})"
             for r in top.itertuples()]
    if len(parts) == 1:
        return f"The biggest factor is {parts[0]}."
    return f"The biggest factors are {parts[0]} and {parts[1]}."


MIN_FIGHTS, MAX_LAYOFF_DAYS = 3, 365


def low_data_reasons(f: pd.Series) -> list[str]:
    """Why a prediction involving this fighter is less reliable (empty if no concerns)."""
    out = []
    if pd.isna(f["n_fights"]) or f["n_fights"] < MIN_FIGHTS:
        n = 0 if pd.isna(f["n_fights"]) else int(f["n_fights"])
        out.append(f"only {n} prior UFC fight{'s' if n != 1 else ''}, so their averages rest on little cage time")
    if pd.notna(f["days_since_last"]) and f["days_since_last"] > MAX_LAYOFF_DAYS:
        out.append(f"{f['days_since_last']:.0f} days since their last UFC fight, so their stats may be out of date")
    return out

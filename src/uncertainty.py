"""Uncertainty ranges for the app: how much a win chance would move if the model
had been trained on different past fights.

    python src/uncertainty.py        # writes models/bootstrap_coefs.npz

Refits the current recipe (train.py's FEATURE_COLS and make_model: corner-neutral
logistic regression, no intercept, every fight in both corner orders) on 200
bootstrap resamples of the same training fights train.py's final model uses
(seed 20261129). Each refit is stored as one weight per raw A-minus-B difference
(the scaler folded in), plus the data end date and fight count, so the app can
check the ranges belong to the current model. models/model.joblib and
models/metrics.json are never read for writing or changed.

The app shows the 10th to 90th percentile of the 200 refits' predictions. The
point prediction is always the saved model's; the range is widened to include it
if it ever falls outside (in logit space, which keeps corner swaps exact).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The app only needs load_bands / band (numpy). The training imports (train.py pulls
# in matplotlib) happen inside the functions that refit.
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "models" / "bootstrap_coefs.npz"
N_BOOT = 200
SEED = 20261129
QUANTILES = (10, 90)
LABEL = ("Range: how much this estimate would move if the model had been trained on different "
         "past fights. It does not include injuries, camp changes or luck.")
STALE_NOTE = "Ranges are out of date: run python src/uncertainty.py"


def training_rows(processed: Path = PROCESSED) -> pd.DataFrame:
    """The rows train.py's final model is fitted on."""
    from src.train import TRAIN_FROM
    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    return df[df["r_win"].notna() & (df["date"] >= TRAIN_FROM)].reset_index(drop=True)


def raw_weights(model) -> np.ndarray:
    """Weights per raw difference: logit = sum(filled difference * weight)."""
    return model.named_steps["logreg"].coef_[0] / model.named_steps["scale"].scale_


def fit_bootstrap(df: pd.DataFrame, features=None, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    from src.train import FEATURE_COLS, both_corners, make_model
    features = FEATURE_COLS if features is None else features
    rng = np.random.default_rng(seed)
    X, y = df[features], df["r_win"].to_numpy(int)
    W = np.empty((n_boot, len(features)))
    for b in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        m = make_model().fit(*both_corners(X.iloc[idx].reset_index(drop=True), y[idx]))
        W[b] = raw_weights(m)
    return W


def data_end(df: pd.DataFrame) -> str:
    return f"{df['date'].max():%Y-%m-%d}"


def save(path: Path, W: np.ndarray, features, end: str, fights: int, seed: int = SEED) -> None:
    np.savez(path, coefs=W, features=np.array(features), data_end=np.array(end),
             fights=np.array(fights), seed=np.array(seed))


def load_bands(bundle: dict, path: Path = OUT) -> dict | None:
    """The saved refits, or None if the file is missing or doesn't match the saved
    model (different data end date, fight count or features): never stale ranges."""
    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        b = {"coefs": z["coefs"], "features": [str(f) for f in z["features"]],
             "data_end": str(z["data_end"]), "fights": int(z["fights"])}
    model_end = str(bundle.get("trained_on", "")).split(" to ")[-1]
    if (b["data_end"] != model_end or b["fights"] != bundle.get("fights")
            or b["features"] != list(bundle["features"])):
        return None
    return b


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def band(bands: dict, X: pd.DataFrame, point_logit: float, clamp: bool = True) -> tuple[float, float, float]:
    """(low, high, median) win chance for fighter A of the one-row matchup X.

    Worked out in one fixed orientation (the side the saved model favours), so
    listing the fighters the other way round swaps the ranges exactly.
    clamp=True widens the range to include the saved model's own prediction."""
    filled = np.nan_to_num(X[bands["features"]].to_numpy(float)[0], nan=0.0)
    z = bands["coefs"] @ filled
    if point_logit != 0:
        s = 1.0 if point_logit > 0 else -1.0
    else:
        s = 1.0 if np.median(z) >= 0 else -1.0
    zc, z0 = s * z, s * point_logit
    lo, hi = np.percentile(zc, QUANTILES)
    med = np.median(zc)
    if clamp:
        lo, hi = min(lo, z0), max(hi, z0)
    lo, hi, med = _sigmoid(lo), _sigmoid(hi), _sigmoid(med)
    return (lo, hi, med) if s > 0 else (1 - hi, 1 - lo, 1 - med)


def range_text(lo: float, hi: float) -> str:
    return f"likely {lo:.0%}–{hi:.0%}"


def main(processed: Path = PROCESSED, out: Path = OUT) -> None:
    from src.train import FEATURE_COLS
    df = training_rows(processed)
    t0 = time.perf_counter()
    W = fit_bootstrap(df)
    took = time.perf_counter() - t0
    save(out, W, FEATURE_COLS, data_end(df), len(df))
    print(f"{N_BOOT} bootstrap refits on {len(df):,} fights (data to {data_end(df)}), seed {SEED}: "
          f"{took:.1f} s. Saved {out}")


if __name__ == "__main__":
    main()

"""Step 5: train and evaluate an explainable fight-prediction model.

Input:  data/processed/features.csv  (from features.py)
Output: models/model.joblib      final model for the app (trained on all fights)
        models/metrics.json      test-period results, baselines, weights, calibration
        models/calibration.png   "when we say X%, does that fighter win X%?"
        models/coefficients.png  which stats push predictions, and which way

Key choices (see README / step 5 notes):
  * Logistic regression on red-minus-blue differences: one readable weight per stat.
  * Time-based split: train on older fights, test on the most recent 2 years.
  * Corner-neutral: each training fight is used both ways round (fighters
    swapped, differences negated, result flipped) and there is no intercept,
    so swapping two fighters swaps their probabilities exactly.
  * Blank differences -> 0 ("no known advantage"); scaling is learned from
    training data only (it lives inside the Pipeline).

Run from the project folder:  python src/train.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import FEATURE_LABELS, FEATURES  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

TRAIN_FROM = pd.Timestamp("2001-01-01")  # unified rules era; older fights still count in history
TEST_YEARS = 2
# Left out of the model (still in features.csv for display): on their own they
# have ~zero link to winning in the training data (correlation -0.003 / -0.004),
# and because they overlap with strikes landed / finish rate the model gave them
# misleading negative weights ("knockdowns hurt you"). Decided on training data only.
# win_rate / streak / n_fights: the rating already summarises a fighter's record
# (and opponent strength); with the rating in, these overlapping stats got misleading
# negative weights ("a better win rate hurts you"). Dropping them was slightly better
# on a validation split inside the training period (fit to Aug 2021, validate
# Aug 2021 - Aug 2024): log loss 0.6530 vs 0.6540 keeping them. (That check was
# made with the old Elo rating; the Glicko model keeps the same exclusions.)
EXCLUDED = {"kd_per15", "sub_per15", "win_rate", "streak", "n_fights"}
FEATURE_COLS = [f"diff_{f}" for f in FEATURES if f not in EXCLUDED] + ["diff_stance_edge"]
# The rating input (Glicko since Nov 2026; Elo K=64 before, tag model-elo-v1).
RATING_FEATURE = "diff_glicko"

# Chart styling (light surface, muted axes, one series colour).
SURFACE, INK, INK_2, MUTED, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e8e7e3", "#2a78d6"


def make_model() -> Pipeline:
    return Pipeline([
        ("fill_blanks", SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)),
        # with_mean=False: only rescale, so a 0 difference stays exactly 0.
        ("scale", StandardScaler(with_mean=False)),
        ("logreg", LogisticRegression(fit_intercept=False, max_iter=1000)),
    ])


def both_corners(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Every fight twice: as recorded, and with the fighters swapped."""
    return pd.concat([X, -X], ignore_index=True), np.concatenate([y, 1 - y])


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "accuracy": float(np.mean((p > 0.5) == (y == 1))),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def pick_accuracy(diff: pd.Series, y: np.ndarray) -> float:
    """Accuracy of 'pick whoever is ahead on this stat'; ties/unknown = coin flip."""
    s = np.sign(diff.fillna(0).to_numpy())
    return float(np.mean(np.where(s == 0, 0.5, (s > 0) == (y == 1))))


def calibration_table(p: np.ndarray, y: np.ndarray, min_fights: int = 20) -> pd.DataFrame:
    # Both orientations, so the table doesn't depend on who was in the red corner.
    p_all, y_all = np.concatenate([p, 1 - p]), np.concatenate([y, 1 - y])
    bins = pd.cut(p_all, np.linspace(0, 1, 11), include_lowest=True)
    t = pd.DataFrame({"pred": p_all, "won": y_all, "bin": bins}).groupby("bin", observed=True).agg(
        predicted=("pred", "mean"), actual=("won", "mean"), fights=("won", "size"))
    t = t[t.fights >= min_fights]
    t.index = t.index.astype(str)
    return t


def weights_table(model: Pipeline) -> pd.DataFrame:
    coef = model.named_steps["logreg"].coef_[0]
    scale = model.named_steps["scale"].scale_
    keys = [c.removeprefix("diff_") for c in FEATURE_COLS]
    return pd.DataFrame({
        "feature": [FEATURE_LABELS[k] for k in keys],
        "weight_per_sd": coef,                 # comparable across stats
        "odds_multiplier_per_sd": np.exp(coef),
        "one_sd_equals": scale,                # e.g. 1 SD of reach diff = 4.1 in
        "weight_per_unit": coef / scale,       # per inch, per year, per fight...
    }, index=FEATURE_COLS).sort_values("weight_per_sd", key=np.abs, ascending=False)


def style(ax, fig):
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_calibration(t: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=150)
    style(ax, fig)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(0.80, 0.86, "perfect calibration", color=MUTED, fontsize=9, rotation=42, ha="center")
    ax.plot(t.predicted, t.actual, color=SERIES, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    pct = matplotlib.ticker.PercentFormatter(1.0)
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("Model's predicted win chance", color=INK_2)
    ax.set_ylabel("How often that fighter actually won", color=INK_2)
    ax.set_title("Calibration on test fights", color=INK, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_weights(w: pd.DataFrame, path: Path) -> None:
    w = w.sort_values("weight_per_sd")
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    style(ax, fig)
    ax.grid(axis="y", visible=False)
    ax.barh(w.feature, w.weight_per_sd, height=0.6, color=SERIES)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Weight per 1 standard-deviation advantage\n"
                  "right = having more of it helps you win; left = it hurts", color=INK_2)
    ax.set_title("What the model has learned", color=INK, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main(processed: Path = PROCESSED, models: Path = MODELS) -> None:
    """Folders default to data/processed and models/ (refresh_data.py passes others)."""
    models.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    df = df[df["r_win"].notna() & (df["date"] >= TRAIN_FROM)].reset_index(drop=True)

    test_start = df["date"].max() - pd.DateOffset(years=TEST_YEARS)
    train, test = df[df["date"] < test_start], df[df["date"] >= test_start]
    y_train, y_test = train["r_win"].to_numpy(int), test["r_win"].to_numpy(int)

    # --- fit on the training period only, evaluate on the hidden test period ---
    model = make_model().fit(*both_corners(train[FEATURE_COLS], y_train))
    p_test = model.predict_proba(test[FEATURE_COLS])[:, 1]
    p_train = model.predict_proba(train[FEATURE_COLS])[:, 1]

    # Swapping the fighters must swap the probabilities exactly.
    p_swapped = model.predict_proba(-test[FEATURE_COLS])[:, 1]
    assert np.allclose(p_swapped, 1 - p_test), "model is not corner-neutral"

    # Same recipe without the rating, to show what the rating adds.
    no_rating = [c for c in FEATURE_COLS if c != RATING_FEATURE]
    m_no_rating = make_model().fit(*both_corners(train[no_rating], y_train))

    red_rate = y_train.mean()
    baselines = {
        "model without the Glicko rating": scores(y_test, m_no_rating.predict_proba(test[no_rating])[:, 1]),
        "coin flip": {"accuracy": 0.5, "log_loss": float(np.log(2)), "brier": 0.25},
        "always pick red corner": {
            **scores(y_test, np.full(len(y_test), red_rate)),
            "note": "uses the corner, which UFC tends to give the favourite; the model deliberately ignores it",
        },
        "pick higher win rate": {"accuracy": pick_accuracy(test["diff_win_rate"], y_test)},
        "pick more experienced": {"accuracy": pick_accuracy(test["diff_n_fights"], y_test)},
    }
    results = {"model (test)": scores(y_test, p_test), "model (train)": scores(y_train, p_train)}
    calib = calibration_table(p_test, y_test)

    # --- final model for the app: same recipe, trained on ALL fights ---
    final = make_model().fit(*both_corners(df[FEATURE_COLS], df["r_win"].to_numpy(int)))
    weights = weights_table(final)

    joblib.dump({
        "model": final, "features": FEATURE_COLS,
        "trained_on": f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}",
        "fights": len(df),
    }, models / "model.joblib")
    (models / "metrics.json").write_text(json.dumps({
        "train_period": f"{train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d}",
        "test_period": f"{test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d}",
        "train_fights": len(train), "test_fights": len(test),
        "results": results, "baselines": baselines,
        "calibration": calib.reset_index().to_dict(orient="records"),
        "weights": weights.reset_index(names="column").to_dict(orient="records"),
    }, indent=2), encoding="utf-8")
    plot_calibration(calib, models / "calibration.png")
    plot_weights(weights, models / "coefficients.png")

    # --- report ---
    print(f"Train: {len(train):,} fights ({train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d})")
    print(f"Test:  {len(test):,} fights ({test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d})\n")
    rows = {**results, **baselines}
    table = pd.DataFrame({k: {m: v.get(m) for m in ("accuracy", "log_loss", "brier")} for k, v in rows.items()}).T
    print("Lower log loss / Brier = better probabilities. Coin flip: 0.693 / 0.250")
    print(table.to_string(float_format=lambda x: f"{x:.3f}", na_rep="-"))
    print("\nCalibration (test fights, both corners):")
    print(calib.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nWeights (final model), biggest first:")
    print(weights.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

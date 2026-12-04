"""Candidate: gradient boosting on the current model's features (not promoted).

Same inputs as the current model (train.py's FEATURE_COLS, red-minus-blue
differences) and the same walk-forward folds, via the harness:

    python src/evaluate.py compare gradient_boosting

Corner-neutral:
  * trained on both corner orderings of every fight (differences negated, result flipped);
  * predicted as the average of p(red wins) on the normal ordering and
    1 - p(red wins) on the swapped ordering, so swapping corners swaps the
    probabilities exactly.

Settings fixed BEFORE the run, nothing tuned on the test years. Blank
differences are left blank: HistGradientBoostingClassifier handles them itself.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.train import FEATURE_COLS, both_corners

SETTINGS = {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200,
            "l2_regularization": 1.0, "random_state": 20261126}
MIN_YEAR_WINS = 4  # strict rule: interval below 0 AND better in >= 4 of 5 years


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**SETTINGS)


def symmetric_proba(model, X: pd.DataFrame) -> np.ndarray:
    """p(red wins) averaged over both orderings: (p(X) + 1 - p(-X)) / 2."""
    X = X[FEATURE_COLS]
    return (model.predict_proba(X)[:, 1] + 1 - model.predict_proba(-X)[:, 1]) / 2


def fit(train: pd.DataFrame):
    model = make_model().fit(*both_corners(train[FEATURE_COLS], train["r_win"].to_numpy(int)))

    def predict(X: pd.DataFrame) -> np.ndarray:
        return symmetric_proba(model, X)

    predict.model = model
    return predict


fit.min_year_wins = MIN_YEAR_WINS
fit.columns = FEATURE_COLS

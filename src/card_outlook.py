"""What to expect from a card: how many of the model's picks should be right.

If the model's favourite in fight i wins with probability p_i (the favourite's own
win chance), the number of correct picks is a sum of independent yes/no outcomes
with different chances: a Poisson-binomial distribution. It is computed EXACTLY by
dynamic programming (adding one fight at a time), with no simulation:

    dist_after_fight[k] = dist_before[k] * (1 - p) + dist_before[k - 1] * p

The mean is the sum of the p_i. The "80% range" is the 10th to 90th percentile:
the smallest k with P(correct <= k) >= 0.10, and the smallest k with
P(correct <= k) >= 0.90. All of this assumes the model's percentages are right.
"""

import numpy as np

CAVEAT = ("This assumes the model's percentages are right; the walk-forward tier table "
          "(\"How good is the model?\") shows how well they have held up.")


def favourite_chances(p_a) -> np.ndarray:
    """Each fight's chance that the model's pick wins: the larger of the two chances."""
    p_a = np.asarray(p_a, dtype=float)
    return np.maximum(p_a, 1 - p_a)


def correct_picks_distribution(p) -> np.ndarray:
    """P(exactly k picks right) for k = 0..N, exactly (Poisson-binomial by DP)."""
    dist = np.array([1.0])
    for q in np.asarray(p, dtype=float):
        nxt = np.zeros(len(dist) + 1)
        nxt[:-1] += dist * (1 - q)
        nxt[1:] += dist * q
        dist = nxt
    return dist


def percentile(dist: np.ndarray, q: float) -> int:
    """Smallest k with P(X <= k) >= q (a tiny tolerance absorbs rounding)."""
    return int(np.searchsorted(np.cumsum(dist), q - 1e-12))


def outlook(p_fav) -> dict | None:
    """Mean and 80% range of the number of correct picks; None for an empty card."""
    p = np.asarray(p_fav, dtype=float)
    if len(p) == 0:
        return None
    dist = correct_picks_distribution(p)
    return {"n": len(p), "mean": float(p.sum()), "low": percentile(dist, 0.10),
            "high": percentile(dist, 0.90), "dist": dist}


def sentence(p_fav) -> str | None:
    """"The model expects about X of the N picks to be right (80% range: L to U)."
    None when there are no fights."""
    o = outlook(p_fav)
    if o is None:
        return None
    picks = "pick" if o["n"] == 1 else "picks"
    return (f"The model expects about {o['mean']:.1f} of the {o['n']} {picks} to be right "
            f"(80% range: {o['low']} to {o['high']}).")

"""Pre-registered retest of five candidates on fights after 21 Nov 2026.

Follows reports/preregistration_after_refresh.md exactly (written and committed
on 29 Nov 2026, before any of these fights were in the data):

  * One frozen split: the baseline and each candidate are fit once on the rows
    train.py uses (fights with a result from 1 Jan 2001) dated up to and
    including 21 Nov 2026. The retest set is the decided fights dated AFTER it.
  * At least 300 decided retest fights, else "too few fights, no verdict" and
    nothing is written.
  * Exactly five candidates, each run once: damage, grappling_style, matchup,
    gradient_boosting and lean. Paired bootstrap of the per-fight log loss
    difference (candidate - baseline), 2,000 resamples, seed 20261126.
  * PROMOTE only if the whole 99% interval (0.5th to 99.5th percentile) is
    below 0 AND the candidate's pooled log loss is lower than the baseline's.
    Nothing is promoted automatically: a pass is only reported. A failure
    retires the idea.

Run from the project folder (after a data refresh that goes past 21 Nov 2026):
  python src/retest_after_refresh.py --dry-run   # count and plan only; runs and writes nothing
  python src/retest_after_refresh.py             # the one real run

It refuses to run a second time if reports/experiments.csv already has retest rows.
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as ev  # noqa: E402
from src.train import scores  # noqa: E402

PREREGISTRATION = ev.REPORTS / "preregistration_after_refresh.md"
REPORT = ev.REPORTS / "retest_after_refresh.md"
CUTOFF = pd.Timestamp("2026-11-21")       # train on fights up to and including this date
MIN_FIGHTS = 300                          # decided retest fights needed for a verdict
CANDIDATE_NAMES = ["damage", "grappling_style", "matchup", "gradient_boosting", "lean"]
GROUPS = ("damage", "grappling_style", "matchup")
N_BOOT, SEED = 2000, 20261126
PERCENTILES = (0.5, 99.5)                 # the 99% interval
ROW_PREFIX = "retest_"
TOO_FEW = "too few fights, no verdict"
PASS = "PROMOTE (rule passed; not promoted automatically)"
FAIL = "DON'T PROMOTE (retired)"


class RetestStopped(RuntimeError):
    """The retest can't run as pre-registered; nothing was run or written."""


# The baseline and candidates exactly as pre-registered ("settings as committed in
# 8491a0d or earlier"; checked unchanged on 29 Nov 2026). If any of these change
# before the retest, it would silently test different models, so it stops instead.
FROZEN = {
    "baseline FEATURE_COLS": ["diff_days_since_last", "diff_finish_rate", "diff_age", "diff_height",
                              "diff_reach", "diff_slpm", "diff_sapm", "diff_str_acc", "diff_str_def",
                              "diff_td_per15", "diff_td_acc", "diff_td_def", "diff_glicko", "diff_stance_edge"],
    "model recipe": ("Pipeline(steps=[('fill_blanks', SimpleImputer(fill_value=0.0, keep_empty_features=True, "
                     "strategy='constant')), ('scale', StandardScaler(with_mean=False)), ('logreg', "
                     "LogisticRegression(fit_intercept=False, max_iter=1000))])"),
    "damage columns": ["diff_dmg_sapm", "diff_kd_suffered_pf", "diff_ko_losses", "diff_days_since_ko_loss"],
    "grappling_style columns": ["diff_td_att15", "diff_ctrl_share", "diff_sub_att15", "diff_distance_share"],
    "matchup columns": ["diff_td_matchup", "diff_strike_matchup"],
    "round-2 feature constants": [5.0, 1500],
    "gradient_boosting settings": {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200,
                                   "l2_regularization": 1.0, "random_state": 20261126},
    "lean columns": ["diff_age", "diff_glicko", "diff_sapm", "diff_td_per15"],
}


def current_spec() -> dict:
    """The same items as FROZEN, read from the code as it is now."""
    from src import features, gradient_boosting, train
    return {
        "baseline FEATURE_COLS": list(train.FEATURE_COLS),
        "model recipe": " ".join(repr(train.make_model()).split()),
        **{f"{g} columns": features.group_columns([g]) for g in GROUPS},
        "round-2 feature constants": [float(features.ROUND2_PRIOR_FIGHTS), features.KO_DAYS_CAP],
        "gradient_boosting settings": dict(gradient_boosting.SETTINGS),
        "lean columns": list(ev.LEAN_COLS),
    }


def check_frozen(spec: dict | None = None) -> None:
    """Stop if the baseline or a candidate differs from the pre-registered definition."""
    spec = current_spec() if spec is None else spec
    changed = [k for k, v in FROZEN.items() if spec.get(k) != v]
    if changed:
        raise RetestStopped("The baseline or a candidate differs from its pre-registered definition "
                            f"({', '.join(changed)}). The retest must test the frozen models: restore them.")


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows up to and including CUTOFF, decided retest rows after it)."""
    last = df["date"].max()
    if not last > CUTOFF:
        raise RetestStopped(f"The data ends on {last:%d %b %Y}, not after {CUTOFF:%d %b %Y}: "
                            "there are no retest fights yet. Refresh the data first.")
    decided = df[df["r_win"].notna()]
    return decided[decided["date"] <= CUTOFF], decided[decided["date"] > CUTOFF]


def bootstrap_99(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Same resampling as evaluate.paired_bootstrap, with the 99% percentile interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, PERCENTILES)
    return {"mean": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": n_boot, "seed": seed, "fights": int(len(diff))}


def verdict(boot: dict, cand_ll: float, base_ll: float) -> str:
    return PASS if boot["ci_high"] < 0 and cand_ll < base_ll else FAIL


def already_run(experiments: Path) -> list[str]:
    if not experiments.exists():
        return []
    names = pd.read_csv(experiments, usecols=["candidate"])["candidate"].astype(str)
    return sorted(names[names.str.startswith(ROW_PREFIX)])


def run_candidates(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Fit the baseline and each candidate once on `train`, score them on `test`."""
    y = test["r_win"].to_numpy(int)
    p_base = ev.baseline(train)(test)
    base = scores(y, p_base)
    ll_base = ev.per_fight_log_loss(y, p_base)
    rows = []
    for name in CANDIDATE_NAMES:
        p = ev.resolve(name)(train)(test)
        cand = scores(y, p)
        boot = bootstrap_99(ev.per_fight_log_loss(y, p) - ll_base)
        rows.append({"candidate": name, **cand, "boot": boot,
                     "verdict": verdict(boot, cand["log_loss"], base["log_loss"])})
    return base, rows


def write_report(path: Path, info: dict, base: dict, rows: list[dict]) -> None:
    lines = [
        "# Retest after the refresh (pre-registered)", "",
        f"Date: {info['today']}. Rules: `reports/preregistration_after_refresh.md` (29 Nov 2026). "
        "Code: `src/retest_after_refresh.py`. Each candidate was run once.", "",
        f"- Trained once on {info['train_fights']:,} decided fights up to and including "
        f"{CUTOFF:%d %b %Y} (frozen split, not walk-forward).",
        f"- Retest set: {info['test_fights']:,} decided fights from {info['first']:%d %b %Y} "
        f"to {info['last']:%d %b %Y}.",
        f"- Paired bootstrap of the per-fight log loss difference (candidate − baseline), "
        f"{N_BOOT:,} resamples, seed {SEED}; 99% interval = {PERCENTILES[0]}th to {PERCENTILES[1]}th percentile.",
        "- PROMOTE only if the whole 99% interval is below 0 AND the candidate's pooled log loss "
        "is lower. Nothing is promoted automatically. A failure retires the idea.", "",
        f"Baseline (current Glicko model): accuracy {base['accuracy']:.2%}, log loss "
        f"{base['log_loss']:.4f}, Brier {base['brier']:.4f}.", "",
        "| Candidate | Accuracy | Log loss | Brier | Difference | 99% interval | Better pooled | Verdict |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        b = r["boot"]
        lines.append(f"| {r['candidate']} | {r['accuracy']:.2%} | {r['log_loss']:.4f} | {r['brier']:.4f} | "
                     f"{b['mean']:+.4f} | {b['ci_low']:+.4f} to {b['ci_high']:+.4f} | "
                     f"{'yes' if r['log_loss'] < base['log_loss'] else 'no'} | {r['verdict']} |")
    lines += ["", "Negative difference = the candidate has lower (better) log loss.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def log_rows(experiments: Path, base: dict, rows: list[dict], today: str) -> None:
    for r in rows:
        b = r["boot"]
        ev.log_experiment({
            "candidate": ROW_PREFIX + r["candidate"],
            "candidate_scores": pd.DataFrame({"log_loss": [r["log_loss"]]}, index=["pooled"]),
            "baseline_scores": pd.DataFrame({"log_loss": [base["log_loss"]]}, index=["pooled"]),
            "log_loss_diff": b, "verdict": r["verdict"] + " [99% interval, frozen split after 21 Nov 2026]",
        }, experiments, date=today)


def retest(df: pd.DataFrame, *, dry_run: bool = False, report: Path = REPORT,
           experiments: Path = ev.EXPERIMENTS, today: dt.date | None = None, log=print) -> dict:
    """Run the pre-registered retest on `df` (rows as evaluate.load_data returns them,
    with the feature-group columns). Raises RetestStopped if it can't run."""
    today = (today or dt.date.today()).isoformat()
    train, test = split(df)
    n = len(test)
    log(f"Retest set: {n:,} decided fights after {CUTOFF:%d %b %Y} (need {MIN_FIGHTS}); "
        f"training: {len(train):,} decided fights up to and including {CUTOFF:%d %b %Y}.")
    if n < MIN_FIGHTS:
        log(f"{TOO_FEW} ({n:,} decided fights after {CUTOFF:%d %b %Y}; {MIN_FIGHTS} needed). Nothing written.")
        return {"status": "too_few", "test_fights": n}
    done = already_run(experiments)
    if done:
        raise RetestStopped(f"The retest has already been run ({', '.join(done)} in {experiments}); "
                            "the pre-registration allows one run.")
    if Path(report).exists():
        # A report without rows means an earlier run stopped part-way: still one run.
        raise RetestStopped(f"{report} already exists, so the retest has been run (perhaps part-way); "
                            "the pre-registration allows one run. Look at that report; don't rerun.")
    check_frozen()
    if dry_run:
        log(f"Dry run: would fit the baseline and {', '.join(CANDIDATE_NAMES)} once each, score them on "
            f"these {n:,} fights, and write {report.name} and {len(CANDIDATE_NAMES)} rows to "
            f"{experiments.name}. Nothing was run or written.")
        return {"status": "dry_run", "test_fights": n}
    base, rows = run_candidates(train, test)
    info = {"today": today, "train_fights": len(train), "test_fights": n,
            "first": test["date"].min(), "last": test["date"].max()}
    write_report(report, info, base, rows)
    log_rows(experiments, base, rows, today)
    for r in rows:
        b = r["boot"]
        log(f"  {r['candidate']:<17} {b['mean']:+.5f}  99% [{b['ci_low']:+.5f}, {b['ci_high']:+.5f}]  {r['verdict']}")
    log(f"Wrote {report} and {len(rows)} rows to {experiments}. Nothing was promoted.")
    return {"status": "done", "test_fights": n, "baseline": base, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="report the count and plan; run and write nothing")
    args = ap.parse_args(argv)
    try:
        # The dry run only needs the dates and results; the real run adds the group columns.
        df = ev.load_data() if args.dry_run else ev.load_data(GROUPS)
        retest(df, dry_run=args.dry_run)
    except RetestStopped as e:
        print(f"RETEST STOPPED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

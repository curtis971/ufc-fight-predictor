"""Tests for the pre-registered retest (src/retest_after_refresh.py).

Synthetic data and temporary folders only: the real data is never read.
Run from the project folder:  python -m pytest tests/test_retest_after_refresh.py
"""

import re

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src import retest_after_refresh as rt
from src.features import group_columns
from src.train import FEATURE_COLS

COLS = FEATURE_COLS + group_columns(rt.GROUPS)


def synthetic(n_train: int, n_test: int, seed: int = 0) -> pd.DataFrame:
    """Rows shaped like evaluate.load_data(GROUPS): n_train decided fights up to and
    including the cutoff, n_test after it. The result depends on two inputs plus noise."""
    rng = np.random.default_rng(seed)
    dates = np.concatenate([
        rt.CUTOFF - pd.to_timedelta(rng.integers(0, 3000, n_train), unit="D"),
        rt.CUTOFF + pd.to_timedelta(rng.integers(1, 200, n_test), unit="D")])
    X = pd.DataFrame(rng.normal(size=(n_train + n_test, len(COLS))), columns=COLS)
    z = 0.8 * X["diff_glicko"] - 0.6 * X["diff_age"]
    df = X.assign(fight_id=[f"f{i}" for i in range(len(X))], date=pd.to_datetime(dates),
                  r_win=(rng.random(len(X)) < 1 / (1 + np.exp(-z))).astype(float))
    return df.sort_values("date").reset_index(drop=True)


def files_in(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def paths(tmp_path):
    exp = tmp_path / "experiments.csv"
    exp.write_text("candidate,pooled_log_loss,baseline_log_loss,diff,ci_low,ci_high,verdict,date\n"
                   "x,0.6,0.6,0,0,0,DON'T PROMOTE,2026-11-01\n", encoding="utf-8")
    return {"report": tmp_path / "retest_after_refresh.md", "experiments": exp}


def test_settings_match_the_preregistration():
    text = rt.PREREGISTRATION.read_text(encoding="utf-8")
    m = re.search(r"\*\*Minimum (\d+) decided fights after (\d{1,2} \w{3} \d{4})\*\*", text)
    assert m, "the pre-registration's minimum line was not found"
    assert int(m.group(1)) == rt.MIN_FIGHTS == 300
    assert pd.Timestamp(m.group(2)) == rt.CUTOFF == pd.Timestamp("2026-11-21")
    assert "up to and including 21 Nov 2026" in text and "**Fights dated after 21 Nov 2026 only**" in text
    assert "**2,000 resamples, seed 20261126**" in text and (rt.N_BOOT, rt.SEED) == (2000, 20261126)
    assert re.search(r"\*\*99% interval\*\*.*?from the 0\.5th to the\s+99\.5th percentile", text, re.S)
    assert rt.PERCENTILES == (0.5, 99.5)
    listed = re.findall(r"^\| `(\w+)` \|", text, flags=re.M)
    assert listed == rt.CANDIDATE_NAMES
    for c in ("diff_age", "diff_glicko", "diff_sapm", "diff_td_per15"):
        assert f"`{c}`" in text
    assert ev.LEAN_COLS == ["diff_age", "diff_glicko", "diff_sapm", "diff_td_per15"]


def test_data_not_later_than_cutoff_stops(paths, tmp_path):
    df = synthetic(500, 0)
    assert df["date"].max() <= rt.CUTOFF
    before = files_in(tmp_path)
    with pytest.raises(rt.RetestStopped, match="not after 21 Nov 2026"):
        rt.retest(df, log=lambda *_: None, **paths)
    assert files_in(tmp_path) == before


def test_too_few_fights_gives_no_verdict_and_writes_nothing(paths, tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "run_candidates", lambda *a: pytest.fail("a candidate was run"))
    before = files_in(tmp_path)
    logs = []
    s = rt.retest(synthetic(500, rt.MIN_FIGHTS - 1), log=logs.append, **paths)
    assert s == {"status": "too_few", "test_fights": rt.MIN_FIGHTS - 1}
    assert any(l.startswith(f"too few fights, no verdict ({rt.MIN_FIGHTS - 1:,} decided fights") for l in logs)
    assert files_in(tmp_path) == before


def test_fights_on_the_cutoff_date_are_training_rows():
    df = synthetic(400, 10)
    df.loc[0, "date"] = rt.CUTOFF
    train, test = rt.split(df)
    assert train["date"].max() == rt.CUTOFF and (test["date"] > rt.CUTOFF).all()
    assert len(train) + len(test) == len(df)


def test_dry_run_runs_and_writes_nothing(paths, tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "run_candidates", lambda *a: pytest.fail("a candidate was run"))
    before = files_in(tmp_path)
    logs = []
    s = rt.retest(synthetic(500, rt.MIN_FIGHTS), dry_run=True, log=logs.append, **paths)
    assert s == {"status": "dry_run", "test_fights": rt.MIN_FIGHTS}
    assert any("Dry run" in l and "lean" in l and "Nothing was run or written" in l for l in logs)
    assert files_in(tmp_path) == before


def test_lean_model_is_corner_neutral():
    df = synthetic(800, 50, seed=1)
    assert ev.resolve("lean") is ev.lean and ev.lean.columns == ev.LEAN_COLS
    swapped = df.copy()
    swapped[FEATURE_COLS] = -swapped[FEATURE_COLS]
    swapped["r_win"] = 1 - swapped["r_win"]
    p = ev.lean(df)(df)
    assert np.allclose(ev.lean(df)(swapped), 1 - p)          # swapping corners swaps the chances
    assert np.allclose(ev.lean(swapped)(swapped), 1 - p)     # and training on swapped data changes nothing
    assert np.allclose(ev.lean(df)(df.assign(diff_slpm=99.0)), p)  # only its four inputs are used


def test_full_run_on_synthetic_data_logs_every_candidate_once(paths):
    df = synthetic(1500, rt.MIN_FIGHTS, seed=2)
    s = rt.retest(df, log=lambda *_: None, today=pd.Timestamp("2027-06-01").date(), **paths)
    assert s["status"] == "done" and [r["candidate"] for r in s["rows"]] == rt.CANDIDATE_NAMES
    for r in s["rows"]:
        b = r["boot"]
        assert b["ci_low"] <= b["mean"] <= b["ci_high"] and b["fights"] == rt.MIN_FIGHTS
        want = rt.PASS if b["ci_high"] < 0 and r["log_loss"] < s["baseline"]["log_loss"] else rt.FAIL
        assert r["verdict"] == want
    exp = pd.read_csv(paths["experiments"])
    assert exp["candidate"].tolist() == ["x"] + [rt.ROW_PREFIX + c for c in rt.CANDIDATE_NAMES]
    assert (exp["date"].iloc[1:] == "2027-06-01").all()
    report = paths["report"].read_text(encoding="utf-8")
    assert all(f"| {c} |" in report for c in rt.CANDIDATE_NAMES) and "Nothing is promoted automatically" in report
    with pytest.raises(rt.RetestStopped, match="already been run"):   # one run only
        rt.retest(df, log=lambda *_: None, **paths)


def test_99_interval_is_wider_than_the_harness_95_interval():
    diff = np.random.default_rng(3).normal(-0.001, 0.05, 400)
    b99, b95 = rt.bootstrap_99(diff), ev.paired_bootstrap(diff, rt.N_BOOT, rt.SEED)
    assert b99["mean"] == b95["mean"]
    assert b99["ci_low"] < b95["ci_low"] and b99["ci_high"] > b95["ci_high"]


def test_verdict_rule():
    assert rt.verdict({"ci_high": -1e-4}, 0.60, 0.61) == rt.PASS
    assert rt.verdict({"ci_high": 1e-4}, 0.60, 0.61) == rt.FAIL      # interval reaches 0
    assert rt.verdict({"ci_high": -1e-4}, 0.62, 0.61) == rt.FAIL     # worse pooled

"""Replay tests for src/refresh_data.py. Temporary folders only, no network.

The "old" data is the current raw data cut off after 2026-03-31; the "new
download" is the current raw data. Refreshing one into the other must give back
exactly the current processed files, model metrics and README.
"""

import hashlib
import shutil

import pandas as pd
import pytest

from src import clean, features, refresh_data as rd

# Every test here replays the raw Kaggle files, which are not in the repository.
RAW_DIR = rd.RAW
_missing = [f for f in rd.RAW_FILES if not (RAW_DIR / f).exists()]
pytestmark = [
    pytest.mark.needs_data,     # skipped in CI (CI=true): data/raw is git-ignored
    pytest.mark.skipif(
        bool(_missing),
        reason=f"data/raw/ is missing {', '.join(_missing)}: download the Kaggle dataset "
               "(see README, 'Rebuilding from the raw data') to run the data-refresh tests"),
]
from src.train import TRAIN_FROM

CUTOFF = "2026-03-31"
TODAY = pd.Timestamp("2026-11-26").date()


def fingerprint() -> dict:
    """Hashes of every real file the replay must never touch."""
    paths = ([rd.RAW / f for f in rd.RAW_FILES]
             + [rd.PROCESSED / f for f in ("fights.csv", "fighters.csv", "features.csv")]
             + [rd.MODELS / f for f in ("model.joblib", "metrics.json", "calibration.png", "coefficients.png")]
             + [rd.README])
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def old_state(root):
    """A project-like folder holding the data as it was on CUTOFF."""
    rd.truncated_copy(rd.RAW, root / "raw", CUTOFF)
    clean.main(root / "raw", root / "processed")
    features.main(root / "processed")
    return root


def new_download(root, edit=None):
    """A copy of the current raw files, optionally changed by edit(tables)."""
    shutil.copytree(rd.RAW, root, ignore=shutil.ignore_patterns("ufcstats_cache"))
    if edit:
        tables = {f: pd.read_csv(root / f, dtype=str, keep_default_na=False) for f in rd.RAW_FILES}
        edit(tables)
        for f, df in tables.items():
            df.to_csv(root / f, index=False)
    return root


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    before = fingerprint()
    root = old_state(tmp_path_factory.mktemp("replay"))
    # README as it would have read on the cutoff date: the refresh must restore it.
    # The "data through" lines are built from the data, in update_readme's format.
    def through(processed):
        d = pd.read_csv(processed / "fights.csv", usecols=["date"], parse_dates=["date"])["date"]
        last = d.max()
        return f"The data ends on {last.day} {last:%b %Y}.", f"{len(d):,} fights from 1993 to {last:%b %Y}"
    (now_end, now_count), (old_end, old_count) = through(rd.PROCESSED), through(root / "processed")
    text = rd.README.read_text(encoding="utf-8")
    assert text.count(now_end) == 1 and text.count(now_count) == 1
    old_text = text.replace(now_end, old_end).replace(now_count, old_count)
    assert old_text != text
    (root / "README.md").write_text(old_text, encoding="utf-8")
    logs = []
    summary = rd.refresh(rd.RAW, raw=root / "raw", processed=root / "processed", models=root / "models",
                         readme=root / "README.md", reports=root / "reports", backup_root=root,
                         today=TODAY, log=logs.append)
    yield root, summary, logs
    assert fingerprint() == before, "the replay changed real project files"


@pytest.mark.slow
def test_replay_rebuilds_the_current_data_exactly(replay):
    root, summary, _ = replay
    for f in ("fights.csv", "fighters.csv", "features.csv"):
        assert (root / "processed" / f).read_bytes() == (rd.PROCESSED / f).read_bytes(), f
    assert (root / "models" / "metrics.json").read_bytes() == (rd.MODELS / "metrics.json").read_bytes()
    assert (root / "README.md").read_bytes() == rd.README.read_bytes()
    assert summary["readme_warnings"] == []
    # The old state was backed up first, and the raw files are now the new ones.
    backup = root / f"backup_{TODAY.isoformat()}"
    assert summary["backup"] == str(backup)
    assert (backup / "raw" / "event.csv").exists() and (backup / "processed" / "features.csv").exists()
    for f in rd.RAW_FILES:
        assert (root / "raw" / f).read_bytes() == (rd.RAW / f).read_bytes(), f


def test_replay_counts_the_real_new_fights(replay):
    _, summary, _ = replay
    a = summary["added"]
    ev = pd.read_csv(rd.RAW / "event.csv", parse_dates=["date"])
    fi = pd.read_csv(rd.RAW / "fight.csv").merge(ev, on="event_id")
    later = fi[fi["date"] > CUTOFF]
    assert a["fights"] == len(later) > 0
    assert a["events"] == later["event_id"].nunique()
    processed = pd.read_csv(rd.PROCESSED / "fights.csv", parse_dates=["date"])
    assert a["ufc_fights"] == int((processed["date"] > CUTOFF).sum())
    assert a["first"] == later["date"].min() and a["last"] == later["date"].max()
    assert a["old_last"] == ev.loc[ev["date"] <= CUTOFF, "date"].max()
    assert set(a["fight_ids"]) == set(later["fight_id"])


def test_replay_out_of_sample_table(replay):
    root, summary, _ = replay
    t, info = summary["oos"], summary["oos_info"]
    feats = pd.read_csv(rd.PROCESSED / "features.csv", parse_dates=["date"])
    old_last = summary["added"]["old_last"]
    decided = feats[feats["r_win"].notna() & (feats["date"] >= TRAIN_FROM)]
    assert info["test_fights"] == int((decided["date"] > old_last).sum())
    assert info["train_fights"] == int((decided["date"] <= old_last).sum())
    assert list(t.index) == ["Current model (Glicko)", "Old Elo model (elo_k64)",
                             "Pick the higher Glicko rating", "Coin flip"]
    assert (t["fights"] == info["test_fights"]).all()
    assert t["accuracy"].between(0, 1).all()
    assert t.loc["Current model (Glicko)", ["log_loss", "brier"]].notna().all()
    report = (root / "reports" / f"refresh_{TODAY.isoformat()}.md").read_text(encoding="utf-8")
    assert "Old Elo model (elo_k64)" in report and f"{info['test_fights']:,}" in report


@pytest.mark.slow
def test_dry_run_changes_nothing(tmp_path):
    root = old_state(tmp_path / "old")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    before = {p: p.read_bytes() for p in files}
    s = rd.refresh(rd.RAW, dry_run=True, raw=root / "raw", processed=root / "processed",
                   models=root / "models", readme=root / "README.md", reports=root / "reports",
                   backup_root=root, today=TODAY, log=lambda *_: None)
    assert s["added"]["fights"] > 0 and not s["oos"].empty
    assert sorted(p for p in root.rglob("*") if p.is_file()) == files
    assert all(p.read_bytes() == b for p, b in before.items())


def _run(old_root, new_root):
    return rd.refresh(new_root, dry_run=True, raw=old_root / "raw", processed=old_root / "processed",
                      today=TODAY, log=lambda *_: None)


def test_changed_known_fight_is_caught(tmp_path):
    old = old_state(tmp_path / "old")
    known = pd.read_csv(old / "raw" / "fight.csv", dtype=str)["fight_id"].iloc[5]

    def edit(t):
        f = t["fight.csv"]
        i = f.index[f["fight_id"] == known][0]
        f.at[i, "method"] = "Submission" if f.at[i, "method"] != "Submission" else "KO/TKO"

    with pytest.raises(rd.RefreshStopped, match=rf"(?s)known rows differ.*fight\.csv {known} method"):
        _run(old, new_download(tmp_path / "new", edit))


@pytest.mark.slow
def test_formatting_only_change_is_allowed(tmp_path):
    old = old_state(tmp_path / "old")

    def edit(t):
        t["fight.csv"].at[0, "details"] = "  " + t["fight.csv"].at[0, "details"] + "   "
        t["fighter.csv"].at[0, "weight_lbs"] = t["fighter.csv"].at[0, "weight_lbs"] + ".0"  # snapshot column

    s = _run(old, new_download(tmp_path / "new", edit))
    assert len(s["diff"]["trivial"]) == 1 and s["diff"]["substantive"] == []


@pytest.mark.slow
def test_duplicate_fight_id_fails_the_checks(tmp_path):
    old = old_state(tmp_path / "old")

    def edit(t):
        f = t["fight.csv"]
        t["fight.csv"] = pd.concat([f, f.iloc[[0]]], ignore_index=True)

    with pytest.raises(rd.RefreshStopped, match="duplicate fight_id in fight.csv"):
        _run(old, new_download(tmp_path / "new", edit))


def test_other_checks_fail_loudly():
    new = rd.read_raw(rd.RAW)
    known = set(new["fight.csv"]["fight_id"])
    assert rd.run_checks(new, known, TODAY)["failures"] == []

    def failures(change):
        t = {f: df.copy() for f, df in new.items()}
        change(t)
        return " ".join(rd.run_checks(t, known, TODAY)["failures"])

    def unknown_fighter(t): t["fight.csv"].at[0, "b_id"] = "nobody"
    def bad_result(t): t["fight.csv"].at[0, "result_status"] = "maybe"
    def future(t): t["event.csv"].at[0, "date"] = "2027-01-01"

    def same_night(t):  # a new fight putting a known fighter in twice on a recent night
        f = t["fight.csv"]
        row = f.iloc[[0]].assign(fight_id="ffffffffffffffff")
        t["fight.csv"] = pd.concat([f, row], ignore_index=True)

    assert "not in fighter.csv" in failures(unknown_fighter)
    assert "unknown result_status" in failures(bad_result)
    assert "dated in the future" in failures(future)
    assert "two fights on the same night" in failures(same_night)
    assert rd.run_checks(new, known, TODAY)["shared_names"]   # listed, not a failure


@pytest.mark.slow
def test_column_mismatch_stops(tmp_path):
    old = old_state(tmp_path / "old")
    with pytest.raises(rd.RefreshStopped, match="columns differ"):
        _run(old, new_download(tmp_path / "new", lambda t: t["fight.csv"].pop("referee")))

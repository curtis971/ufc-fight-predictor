"""Guards that keep the pre-registered retest honest (src/retest_after_refresh.py,
src/evaluate.py). Synthetic data and temporary paths only.

Run from the project folder:  python -m pytest tests/test_retest_guards.py
"""

import pandas as pd
import pytest

import src.evaluate as ev
from src import retest_after_refresh as rt
from test_retest_after_refresh import synthetic


def test_frozen_definitions_match_the_code_today():
    rt.check_frozen()                          # the committed code is the pre-registered one


@pytest.mark.parametrize("key", list(rt.FROZEN))
def test_a_changed_definition_stops_the_retest(key):
    spec = rt.current_spec()
    spec[key] = "changed"
    with pytest.raises(rt.RetestStopped, match="differs from its pre-registered definition"):
        rt.check_frozen(spec)


def test_frozen_check_also_runs_in_the_dry_run(tmp_path, monkeypatch):
    spec = rt.current_spec()
    spec["lean columns"] = ["diff_age", "diff_glicko"]
    monkeypatch.setattr(rt, "current_spec", lambda: spec)
    with pytest.raises(rt.RetestStopped, match="lean columns"):
        rt.retest(synthetic(500, rt.MIN_FIGHTS), dry_run=True, report=tmp_path / "r.md",
                  experiments=tmp_path / "e.csv", log=lambda *_: None)


def test_an_existing_report_counts_as_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "run_candidates", lambda *a: pytest.fail("a candidate was run"))
    report = tmp_path / "retest_after_refresh.md"
    report.write_text("partial run\n", encoding="utf-8")
    with pytest.raises(rt.RetestStopped, match="already exists"):
        rt.retest(synthetic(500, rt.MIN_FIGHTS), report=report, experiments=tmp_path / "e.csv",
                  log=lambda *_: None)
    assert report.read_text(encoding="utf-8") == "partial run\n"


@pytest.mark.parametrize("name", ["damage", "grappling_style", "matchup", "gradient_boosting", "lean",
                                  "damage+matchup", "layoff+damage"])
def test_comparing_a_retest_candidate_after_the_cutoff_is_refused(name, tmp_path):
    df = synthetic(400, 20)                    # data now runs past 21 Nov 2026
    cand = ev.CANDIDATES.get(name, ev.baseline)
    with pytest.raises(SystemExit, match="pre-registered retest"):
        ev.retest_peek_guard(name, cand, df, experiments=tmp_path / "none.csv")


def test_the_peek_guard_allows_everything_else(tmp_path):
    after = synthetic(400, 20)
    before = synthetic(400, 0)
    exp = tmp_path / "e.csv"
    ev.retest_peek_guard("temperature", ev.temperature, after, experiments=exp)       # not a retest candidate
    ev.retest_peek_guard("damage", ev.baseline, before, experiments=exp)              # data not past the cutoff
    pd.DataFrame({"candidate": ["retest_damage"]}).to_csv(exp, index=False)
    ev.retest_peek_guard("damage", ev.baseline, after, experiments=exp)               # retest already done


def test_the_cli_calls_the_guard(monkeypatch):
    seen = []
    monkeypatch.setattr(ev, "load_data", lambda *a, **k: synthetic(400, 20))
    monkeypatch.setattr(ev, "retest_peek_guard", lambda name, cand, df: (seen.append(name), (_ for _ in ()).throw(SystemExit("guard"))))
    with pytest.raises(SystemExit, match="guard"):
        ev.main(["compare", "damage"])
    assert seen == ["damage"]

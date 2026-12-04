"""Tests for src/refresh_greco.py. Synthetic only: a fake command runner and
temporary folders; no real command is run and the real data is never touched.

Run from the project folder:  python -m pytest tests/test_refresh_greco.py
"""

import datetime as dt
import json

import pytest

from src import refresh_greco as rg

TODAY = dt.date(2027, 5, 1)
DRY_REPORT = "New: 3 events (3 UFC), 40 fights ...\nData checks passed.\nDry run: nothing was changed.\n"


class FakeRunner:
    """Records commands; returns (code, output) by step. `fail` = a word in the
    command that makes it fail; `after_real` = a callback run after the real refresh."""

    def __init__(self, fail=None, dry_report=DRY_REPORT, on_evaluate=None):
        self.cmds, self.fail, self.dry_report, self.on_evaluate = [], fail, dry_report, on_evaluate

    def __call__(self, cmd):
        self.cmds.append(cmd)
        text = " ".join(cmd)
        if self.fail and self.fail in text:
            return 1, "boom"
        if "refresh_data.py" in text and "--dry-run" in text:
            return 0, self.dry_report
        if "evaluate.py" in text and self.on_evaluate:
            self.on_evaluate()
        return 0, "ok"

    def scripts(self):
        """The step of each command, e.g. 'adapt_greco.py', 'refresh_data.py --dry-run', 'git clone'."""
        out = []
        for c in self.cmds:
            if c[0] == "git":
                out.append("git " + (c[1] if c[1] != "-C" else c[3]))
            else:
                name = c[1].replace("\\", "/").rsplit("/", 1)[-1]
                out.append(name + (" --dry-run" if "--dry-run" in c else ""))
        return out


@pytest.fixture
def world(tmp_path):
    """A Greco folder with the six CSVs (plain folder, not a git clone) and
    project-like files (README, walk_forward.json, metrics.json) in a temp folder."""
    greco = tmp_path / "greco"
    greco.mkdir()
    for f in rg.GRECO_FILES:
        (greco / f).write_text("x\n", encoding="utf-8")
    proj = tmp_path / "proj"
    proj.mkdir()
    files = {"readme": proj / "README.md", "walk_forward": proj / "walk_forward.json",
             "metrics": proj / "metrics.json"}
    files["readme"].write_text("**63.44% accuracy and a log loss of 0.6398 on 2,538 fights.**\n"
                               "| 2026 (to 21 Nov) | 502 | 63.8% | 0.640 |\nNothing to see here.\n",
                               encoding="utf-8")
    files["walk_forward"].write_text(json.dumps(WF_OLD), encoding="utf-8")
    files["metrics"].write_text(json.dumps(METRICS), encoding="utf-8")
    return {"greco": greco, "out_root": tmp_path / "out", "raw": proj / "raw", **files}


WF_OLD = {"fights": 2538, "accuracy": 0.634358, "log_loss": 0.639755, "brier": 0.224513,
          "first_test_date": "2022-01-15", "last_test_date": "2026-11-21",
          "years": {"2026": {"fights": 502, "accuracy": 0.63745, "log_loss": 0.640199, "brier": 0.224}}}
WF_NEW = {"fights": 2700, "accuracy": 0.631, "log_loss": 0.6412, "brier": 0.2251,
          "first_test_date": "2022-01-15", "last_test_date": "2027-04-25",
          "years": {"2026": {"fights": 545, "accuracy": 0.6312, "log_loss": 0.6421, "brier": 0.225},
                    "2027": {"fights": 120, "accuracy": 0.6, "log_loss": 0.65, "brier": 0.23}}}
METRICS = {"test_fights": 1055, "results": {"model (test)": {"accuracy": 0.6464, "log_loss": 0.6369,
                                                              "brier": 0.2228}}}


def snapshot(world):
    return {k: world[k].read_bytes() for k in ("readme", "walk_forward", "metrics")}


def call(world, runner, **kw):
    args = {k: world[k] for k in ("out_root", "raw", "readme", "walk_forward", "metrics")}
    return rg.refresh_greco(world["greco"], run=runner, today=TODAY, log=lambda *_: None, **args, **kw)


def test_dry_run_changes_nothing(world):
    before = snapshot(world)
    runner = FakeRunner()
    s = call(world, runner, dry_run=True, ask=lambda _: pytest.fail("asked for YES in a dry run"))
    assert s["status"] == "dry_run"
    assert runner.scripts() == ["adapt_greco.py", "refresh_data.py --dry-run"]
    assert snapshot(world) == before
    adapt = runner.cmds[0]
    assert adapt[adapt.index("--out") + 1] == str(world["out_root"] / "greco-adapted-2027-05-01")
    assert adapt[adapt.index("--base") + 1] == str(world["raw"])


@pytest.mark.parametrize("fail, ran", [
    ("adapt_greco.py", ["adapt_greco.py"]),
    ("--dry-run", ["adapt_greco.py", "refresh_data.py --dry-run"]),
    ("evaluate.py", ["adapt_greco.py", "refresh_data.py --dry-run", "refresh_data.py", "uncertainty.py",
                     "evaluate.py"]),
    ("uncertainty.py", ["adapt_greco.py", "refresh_data.py --dry-run", "refresh_data.py", "uncertainty.py"]),
])
def test_a_failing_step_stops_the_rest(world, fail, ran):
    runner = FakeRunner(fail=fail)
    with pytest.raises(rg.Stopped, match="failed .*Nothing after it was run"):
        call(world, runner, yes=True)
    assert runner.scripts() == ran


def test_a_stopped_real_refresh_skips_evaluate_and_the_readme_report(world):
    runner = FakeRunner()

    def fail_real_run(cmd):      # only the real run (no --dry-run) fails
        if "refresh_data.py" in " ".join(cmd) and "--dry-run" not in cmd:
            runner.cmds.append(cmd)
            return 1, "REFRESH STOPPED"
        return runner(cmd)

    with pytest.raises(rg.Stopped, match="'Real refresh' failed"):
        call(world, fail_real_run, yes=True)
    assert runner.scripts() == ["adapt_greco.py", "refresh_data.py --dry-run", "refresh_data.py"]


@pytest.mark.parametrize("answer", ["", "yes", "Yes", "y", "YES please"])
def test_the_real_run_needs_YES(world, answer):
    before = snapshot(world)
    runner = FakeRunner()
    with pytest.raises(rg.Stopped, match="Not confirmed"):
        call(world, runner, ask=lambda _: answer)
    assert runner.scripts() == ["adapt_greco.py", "refresh_data.py --dry-run"]
    assert snapshot(world) == before


def test_no_answer_at_all_is_not_a_yes(world):
    def eof(_):
        raise EOFError
    runner = FakeRunner()
    with pytest.raises(rg.Stopped, match="Not confirmed"):
        call(world, runner, ask=eof)
    assert "refresh_data.py" not in runner.scripts()


def test_YES_runs_every_step_and_lists_readme_lines(world):
    asked = []
    runner = FakeRunner(on_evaluate=lambda: world["walk_forward"].write_text(json.dumps(WF_NEW), encoding="utf-8"))
    s = call(world, runner, ask=lambda q: asked.append(q) or " YES ")
    assert len(asked) == 1 and s["status"] == "done"
    assert runner.scripts() == ["adapt_greco.py", "refresh_data.py --dry-run", "refresh_data.py",
                                "uncertainty.py", "evaluate.py", "retest_after_refresh.py --dry-run"]
    text = "\n".join(s["readme_lines"])
    assert "README line 1:" in text and "README line 2:" in text and "README line 3" not in text
    assert "63.44%  ->  63.10%" in text and "0.6398  ->  0.6412" in text and "2,538  ->  2,700" in text
    assert "502 | 63.7% | 0.640  ->  545 | 63.1% | 0.642" in text


def test_readme_report_leaves_history_and_the_retest_cutoff_alone():
    readme = ("Once it reports at least 300 decided fights after 21 Nov 2026, run it once.\n"
              "Before it, the same test gave 63.68% / 0.6373 on 2,357 fights (Jan 2022 – Aug 2026).\n"
              "**63.44% accuracy and a log loss of 0.6398 on 2,538 fights (Jan 2022 – Nov 2026).**\n"
              "| 2026 (to 21 Nov) | 502 | 63.8% | 0.640 |\n")
    lines = rg.readme_updates(readme, WF_OLD, WF_NEW, METRICS, METRICS)
    text = "\n".join(lines)
    assert "README line 1" not in text and "README line 2" not in text   # cutoff and history untouched
    assert "Jan 2022 – Nov 2026  ->  Jan 2022 – Apr 2027" in text
    assert "(to 21 Nov)  ->  (remove: the year is now complete)" in text
    assert "New test year 2027: add a row  | 2027 | 120 | 60.0% | 0.650 |" in text


def test_yes_flag_skips_the_prompt(world):
    runner = FakeRunner()
    s = call(world, runner, yes=True, ask=lambda _: pytest.fail("asked although --yes"))
    assert s["status"] == "done" and "evaluate.py" in runner.scripts()


def test_nothing_new_stops_before_the_prompt(world):
    runner = FakeRunner(dry_report="Nothing new after 21 Nov 2026.\nDry run: nothing was changed.\n")
    s = call(world, runner, ask=lambda _: pytest.fail("asked although nothing is new"))
    assert s["status"] == "nothing_new" and runner.scripts() == ["adapt_greco.py", "refresh_data.py --dry-run"]


def test_missing_folder_is_cloned_shallow_and_nothing_is_scraped(world, tmp_path):
    target = tmp_path / "fresh-greco"
    runner = FakeRunner()

    def clone_then_fake(cmd):
        if cmd[:2] == ["git", "clone"]:
            target.mkdir()
            for f in rg.GRECO_FILES:
                (target / f).write_text("x\n", encoding="utf-8")
        return runner(cmd)

    world["greco"] = target
    call(world, clone_then_fake, dry_run=True)
    assert runner.cmds[0] == ["git", "clone", "--depth", "1", rg.GRECO_URL, str(target)]
    everything = " ".join(" ".join(c) for c in runner.cmds)
    assert "ufcstats.com" not in everything
    # Only the project's own scripts run; nothing from inside the Greco folder.
    assert all(c[0] == "git" or str(target) not in c[1] for c in runner.cmds)


def test_a_git_clone_is_updated_with_a_fast_forward_pull(world):
    (world["greco"] / ".git").mkdir()
    runner = FakeRunner()
    call(world, runner, dry_run=True)
    assert runner.cmds[0] == ["git", "-C", str(world["greco"]), "pull", "--ff-only"]


def test_missing_csvs_stop_before_anything_runs(world):
    (world["greco"] / rg.GRECO_FILES[0]).unlink()
    runner = FakeRunner()
    with pytest.raises(rg.Stopped, match="is missing"):
        call(world, runner, dry_run=True)
    assert runner.cmds == []


def test_folders_inside_the_project_are_refused(world):
    with pytest.raises(rg.Stopped, match="outside the project"):
        rg.refresh_greco(rg.ROOT / "data" / "greco", run=FakeRunner(), dry_run=True, log=lambda *_: None)


def test_dated_output_folder_never_reuses_an_existing_one(tmp_path):
    (tmp_path / "greco-adapted-2027-05-01").mkdir()
    assert rg.new_folder(tmp_path, TODAY).name == "greco-adapted-2027-05-01_2"

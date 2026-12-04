"""Start-up checks: missing or unreadable files give a plain message with the exact
commands, never a Python traceback; files older than the data give a warning.

Temporary folders only (UFC_DATA_ROOT, UFC_JOURNAL_PATH).
Run from the project folder:  python -m pytest tests/test_app_checks.py
"""

import shutil
from pathlib import Path

import pytest

from src import app_checks as ac

ROOT = Path(__file__).resolve().parents[1]


def run_app(root, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_DATA_ROOT", str(root))
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "journal" / "predictions.csv"))
    return AppTest.from_file("../app.py", default_timeout=180).run()


def copy_project_files(dest: Path, skip=()):
    for rel, _, _ in ac.REQUIRED:
        if rel not in skip:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest / rel)


def test_missing_files_lists_each_with_commands_in_pipeline_order(tmp_path):
    items = ac.missing_files(tmp_path)
    assert [m.path for m in items] == [p for p, _, _ in ac.REQUIRED]
    assert ac.commands_in_order(items) == [ac.CLEAN, ac.FEATURES, ac.TRAIN, ac.EVALUATE]
    msg = ac.missing_message(items)
    for p, _, _ in ac.REQUIRED:
        assert f"`{p}`" in msg
    # Committed files can be restored with git; the fight data isn't in the repository,
    # so the message says where to get it instead of offering a git checkout for it.
    assert "git checkout -- models/model.joblib models/metrics.json reports/walk_forward.json" in msg
    assert "git checkout -- data/" not in msg
    assert "isn't included in this repository" in msg
    for c in ac.GET_DATA:
        assert f"`{c}`" in msg
    assert "1. `python src\\clean.py`" in msg and "4. `python src\\evaluate.py`" in msg


def test_only_missing_data_gives_no_git_checkout(tmp_path):
    msg = ac.missing_message([m for m in ac.missing_files(tmp_path) if ac.is_data(m.path)])
    assert "git checkout" not in msg and "adapt_greco.py" in msg and "1. `python src\\clean.py`" in msg


@pytest.mark.needs_data
def test_the_real_project_is_complete():
    assert ac.missing_files(ROOT) == []


@pytest.mark.needs_data
def test_only_the_missing_model_asks_for_training(tmp_path):
    copy_project_files(tmp_path, skip={"models/model.joblib"})
    items = ac.missing_files(tmp_path)
    assert [m.path for m in items] == ["models/model.joblib"]
    assert ac.commands_in_order(items) == [ac.FEATURES, ac.TRAIN]


def test_app_on_an_empty_folder_shows_a_plain_error(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    at = run_app(empty, monkeypatch, tmp_path)
    assert not at.exception, at.exception                          # no traceback
    assert len(at.error) == 1
    text = at.error[0].value
    assert text.startswith("**The app can't start: some files it needs are missing.**")
    assert "python src\\clean.py" in text and "python src\\train.py" in text and "python src\\evaluate.py" in text
    assert len(at.tabs) == 0                                       # stopped before any tab
    assert not list(empty.iterdir())                               # nothing written


@pytest.mark.needs_data
def test_app_with_an_unreadable_model_shows_a_plain_error(tmp_path, monkeypatch):
    root = tmp_path / "root"
    copy_project_files(root)
    (root / "models" / "model.joblib").write_bytes(b"not a model")
    at = run_app(root, monkeypatch, tmp_path)
    assert not at.exception, at.exception
    text = at.error[0].value
    assert "`models/model.joblib` couldn't be read" in text
    assert "git checkout -- models/model.joblib" in text and "python src\\train.py" in text
    assert len(at.tabs) == 0


@pytest.mark.needs_data
def test_app_with_a_complete_copy_starts(tmp_path, monkeypatch):
    root = tmp_path / "root"
    copy_project_files(root)
    at = run_app(root, monkeypatch, tmp_path)
    assert not at.exception, at.exception
    assert len(at.error) == 0 and len(at.tabs) == 5
    assert not any("older model" in w.value for w in at.warning)   # model and data are in step


@pytest.mark.parametrize("model, wf, expected", [
    ("2001-02-23 to 2026-11-21", "2026-11-21", 0),
    ("2001-02-23 to 2026-10-01", "2026-11-21", 1),
    ("2001-02-23 to 2026-11-21", "2026-10-01", 1),
    ("", "", 2),
])
def test_out_of_date_warnings(model, wf, expected):
    notes = ac.out_of_date("2026-11-21", model, wf)
    assert len(notes) == expected
    if model.endswith("10-01"):
        assert "python src\\train.py" in notes[0] and "01 Oct 2026" in notes[0]
    if wf.endswith("10-01"):
        assert "python src\\evaluate.py" in notes[0]


def test_unreadable_data_file_says_rebuild_not_restore():
    text = ac.unreadable_message("data/processed/fights.csv", ValueError("bad"))
    assert "`data/processed/fights.csv` couldn't be read" in text
    assert "git checkout" not in text and r"python src\clean.py" in text
    model = ac.unreadable_message("models/model.joblib", ValueError("bad"))
    assert "git checkout -- models/model.joblib" in model         # committed: restoring still works

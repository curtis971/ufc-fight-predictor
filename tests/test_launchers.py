"""One-click launchers (start_app.bat, start_app_test_journal.bat) and the app's
test-journal banner.

The launchers are run from a temporary copy with no .venv (so they stop at the
"missing .venv" line) and with USERPROFILE pointed at a temporary folder, so nothing
outside the test's own folders is created. The real journal is only ever read.
Run from the project folder:  python -m pytest tests/test_launchers.py
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import journal

ROOT = Path(__file__).resolve().parents[1]
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows batch files")


def run_bat(name: str, folder: Path, profile: Path) -> str:
    shutil.copy2(ROOT / name, folder / name)
    env = {**os.environ, "USERPROFILE": str(profile)}
    env.pop("UFC_JOURNAL_PATH", None)
    out = subprocess.run(["cmd", "/c", str(folder / name)], cwd=folder, env=env, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=60)
    return out.stdout + out.stderr


def test_launchers_have_crlf_line_endings_and_the_right_steps():
    for name in ("start_app.bat", "start_app_test_journal.bat"):
        raw = (ROOT / name).read_bytes()
        assert b"\r\n" in raw and raw.count(b"\n") == raw.count(b"\r\n"), name
        text = raw.decode()
        assert 'cd /d "%~dp0"' in text and 'call ".venv\\Scripts\\activate.bat"' in text
        assert "streamlit run app.py" in text
    test = (ROOT / "start_app_test_journal.bat").read_text()
    assert 'set "UFC_JOURNAL_PATH=%USERPROFILE%\\Documents\\UFC test journal\\test-journal.csv"' in test
    assert test.index("set \"UFC_JOURNAL_PATH") < test.index("streamlit run app.py")
    assert "UFC_JOURNAL_PATH" not in (ROOT / "start_app.bat").read_text()


@windows_only
def test_start_app_without_venv_prints_one_clear_line(tmp_path):
    out = run_bat("start_app.bat", tmp_path, tmp_path / "profile")
    lines = [ln for ln in out.splitlines() if ".venv" in ln]
    assert lines == ["The .venv folder is missing: in this folder run  py -3.15 -m venv .venv  then  "
                     ".venv\\Scripts\\pip install -r requirements.txt  and try again."]


@windows_only
def test_test_journal_launcher_shows_test_mode_first(tmp_path):
    profile = tmp_path / "profile"
    out = run_bat("start_app_test_journal.bat", tmp_path, profile)
    first = next(ln.strip() for ln in out.splitlines() if ln.strip() and not set(ln.strip()) <= {"="})
    assert first == "TEST MODE: predictions go to test-journal.csv, not your real journal"
    assert "The .venv folder is missing" in out
    assert not profile.exists()                 # stops before creating anything


def test_is_test_journal(monkeypatch, tmp_path):
    monkeypatch.delenv("UFC_JOURNAL_PATH", raising=False)
    assert not journal.is_test_journal()
    monkeypatch.setenv("UFC_JOURNAL_PATH", "  ")
    assert not journal.is_test_journal()
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(journal.DEFAULT_PATH))
    assert not journal.is_test_journal()
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "test-journal.csv"))
    assert journal.is_test_journal()


def banner_shown(at) -> bool:
    return any(journal.TEST_BANNER in w.value for w in at.warning)


@pytest.mark.needs_data
def test_app_banner_with_the_test_journal(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "test-journal.csv"))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    assert banner_shown(at)
    assert not (tmp_path / "test-journal.csv").exists()


def test_app_no_banner_with_the_real_journal(monkeypatch):
    """Unset: the app reads the real journal path (read only: nothing is saved here)."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.delenv("UFC_JOURNAL_PATH", raising=False)
    real = journal.DEFAULT_PATH
    before = real.read_bytes() if real.exists() else None
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    assert not banner_shown(at)
    assert (real.read_bytes() if real.exists() else None) == before

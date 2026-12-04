"""Refresh the data from the Greco1899/scrape_ufc_stats repo in one command.

    python src/refresh_greco.py --greco C:\\path\\to\\greco-data --dry-run   # report only
    python src/refresh_greco.py --greco C:\\path\\to\\greco-data             # asks for YES
    python src/refresh_greco.py --greco C:\\path\\to\\greco-data --yes       # no prompt

Steps, in order. It stops at the first failure, says which step failed, and
runs nothing after it:
  0. The Greco folder: if it doesn't exist (or is empty), `git clone --depth 1`
     of https://github.com/Greco1899/scrape_ufc_stats into it; if it is a git
     clone already, `git pull --ff-only` for the latest CSVs. Only its CSV files
     are read. Nothing is scraped and none of that repo's code is ever run.
  1. src/adapt_greco.py --base data/raw into a new dated folder next to the
     Greco folder (outside the project).
  2. src/refresh_data.py --from <that folder> --dry-run, with its full report.
     With --dry-run this command stops here: the project is not changed.
  3. Asks you to type YES (unless --yes), then the real refresh_data.py run
     (it backs up data/raw and data/processed first, rebuilds and retrains).
  4. python src/uncertainty.py (refits the app's uncertainty ranges for the new
     model), then python src/evaluate.py (walk-forward; rewrites reports/walk_forward.json).
  5. python src/retest_after_refresh.py --dry-run (the pre-registered retest's count).
  6. Lists the README lines that still need updating by hand, old and new
     numbers side by side. (refresh_data.py already updates the "data through" lines.)
"""

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.adapt_greco import GRECO_FILES  # noqa: E402

GRECO_URL = "https://github.com/Greco1899/scrape_ufc_stats"
RAW = ROOT / "data" / "raw"
README = ROOT / "README.md"
WALK_FORWARD = ROOT / "reports" / "walk_forward.json"
METRICS = ROOT / "models" / "metrics.json"
NOTHING_NEW = "Nothing new after"          # refresh_data.py's message when nothing is added

Runner = Callable[[list[str]], tuple[int, str]]


class Stopped(RuntimeError):
    """A step failed or was not confirmed; nothing after it ran."""


def run_streaming(cmd: list[str]) -> tuple[int, str]:
    """Run a command, showing its output as it comes, and return (exit code, output)."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    out = []
    for line in p.stdout:
        print(line, end="")
        out.append(line)
    return p.wait(), "".join(out)


def py(script: str, *args) -> list[str]:
    return [sys.executable, str(ROOT / "src" / script), *map(str, args)]


def new_folder(root: Path, today: dt.date) -> Path:
    out = root / f"greco-adapted-{today.isoformat()}"
    n = 2
    while out.exists():
        out = root / f"greco-adapted-{today.isoformat()}_{n}"
        n += 1
    return out


def inside(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder.resolve())


# ------------------------------------------------------- README lines to update
def _day(s: str) -> str:
    d = dt.date.fromisoformat(s)
    return f"{d.day} {d:%b %Y}"


def _month(s: str) -> str:
    return f"{dt.date.fromisoformat(s):%b %Y}"


def number_pairs(old_wf: dict, new_wf: dict, old_m: dict, new_m: dict) -> list[tuple[str, str, str]]:
    """(what, old text, new text) for every headline number the README states, in
    the formats it uses. Pairs whose text didn't change are left out."""
    pairs = []

    def add(what, old, new, fmt):
        if old is not None and new is not None:
            pairs.append((what, fmt(old), fmt(new)))

    pct2, pct1 = (lambda v: f"{v:.2%}"), (lambda v: f"{v:.1%}")
    dp4, dp3 = (lambda v: f"{v:.4f}"), (lambda v: f"{v:.3f}")
    count = lambda v: f"{v:,}"  # noqa: E731
    # Walk-forward headline (reports/walk_forward.json).
    add("walk-forward fights", old_wf.get("fights"), new_wf.get("fights"), count)
    add("walk-forward accuracy", old_wf.get("accuracy"), new_wf.get("accuracy"), pct2)
    add("walk-forward accuracy", old_wf.get("accuracy"), new_wf.get("accuracy"), pct1)
    add("walk-forward log loss", old_wf.get("log_loss"), new_wf.get("log_loss"), dp4)
    add("walk-forward Brier", old_wf.get("brier"), new_wf.get("brier"), dp4)
    # Dates only as the period ranges the README states, never a bare date: a bare
    # "21 Nov 2026" also appears in history and in the pre-registered retest cutoff.
    span = lambda wf: f"{_month(wf['first_test_date'])} – {_month(wf['last_test_date'])}"  # noqa: E731
    if "first_test_date" in old_wf and "first_test_date" in new_wf:
        pairs.append(("walk-forward period", span(old_wf), span(new_wf)))
    # Single window (models/metrics.json).
    o, n = old_m.get("results", {}).get("model (test)", {}), new_m.get("results", {}).get("model (test)", {})
    add("single-window fights", old_m.get("test_fights"), new_m.get("test_fights"), count)
    add("single-window accuracy", o.get("accuracy"), n.get("accuracy"), pct2)
    add("single-window accuracy", o.get("accuracy"), n.get("accuracy"), pct1)
    add("single-window log loss", o.get("log_loss"), n.get("log_loss"), dp4)
    add("single-window log loss", o.get("log_loss"), n.get("log_loss"), dp3)
    add("single-window Brier", o.get("brier"), n.get("brier"), dp4)
    for name, label in (("model without the Glicko rating", "without Glicko"),
                        ("always pick red corner", "always red"), ("pick higher win rate", "higher win rate")):
        ob, nb = old_m.get("baselines", {}).get(name, {}), new_m.get("baselines", {}).get(name, {})
        add(f"single-window {label} accuracy", ob.get("accuracy"), nb.get("accuracy"), pct1)
        add(f"single-window {label} log loss", ob.get("log_loss"), nb.get("log_loss"), dp3)
    if all(k in m for m in (old_m, new_m) for k in ("train_period", "test_period")):
        def ranges(m):
            (a, b), (c, d) = m["train_period"].split(" to "), m["test_period"].split(" to ")
            return {"training period": f"from {_day(a)} to {_day(b)}",
                    "test period": f"from {_day(c)} to {_day(d)}",
                    "test period (months)": f"{_month(c)} – {_month(d)}"}
        old_r, new_r = ranges(old_m), ranges(new_m)
        pairs += [(f"single-window {k}", old_r[k], new_r[k]) for k in old_r]
    return [(w, a, b) for w, a, b in pairs if a != b]


def year_rows(old_wf: dict, new_wf: dict) -> dict[str, tuple[str, str]]:
    """Per test year: (old, new) as '| fights | accuracy | log loss |' cells."""
    out = {}
    for y, nv in new_wf.get("years", {}).items():
        ov = old_wf.get("years", {}).get(y)
        cell = (lambda v: f"{v['fights']:,} | {v['accuracy']:.1%} | {v['log_loss']:.3f}")
        old = cell(ov) if ov else "(new year)"
        if old != cell(nv):
            out[y] = (old, cell(nv))
    return out


def readme_updates(readme_text: str, old_wf: dict, new_wf: dict, old_m: dict, new_m: dict) -> list[str]:
    """Report lines: each README line that states an old number, with old -> new."""
    pairs = number_pairs(old_wf, new_wf, old_m, new_m)
    years = year_rows(old_wf, new_wf)
    report = []
    for i, line in enumerate(readme_text.splitlines(), 1):
        found = [(w, a, b) for w, a, b in pairs
                 if re.search(rf"(?<![\d.]){re.escape(a)}(?![\d])", line)]
        row = re.match(r"\|\s*(\d{4})\b", line)        # a table row of the per-year results
        if row and row.group(1) in years:
            found.append((f"test year {row.group(1)} (fights | accuracy | log loss)", *years[row.group(1)]))
        label = re.search(r"\(to (\d{1,2} [A-Z][a-z]{2})\)", line) if row else None
        if label and new_wf.get("last_test_date"):
            d = dt.date.fromisoformat(new_wf["last_test_date"])
            if str(d.year) == row.group(1) and label.group(1) != f"{d.day} {d:%b}":
                found.append((f"test year {row.group(1)} label", f"(to {label.group(1)})", f"(to {d.day} {d:%b})"))
            elif d.year > int(row.group(1)):
                found.append((f"test year {row.group(1)} label", f"(to {label.group(1)})",
                              "(remove: the year is now complete)"))
        if found:
            report.append(f"README line {i}: {line.strip()}")
            seen = set()
            for w, a, b in found:
                if (a, b) not in seen:
                    seen.add((a, b))
                    report.append(f"    {w}: {a}  ->  {b}")
    old_years, new_years = set(old_wf.get("years", {})), set(new_wf.get("years", {}))
    for y in sorted(new_years - old_years):
        v = new_wf["years"][y]
        report.append(f"New test year {y}: add a row  | {y} | {v['fights']:,} | {v['accuracy']:.1%} | "
                      f"{v['log_loss']:.3f} |")
    for y in sorted(old_years - new_years):
        report.append(f"Test year {y} is no longer one of the five: remove its row.")
    return report


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------- pipeline
def refresh_greco(greco: Path, *, dry_run: bool = False, yes: bool = False, out_root: Path | None = None,
                  run: Runner = run_streaming, ask: Callable[[str], str] = input,
                  raw: Path = RAW, readme: Path = README, walk_forward: Path = WALK_FORWARD,
                  metrics: Path = METRICS, today: dt.date | None = None, log=print) -> dict:
    """The whole Greco refresh (see the module docstring). Raises Stopped on any failure."""
    today = today or dt.date.today()
    greco = Path(greco)
    out_root = Path(out_root) if out_root else greco.parent
    if inside(greco, ROOT) or inside(out_root, ROOT):
        raise Stopped(f"The Greco folder and the output folder must be outside the project ({ROOT}).")

    def step(name: str, cmd: list[str]) -> str:
        log(f"\n=== {name} ===\n$ {' '.join(cmd)}")
        code, text = run(cmd)
        if code != 0:
            raise Stopped(f"Step '{name}' failed (exit code {code}). Nothing after it was run.")
        return text

    # 0. The Greco CSVs: clone, update, or use as they are.
    if not greco.exists() or not any(greco.iterdir()):
        step("Clone the Greco repo", ["git", "clone", "--depth", "1", GRECO_URL, str(greco)])
    elif (greco / ".git").exists():
        step("Update the Greco clone", ["git", "-C", str(greco), "pull", "--ff-only"])
    missing = [f for f in GRECO_FILES if not (greco / f).exists()]
    if missing:
        raise Stopped(f"{greco} is missing {', '.join(missing)}.")

    # 1. Convert into a new dated folder (outside the project).
    out = new_folder(out_root, today)
    step("Convert with adapt_greco.py", py("adapt_greco.py", "--greco", greco, "--out", out, "--base", raw))

    # 2. Dry run of the refresh.
    report = step("Refresh dry run", py("refresh_data.py", "--from", out, "--dry-run"))
    if NOTHING_NEW in report:
        log("\nNothing new in the Greco data: no refresh needed. The project was not changed.")
        return {"status": "nothing_new", "adapted": out}
    if dry_run:
        log("\n--dry-run: stopped after the dry-run report. The project was not changed.")
        return {"status": "dry_run", "adapted": out}

    # 3. Confirm, then the real run.
    if not yes:
        try:
            answer = ask("\nType YES to run the real refresh (anything else stops): ")
        except EOFError:
            answer = ""
        if answer.strip() != "YES":
            raise Stopped("Not confirmed (YES was not typed). The project was not changed.")
    old_wf, old_m = read_json(walk_forward), read_json(metrics)
    step("Real refresh", py("refresh_data.py", "--from", out))
    # The retrained model makes the saved ranges stale: refit them for the new data.
    step("Uncertainty ranges", py("uncertainty.py"))

    # 4-5. Re-score and the retest count.
    step("Walk-forward evaluation", py("evaluate.py"))
    step("Retest dry run", py("retest_after_refresh.py", "--dry-run"))

    # 6. README lines to update by hand.
    lines = readme_updates(readme.read_text(encoding="utf-8"), old_wf, read_json(walk_forward),
                           old_m, read_json(metrics))
    log("\n=== README lines to update by hand (old -> new) ===")
    log("\n".join(lines) if lines else "None found: no headline number in the README changed.")
    log("\nRows in tables of earlier results (for example the Elo comparison) may also match; "
        "update only the current-model numbers.")
    return {"status": "done", "adapted": out, "readme_lines": lines}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--greco", required=True, type=Path,
                    help="folder for the Greco download (cloned there if missing; outside the project)")
    ap.add_argument("--dry-run", action="store_true", help="stop after the refresh dry-run report; change nothing")
    ap.add_argument("--yes", action="store_true", help="don't ask for YES before the real refresh")
    args = ap.parse_args(argv)
    try:
        refresh_greco(args.greco, dry_run=args.dry_run, yes=args.yes)
    except Stopped as e:
        print(f"\nSTOPPED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

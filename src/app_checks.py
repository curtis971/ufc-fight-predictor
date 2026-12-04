"""Start-up checks for the app: plain messages instead of Python tracebacks.

missing_files(root): required files that aren't there, each with the command that
rebuilds it (and, for committed files, the git command that restores them; the
fight data is not in the repository, so for it the message says how to download it).
out_of_date(...): files older than the data, with the command that updates them.
Nothing here changes any file.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CLEAN, FEATURES, TRAIN, EVALUATE = (r"python src\clean.py", r"python src\features.py",
                                    r"python src\train.py", r"python src\evaluate.py")
UNCERTAINTY = r"python src\uncertainty.py"
ORDER = [CLEAN, FEATURES, TRAIN, UNCERTAINTY, EVALUATE]         # pipeline order


@dataclass
class Missing:
    path: str           # relative to the project folder, forward slashes
    what: str
    commands: list[str]


REQUIRED = [  # (path, what it is, commands that rebuild it)
    ("data/processed/fights.csv", "the cleaned fight data", [CLEAN]),
    ("data/processed/fighters.csv", "the cleaned fighter list", [CLEAN]),
    ("models/model.joblib", "the saved model", [FEATURES, TRAIN]),
    ("models/metrics.json", "the model's single-window test numbers", [FEATURES, TRAIN]),
    ("reports/walk_forward.json", "the walk-forward headline numbers", [EVALUATE]),
]


def missing_files(root: Path) -> list[Missing]:
    root = Path(root)
    return [Missing(p, what, cmds) for p, what, cmds in REQUIRED if not (root / p).is_file()]


def commands_in_order(items) -> list[str]:
    wanted = {c for m in items for c in m.commands}
    return [c for c in ORDER if c in wanted]


GRECO_URL = "https://github.com/Greco1899/scrape_ufc_stats"
# adapt_greco.py never writes into data\raw itself, so it converts into a folder beside
# the project and the CSVs are copied in (checked on a fresh copy, 3 Dec 2026).
GET_DATA = [rf"git clone --depth 1 {GRECO_URL} ..\greco-data",
            r"python src\adapt_greco.py --greco ..\greco-data --out ..\ufc-raw",
            r"mkdir data\raw", r"copy ..\ufc-raw\*.csv data\raw"]


def is_data(path: str) -> bool:
    """Fight data isn't in the repository (it's built from the UFCStats download);
    everything else REQUIRED (models, headline numbers) is committed."""
    return path.startswith("data/")


def missing_message(items: list[Missing]) -> str:
    """Markdown for st.error: which files, then exactly what to run."""
    files = "\n".join(f"- `{m.path}` ({m.what})" for m in items)
    steps = "\n".join(f"{i}. `{c}`" for i, c in enumerate(commands_in_order(items), start=1))
    committed = [m.path for m in items if not is_data(m.path)]
    text = "**The app can't start: some files it needs are missing.**\n\n" + files
    if committed:
        text += ("\n\nThese files are part of the project, so the quickest fix is to restore the committed "
                 f"copies. From the project folder, run:\n\n`git checkout -- {' '.join(committed)}`")
    if any(is_data(m.path) for m in items):
        text += ("\n\nThe fight data isn't included in this repository (see **Data** in the README). "
                 "Get the free UFCStats data once, from the project folder:\n\n"
                 + "\n".join(f"- `{c}`" for c in GET_DATA)
                 + "\n\nThen build the files, in this order:\n\n" + steps)
    else:
        text += "\n\nOr rebuild them (needs the raw data in `data/raw`), in this order:\n\n" + steps
    return text + "\n\nThen restart the app: `streamlit run app.py`."


def unreadable_message(paths: str | list[str], error: Exception) -> str:
    """Markdown for st.error when a file exists but can't be loaded."""
    paths = [paths] if isinstance(paths, str) else list(paths)
    cmds = [c for c in ORDER if any(c in cs for p, _, cs in REQUIRED if p in paths)]
    names = " or ".join(f"`{p}`" for p in paths)
    head = (f"**The app can't start: {names} couldn't be read** "
            f"(`{type(error).__name__}: {str(error).replace('`', chr(39))}`).\n\n")
    if any(is_data(p) for p in paths):     # not committed: rebuild it, there's nothing to restore
        rebuild = ", then ".join(f"`{c}`" for c in cmds) or f"`{CLEAN}`"
        return head + f"Rebuild it: {rebuild}. Then restart the app: `streamlit run app.py`."
    fix = (" or rebuild it: " + ", then ".join(f"`{c}`" for c in cmds)) if cmds else ""
    return (head + f"Restore the committed copy with `git checkout -- {' '.join(paths)}`{fix}. "
            "Then restart the app: `streamlit run app.py`.")


def _end(text) -> pd.Timestamp | None:
    """The last date in 'YYYY-MM-DD to YYYY-MM-DD' (or a plain date); None if unreadable."""
    try:
        t = pd.Timestamp(str(text).split(" to ")[-1])
    except (ValueError, TypeError):
        return None
    return None if pd.isna(t) else t


def out_of_date(data_end, model_trained_on: str, walk_forward_last: str) -> list[str]:
    """Plain warnings when the model or the headline numbers are older than the data."""
    data_end = pd.Timestamp(data_end)
    out = []
    model_end = _end(model_trained_on)
    if model_end is None or model_end < data_end:
        when = "an unknown date" if model_end is None else f"{model_end:%d %b %Y}"
        out.append(f"The saved model was trained on fights up to {when}, but the data goes up to "
                   f"{data_end:%d %b %Y}. Predictions still work, using the older model. To update it, run "
                   f"`{FEATURES}`, then `{TRAIN}`, then `{UNCERTAINTY}`, and restart the app.")
    wf_end = _end(walk_forward_last)
    if wf_end is None or wf_end < data_end:
        when = "an unknown date" if wf_end is None else f"{wf_end:%d %b %Y}"
        out.append(f"The walk-forward headline numbers only cover fights up to {when} (data: "
                   f"{data_end:%d %b %Y}). To update them, run `{EVALUATE}` and restart the app.")
    return out

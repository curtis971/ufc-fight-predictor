"""Prediction journal for the app: save predictions, record results, score them.

Saved to data/predictions.csv (git-ignored: it's your private record).
Set the UFC_JOURNAL_PATH environment variable to use a different file (the tests do).
Every write first copies the previous version to journal_backups/ next to the file
(data/journal_backups/predictions_<timestamp>.csv; the newest 30 are kept).
"""

import datetime as dt
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "predictions.csv"
DRAW = "Draw / No contest"
KEEP_BACKUPS = 30           # newest journal backups kept in journal_backups/
COLUMNS = ["saved_at", "fighter_a", "fighter_b", "fight_date", "p_a", "p_b",
           "model_version", "actual_winner"]


def journal_path() -> Path:
    return Path(os.environ.get("UFC_JOURNAL_PATH", DEFAULT_PATH))


TEST_BANNER = "Test journal in use: nothing here goes into your real journal"


def is_test_journal() -> bool:
    """True when UFC_JOURNAL_PATH points anywhere other than the real journal."""
    set_to = os.environ.get("UFC_JOURNAL_PATH", "").strip()
    if not set_to:
        return False
    return Path(set_to).resolve() != DEFAULT_PATH.resolve()


def model_version() -> str:
    """Short git commit of the code/model, or the metrics.json date if git isn't available."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return "git " + out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    metrics = ROOT / "models" / "metrics.json"
    return f"metrics {dt.date.fromtimestamp(metrics.stat().st_mtime):%Y-%m-%d}"


def load(path: Path | None = None) -> pd.DataFrame:
    """All saved predictions (an empty table with the right columns if none yet)."""
    path = path or journal_path()
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"actual_winner": "string"}, keep_default_na=False)
    df["actual_winner"] = df["actual_winner"].fillna("")
    return df.reindex(columns=COLUMNS)


def backup_dir(path: Path | None = None) -> Path:
    """Backups live next to the journal: data/journal_backups for the real one."""
    return (path or journal_path()).parent / "journal_backups"


def backup(path: Path | None = None, keep: int = KEEP_BACKUPS) -> Path | None:
    """Copy the current journal (if any) to journal_backups/predictions_<timestamp>.csv
    and keep only the newest `keep` backups. Returns the new backup's path."""
    path = path or journal_path()
    if not path.exists():
        return None
    folder = backup_dir(path)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{path.stem}_{dt.datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    shutil.copy2(path, dest)
    old = sorted(folder.glob(f"{path.stem}_*.csv"))
    for p in old[:-keep] if keep > 0 else old:
        p.unlink()
    return dest


def save(df: pd.DataFrame, path: Path | None = None) -> None:
    """Write the journal, after backing up the previous version."""
    path = path or journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    backup(path)
    df.reindex(columns=COLUMNS).to_csv(path, index=False)


def export_bytes(path: Path | None = None) -> bytes:
    """The journal file exactly as stored (for the app's download button)."""
    path = path or journal_path()
    return path.read_bytes() if path.exists() else b""


def integrity_problems(df: pd.DataFrame) -> pd.DataFrame:
    """Read-only check: duplicate predictions (same two fighters in either order, fight
    date and model version), win chances that aren't numbers between 0 and 1, and a
    recorded winner who is neither fighter. One row per problem; nothing is changed."""
    rows = []
    keys = [_key(a, b, d, v) for a, b, d, v in
            zip(df["fighter_a"], df["fighter_b"], df["fight_date"], df["model_version"])]
    first = {}
    for i, k in zip(df.index, keys):
        if k in first:
            rows.append({"row": i, "problem": f"duplicate of row {first[k]} (same fighters, fight date "
                                              "and model version)"})
        else:
            first[k] = i
    for col in ("p_a", "p_b"):
        v = pd.to_numeric(df[col], errors="coerce")
        for i in df.index[v.isna() | (v < 0) | (v > 1)]:
            raw = df.at[i, col]
            shown = repr(raw) if isinstance(raw, str) else str(raw)
            rows.append({"row": i, "problem": f"{col} = {shown} is not a chance between 0 and 1"})
    w = df["actual_winner"].fillna("").astype(str)
    ok = w.eq("") | w.eq(DRAW) | w.eq(df["fighter_a"].astype(str)) | w.eq(df["fighter_b"].astype(str))
    for i in df.index[~ok]:
        rows.append({"row": i, "problem": f"winner {w[i]!r} is neither fighter"})
    out = pd.DataFrame(rows, columns=["row", "problem"])
    if len(out):
        out = out.assign(fighters=[f"{df.at[r, 'fighter_a']} vs {df.at[r, 'fighter_b']}" for r in out["row"]])
    return out.sort_values("row", kind="mergesort").reset_index(drop=True) if len(out) else out


def add(fighter_a: str, fighter_b: str, fight_date: dt.date, p_a: float,
        version: str | None = None, path: Path | None = None) -> None:
    row = {"saved_at": dt.datetime.now().isoformat(timespec="seconds"),
           "fighter_a": fighter_a, "fighter_b": fighter_b, "fight_date": f"{fight_date:%Y-%m-%d}",
           "p_a": round(float(p_a), 4), "p_b": round(1 - float(p_a), 4),
           "model_version": version or model_version(), "actual_winner": ""}
    save(pd.concat([load(path), pd.DataFrame([row])], ignore_index=True), path)


def _key(fighter_a: str, fighter_b: str, fight_date: str, version: str) -> tuple:
    """Same two fighters (either order), same fight date, same model version."""
    return (*sorted((str(fighter_a), str(fighter_b))), str(fight_date), str(version))


def _duplicates(predictions, date: str, version: str, log: pd.DataFrame) -> list[bool]:
    """For each (fighter_a, fighter_b, p_a): already in `log`, or earlier in the list."""
    seen = {_key(a, b, d, v) for a, b, d, v in
            zip(log["fighter_a"], log["fighter_b"], log["fight_date"], log["model_version"])}
    out = []
    for a, b, _ in predictions:
        key = _key(a, b, date, version)
        out.append(key in seen)
        seen.add(key)
    return out


def already_saved(predictions: list[tuple[str, str, float]], fight_date: dt.date,
                  version: str | None = None, path: Path | None = None) -> list[bool]:
    """Which predictions save_card would skip as duplicates, without writing anything."""
    return _duplicates(predictions, f"{fight_date:%Y-%m-%d}", version or model_version(), load(path))


def add_many(predictions: list[tuple[str, str, float]], fight_date: dt.date,
             version: str | None = None, path: Path | None = None) -> tuple[int, int]:
    """Save (fighter_a, fighter_b, p_a) predictions for one fight date, skipping any
    already in the journal (or repeated in the list). Returns (saved, skipped)."""
    saved, skipped = save_card(predictions, fight_date, version, path)
    return len(saved), len(skipped)


def save_card(predictions: list[tuple[str, str, float]], fight_date: dt.date,
              version: str | None = None, path: Path | None = None) -> tuple[list[dict], list[tuple]]:
    """add_many, returning exactly what happened: the rows written and the
    (fighter_a, fighter_b, p_a) predictions skipped as duplicates. Nothing is
    written (no file, no backup) when there is nothing new to save."""
    version = version or model_version()
    date = f"{fight_date:%Y-%m-%d}"
    log = load(path)
    now = dt.datetime.now().isoformat(timespec="seconds")
    rows, skipped = [], []
    for (a, b, p_a), dup in zip(predictions, _duplicates(predictions, date, version, log)):
        if dup:
            skipped.append((a, b, p_a))
            continue
        rows.append({"saved_at": now, "fighter_a": a, "fighter_b": b, "fight_date": date,
                     "p_a": round(float(p_a), 4), "p_b": round(1 - float(p_a), 4),
                     "model_version": version, "actual_winner": ""})
    if rows:
        save(pd.concat([log, pd.DataFrame(rows)], ignore_index=True) if len(log) else pd.DataFrame(rows), path)
    return rows, skipped


def pending(log: pd.DataFrame) -> pd.DataFrame:
    """Predictions still waiting for a result (no winner recorded)."""
    return log[log["actual_winner"].fillna("").astype(str).eq("")]


def pending_by_date(log: pd.DataFrame) -> pd.DataFrame:
    """Pending predictions grouped by fight (event) date, earliest first:
    columns "Event date", "Waiting" (count) and "Fights"."""
    p = pending(log)
    cols = ["Event date", "Waiting", "Fights"]
    if p.empty:
        return pd.DataFrame(columns=cols)
    g = p.assign(_f=p["fighter_a"].astype(str) + " vs " + p["fighter_b"].astype(str)).groupby(
        p["fight_date"].astype(str), sort=True)
    return pd.DataFrame({"Event date": list(g.groups), "Waiting": g.size().to_list(),
                         "Fights": g["_f"].agg("; ".join).to_list()}, columns=cols)


def set_result(index: int, winner: str, path: Path | None = None) -> None:
    """winner: fighter_a's name, fighter_b's name, DRAW, or '' to clear."""
    df = load(path)
    allowed = {df.at[index, "fighter_a"], df.at[index, "fighter_b"], DRAW, ""}
    if winner not in allowed:
        raise ValueError(f"{winner!r} is not in this fight")
    df.at[index, "actual_winner"] = winner
    save(df, path)


def score(df: pd.DataFrame) -> dict:
    """Accuracy and log loss on predictions with a winner recorded.
    Draws/no contests and unfinished fights are left out. The model's pick is
    fighter A when p_a >= 0.5."""
    if len(df) == 0:
        return {"finished": 0, "accuracy": None, "log_loss": None}
    winner = df["actual_winner"].fillna("")
    a_won = winner.eq(df["fighter_a"])
    done = a_won | winner.eq(df["fighter_b"])
    if not done.any():
        return {"finished": 0, "accuracy": None, "log_loss": None}
    p_a = df.loc[done, "p_a"].astype(float).clip(1e-15, 1 - 1e-15)
    y = a_won[done]
    p_winner = np.where(y, p_a, 1 - p_a)
    return {"finished": int(done.sum()),
            "accuracy": float(((p_a >= 0.5) == y).mean()),
            "log_loss": float(-np.log(p_winner).mean())}

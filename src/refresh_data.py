"""Refresh the fight data from a newer Kaggle download (offline, no network).

    python src/refresh_data.py --from <folder with the new Kaggle CSVs> [--dry-run]

Steps, in order. It stops (exit code 1) at the first problem and changes nothing:
  1. The new folder has the same 7 files with the same columns as data/raw.
  2. Every fight already known is unchanged in the new download: events, fights,
     round stats, bonuses and fighters' fixed details. Differences are listed.
     Whitespace-only and "170" vs "170.0" differences are trivial; anything else
     stops the refresh.
  3. New fights = fights at events after the current last date. It reports how
     many events, fights and new fighters are added, and the date range.
  4. Data checks on the whole new download (they fail loudly; see run_checks).
  5. Out-of-sample check: the current model pipeline is trained only on fights up
     to the old last date and scores the new fights. It is compared with the old
     Elo model (elo_k64) and with "pick the higher Glicko rating".
With --dry-run it stops here. Otherwise it then:
  6. backs up data/raw and data/processed to data/backup_<date>/ (git-ignored),
  7. copies the new raw files over data/raw,
  8. rebuilds data/processed (clean.py, features.py) and retrains (train.py),
  9. updates the "data through" lines in the README and writes
     reports/refresh_<date>.md. The app's "Fight data through" banner reads the
     date from the data, so it updates by itself.

The walk-forward headline numbers (README, app) are NOT re-run here. After a
refresh, run `python src/evaluate.py` and update them by hand.
"""

import argparse
import datetime as dt
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import clean, features, train  # noqa: E402
from src.elo_variants import variant_features  # noqa: E402

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
README = ROOT / "README.md"
BACKUP_ROOT = ROOT / "data"

RAW_FILES = ["event.csv", "fight.csv", "round.csv", "fighter.csv",
             "fighter_bonus.csv", "master.csv", "scrape_error.csv"]
# Rows matched by these keys must be unchanged for every already-known fight.
KEYS = {"event.csv": ["event_id"], "fight.csv": ["fight_id"], "round.csv": ["fight_id", "round_no"]}
# fighter.csv: fixed details (used by the model or the app) must not change.
# The career columns are a snapshot taken on the scrape date, so they change for
# every active fighter; they are counted, not compared.
FIGHTER_FIXED = ["fighter_name", "height", "reach_inches", "stance", "dob"]
FIGHTER_SNAPSHOT = ["fighter_nick_name", "weight_lbs", "slpm", "str_acc", "sapm", "str_def",
                    "td_avg", "td_acc", "td_def", "sub_avg"]
RESULTS = {"win", "draw", "no_contest"}
SHOW = 20   # differences / problems printed per kind


class RefreshStopped(RuntimeError):
    """The new download can't be trusted as it is; nothing was changed."""


# ------------------------------------------------------------------- reading
def read_raw(folder: Path) -> dict[str, pd.DataFrame]:
    """Every raw file as text, exactly as written (so comparisons are exact)."""
    missing = [f for f in RAW_FILES if not (folder / f).exists()]
    if missing:
        raise RefreshStopped(f"{folder} is missing {', '.join(missing)}")
    return {f: pd.read_csv(folder / f, dtype=str, keep_default_na=False) for f in RAW_FILES}


def check_columns(old: dict, new: dict) -> list[str]:
    problems = []
    for f in RAW_FILES:
        a, b = list(old[f].columns), list(new[f].columns)
        if a != b:
            gone, extra = [c for c in a if c not in b], [c for c in b if c not in a]
            problems.append(f"{f}: columns differ (missing {gone or '-'}, extra {extra or '-'}"
                            + (", same names in a different order" if not gone and not extra else "") + ")")
    return problems


# ---------------------------------------------------------------- comparison
def _norm(v: str) -> str:
    """Trivial-formatting view of a value: collapsed whitespace, numbers as numbers."""
    v = " ".join(v.split())
    try:
        return repr(float(v))
    except ValueError:
        return v


def _diff_keyed(file: str, old: pd.DataFrame, new: pd.DataFrame, keys: list[str],
                columns: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """(trivial, substantive) differences for rows of `old`, matched on `keys`."""
    cols = columns or [c for c in old.columns if c not in keys]
    # A duplicated key in the new download is compared on its first row here and
    # then fails run_checks' duplicate-id check.
    m = old.merge(new.drop_duplicates(keys), on=keys, how="left", suffixes=("", "__new"), indicator=True)
    trivial, real = [], []
    for _, row in m[m["_merge"] == "left_only"].iterrows():
        real.append({"file": file, "key": "/".join(row[k] for k in keys), "column": "(whole row)",
                     "old": "present", "new": "missing"})
    both = m[m["_merge"] == "both"]
    for c in cols:
        a, b = both[c], both[f"{c}__new"]
        changed = a != b
        for i in both.index[changed]:
            d = {"file": file, "key": "/".join(both.at[i, k] for k in keys), "column": c,
                 "old": a[i], "new": b[i]}
            (trivial if _norm(a[i]) == _norm(b[i]) else real).append(d)
    return trivial, real


def compare_known(old: dict, new: dict) -> dict:
    """Differences between the old data and the new download, for known rows only."""
    trivial, real = [], []
    known = set(old["fight.csv"]["fight_id"])
    for f, keys in KEYS.items():
        t, r = _diff_keyed(f, old[f], new[f], keys)
        trivial += t
        real += r
    # Round rows the new download adds to a known fight.
    nr = new["round.csv"]
    extra = nr[nr["fight_id"].isin(known)].merge(old["round.csv"][KEYS["round.csv"]], how="left",
                                                 indicator=True)
    for _, row in extra[extra["_merge"] == "left_only"].iterrows():
        real.append({"file": "round.csv", "key": f"{row['fight_id']}/{row['round_no']}",
                     "column": "(whole row)", "old": "missing", "new": "present"})
    # Bonuses: the same set per known fight.
    ob, nb = old["fighter_bonus.csv"], new["fighter_bonus.csv"]
    ob_set = set(map(tuple, ob[["fight_id", "bonus_type"]].to_numpy()))
    nb_set = set(map(tuple, nb[nb["fight_id"].isin(known)][["fight_id", "bonus_type"]].to_numpy()))
    for fid, bonus in sorted(ob_set ^ nb_set):
        real.append({"file": "fighter_bonus.csv", "key": fid, "column": "bonus_type",
                     "old": bonus if (fid, bonus) in ob_set else "", "new": bonus if (fid, bonus) in nb_set else ""})
    # Fighters: fixed details must match; a blank filled in is listed but allowed.
    t, r = _diff_keyed("fighter.csv", old["fighter.csv"], new["fighter.csv"], ["fighter_id"], FIGHTER_FIXED)
    filled = [d for d in r if d["old"] == "" and d["column"] != "(whole row)"]
    real += [d for d in r if d not in filled]
    trivial += t
    snap = old["fighter.csv"].merge(new["fighter.csv"], on="fighter_id", suffixes=("", "__new"))
    snapshot_changed = int(sum((snap[c] != snap[f"{c}__new"]) for c in FIGHTER_SNAPSHOT).gt(0).sum())
    return {"trivial": trivial, "substantive": real, "filled": filled, "snapshot_changed": snapshot_changed}


def new_data(old: dict, new: dict) -> dict:
    """What the new download adds. Fights at known (or earlier-dated) events are a problem."""
    old_ev, new_ev = old["event.csv"], new["event.csv"]
    old_last = pd.to_datetime(old_ev["date"]).max()
    known_fights = set(old["fight.csv"]["fight_id"])
    added_ev = new_ev[~new_ev["event_id"].isin(old_ev["event_id"])]
    late_ev = added_ev[pd.to_datetime(added_ev["date"]) <= old_last]
    nf = new["fight.csv"]
    added = nf[~nf["fight_id"].isin(known_fights)].merge(new_ev[["event_id", "event_name", "date"]],
                                                          on="event_id", how="left")
    late = added[pd.to_datetime(added["date"]) <= old_last]
    added = added[pd.to_datetime(added["date"]) > old_last]
    ufc = added["event_name"].str.strip().str.contains(clean.UFC_EVENT_PATTERN)
    new_fighters = new["fighter.csv"][~new["fighter.csv"]["fighter_id"].isin(old["fighter.csv"]["fighter_id"])]
    dates = pd.to_datetime(added["date"])
    return {
        "old_last": old_last, "events": int(added["event_id"].nunique()),
        "ufc_events": int(added.loc[ufc, "event_id"].nunique()),
        "fights": len(added), "ufc_fights": int(ufc.sum()),
        "new_fighters": len(new_fighters), "new_fighter_names": sorted(new_fighters["fighter_name"].str.strip()),
        "first": dates.min() if len(added) else None, "last": dates.max() if len(added) else None,
        "late_events": late_ev["event_name"].tolist(), "late_fights": late["fight_id"].tolist(),
        "fight_ids": added["fight_id"].tolist(),
    }


# -------------------------------------------------------------------- checks
def _rounds_scheduled(time_format: str) -> int | None:
    """'3 Rnd (5-5-5)' -> 3. None when unknown, including 'Unlimited Rnd (15)'
    (old PRIDE formats: the number is the round length, any round count is valid)."""
    if "unlimited" in time_format.lower():
        return None
    m = re.search(r"\(([\d\-]+)\)", time_format)
    return len(m.group(1).split("-")) if m else None


def run_checks(new: dict, known_fight_ids: set, today: dt.date) -> dict:
    """Data checks on the whole new download. Returns {'failures': [...], 'notes': [...]}.

    Fail: duplicate ids; a fight without two different, known fighters (or without
    a known event); an invalid result; a fight dated in the future; a fighter in two
    fights on the same night, unless every fight involved is already in the old
    data (early tournament nights, last one in 2011). Note only: fighters sharing a name.
    """
    ev, fi, rd, fr = (new[f] for f in ("event.csv", "fight.csv", "round.csv", "fighter.csv"))
    fail, notes = [], []

    def bad(msg: str, items) -> None:
        items = list(items)
        if items:
            shown = ", ".join(map(str, items[:SHOW])) + (" …" if len(items) > SHOW else "")
            fail.append(f"{msg} ({len(items)}): {shown}")

    # 1. Duplicate ids.
    bad("duplicate fight_id in fight.csv", fi["fight_id"][fi["fight_id"].duplicated()].unique())
    bad("duplicate fight_id in master.csv", new["master.csv"]["fight_id"][new["master.csv"]["fight_id"].duplicated()].unique())
    bad("duplicate event_id in event.csv", ev["event_id"][ev["event_id"].duplicated()].unique())
    bad("duplicate fighter_id in fighter.csv", fr["fighter_id"][fr["fighter_id"].duplicated()].unique())
    bad("duplicate round in round.csv", (rd["fight_id"] + "/" + rd["round_no"])[rd.duplicated(["fight_id", "round_no"])])

    # 2. Two known fighters, a known event.
    ids = set(fr["fighter_id"])
    bad("fight with a missing fighter id", fi["fight_id"][(fi["r_id"] == "") | (fi["b_id"] == "")])
    bad("fighter fights themselves", fi["fight_id"][fi["r_id"] == fi["b_id"]])
    bad("fight with a fighter not in fighter.csv",
        fi["fight_id"][~fi["r_id"].isin(ids) | ~fi["b_id"].isin(ids)])
    bad("fight with an event not in event.csv", fi["fight_id"][~fi["event_id"].isin(ev["event_id"])])
    bad("round rows for an unknown fight", rd["fight_id"][~rd["fight_id"].isin(fi["fight_id"])].unique())

    # 3. Valid results.
    status = fi["result_status"].str.strip()
    bad("unknown result_status", fi["fight_id"][~status.isin(RESULTS)])
    win = status == "win"
    bad("win whose winner is not one of the two fighters",
        fi["fight_id"][win & (fi["winner_id"] != fi["r_id"]) & (fi["winner_id"] != fi["b_id"])])
    bad("draw / no contest with a winner", fi["fight_id"][~win & (fi["winner_id"] != "")])
    bad("fight with no method", fi["fight_id"][fi["method"].str.strip() == ""])
    rnd = pd.to_numeric(fi["round"], errors="coerce")
    bad("finish round not a whole number >= 1", fi["fight_id"][~(rnd >= 1) | (rnd % 1 != 0)])
    sched = fi["time_format"].map(_rounds_scheduled)
    bad("finish round after the last scheduled round", fi["fight_id"][sched.notna() & (rnd > sched)])
    bad("finish time not m:ss", fi["fight_id"][~fi["time"].str.strip().str.fullmatch(r"\d{1,2}:\d{2}")])

    # 4. Dates: valid and not in the future.
    dates = pd.to_datetime(ev["date"], format="%Y-%m-%d", errors="coerce")
    bad("event with an invalid date", ev["event_id"][dates.isna()])
    bad("event dated in the future", (ev["event_name"] + " " + ev["date"])[dates.dt.date > today])

    # 5. Nobody in two fights on the same night.
    f = fi.merge(ev[["event_id", "date"]], on="event_id", how="left")
    long = pd.concat([f[["fight_id", "date", "r_id"]].set_axis(["fight_id", "date", "fighter_id"], axis=1),
                      f[["fight_id", "date", "b_id"]].set_axis(["fight_id", "date", "fighter_id"], axis=1)])
    twice = long[long.duplicated(["date", "fighter_id"], keep=False)]
    known_night = (twice["fight_id"].isin(known_fight_ids)
                   .groupby([twice["date"], twice["fighter_id"]]).transform("all"))
    names = fr.set_index("fighter_id")["fighter_name"].str.strip()
    new_twice = twice[~known_night].drop_duplicates(["date", "fighter_id"])
    bad("fighter in two fights on the same night",
        (new_twice["fighter_id"].map(names).fillna(new_twice["fighter_id"]) + " on " + new_twice["date"]))
    if len(twice[known_night]):
        notes.append(f"{twice[known_night]['date'].nunique()} nights already in the old data have a fighter "
                     "in two fights (early tournaments, last one "
                     f"{twice[known_night]['date'].max()}); allowed.")

    # 6. Fighters sharing a name (only listed).
    in_fights = fr[fr["fighter_id"].isin(set(fi["r_id"]) | set(fi["b_id"]))]
    same = in_fights.assign(n=in_fights["fighter_name"].str.strip())
    same = same[same["n"].duplicated(keep=False)].sort_values("n")
    if len(same):
        notes.append(f"{same['n'].nunique()} names are shared by more than one fighter: "
                     + "; ".join(f"{n} ({len(g)} ids)" for n, g in same.groupby("n")))
    return {"failures": fail, "notes": notes, "shared_names": sorted(same["n"].unique())}


# ------------------------------------------------------------- out of sample
def build_processed(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """fights, fighters, features exactly as clean.py + features.py would build them."""
    events = clean.load_events(raw)
    fights = clean.build_fights(events, raw)
    fighters = clean.build_fighters(pd.concat([fights["r_id"], fights["b_id"]]), raw)
    clean.check(fights, fighters)
    # Round-trip through CSV text so dtypes match what the pipeline reads back.
    import io
    f_csv, r_csv = io.StringIO(), io.StringIO()
    fights.to_csv(f_csv, index=False)
    fighters.to_csv(r_csv, index=False)
    f_csv.seek(0)
    r_csv.seek(0)
    fights = pd.read_csv(f_csv, parse_dates=["date"])
    fighters = pd.read_csv(r_csv, parse_dates=["dob"])
    return fights, fighters, features.build_features(fights, fighters)


def out_of_sample(raw: Path, old_last: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Train on fights up to `old_last` only, score the decided UFC fights after it."""
    from src.evaluate import baseline, with_elo_variant

    fights, _, feats = build_processed(raw)
    feats = feats.merge(variant_features(fights, ["k64"])[["fight_id", "diff_elo"]], on="fight_id",
                        how="left", validate="one_to_one")
    df = feats[feats["r_win"].notna() & (feats["date"] >= train.TRAIN_FROM)]
    tr, te = df[df["date"] <= old_last], df[df["date"] > old_last]
    info = {"train_fights": len(tr), "train_last": tr["date"].max(), "test_fights": len(te),
            "undecided_new": int((feats["date"] > old_last).sum() - len(te))}
    if te.empty:
        return pd.DataFrame(), info
    y = te["r_win"].to_numpy(int)
    rows = {"Current model (Glicko)": train.scores(y, baseline(tr)(te)),
            "Old Elo model (elo_k64)": train.scores(y, with_elo_variant("k64")(tr)(te)),
            "Pick the higher Glicko rating": {"accuracy": train.pick_accuracy(te["diff_glicko"], y),
                                              "log_loss": np.nan, "brier": np.nan},
            "Coin flip": {"accuracy": 0.5, "log_loss": float(np.log(2)), "brier": 0.25}}
    table = pd.DataFrame(rows).T[["accuracy", "log_loss", "brier"]]
    table.insert(0, "fights", len(te))
    return table, info


def format_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "(no decided new fights to score)"
    out = ["| | Fights | Accuracy | Log loss | Brier |", "|---|---:|---:|---:|---:|"]
    for name, r in table.iterrows():
        f = lambda v, s: "–" if pd.isna(v) else s.format(v)  # noqa: E731
        out.append(f"| {name} | {int(r['fights']):,} | {f(r['accuracy'], '{:.1%}')} | "
                   f"{f(r['log_loss'], '{:.4f}')} | {f(r['brier'], '{:.4f}')} |")
    return "\n".join(out)


# ------------------------------------------------------------- applying it
def backup(raw: Path, processed: Path, root: Path, today: dt.date) -> Path:
    dest = root / f"backup_{today.isoformat()}"
    n = 2
    while dest.exists():
        dest = root / f"backup_{today.isoformat()}_{n}"
        n += 1
    shutil.copytree(raw, dest / "raw")
    shutil.copytree(processed, dest / "processed")
    return dest


def update_readme(readme: Path, processed: Path) -> list[str]:
    """Rewrite the README's 'data through' lines from the rebuilt data."""
    if not readme.exists():
        return [f"{readme} not found; README not updated"]
    fights = pd.read_csv(processed / "fights.csv", usecols=["date"], parse_dates=["date"])
    last, n = fights["date"].max(), len(fights)
    text = readme.read_text(encoding="utf-8")
    subs = [
        (r"The data ends on \d{1,2} [A-Z][a-z]{2} \d{4}\.", f"The data ends on {last.day} {last:%b %Y}."),
        (r"(\*\*UFC events only\*\*: )[\d,]+( fights from 1993 to )[A-Z][a-z]{2} \d{4}",
         rf"\g<1>{n:,}\g<2>{last:%b %Y}"),
    ]
    warnings = []
    for pattern, repl in subs:
        text, k = re.subn(pattern, repl, text)
        if k != 1:
            warnings.append(f"README: expected 1 match for {pattern!r}, found {k}")
    readme.write_text(text, encoding="utf-8")
    return warnings


def write_report(path: Path, s: dict) -> None:
    a, c, d = s["added"], s["checks"], s["diff"]
    lines = [f"# Data refresh {s['today']}", "",
             f"From `{s['source']}`. Old data ended {a['old_last']:%d %b %Y}.", "",
             "## Added", "",
             f"- {a['events']} events ({a['ufc_events']} UFC), {a['fights']} fights "
             f"({a['ufc_fights']} at UFC events), {a['new_fighters']} new fighters",
             f"- Dates: {a['first']:%d %b %Y} to {a['last']:%d %b %Y}" if a["fights"] else "- Dates: none",
             "", "## Known fights compared", "",
             f"- Substantive differences: {len(d['substantive'])}; trivial formatting: {len(d['trivial'])}",
             f"- Fighter details filled in where they were blank: {len(d['filled'])}",
             f"- Fighters whose career snapshot columns changed (expected): {d['snapshot_changed']}",
             "", "## Data checks", "", "- All passed", *[f"- {n}" for n in c["notes"]],
             "", "## Out of sample", "",
             f"Trained on {s['oos_info']['train_fights']:,} fights up to {s['oos_info']['train_last']:%d %b %Y}; "
             f"scored {s['oos_info']['test_fights']:,} decided new fights. "
             "Small sample: treat these numbers as rough.", "", format_table(s["oos"]), ""]
    if s.get("backup"):
        lines += ["## Applied", "", f"- Backup: `{s['backup']}`", *[f"- {w}" for w in s.get("readme_warnings", [])],
                  "- Re-run `python src/evaluate.py` and update the walk-forward headline numbers by hand.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def refresh(source: Path, *, dry_run: bool = False, raw: Path = RAW, processed: Path = PROCESSED,
            models: Path = MODELS, readme: Path = README, reports: Path = REPORTS,
            backup_root: Path = BACKUP_ROOT, today: dt.date | None = None, log=print) -> dict:
    """Run the refresh (see the module docstring). Raises RefreshStopped on any problem."""
    today = today or dt.date.today()
    source = Path(source)
    if source.resolve() == Path(raw).resolve():
        raise RefreshStopped("--from points at the current raw folder")
    old, new = read_raw(Path(raw)), read_raw(source)

    problems = check_columns(old, new)
    if problems:
        raise RefreshStopped("Columns differ from the current raw files:\n  " + "\n  ".join(problems))

    diff = compare_known(old, new)
    log(f"Known rows compared: {len(diff['substantive'])} substantive and {len(diff['trivial'])} trivial "
        f"differences; {len(diff['filled'])} blank fighter details filled in; "
        f"{diff['snapshot_changed']} fighters' career snapshot columns changed (expected).")
    for d in diff["filled"][:SHOW]:
        log(f"  filled: {d['file']} {d['key']} {d['column']}: '' -> {d['new']!r}")
    if diff["substantive"]:
        shown = "\n  ".join(f"{d['file']} {d['key']} {d['column']}: {d['old']!r} -> {d['new']!r}"
                            for d in diff["substantive"][:SHOW])
        raise RefreshStopped(f"{len(diff['substantive'])} known rows differ in the new download "
                             f"(more than formatting), stopping:\n  {shown}")

    added = new_data(old, new)
    if added["late_events"] or added["late_fights"]:
        raise RefreshStopped(f"The new download adds {len(added['late_fights'])} fights / "
                             f"{len(added['late_events'])} events dated on or before the old last date "
                             f"({added['old_last']:%Y-%m-%d}); stopping. Events: {added['late_events'][:SHOW]}")
    if added["fights"]:
        log(f"New: {added['events']} events ({added['ufc_events']} UFC), {added['fights']} fights "
            f"({added['ufc_fights']} at UFC events), {added['new_fighters']} new fighters, "
            f"{added['first']:%d %b %Y} to {added['last']:%d %b %Y}.")
    else:
        log(f"Nothing new after {added['old_last']:%d %b %Y}.")

    checks = run_checks(new, set(old["fight.csv"]["fight_id"]), today)
    for n in checks["notes"]:
        log(f"Note: {n}")
    if checks["failures"]:
        raise RefreshStopped("Data checks FAILED:\n  " + "\n  ".join(checks["failures"]))
    log("Data checks passed.")

    table, info = out_of_sample(source, added["old_last"])
    log(f"\nOut of sample: trained on {info['train_fights']:,} fights up to {info['train_last']:%d %b %Y}, "
        f"scored {info['test_fights']:,} decided new fights (small sample):")
    log(format_table(table))

    summary = {"today": today.isoformat(), "source": str(source), "diff": diff, "added": added,
               "checks": checks, "oos": table, "oos_info": info, "dry_run": dry_run}
    if dry_run:
        log("\nDry run: nothing was changed.")
        return summary
    if not added["fights"]:
        log("\nNothing to add; nothing was changed.")
        return summary

    dest = backup(Path(raw), Path(processed), Path(backup_root), today)
    log(f"\nBacked up data/raw and data/processed to {dest}")
    for f in RAW_FILES:
        shutil.copy2(source / f, Path(raw) / f)
    clean.main(Path(raw), Path(processed))
    features.main(Path(processed))
    train.main(Path(processed), Path(models))
    summary["backup"] = str(dest)
    summary["readme_warnings"] = update_readme(Path(readme), Path(processed))
    for w in summary["readme_warnings"]:
        log(f"Warning: {w}")
    Path(reports).mkdir(parents=True, exist_ok=True)
    write_report(Path(reports) / f"refresh_{today.isoformat()}.md", summary)
    log(f"Rebuilt, retrained, README updated; report in {Path(reports) / f'refresh_{today.isoformat()}.md'}")
    log("Next: python src/evaluate.py, then update the walk-forward headline numbers by hand.")
    return summary


def truncated_copy(src: Path, dest: Path, last_date: str) -> None:
    """A copy of raw data as it would have looked with nothing after `last_date`
    (for replay tests): later events, their fights, rounds, bonuses and master rows,
    and fighters who only appear in later fights, are left out."""
    dest.mkdir(parents=True, exist_ok=True)
    d = read_raw(src)
    ev = d["event.csv"][d["event.csv"]["date"] <= last_date]
    fi = d["fight.csv"][d["fight.csv"]["event_id"].isin(ev["event_id"])]
    keep = set(fi["fight_id"])
    later = d["fight.csv"][~d["fight.csv"]["fight_id"].isin(keep)]
    only_later = (set(later["r_id"]) | set(later["b_id"])) - set(fi["r_id"]) - set(fi["b_id"])
    out = {"event.csv": ev, "fight.csv": fi,
           "round.csv": d["round.csv"][d["round.csv"]["fight_id"].isin(keep)],
           "fighter.csv": d["fighter.csv"][~d["fighter.csv"]["fighter_id"].isin(only_later)],
           "fighter_bonus.csv": d["fighter_bonus.csv"][d["fighter_bonus.csv"]["fight_id"].isin(keep)],
           "master.csv": d["master.csv"][d["master.csv"]["fight_id"].isin(keep)],
           "scrape_error.csv": d["scrape_error.csv"]}
    for f, df in out.items():
        df.to_csv(dest / f, index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="source", required=True, type=Path,
                    help="folder with the new Kaggle CSVs (same 7 files as data/raw)")
    ap.add_argument("--dry-run", action="store_true", help="report what would be added; change nothing")
    args = ap.parse_args(argv)
    try:
        refresh(args.source, dry_run=args.dry_run)
    except RefreshStopped as e:
        print(f"\nREFRESH STOPPED - nothing was changed.\n{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Data sanity report (read only: never changes or deletes any data).

    python src/data_checks.py [--raw data/raw] [--adapted C:\\path\\to\\greco-adapted-...]

Reads Kaggle-format raw files (data/raw, and optionally an adapted Greco folder in
the same format) and reports, with counts and up to 10 examples each:
  * duplicate fights (a fight id listed twice; the same two fighters twice at one event),
  * fights with the same fighter on both sides,
  * impossible values (heights, reaches, ages at fight time, rounds past the
    scheduled number, round numbers outside 1-5),
  * fights dated in the future,
  * fighters whose names look like one person spelled several ways
    (same name after removing case/accents/punctuation, or nearly the same name),
  * fights whose winner is not one of the two fighters (or a draw / no contest with a winner).
For every flagged fight it also says whether the model uses it (data/processed,
UFC events) and whether it is in the walk-forward test years. Writes reports/data_checks.md.
"""

import argparse
import datetime as dt
import difflib
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "data_checks.md"
EXAMPLES = 10
HEIGHT_IN = (58, 90)     # 4'10" to 7'6"
REACH_IN = (55, 90)
AGE_YEARS = (16, 60)     # 17-year-olds have fought (Raul Rosas Jr., DWCS 2022): unusual, not impossible
NEAR_NAME = 0.92         # similarity for "nearly the same name"


def read(folder: Path) -> dict[str, pd.DataFrame]:
    return {f: pd.read_csv(Path(folder) / f"{f}.csv", dtype=str, keep_default_na=False)
            for f in ("event", "fight", "fighter")}


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def inches(height: str) -> float | None:
    m = re.match(r"^\s*(\d+)'\s*(\d+)?", str(height))
    return int(m.group(1)) * 12 + int(m.group(2) or 0) if m else None


def number(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def scheduled_rounds(time_format: str) -> int | None:
    """Most rounds the format allows: '3 Rnd (5-5-5)' -> 3; '3 Rnd + OT (5-5-5-5)' -> 4;
    '1 Rnd + 2OT (15-3-3)' -> 3; 'Unlimited Rnd (10)', 'No Time Limit' or unknown -> None."""
    tf = str(time_format)
    m = re.match(r"^\s*(\d+)\s*Rnd", tf)
    if not m:
        return None
    ot = re.search(r"\+\s*(\d*)\s*OT", tf)
    return int(m.group(1)) + ((int(ot.group(1)) if ot.group(1) else 1) if ot else 0)


def unlimited(time_format: str) -> bool:
    return bool(re.search(r"Unlimited|No Time Limit", str(time_format), flags=re.I))


# ---------------------------------------------------------------- the checks
def fights_with_dates(d: dict) -> pd.DataFrame:
    ev = d["event"][["event_id", "event_name", "date"]]
    return d["fight"].merge(ev, on="event_id", how="left")


def name_of(d: dict) -> dict:
    return dict(zip(d["fighter"]["fighter_id"], d["fighter"]["fighter_name"]))


def bout(row, names) -> str:
    return f"{row.get('date', '')} {row.get('event_name', '')}: {names.get(row['r_id'], row['r_id'])} vs {names.get(row['b_id'], row['b_id'])}"


def duplicate_fights(d: dict) -> pd.DataFrame:
    f = fights_with_dates(d)
    names = name_of(d)
    out = []
    for fid, g in f[f["fight_id"].duplicated(keep=False)].groupby("fight_id"):
        out.append({"fight_id": fid, "kind": f"fight id listed {len(g)} times", "example": bout(g.iloc[0], names)})
    pair = f.assign(a=f[["r_id", "b_id"]].min(axis=1), b=f[["r_id", "b_id"]].max(axis=1))
    for (_, _, _), g in pair[pair.duplicated(["event_id", "a", "b"], keep=False)].groupby(["event_id", "a", "b"]):
        for fid in g["fight_id"]:
            out.append({"fight_id": fid, "kind": f"same two fighters {len(g)} times at one event",
                        "example": bout(g.iloc[0], names)})
    return pd.DataFrame(out, columns=["fight_id", "kind", "example"])


def same_fighter_both_sides(d: dict) -> pd.DataFrame:
    f = fights_with_dates(d)
    names = name_of(d)
    bad = f[(f["r_id"] == f["b_id"]) & (f["r_id"] != "")]
    return pd.DataFrame({"fight_id": bad["fight_id"], "kind": "same fighter id on both sides",
                         "example": [bout(r, names) for _, r in bad.iterrows()]},
                        columns=["fight_id", "kind", "example"])


def impossible_values(d: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fighter problems, fight problems)."""
    fr = d["fighter"]
    rows = []
    for _, r in fr.iterrows():
        h, reach = inches(r["height"]), number(r["reach_inches"])
        if r["height"].strip() and (h is None or not HEIGHT_IN[0] <= h <= HEIGHT_IN[1]):
            rows.append({"fighter_id": r["fighter_id"], "kind": "height", "value": r["height"],
                         "example": f"{r['fighter_name']}: height {r['height']!r}"})
        if r["reach_inches"].strip() and (reach is None or not REACH_IN[0] <= reach <= REACH_IN[1]):
            rows.append({"fighter_id": r["fighter_id"], "kind": "reach", "value": r["reach_inches"],
                         "example": f"{r['fighter_name']}: reach {r['reach_inches']!r}"})
    fighters = pd.DataFrame(rows, columns=["fighter_id", "kind", "value", "example"])

    f = fights_with_dates(d)
    names = name_of(d)
    dob = {k: pd.to_datetime(v, errors="coerce") for k, v in zip(fr["fighter_id"], fr["dob"])}
    out = []
    for _, r in f.iterrows():
        when = pd.to_datetime(r["date"], errors="coerce")
        rnd = number(r["round"])
        sched = scheduled_rounds(r["time_format"])
        # A round number must be at least 1; above 5 only when the format sets no limit.
        if r["round"].strip() and (rnd is None or rnd < 1 or
                                   (rnd > 5 and sched is None and not unlimited(r["time_format"]))):
            out.append({"fight_id": r["fight_id"], "kind": f"round {r['round']} (impossible)",
                        "example": bout(r, names) + f" (ended round {r['round']}, {r['time_format']})"})
        if rnd is not None and sched is not None and rnd > sched:
            out.append({"fight_id": r["fight_id"], "kind": f"ended in round {r['round']} of {sched} scheduled",
                        "example": bout(r, names) + f" ({r['time_format']})"})
        for side in ("r_id", "b_id"):
            born = dob.get(r[side])
            if pd.notna(when) and born is not None and pd.notna(born):
                age = (when - born).days / 365.25
                if not AGE_YEARS[0] <= age <= AGE_YEARS[1]:
                    out.append({"fight_id": r["fight_id"], "kind": "age at fight time",
                                "example": bout(r, names) + f" ({names.get(r[side])} aged {age:.1f})"})
    return fighters, pd.DataFrame(out, columns=["fight_id", "kind", "example"])


def future_fights(d: dict, today: dt.date) -> pd.DataFrame:
    f = fights_with_dates(d)
    names = name_of(d)
    when = pd.to_datetime(f["date"], errors="coerce")
    bad = f[when > pd.Timestamp(today)]
    return pd.DataFrame({"fight_id": bad["fight_id"], "kind": "dated after today",
                         "example": [bout(r, names) for _, r in bad.iterrows()]},
                        columns=["fight_id", "kind", "example"])


def winner_problems(d: dict) -> pd.DataFrame:
    f = fights_with_dates(d)
    names = name_of(d)
    win = f["result_status"].eq("win")
    not_in = win & ~((f["winner_id"] == f["r_id"]) | (f["winner_id"] == f["b_id"]))
    stray = ~win & f["winner_id"].ne("")
    out = []
    for mask, kind in ((not_in, "result is a win but the winner is neither fighter"),
                       (stray, "draw / no contest with a winner recorded")):
        for _, r in f[mask].iterrows():
            out.append({"fight_id": r["fight_id"], "kind": kind,
                        "example": bout(r, names) + f" (result {r['result_status']}, winner {r['winner_id'] or '-'})"})
    return pd.DataFrame(out, columns=["fight_id", "kind", "example"])


def name_variants(d: dict) -> pd.DataFrame:
    """Pairs of fighter ids whose names look like one person: the same name after
    removing case, accents and punctuation, or nearly the same name sharing a first or
    last name. Same date of birth makes it likely; different dates make it unlikely."""
    fr = d["fighter"].assign(n=lambda x: x["fighter_name"].map(norm_name))
    fr = fr[fr["n"] != ""]
    used = set(d["fight"]["r_id"]) | set(d["fight"]["b_id"])
    fr = fr[fr["fighter_id"].isin(used)]
    rows, seen = [], set()

    def add(a, b, how, ratio):
        key = tuple(sorted((a["fighter_id"], b["fighter_id"])))
        if key in seen:
            return
        seen.add(key)
        same_dob = ("unknown" if not a["dob"] or not b["dob"] else "same" if a["dob"] == b["dob"] else "different")
        rows.append({"ids": " / ".join(key), "names": f"{a['fighter_name']} / {b['fighter_name']}",
                     "how": how, "similarity": round(ratio, 3), "date of birth": same_dob})

    for _, g in fr.groupby("n"):
        recs = g.to_dict("records")
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                add(recs[i], recs[j], "same name", 1.0)
    tokens = {}
    for r in fr.to_dict("records"):
        parts = r["n"].split()
        for t in {parts[0], parts[-1]}:
            if len(t) > 2:
                tokens.setdefault(t, []).append(r)
    for recs in tokens.values():
        if len(recs) > 400:            # very common names: too many pairs to be useful
            continue
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a, b = recs[i], recs[j]
                if a["n"] == b["n"]:
                    continue
                ratio = difflib.SequenceMatcher(None, a["n"], b["n"]).ratio()
                if ratio >= NEAR_NAME:
                    add(a, b, "nearly the same name", ratio)
    out = pd.DataFrame(rows, columns=["ids", "names", "how", "similarity", "date of birth"])
    order = {"same": 0, "unknown": 1, "different": 2}
    return out.sort_values(["date of birth", "similarity"], key=lambda s: s.map(order) if s.name == "date of birth" else -s,
                           kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------- report
def run_checks(d: dict, today: dt.date) -> dict[str, pd.DataFrame]:
    fighter_vals, fight_vals = impossible_values(d)
    return {"Duplicate fights": duplicate_fights(d),
            "Same fighter on both sides": same_fighter_both_sides(d),
            "Impossible fight values (rounds, ages)": fight_vals,
            "Impossible fighter values (height, reach)": fighter_vals,
            "Fights dated in the future": future_fights(d, today),
            "Winner is not one of the two fighters": winner_problems(d),
            "Names that may be one person spelled several ways": name_variants(d)}


def model_use(fight_ids, processed: Path = PROCESSED) -> dict:
    """How many of these fights the model uses (data/processed) and how many are walk-forward test fights."""
    p = processed / "fights.csv"
    if not p.exists():
        return {"in_model": None, "in_test_years": None}
    f = pd.read_csv(p, usecols=["fight_id", "date"], parse_dates=["date"])
    f = f[f["fight_id"].isin(set(fight_ids))]
    return {"in_model": len(f), "in_test_years": int((f["date"] >= "2022-01-01").sum())}


def section(title: str, df: pd.DataFrame, processed: Path) -> list[str]:
    lines = [f"### {title}", ""]
    if df.empty:
        return lines + ["None found.", ""]
    if "fight_id" in df.columns:
        ids = df["fight_id"].unique()
        use = model_use(ids, processed)
        lines.append(f"**{len(ids):,} fight(s)** ({len(df):,} finding(s)). Used by the model: "
                     f"{use['in_model']}; in the walk-forward test years (2022 on): {use['in_test_years']}.")
        kinds = df["kind"].value_counts()
        lines += ["", *[f"- {k}: {v:,}" for k, v in kinds.items()]]
        ex = df.drop_duplicates("fight_id").head(EXAMPLES)
        lines += ["", "Examples:", "", *[f"- `{r.fight_id}` {r.example} ({r.kind})" for r in ex.itertuples()]]
    elif "fighter_id" in df.columns:
        lines.append(f"**{df['fighter_id'].nunique():,} fighter(s)** ({len(df):,} finding(s)).")
        lines += ["", *[f"- {k}: {v:,}" for k, v in df["kind"].value_counts().items()]]
        lines += ["", "Examples:", "", *[f"- `{r.fighter_id}` {r.example}" for r in df.head(EXAMPLES).itertuples()]]
    else:
        counts = df["date of birth"].value_counts()
        lines.append(f"**{len(df):,} pair(s)** to review by hand; date of birth "
                     + ", ".join(f"{k}: {v}" for k, v in counts.items())
                     + ". Same date of birth = likely one person; different = likely two people.")
        lines += ["", "| Names | How | Similarity | Date of birth | Ids |", "|---|---|---:|---|---|",
                  *[f"| {r.names} | {r.how} | {r.similarity:.3f} | {r[5]} | `{r.ids}` |"
                    for r in df.head(EXAMPLES).itertuples()]]
    return lines + [""]


def report(sources: dict[str, dict[str, pd.DataFrame]], today: dt.date, processed: Path = PROCESSED) -> str:
    lines = ["# Data sanity checks (read only)", "",
             f"Date: {today.isoformat()}. Code: `src/data_checks.py`. Nothing was changed or deleted: "
             "this only reports. Up to 10 examples per issue.", "",
             f"Bounds: height {HEIGHT_IN[0]}-{HEIGHT_IN[1]} in, reach {REACH_IN[0]}-{REACH_IN[1]} in, "
             f"age at fight time {AGE_YEARS[0]}-{AGE_YEARS[1]}, round at least 1 and not past the "
             "rounds the format allows (overtime rounds included; no upper limit for unlimited-round "
             f"formats); \"nearly the same name\" = similarity at least {NEAR_NAME} and a shared first or "
             "last name. \"Used by the model\" = the fight is in data/processed (UFC events).", ""]
    for name, results in sources.items():
        lines += [f"## {name}", ""]
        ids = set().union(*[set(df["fight_id"]) for df in results.values() if "fight_id" in df.columns])
        use = model_use(ids, processed)
        lines += [f"**Summary:** {len(ids):,} flagged fight(s); {use['in_model']} used by the model; "
                  f"{use['in_test_years']} in the walk-forward test years."]
        if use["in_test_years"] == 0:
            lines += ["No flagged fight is a walk-forward test fight, so these findings cannot change the "
                      "headline test fights. (Fights the model uses before 2022 can only affect training "
                      "and fighters' history.)"]
        lines += [""]
        for title, df in results.items():
            lines += section(title, df, processed)
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--adapted", type=Path, help="an adapted Greco folder (Kaggle format), optional")
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args(argv)
    today = dt.date.today()
    sources = {f"Raw data ({args.raw})": run_checks(read(args.raw), today)}
    if args.adapted:
        sources[f"Adapted data ({args.adapted})"] = run_checks(read(args.adapted), today)
    args.out.write_text(report(sources, today), encoding="utf-8")
    for name, res in sources.items():
        print(name)
        for title, df in res.items():
            print(f"  {title}: {len(df)}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

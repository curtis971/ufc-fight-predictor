"""Card pipeline: a pasted fight card to a finished report, in one command.

    python src\\run_card.py --card card.txt --event "UFC 330" --fight-date 2026-12-20
        [--as-of 2026-12-19] [--fetch-records] [--save-to-journal] [--out reports\\card_runs\\]

It runs the same steps as the app's Fight card tab, with the same code: read the card
(one "Fighter A vs Fighter B" per line; --card - reads it from the keyboard or a pipe),
match the names, predict every fight it can, and write the reports. It automates
parsing, checking, predicting and reporting; it makes no decisions of its own.

- Names are matched exactly (case and accents ignored) or not at all. A name that is
  ambiguous or unknown is never guessed: the fight is skipped and listed under
  "Needs a human" with the app's did-you-mean suggestions. A shared name can be settled
  on the card: "Bruno Silva [Flyweight]" (latest UFC weight class) or
  "Bruno Silva [id:294aa73d]"; the report shows what to type for each fighter.
- A fighter making a UFC debut, or with no UFC fight before the "Stats as of" date,
  gets "no prediction".
- "Stats as of" defaults to the day before the fight date.
- No network access unless --fetch-records is given. Then the pre-UFC records of
  fighters with 2 or fewer UFC fights are fetched by src/fetch_card_records.py, with all
  its limits (key only from UFCAL_API_KEY, requests 7.5 s apart, at most 40, stop on
  401/403/429/5xx, nothing fetched if fewer than 50 requests are left this month).
  Without it the before-the-UFC panels come from the local cache only.
- Nothing goes into the journal unless --save-to-journal is given, the terminal is
  interactive, and you type YES after seeing exactly what will be saved.

Writes to --out (default reports/card_runs/, git-ignored): <event>_<date>.md (the
report), <event>_<date>.html (the app's event report) and <event>_<date>_log.json
(arguments, dates, counts, what was skipped and why, requests made; never the key).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import io
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import card_outlook, card_why, event_report, freshness, journal, uncertainty  # noqa: E402
from src import fight_card as fc  # noqa: E402
from src import pro_records as pr  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "card_runs"
NEEDS_HUMAN, NO_PREDICTION = "needs a human", "no prediction"
NOTE_COLUMNS = ["Fight #", "Notes"]


# ---------------------------------------------------------------- what the run reads
@dataclass
class Context:
    """Everything a run reads. load() gives the app's own files and functions; the
    tests pass small hand-made tables and stand-ins for `roster` and `predict`."""
    fights: pd.DataFrame
    fighters: pd.DataFrame
    index: fc.NameIndex
    track: dict                                   # event_report.load_track_record()
    bundle: dict | None = None
    method_bundle: dict | None = None
    band_model: dict | None = None
    pro_dir: Path = pr.RAW_DIR
    roster: Callable | None = None                # as_of -> people (roster() indexed by fighter_id)
    predict: Callable | None = None               # (people, a_id, b_id, as_of, number) -> row
    make_client: Callable = field(default=pr.Client)

    def __post_init__(self):
        if self.roster is None:
            self.roster = self._app_roster
        if self.predict is None:
            self.predict = self._app_predict

    # The app's calls, unchanged: app.py roster() and the Fight card tab's predict_fight().
    def _app_roster(self, as_of) -> pd.DataFrame:
        from src import profiles
        ratings = profiles.ratings_before(self.fights, as_of)
        return fc.roster(self.fights, self.fighters, as_of, ratings=ratings).reset_index().set_index("fighter_id")

    def _app_predict(self, people, a_id, b_id, as_of, number) -> dict:
        return fc.predict_fight(self.bundle, people, self.fights, a_id, b_id, as_of, number=number,
                                method_bundle=self.method_bundle, band_model=self.band_model)


def load(root: Path = ROOT) -> Context:
    """The app's data, models and reports (same files, same environment variables)."""
    from src import method
    from src.features import load_processed
    from src.predict import load_model

    root = Path(os.environ.get("UFC_DATA_ROOT") or root)
    fights, fighters = load_processed(root / "data" / "processed")
    bundle = load_model(root / "models" / "model.joblib")
    method_path = root / "models" / method.MODEL_PATH.name
    reports = root / "reports"
    return Context(
        fights=fights, fighters=fighters,
        index=fc.NameIndex(fighters, no_ufc_fights=fc.raw_fighter_names(root / "data" / "raw" / "fighter.csv"),
                           fights=fights),
        track=event_report.load_track_record(reports / "walk_forward.json", reports / "walk_forward_predictions.csv"),
        bundle=bundle,
        method_bundle=method.load_method_model(method_path) if method_path.exists() else None,
        band_model=uncertainty.load_bands(bundle, root / "models" / uncertainty.OUT.name),
        pro_dir=Path(os.environ.get("UFC_PRO_HISTORY_DIR") or root / "data" / "pro_history_raw"))


# ---------------------------------------------------------------- checking the card
def describe(fid: str, index: fc.NameIndex, people: pd.DataFrame, as_of) -> str:
    """A fighter as the app's pick box shows them: the roster label (name and record,
    with the year last fought or an id when names clash), or "no UFC history"."""
    if fid in people.index and "label" in people.columns:
        return str(people.at[fid, "label"])
    when = pd.Timestamp(as_of)
    return f"{index.names[fid]}  ·  no UFC history before {when.day} {when:%b %Y}"


def check(lines: list[fc.Line], index: fc.NameIndex, people: pd.DataFrame, as_of) -> dict:
    """Split the card with the app's resolve_card(), with no picks: nothing is guessed.
    Returns ready fights, "needs a human" lines (with the app's did-you-mean
    suggestions and, for a shared name or a qualifier that doesn't fit, the exact text
    to type for each fighter of that name) and "no prediction" lines."""
    ready, problems = fc.resolve_card(lines, index, people, picks={})
    suggest = {}
    for line, side, query, m in fc.unresolved_names(lines, index):
        entry = {"name": query, "why": m.reason,
                 "did_you_mean": [describe(f, index, people, as_of) for f in m.suggestions[:3]]}
        if fc.type_one_of(index, m):           # a shared name, or a qualifier that doesn't fit
            entry["type_one_of"] = [index.hint_parts(f) for f in m.candidates]
        suggest.setdefault(line.number, []).append(entry)
    human, none = [], []
    for p in problems:
        status = p["Status"]
        entry = {"line": p["Line"], "matchup": p["Matchup"], "why": status}
        if status.startswith((fc.UFC_DEBUT, fc.NO_HISTORY)):
            none.append(entry)
        else:                       # unreadable line, unknown/ambiguous name, same fighter twice
            human.append({**entry, "names": suggest.get(p["Line"], [])})
    return {"ready": ready, "needs_human": human, "no_prediction": none}


def fighter_notes(f: pd.Series, as_of) -> list[str]:
    """Per-fighter notes for the Markdown report (the model's own flags are in Flags)."""
    out = []
    for col, what in (("height", "height"), ("reach", "reach")):
        if col in f.index and pd.isna(f[col]):
            out.append(f"{what} unknown")
    if freshness.long_layoff(f.get("last_fight"), as_of):
        out.append(freshness.LAYOFF_NOTE)
    return out


def notes_for(people: pd.DataFrame, ready, as_of) -> dict[int, str]:
    notes = {}
    for n, a_id, b_id in ready:
        parts = [f"{people.at[fid, 'name']}: {', '.join(t)}" for fid in (a_id, b_id)
                 if (t := fighter_notes(people.loc[fid], as_of))]
        notes[n] = "; ".join(parts)
    return notes


# ---------------------------------------------------------------- summary numbers
def tier_expectation(table: pd.DataFrame, tiers: pd.DataFrame | None) -> float | None:
    """Expected correct picks if each pick is right as often as its tier's favourite
    was in walk-forward testing (reports/walk_forward_predictions.csv)."""
    if tiers is None or table.empty:
        return None
    acc = tiers.set_index("tier")["accuracy"]
    return float(sum(acc[t] for t in table["Confidence"]))


def least_sure(table: pd.DataFrame, n_min: int = 1) -> pd.DataFrame:
    """The coin-flip fights, closest to 50% first; if there are none, the closest one."""
    if table.empty:
        return table
    t = table.assign(_fav=card_outlook.favourite_chances(table["A win chance"])).sort_values(
        ["_fav", "Fight #"], kind="mergesort")
    flips = t[t["Confidence"] == "coin flip"]
    return (flips if len(flips) >= n_min else t.head(n_min)).drop(columns="_fav")


# ---------------------------------------------------------------- fetching (opt-in)
def _log_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fetch_records(names: list[str], ctx: Context) -> dict:
    """src/fetch_card_records.py for these names, unchanged (its rules apply). Returns
    its exit code, what it printed and the requests it logged."""
    from src import fetch_card_records

    client = ctx.make_client()
    before = len(_log_rows(client.log_path))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = fetch_card_records.main(["--", *names], client=client, raw_dir=ctx.pro_dir,
                                       data=(ctx.fights, ctx.fighters))
    requests = [{"name": r["name"], "request": r["note"] or r["slug"], "status": r["status"], "time": r["time"]}
                for r in _log_rows(client.log_path)[before:] if r["status"].lstrip("-").isdigit()]
    return {"exit_code": code, "output": out.getvalue().splitlines(), "requests": requests}


# ---------------------------------------------------------------- one run
def file_stem(event: str, fight_date: dt.date) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", fc.normalize_name(event)).strip("-") or "fight-card"
    return f"{slug}_{fight_date:%Y-%m-%d}"


def run(card_text: str, event: str, fight_date: dt.date, ctx: Context, as_of: dt.date | None = None,
        fetch: bool = False, today: dt.date | None = None) -> dict:
    """Everything except writing files and the journal: the results of one card."""
    as_of = as_of or fight_date - dt.timedelta(days=1)
    today = today or dt.date.today()
    lines = fc.parse_card(card_text)
    people = ctx.roster(as_of)
    checked = check(lines, ctx.index, people, as_of)
    panels_for = pr.card_fighters(lines, ctx.index, {}, ctx.fights, as_of)
    fetched = fetch_records([f["name"] for f in panels_for], ctx) if fetch and panels_for else None
    panels = [p for f in panels_for if (p := pr.panel(f, as_of, ctx.pro_dir))]
    rows = [ctx.predict(people, a, b, as_of, n) for n, a, b in checked["ready"]]   # a date, as in the app
    table = fc.card_table(rows, keep_card_order=True)
    notes = notes_for(people, checked["ready"], as_of)
    data_end = ctx.fights["date"].max()
    return {"event": event, "fight_date": fight_date, "as_of": as_of, "today": today, "lines": lines,
            "rows": rows, "table": table, "notes": notes, "panels": panels, "fetched": fetched,
            "data_end": data_end, "freshness": freshness.freshness_text(data_end, today),
            "stale": freshness.is_stale(data_end, today), **checked,
            "outlook": card_outlook.sentence(card_outlook.favourite_chances(table["A win chance"])),
            "tier_expected": tier_expectation(table, ctx.track.get("tiers")),
            "least_sure": least_sure(table)}


def _pct(p: float) -> str:
    return f"{round(p * 100):.0f}%"


def counts(r: dict) -> dict:
    return {"lines": len(r["lines"]), "predicted": len(r["table"]),
            "no_prediction": len(r["no_prediction"]), "needs_a_human": len(r["needs_human"])}


def summary_lines(r: dict) -> list[str]:
    c = counts(r)
    out = [f"{c['lines']} fight{'s' if c['lines'] != 1 else ''} on the card: {c['predicted']} predicted, "
           f"{c['no_prediction']} with no prediction, {c['needs_a_human']} need{'s' if c['needs_a_human'] == 1 else ''} "
           f"a human."]
    if r["outlook"]:
        out.append(r["outlook"] + " That uses the model's own win chances, as in the app.")
    if r["tier_expected"] is not None:
        out.append(f"From the walk-forward tiers (how often each tier's favourite won in testing): about "
                   f"{r['tier_expected']:.1f} of the {c['predicted']} picks right.")
    return out


def markdown(r: dict, track: dict) -> str:
    """The Markdown report."""
    t, e = r["table"], r["event"]
    d, a = r["fight_date"], r["as_of"]
    md = [f"# {e}", "",
          f"Fight date {d.day} {d:%b %Y} · Stats as of {a.day} {a:%b %Y} · {r['freshness']}",
          "", f"*Made by the card pipeline (src/run_card.py) on {r['today']:%d %b %Y}. It automates parsing, "
          "checking, predicting and reporting with the app's own code; names it can't match exactly are "
          "left for a human.*", ""]
    if r["stale"]:
        md += [f"> {freshness.STALE_NOTE}", ""]
    md += ["## Summary", "", *[f"- {s}" for s in summary_lines(r)]]
    ls = r["least_sure"]
    if len(ls):
        md.append("- Least sure: " + "; ".join(
            f"{x['Fight #']}. {x['Fighter A']} vs {x['Fighter B']} ({_pct(x['A win chance'])} / "
            f"{_pct(x['B win chance'])})" for _, x in ls.iterrows()))
    md.append("")
    if len(t):
        md += ["## Predictions", "",
               "| # | Fight | A / B | Likely range (A / B) | Pick | Tier | Flags | Notes |",
               "|---:|---|---|---|---|---|---|---|"]
        for _, x in t.iterrows():
            cells = [str(x["Fight #"]), f"{x['Fighter A']} vs {x['Fighter B']}",
                     f"{_pct(x['A win chance'])} / {_pct(x['B win chance'])}", x["Range (A / B)"] or "–",
                     x["Pick"], x["Confidence"], x["Flags"] or "–", r["notes"].get(x["Fight #"]) or "–"]
            md.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
        md += ["", card_outlook.CAVEAT,
               "", "Tier: coin flip under 55%, lean 55–65%, strong over 65%. " + uncertainty.LABEL, ""]
        if all("_pushes_a" in row for row in r["rows"]):
            md += ["## Why the model picks who it picks", "", card_why.markdown(r["rows"]), ""]
    if r["no_prediction"]:
        md += ["## No prediction", ""] + [f"- Line {x['line']}: {x['matchup']} ({x['why']})"
                                          for x in r["no_prediction"]] + [""]
    if r["needs_human"]:
        md += ["## Needs a human", "", "These fights were skipped: a name wasn't matched exactly, and the "
               "pipeline never guesses. Fix the name on the card (or pick the fighter in the app) and run "
               "it again. When fighters share a name, write the one you mean as shown, with the bracket.", ""]
        for x in r["needs_human"]:
            md.append(f"- Line {x['line']}: {x['matchup']} ({x['why']})")
            for nm in x["names"]:
                dym = ("did you mean: " + "; ".join(nm["did_you_mean"]) + "?") if nm["did_you_mean"] \
                    else "no close match found"
                md.append(f"  - \"{nm['name']}\": {nm['why']}; {dym}")
                if nm.get("type_one_of"):
                    md.append("    - To name one of them, type:" if len(nm["type_one_of"]) > 1 else "    - Type it as:")
                    md += [f"      - `{typed}`" + (f" ({about})" if about else "") for typed, about in nm["type_one_of"]]
        md.append("")
    if r["panels"]:
        md += ["## Before the UFC", "", f"Pro MMA records from before each fighter's UFC debut, for fighters "
               f"with {pr.MAX_UFC_FIGHTS} or fewer UFC fights. {pr.PANEL_LABEL}", ""]
        for p in r["panels"]:
            md += [f"### {p['title']}", "", f"*{pr.PANEL_LABEL}*", "", "  ·  ".join(p["facts"]), ""]
            if p["rows"]:
                cols = list(p["rows"][0])
                md += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                md += ["| " + " | ".join(str(row[c]).replace("|", "/") for c in cols) + " |" for row in p["rows"]]
                md.append("")
    md += ["## What the tiers mean", "", event_report.tier_sentence(track.get("tiers")) +
           event_report.plain_reading(track.get("tiers")), "", f"**Please read:** {event_report.HONEST_NOTE}", ""]
    return "\n".join(md)


def run_log(r: dict, args: dict, files: dict, journal_result: dict | None) -> str:
    """The run's log as JSON text. The API key is never in it: it is never added, and
    any copy of it is replaced before the text is returned."""
    log = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "arguments": args,
           "fight_date": str(r["fight_date"]), "as_of": str(r["as_of"]),
           "data_end": f"{pd.Timestamp(r['data_end']):%Y-%m-%d}", "counts": counts(r),
           "skipped": [{"line": x["line"], "matchup": x["matchup"], "why": x["why"]}
                       for x in sorted(r["needs_human"] + r["no_prediction"], key=lambda x: x["line"])],
           "network": "used (--fetch-records)" if r["fetched"] is not None else "not used",
           "fetch": r["fetched"] or {"requests": []}, "journal": journal_result or {"asked": False},
           "files": files}
    text = json.dumps(log, indent=2, default=str)
    key = os.environ.get(pr.KEY_ENV, "")
    return text.replace(key, "[removed]") if key else text


# ---------------------------------------------------------------- the journal (opt-in)
def save_to_journal(table: pd.DataFrame, fight_date: dt.date, stdin=None, ask=input, say=print) -> dict:
    """Show exactly what would be saved, then save only if the user types YES at an
    interactive prompt. Only predicted fights are ever in `table`."""
    stdin = stdin or sys.stdin
    if not (hasattr(stdin, "isatty") and stdin.isatty()):
        say("Not saved to the journal: --save-to-journal needs an interactive terminal to type YES.")
        return {"asked": False, "saved": 0, "refused": "stdin is not interactive"}
    if table.empty:
        say("Nothing to save to the journal: no fight was predicted.")
        return {"asked": False, "saved": 0}
    if journal.is_test_journal():
        say(f"{journal.TEST_BANNER}: {journal.journal_path()}")
    preds = list(zip(table["Fighter A"], table["Fighter B"], table["A win chance"]))
    dup = journal.already_saved(preds, fight_date)
    say(f"Journal: {journal.journal_path()}")
    for (_, x), d in zip(table.iterrows(), dup):
        p_pick = max(x["A win chance"], x["B win chance"])
        what = f"{x['Fighter A']} vs {x['Fighter B']}: pick {x['Pick']} {p_pick:.0%}, fight date {fight_date:%Y-%m-%d}"
        say(("  already saved, skipped: " if d else "  will save: ") + what)
    n_new = dup.count(False)
    if n_new == 0:
        say("Nothing new to save.")
        return {"asked": False, "saved": 0, "skipped_duplicates": len(dup)}
    try:
        answer = ask(f"Type YES to save these {n_new} prediction{'s' if n_new != 1 else ''}: ")
    except EOFError:
        answer = ""
    if answer.strip() != "YES":
        say("Not saved.")
        return {"asked": True, "saved": 0, "answer": "not YES"}
    saved, skipped = journal.save_card(preds, fight_date)
    say(f"Saved {len(saved)}; skipped {len(skipped)} already in the journal.")
    return {"asked": True, "saved": len(saved), "skipped_duplicates": len(skipped)}


# ---------------------------------------------------------------- command line
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", required=True, help='file with one "A vs B" per line, or - to read stdin')
    ap.add_argument("--event", required=True, help='event name, e.g. "UFC 330" (used in the file names)')
    ap.add_argument("--fight-date", required=True, type=dt.date.fromisoformat, help="YYYY-MM-DD")
    ap.add_argument("--as-of", type=dt.date.fromisoformat, help="YYYY-MM-DD (default: the day before)")
    ap.add_argument("--fetch-records", action="store_true", help="fetch missing pre-UFC records (network)")
    ap.add_argument("--save-to-journal", action="store_true", help="offer to save the predictions (asks YES)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the reports and the log")
    args = ap.parse_args(argv)
    if args.as_of and args.as_of > args.fight_date:
        ap.error("--as-of can't be after --fight-date")
    return args


def main(argv=None, ctx: Context | None = None, stdin=None, ask=input, say=print) -> int:
    args = parse_args(argv)
    stdin = stdin or sys.stdin
    card = stdin.read() if args.card == "-" else Path(args.card).read_text(encoding="utf-8-sig")
    if not fc.parse_card(card):
        say("The card is empty: nothing to do.")
        return 1
    ctx = ctx or load()
    r = run(card, args.event, args.fight_date, ctx, as_of=args.as_of, fetch=args.fetch_records)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = file_stem(args.event, args.fight_date)
    files = {"markdown": out / f"{stem}.md", "html": out / f"{stem}.html", "log": out / f"{stem}_log.json"}
    files["markdown"].write_text(markdown(r, ctx.track), encoding="utf-8")
    files["html"].write_text(event_report.build(r["table"], args.event, args.fight_date, r["data_end"], ctx.track),
                             encoding="utf-8")

    a = r["as_of"]
    say(f"{args.event}, {args.fight_date:%d %b %Y} (stats as of {a:%d %b %Y}). {r['freshness']}.")
    for line in summary_lines(r):
        say(line)
    for x in r["needs_human"]:
        say(f"Needs a human: line {x['line']}, {x['matchup']} ({x['why']})")
        for nm in x["names"]:
            for typed, about in nm.get("type_one_of", []):
                say(f"  for \"{nm['name']}\" type: {typed}" + (f" ({about})" if about else ""))
    if r["fetched"] is not None:
        say(f"Pre-UFC records: {len(r['fetched']['requests'])} request(s) made.")

    journal_result = save_to_journal(r["table"], args.fight_date, stdin, ask, say) if args.save_to_journal else None
    arg_log = {"card": str(args.card), "event": args.event, "fight_date": str(args.fight_date),
               "as_of": str(args.as_of) if args.as_of else None, "fetch_records": args.fetch_records,
               "save_to_journal": args.save_to_journal, "out": str(out)}
    files["log"].write_text(run_log(r, arg_log, {k: str(v) for k, v in files.items()}, journal_result),
                            encoding="utf-8")
    say(f"Report: {files['markdown']}")
    say(f"Event page: {files['html']}")
    say(f"Log: {files['log']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

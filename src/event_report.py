"""Shareable event report: one self-contained HTML file for a fight card.

No external requests (no links, fonts or images), no JavaScript, and a print
stylesheet for A4. The model's track record comes only from the existing files
reports/walk_forward.json (headline) and reports/walk_forward_predictions.csv
(accuracy per confidence tier), read here and never written.
"""

import datetime as dt
import html
import json
from pathlib import Path

import pandas as pd

from src import card_outlook, scorecard

ROOT = Path(__file__).resolve().parents[1]
WALK_FORWARD = ROOT / "reports" / "walk_forward.json"
WALK_FORWARD_PREDICTIONS = ROOT / "reports" / "walk_forward_predictions.csv"
HONEST_NOTE = ("A model of past fights; not betting advice; coin-flip picks are coin flips. "
               "It knows nothing about injuries, weight cuts, short-notice changes or camp news.")

CSS = """
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;color:#1d1d1b;margin:0;
     padding:24px;line-height:1.45;font-size:14px;background:#fff}
main{max-width:980px;margin:0 auto}
h1{font-size:24px;margin:0 0 4px}
h2{font-size:17px;margin:22px 0 8px}
.meta{color:#5f5e5a;margin:0 0 16px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid #dddcd7;text-align:left;vertical-align:top}
th{background:#f3f2ee;font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr{page-break-inside:avoid}
.note{border-left:4px solid #b8860b;background:#fbf7ea;padding:10px 12px;margin:18px 0}
.small{font-size:12px;color:#5f5e5a}
@page{size:A4;margin:14mm}
@media print{body{padding:0;font-size:11px}main{max-width:none}table{font-size:10.5px}
  th{background:#eee !important;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def load_track_record(wf_path: Path = WALK_FORWARD, pred_path: Path = WALK_FORWARD_PREDICTIONS) -> dict:
    """Headline numbers and the per-tier table, from the existing report files only."""
    wf = json.loads(Path(wf_path).read_text(encoding="utf-8"))
    tiers = None
    if Path(pred_path).exists():
        p = pd.read_csv(pred_path)
        tiers = scorecard.tier_table(scorecard.favourite_view(p["p_a"], p["a_won"]))
    return {"wf": wf, "tiers": tiers}


def _pct(v: float, dp: int = 0) -> str:
    return f"{v:.{dp}%}"


def tier_sentence(tiers: pd.DataFrame | None) -> str:
    if tiers is None:
        return "Accuracy per tier isn't available: run python src/evaluate.py to create it."
    parts = []
    for r in tiers.itertuples():
        parts.append(f"{r.tier} ({scorecard.TIER_RULES[r.tier]}): the favourite won {_pct(r.accuracy, 1)} of "
                     f"{r.fights:,} test fights (95% interval {_pct(r.low, 1)} to {_pct(r.high, 1)})")
    return "; ".join(parts) + "."


def plain_reading(tiers: pd.DataFrame | None) -> str:
    """One sentence read from the tier numbers (not written in advance)."""
    if tiers is None:
        return ""
    t = tiers.set_index("tier")
    strong, flip = t.loc["strong"], t.loc["coin flip"]
    return (f" Even a strong pick lost {_pct(1 - strong['accuracy'])} of the time, and a coin-flip pick "
            f"was right {_pct(flip['accuracy'])} of the time, close to the 50% of a real coin.")


def build(table: pd.DataFrame, event_name: str, event_date: dt.date, data_end, track: dict) -> str:
    """The whole report as one HTML string. `table` is fight_card.card_table()."""
    e = html.escape
    wf, tiers = track["wf"], track["tiers"]
    first, last = pd.Timestamp(wf["first_test_date"]), pd.Timestamp(wf["last_test_date"])
    title = event_name.strip() or "Fight card"
    end = pd.Timestamp(data_end)
    rows = []
    for _, d in table.sort_values("Fight #", kind="mergesort").iterrows():
        rows.append(
            f"<tr><td class=num>{int(d['Fight #'])}</td>"
            f"<td>{e(str(d['Fighter A']))}</td><td>{e(str(d['Fighter B']))}</td>"
            f"<td class=num>{_pct(d['A win chance'])}</td><td class=num>{_pct(d['B win chance'])}</td>"
            f"<td class=num>{e(str(d['Range (A / B)']) or '–')}</td><td>{e(str(d['Confidence']))}</td>"
            f"<td>{e(str(d['Flags']) or '–')}</td></tr>")
    tier_rows = "" if tiers is None else "".join(
        f"<tr><td>{e(r.tier)} ({e(scorecard.TIER_RULES[r.tier])})</td><td class=num>{r.fights:,}</td>"
        f"<td class=num>{_pct(r.accuracy, 1)}</td><td class=num>{_pct(r.low, 1)} – {_pct(r.high, 1)}</td></tr>"
        for r in tiers.itertuples())
    tier_table = "" if tiers is None else (
        "<table><thead><tr><th>Tier</th><th class=num>Test fights</th><th class=num>Favourite won</th>"
        f"<th class=num>95% interval</th></tr></thead><tbody>{tier_rows}</tbody></table>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} – model predictions</title>
<style>{CSS}</style></head>
<body><main>
<h1>{e(title)}</h1>
<p class="meta">Event date {event_date.day} {event_date:%b %Y} · Data up to {end.day} {end:%b %Y} (UFCStats) ·
Report made {dt.date.today():%d %b %Y}</p>
<h2>The card</h2>
<table><thead><tr><th class=num>#</th><th>Fighter A</th><th>Fighter B</th><th class=num>A win chance</th>
<th class=num>B win chance</th><th class=num>Likely range (A / B)</th><th>Tier</th><th>Flags</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<p>{e(card_outlook.sentence(card_outlook.favourite_chances(table["A win chance"])) or "")}
{e(card_outlook.CAVEAT)}</p>
<p class="small">Likely range: the middle 80% of the win chance when the model is refitted on resampled past
fights. It shows how much the estimate depends on which past fights were used, not injuries or luck.
Flags: less reliable (little data = a fighter has fewer than 3 UFC fights; layoff over a year), different
divisions, have met before.</p>
<h2>What the tiers mean</h2>
<p>Each fight gets a tier from the favourite's win chance: <b>coin flip</b> under 55%, <b>lean</b> 55–65%,
<b>strong</b> over 65%. In walk-forward testing ({first:%b %Y} – {last:%b %Y}; each year predicted by a model
trained only on earlier fights), the model's favourite won {_pct(wf["accuracy"], 1)} of {wf["fights"]:,} fights
overall. By tier: {e(tier_sentence(tiers))}{e(plain_reading(tiers))}</p>
{tier_table}
<div class="note"><b>Please read:</b> {e(HONEST_NOTE)}</div>
</main></body></html>
"""

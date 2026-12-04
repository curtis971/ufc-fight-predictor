"""Convert the Greco1899/scrape_ufc_stats CSVs into the 7-file Kaggle layout
that src/refresh_data.py accepts with --from. Offline: it only reads files.

    python src/adapt_greco.py --greco <folder with the 6 CSVs> --out <new folder> [--base data/raw]

Input (github.com/Greco1899/scrape_ufc_stats, scraped from ufcstats.com):
  ufc_event_details.csv  ufc_fight_details.csv  ufc_fight_results.csv
  ufc_fight_stats.csv    ufc_fighter_details.csv  ufc_fighter_tott.csv
Output (same columns and text formats as data/raw):
  event.csv fight.csv round.csv fighter.csv fighter_bonus.csv master.csv scrape_error.csv
  plus adapt_summary.json (what was converted, skipped, left blank, and how the
  known fights compare).

Ids are the ufcstats ids in the Greco URLs, the same ids the Kaggle files use.
Greco's results and stats name the fighters but do not link their ids, so a
fighter's id comes from their name in ufc_fighter_tott.csv. A fight whose
fighter name is shared by several fighters, or is not in that file, is never
guessed: it is left out and listed in the summary.

--base (optional, read only, e.g. data/raw): Greco lacks things refresh_data.py
requires to stay unchanged for every known fight (non-UFC events, UFC 1,
bonuses, the scrape-error log, fighters' career snapshots). With --base,
every row already in the base is copied from it exactly, and Greco only adds
what the base doesn't have. Greco's versions of known fights are still
compared with the base, and the differences are written to the summary.
Without --base the output is Greco alone.

Columns Greco can't fill (left blank):
  fighter.csv  slpm str_acc sapm str_def td_avg td_acc td_def sub_avg (career snapshots)
  fighter_bonus.csv  every row (no bonus data), master.csv  bonuses and r_/b_ career columns
  scrape_error.csv  every row
None of these is used by clean.py, features.py or the model.

It never writes to data/raw or data/processed (the output folder must be new or empty).
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GRECO_FILES = ["ufc_event_details.csv", "ufc_fight_details.csv", "ufc_fight_results.csv",
               "ufc_fight_stats.csv", "ufc_fighter_details.csv", "ufc_fighter_tott.csv"]
PROTECTED = [ROOT / "data" / "raw", ROOT / "data" / "processed"]

EVENT_COLS = ["event_id", "event_name", "date", "location"]
FIGHT_COLS = ["event_id", "fight_id", "weight_class", "title_fight", "r_id", "b_id", "winner_id",
              "result_status", "method", "round", "time", "time_format", "referee", "details"]
FIGHTER_COLS = ["fighter_id", "fighter_name", "fighter_nick_name", "height", "weight_lbs", "reach_inches",
                "stance", "dob", "slpm", "str_acc", "sapm", "str_def", "td_avg", "td_acc", "td_def", "sub_avg"]
CAREER_COLS = ["slpm", "str_acc", "sapm", "str_def", "td_avg", "td_acc", "td_def", "sub_avg"]
BONUS_COLS = ["fight_id", "bonus_type"]
ERROR_COLS = ["error_id", "entity_type", "entity_id", "context", "url", "error_name", "description",
              "occurred_at", "resolved"]
# Round stats: our name -> Greco column. "_landed/_atmp" pairs come from "x of y" text.
COUNTS = {"kd": "KD", "sub_att": "SUB.ATT", "rev": "REV."}
PAIRS = {"sig": "SIG.STR.", "total_str": "TOTAL STR.", "td": "TD",
         "sig_str_head": "HEAD", "sig_str_body": "BODY", "sig_str_leg": "LEG",
         "sig_str_distance": "DISTANCE", "sig_str_clinch": "CLINCH", "sig_str_ground": "GROUND"}


def _pair_names(p: str) -> tuple[str, str]:
    """Kaggle names for a pair: sig -> sig_landed/sig_atmp, td -> td_success/td_atmp,
    sig_str_head -> sig_str_landed_head/sig_str_atmp_head."""
    if p == "td":
        return "td_success", "td_atmp"
    if p.startswith("sig_str_"):
        part = p.removeprefix("sig_str_")
        return f"sig_str_landed_{part}", f"sig_str_atmp_{part}"
    return f"{p}_landed", f"{p}_atmp"


# Exact Kaggle headers (data/raw, Aug 2026 download).
ROUND_COLS = [
    'fight_id', 'round_no', 'r_id', 'b_id', 'r_kd', 'b_kd', 'r_sig_landed', 'r_sig_atmp',
    'b_sig_landed', 'b_sig_atmp', 'r_total_str_landed', 'r_total_str_atmp', 'b_total_str_landed',
    'b_total_str_atmp', 'r_td_success', 'r_td_atmp', 'b_td_success', 'b_td_atmp', 'r_sub_att',
    'b_sub_att', 'r_rev', 'b_rev', 'r_ctrl', 'b_ctrl', 'r_sig_str_landed_head',
    'r_sig_str_atmp_head', 'b_sig_str_landed_head', 'b_sig_str_atmp_head', 'r_sig_str_landed_body',
    'r_sig_str_atmp_body', 'b_sig_str_landed_body', 'b_sig_str_atmp_body', 'r_sig_str_landed_leg',
    'r_sig_str_atmp_leg', 'b_sig_str_landed_leg', 'b_sig_str_atmp_leg',
    'r_sig_str_landed_distance', 'r_sig_str_atmp_distance', 'b_sig_str_landed_distance',
    'b_sig_str_atmp_distance', 'r_sig_str_landed_clinch', 'r_sig_str_atmp_clinch',
    'b_sig_str_landed_clinch', 'b_sig_str_atmp_clinch', 'r_sig_str_landed_ground',
    'r_sig_str_atmp_ground', 'b_sig_str_landed_ground', 'b_sig_str_atmp_ground',
]
MASTER_COLS = [
    'fight_id', 'event_id', 'event_name', 'event_date', 'event_location', 'weight_class',
    'title_fight', 'winner_id', 'result_status', 'method', 'finish_round', 'finish_time',
    'time_format', 'referee', 'details', 'bonuses', 'r_fighter_id', 'r_fighter_name',
    'r_fighter_nick_name', 'r_height', 'r_weight_lbs', 'r_reach_inches', 'r_stance', 'r_dob',
    'r_slpm', 'r_str_acc', 'r_sapm', 'r_str_def', 'r_td_avg', 'r_td_acc', 'r_td_def', 'r_sub_avg',
    'b_fighter_id', 'b_fighter_name', 'b_fighter_nick_name', 'b_height', 'b_weight_lbs',
    'b_reach_inches', 'b_stance', 'b_dob', 'b_slpm', 'b_str_acc', 'b_sapm', 'b_str_def',
    'b_td_avg', 'b_td_acc', 'b_td_def', 'b_sub_avg', 'r_total_kd', 'b_total_kd',
    'r_total_sig_landed', 'r_total_sig_atmp', 'b_total_sig_landed', 'b_total_sig_atmp',
    'r_total_total_str_landed', 'r_total_total_str_atmp', 'b_total_total_str_landed',
    'b_total_total_str_atmp', 'r_total_td_success', 'r_total_td_atmp', 'b_total_td_success',
    'b_total_td_atmp', 'r_total_sub_att', 'b_total_sub_att', 'r_total_rev', 'b_total_rev',
    'r_total_sig_str_landed_head', 'r_total_sig_str_atmp_head', 'b_total_sig_str_landed_head',
    'b_total_sig_str_atmp_head', 'r_total_sig_str_landed_body', 'r_total_sig_str_atmp_body',
    'b_total_sig_str_landed_body', 'b_total_sig_str_atmp_body', 'r_total_sig_str_landed_leg',
    'r_total_sig_str_atmp_leg', 'b_total_sig_str_landed_leg', 'b_total_sig_str_atmp_leg',
    'r_total_sig_str_landed_distance', 'r_total_sig_str_atmp_distance',
    'b_total_sig_str_landed_distance', 'b_total_sig_str_atmp_distance',
    'r_total_sig_str_landed_clinch', 'r_total_sig_str_atmp_clinch',
    'b_total_sig_str_landed_clinch', 'b_total_sig_str_atmp_clinch',
    'r_total_sig_str_landed_ground', 'r_total_sig_str_atmp_ground',
    'b_total_sig_str_landed_ground', 'b_total_sig_str_atmp_ground', 'r_total_ctrl_seconds',
    'b_total_ctrl_seconds', 'rounds_fought',
]

OUTCOMES = {"W/L": ("win", "a"), "L/W": ("win", "b"), "D/D": ("draw", None), "NC/NC": ("no_contest", None)}
WEIGHT_WORDS = {"UFC", "Interim", "Title", "TitleBout", "Bout", "Championship"}


# ------------------------------------------------------------------ text formats
def clean(s: pd.Series) -> pd.Series:
    """Strip, collapse inner whitespace, blanks for missing."""
    return s.fillna("").astype(str).map(lambda v: " ".join(v.split()))


def url_id(s: pd.Series) -> pd.Series:
    return clean(s).str.rsplit("/", n=1).str[-1]


def iso_date(s: pd.Series, fmt: str) -> pd.Series:
    """'November 21, 2026' (fmt '%B %d, %Y') -> '2026-11-21'; '--' or blank -> ''."""
    d = pd.to_datetime(clean(s), format=fmt, errors="coerce")
    return d.dt.strftime("%Y-%m-%d").fillna("")


def of_counts(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'11 of 25' -> ('11', '25'); anything else -> ('', '')."""
    p = clean(s).str.extract(r"^(\d+) of (\d+)$")
    return p[0].fillna(""), p[1].fillna("")


def count_text(s: pd.Series) -> pd.Series:
    """'0.0' / '2' -> '0' / '2'; blank or '--' -> ''."""
    n = pd.to_numeric(clean(s), errors="coerce")
    return n.map(lambda v: "" if pd.isna(v) else str(int(v)))


def ctrl_text(s: pd.Series) -> pd.Series:
    """'0:18' stays; '--' or blank -> '' (Kaggle's blank for unknown control time)."""
    v = clean(s)
    return v.where(v.str.fullmatch(r"\d+:\d{2}"), "")


def weight_class(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'UFC Interim Lightweight Title Bout' -> ('Lightweight', '1'); 'Catch Weight Bout' ->
    ('Catch Weight', '0'); 'Road to UFC 3 Flyweight Tournament TitleBout' ->
    ('Road to 3 Flyweight Tournament', '1') - Kaggle drops the word UFC. 'Championship'
    (the early 'Superfight Championship' bouts) counts as a title fight, as in Kaggle."""
    v = clean(s)
    title = v.str.contains("Title|Championship").astype(int).astype(str)
    words = v.map(lambda x: " ".join(w for w in x.split() if w not in WEIGHT_WORDS))
    return words.where(words != "", v), title


def details_text(s: pd.Series) -> pd.Series:
    """Judges' scores 'A 27 - 30.B 28 - 29.' -> 'A 27 - 30. B 28 - 29.' (Kaggle spacing)."""
    return clean(s).str.replace(r"\.(?=[A-Z])", ". ", regex=True)


def height_text(s: pd.Series) -> pd.Series:
    v = clean(s)
    return v.where(v.str.fullmatch(r"\d+' \d+\""), "")


def number_text(s: pd.Series) -> pd.Series:
    """'155 lbs.' -> '155', '66"' -> '66', '--' -> ''."""
    return clean(s).str.extract(r"^(\d+(?:\.\d+)?)")[0].fillna("")


def name_key(name: str) -> str:
    """Lenient name match: case, accents, hyphens, full stops and apostrophes ignored.
    'Waldo Cortes-Acosta' and 'Waldo Cortes Acosta' give the same key."""
    v = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    v = re.sub(r"[-.]", " ", v).replace("'", "")
    return " ".join(v.split())


def split_bout(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'Jiri Prochazka vs. Navajo Stirling' -> first (red corner on ufcstats), second."""
    p = clean(s).str.split(r" vs\.? ", n=1, regex=True, expand=True).reindex(columns=[0, 1])
    return p[0].fillna("").str.strip(), p[1].fillna("").str.strip()


# ------------------------------------------------------------------ conversion
def read_greco(folder: Path) -> dict[str, pd.DataFrame]:
    missing = [f for f in GRECO_FILES if not (folder / f).exists()]
    if missing:
        raise SystemExit(f"{folder} is missing {', '.join(missing)}")
    return {f: pd.read_csv(folder / f, dtype=str, keep_default_na=False) for f in GRECO_FILES}


def convert_fighters(g: dict) -> pd.DataFrame:
    tott = g["ufc_fighter_tott.csv"]
    det = g["ufc_fighter_details.csv"].assign(fighter_id=lambda d: url_id(d["URL"]))
    out = pd.DataFrame({
        "fighter_id": url_id(tott["URL"]), "fighter_name": clean(tott["FIGHTER"]),
        "height": height_text(tott["HEIGHT"]), "weight_lbs": number_text(tott["WEIGHT"]),
        "reach_inches": number_text(tott["REACH"]), "stance": clean(tott["STANCE"]),
        "dob": iso_date(tott["DOB"], "%b %d, %Y"),
    })
    nick = det.drop_duplicates("fighter_id").set_index("fighter_id")["NICKNAME"]
    out["fighter_nick_name"] = clean(out["fighter_id"].map(nick))
    for c in CAREER_COLS:
        out[c] = ""
    return out.drop_duplicates("fighter_id")[FIGHTER_COLS].reset_index(drop=True)


def convert(g: dict, base_fights: pd.DataFrame | None = None) -> dict:
    """Greco -> Kaggle-layout tables, plus lists of what was skipped.

    A fighter's id comes from their name: every id whose ufc_fighter_tott.csv name
    has the same name_key, plus (with `base_fights`) every id the base gives that
    name in fights it already has (Greco's own spelling in those bouts; the first
    fighter listed is always red). Exactly one id -> used; none or several -> the
    fight is skipped, never guessed."""
    ev = g["ufc_event_details.csv"]
    events = pd.DataFrame({"event_id": url_id(ev["URL"]), "event_name": clean(ev["EVENT"]),
                           "date": iso_date(ev["DATE"], "%B %d, %Y"), "location": clean(ev["LOCATION"])})
    name_counts = events["event_name"].value_counts()
    event_of = events.drop_duplicates("event_name").set_index("event_name")["event_id"]

    fighters = convert_fighters(g)
    by_name: dict[str, set] = {}
    for n, i in zip(fighters["fighter_name"], fighters["fighter_id"]):
        by_name.setdefault(name_key(n), set()).add(i)

    res = g["ufc_fight_results.csv"]
    a, b = split_bout(res["BOUT"])
    wc, title = weight_class(res["WEIGHTCLASS"])
    outcome = clean(res["OUTCOME"])
    f = pd.DataFrame({
        "event_name": clean(res["EVENT"]), "bout": clean(res["BOUT"]), "a": a, "b": b,
        "fight_id": url_id(res["URL"]), "weight_class": wc, "title_fight": title,
        "_outcome": outcome, "result_status": outcome.map(lambda o: OUTCOMES.get(o, ("", None))[0]),
        "_winner": outcome.map(lambda o: OUTCOMES.get(o, ("", None))[1]),
        "method": clean(res["METHOD"]), "round": count_text(res["ROUND"]), "time": clean(res["TIME"]),
        "time_format": clean(res["TIME FORMAT"]), "referee": clean(res["REFEREE"]),
        "details": details_text(res["DETAILS"]),
    })
    f["event_id"] = f["event_name"].map(event_of).fillna("")
    # A renamed event ('UFC Fight Night: X' -> 'Noche UFC: X') can list the same fight
    # twice; keep the listing whose event name is in ufc_event_details.csv.
    listed_twice = f["fight_id"].duplicated(keep=False)
    drop = listed_twice & (f["event_id"] == "") & f["fight_id"].isin(f.loc[f["event_id"] != "", "fight_id"])
    duplicate_listings = int(drop.sum())
    f = f[~drop].reset_index(drop=True)
    skipped = []
    for _, row in f[f["fight_id"].duplicated(keep=False)].iterrows():
        skipped.append({"fight_id": row["fight_id"], "event": row["event_name"], "bout": row["bout"],
                        "reason": "fight id listed more than once"})

    learned = 0
    if base_fights is not None:
        known = f.merge(base_fights[["fight_id", "r_id", "b_id"]].rename(columns={"r_id": "r_id_base", "b_id": "b_id_base"}), on="fight_id")
        for side, col in (("a", "r_id_base"), ("b", "b_id_base")):
            for n, i in zip(known[side], known[col]):
                ids = by_name.setdefault(name_key(n), set())
                learned += i not in ids
                ids.add(i)

    def ident(name: str):
        ids = by_name.get(name_key(name), set())
        return next(iter(ids)) if len(ids) == 1 else ("ambiguous" if ids else "unknown")

    f["r_id"], f["b_id"] = f["a"].map(ident), f["b"].map(ident)
    for side in ("r_id", "b_id"):
        bad = f[side].isin(["ambiguous", "unknown"])
        for _, row in f[bad].iterrows():
            who = row["a"] if side == "r_id" else row["b"]
            skipped.append({"fight_id": row["fight_id"], "event": row["event_name"], "bout": row["bout"],
                            "reason": f"fighter name {who!r} is {row[side]}"
                                      + (" (shared by several fighter ids)" if row[side] == "ambiguous"
                                         else " (no fighter id found for it)")})
    for _, row in f[f["event_id"] == ""].iterrows():
        skipped.append({"fight_id": row["fight_id"], "event": row["event_name"], "bout": row["bout"],
                        "reason": "event not in ufc_event_details.csv"})
    for _, row in f[f["event_name"].map(name_counts).fillna(0) > 1].iterrows():
        skipped.append({"fight_id": row["fight_id"], "event": row["event_name"], "bout": row["bout"],
                        "reason": "event name shared by several events"})
    for _, row in f[f["result_status"] == ""].iterrows():
        skipped.append({"fight_id": row["fight_id"], "event": row["event_name"], "bout": row["bout"],
                        "reason": f"unknown outcome {row['_outcome']!r}"})
    skip_ids = {s["fight_id"] for s in skipped}
    f["winner_id"] = [r if w == "a" else bb if w == "b" else "" for w, r, bb in zip(f["_winner"], f["r_id"], f["b_id"])]

    rounds, stat_skips = convert_rounds(g, f[~f["fight_id"].isin(skip_ids)])
    return {"events": events, "fights": f, "fighters": fighters, "rounds": rounds,
            "skipped": skipped, "skip_ids": skip_ids, "stat_skips": stat_skips,
            "duplicate_listings_dropped": duplicate_listings, "names_learned_from_base": learned}


def convert_rounds(g: dict, f: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """One row per fight per round, red and blue side by side (Kaggle round.csv)."""
    st = g["ufc_fight_stats.csv"]
    st = st[clean(st["ROUND"]) != ""]
    s = pd.DataFrame({"event_name": clean(st["EVENT"]), "bout": clean(st["BOUT"]),
                      "round_no": clean(st["ROUND"]).str.extract(r"(\d+)")[0].fillna(""),
                      "fighter": clean(st["FIGHTER"])})
    for c, src in COUNTS.items():
        s[c] = count_text(st[src])
    for p, src in PAIRS.items():
        landed, atmp = _pair_names(p)
        s[landed], s[atmp] = of_counts(st[src])
    s["ctrl"] = ctrl_text(st["CTRL"])

    # Stats name the event and bout, not the fight id: a bout listed twice at one
    # event (a same-night rematch) can't be placed and is skipped.
    key = f["event_name"] + "|" + f["bout"]
    dup = set(key[key.duplicated(keep=False)])
    fk = f.assign(key=key)[~key.isin(dup)].set_index("key")
    s["key"] = s["event_name"] + "|" + s["bout"]
    skips = sorted(dup & set(s["key"]))
    s = s[s["key"].isin(fk.index)]
    s["fight_id"] = s["key"].map(fk["fight_id"])
    s["side"] = [("r" if n == fk.at[k, "a"] else "b" if n == fk.at[k, "b"] else "")
                 for n, k in zip(s["fighter"], s["key"])]
    bad_side = s[s["side"] == ""]
    skips += sorted(set(bad_side["key"]))
    s = s[s["side"] != ""]
    stats = ["kd", "sub_att", "rev", "ctrl"] + [n for p in PAIRS for n in _pair_names(p)]
    wide = s.pivot_table(index=["fight_id", "round_no"], columns="side", values=stats, aggfunc="first")
    wide.columns = [f"{side}_{stat}" for stat, side in wide.columns]
    wide = wide.reset_index()
    # A round needs both corners.
    complete = wide[[f"{x}_kd" for x in "rb"]].notna().all(axis=1) if {"r_kd", "b_kd"} <= set(wide) else []
    wide = wide[complete] if len(wide) else wide
    ids = f.set_index("fight_id")[["r_id", "b_id"]]
    wide["r_id"] = wide["fight_id"].map(ids["r_id"])
    wide["b_id"] = wide["fight_id"].map(ids["b_id"])
    wide = wide.reindex(columns=ROUND_COLS).fillna("")
    wide = wide.sort_values(["fight_id", "round_no"], key=lambda c: c.astype(int) if c.name == "round_no" else c)
    return wide.reset_index(drop=True), [{"bout": k, "reason": "stats can't be placed on one fight"} for k in skips]


def build_master(fights: pd.DataFrame, events: pd.DataFrame, fighters: pd.DataFrame,
                 rounds: pd.DataFrame) -> pd.DataFrame:
    """master.csv rows (one per fight) for fights built from Greco: fight, event,
    both fighters and per-fight totals. Bonuses and career columns are blank."""
    m = fights.merge(events.rename(columns={"date": "event_date", "location": "event_location"}),
                     on="event_id", how="left", suffixes=("", "_e"))
    m = m.rename(columns={"round": "finish_round", "time": "finish_time"})
    m["event_name"] = m["event_name_e"].fillna(m["event_name"]) if "event_name_e" in m else m["event_name"]
    m["bonuses"] = ""
    fr = fighters.set_index("fighter_id")
    for s in "rb":
        m[f"{s}_fighter_id"] = m[f"{s}_id"]
        for c in FIGHTER_COLS[1:]:
            m[f"{s}_{c}"] = m[f"{s}_id"].map(fr[c]).fillna("")
    if len(rounds):
        r = rounds.copy()
        num = [c for c in ROUND_COLS[4:] if not c.endswith("_ctrl")]
        r[num] = r[num].apply(pd.to_numeric, errors="coerce")
        for s in "rb":
            p = r[f"{s}_ctrl"].str.extract(r"^(\d+):(\d{2})$").astype(float)
            r[f"{s}_ctrl_seconds"] = p[0] * 60 + p[1]
        g = r.groupby("fight_id")
        tot = g[num].sum(min_count=1)
        tot.columns = [f"{c[:2]}total_{c[2:]}" for c in tot.columns]
        for s in "rb":
            tot[f"{s}_total_ctrl_seconds"] = g[f"{s}_ctrl_seconds"].sum(min_count=1).where(
                g[f"{s}_ctrl_seconds"].count() == g.size())
        tot["rounds_fought"] = g.size()
        tot = tot.apply(lambda c: c.map(lambda v: "" if pd.isna(v) else str(int(v))))
        m = m.merge(tot, left_on="fight_id", right_index=True, how="left")
    return m.reindex(columns=MASTER_COLS).astype(object).fillna("")


def compare_with_base(conv: dict, base: dict) -> dict:
    """How Greco's version of the fights the base already has differs from the base."""
    bf = base["fight.csv"].set_index("fight_id")
    gf = conv["fights"][~conv["fights"]["fight_id"].isin(conv["skip_ids"])].set_index("fight_id")
    known = gf.index.intersection(bf.index)
    out = {"known_fights_in_greco": len(known), "fight_fields": {}, "examples": []}
    for c in ["r_id", "b_id", "winner_id", "result_status", "method", "round", "time", "time_format",
              "weight_class", "title_fight", "referee", "details"]:
        a = bf.loc[known, c].map(lambda v: " ".join(str(v).split()))
        b = gf.loc[known, c].map(lambda v: " ".join(str(v).split()))
        diff = known[(a != b).to_numpy()]
        out["fight_fields"][c] = {"differ": int(len(diff)), "agree_rate": round(1 - len(diff) / max(len(known), 1), 5)}
        if c in ("winner_id", "result_status", "method", "round", "time"):
            out["examples"] += [{"fight_id": i, "column": c, "base": bf.at[i, c], "greco": gf.at[i, c]} for i in diff[:10]]
    br = base["round.csv"].set_index(["fight_id", "round_no"])
    gr = conv["rounds"].set_index(["fight_id", "round_no"])
    both = gr.index.intersection(br.index)
    cols = [c for c in ROUND_COLS[4:]]
    eq = (br.loc[both, cols].to_numpy() == gr.loc[both, cols].to_numpy())
    out["round_rows_compared"] = len(both)
    out["round_cells_agree_rate"] = round(float(eq.mean()), 6) if len(both) else None
    out["round_rows_all_equal_rate"] = round(float(eq.all(axis=1).mean()), 6) if len(both) else None
    return out


def adapt(greco: Path, out: Path, base: Path | None = None) -> dict:
    out = Path(out).resolve()
    for p in PROTECTED:
        if out == p.resolve() or p.resolve() in out.parents:
            raise SystemExit(f"refusing to write into {p}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: give a new folder")
    b = None
    if base is not None:
        b = {f: pd.read_csv(Path(base) / f, dtype=str, keep_default_na=False)
             for f in ["event.csv", "fight.csv", "round.csv", "fighter.csv", "fighter_bonus.csv",
                       "master.csv", "scrape_error.csv"]}
    conv = convert(read_greco(Path(greco)), None if b is None else b["fight.csv"])
    keep = conv["fights"][~conv["fights"]["fight_id"].isin(conv["skip_ids"])]
    fights = keep[FIGHT_COLS]
    rounds = conv["rounds"][conv["rounds"]["fight_id"].isin(set(fights["fight_id"]))]
    events, fighters = conv["events"][EVENT_COLS], conv["fighters"]
    used = set(fights["r_id"]) | set(fights["b_id"])
    summary = {"greco_fights": len(conv["fights"]),
               "duplicate_listings_dropped": conv["duplicate_listings_dropped"],
               "skipped_fights": conv["skipped"],
               "stats_not_placed": conv["stat_skips"], "base": str(base) if base else None,
               "unfilled": {"fighter.csv": CAREER_COLS, "fighter_bonus.csv": "all rows (Greco has no bonuses)",
                            "master.csv": ["bonuses"] + [f"{s}_{c}" for s in "rb" for c in CAREER_COLS],
                            "scrape_error.csv": "all rows"}}
    if base is None:
        files = {"event.csv": events, "fight.csv": fights, "round.csv": rounds,
                 "fighter.csv": fighters[fighters["fighter_id"].isin(used)],
                 "fighter_bonus.csv": pd.DataFrame(columns=BONUS_COLS),
                 "master.csv": build_master(fights, events, fighters, rounds),
                 "scrape_error.csv": pd.DataFrame(columns=ERROR_COLS)}
    else:
        summary["names_learned_from_base"] = conv["names_learned_from_base"]
        summary["known_vs_base"] = compare_with_base(conv, b)
        new_f = fights[~fights["fight_id"].isin(b["fight.csv"]["fight_id"])]
        new_r = rounds[rounds["fight_id"].isin(set(new_f["fight_id"]))]
        new_e = events[~events["event_id"].isin(b["event.csv"]["event_id"])]
        new_ids = (set(new_f["r_id"]) | set(new_f["b_id"])) - set(b["fighter.csv"]["fighter_id"])
        new_fr = fighters[fighters["fighter_id"].isin(new_ids)]
        all_fr = pd.concat([b["fighter.csv"], new_fr], ignore_index=True)
        files = {"event.csv": pd.concat([b["event.csv"], new_e], ignore_index=True),
                 "fight.csv": pd.concat([b["fight.csv"], new_f], ignore_index=True),
                 "round.csv": pd.concat([b["round.csv"], new_r], ignore_index=True),
                 "fighter.csv": all_fr,
                 "fighter_bonus.csv": b["fighter_bonus.csv"],
                 "master.csv": pd.concat([b["master.csv"], build_master(new_f, events, all_fr, new_r)],
                                         ignore_index=True),
                 "scrape_error.csv": b["scrape_error.csv"]}
        summary.update(new_events=len(new_e), new_fights=len(new_f), new_fighters=len(new_fr),
                       carried_from_base={f: len(t) for f, t in b.items()})
    out.mkdir(parents=True, exist_ok=True)
    for name, t in files.items():
        t.to_csv(out / name, index=False)
    summary["written"] = {n: len(t) for n, t in files.items()}
    (out / "adapt_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--greco", required=True, type=Path, help="folder with the 6 Greco CSVs")
    ap.add_argument("--out", required=True, type=Path, help="new, empty output folder")
    ap.add_argument("--base", type=Path, help="current Kaggle raw folder (read only), e.g. data/raw")
    a = ap.parse_args(argv)
    s = adapt(a.greco, a.out, a.base)
    print(json.dumps({k: v for k, v in s.items() if k not in ("skipped_fights",)}, indent=2, default=str))
    print(f"skipped fights: {len(s['skipped_fights'])}")
    for x in s["skipped_fights"][:20]:
        print("  ", x)


if __name__ == "__main__":
    main()

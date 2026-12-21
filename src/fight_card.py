"""Fight card: predict a whole event at once (used by app.py and the tests).

Paste one matchup per line ("Fighter A vs Fighter B"), match each name to the
fighter list without guessing, and predict every fight with the saved model.
Nothing here trains or changes the model.
"""

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import head_to_head as h2h
from src import uncertainty
from src.features import current_stats, normalize_weight_class
from src.method import matchup_weight_class, predict_method
from src.predict import MAX_LAYOFF_DAYS, MIN_FIGHTS, explain, intercept, low_data_reasons, matchup

# "A vs B", "A vs. B", "A v B", "A v. B" (any case); the separator needs spaces round it.
SEPARATOR = re.compile(r"\s+(?:vs|v)\.?\s+", re.IGNORECASE)

LESS_RELIABLE, DIFFERENT_DIVISIONS, MET_BEFORE = "less reliable", "different divisions", "have met before"
COLUMNS = ["Fight #", "Fighter A", "Fighter B", "A win chance", "B win chance", "Range (A / B)", "Pick",
           "Confidence", "Goes the distance", "Flags"]


# ---------------------------------------------------------------- roster
def roster(fights: pd.DataFrame, fighters: pd.DataFrame, as_of, ratings: tuple | None = None) -> pd.DataFrame:
    """Every fighter with a UFC fight before `as_of`: their stats going into a fight on
    that date, plus record, latest division and a unique dropdown label (the index).
    `ratings` = profiles.ratings_before(fights, as_of) if already computed (saves a
    second Glicko pass); the result is the same either way."""
    when = pd.Timestamp(as_of)
    stats = current_stats(fights, fighters, when, None if ratings is None else ratings[1])

    past = fights[fights["date"] < when]
    long = pd.concat([
        past[["date", "r_id", "winner_id", "weight_class"]].rename(columns={"r_id": "fighter_id"}),
        past[["date", "b_id", "winner_id", "weight_class"]].rename(columns={"b_id": "fighter_id"}),
    ]).sort_values("date", kind="mergesort")
    g = long.assign(
        w=long["winner_id"].eq(long["fighter_id"]),
        l=long["winner_id"].notna() & long["winner_id"].ne(long["fighter_id"]),
        o=long["winner_id"].isna(),
    ).groupby("fighter_id")
    extra = pd.DataFrame({
        "wins": g["w"].sum(), "losses": g["l"].sum(), "other": g["o"].sum(),
        "division": g["weight_class"].last().map(normalize_weight_class),
        "last_fight": g["date"].max(),
    })
    df = stats.merge(extra, left_on="fighter_id", right_index=True)
    df["record"] = (df["wins"].astype(str) + "-" + df["losses"].astype(str)
                    + np.where(df["other"] > 0, " (" + df["other"].astype(str) + " D/NC)", ""))
    df["label"] = df["name"] + "  ·  " + df["wins"].astype(str) + "-" + df["losses"].astype(str)
    dup = df["label"].duplicated(keep=False)
    df.loc[dup, "label"] += "  ·  last fought " + df.loc[dup, "last_fight"].dt.year.astype(str)
    dup = df["label"].duplicated(keep=False)
    df.loc[dup, "label"] += "  ·  id " + df.loc[dup, "fighter_id"].str[:6]
    return df.sort_values("name").set_index("label")


# ---------------------------------------------------------------- parsing
@dataclass
class Line:
    number: int          # 1-based line number in the pasted text
    text: str
    a: str | None = None
    b: str | None = None
    error: str | None = None


def parse_card(text: str) -> list[Line]:
    """One Line per non-blank line. A line that isn't "name vs name" gets an error."""
    out = []
    for i, raw in enumerate((text or "").splitlines(), start=1):
        line = " ".join(raw.split())
        if not line:
            continue
        parts = SEPARATOR.split(line)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            out.append(Line(i, line, error='expected "Fighter A vs Fighter B"'))
        else:
            out.append(Line(i, line, parts[0].strip(), parts[1].strip()))
    return out


# ---------------------------------------------------------------- name matching
def normalize_name(name: str) -> str:
    """Lower case, accents removed, single spaces: 'José  ALDO ' -> 'jose aldo'."""
    decomposed = unicodedata.normalize("NFKD", str(name))
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(plain.casefold().split())


@dataclass
class Match:
    status: str            # "matched", "ambiguous", "not_found" or "debut" (see NameIndex)
    fighter_id: str | None = None
    suggestions: list[str] = field(default_factory=list)  # fighter ids, best first


class NameIndex:
    """Looks names up in the fighter list (fighters.csv: fighter_id, name).

    `no_ufc_fights`: names known from the raw fighter list (data/raw/fighter.csv) that
    have no UFC fight in the cleaned data, e.g. fighters making their UFC debut. A name
    found only there matches as "debut" instead of "not_found", so the app can say
    plainly why there's no prediction instead of asking the user to fix the name."""

    def __init__(self, fighters: pd.DataFrame, no_ufc_fights=()):
        self.names = fighters.set_index("fighter_id")["name"]
        self.by_norm: dict[str, list[str]] = {}
        for fid, name in self.names.items():
            self.by_norm.setdefault(normalize_name(name), []).append(fid)
        self.debuts = {k: str(n) for n in no_ufc_fights
                       if (k := normalize_name(n)) and k not in self.by_norm}

    def match(self, query: str, max_suggestions: int = 5) -> Match:
        key = normalize_name(query)
        ids = self.by_norm.get(key, [])
        if len(ids) == 1:
            return Match("matched", ids[0])
        if len(ids) > 1:
            return Match("ambiguous", suggestions=sorted(ids))
        if key in self.debuts:
            return Match("debut")
        return Match("not_found", suggestions=self.suggest(key, max_suggestions))

    def suggest(self, key: str, n: int = 5) -> list[str]:
        """Closest names: similar spellings first (the order of first and last name
        doesn't matter), then names sharing a word (e.g. a surname)."""
        words = set(key.split())
        score = {k: name_similarity(key, k) for k in self.by_norm}
        close = sorted((k for k, s in score.items() if s >= SUGGEST_CUTOFF), key=lambda k: -score[k])
        found = sorted((k for k in self.by_norm if words & set(k.split())), key=lambda k: -score[k])
        keys = list(dict.fromkeys(close + found))[:n]
        return [fid for k in keys for fid in sorted(self.by_norm[k])]


SUGGEST_CUTOFF = 0.6        # similarity needed to suggest a name that shares no word


def name_similarity(a: str, b: str) -> float:
    """difflib similarity of two normalized names, also comparing them with their
    words sorted, so "gamrot mateusz" is as close to "mateusz gamrot" as can be."""
    plain = difflib.SequenceMatcher(None, a, b).ratio()
    tokens = difflib.SequenceMatcher(None, " ".join(sorted(a.split())), " ".join(sorted(b.split()))).ratio()
    return max(plain, tokens)


def did_you_mean(index: "NameIndex", query: str, n: int = 3) -> list[str]:
    """Up to n fighter ids to offer for a typed name (never picked automatically):
    the exact match, the fighters sharing that name, or the closest names."""
    m = index.match(query, max_suggestions=n)
    if m.status == "matched":
        return [m.fighter_id]
    return m.suggestions[:n]


# ---------------------------------------------------------------- resolving a card
SKIP = "skip"  # a pick meaning "leave this fight out"


def unresolved_names(lines: list[Line], index: NameIndex) -> list[tuple[Line, str, str, Match]]:
    """(line, side 'A'/'B', name, match) for every name that needs the user to pick.
    A line with a debut fighter is never predicted, so nothing on it needs a pick."""
    out = []
    for line in lines:
        if line.error or debut_names(line, index):
            continue
        for side, query in (("A", line.a), ("B", line.b)):
            m = index.match(query)
            if m.status != "matched":
                out.append((line, side, query, m))
    return out


def debut_names(line: Line, index: NameIndex) -> list[str]:
    """The names on a line that belong to known fighters with no UFC fight in our data."""
    if line.error:
        return []
    return [q for q in (line.a, line.b) if index.match(q).status == "debut"]


def debut_sentence(name: str) -> str:
    return f"{name} is making a UFC debut (or has no UFC fight in our data), so there's no prediction."


def resolve_card(lines: list[Line], index: NameIndex, people: pd.DataFrame,
                 picks: dict | None = None) -> tuple[list[tuple[int, str, str]], list[dict]]:
    """Split a card into fights ready to predict, [(line number, a_id, b_id)], and the
    other lines, [{"Line", "Matchup", "Status"}]. `picks` maps (line number, side) to the
    fighter id the user chose for a name that wasn't matched (None = not chosen yet,
    SKIP = leave the fight out). `people` is roster() indexed by fighter_id: anyone not
    in it has no UFC fights before the "Stats as of" date and can't be predicted."""
    picks = picks or {}
    ready, problems = [], []
    for line in lines:
        def problem(status):
            problems.append({"Line": line.number, "Matchup": line.text, "Status": status})
        if line.error:
            problem(f"can't read this line ({line.error})")
            continue
        if debuts := debut_names(line, index):
            problem(f"{UFC_DEBUT} ({', '.join(debuts)})")
            continue
        ids = []
        for side, query in (("A", line.a), ("B", line.b)):
            m = index.match(query)
            ids.append(m.fighter_id if m.status == "matched" else picks.get((line.number, side)))
        if SKIP in ids:
            problem("skipped")
        elif None in ids:
            problem(NEEDS_ATTENTION)
        elif ids[0] == ids[1]:
            problem("same fighter on both sides")
        elif missing := [index.names[f] for f in ids if f not in people.index]:
            problem(f"{NO_HISTORY} ({', '.join(missing)})")
        else:
            ready.append((line.number, *ids))
    return ready, problems


NEEDS_ATTENTION, NO_HISTORY = "needs attention", "no UFC history"
UFC_DEBUT = "UFC debut: no prediction"


def raw_fighter_names(path) -> list[str]:
    """Every name in the raw fighter list (data/raw/fighter.csv), read-only; [] if the
    file or its fighter_name column is missing. Used only to recognise fighters with no
    UFC fight yet: nothing here reaches the model."""
    try:
        return pd.read_csv(path, usecols=["fighter_name"], dtype=str)["fighter_name"].dropna().tolist()
    except (OSError, ValueError):
        return []


# ---------------------------------------------------------------- predictions
def confidence(p_pick: float) -> str:
    """Label for the favourite's win chance."""
    if p_pick < 0.55:
        return "coin flip"
    if p_pick <= 0.65:
        return "lean"
    return "strong"


def predict_fight(bundle: dict, people: pd.DataFrame, fights: pd.DataFrame, a_id: str, b_id: str,
                  as_of, number: int = 1, method_bundle: dict | None = None,
                  band_model: dict | None = None) -> dict:
    """One results row. `people` is roster() indexed by fighter_id.
    `method_bundle` (src/method.py's saved model) fills "Goes the distance", assuming a
    3-round non-title fight; it is symmetric, so the order of the fighters doesn't matter.
    `band_model` (src/uncertainty.py's refits) fills "Range (A / B)"; blank without it.
    "_pushes_a" / "_log_odds_a" (not table columns) hold explain()'s per-input pushes
    facing fighter A, for the card's "why" section.
    The model is always run in the same (sorted-id) order, so listing the fighters the
    other way round swaps the two chances (and ranges) exactly."""
    a, b = people.loc[a_id], people.loc[b_id]
    first, second = (a, b) if a_id <= b_id else (b, a)
    X_first = matchup(first, second, bundle["features"])
    p_first, pushes = explain(bundle, X_first)
    p_first, p_second = round(p_first, 4), round(1 - p_first, 4)
    p_a, p_b = (p_first, p_second) if a_id <= b_id else (p_second, p_first)
    rng = ""
    if band_model is not None:
        lo, hi, _ = uncertainty.band(band_model, X_first, pushes["push"].sum() + intercept(bundle))
        bands = {"first": (lo, hi), "second": (1 - hi, 1 - lo)}
        (a_lo, a_hi), (b_lo, b_hi) = ((bands["first"], bands["second"]) if a_id <= b_id
                                      else (bands["second"], bands["first"]))
        rng = f"{a_lo:.0%}–{a_hi:.0%} / {b_lo:.0%}–{b_hi:.0%}"

    flags = []
    if low_data_reasons(a) or low_data_reasons(b):
        flags.append(f"{LESS_RELIABLE} ({reliability_note(a, b)})")
    if a["division"] != b["division"]:
        flags.append(DIFFERENT_DIVISIONS)
    if not h2h.past_meetings(fights, people["name"], a_id, b_id, as_of).empty:
        flags.append(MET_BEFORE)
    distance = np.nan
    if method_bundle is not None:
        distance = round(predict_method(method_bundle, a, b, matchup_weight_class(a, b))["Decision"], 4)
    # The per-input contributions from explain(), turned to face fighter A (the model
    # was run in sorted-id order, so for the other order every sign flips exactly).
    pushes_a = pushes if a_id <= b_id else pushes.assign(difference=-pushes["difference"], push=-pushes["push"])
    return {"Fight #": number, "Fighter A": a["name"], "Fighter B": b["name"],
            "A win chance": p_a, "B win chance": p_b, "Range (A / B)": rng,
            "Pick": a["name"] if p_a >= p_b else b["name"],
            "Confidence": confidence(max(p_a, p_b)), "Goes the distance": distance,
            "Flags": ", ".join(flags),
            "_pushes_a": pushes_a, "_log_odds_a": float(pushes_a["push"].sum()) + intercept(bundle)}


LITTLE_DATA, LONG_LAYOFF = "little data", "layoff over a year"


def reliability_note(a: pd.Series, b: pd.Series) -> str:
    """Plain reason(s) behind a "less reliable" flag, the same for either corner order:
    "little data" (a fighter has fewer than 3 UFC fights) and/or "layoff over a year"."""
    few = any(pd.isna(f["n_fights"]) or f["n_fights"] < MIN_FIGHTS for f in (a, b))
    out = any(pd.notna(f["days_since_last"]) and f["days_since_last"] > MAX_LAYOFF_DAYS for f in (a, b))
    return ", ".join(t for t, on in ((LITTLE_DATA, few), (LONG_LAYOFF, out)) if on)


def card_table(rows: list[dict], keep_card_order: bool = False) -> pd.DataFrame:
    """Results table: strongest pick first (ties in card order), or card order."""
    df = pd.DataFrame(rows, columns=COLUMNS)
    if not keep_card_order and len(df):
        df = df.assign(_p=df[["A win chance", "B win chance"]].max(axis=1)).sort_values(
            ["_p", "Fight #"], ascending=[False, True], kind="mergesort").drop(columns="_p")
    else:
        df = df.sort_values("Fight #", kind="mergesort")
    return df.reset_index(drop=True)


COMPACT_COLUMNS = ["#", "Fight", "A / B", "Likely range (A / B)", "Tier", "Flags"]


def compact_table(table: pd.DataFrame) -> pd.DataFrame:
    """The card table's default on-screen view, narrow enough for a small window:
    both fighters in one column, both win chances in one ("30% / 70%"), the likely
    range without repeated % signs. Display only: card_table() and the CSV keep every
    column and the exact numbers."""
    return pd.DataFrame({
        "#": table["Fight #"].to_numpy(),
        "Fight": (table["Fighter A"] + " vs " + table["Fighter B"]).to_numpy(),
        "A / B": [f"{round(a * 100):.0f}% / {100 - round(a * 100):.0f}%" for a in table["A win chance"]],
        "Likely range (A / B)": table["Range (A / B)"].fillna("").str.replace("%", "", regex=False).to_numpy(),
        "Tier": table["Confidence"].to_numpy(),
        "Flags": table["Flags"].fillna("").str.replace(LESS_RELIABLE + r" \(([^)]*)\)", r"\1",
                                                    regex=True).to_numpy(),
    }, columns=COMPACT_COLUMNS)


def to_csv(table: pd.DataFrame) -> str:
    return table.to_csv(index=False)


# ---------------------------------------------------------------- sample card
def example_as_of(event_date) -> pd.Timestamp:
    """The example card's "Stats as of" date: the day before its event, so the event's
    own fights aren't counted."""
    return pd.Timestamp(event_date) - pd.Timedelta(days=1)


def sample_card(fights: pd.DataFrame, names: pd.Series, n: int = 5) -> tuple[str, pd.Timestamp, str]:
    """(event name, date, ready-to-paste text) for up to n real fights from the latest
    event in the data: the headliner (both surnames in the event's name) and title fights
    first. Only fights the card can predict are used: both fighters need a UFC fight
    before example_as_of(date), so a UFC debut on that night is left out. If fewer than n
    fights qualify the text has fewer lines (none: empty text)."""
    last = fights[fights["date"] == fights["date"].max()]
    event = last[last["event_id"] == last.iloc[-1]["event_id"]]
    name, date = event.iloc[0]["event_name"], event.iloc[0]["date"]
    before = fights[fights["date"] < example_as_of(date)]
    known = set(before["r_id"]) | set(before["b_id"])
    event = event[event["r_id"].isin(known) & event["b_id"].isin(known)]
    if event.empty:
        return name, date, ""
    title = normalize_name(name)
    headline = [all(normalize_name(names[f]).split()[-1] in title for f in pair)
                for pair in zip(event["r_id"], event["b_id"])]
    event = event.assign(_top=np.array(headline) | event["title_fight"].eq(1)).sort_values(
        "_top", ascending=False, kind="mergesort").head(n)
    text = "\n".join(f"{names[r]} vs {names[b]}" for r, b in zip(event["r_id"], event["b_id"]))
    return name, date, text

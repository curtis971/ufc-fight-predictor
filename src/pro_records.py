"""Pre-UFC pro records from the MMA Calendar Fight Data API (api.ufcalendar.com).

Shown for information on the Fight card tab. Nothing here feeds the model, the
features or any prediction.

- clean(raw)       -> pro MMA bouts from one saved /v1/fighters/{slug}/history response
- summary(bouts)   -> pro record before a cut-off date, DWCS bouts, finish rate, last five
- load_cached(name)-> cleaned bouts from data/pro_history_raw/, or None (never calls the API)
- fetch_missing()  -> fetches only fighters with no cached file, politely, with a hard cap

Cleaning rules come from reports/api_coverage_test_2026-12-01.md.

Raw responses stay in data/pro_history_raw/, which is git-ignored: the API terms
forbid redistributing the raw data.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "pro_history_raw"
LOG_PATH = ROOT / "reports" / "pro_records_fetch_log.csv"
LOG_FIELDS = ["name", "slug", "status", "time", "note"]

BASE = "https://api.ufcalendar.com"
KEY_ENV = "UFCAL_API_KEY"
MIN_GAP_S = 7.5             # free plan allows 10 a minute; 7.5 s keeps us at 8
DEFAULT_CAP = 40
RESULTS = ("win", "loss", "draw")   # no-contests are "unknown"/"no_contest" and are left out


# ---------------------------------------------------------------- names
_FOLD = str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ß": "ss",
                       "æ": "ae", "Æ": "AE", "ı": "i", "œ": "oe"})


def plain(name: str) -> str:
    """Lower case, accents removed, punctuation to spaces: 'Jan Błachowicz' -> 'jan blachowicz'."""
    s = unicodedata.normalize("NFKD", str(name or "").translate(_FOLD))
    s = "".join(c for c in s if not unicodedata.combining(c)).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.casefold()).split())


def slugify(name: str) -> str:
    """The API's slug guess and our cache file name: 'Mehemmedeli Osmanli' -> 'mehemmedeli-osmanli'."""
    return plain(name).replace(" ", "-")


def same_opponent(a: str, b: str) -> bool:
    """Same person after lowercasing, removing accents and sorting the words
    ('Kai Tang' == 'Tang Kai'), or the same letters with the spaces taken out
    ('SuYoung You' == 'Su Young You'). No fuzzy matching beyond that."""
    pa, pb = plain(a), plain(b)
    if not pa or not pb:
        return False
    return sorted(pa.split()) == sorted(pb.split()) or pa.replace(" ", "") == pb.replace(" ", "")


# ---------------------------------------------------------------- cleaning
def is_dwcs(row: dict) -> bool:
    """Dana White's Contender Series. The API files these under org 'ufc'."""
    return (str(row.get("event_slug") or "").startswith("ufc-dwcs-")
            or "contender series" in str(row.get("event_name") or "").lower())


def is_tuf_house(row: dict) -> bool:
    """A Ultimate Fighter house fight (filmed for the show, officially an exhibition),
    as opposed to a TUF Finale, which is a real UFC event."""
    name = str(row.get("event_name") or "").lower()
    tuf = "ultimate fighter" in name or re.search(r"\btuf\b", name) is not None
    return tuf and "finale" not in name and not row.get("event_slug")


def is_ufc(row: dict) -> bool:
    """A UFC event bout (not DWCS, not a TUF house fight)."""
    if is_dwcs(row) or is_tuf_house(row):
        return False
    return row.get("org_slug") == "ufc" or str(row.get("event_name") or "").upper().startswith(
        ("UFC", "THE ULTIMATE FIGHTER"))


def clean(raw) -> list[dict]:
    """Pro MMA bouts with a win, loss or draw, oldest first, duplicates removed.

    Dropped: other sports, amateur and exhibition bouts, cancelled, upcoming and
    no-contest/unknown rows. Each bout is flagged `dwcs`, `ufc` or `tuf_house`;
    TUF house fights are kept in the list but summary() leaves them out of counts.

    Dedupe: the same bout if the dates are within 1 day, the result is the same and
    the opponent names match (same_opponent). Never on date and event alone: a
    one-night tournament has several real bouts on one date at one event."""
    rows = raw.get("data", []) if isinstance(raw, dict) else list(raw or [])
    keep = []
    for r in rows:
        if (r.get("sport") != "mma" or r.get("competition_level") != "pro"
                or r.get("status") not in RESULTS or r.get("result") not in RESULTS or not r.get("date")):
            continue
        try:
            day = dt.date.fromisoformat(str(r["date"])[:10])
        except ValueError:
            continue
        keep.append({"date": day, "opponent": r.get("opponent_name") or "", "result": r["result"],
                     "method": r.get("method") or "", "event": r.get("event_name") or "",
                     "dwcs": is_dwcs(r), "ufc": is_ufc(r), "tuf_house": is_tuf_house(r),
                     "native": r.get("source_slug") == "ufcalendar"})
    # The API's own rows first, so when a bout is listed twice they are the copy kept.
    keep.sort(key=lambda b: (not b["native"], b["date"]))
    out: list[dict] = []
    for b in keep:
        if not any(abs((k["date"] - b["date"]).days) <= 1 and k["result"] == b["result"]
                   and same_opponent(k["opponent"], b["opponent"]) for k in out):
            out.append(b)
    return sorted(out, key=lambda b: b["date"])


# ---------------------------------------------------------------- summary
_FINISH = re.compile(r"\b(ko|tko|knockout|submission|sub)\b", re.IGNORECASE)


def is_finish(method: str) -> bool:
    """KO, TKO or submission (not decisions or disqualifications)."""
    return bool(_FINISH.search(str(method or "").replace("/", " ")))


def summary(bouts: list[dict], cutoff: dt.date | None = None, first_ufc: dt.date | None = None) -> dict:
    """Pro record before the UFC: bouts dated before the earliest of `cutoff` (e.g. the
    "Stats as of" date), `first_ufc` (first UFC fight in our data) and the first UFC
    bout in the API data. UFC bouts and TUF house fights are not counted; Contender
    Series bouts are (and are counted separately)."""
    ends = [d for d in (cutoff, first_ufc, min((b["date"] for b in bouts if b["ufc"]), default=None)) if d]
    end = min(ends) if ends else None
    pre = [b for b in bouts if not b["ufc"] and not b["tuf_house"] and (end is None or b["date"] < end)]
    wins = [b for b in pre if b["result"] == "win"]
    losses = sum(b["result"] == "loss" for b in pre)
    draws = sum(b["result"] == "draw" for b in pre)
    finishes = sum(is_finish(b["method"]) for b in wins)
    return {
        "cutoff": end,
        "bouts": len(pre),
        "wins": len(wins), "losses": losses, "draws": draws,
        "record": f"{len(wins)}-{losses}" + (f"-{draws}" if draws else ""),
        "dwcs": sum(b["dwcs"] for b in pre),
        "finishes": finishes,
        "finish_rate": finishes / len(wins) if wins else None,
        "last_date": max((b["date"] for b in pre), default=None),
        "last5": [{"date": b["date"], "opponent": b["opponent"], "result": b["result"],
                   "method": b["method"], "event": b["event"], "dwcs": b["dwcs"]}
                  for b in sorted(pre, key=lambda b: b["date"], reverse=True)[:5]],
    }


# ---------------------------------------------------------------- local cache (no network)
def cache_path(name: str, raw_dir: Path = RAW_DIR) -> Path:
    return Path(raw_dir) / f"{slugify(name)}.json"


def load_cached(name: str, raw_dir: Path = RAW_DIR) -> list[dict] | None:
    """Cleaned bouts for a fighter from the local cache; None if there's no usable file.
    Reads files only: never calls the API."""
    path = cache_path(name, raw_dir)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("data"), list):
        return None
    return clean(raw)


# ---------------------------------------------------------------- fetching (command line only)
STOP_CODES = (401, 403, 429)


class Stop(Exception):
    """A response that means stop at once, with no retry (401, 403, 429, 5xx, network error)."""


def _is_stop(code: int) -> bool:
    return code in STOP_CODES or code >= 500 or code < 0


def http_get(path: str, key: str) -> tuple[int, bytes]:
    """One GET to the API. The key goes only into the request header; it's never printed."""
    req = urllib.request.Request(BASE + path, headers={
        "Authorization": "Bearer " + key, "Accept": "application/json", "User-Agent": "research-client/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception:  # network failure: treated as a stop, like a 5xx
        return -1, b""


class Client:
    """Counts, spaces and logs every request. `get` and `sleep` can be swapped in tests."""

    def __init__(self, cap: int = DEFAULT_CAP, log_path: Path = LOG_PATH, key: str | None = None,
                 get=http_get, sleep=time.sleep, clock=time.time):
        self.cap, self.log_path, self.used = cap, Path(log_path), 0
        self.key = key if key is not None else os.environ.get(KEY_ENV, "")
        self._get, self._sleep, self._clock = get, sleep, clock
        self.last = self._last_logged()

    def _last_logged(self) -> float:
        """Time of the latest request in the log, so separate runs stay 7.5 s apart too."""
        if not self.log_path.is_file():
            return 0.0
        with self.log_path.open(encoding="utf-8", newline="") as f:
            times = [r["time"] for r in csv.DictReader(f) if r.get("status", "").lstrip("-").isdigit()]
        try:
            return dt.datetime.fromisoformat(times[-1]).timestamp() if times else 0.0
        except ValueError:
            return 0.0

    def log(self, name: str, slug: str, status, note: str = "", when: float | None = None) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.is_file()
        with self.log_path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            stamp = dt.datetime.fromtimestamp(when if when is not None else self._clock(), dt.timezone.utc)
            w.writerow({"name": name, "slug": slug, "status": status,
                        "time": stamp.isoformat(timespec="seconds"), "note": note})

    def get(self, path: str, name: str = "", slug: str = "") -> tuple[int, bytes]:
        if not self.key:
            raise Stop(f"{KEY_ENV} is not set")
        if self.used >= self.cap:
            raise Stop(f"request cap of {self.cap} reached")
        wait = self.last + MIN_GAP_S - self._clock()
        if wait > 0:
            self._sleep(wait)
        self.used += 1
        code, body = self._get(path, self.key)
        self.last = self._clock()
        self.log(name, slug or path, code, note=path.split("?")[0], when=self.last)
        if _is_stop(code):
            raise Stop(f"status {code} on {path.split('?')[0]}")
        return code, body

    def usage(self) -> dict | None:
        """/v1/usage -> {'requests_used', 'requests_limit', ...} or None if unreadable."""
        code, body = self.get("/v1/usage", name="(usage)", slug="/v1/usage")
        try:
            return json.loads(body)["data"] if code == 200 else None
        except (ValueError, KeyError, TypeError):
            return None


def _history_ok(code: int, body: bytes) -> bool:
    if code != 200:
        return False
    try:
        return isinstance(json.loads(body).get("data"), list)
    except (ValueError, AttributeError):
        return False


def _search_slug(client: Client, name: str) -> str | None:
    """One search call: the slug of the result whose name matches exactly (after
    plain()), else None. Never picks a near match."""
    code, body = client.get("/v1/fighters?" + urllib.parse.urlencode({"q": name, "limit": 5}),
                            name=name, slug="(search)")
    if code != 200:
        return None
    try:
        results = json.loads(body).get("data") or []
    except (ValueError, AttributeError):
        return None
    hits = [r.get("slug") for r in results if isinstance(r, dict) and plain(r.get("name")) == plain(name)]
    return hits[0] if len(hits) == 1 else None


def fetch_missing(names: list[str], cap: int = DEFAULT_CAP, raw_dir: Path = RAW_DIR,
                  client: Client | None = None) -> dict:
    """Fetch the history of each name that has no cached file.

    Slug guessed from the name; if that fails, at most one search call, then the
    fighter is marked "not found". Stops at once (no retry) on 401, 403, 429, 5xx or
    a network error. Returns {"fetched": [...], "cached": [...], "not_found": [...],
    "skipped": [...], "stopped": reason or None, "requests": n}."""
    client = client or Client(cap=cap)
    raw_dir = Path(raw_dir)
    out = {"fetched": [], "cached": [], "not_found": [], "skipped": [], "stopped": None, "requests": 0}
    todo = []
    for name in dict.fromkeys(names):
        (out["cached"] if cache_path(name, raw_dir).is_file() else todo).append(name)
    try:
        for i, name in enumerate(todo):
            slug = slugify(name)
            code, body = client.get(f"/v1/fighters/{slug}/history", name=name, slug=slug)
            if not _history_ok(code, body):
                found = _search_slug(client, name)
                code, body = ((client.get(f"/v1/fighters/{found}/history", name=name, slug=found))
                              if found else (0, b""))
            if _history_ok(code, body):
                raw_dir.mkdir(parents=True, exist_ok=True)
                cache_path(name, raw_dir).write_bytes(body)
                out["fetched"].append(name)
            else:
                out["not_found"].append(name)
                client.log(name, slug, "not found", note="no history after slug guess and one search")
    except Stop as e:
        out["stopped"] = str(e)
        done = set(out["fetched"]) | set(out["not_found"])
        out["skipped"] = [n for n in todo if n not in done]
    out["requests"] = client.used
    return out


# ---------------------------------------------------------------- Fight card panel (cache only)
MAX_UFC_FIGHTS = 2           # the panel is for fighters with this many UFC fights or fewer
PANEL_LABEL = "Shown for information. Not used in the prediction."


def card_fighters(lines, index, picks: dict, fights, as_of) -> list[dict]:
    """Fighters on a pasted card who get a "Before the UFC" panel: those with
    MAX_UFC_FIGHTS or fewer UFC fights before `as_of` in our data, and names not in our
    data at all. `lines`, `index` and `picks` are as in fight_card.resolve_card.
    Ambiguous names still waiting for a pick are left out. Never calls the API."""
    import pandas as pd
    from src.fight_card import SKIP

    when = pd.Timestamp(as_of)
    out, seen = [], set()
    for line in lines:
        if line.error:
            continue
        for side, query, qualifier in line.sides():
            m = index.match(query, qualifier=qualifier)
            fid = m.fighter_id if m.status == "matched" else (picks or {}).get((line.number, side))
            if fid and fid != SKIP:
                mine = fights[(fights["r_id"] == fid) | (fights["b_id"] == fid)]
                n = int((mine["date"] < when).sum())
                if n > MAX_UFC_FIGHTS or fid in seen:
                    continue
                seen.add(fid)
                first = mine["date"].min()
                out.append({"name": str(index.names[fid]), "query": query, "in_data": True, "ufc_fights": n,
                            "first_ufc": None if pd.isna(first) else first.date()})
            elif m.status in ("not_found", "debut") and plain(query) not in seen:
                seen.add(plain(query))
                out.append({"name": query, "query": query, "in_data": False, "ufc_fights": 0, "first_ufc": None,
                            "debut": m.status == "debut"})
    return out


def panel(fighter: dict, as_of, raw_dir: Path = RAW_DIR) -> dict | None:
    """Panel contents for one card_fighters() entry, or None if the fighter isn't in the
    local cache (then the app shows nothing extra)."""
    bouts = load_cached(fighter["name"], raw_dir)
    if bouts is None and fighter.get("query"):
        bouts = load_cached(fighter["query"], raw_dir)
    if bouts is None:
        return None
    when = as_of.date() if isinstance(as_of, dt.datetime) else as_of
    s = summary(bouts, cutoff=when, first_ufc=fighter.get("first_ufc"))
    rate = "n/a" if s["finish_rate"] is None else f"{s['finish_rate']:.0%} ({s['finishes']} of {s['wins']} wins)"
    facts = [f"**Pro record before the UFC:** {s['record']}",
             f"**Finish rate:** {rate}",
             "**Contender Series:** " + (f"yes ({s['dwcs']} bout{'s' if s['dwcs'] != 1 else ''})" if s["dwcs"] else "no"),
             "**Last bout:** " + (f"{s['last_date']:%d %b %Y}" if s["last_date"] else "none")]
    rows = [{"Date": f"{b['date']:%d %b %Y}", "Opponent": b["opponent"], "Result": b["result"].capitalize(),
             "Method": b["method"], "Event": b["event"] + (" (DWCS)" if b["dwcs"] and "contender" not in
                                                          b["event"].lower() else "")}
            for b in s["last5"]]
    where = ("no UFC fight in our data" if fighter.get("debut") else "not in our data" if not fighter["in_data"]
             else f"{fighter['ufc_fights']} UFC fight{'s' if fighter['ufc_fights'] != 1 else ''} in our data")
    return {"title": f"Before the UFC: {fighter['name']} · {s['record']} ({where})",
            "facts": facts, "rows": rows, "summary": s}

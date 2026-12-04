"""Tests for the pre-UFC records panel (src/pro_records.py, src/fetch_card_records.py).

No network: every API call goes to a fake. Temporary folders only.
"""

import csv
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from src import fight_card as fc
from src import pro_records as pr
from src import fetch_card_records as fcr

ROOT = Path(__file__).resolve().parent.parent


def row(date, opp, result, *, status=None, level="pro", sport="mma", event="Regional FC 1",
        slug=None, org=None, method="TKO · Punches", source="public-records"):
    return {"date": date, "opponent_name": opp, "result": result, "status": status or result,
            "competition_level": level, "sport": sport, "event_name": event, "event_slug": slug,
            "org_slug": org, "method": method, "source_slug": source}


# A hand-made history with every case the cleaning rules cover.
FIXTURE = {"data": [
    row("2019-05-04", "Early Opponent", "loss", method="Decision · Unanimous"),
    row("2019-08-10", "Drew Even", "draw", method="Decision · Split"),
    # one-night tournament: three real bouts, same date and event, different opponents
    row("2022-11-16", "Erbol Zholdoshbekov", "win", event="WEF Selection 42"),
    row("2022-11-16", "Omurbek Toktoali", "win", event="WEF Selection 42", method="Submission · Armbar"),
    row("2022-11-16", "Kyyalbek Keldibay", "win", event="WEF Selection 42", method="Decision · Unanimous"),
    # the same bout twice, names in reversed order, dates a day apart (native copy kept)
    row("2025-01-10", "Kai Tang", "win", event="ONE Fight Night 27"),
    row("2025-01-11", "Tang Kai", "win", event="ONE Fight Night 27: Tang vs X", source="ufcalendar",
        method="TKO"),
    # an old TUF house fight labelled pro: flagged and left out of counts
    row("2025-06-05", "House Mate", "win", event="The Ultimate Fighter Season 12"),
    # no-contests: never counted
    row("2025-07-01", "Nc Opponent", None, status="unknown", method="No Contest"),
    row("2025-07-02", "Nc Two", "no_contest", status="no_contest"),
    # noise
    row("2025-08-01", "Cancelled Guy", "cancelled", method=None),
    row("2025-08-02", "Amateur Guy", "win", level="amateur"),
    row("2025-08-03", "Exhibition Guy", "win", level="exhibition"),
    row("2025-08-04", "Kick Boxer", "win", sport="kickboxing"),
    # Contender Series: org 'ufc' but a dwcs event slug; counted as pre-UFC
    row("2026-09-15", "Ednilson Santos", "win", event="Dana White's Contender Series 92",
        slug="ufc-dwcs-92-2026-09-15", org="ufc", source="ufcalendar", method="KO (punch)"),
    # the UFC debut, then an upcoming bout
    row("2026-10-20", "Ufc Debut Opp", "loss", event="UFC Fight Night: A vs B", slug="ufc-fight-night-2026-10-20",
        org="ufc", source="ufcalendar", method="Decision - Unanimous"),
    {**row("2026-12-05", "Next Opp", None, status="upcoming", org="ufc", slug="ufc-fn"), "result": None},
]}


@pytest.fixture
def bouts():
    return pr.clean(FIXTURE)


# ------------------------------------------------------------------ names
@pytest.mark.parametrize("a,b,same", [
    ("Kai Tang", "Tang Kai", True),
    ("Ho Taek Oh", "Oh Ho Taek", True),
    ("Jan Błachowicz", "Jan Blachowicz", True),
    ("Michał Oleksiejczuk", "Michal Oleksiejczuk", True),
    ("SuYoung You", "Su Young You", True),
    ("José  Aldo", "jose aldo", True),
    ("Erbol Zholdoshbekov", "Omurbek Toktoali", False),
    ("James Reese", "JP Reese", False),          # a known miss: no fuzzy matching
    ("", "", False),
])
def test_same_opponent(a, b, same):
    assert pr.same_opponent(a, b) is same


def test_slugify():
    assert pr.slugify("Mehemmedeli Osmanli") == "mehemmedeli-osmanli"
    assert pr.slugify("  Jan  Błachowicz ") == "jan-blachowicz"
    assert pr.slugify("Marc-André Barriault") == "marc-andre-barriault"


# ------------------------------------------------------------------ cleaning
def test_clean_keeps_only_completed_pro_mma(bouts):
    opponents = [b["opponent"] for b in bouts]
    for gone in ("Nc Opponent", "Nc Two", "Cancelled Guy", "Amateur Guy", "Exhibition Guy",
                 "Kick Boxer", "Next Opp"):
        assert gone not in opponents
    assert all(b["result"] in ("win", "loss", "draw") for b in bouts)
    assert [b["date"] for b in bouts] == sorted(b["date"] for b in bouts)


def test_reversed_name_duplicate_is_one_bout_and_native_copy_kept(bouts):
    tang = [b for b in bouts if pr.same_opponent(b["opponent"], "Kai Tang")]
    assert len(tang) == 1
    assert tang[0]["opponent"] == "Tang Kai" and tang[0]["date"] == dt.date(2025, 1, 11)


def test_one_night_tournament_keeps_every_bout(bouts):
    assert sum(b["event"] == "WEF Selection 42" for b in bouts) == 3


def test_flags(bouts):
    by = {b["opponent"]: b for b in bouts}
    assert by["House Mate"]["tuf_house"] and not by["House Mate"]["ufc"]
    assert by["Ednilson Santos"]["dwcs"] and not by["Ednilson Santos"]["ufc"]
    assert by["Ufc Debut Opp"]["ufc"] and not by["Ufc Debut Opp"]["dwcs"]


def test_tuf_finale_is_a_ufc_event_not_a_house_fight():
    finale = row("2010-12-04", "X", "loss", event="The Ultimate Fighter: Team GSP vs Team Koscheck Finale",
                 slug="ufc-2010-12-04", org="ufc", source="ufcalendar")
    assert pr.is_ufc(finale) and not pr.is_tuf_house(finale)


def test_dedupe_needs_same_result():
    raw = {"data": [row("2020-01-01", "Al Bo", "win"), row("2020-01-02", "Bo Al", "loss")]}
    assert len(pr.clean(raw)) == 2


def test_clean_accepts_list_and_ignores_bad_dates():
    assert len(pr.clean([row("2020-01-01", "A B", "win"), row("not a date", "C D", "win")])) == 1


# ------------------------------------------------------------------ summary
def test_summary_counts_pre_ufc_only(bouts):
    s = pr.summary(bouts, cutoff=dt.date(2026, 12, 5))
    # before the UFC debut (2026-10-20): 1 loss, 1 draw, 3 tournament wins, Tang, DWCS.
    # Not counted: the TUF house fight, the UFC debut, no-contests.
    assert s["cutoff"] == dt.date(2026, 10, 20)
    assert s["record"] == "5-1-1" and s["bouts"] == 7
    assert s["dwcs"] == 1
    assert s["finishes"] == 4                     # 2 TKO, 1 submission, 1 KO; 1 decision win
    assert s["finish_rate"] == pytest.approx(4 / 5)
    assert s["last_date"] == dt.date(2026, 9, 15)
    last = [b["opponent"] for b in s["last5"]]          # newest first
    assert last[:2] == ["Ednilson Santos", "Tang Kai"]
    assert sorted(last[2:]) == ["Erbol Zholdoshbekov", "Kyyalbek Keldibay", "Omurbek Toktoali"]
    assert s["last5"][0]["dwcs"]
    assert set(s["last5"][0]) == {"date", "opponent", "result", "method", "event", "dwcs"}


def test_summary_respects_as_of_and_our_first_ufc(bouts):
    # "Stats as of" before the DWCS bout: it isn't shown (no hindsight).
    s = pr.summary(bouts, cutoff=dt.date(2026, 1, 1))
    assert s["dwcs"] == 0 and s["record"] == "4-1-1"
    # Our data's first UFC fight earlier than the API's: it wins.
    s = pr.summary(bouts, first_ufc=dt.date(2022, 1, 1))
    assert s["record"] == "0-1-1" and s["finish_rate"] is None


def test_summary_of_nothing():
    s = pr.summary([])
    assert s["record"] == "0-0" and s["last_date"] is None and s["last5"] == []


@pytest.mark.parametrize("method,finish", [
    ("KO/TKO", True), ("TKO · Punches", True), ("KO (punch)", True), ("Knockout", True),
    ("Submission · Rear Naked Choke", True), ("SUB", True), ("TKO - Doctor's Stoppage", True),
    ("Decision - Unanimous", False), ("DQ", False), ("Disqualification", False), ("", False), (None, False),
])
def test_is_finish(method, finish):
    assert pr.is_finish(method) is finish


# ------------------------------------------------------------------ fake API
class FakeAPI:
    """Answers by path; records every call. The key must arrive but is never echoed."""

    def __init__(self, answers):
        self.answers, self.calls, self.now = answers, [], 1_000_000.0
        self.slept = []

    def get(self, path, key):
        assert key == "secret-key"
        self.calls.append(path)
        for prefix, answer in self.answers.items():
            if path.startswith(prefix):
                return answer(path) if callable(answer) else answer
        return 404, b'{"error":"not_found"}'

    def sleep(self, s):
        self.slept.append(s)
        self.now += s

    def clock(self):
        self.now += 0.01
        return self.now


def client_for(api, tmp_path, cap=40, key="secret-key"):
    return pr.Client(cap=cap, log_path=tmp_path / "log.csv", key=key, get=api.get, sleep=api.sleep,
                     clock=api.clock)


HIST = json.dumps(FIXTURE).encode()


def read_log(tmp_path):
    with (tmp_path / "log.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_fetch_skips_cached_and_saves_new(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "have-one.json").write_text('{"data": []}', encoding="utf-8")
    api = FakeAPI({"/v1/fighters/new-guy/history": (200, HIST)})
    out = pr.fetch_missing(["Have One", "New Guy"], raw_dir=raw, client=client_for(api, tmp_path))
    assert out["cached"] == ["Have One"] and out["fetched"] == ["New Guy"]
    assert api.calls == ["/v1/fighters/new-guy/history"]
    assert pr.load_cached("New Guy", raw)[0]["opponent"] == "Early Opponent"
    log = read_log(tmp_path)
    assert list(log[0]) == pr.LOG_FIELDS and log[0]["status"] == "200" and log[0]["slug"] == "new-guy"
    assert "secret-key" not in (tmp_path / "log.csv").read_text(encoding="utf-8")


def test_slug_miss_spends_one_search_then_uses_its_slug(tmp_path):
    search = json.dumps({"data": [{"slug": "j-doe-2", "name": "John Doe"},
                                  {"slug": "jon-dough", "name": "Jon Dough"}]}).encode()
    api = FakeAPI({"/v1/fighters?": (200, search), "/v1/fighters/j-doe-2/history": (200, HIST)})
    out = pr.fetch_missing(["John Doe"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path))
    assert out["fetched"] == ["John Doe"]
    assert api.calls == ["/v1/fighters/john-doe/history", "/v1/fighters?q=John+Doe&limit=5",
                         "/v1/fighters/j-doe-2/history"]
    assert (tmp_path / "raw" / "john-doe.json").is_file()     # cached under the name, not the API slug


def test_no_exact_search_match_is_not_found_after_one_search(tmp_path):
    search = json.dumps({"data": [{"slug": "johnny-doe", "name": "Johnny Doe"}]}).encode()
    api = FakeAPI({"/v1/fighters?": (200, search)})
    out = pr.fetch_missing(["John Doe", "Ann Other"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path))
    assert out["not_found"] == ["John Doe", "Ann Other"]
    assert len(api.calls) == 4                                  # 2 per fighter: guess + one search
    assert [r["status"] for r in read_log(tmp_path)].count("not found") == 2


@pytest.mark.parametrize("code", [429, 401, 403, 500, 503])
def test_stop_codes_stop_at_once_without_retry(tmp_path, code):
    api = FakeAPI({"/v1/fighters/b-b/history": (code, b"{}"), "/v1/fighters/": (200, HIST)})
    out = pr.fetch_missing(["A A", "B B", "C C"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path))
    assert out["fetched"] == ["A A"] and out["skipped"] == ["B B", "C C"]
    assert str(code) in out["stopped"]
    assert api.calls == ["/v1/fighters/a-a/history", "/v1/fighters/b-b/history"]   # no retry, no search


def test_cap_is_hard(tmp_path):
    api = FakeAPI({"/v1/fighters/": (200, HIST)})
    out = pr.fetch_missing([f"F{i} X" for i in range(5)], raw_dir=tmp_path / "raw",
                           client=client_for(api, tmp_path, cap=3))
    assert len(api.calls) == 3 and out["requests"] == 3 and "cap" in out["stopped"]


def test_requests_are_spaced(tmp_path):
    api = FakeAPI({"/v1/fighters/": (200, HIST)})
    pr.fetch_missing(["A A", "B B", "C C"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path))
    assert len(api.slept) == 2 and all(s >= 7 for s in api.slept)


def test_spacing_carries_over_from_the_log(tmp_path):
    api = FakeAPI({"/v1/fighters/": (200, HIST)})
    pr.fetch_missing(["A A"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path))
    api.now = pr.dt.datetime.fromisoformat(read_log(tmp_path)[-1]["time"]).timestamp() + 2
    pr.fetch_missing(["B B"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path))
    assert api.slept and api.slept[-1] >= 5


def test_missing_key_makes_no_request(tmp_path):
    api = FakeAPI({})
    out = pr.fetch_missing(["A A"], raw_dir=tmp_path / "raw", client=client_for(api, tmp_path, key=""))
    assert api.calls == [] and "UFCAL_API_KEY" in out["stopped"]


# ------------------------------------------------------------------ command line
@pytest.fixture
def tiny_data():
    fighters = pd.DataFrame({"fighter_id": ["v", "n", "o"], "name": ["Vet Eran", "New Bie", "One Fight"]})
    fights = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"]),
                           "r_id": ["v", "v", "v", "o"], "b_id": ["x", "y", "z", "q"]})
    return fights, fighters


def usage(used, limit=100):
    return 200, json.dumps({"data": {"requests_used": used, "requests_limit": limit}}).encode()


def test_cli_fetches_only_short_records_and_reports(tmp_path, tiny_data, capsys):
    api = FakeAPI({"/v1/usage": usage(34), "/v1/fighters/": (200, HIST)})
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "one-fight.json").write_text('{"data": []}', encoding="utf-8")
    code = fcr.main(["Vet Eran", "New Bie", "One Fight", "Not Indata"], client=client_for(api, tmp_path),
                    raw_dir=raw, data=tiny_data)
    out = capsys.readouterr().out
    assert code == 0
    assert api.calls == ["/v1/usage", "/v1/fighters/new-bie/history", "/v1/fighters/not-indata/history"]
    assert "skip  Vet Eran" in out and "have  One Fight" in out
    # usage said 34 used (that call included), so 66 left; 2 history calls after it -> 64
    assert "Requests used: 3. About 64 left" in out
    assert "secret-key" not in out


def test_cli_stops_when_fewer_than_50_left(tmp_path, tiny_data, capsys):
    api = FakeAPI({"/v1/usage": usage(51)})
    assert fcr.main(["New Bie"], client=client_for(api, tmp_path), raw_dir=tmp_path, data=tiny_data) == 2
    assert api.calls == ["/v1/usage"] and "fewer than 50" in capsys.readouterr().out


def test_cli_makes_no_request_when_nothing_is_missing(tmp_path, tiny_data, capsys):
    api = FakeAPI({})
    assert fcr.main(["Vet Eran"], client=client_for(api, tmp_path), raw_dir=tmp_path, data=tiny_data) == 0
    assert api.calls == [] and "Requests used: 0" in capsys.readouterr().out


def test_cli_usage_at_end(tmp_path, tiny_data, capsys):
    calls = iter([usage(34), usage(36)])
    api = FakeAPI({"/v1/usage": lambda p: next(calls), "/v1/fighters/": (200, HIST)})
    fcr.main(["New Bie", "--usage-at-end"], client=client_for(api, tmp_path), raw_dir=tmp_path / "r",
             data=tiny_data)
    assert "now says 36 of 100 used, 64 left" in capsys.readouterr().out


# ------------------------------------------------------------------ card panel (cache only)
def test_card_fighters_and_panel(tmp_path, tiny_data):
    fights, fighters = tiny_data
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("new-bie", "zed-nobody", "vet-eran"):
        (raw / f"{name}.json").write_text(json.dumps(FIXTURE), encoding="utf-8")
    lines = fc.parse_card("Vet Eran vs New Bie\nZed Nobody vs One Fight")
    index = fc.NameIndex(fighters)
    got = pr.card_fighters(lines, index, {}, fights, dt.date(2026, 12, 5))
    assert [(g["name"], g["in_data"], g["ufc_fights"]) for g in got] == [
        ("New Bie", True, 0), ("Zed Nobody", False, 0), ("One Fight", True, 1)]   # Vet Eran: 3 fights
    p = pr.panel(got[1], dt.date(2026, 12, 5), raw)
    assert p["title"] == "Before the UFC: Zed Nobody · 5-1-1 (not in our data)"
    assert "**Contender Series:** yes (1 bout)" in p["facts"] and "**Finish rate:** 80% (4 of 5 wins)" in p["facts"]
    assert len(p["rows"]) == 5 and p["rows"][0]["Date"] == "15 Sep 2026"
    assert pr.panel(got[2], dt.date(2026, 12, 5), raw) is None          # not cached: nothing shown


def test_card_fighters_skip_and_unpicked(tiny_data):
    fights, fighters = tiny_data
    lines = fc.parse_card("New Bie vs Zed Nobody")
    index = fc.NameIndex(fighters)
    # a not-found name the user chose to skip still gets a panel; a picked fighter is used instead
    assert [g["name"] for g in pr.card_fighters(lines, index, {(1, "B"): fc.SKIP}, fights, "2026-12-05")] == [
        "New Bie", "Zed Nobody"]
    assert [g["name"] for g in pr.card_fighters(lines, index, {(1, "B"): "o"}, fights, "2026-12-05")] == [
        "New Bie", "One Fight"]


def test_app_never_calls_the_api_and_model_code_ignores_records():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for banned in ("fetch_missing", "Client(", "urlopen", "http_get", "fetch_card_records"):
        assert banned not in app
    for mod in ("fight_card", "predict", "features", "train", "evaluate", "method", "uncertainty"):
        assert "pro_records" not in (ROOT / "src" / f"{mod}.py").read_text(encoding="utf-8")


def test_raw_cache_is_git_ignored():
    # Either the folder itself or the whole data/ folder must be ignored (the API terms
    # forbid redistributing the raw responses).
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/pro_history_raw/" in lines or "data/" in lines


# ------------------------------------------------------------------ the app, on real data
@pytest.mark.needs_data
@pytest.mark.slow
def test_app_shows_panel_without_changing_predictions(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.features import load_processed

    fights, fighters = load_processed()
    as_of = fights["date"].max()
    names = fighters.set_index("fighter_id")["name"]
    count = pd.concat([fights.loc[fights["date"] < as_of, "r_id"],
                       fights.loc[fights["date"] < as_of, "b_id"]]).value_counts()
    unique = names[~names.duplicated(keep=False)]
    one = next(n for f, n in unique.items() if count.get(f, 0) == 1)
    vets = [n for f, n in unique.items() if count.get(f, 0) > 10][:2]
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in (one, vets[0], "Zed Nobodyovich"):
        (raw / f"{pr.slugify(n)}.json").write_text(json.dumps(FIXTURE), encoding="utf-8")
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "j.csv"))
    card = f"{one} vs {vets[0]}\n{vets[1]} vs Zed Nobodyovich"

    def run(cache):
        monkeypatch.setenv("UFC_PRO_HISTORY_DIR", str(cache))
        at = AppTest.from_file("../app.py", default_timeout=180).run()
        next(t for t in at.text_area if t.label == "Matchups, one per line").set_value(card).run()
        next(d for d in at.date_input if d.key == "card_as_of").set_value(as_of.date()).run()
        assert not at.exception, at.exception
        return at

    at = run(raw)
    titles = [e.label for e in at.expander if e.label.startswith("Before the UFC")]
    # One panel per short-record fighter, none for the veteran. The first fighter's record
    # depends on their real UFC debut date (the cut-off), so only its frame is checked.
    assert len(titles) == 2
    assert titles[0].startswith(f"Before the UFC: {one} · ") and titles[0].endswith("(1 UFC fight in our data)")
    assert titles[1] == "Before the UFC: Zed Nobodyovich · 5-1-1 (not in our data)"
    assert any(c.value == pr.PANEL_LABEL for c in at.caption)
    # the not-in-data fighter keeps the existing behaviour: a name to resolve, no prediction
    assert any("need attention" in w.value for w in at.warning)

    # Skip the unknown fight, then compare the predictions with and without the cache.
    def predicted(at):
        next(s for s in at.selectbox if s.label.startswith('Line 2, "Zed Nobodyovich"')).set_value(fc.SKIP).run()
        return next(d for d in at.dataframe if "Pick" in d.value.columns).value

    with_panel = predicted(at)
    empty = tmp_path / "empty"
    empty.mkdir()
    without = predicted(run(empty))
    assert not [e for e in run(empty).expander if e.label.startswith("Before the UFC")]
    pd.testing.assert_frame_equal(with_panel, without)

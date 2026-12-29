"""Card pipeline (src/run_card.py).

Unit tests use small hand-made tables and stand-ins for the roster and the model, so
they run without the fight data (and in CI). The last test (needs_data) checks that the
pipeline gives exactly the app's numbers for the same card and "Stats as of" date.
"""

import datetime as dt
import http.client
import io
import json
import re
import socket
import urllib.request

import numpy as np
import pandas as pd
import pytest

from src import fight_card as fc
from src import journal
from src import pro_records as pr
from src import run_card as rc

AS_OF = dt.date(2030, 3, 1)
FIGHT_DATE = dt.date(2030, 3, 2)
# A made-up key, built in pieces so no scanner mistakes this file for a real secret.
FAKE_VALUE = "zz" + "Q9" * 12 + "kx"


# ------------------------------------------------------------------ a small world
def fights_table():
    rows = [("2029-01-01", "a1", "b1", "a1"), ("2029-02-01", "c1", "d1", "d1"), ("2029-03-01", "a1", "c1", "c1"),
            ("2029-04-01", "s1", "b1", "s1"), ("2029-05-01", "s2", "d1", "d1"),
            ("2030-03-02", "n1", "b1", "n1")]           # Nia New's first UFC fight is after "Stats as of"
    return pd.DataFrame({"date": pd.to_datetime([r[0] for r in rows]), "r_id": [r[1] for r in rows],
                         "b_id": [r[2] for r in rows], "winner_id": [r[3] for r in rows],
                         "event_id": [f"e{i}" for i in range(len(rows))], "event_name": "UFC Test",
                         "title_fight": 0})


FIGHTERS = pd.DataFrame({"fighter_id": ["a1", "b1", "c1", "d1", "s1", "s2", "n1"],
                         "name": ["Ann Lee", "Bea Kim", "Cat Ruiz", "Dee Moss", "Sam Silva", "Sam Silva",
                                  "Nia New"]})


def people(as_of):
    """Stand-in for roster(): fighters with a fight before as_of, with the columns used."""
    f = fights_table()
    f = f[f["date"] < pd.Timestamp(as_of)]
    ids = sorted(set(f["r_id"]) | set(f["b_id"]))
    names = FIGHTERS.set_index("fighter_id")["name"]
    last = pd.concat([f[["date", "r_id"]].rename(columns={"r_id": "id"}),
                      f[["date", "b_id"]].rename(columns={"b_id": "id"})]).groupby("id")["date"].max()
    out = pd.DataFrame({"name": names[ids].to_numpy(), "label": [f"{names[i]}  ·  id {i}" for i in ids],
                        "height": 70.0, "reach": [np.nan if i == "c1" else 72.0 for i in ids],
                        "last_fight": last[ids].to_numpy()}, index=pd.Index(ids, name="fighter_id"))
    return out


class Model:
    """Stand-in for the app's predict_fight(): A always 60%. Records every call."""

    def __init__(self):
        self.calls = []

    def __call__(self, people, a_id, b_id, as_of, number):
        self.calls.append((a_id, b_id))
        a, b = people.loc[a_id], people.loc[b_id]
        return {"Fight #": number, "Fighter A": a["name"], "Fighter B": b["name"], "A win chance": 0.6,
                "B win chance": 0.4, "Range (A / B)": "", "Pick": a["name"], "Confidence": fc.confidence(0.6),
                "Goes the distance": np.nan, "Flags": ""}


def refuse_client():
    raise AssertionError("no API client may be made without --fetch-records")


@pytest.fixture
def ctx(tmp_path):
    return rc.Context(
        fights=fights_table(), fighters=FIGHTERS, index=fc.NameIndex(FIGHTERS, no_ufc_fights=["Cara Debut"]),
        track={"wf": {"first_test_date": "2022-01-15", "last_test_date": "2029-12-31", "accuracy": 0.63,
                      "fights": 100}, "tiers": None},
        pro_dir=tmp_path / "pro", roster=people, predict=Model(), make_client=refuse_client)


@pytest.fixture(autouse=True)
def journal_file(tmp_path, monkeypatch):
    path = tmp_path / "journal" / "predictions.csv"
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    monkeypatch.delenv(pr.KEY_ENV, raising=False)
    return path


class Terminal(io.StringIO):
    def isatty(self):
        return True


def run_main(ctx, tmp_path, card, *extra, stdin=None, card_from_stdin=False, answers=()):
    """main() with the card in a file (or on stdin); returns (exit code, everything said
    and asked). `answers` are typed at the YES prompt, in order; any other prompt fails."""
    said, answers = [], list(answers)

    def ask(question):
        said.append(question)
        if not answers:
            raise AssertionError(f"asked {question!r} when no answer was expected")
        return answers.pop(0)

    path = tmp_path / "card.txt"
    path.write_text(card, encoding="utf-8")
    argv = ["--card", "-" if card_from_stdin else str(path), "--event", "UFC Test 1",
            "--fight-date", f"{FIGHT_DATE:%Y-%m-%d}", "--out", str(tmp_path / "out"), *extra]
    return rc.main(argv, ctx=ctx, stdin=stdin, ask=ask, say=said.append), said


def read_log(tmp_path):
    return json.loads((tmp_path / "out" / "ufc-test-1_2030-03-02_log.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ parsing
def test_card_formats_and_unreadable_lines(ctx, tmp_path):
    card = "Ann Lee vs Bea Kim\n\n  cat ruiz   VS.  DEE MOSS \nAnn Lee v. Dee Moss\njust a name\nA vs B vs C\n"
    code, said = run_main(ctx, tmp_path, card)
    assert code == 0
    log = read_log(tmp_path)
    assert log["counts"] == {"lines": 5, "predicted": 3, "no_prediction": 0, "needs_a_human": 2}
    assert ctx.predict.calls == [("a1", "b1"), ("c1", "d1"), ("a1", "d1")]
    assert [s["line"] for s in log["skipped"]] == [5, 6]
    assert all("can't read this line" in s["why"] for s in log["skipped"])
    assert log["as_of"] == "2030-03-01"                         # the day before the fight date
    md = (tmp_path / "out" / "ufc-test-1_2030-03-02.md").read_text(encoding="utf-8")
    assert "| 3 | Cat Ruiz vs Dee Moss |" in md and "Cat Ruiz: reach unknown" in md
    assert (tmp_path / "out" / "ufc-test-1_2030-03-02.html").read_text(encoding="utf-8").startswith("<!doctype html>")


def test_card_from_stdin_and_explicit_as_of(ctx, tmp_path):
    code, said = run_main(ctx, tmp_path, "", "--as-of", "2029-03-15", stdin=io.StringIO("Ann Lee vs Bea Kim\n"),
                          card_from_stdin=True)
    assert code == 0 and read_log(tmp_path)["as_of"] == "2029-03-15"
    assert any(s.startswith("UFC Test 1, 02 Mar 2030 (stats as of 15 Mar 2029)") for s in said)


def test_empty_card_and_bad_dates(ctx, tmp_path):
    assert run_main(ctx, tmp_path, "\n  \n")[0] == 1
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        rc.parse_args(["--card", "x", "--event", "E", "--fight-date", "2030-03-02", "--as-of", "2030-03-03"])
    assert rc.file_stem("UFC 330: Pereira vs. Ankalaev ", dt.date(2026, 12, 20)) == \
        "ufc-330-pereira-vs-ankalaev_2026-12-20"


# ------------------------------------------------------------------ never guessing
def test_unknown_and_ambiguous_names_are_never_guessed(ctx, tmp_path):
    card = "Ann Le vs Bea Kim\nSam Silva vs Dee Moss\nAnn Lee vs Ann Lee\nAnn Lee vs Bea Kim\n"
    run_main(ctx, tmp_path, card)
    assert ctx.predict.calls == [("a1", "b1")]                  # only the exactly matched line 4
    r = rc.run(card, "E", FIGHT_DATE, ctx)
    human = {x["line"]: x for x in r["needs_human"]}
    assert sorted(human) == [1, 2, 3]
    assert human[1]["names"] == [{"name": "Ann Le", "why": "not found",
                                  "did_you_mean": ["Ann Lee  ·  id a1"]}]
    assert human[2]["names"][0]["why"] == "more than one fighter has this name"
    assert human[2]["names"][0]["did_you_mean"] == ["Sam Silva  ·  id s1", "Sam Silva  ·  id s2"]
    assert human[3]["why"] == "same fighter on both sides"
    assert list(r["table"]["Fight #"]) == [4]


# ------------------------------------------------------------------ shared names: [qualifier]
@pytest.fixture
def class_ctx(ctx):
    """ctx, with the name index also given the fights' weight classes: s1 last fought at
    welterweight, s2 at flyweight."""
    fights = fights_table().assign(weight_class=["Lightweight", "Lightweight", "Lightweight", "Welterweight",
                                                 "Flyweight", "Lightweight"])
    ctx.index = fc.NameIndex(FIGHTERS, no_ufc_fights=["Cara Debut"], fights=fights)
    return ctx


def test_a_qualifier_settles_a_shared_name_and_the_journal_gets_the_plain_name(class_ctx, tmp_path, journal_file):
    card = "Sam Silva [Flyweight] vs Ann Lee\nSam Silva [id:s1] vs Dee Moss\n"
    code, said = run_main(class_ctx, tmp_path, card, "--save-to-journal", stdin=Terminal(), answers=["YES"])
    assert code == 0 and class_ctx.predict.calls == [("s2", "a1"), ("s1", "d1")]
    assert read_log(tmp_path)["counts"]["needs_a_human"] == 0
    assert "  will save: Sam Silva vs Ann Lee: pick Sam Silva 60%, fight date 2030-03-02" in said
    log = journal.load(journal_file)
    assert sorted(log["fighter_a"]) == ["Sam Silva", "Sam Silva"]
    assert not any("[" in str(v) for v in pd.concat([log["fighter_a"], log["fighter_b"]]))


def test_unsettled_qualifiers_need_a_human_with_the_text_to_type(class_ctx, tmp_path):
    card = ("Sam Silva [Heavyweight] vs Ann Lee\nAnn Lee [Flyweight] vs Bea Kim\nSam Silva vs Dee Moss\n"
            "Cat Ruiz [lightweight] vs Dee Moss\n")
    code, said = run_main(class_ctx, tmp_path, card)
    assert class_ctx.predict.calls == [("c1", "d1")]           # only the line whose qualifier agrees
    r = rc.run(card, "E", FIGHT_DATE, class_ctx)
    human = {x["line"]: x["names"] for x in r["needs_human"]}
    assert sorted(human) == [1, 2, 3]
    assert human[1][0]["name"] == "Sam Silva [Heavyweight]" and "[Heavyweight] fits neither" in human[1][0]["why"]
    assert human[2][0]["why"].startswith("[Flyweight] doesn't fit the only fighter with this name: "
                                         "their latest UFC fight was at Lightweight")
    assert human[3][0]["why"] == "more than one fighter has this name"
    want = [("Sam Silva [Welterweight]", "1-0, last fought 2029"), ("Sam Silva [Flyweight]", "0-1, last fought 2029")]
    assert human[1][0]["type_one_of"] == human[3][0]["type_one_of"] == want
    assert human[2][0]["type_one_of"] == [("Ann Lee [Lightweight]", "1-1, last fought 2029")]
    md = (tmp_path / "out" / "ufc-test-1_2030-03-02.md").read_text(encoding="utf-8")
    assert "      - `Sam Silva [Flyweight]` (0-1, last fought 2029)" in md
    assert "      - `Ann Lee [Lightweight]` (1-1, last fought 2029)" in md
    assert '  for "Sam Silva" type: Sam Silva [Welterweight] (1-0, last fought 2029)' in said


# ------------------------------------------------------------------ debuts
def test_debut_and_no_history_get_no_prediction(ctx, tmp_path):
    card = "Cara Debut vs Ann Lee\nNia New vs Bea Kim\nCat Ruiz vs Dee Moss\n"
    run_main(ctx, tmp_path, card)
    assert ctx.predict.calls == [("c1", "d1")]
    log = read_log(tmp_path)
    assert log["counts"]["no_prediction"] == 2 and log["counts"]["needs_a_human"] == 0
    whys = {s["line"]: s["why"] for s in log["skipped"]}
    assert whys == {1: f"{fc.UFC_DEBUT} (Cara Debut)", 2: f"{fc.NO_HISTORY} (Nia New)"}


def test_cached_before_the_ufc_panel_says_it_is_not_used(ctx, tmp_path):
    ctx.pro_dir.mkdir()
    bout = {"sport": "mma", "competition_level": "pro", "status": "win", "result": "win", "date": "2027-05-01",
            "opponent_name": "Old Foe", "method": "KO", "event_name": "Local 1"}
    pr.cache_path("Cara Debut", ctx.pro_dir).write_text(json.dumps({"data": [bout]}), encoding="utf-8")
    run_main(ctx, tmp_path, "Cara Debut vs Ann Lee\n")
    md = (tmp_path / "out" / "ufc-test-1_2030-03-02.md").read_text(encoding="utf-8")
    assert "Before the UFC: Cara Debut · 1-0" in md
    assert md.count(pr.PANEL_LABEL) >= 2                        # the section and the panel itself


# ------------------------------------------------------------------ no network by default
def test_no_network_without_fetch_records(ctx, tmp_path, monkeypatch):
    def blocked(*a, **k):
        raise AssertionError("network access attempted")
    for target, name in ((socket.socket, "connect"), (socket, "create_connection"), (urllib.request, "urlopen"),
                         (http.client.HTTPConnection, "connect"), (pr, "http_get")):
        monkeypatch.setattr(target, name, blocked)
    monkeypatch.setattr(pr, "Client", lambda *a, **k: blocked())
    monkeypatch.setenv(pr.KEY_ENV, FAKE_VALUE)                  # even with a key set
    code, _ = run_main(ctx, tmp_path, "Cara Debut vs Ann Lee\nNia New vs Bea Kim\nCat Ruiz vs Dee Moss\n")
    assert code == 0
    log = read_log(tmp_path)
    assert log["network"] == "not used" and log["fetch"]["requests"] == []


# ------------------------------------------------------------------ fetching and the log
def fake_api(seen):
    def get(path, key):
        seen.append(path)
        if path == "/v1/usage":
            return 200, json.dumps({"data": {"requests_used": 3, "requests_limit": 1000}}).encode()
        return 200, json.dumps({"data": []}).encode()
    return get


def test_fetch_uses_the_existing_fetcher_and_the_log_never_holds_the_key(ctx, tmp_path, monkeypatch):
    monkeypatch.setenv(pr.KEY_ENV, FAKE_VALUE)
    seen, waits = [], []
    ctx.make_client = lambda: pr.Client(log_path=tmp_path / "fetch_log.csv", get=fake_api(seen),
                                        sleep=waits.append, clock=lambda: 1_000_000.0 + len(seen) * 8)
    code, said = run_main(ctx, tmp_path, "Cara Debut vs Ann Lee\nCat Ruiz vs Dee Moss\n", "--fetch-records")
    assert code == 0
    assert seen[0] == "/v1/usage" and "/v1/fighters/cara-debut/history" in seen
    log = read_log(tmp_path)
    assert log["network"] == "used (--fetch-records)"
    assert [q["request"] for q in log["fetch"]["requests"]] == seen
    assert pr.cache_path("Cara Debut", ctx.pro_dir).is_file()
    text = (tmp_path / "out" / "ufc-test-1_2030-03-02_log.json").read_text(encoding="utf-8")
    assert FAKE_VALUE not in text and "Bearer" not in text
    assert not re.search(r"[A-Za-z0-9]{20,}", text), "a key-like string in the log"


def test_fetch_stops_without_a_key_and_says_so(ctx, tmp_path):
    ctx.make_client = lambda: pr.Client(log_path=tmp_path / "fetch_log.csv", get=fake_api([]))
    run_main(ctx, tmp_path, "Cara Debut vs Ann Lee\n", "--fetch-records")
    log = read_log(tmp_path)
    assert log["fetch"]["exit_code"] == 3 and log["fetch"]["requests"] == []
    assert any(f"{pr.KEY_ENV} is not set" in line for line in log["fetch"]["output"])


def test_run_log_removes_any_copy_of_the_key(ctx, monkeypatch):
    monkeypatch.setenv(pr.KEY_ENV, FAKE_VALUE)
    r = rc.run("Ann Lee vs Bea Kim\n", "E", FIGHT_DATE, ctx)
    text = rc.run_log(r, {"event": f"oops {FAKE_VALUE}"}, {}, None)
    assert FAKE_VALUE not in text and "oops [removed]" in text


# ------------------------------------------------------------------ the journal
def test_journal_is_not_touched_without_the_flag(ctx, tmp_path, journal_file):
    run_main(ctx, tmp_path, "Ann Lee vs Bea Kim\n")
    assert not journal_file.exists() and read_log(tmp_path)["journal"] == {"asked": False}


def test_save_refused_without_a_terminal(ctx, tmp_path, journal_file):
    code, said = run_main(ctx, tmp_path, "", "--save-to-journal", stdin=io.StringIO("Ann Lee vs Bea Kim\n"),
                          card_from_stdin=True)
    assert code == 0 and not journal_file.exists()
    assert any("needs an interactive terminal" in s for s in said)
    assert read_log(tmp_path)["journal"]["refused"] == "stdin is not interactive"


@pytest.mark.parametrize("answer", ["", "yes", "Y", "YES please", "no"])
def test_save_needs_exactly_yes(ctx, tmp_path, journal_file, answer):
    code, said = run_main(ctx, tmp_path, "Ann Lee vs Bea Kim\n", "--save-to-journal", stdin=Terminal(),
                          answers=[answer])
    assert not journal_file.exists() and "Not saved." in said


def test_save_with_yes_shows_everything_skips_duplicates_and_never_saves_unpredicted(ctx, tmp_path, journal_file):
    card = "Ann Lee vs Bea Kim\nCara Debut vs Ann Lee\nSam Silva vs Dee Moss\nCat Ruiz vs Dee Moss\n"
    code, said = run_main(ctx, tmp_path, card, "--save-to-journal", stdin=Terminal(), answers=["YES"])
    assert any(s.startswith(journal.TEST_BANNER) for s in said)
    assert "  will save: Ann Lee vs Bea Kim: pick Ann Lee 60%, fight date 2030-03-02" in said
    assert "Type YES to save these 2 predictions: " in said
    log = journal.load(journal_file)
    assert sorted(log["fighter_a"]) == ["Ann Lee", "Cat Ruiz"] and set(log["fight_date"]) == {"2030-03-02"}
    # The same card again: both already saved, so nothing is asked and nothing is written.
    before = journal_file.read_bytes()
    code, said = run_main(ctx, tmp_path, card, "--save-to-journal", stdin=Terminal())
    assert said.count("  already saved, skipped: Cat Ruiz vs Dee Moss: pick Cat Ruiz 60%, fight date 2030-03-02") == 1
    assert "Nothing new to save." in said and journal_file.read_bytes() == before
    assert read_log(tmp_path)["journal"] == {"asked": False, "saved": 0, "skipped_duplicates": 2}


# ------------------------------------------------------------------ same numbers as the app
@pytest.mark.slow
@pytest.mark.needs_data
def test_pipeline_matches_the_app_fight_card_tab(tmp_path, monkeypatch):
    """The same card and "Stats as of" date give exactly the app's table."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    ctx = rc.load()
    names = ctx.fighters.set_index("fighter_id")["name"]
    _, date, sample = fc.sample_card(ctx.fights, names)
    as_of = fc.example_as_of(date).date()
    card = sample + "\nnot a matchup"

    at = AppTest.from_file("../app.py", default_timeout=180).run()
    next(t for t in at.text_area if t.label == "Matchups, one per line").set_value(card).run()
    next(d for d in at.date_input if d.label == "Stats as of" and d.key == "card_as_of").set_value(as_of).run()
    next(t for t in at.toggle if t.label == "Keep card order").set_value(True).run()
    assert not at.exception, at.exception
    app = next(d for d in at.dataframe if "Pick" in d.value.columns).value.reset_index(drop=True)

    r = rc.run(card, "Example", date.date(), ctx, as_of=as_of)
    mine = r["table"][fc.COLUMNS].reset_index(drop=True)
    assert len(mine) == len(sample.splitlines()) and [x["line"] for x in r["needs_human"]] == [len(mine) + 1]
    for col in ["Fight #", "Fighter A", "Fighter B", "A win chance", "B win chance", "Range (A / B)", "Pick",
                "Confidence", "Flags"]:
        assert mine[col].tolist() == app[col].tolist(), col
    np.testing.assert_array_equal(mine["Goes the distance"].to_numpy(float), app["Goes the distance"].to_numpy(float))


@pytest.mark.slow
@pytest.mark.needs_data
def test_qualified_shared_name_on_real_data_matches_the_app(tmp_path, monkeypatch):
    """"Bruno Silva [Flyweight]" names exactly one fighter, and a card using qualifiers
    gives the pipeline exactly the app's table; for the plain shared name the app shows
    the text to type for each Bruno Silva."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    ctx = rc.load()
    silvas = ctx.index.by_norm["bruno silva"]
    assert len(silvas) == 2                                   # the name really is shared
    fly = ctx.index.match("Bruno Silva", qualifier="Flyweight")
    assert fly.status == "matched" and fly.fighter_id in silvas
    assert [f for f in silvas if ctx.index.division(f) == "Flyweight"] == [fly.fighter_id]
    assert ctx.index.match("Bruno Silva [flyweight]").fighter_id == fly.fighter_id
    assert ctx.index.match("Bruno Silva").status == "ambiguous"
    hints = fc.type_one_of(ctx.index, ctx.index.match("Bruno Silva"))
    assert len(hints) == 2 and sum(h.startswith("Bruno Silva [Flyweight] (") for h in hints) == 1
    assert all(re.fullmatch(r"Bruno Silva \[[A-Za-z' ]+\] \(\d+-\d+(, \d+ D/NC)?, last fought \d{4}\)", h)
               for h in hints), hints

    names = ctx.fighters.set_index("fighter_id")["name"]
    _, date, sample = fc.sample_card(ctx.fights, names)
    as_of = fc.example_as_of(date).date()
    other = next(f for f in silvas if f != fly.fighter_id)
    card = "\n".join([sample, "Bruno Silva [Flyweight] vs Jafel Filho",
                      f"Bruno Silva [{ctx.index.division(other).lower()}] vs Jafel Filho", "not a matchup"])

    at = AppTest.from_file("../app.py", default_timeout=180).run()
    box = next(t for t in at.text_area if t.label == "Matchups, one per line")
    box.set_value(card).run()
    next(d for d in at.date_input if d.label == "Stats as of" and d.key == "card_as_of").set_value(as_of).run()
    next(t for t in at.toggle if t.label == "Keep card order").set_value(True).run()
    assert not at.exception, at.exception
    app = next(d for d in at.dataframe if "Pick" in d.value.columns).value.reset_index(drop=True)

    r = rc.run(card, "Example", date.date(), ctx, as_of=as_of)
    mine = r["table"][fc.COLUMNS].reset_index(drop=True)
    n = len(sample.splitlines())
    assert len(mine) == n + 2 and [x["line"] for x in r["needs_human"]] == [n + 3]
    for col in ["Fight #", "Fighter A", "Fighter B", "A win chance", "B win chance", "Range (A / B)", "Pick",
                "Confidence", "Flags"]:
        assert mine[col].tolist() == app[col].tolist(), col
    np.testing.assert_array_equal(mine["Goes the distance"].to_numpy(float), app["Goes the distance"].to_numpy(float))
    assert mine["Fighter A"].tolist()[-2:] == ["Bruno Silva", "Bruno Silva"]   # plain names, as the journal saves
    # The two Bruno Silvas are different fighters, so their chances against the same opponent differ.
    assert mine["A win chance"].iloc[-2] != mine["A win chance"].iloc[-1]

    box.set_value("Bruno Silva vs Jafel Filho").run()
    assert not at.exception, at.exception
    shown = " ".join(c.value for c in at.caption)
    for typed, about in map(ctx.index.hint_parts, silvas):
        assert f"`{typed}` ({about})" in shown

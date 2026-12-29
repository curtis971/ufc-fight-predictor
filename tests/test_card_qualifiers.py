"""A card line can say which fighter a shared name means: "Bruno Silva [Flyweight]"
(the weight class of their latest UFC fight) or "Bruno Silva [id:294aa73d]" (the first
8 characters of the fighter id). Small hand-made tables only: no fight data needed."""

import pandas as pd
import pytest

from src import fight_card as fc
from src import pro_records as pr

FIGHTERS = pd.DataFrame({
    "fighter_id": ["j1000000aa", "s1000000aa", "s2000000aa", "t1aaaaaa11", "t2bbbbbb22", "w1000000aa",
                   "m1000000aa", "o1000000aa", "x1000000aa", "x2000000aa"],
    "name": ["José Aldo", "Bruno Silva", "Bruno Silva", "Tom Hall", "Tom Hall", "Zhang Weili",
             "Mateusz Gamrot", "Otto Other", "Xi Xu", "Xi Xu"]})
J, S1, S2, T1, T2, W, M, O, X1, X2 = FIGHTERS["fighter_id"]


def fights_table():
    """(date, red, blue, winner, weight class). Bruno Silva s2 moved from bantamweight to
    flyweight; both Tom Halls last fought at lightweight; one Xi Xu has no UFC fight."""
    rows = [("2024-01-01", J, O, J, "Featherweight"),
            ("2024-02-01", S1, O, O, "Middleweight"),
            ("2024-03-01", S1, M, S1, "Ultimate Fighter 19 Middleweight Tournament"),
            ("2023-04-01", S2, O, S2, "Bantamweight"),
            ("2025-05-01", S2, O, S2, "Flyweight"),
            ("2026-06-01", S2, O, None, "Flyweight"),               # a draw / no contest
            ("2022-01-01", T1, M, T1, "Lightweight"),
            ("2025-01-01", T2, M, M, "Lightweight"),
            ("2024-07-01", W, O, W, "Women's Strawweight"),
            ("2024-08-01", X1, O, X1, "Welterweight")]
    return pd.DataFrame({"date": pd.to_datetime([r[0] for r in rows]), "r_id": [r[1] for r in rows],
                         "b_id": [r[2] for r in rows], "winner_id": [r[3] for r in rows],
                         "weight_class": [r[4] for r in rows]})


@pytest.fixture
def index():
    return fc.NameIndex(FIGHTERS, no_ufc_fights=["Cara Debut"], fights=fights_table())


@pytest.fixture
def people():
    """roster() stand-in: everyone with a UFC fight, indexed by fighter_id."""
    f = fights_table()
    ids = sorted(set(f["r_id"]) | set(f["b_id"]))
    return pd.DataFrame({"name": FIGHTERS.set_index("fighter_id")["name"][ids].to_numpy()},
                        index=pd.Index(ids, name="fighter_id"))


# ------------------------------------------------------------------ parsing
def test_parse_keeps_the_plain_name_and_the_qualifier_apart():
    [line] = fc.parse_card("Bruno Silva [Flyweight] vs Jafel Filho")
    assert (line.a, line.a_qualifier, line.b, line.b_qualifier, line.error) == \
        ("Bruno Silva", "Flyweight", "Jafel Filho", None, None)
    assert line.typed("A") == "Bruno Silva [Flyweight]" and line.typed("B") == "Jafel Filho"
    [line] = fc.parse_card("  bruno   silva  [ Women's  Strawweight ]  v.  Tom Hall [id:t1aaaaaa]")
    assert (line.a, line.a_qualifier, line.b, line.b_qualifier) == \
        ("bruno silva", "Women's Strawweight", "Tom Hall", "id:t1aaaaaa")


def test_a_line_without_brackets_parses_exactly_as_before():
    [line] = fc.parse_card("José Aldo vs Mateusz Gamrot")
    assert (line.a, line.b, line.a_qualifier, line.b_qualifier, line.error) == \
        ("José Aldo", "Mateusz Gamrot", None, None, None)


@pytest.mark.parametrize("text", ["Bruno Silva [Flyweight vs Tom Hall", "Bruno Silva Flyweight] vs Tom Hall",
                                  "Bruno Silva [] vs Tom Hall", "[Flyweight] vs Tom Hall",
                                  "Bruno [Flyweight] Silva vs Tom Hall", "Bruno Silva [Fly][weight] vs Tom Hall"])
def test_badly_written_brackets_are_an_unreadable_line(text):
    [line] = fc.parse_card(text)
    assert line.error and "square brackets" in line.error and line.a is None


# ------------------------------------------------------------------ matching
@pytest.mark.parametrize("qualifier", [None, "Featherweight", "featherweight", "id:j1000000"])
def test_unambiguous_name_is_unchanged_and_an_agreeing_qualifier_changes_nothing(index, qualifier):
    m = index.match("José Aldo", qualifier=qualifier)
    assert (m.status, m.fighter_id) == ("matched", J)
    assert index.match("José Aldo") == fc.NameIndex(FIGHTERS).match("José Aldo")   # with or without fights


def test_without_a_qualifier_a_shared_name_is_still_ambiguous(index):
    m = index.match("Bruno Silva")
    assert (m.status, m.fighter_id, m.suggestions) == ("ambiguous", None, [S1, S2])
    assert m.reason == "more than one fighter has this name"


@pytest.mark.parametrize("qualifier, expected", [
    ("Flyweight", S2), ("Middleweight", S1),       # a TUF tournament counts as its division
    ("FLYWEIGHT", S2), ("  middleweight ", S1)])
def test_weight_class_qualifier_resolves(index, qualifier, expected):
    m = index.match("Bruno Silva", qualifier=qualifier)
    assert (m.status, m.fighter_id) == ("matched", expected)


def test_qualifier_written_inside_the_query_also_resolves(index):
    assert index.match("Bruno Silva [Flyweight]").fighter_id == S2
    assert fc.did_you_mean(index, "Bruno Silva [Middleweight]") == [S1]


@pytest.mark.parametrize("qualifier", ["Heavyweight", "Bantamweight", "Flyweigth", "id:zzzzzzzz"])
def test_qualifier_that_matches_nothing_is_not_resolved(index, qualifier):
    """Bantamweight was s2's class once, but only the latest UFC fight counts."""
    m = index.match("Bruno Silva", qualifier=qualifier)
    assert (m.status, m.fighter_id) == ("ambiguous", None)
    assert m.candidates == [S1, S2] and m.suggestions == [S1, S2]
    assert f"[{qualifier}]" in m.reason and "neither" in m.reason


def test_qualifier_that_still_matches_two_is_not_resolved_and_points_to_the_id_form(index):
    m = index.match("Tom Hall", qualifier="Lightweight")
    assert (m.status, m.fighter_id, m.suggestions) == ("ambiguous", None, [T1, T2])
    assert "[Lightweight] fits 2 of them" in m.reason and "[id:" in m.reason
    assert fc.type_one_of(index, m) == ["Tom Hall [id:t1aaaaaa] (1-0, last fought 2022)",
                                        "Tom Hall [id:t2bbbbbb] (0-1, last fought 2025)"]


@pytest.mark.parametrize("qualifier, expected", [
    ("id:t1aaaaaa", T1), ("ID:T2BBBBBB", T2), ("id: t2bbbbbb", T2), ("id:t1aaaaaa11", T1)])
def test_id_form_resolves(index, qualifier, expected):
    assert index.match("tom hall", qualifier=qualifier).fighter_id == expected


@pytest.mark.parametrize("qualifier", ["id:t1", "id:t1aaaaa", "id:", "id:j1000000"])
def test_id_form_needs_eight_characters_of_one_of_the_names_fighters(index, qualifier):
    m = index.match("Tom Hall", qualifier=qualifier)
    assert (m.status, m.fighter_id) == ("ambiguous", None)


def test_id_form_on_a_fighter_with_no_ufc_fight(index, people):
    """X2 has no UFC fight, so no weight class: only the id names them; then no prediction."""
    assert index.match("Xi Xu", qualifier="Welterweight").fighter_id == X1
    assert index.match("Xi Xu", qualifier="id:x2000000").fighter_id == X2
    m = index.match("Xi Xu")
    assert fc.type_one_of(index, m) == ["Xi Xu [Welterweight] (1-0, last fought 2024)",
                                        "Xi Xu [id:x2000000] (no UFC fight in our data)"]
    ready, problems = fc.resolve_card(fc.parse_card("Xi Xu [id:x2000000] vs Tom Hall [id:t1aaaaaa]"), index, people)
    assert ready == [] and problems[0]["Status"] == "no UFC history (Xi Xu)"


@pytest.mark.parametrize("qualifier", ["Heavyweight", "id:s1000000", "Lightweight"])
def test_qualifier_contradicting_a_unique_name_is_an_error(index, qualifier):
    m = index.match("José Aldo", qualifier=qualifier)
    assert (m.status, m.fighter_id) == ("mismatch", None)
    assert m.candidates == [J] and m.suggestions == [J]
    assert f"[{qualifier}]" in m.reason and "Featherweight" in m.reason
    assert fc.type_one_of(index, m) == ["José Aldo [Featherweight] (1-0, last fought 2024)"]


@pytest.mark.parametrize("query, qualifier, expected", [
    ("jose aldo", "FEATHERWEIGHT", J), ("BRUNO SÍLVA", "flyweight", S2), ("Brunó Silva", "Mïddleweight", S1),
    ("zhang weili", "women's strawweight", W), ("Zhang Weili", "Women’s Strawweight", W),
    ("Zhang Weili", "Womens Strawweight", W), ("Zhang Weili", "WOMEN'S  STRAWWEIGHT", W)])
def test_case_and_accents_are_ignored_in_names_and_qualifiers(index, query, qualifier, expected):
    assert index.match(query, qualifier=qualifier).fighter_id == expected


def test_strawweight_alone_is_not_womens_strawweight(index):
    assert index.match("Zhang Weili", qualifier="Strawweight").status == "mismatch"


def test_a_debut_name_stays_no_prediction_whatever_the_qualifier(index):
    for q in (None, "Flyweight", "id:12345678"):
        assert index.match("Cara Debut", qualifier=q).status == "debut"


def test_unknown_name_with_a_qualifier_is_not_found_as_before(index):
    m = index.match("Bruno Silvaa", qualifier="Flyweight")
    assert m.status == "not_found" and m.suggestions[:2] == [S1, S2] and m.reason == "not found"


# ------------------------------------------------------------------ what to type
def test_type_one_of_gives_the_line_to_type_with_record_and_year(index):
    m = index.match("Bruno Silva")
    assert fc.type_one_of(index, m) == ["Bruno Silva [Middleweight] (1-1, last fought 2024)",
                                        "Bruno Silva [Flyweight] (2-0, 1 D/NC, last fought 2026)"]
    assert index.hint_parts(S2) == ("Bruno Silva [Flyweight]", "2-0, 1 D/NC, last fought 2026")
    # Each typed part, put back on a card, resolves to that fighter and no other.
    for fid in m.candidates:
        typed, _ = index.hint_parts(fid)
        [line] = fc.parse_card(f"{typed} vs Otto Other")
        assert index.match(line.a, qualifier=line.a_qualifier).fighter_id == fid
    assert fc.type_one_of(index, index.match("Nobody Atall")) == []
    assert fc.type_one_of(index, index.match("José Aldo")) == []


def test_without_fight_data_the_hint_falls_back_to_the_id_form():
    index = fc.NameIndex(FIGHTERS)
    m = index.match("Bruno Silva", qualifier="Flyweight")
    assert m.status == "ambiguous"
    assert fc.type_one_of(index, m) == ["Bruno Silva [id:s1000000]", "Bruno Silva [id:s2000000]"]
    assert index.match("Bruno Silva", qualifier="id:s2000000").fighter_id == S2


# ------------------------------------------------------------------ a whole card
def test_a_card_mixing_all_of_these(index, people):
    card = "\n".join([
        "José Aldo vs Mateusz Gamrot",                     # 1 unambiguous: ready
        "José Aldo [featherweight] vs Otto Other",          # 2 agreeing qualifier: ready
        "Bruno Silva [Flyweight] vs Zhang Weili [Women's Strawweight]",   # 3 resolves: ready
        "Bruno Silva [Heavyweight] vs Otto Other",          # 4 matches nothing
        "Tom Hall [Lightweight] vs Otto Other",             # 5 still two
        "TOM HALL [ID:T2BBBBBB] vs brúno silva [middleweight]",            # 6 id form + case/accents: ready
        "José Aldo [Heavyweight] vs Otto Other",            # 7 contradiction
        "Bruno Silva vs Otto Other",                        # 8 no qualifier: ambiguous
        "Cara Debut [Flyweight] vs Otto Other",             # 9 debut: no prediction
        "Bruno Silva [Flyweight vs Otto Other",             # 10 unreadable
    ])
    lines = fc.parse_card(card)
    waiting = fc.unresolved_names(lines, index)
    assert [(l.number, side, q, m.status) for l, side, q, m in waiting] == [
        (4, "A", "Bruno Silva [Heavyweight]", "ambiguous"), (5, "A", "Tom Hall [Lightweight]", "ambiguous"),
        (7, "A", "José Aldo [Heavyweight]", "mismatch"), (8, "A", "Bruno Silva", "ambiguous")]
    ready, problems = fc.resolve_card(lines, index, people)
    assert ready == [(1, J, M), (2, J, O), (3, S2, W), (6, T2, S1)]
    status = {p["Line"]: p["Status"] for p in problems}
    assert status == {4: "needs attention", 5: "needs attention", 7: "needs attention", 8: "needs attention",
                      9: "UFC debut: no prediction (Cara Debut)",
                      10: status[10]}
    assert status[10].startswith("can't read this line") and fc.debut_names(lines[8], index) == ["Cara Debut"]
    # A pick in the app still settles a name the qualifier didn't.
    ready, _ = fc.resolve_card(lines, index, people, {(4, "A"): S1, (5, "A"): T1, (7, "A"): J, (8, "A"): fc.SKIP})
    assert ready == [(1, J, M), (2, J, O), (3, S2, W), (4, S1, O), (5, T1, O), (6, T2, S1), (7, J, O)]


def test_before_the_ufc_panels_use_the_qualifier(index):
    """pro_records.card_fighters (the "Before the UFC" boxes) resolves names the same way."""
    lines = fc.parse_card("Bruno Silva [Middleweight] vs Otto Other\nBruno Silva vs Otto Other")
    got = pr.card_fighters(lines, index, {}, fights_table(), "2027-01-01")
    assert [(g["name"], g["query"], g["ufc_fights"]) for g in got] == [("Bruno Silva", "Bruno Silva", 2)]

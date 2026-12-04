"""Tests for src/adapt_greco.py. Small synthetic Greco files in temporary folders only.

Run from the project folder:  python -m pytest tests/test_adapt_greco.py
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import adapt_greco as ag
from src import clean
from src import refresh_data as rd

EVENTS = """EVENT,URL,DATE,LOCATION
UFC Fight Night: Ann vs. Bea ,http://ufcstats.com/event-details/e000000000000002,"March 07, 2026","Las Vegas, Nevada, USA"
UFC 300: Cat vs. Dee,http://ufcstats.com/event-details/e000000000000001,"January 10, 2026","Paris, France"
"""
DETAILS = """EVENT,BOUT,URL
UFC 300: Cat vs. Dee,Cat Cruz vs. Dee Diaz,http://ufcstats.com/fight-details/f000000000000001
"""
RESULTS = """EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT,REFEREE,DETAILS,URL
UFC 300: Cat vs. Dee ,Cat Cruz vs. Dee Diaz,W/L,UFC Interim Lightweight Title Bout,KO/TKO ,2,4:58,5 Rnd (5-5-5-5-5),Herb Dean ,Punch to Head At Distance ,http://ufcstats.com/fight-details/f000000000000001
UFC 300: Cat vs. Dee ,Eve Ek vs. Fay Fox,L/W,Women's Flyweight Bout,Decision - Split ,3,5:00,3 Rnd (5-5-5),Marc Goddard,A Judge 28 - 29.B Judge 29 - 28.C Judge 28 - 29.,http://ufcstats.com/fight-details/f000000000000002
UFC Fight Night: Ann vs. Bea ,Ann Ash vs. Bea Bloom,D/D,Catch Weight Bout,Decision - Majority ,3,5:00,3 Rnd (5-5-5),Jason Herzog,,http://ufcstats.com/fight-details/f000000000000003
UFC Fight Night: Ann vs. Bea ,Cat Cruz vs. Fay Fox,NC/NC,Lightweight Bout,Overturned ,1,1:02,3 Rnd (5-5-5),Herb Dean,,http://ufcstats.com/fight-details/f000000000000004
UFC Fight Night: Ann vs. Bea ,Sam Same vs. Dee Diaz,W/L,Lightweight Bout,Submission ,1,2:00,3 Rnd (5-5-5),Herb Dean,,http://ufcstats.com/fight-details/f000000000000005
Noche UFC: Ann vs. Bea ,Ann Ash vs. Bea Bloom,D/D,Catch Weight Bout,Decision - Majority ,3,5:00,3 Rnd (5-5-5),Jason Herzog,,http://ufcstats.com/fight-details/f000000000000003
"""
_ROUND = ("{ev},{bout},Round {n},{who},{kd},11 of 25,44%,15 of 30,1 of 3,33%,0.0,0.0,{ctrl},"
          "4 of 16,0 of 0,7 of 9,10 of 22,1 of 3,0 of 0")
STATS = "\n".join([
    "EVENT,BOUT,ROUND,FIGHTER,KD,SIG.STR.,SIG.STR. %,TOTAL STR.,TD,TD %,SUB.ATT,REV.,CTRL,HEAD,BODY,LEG,DISTANCE,CLINCH,GROUND",
    _ROUND.format(ev="UFC 300: Cat vs. Dee", bout="Cat Cruz vs. Dee Diaz", n=1, who="Cat Cruz", kd="1.0", ctrl="0:18"),
    _ROUND.format(ev="UFC 300: Cat vs. Dee", bout="Cat Cruz vs. Dee Diaz", n=1, who="Dee Diaz", kd="0.0", ctrl="--"),
    _ROUND.format(ev="UFC 300: Cat vs. Dee", bout="Cat Cruz vs. Dee Diaz", n=2, who="Cat Cruz", kd="0.0", ctrl="1:05"),
    _ROUND.format(ev="UFC 300: Cat vs. Dee", bout="Cat Cruz vs. Dee Diaz", n=2, who="Dee Diaz", kd="0.0", ctrl="0:00"),
    "UFC 300: Cat vs. Dee,Eve Ek vs. Fay Fox,,,,,,,,,,,,,,,,,",
]) + "\n"
TOTT = '''FIGHTER,HEIGHT,WEIGHT,REACH,STANCE,DOB,URL
Cat Cruz ,"5' 11""",155 lbs.,"72""",Orthodox,"Jul 03, 1993",http://ufcstats.com/fighter-details/a000000000000001
Dee Diaz,--,155 lbs.,--,,--,http://ufcstats.com/fighter-details/a000000000000002
Eve Ek,"5' 5""",125 lbs.,"65""",Southpaw,"Feb 01, 1994",http://ufcstats.com/fighter-details/a000000000000003
Fay Fox,"5' 6""",125 lbs.,"66""",Orthodox,"Mar 02, 1995",http://ufcstats.com/fighter-details/a000000000000004
Ann Ash,"5' 7""",135 lbs.,"67""",Orthodox,"Apr 03, 1996",http://ufcstats.com/fighter-details/a000000000000005
Bea Bloom,"5' 8""",135 lbs.,"68""",Switch,"May 04, 1997",http://ufcstats.com/fighter-details/a000000000000006
Sam Same,"5' 9""",155 lbs.,"70""",Orthodox,"Jun 05, 1990",http://ufcstats.com/fighter-details/a000000000000007
Sam Same,"6' 0""",185 lbs.,"74""",Orthodox,"Jul 06, 1988",http://ufcstats.com/fighter-details/a000000000000008
'''
FIGHTER_DETAILS = """FIRST,LAST,NICKNAME,URL
Cat,Cruz,The Cat,http://ufcstats.com/fighter-details/a000000000000001
Dee,Diaz,,http://ufcstats.com/fighter-details/a000000000000002
"""


def write_greco(folder: Path, results: str = RESULTS, tott: str = TOTT) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in [("ufc_event_details.csv", EVENTS), ("ufc_fight_details.csv", DETAILS),
                       ("ufc_fight_results.csv", results), ("ufc_fight_stats.csv", STATS),
                       ("ufc_fighter_details.csv", FIGHTER_DETAILS), ("ufc_fighter_tott.csv", tott)]:
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def read(folder: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / name, dtype=str, keep_default_na=False)


@pytest.fixture()
def pure(tmp_path):
    out = tmp_path / "out"
    summary = ag.adapt(write_greco(tmp_path / "greco"), out)
    return out, summary


# ------------------------------------------------------------------ text formats
def test_format_helpers():
    landed, atmp = ag.of_counts(pd.Series(["11 of 25", " 0 of 0 ", "---", None]))
    assert landed.tolist() == ["11", "0", "", ""] and atmp.tolist() == ["25", "0", "", ""]
    assert ag.ctrl_text(pd.Series(["0:18", "--", "", "12:05"])).tolist() == ["0:18", "", "", "12:05"]
    assert ag.iso_date(pd.Series(["November 21, 2026", "--"]), "%B %d, %Y").tolist() == ["2026-11-21", ""]
    assert ag.count_text(pd.Series(["0.0", "2", "--"])).tolist() == ["0", "2", ""]
    wc, title = ag.weight_class(pd.Series([
        "UFC Interim Lightweight Title Bout", "Catch Weight Bout ", "Road to UFC 3 Flyweight Tournament TitleBout",
        "UFC Superfight Championship Bout", "Women's Strawweight Bout"]))
    assert wc.tolist() == ["Lightweight", "Catch Weight", "Road to 3 Flyweight Tournament", "Superfight",
                           "Women's Strawweight"]
    assert title.tolist() == ["1", "0", "1", "1", "0"]
    assert ag.details_text(pd.Series(["A 28 - 29.B 29 - 28. "])).tolist() == ["A 28 - 29. B 29 - 28."]
    assert ag.height_text(pd.Series(["5' 11\"", "--"])).tolist() == ["5' 11\"", ""]
    assert ag.number_text(pd.Series(["155 lbs.", '72"', "--"])).tolist() == ["155", "72", ""]
    assert ag.name_key("Waldo Cortes-Acosta") == ag.name_key(" waldo  cortes acosta") == ag.name_key("Wáldo Cortes Acosta")


# ------------------------------------------------------------------ conversion
def test_output_layout_is_the_kaggle_layout(pure):
    out, _ = pure
    assert sorted(p.name for p in out.iterdir()) == sorted(rd.RAW_FILES + ["adapt_summary.json"])
    files = rd.read_raw(out)                                    # refresh_data can read it
    assert list(files["event.csv"].columns) == ag.EVENT_COLS
    assert list(files["fight.csv"].columns) == ag.FIGHT_COLS
    assert list(files["round.csv"].columns) == ag.ROUND_COLS
    assert list(files["fighter.csv"].columns) == ag.FIGHTER_COLS
    assert list(files["master.csv"].columns) == ag.MASTER_COLS
    assert list(files["fighter_bonus.csv"].columns) == ag.BONUS_COLS
    assert list(files["scrape_error.csv"].columns) == ag.ERROR_COLS
    assert rd.run_checks(files, set(), pd.Timestamp("2026-12-01").date())["failures"] == []


def test_results_methods_and_labels(pure):
    out, _ = pure
    f = read(out, "fight.csv").set_index("fight_id")
    ko = f.loc["f000000000000001"]
    assert ko[["event_id", "r_id", "b_id", "winner_id", "result_status", "method", "round", "time"]].tolist() == [
        "e000000000000001", "a000000000000001", "a000000000000002", "a000000000000001", "win", "KO/TKO", "2", "4:58"]
    assert ko[["weight_class", "title_fight", "time_format", "referee", "details"]].tolist() == [
        "Lightweight", "1", "5 Rnd (5-5-5-5-5)", "Herb Dean", "Punch to Head At Distance"]
    split = f.loc["f000000000000002"]
    assert split["winner_id"] == split["b_id"] == "a000000000000004"          # L/W: second fighter won
    assert split["details"] == "A Judge 28 - 29. B Judge 29 - 28. C Judge 28 - 29."
    assert f.loc["f000000000000003", ["result_status", "winner_id"]].tolist() == ["draw", ""]
    assert f.loc["f000000000000004", ["result_status", "winner_id", "method"]].tolist() == ["no_contest", "", "Overturned"]
    e = read(out, "event.csv").set_index("event_id")
    assert e.loc["e000000000000002", ["event_name", "date"]].tolist() == ["UFC Fight Night: Ann vs. Bea", "2026-03-07"]


def test_renamed_event_listing_is_dropped_not_duplicated(pure):
    out, summary = pure
    f = read(out, "fight.csv")
    assert f["fight_id"].is_unique and (f["fight_id"] == "f000000000000003").sum() == 1
    assert summary["duplicate_listings_dropped"] == 1


def test_shared_name_is_skipped_not_guessed(pure):
    out, summary = pure
    assert "f000000000000005" not in set(read(out, "fight.csv")["fight_id"])
    reasons = [s["reason"] for s in summary["skipped_fights"] if s["fight_id"] == "f000000000000005"]
    assert reasons == ["fighter name 'Sam Same' is ambiguous (shared by several fighter ids)"]


def test_round_stats(pure):
    out, _ = pure
    r = read(out, "round.csv")
    assert r["fight_id"].tolist() == ["f000000000000001"] * 2 and r["round_no"].tolist() == ["1", "2"]
    one = r.iloc[0]
    assert one[["r_id", "b_id", "r_kd", "b_kd", "r_sig_landed", "r_sig_atmp", "r_total_str_landed",
                "r_total_str_atmp", "r_td_success", "r_td_atmp", "r_sub_att", "r_rev"]].tolist() == [
        "a000000000000001", "a000000000000002", "1", "0", "11", "25", "15", "30", "1", "3", "0", "0"]
    assert one[["r_ctrl", "b_ctrl"]].tolist() == ["0:18", ""]                # '--' -> blank, as in Kaggle
    assert one[["r_sig_str_landed_head", "r_sig_str_atmp_head", "r_sig_str_landed_distance",
                "r_sig_str_atmp_clinch"]].tolist() == ["4", "16", "10", "3"]
    m = read(out, "master.csv").set_index("fight_id").loc["f000000000000001"]
    assert m[["r_total_kd", "r_total_sig_landed", "rounds_fought", "r_total_ctrl_seconds", "b_total_ctrl_seconds",
              "bonuses", "r_slpm"]].tolist() == ["1", "22", "2", "83", "", "", ""]


def test_fighter_attributes_and_unfilled_columns(pure):
    out, summary = pure
    fr = read(out, "fighter.csv").set_index("fighter_id")
    cat = fr.loc["a000000000000001"]
    assert cat[["fighter_name", "fighter_nick_name", "height", "weight_lbs", "reach_inches", "stance", "dob"]].tolist() == [
        "Cat Cruz", "The Cat", "5' 11\"", "155", "72", "Orthodox", "1993-07-03"]
    dee = fr.loc["a000000000000002"]
    assert dee[["height", "reach_inches", "stance", "dob"]].tolist() == ["", "", "", ""]
    assert (fr[ag.CAREER_COLS] == "").all().all()
    assert summary["unfilled"]["fighter.csv"] == ag.CAREER_COLS
    assert read(out, "fighter_bonus.csv").empty and read(out, "scrape_error.csv").empty


def test_clean_pipeline_accepts_the_output(pure, tmp_path):
    out, _ = pure
    clean.main(out, tmp_path / "processed")
    fights = pd.read_csv(tmp_path / "processed" / "fights.csv")
    fighters = pd.read_csv(tmp_path / "processed" / "fighters.csv")
    assert len(fights) == 4 and fights["has_stats"].sum() == 1
    ko = fights.set_index("fight_id").loc["f000000000000001"]
    assert ko["r_win"] == 1 and ko["seconds_fought"] == 5 * 60 + 298 and ko["r_ctrl_seconds"] == 83
    assert fighters.set_index("fighter_id").loc["a000000000000001", "height_in"] == 71


# ------------------------------------------------------------------ with a base
def test_base_rows_are_copied_exactly_and_differences_reported(pure, tmp_path):
    out, _ = pure
    base = tmp_path / "base"
    base.mkdir()
    # The base = the first two fights only (the 'old' data), with one known value that
    # differs from Greco and a bonus Greco doesn't have.
    for name in rd.RAW_FILES:
        t = read(out, name)
        if "fight_id" in t.columns:
            t = t[t["fight_id"].isin(["f000000000000001", "f000000000000002"])]
        if name == "event.csv":
            t = t[t["event_id"] == "e000000000000001"]
        if name == "fight.csv":
            t.loc[t["fight_id"] == "f000000000000001", "referee"] = "Someone Else"
        if name == "fighter_bonus.csv":
            t = pd.DataFrame({"fight_id": ["f000000000000001"], "bonus_type": ["Performance of the Night"]})
        t.to_csv(base / name, index=False)
    # Greco now spells Fay Fox differently; the base's known fight teaches the id.
    greco = write_greco(tmp_path / "greco2", results=RESULTS.replace("Cat Cruz vs. Fay Fox", "Cat Cruz vs. Faye Fox"),
                        tott=TOTT)
    res2 = (greco / "ufc_fight_results.csv").read_text(encoding="utf-8").replace("Eve Ek vs. Fay Fox", "Eve Ek vs. Faye Fox")
    (greco / "ufc_fight_results.csv").write_text(res2, encoding="utf-8")
    out2 = tmp_path / "out2"
    s = ag.adapt(greco, out2, base)

    for name in ("fight.csv", "round.csv", "fighter.csv", "fighter_bonus.csv", "scrape_error.csv", "event.csv"):
        b, o = read(base, name), read(out2, name)
        pd.testing.assert_frame_equal(o.head(len(b)), b)                    # every base row, unchanged
    f = read(out2, "fight.csv").set_index("fight_id")
    assert f.loc["f000000000000001", "referee"] == "Someone Else"           # base wins for known fights
    assert f.loc["f000000000000004", "b_id"] == "a000000000000004"          # 'Faye Fox' learned from the base
    assert set(f.index) == {"f000000000000001", "f000000000000002", "f000000000000003", "f000000000000004"}
    assert s["new_fights"] == 2 and s["new_events"] == 1
    assert s["known_vs_base"]["fight_fields"]["referee"]["differ"] == 1
    assert s["known_vs_base"]["fight_fields"]["winner_id"]["differ"] == 0
    old, new = rd.read_raw(base), rd.read_raw(out2)
    assert rd.check_columns(old, new) == []
    assert rd.compare_known(old, new)["substantive"] == []
    assert json.loads((out2 / "adapt_summary.json").read_text())["base"] == str(base)


# ------------------------------------------------------------------ safety
def test_refuses_protected_or_non_empty_output(tmp_path):
    greco = write_greco(tmp_path / "greco")
    for protected in ag.PROTECTED:
        with pytest.raises(SystemExit, match="refusing"):
            ag.adapt(greco, protected / "adapted")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x.txt").write_text("keep me")
    with pytest.raises(SystemExit, match="not empty"):
        ag.adapt(greco, busy)
    assert (busy / "x.txt").read_text() == "keep me"


def test_missing_greco_file_stops(tmp_path):
    greco = write_greco(tmp_path / "greco")
    (greco / "ufc_fight_stats.csv").unlink()
    with pytest.raises(SystemExit, match="ufc_fight_stats.csv"):
        ag.adapt(greco, tmp_path / "out")

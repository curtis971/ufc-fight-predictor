"""UFC Fight Predictor - Streamlit front end (step 6).

Run from the project folder:  streamlit run app.py
It only LOADS the saved model (models/model.joblib); it never retrains.
"""

import datetime as dt
import html
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.features import FEATURES, load_processed
from src import app_checks
from src import card_outlook
from src import card_why
from src import error_analysis
from src import event_report
from src import fight_card
from src import head_to_head as h2h
from src import journal
from src import pro_records
from src import method
from src import freshness
from src import profiles
from src import results_helper
from src import scorecard
from src import uncertainty
from src.predict import (MIN_FIGHTS, explain, intercept, load_model, low_data_reasons, matchup,
                         top_factors_sentence)

ROOT = Path(__file__).resolve().parent
# Where the data, models and reports are read from: the project folder, unless
# UFC_DATA_ROOT points elsewhere (the tests use it to try an empty folder).
DATA_ROOT = Path(os.environ.get("UFC_DATA_ROOT") or ROOT)
# Local cache of pre-UFC records (src/pro_records.py); tests point it at a fixture folder.
PRO_HISTORY_DIR = Path(os.environ.get("UFC_PRO_HISTORY_DIR") or DATA_ROOT / "data" / "pro_history_raw")
A_COLOR, B_COLOR = "#2a78d6", "#eb6834"  # blue / orange: deliberately NOT red/blue corners
MUTED = "#898781"            # reference lines and rules (graphics: 3.6:1 on light, 5.1:1 on dark)
LABEL_TEXT, LABEL_HALO = "#1f2328", "#ffffff"   # small chart text: 15.8:1 against its own halo


def halo_text(chart: alt.Chart, **kw) -> alt.LayerChart:
    """Small chart annotations that stay readable in light AND dark themes: dark text on a
    thin white outline (no single grey reaches 4.5:1 on both backgrounds, and the theme
    isn't known on the first run)."""
    halo = chart.mark_text(color=LABEL_HALO, stroke=LABEL_HALO, strokeWidth=3, strokeJoin="round", **kw)
    return halo + chart.mark_text(color=LABEL_TEXT, **kw)

st.set_page_config(page_title="UFC Fight Predictor", page_icon="🥊", layout="wide")

# Missing files: a plain message with the exact commands, not a Python traceback.
# (Top level, before any tab exists.)
_missing = app_checks.missing_files(DATA_ROOT)
if _missing:
    st.title("UFC Fight Predictor")
    st.error(app_checks.missing_message(_missing))
    st.stop()


# ---------- data (cached so it loads once, not on every click) ----------
# Each file loader is cached per folder (the uncached wrapper passes DATA_ROOT), so
# a different folder never gets another folder's cached files.
@st.cache_data
def _load_data(root: str):
    return load_processed(Path(root) / "data" / "processed")


def get_data():
    return _load_data(str(DATA_ROOT))


@st.cache_data
def get_names() -> pd.Series:
    """fighter_id -> name, for opponents' names in the head-to-head section."""
    return get_data()[1].set_index("fighter_id")["name"]


@st.cache_resource
def _load_model(root: str):
    return load_model(Path(root) / "models" / "model.joblib")


def get_model():
    return _load_model(str(DATA_ROOT))


@st.cache_resource
def _load_method_model(root: str):
    path = Path(root) / "models" / method.MODEL_PATH.name
    return method.load_method_model(path) if path.exists() else None


def get_method_model():
    """The fight-ending model (src/method.py), or None if its file is missing."""
    return _load_method_model(str(DATA_ROOT))


@st.cache_resource
def _load_bands(root: str):
    return uncertainty.load_bands(get_model(), Path(root) / "models" / uncertainty.OUT.name)


def get_band_model():
    """src/uncertainty.py's refits, or None if missing or not for the saved model (then no ranges)."""
    return _load_bands(str(DATA_ROOT))


@st.cache_data
def _load_walk_forward_predictions(root: str) -> pd.DataFrame | None:
    path = Path(root) / "reports" / "walk_forward_predictions.csv"
    return pd.read_csv(path) if path.exists() else None


def get_walk_forward_predictions() -> pd.DataFrame | None:
    """reports/walk_forward_predictions.csv (written by python src/evaluate.py), or None."""
    return _load_walk_forward_predictions(str(DATA_ROOT))


@st.cache_data
def _load_track_record(root: str) -> dict:
    reports = Path(root) / "reports"
    return event_report.load_track_record(reports / "walk_forward.json", reports / "walk_forward_predictions.csv")


def get_track_record() -> dict:
    """Walk-forward headline and per-tier accuracy for the event report (existing report files only)."""
    return _load_track_record(str(DATA_ROOT))


@st.cache_data
def _load_error_analysis(root: str) -> pd.DataFrame | None:
    path = Path(root) / "reports" / error_analysis.REPORT_CSV.name
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"group": str}).fillna({"note": ""})


def get_error_analysis() -> pd.DataFrame | None:
    """reports/error_analysis.csv (written by python src/error_analysis.py), or None."""
    return _load_error_analysis(str(DATA_ROOT))


@st.cache_data
def _load_metrics(root: str):
    return json.loads((Path(root) / "models" / "metrics.json").read_text(encoding="utf-8"))


def get_metrics():
    return _load_metrics(str(DATA_ROOT))


# Headline results: walk-forward testing (src/evaluate.py). Each year from 2022 is
# predicted by a model trained only on fights before 1 Jan of that year.
# `python src/evaluate.py` saves them to reports/walk_forward.json.
def load_walk_forward() -> dict:
    wf = json.loads((DATA_ROOT / "reports" / "walk_forward.json").read_text(encoding="utf-8"))
    first, last = pd.Timestamp(wf["first_test_date"]), pd.Timestamp(wf["last_test_date"])
    return {**wf, "period": f"{first:%b %Y} – {last:%b %Y}"}


# Unreadable files: the same kind of plain message.
for _path, _load in (("reports/walk_forward.json", load_walk_forward),
                     (["data/processed/fights.csv", "data/processed/fighters.csv"], get_data),
                     ("models/model.joblib", get_model),
                     ("models/metrics.json", get_metrics)):
    try:
        _load()
    except Exception as _error:  # noqa: BLE001 - any failure here means the file can't be used
        st.title("UFC Fight Predictor")
        st.error(app_checks.unreadable_message(_path, _error))
        st.stop()
WALK_FORWARD = load_walk_forward()


@st.cache_data
def roster(as_of: dt.date) -> pd.DataFrame:
    """Every fighter's stats going into a hypothetical fight on `as_of`,
    plus record, latest division and a unique dropdown label."""
    return fight_card.roster(*get_data(), as_of, ratings=ratings_as_of(as_of))


@st.cache_data
def ratings_as_of(as_of: dt.date):
    """Glicko ratings from fights before `as_of` (for the Fighters tab's rating history)."""
    return profiles.ratings_before(get_data()[0], as_of)


@st.cache_data
def head_to_head(a_id: str, b_id: str, as_of: dt.date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(past meetings, common opponents) before `as_of`, worked out once per matchup and date."""
    fights = get_data()[0]
    return (h2h.past_meetings(fights, get_names(), a_id, b_id, as_of),
            h2h.common_opponents(fights, a_id, b_id, as_of))


@st.cache_data
def records_as_of(as_of: dt.date) -> pd.DataFrame:
    return profiles.records(get_data()[0], as_of)


@st.cache_resource
def get_name_index() -> fight_card.NameIndex:
    # The raw fighter list (read-only, if present) only lets the card tell a fighter with no
    # UFC fight yet (a debut) from a name it doesn't recognise. It never reaches the model.
    # The fights give each fighter's latest weight class, for "Bruno Silva [Flyweight]".
    raw_names = fight_card.raw_fighter_names(DATA_ROOT / "data" / "raw" / "fighter.csv")
    fights_all, fighters_all = get_data()[:2]
    return fight_card.NameIndex(fighters_all, no_ufc_fights=raw_names, fights=fights_all)


# ---------- formatting helpers ----------
def fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    match kind:
        case "pct":
            return f"{v:.0%}"
        case "int":
            return f"{v:.0f}"
        case "2dp":
            return f"{v:.2f}"
        case "age":
            return f"{v:.1f}"
        case "height":
            return f"{int(v // 12)}' {v % 12:.0f}\""
        case "inches":
            return f'{v:.0f}"'
        case "streak":
            return "–" if v == 0 else (f"Won {v:.0f}" if v > 0 else f"Lost {-v:.0f}")
        case _:
            return str(v)


def probability_bar(a_name: str, b_name: str, p: float) -> str:
    """A horizontal bar split p : 1 - p, labelled with both names and percentages
    (so colour is never the only way to tell the fighters apart)."""
    a_name, b_name = html.escape(a_name), html.escape(b_name)
    swatch = ('<span style="display:inline-block;width:0.7em;height:0.7em;border-radius:2px;'
              'background:{};margin:0 0.35em;vertical-align:baseline"></span>')
    return (
        f'<div role="img" aria-label="{a_name} {p:.0%}, {b_name} {1 - p:.0%}" '
        'style="display:flex;gap:3px;height:14px;margin:0.25rem 0 0.35rem 0">'
        f'<div style="flex:{p:.4f} 1 0;background:{A_COLOR};border-radius:7px 0 0 7px"></div>'
        f'<div style="flex:{1 - p:.4f} 1 0;background:{B_COLOR};border-radius:0 7px 7px 0"></div></div>'
        '<div style="display:flex;justify-content:space-between;font-size:0.875rem;opacity:0.85;'
        'margin-bottom:0.75rem">'
        f'<span>{swatch.format(A_COLOR)}{a_name} {p:.0%}</span>'
        f'<span>{b_name} {1 - p:.0%}{swatch.format(B_COLOR)}</span></div>')


def favourite_calibration_chart(bins: pd.DataFrame, height: int = 320):
    """Favourite's predicted chance (10-point bins) vs how often the favourite won;
    point labels give the number of fights per bin; dashed line = perfect."""
    axis = alt.Axis(format="%")
    scale = alt.Scale(domain=[0.5, 1])
    diag = alt.Chart(pd.DataFrame({"x": [0.5, 1], "y": [0.5, 1]})).mark_line(
        color=MUTED, strokeDash=[4, 3], strokeWidth=1.2).encode(
        x=alt.X("x:Q", scale=scale), y=alt.Y("y:Q", scale=alt.Scale(domain=[0.4, 1])))
    base = alt.Chart(bins).encode(
        x=alt.X("predicted:Q", title="Predicted chance (10-point bins)",
                axis=axis, scale=scale),
        y=alt.Y("actual:Q", title="Favourite actually won", axis=axis,
                scale=alt.Scale(domain=[0.4, 1])),
        tooltip=[alt.Tooltip("bin:N", title="Bin"), alt.Tooltip("predicted:Q", title="Predicted", format=".1%"),
                 alt.Tooltip("actual:Q", title="Actually won", format=".1%"),
                 alt.Tooltip("fights:Q", title="Fights")])
    line = base.mark_line(color=A_COLOR, strokeWidth=2, point=alt.OverlayMarkDef(
        color=A_COLOR, size=70, filled=True))
    labels = halo_text(base.encode(text=alt.Text("fights:Q", format=",")), dy=-12, fontSize=11)
    return (diag + line + labels).properties(height=height)


def rating_history_chart(hist: pd.DataFrame):
    """One fighter's rating after each fight night, the ± 1.96 RD band, and the result
    of each fight shown by marker shape (not colour)."""
    x = alt.X("date:T", title=None)
    tooltip = [alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
               alt.Tooltip("opponent:N", title="Opponent"), alt.Tooltip("result:N", title="Result"),
               alt.Tooltip("rating:Q", title="Rating", format=".0f"),
               alt.Tooltip("rd:Q", title="RD (uncertainty)", format=".0f")]
    band = alt.Chart(hist).mark_area(color=A_COLOR, opacity=0.15).encode(
        x=x, y=alt.Y("low:Q", title="Rating after the fight night", scale=alt.Scale(zero=False)),
        y2="high:Q")
    line = alt.Chart(hist).mark_line(color=A_COLOR, strokeWidth=2).encode(x=x, y="rating:Q")
    points = alt.Chart(hist).mark_point(color=A_COLOR, size=80, filled=True).encode(
        x=x, y="rating:Q",
        shape=alt.Shape("result:N", title=None, scale=alt.Scale(
            domain=["Win", "Loss", "Draw", "No contest"], range=["circle", "cross", "diamond", "diamond"]),
            legend=alt.Legend(orient="top")),
        tooltip=tooltip)
    start_line = alt.Chart(pd.DataFrame({"y": [1500]})).mark_rule(
        color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
    return band + start_line + line + points


def running_accuracy_chart(run: pd.DataFrame, model_accuracy: float):
    """Your cumulative accuracy after each fight date, its 95% Wilson band, the model's
    walk-forward accuracy (dashed) and 50% (a coin). Reference lines are labelled in text."""
    x = alt.X("date:T", title="Fight date")
    pct = alt.Axis(format="%")
    tooltip = [alt.Tooltip("date:T", title="Up to", format="%d %b %Y"), alt.Tooltip("fights:Q", title="Scored"),
               alt.Tooltip("accuracy:Q", title="Accuracy", format=".0%"),
               alt.Tooltip("low:Q", title="95% low", format=".0%"), alt.Tooltip("high:Q", title="95% high", format=".0%")]
    band = alt.Chart(run).mark_area(color=A_COLOR, opacity=0.15).encode(
        x=x, y=alt.Y("low:Q", title="Your accuracy so far", axis=pct, scale=alt.Scale(domain=[0, 1])), y2="high:Q")
    line = alt.Chart(run).mark_line(color=A_COLOR, strokeWidth=2, point=alt.OverlayMarkDef(
        color=A_COLOR, size=50, filled=True)).encode(x=x, y="accuracy:Q", tooltip=tooltip)
    refs = pd.DataFrame({"y": [model_accuracy, 0.5],
                         "label": [f"model's walk-forward {model_accuracy:.1%}", "50% (a coin)"],
                         "dash": ["dashed", "solid"]})
    rules = alt.Chart(refs).mark_rule(color=MUTED, strokeWidth=1.2).encode(
        y="y:Q", strokeDash=alt.StrokeDash("dash:N", scale=alt.Scale(domain=["dashed", "solid"],
                                                                     range=[[5, 4], [1, 0]]), legend=None))
    labels = halo_text(alt.Chart(refs).encode(x=alt.value(0), y="y:Q", text="label:N"),
                       align="left", baseline="bottom", dx=4, dy=-3, fontSize=11)
    return band + rules + labels + line


def tier_dataframe(table: pd.DataFrame) -> None:
    right = st.column_config.TextColumn(alignment="right")
    st.dataframe(scorecard.tier_display(table), hide_index=True, width="stretch", column_config={
        "Fights": right, "Accuracy": right, "95% interval": right, "Log loss": right})


FOOTER = "Estimates from past results only. Not betting advice."


def freshness_banner() -> None:
    """Top of the Predict tab: how fresh the data is, with a quiet amber note past 3 weeks."""
    st.caption(freshness.freshness_text(data_end, dt.date.today()))
    if freshness.is_stale(data_end, dt.date.today()):
        st.badge(freshness.STALE_NOTE, icon=":material/schedule:", color="yellow")


def footer() -> None:
    st.space("medium")
    st.caption(FOOTER)
    st.caption(freshness.freshness_text(data_end, dt.date.today()) + ".")


TAPE = [  # (column, label, format)
    ("record", "UFC record (W-L)", "text"), ("glicko", "Glicko rating", "int"), ("age", "Age", "age"), ("height", "Height", "height"),
    ("reach", "Reach", "inches"), ("stance", "Stance", "text"), ("streak", "Current streak", "streak"),
    ("days_since_last", "Days since last fight", "int"), ("finish_rate", "Finish rate", "pct"),
    ("slpm", "Sig. strikes landed / min", "2dp"), ("sapm", "Sig. strikes absorbed / min", "2dp"),
    ("str_acc", "Striking accuracy", "pct"), ("str_def", "Striking defense", "pct"),
    ("kd_per15", "Knockdowns / 15 min", "2dp"), ("td_per15", "Takedowns / 15 min", "2dp"),
    ("td_acc", "Takedown accuracy", "pct"), ("td_def", "Takedown defense", "pct"),
    ("sub_per15", "Sub attempts / 15 min", "2dp"),
]


def cautions(f: pd.Series) -> list[str]:
    """Missing-data notes (low fight counts and layoffs are covered by low_data_reasons)."""
    out = []
    if pd.isna(f["age"]):
        out.append("date of birth unknown, so age is ignored")
    if pd.isna(f["reach"]):
        out.append("reach unknown, so reach is ignored")
    return out


# ---------- page ----------
fights, _ = get_data()
bundle = get_model()
data_end = fights["date"].max()

st.title("UFC Fight Predictor")
if journal.is_test_journal():
    st.warning(f"**{journal.TEST_BANNER}.** Saving to `{journal.journal_path()}`.", icon=":material/science:")
st.caption(f"Fight data through {data_end:%d %b %Y} (UFCStats). "
           "A learning project - not betting advice.")
for _note in app_checks.out_of_date(data_end, bundle.get("trained_on", ""), WALK_FORWARD.get("last_test_date", "")):
    st.warning(_note, icon=":material/update:")

predict_tab, card_tab, fighters_tab, journal_tab, perf_tab = st.tabs(
    ["Predict a fight", "Fight card", "Fighters", "Journal", "How good is the model?"])

with st.sidebar:
    st.header("Options")
    as_of = st.date_input(
        "Stats as of", value=dt.date.today(), min_value=dt.date(2001, 1, 1),
        help="Each fighter's numbers, including the Glicko rating, use only UFC fights before this date. "
             "Pick a past date to see what the model would have known then.")
    people = roster(as_of)
    divisions = ["All divisions"] + sorted(people["division"].unique())
    division = st.selectbox("Division (latest fight)", divisions)
    if division != "All divisions":
        people = people[people["division"] == division]

def method_section(a: pd.Series, b: pd.Series) -> None:
    """'How it might end' on the Predict tab. Returns early instead of stopping the script."""
    mb = get_method_model()
    if mb is None:
        return
    st.subheader("How it might end")
    o1, o2, _ = st.columns([1, 1, 2], vertical_alignment="bottom")
    rounds = o1.selectbox("Scheduled rounds", [3, 5], key="method_rounds")
    title = o2.checkbox("Title fight", key="method_title")
    weight = method.matchup_weight_class(a, b)
    probs = method.predict_method(mb, a, b, weight, rounds5=rounds == 5, title=title)
    st.metric("Goes the distance", f"{probs['Decision']:.0%}",
              help="Chance the fight ends in a decision (unanimous, split or majority)")
    st.write("  ·  ".join(f"**{k}** {v:.0%}" for k, v in probs.items()))
    st.caption("Based on both fighters' finishing and defensive tendencies, not on who wins: swapping "
               f"the fighters gives the same numbers. Weight class used: {weight} "
               "(their shared latest division; Other if they differ).")


def _use_fighter(key: str, label: str) -> None:
    st.session_state[key] = label


def fighter_search(labels: list[str]) -> None:
    """'Can't find a fighter?': typo-tolerant search with up to 3 suggestions. Nothing is
    picked until a suggestion's button is clicked."""
    with st.expander("Can't find a fighter? Search with typos allowed"):
        query = st.text_input("Fighter name", key="fighter_search",
                              placeholder="e.g. Kayla Harisson, Jose Aldo, Harrison Kayla")
        if not query.strip():
            return
        roster_ids = people.reset_index().set_index("fighter_id")["label"]
        index = fight_card.NameIndex(people.reset_index()[["fighter_id", "name"]])
        ids = fight_card.did_you_mean(index, query)
        if not ids:
            st.caption("No close match found. Check the spelling, or widen the division or date in the sidebar.")
            return
        st.caption("Did you mean:")
        for fid in ids:
            label = roster_ids[fid]
            n1, n2, n3 = st.columns([3, 1, 1], vertical_alignment="center")
            n1.write(label)
            n2.button("Use as Fighter A", key=f"use_a_{fid}", on_click=_use_fighter, args=("fighter_a", label))
            n3.button("Use as Fighter B", key=f"use_b_{fid}", on_click=_use_fighter, args=("fighter_b", label))


def predict_tab_body() -> None:
    """The Predict tab. Returns early instead of stopping the script, so the other tabs still show."""
    freshness_banner()
    labels = list(people.index)
    if len(labels) < 2:
        st.info("Not enough fighters for these options - widen the division or date.")
        return

    # Default: the most recent title fight before the chosen date, if both are listed.
    title = fights[(fights["title_fight"] == 1) & (fights["date"] < pd.Timestamp(as_of))]
    defaults = [0, 1]
    if len(title):
        last = title.iloc[-1]
        ids = people.reset_index().set_index("fighter_id")
        if last["r_id"] in ids.index and last["b_id"] in ids.index:
            defaults = [labels.index(ids.loc[last["r_id"], "label"]), labels.index(ids.loc[last["b_id"], "label"])]

    # A label kept from another division / date that isn't an option any more is dropped,
    # so the box falls back to its default instead of failing.
    for key in ("fighter_a", "fighter_b"):
        if key in st.session_state and st.session_state[key] not in labels:
            del st.session_state[key]
    c1, c2 = st.columns(2)
    a_label = c1.selectbox("Fighter A", labels, key="fighter_a", help="Type to search",
                           **({} if "fighter_a" in st.session_state else {"index": defaults[0]}))
    b_label = c2.selectbox("Fighter B", labels, key="fighter_b", help="Type to search",
                           **({} if "fighter_b" in st.session_state else {"index": defaults[1]}))
    fighter_search(labels)
    if a_label == b_label:
        st.warning("Fighter A and Fighter B are the same fighter: pick two different fighters to see a prediction.")
        return

    a, b = people.loc[a_label], people.loc[b_label]
    p, pushes = explain(bundle, matchup(a, b, bundle["features"]))

    # Head-to-head card. Left/right only follows the order picked above; the bar is
    # labelled with names and percentages, so colour is never the only cue.
    bands = get_band_model()
    if bands is not None:
        lo, hi, _ = uncertainty.band(bands, matchup(a, b, bundle["features"]),
                                     pushes["push"].sum() + intercept(bundle))
        ranges = [(lo, hi), (1 - hi, 1 - lo)]
    with st.container(border=True):
        m1, m2 = st.columns(2, gap="large")
        for i, (col, f, pf) in enumerate(((m1, a, p), (m2, b, 1 - p))):
            with col:
                st.subheader(f["name"], anchor=False)
                st.caption(freshness.last_fought_text(f.get("last_fight")))
                if freshness.long_layoff(f.get("last_fight"), as_of):
                    st.badge(freshness.LAYOFF_NOTE, icon=":material/schedule:", color="yellow")
                if low_data_reasons(f):
                    st.badge("Less reliable", icon=":material/warning:", color="yellow",
                             help="Few UFC fights or a long layoff: see the note below.")
                st.metric(f["name"], f"{pf:.0%}", help="Model's estimated chance this fighter wins",
                          label_visibility="collapsed")
                if bands is not None:
                    st.caption(uncertainty.range_text(*ranges[i]), help=uncertainty.LABEL)
        if bands is None:
            st.caption(uncertainty.STALE_NOTE)
        st.markdown(probability_bar(a["name"], b["name"], p), unsafe_allow_html=True)
        fav, fav_p = (a["name"], p) if p >= 0.5 else (b["name"], 1 - p)
        if fav_p < 0.55:
            st.write("**Close to a coin flip** - the stats don't clearly separate these two.")
        else:
            st.write(f"The model favours **{fav}** at **{fav_p:.0%}**. For context, the model's pick "
                     f"won {WALK_FORWARD['accuracy']:.0%} of {WALK_FORWARD['fights']:,} test fights "
                     f"({WALK_FORWARD['period']}).")

        with st.form("save_prediction", border=False):
            s1, s2 = st.columns([2, 3], vertical_alignment="bottom")
            fight_date = s1.date_input("Fight date", value=max(as_of, dt.date.today()),
                                       help="When the fight takes (or took) place")
            if s2.form_submit_button("Save this prediction"):
                journal.add(a["name"], b["name"], fight_date, p)
                st.success(f"Saved to the Journal: {a['name']} {p:.0%} vs {b['name']} {1 - p:.0%}.")

    low = [f"**{f['name']}** has " + " and ".join(r) for f in (a, b) if (r := low_data_reasons(f))]
    if low:
        st.warning("**Less reliable prediction.** " + "; ".join(low) + ".", icon="⚠️")
    for f in (a, b):
        notes = cautions(f)
        if notes:
            st.caption(f"**{f['name']}**: " + "; ".join(notes) + ".")

    if get_method_model() is not None:
        with st.container(border=True):
            method_section(a, b)

    # Stacked, full page width: side by side, the tape's fighter columns were clipped.
    left, right = st.container(), st.container()
    with left:
        st.subheader("Tale of the tape")
        tape = pd.DataFrame({
            "Stat": [lbl for _, lbl, _ in TAPE],
            a["name"]: [fmt(a[c], k) for c, _, k in TAPE],
            b["name"]: [fmt(b[c], k) for c, _, k in TAPE],
        })
        # A wide stat column and two equal fighter columns that share the rest of the width.
        st.dataframe(tape, hide_index=True, width="stretch", height=35 * len(TAPE) + 38,
                     column_config={"Stat": st.column_config.TextColumn(width=240),
                                    a["name"]: st.column_config.TextColumn(width="medium"),
                                    b["name"]: st.column_config.TextColumn(width="medium")})
        unused = [lbl for col, lbl, _ in TAPE if col in FEATURES and f"diff_{col}" not in bundle["features"]]
        st.caption(f"Shown for context but not used by the model: {', '.join(unused)}. "
                   "The Glicko rating already sums up a fighter's record and opponents' strength.")

    with right:
        st.subheader("Why this prediction")
        st.write(top_factors_sentence(pushes, a["name"], b["name"]))
        chart_df = pushes.assign(
            favours=np.where(pushes["push"] >= 0, a["name"], b["name"]),
            diff_text=pushes["difference"].map(lambda d: "unknown" if pd.isna(d) else f"{d:+.2f}"),
        )
        chart = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height=14).encode(
            x=alt.X("push:Q", title=f"← favours {b['name']}   |   favours {a['name']} →"),
            y=alt.Y("feature:N", sort=list(chart_df["feature"]), title=None,
                    axis=alt.Axis(labelLimit=0)),   # full stat names, no "…"
            color=alt.Color("favours:N", scale=alt.Scale(domain=[a["name"], b["name"]], range=[A_COLOR, B_COLOR]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("feature:N", title="Stat"),
                     alt.Tooltip("diff_text:N", title=f"{a['name']} minus {b['name']}"),
                     alt.Tooltip("push:Q", title="Push", format="+.3f"),
                     alt.Tooltip("favours:N", title="Favours")],
        )
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
        st.altair_chart(zero + chart, width="stretch", height=30 * len(chart_df) + 60)
        b0 = intercept(bundle)
        with st.expander("How to read this chart"):
            st.caption("Each bar = the model's weight for that stat × the standardized "
                       f"{a['name']}-minus-{b['name']} difference. The bars ({pushes['push'].sum():+.3f}) "
                       f"plus the model's intercept ({b0:+.3f}; zero because corners are ignored) give the "
                       f"log-odds {pushes['push'].sum() + b0:+.3f}, which an S-curve turns into the "
                       "percentages above. Unknown stats count as no difference.")

    st.subheader("Head to head")
    st.caption(f"Context only: the model does not use this information. "
               f"Only fights before {as_of:%d %b %Y} are included.")
    names = get_names()
    # Stacked, full width: side by side, the tables were too narrow and clipped columns.
    st.markdown("**Past meetings**")
    meetings, common = head_to_head(a["fighter_id"], b["fighter_id"], as_of)
    st.write(h2h.meetings_summary(meetings, a["name"], b["name"]))
    if not meetings.empty:
        st.table(meetings, hide_index=True)       # wraps long text; a dataframe clipped it at ~1100 px
    st.markdown("**Common opponents**")
    st.write(h2h.opponents_summary(common, a["name"], b["name"]))
    if not common.empty:
        st.table(h2h.opponents_table(common, names, a["name"], b["name"]), hide_index=True)

with predict_tab:
    predict_tab_body()
    footer()


def before_ufc_panels(lines, index, picks, as_of: dt.date) -> None:
    """Fight card tab: a small "Before the UFC" panel for each fighter with 2 or fewer UFC
    fights, or not in our data, read from the local cache (data/pro_history_raw). Never
    calls the API, and nothing here reaches the model or any prediction."""
    shown = [p for f in pro_records.card_fighters(lines, index, picks, get_data()[0], as_of)
             if (p := pro_records.panel(f, as_of, PRO_HISTORY_DIR))]
    if not shown:
        return
    st.markdown("##### Before the UFC")
    st.caption(f"Pro MMA records from before each fighter's UFC debut, for fighters with "
               f"{pro_records.MAX_UFC_FIGHTS} or fewer UFC fights. {pro_records.PANEL_LABEL}")
    for p in shown:
        with st.expander(p["title"]):
            st.caption(pro_records.PANEL_LABEL)
            st.markdown("  ·  ".join(p["facts"]))
            if p["rows"]:
                st.dataframe(pd.DataFrame(p["rows"]), hide_index=True, width="stretch")


with card_tab:
    st.subheader("Predict a whole fight card")
    event, event_date, sample = fight_card.sample_card(fights, get_names())
    # Defaults set once here (not as widget values) so "Use this example" can change them.
    for _key in ("card_as_of", "card_fight_date"):
        st.session_state.setdefault(_key, dt.date.today())

    def use_example(text: str, when: dt.date) -> None:
        """Fill the box with the example and date it like a real pre-fight prediction:
        "Stats as of" the day before the event, so its own fights aren't counted."""
        st.session_state.update(card_text=text, card_as_of=fight_card.example_as_of(when).date(),
                                card_fight_date=when, card_example_text=text)

    def leave_example() -> None:
        """Editing the box away from the example puts today's dates back (a pasted card
        defaults to today, as before)."""
        if st.session_state.get("card_example_text") not in (None, st.session_state.get("card_text")):
            st.session_state.update(card_as_of=dt.date.today(), card_fight_date=dt.date.today(),
                                    card_example_text=None)

    with st.expander("Example"):
        n_sample = len(fight_card.parse_card(sample))
        if n_sample == 0:
            st.caption(f"No example: no fight at {event} ({event_date:%d %b %Y}), the latest event in the "
                       f"data, has two fighters with an earlier UFC fight.")
        else:
            fewer = ("" if n_sample == 5 else
                     f" Only {n_sample} of its fights have two fighters with an earlier UFC fight (the model "
                     f"can't predict a UFC debut), so the example has {n_sample}.")
            st.caption(f"{'Five fights' if n_sample == 5 else f'{n_sample} fights'} from {event} "
                       f"({event_date:%d %b %Y}), the latest event in the data.{fewer} "
                       f"**Use this example** fills the box and sets \"Stats as of\" to the day before the "
                       f"event, so you see what the model would have said before that night.")
            st.code(sample, language=None)
            st.button("Use this example", key="card_use_example", on_click=use_example,
                      args=(sample, event_date.date()))
    card_text = st.text_area("Matchups, one per line", key="card_text", height=200, on_change=leave_example,
                             placeholder="Fighter A vs Fighter B\nFighter C vs. Fighter D",
                             help='Write "vs", "vs.", "v" or "v." between the names.')
    event_name = st.text_input("Event name (optional)", key="card_event_name", max_chars=120,
                               placeholder="e.g. UFC 330: Fighter A vs. Fighter B",
                               help="Used only as the title of the downloadable event report.")
    d1, d2 = st.columns(2)
    card_as_of = d1.date_input("Stats as of", min_value=dt.date(2001, 1, 1), key="card_as_of",
                               help="Each fighter's numbers use only UFC fights before this date.")
    card_date = d2.date_input("Fight date", key="card_fight_date",
                              help="When the event takes (or took) place; used when saving to the Journal")
    lines = fight_card.parse_card(card_text)
    if not lines:
        st.info("Paste the event's matchups above, one per line, e.g. \"Fighter A vs Fighter B\". "
                "See **Example** for a ready-made card.")
    else:
        card_people = roster(card_as_of).reset_index().set_index("fighter_id")
        index = get_name_index()
        all_names = index.names
        SKIP = fight_card.SKIP

        def describe(fid: str) -> str:
            if fid == SKIP:
                return "Skip this fight"
            if fid in card_people.index:
                return card_people.at[fid, "label"]
            return f"{all_names[fid]}  ·  no UFC history before {card_as_of:%d %b %Y}"

        everyone = sorted(all_names.index, key=lambda f: (all_names[f], f))
        picks = {}
        for line, side, query, m in fight_card.unresolved_names(lines, index):
            why = (m.reason if m.status != "not_found"
                   else "not found" + ("; closest names first" if m.suggestions else ""))
            options = [None, *m.suggestions, SKIP] + [f for f in everyone if f not in m.suggestions]
            picks[(line.number, side)] = st.selectbox(
                f"Line {line.number}, \"{query}\": {why}", options,
                format_func=lambda f: "Choose the right fighter…" if f is None else describe(f),
                key=f"card_pick_{line.number}_{side}_{fight_card.normalize_name(query)}")
            top = m.suggestions[:3]
            st.caption(("Did you mean: " + "; ".join(all_names[f] for f in top) + "? Pick one in the box above.")
                       if top else "No close match found: pick from the full list above, or skip the fight.")
            if fight_card.type_one_of(index, m):
                st.caption("Or say which one on the card, by typing the name as one of: " + "; ".join(
                    f"`{typed}`" + (f" ({about})" if about else "")
                    for typed, about in map(index.hint_parts, m.candidates)))
        ready, problems = fight_card.resolve_card(lines, index, card_people, picks)
        attention_needed = any(p["Status"] == fight_card.NEEDS_ATTENTION for p in problems)

        for line in lines:
            for name in fight_card.debut_names(line, index):
                st.info(fight_card.debut_sentence(name))
        if problems:
            st.dataframe(pd.DataFrame(problems), hide_index=True, width="stretch")
            st.caption("These lines aren't in the results. A fighter with no UFC fights before the "
                       "\"Stats as of\" date can't be predicted.")
        if attention_needed:
            st.warning("Some names need attention: pick the right fighter in each box above, "
                       "or delete that line to skip the fight. Predictions run once every name is settled.")
        elif not ready:
            st.info("No fights to predict yet.")
        else:
            keep_order = st.toggle("Keep card order", value=True,
                                   help="On: the order you pasted. Off: strongest picks first.")
            card_rows = [fight_card.predict_fight(bundle, card_people, fights, a_id, b_id, card_as_of, number=n,
                                                  method_bundle=get_method_model(), band_model=get_band_model())
                         for n, a_id, b_id in ready]
            table = fight_card.card_table(card_rows, keep_card_order=keep_order)
            # Default view: six narrow columns, so nothing scrolls sideways in a small window.
            st.dataframe(fight_card.compact_table(table), hide_index=True, width="stretch", column_config={
                "#": st.column_config.NumberColumn(width=36, help="Line on the card as pasted"),
                "Fight": st.column_config.TextColumn(width=248, help="Fighter A vs Fighter B"),
                "A / B": st.column_config.TextColumn(width=78, help="Win chance of fighter A / fighter B"),
                "Likely range (A / B)": st.column_config.TextColumn("Range A / B", width=100, help=uncertainty.LABEL),
                "Tier": st.column_config.TextColumn(width=58,
                                                    help="coin flip under 55%, lean 55–65%, strong over 65%"),
                "Flags": st.column_config.TextColumn(width=110, help="See \"Flags in full\" below")})
            expect = card_outlook.sentence(card_outlook.favourite_chances(table["A win chance"]))
            if expect:
                st.write(expect)
                st.caption(card_outlook.CAVEAT)
            with st.expander("Why the model picks who it picks"):
                st.caption("For each fight: the three inputs that push the prediction most toward the model's "
                           "pick, and the one that pushes most against it (the same breakdown as the Predict "
                           "tab's \"Why this prediction\" chart). Differences are pick minus opponent.")
                st.markdown(card_why.markdown(card_rows))
            with st.expander("Show all columns"):
                st.caption("Every column, as in the CSV download (scroll sideways in a narrow window).")
                st.dataframe(table, hide_index=True, width="stretch", column_config={
                    "Fight #": st.column_config.NumberColumn("#", width=40, help="Line on the card as pasted"),
                    "A win chance": st.column_config.NumberColumn(format="percent"),
                    "B win chance": st.column_config.NumberColumn(format="percent"),
                    "Range (A / B)": st.column_config.TextColumn(help=uncertainty.LABEL),
                    "Confidence": st.column_config.TextColumn(
                        "Tier", help="coin flip under 55%, lean 55–65%, strong over 65%"),
                    "Goes the distance": st.column_config.NumberColumn(format="percent")})
            notes = [f"- **{r['Fight #']}.** {r['Fighter A']} vs {r['Fighter B']}: {r['Flags']}"
                     for _, r in table.sort_values("Fight #").iterrows() if r["Flags"]]
            if notes:
                with st.expander(f"Flags in full ({len(notes)} fight{'s' if len(notes) != 1 else ''})"):
                    st.markdown("\n".join(notes))
            if get_band_model() is None:
                st.caption(uncertainty.STALE_NOTE)
            st.caption("Confidence: coin flip under 55%, lean 55–65%, strong over 65%.")
            with st.expander("What the columns mean"):
                st.caption("**A / B** = each fighter's win chance. "
                           "**Likely range (A / B)** = the likely range of each win chance, in % (see the Predict "
                           "tab). **Show all columns** adds the pick and **Goes the distance** = chance of a "
                           "decision, assuming a 3-round non-title fight; it's about how the fight ends, not who "
                           "wins. "
                           "Flags: **less reliable (little data)** = a fighter has fewer than 3 UFC fights; "
                           "**less reliable (layoff over a year)** = a fighter has been out more than 365 days; "
                           "**different divisions** = their latest weight classes differ; "
                           "**have met before** = they fought each other before the \"Stats as of\" date.")
            st.caption(f"**Save all to journal** saves the {len(table)} fight{'s' if len(table) != 1 else ''} "
                       f"in this table with the fight date {card_date:%d %b %Y}. Fights already in the "
                       "journal are skipped; lines that aren't in the table are never saved.")
            b1, b3, b2 = st.columns(3)
            b1.download_button("Download table (CSV)", fight_card.to_csv(table),
                               file_name=f"fight_card_{card_date:%Y-%m-%d}.csv", mime="text/csv")
            b3.download_button(
                "Download event report", event_report.build(table, event_name, card_date, data_end,
                                                            get_track_record()),
                file_name=f"event_report_{card_date:%Y-%m-%d}.html", mime="text/html",
                help="One self-contained HTML page (no internet needed) that prints on A4.")
            if b2.button("Save all to journal"):
                saved_rows, skipped_rows = journal.save_card(
                    list(zip(table["Fighter A"], table["Fighter B"], table["A win chance"])), card_date)
                saved, skipped = len(saved_rows), len(skipped_rows)
                st.success(f"Saved {saved} prediction{'s' if saved != 1 else ''} to the Journal; "
                           f"skipped {skipped} as duplicate{'s' if skipped != 1 else ''} "
                           "(same two fighters, fight date and model version).")
                confirm = [f"- Saved: {r['fighter_a']} {r['p_a']:.0%} vs {r['fighter_b']} {r['p_b']:.0%}, "
                           f"fight date {r['fight_date']}" for r in saved_rows]
                confirm += [f"- Skipped (already saved): {a} vs {b}" for a, b, _ in skipped_rows]
                st.markdown("\n".join(confirm))
        before_ufc_panels(lines, index, picks, card_as_of)
    footer()

def journal_scorecard(log: pd.DataFrame) -> None:
    """Below the Journal's running numbers: interval, tiers, log loss comparison and,
    from 30 scored predictions, a verdict and the calibration chart."""
    view = scorecard.journal_view(log)
    n = len(view)
    s = scorecard.summary(view)
    with st.container(border=True):
        st.markdown("**Scorecard**")
        st.caption(f"Accuracy 95% interval (Wilson): {s['low']:.0%} – {s['high']:.0%}, "
                   f"from {n} scored prediction{'s' if n != 1 else ''}, each counted from the favourite's side.")
        l1, l2, l3 = st.columns(3)
        l1.metric("Your log loss", f"{s['log_loss']:.3f}")
        l2.metric("Coin flip", f"{scorecard.COIN_FLIP_LOG_LOSS:.3f}")
        l3.metric("Model's walk-forward test", f"{WALK_FORWARD['log_loss']:.3f}")
        st.markdown("**Your accuracy over time**")
        run = scorecard.running_accuracy(log)
        if n < scorecard.MIN_RUNNING:
            st.caption(f"The running chart appears from {scorecard.MIN_RUNNING} scored predictions "
                       f"(you have {n}).")
        else:
            st.altair_chart(running_accuracy_chart(run, WALK_FORWARD["accuracy"]), width="stretch", height=300)
            st.caption("Solid blue line: your accuracy counting every scored prediction up to that fight date. "
                       "Shaded: its 95% Wilson interval, wide while there are few fights. Dashed grey line: the "
                       "model's walk-forward accuracy; solid grey line: 50%, a coin. Draws, no contests and "
                       "fights without a result are left out.")
        st.markdown("**Accuracy by confidence tier** (your hit rate; tier from the win chance when you saved it)")
        right = st.column_config.TextColumn(alignment="right")
        st.dataframe(scorecard.hit_rate_by_tier(log), hide_index=True, width="stretch", column_config={
            "Scored": st.column_config.NumberColumn(width="small"), "Right": right, "Hit rate": right})
        st.caption(f"\"{scorecard.TOO_FEW_TIER}\" until a tier has {scorecard.MIN_TIER} scored predictions. "
                   "A 50% pick that went either way counts as half right.")
        if n < scorecard.MIN_JOURNAL:
            st.info(scorecard.too_few(n))
        else:
            st.write(scorecard.log_loss_verdict(s["log_loss"], WALK_FORWARD["log_loss"]))
            st.write(scorecard.strong_vs_lean(scorecard.tier_table(view)))
            st.markdown("**Calibration (your scored predictions)**")
            st.altair_chart(favourite_calibration_chart(scorecard.calibration_bins(view)), width="stretch")
            st.caption("Dashed line = perfect. The number above each point is the predictions in that bin.")


def results_section(log: pd.DataFrame) -> None:
    """'Check for results': propose winners for pending predictions from the current data.
    Nothing is written until rows are ticked and "Write ticked results" is pressed."""
    st.subheader("Check for results")
    if note := st.session_state.pop("results_written", None):
        st.success(note)
    if not journal.pending(log).empty and st.button(
            "Check for results", help="Looks each waiting prediction up in the current data. Writes nothing."):
        st.session_state["result_proposals"] = results_helper.propose(log, *get_data())
        st.session_state["result_check_n"] = st.session_state.get("result_check_n", 0) + 1
    props = st.session_state.get("result_proposals")
    if journal.pending(log).empty:
        st.caption("No predictions are waiting for a result.")
        return
    if props is None:
        st.caption(f"After a data refresh, this finds results for waiting predictions: the same two fighters, "
                   f"within {results_helper.WINDOW_DAYS} days of the saved fight date. You tick which to write.")
        return
    found = props[props["status"] == results_helper.MATCH]
    other = props[props["status"] != results_helper.MATCH]
    if found.empty:
        st.info("No results found for the waiting predictions in the current data.")
    else:
        st.caption("Proposed results. **Nothing is written yet:** tick the rows that are right, then press "
                   "**Write ticked results**. The journal is backed up first.")
        check_n = st.session_state.get("result_check_n", 0)
        ticks = []
        with st.container(border=True):
            for r in found.itertuples():
                recorded = ("as a draw / no contest" if r.proposed_winner == journal.DRAW
                            else f"with **{r.proposed_winner}** as the winner")
                ticks.append(st.checkbox(
                    f"**{r.fighter_a} vs {r.fighter_b}** (saved for {r.fight_date}). In the data on "
                    f"{r.data_date}: {r.result}. Write it {recorded}.",
                    value=False, key=f"result_tick_{check_n}_{r.row}"))
        ticked = found[ticks]
        if st.button(f"Write ticked results ({len(ticked)})", disabled=ticked.empty):
            written, refused = results_helper.write_confirmed(list(zip(
                ticked["row"], ticked["fighter_a"], ticked["fighter_b"], ticked["proposed_winner"])))
            del st.session_state["result_proposals"]
            st.session_state["results_written"] = (
                f"Wrote {written} result{'s' if written != 1 else ''} to the journal."
                + ("" if not refused else " Not written: " + "; ".join(refused) + "."))
            st.rerun()
    if len(other):
        with st.expander(f"Still waiting ({len(other)}): no result proposed"):
            st.markdown("\n".join(f"- {r.fighter_a} vs {r.fighter_b} ({r.fight_date}): {r.reason}"
                                  for r in other.itertuples()))


def fighters_tab_body() -> None:
    """The Fighters tab: one fighter's profile, then a division leaderboard.
    Returns early instead of stopping the script, so the other tabs still show."""
    everyone = roster(as_of).reset_index()
    if everyone.empty:
        st.info(f"No fighters have a UFC fight before {as_of:%d %b %Y}: pick a later \"Stats as of\" date.")
        return
    names = get_names()
    recs = records_as_of(as_of)
    when = pd.Timestamp(as_of)
    st.caption(f"Everything here uses only UFC fights before {as_of:%d %b %Y} (the \"Stats as of\" date). "
               "Context only: this tab doesn't change any prediction.")

    # Default: the highest-rated active fighter (in the sidebar's division, if one is picked).
    pool = everyone if division == "All divisions" else everyone[everyone["division"] == division]
    active = pool[pool["last_fight"] >= when - pd.Timedelta(days=profiles.ACTIVE_DAYS)]
    start = (active if len(active) else pool if len(pool) else everyone).sort_values(
        ["glicko", "name"], ascending=[False, True]).iloc[0]["label"]
    labels = list(everyone["label"])
    label = st.selectbox("Fighter profile", labels, index=labels.index(start), help="Type to search")
    f = everyone.set_index("label").loc[label]
    fid = f["fighter_id"]

    st.subheader(f["name"])
    rank = profiles.division_rank(everyone, fid, as_of)
    # At ~1100 px the big numbers ("Featherweight", "24 Oct 2026") were cut to "Feathe…":
    # in this box only, values are a little smaller and may wrap instead of being clipped.
    st.markdown("<style>.st-key-profile_numbers [data-testid='stMetricValue'], "
                ".st-key-profile_numbers [data-testid='stMetricValue'] *, "
                ".st-key-profile_numbers [data-testid='stMetricLabel'] * "
                "{white-space: normal !important; overflow: visible !important; "
                "text-overflow: clip !important; overflow-wrap: break-word;} "
                ".st-key-profile_numbers [data-testid='stMetricValue'] {font-size: 1.35rem; line-height: 1.25;}"
                "</style>", unsafe_allow_html=True)
    numbers = st.container(key="profile_numbers")
    k = numbers.columns(4)
    k[0].metric("Division (latest fight)", f["division"])
    k[1].metric("UFC record (W-L-D)", recs.at[fid, "record"],
                help="No contests are listed separately, e.g. \"10-2-0, 1 NC\".")
    k[2].metric("Glicko rating", fmt(f["glicko"], "int"),
                help="The rating the model uses for a fight on the \"Stats as of\" date.")
    k[3].metric(f"Rank in {f['division']}", "–" if rank is None else f"#{rank[0]} of {rank[1]}",
                help=f"Among active fighters: last UFC fight within {profiles.ACTIVE_DAYS} days.")
    if rank is None:
        st.caption(f"Not ranked: last UFC fight {f['last_fight']:%d %b %Y}, more than "
                   f"{profiles.ACTIVE_DAYS} days before the \"Stats as of\" date.")
    d = numbers.columns(5)
    d[0].metric("Age", fmt(f["age"], "age"))
    d[1].metric("Height", fmt(f["height"], "height"))
    d[2].metric("Reach", fmt(f["reach"], "inches"))
    d[3].metric("Stance", fmt(f["stance"], "text"))
    d[4].metric("Last fight", f"{f['last_fight']:%d %b %Y}")
    if pd.isna(f["n_fights"]) or f["n_fights"] < MIN_FIGHTS:
        n = 0 if pd.isna(f["n_fights"]) else int(f["n_fights"])
        st.warning(f"**Less reliable.** {f['name']} has only {n} UFC fight{'s' if n != 1 else ''} "
                   "before this date, so the rating and averages rest on little cage time.", icon="⚠️")

    left, right = st.columns([1, 1], gap="large")   # equal widths so the fights table isn't clipped
    with left:
        st.markdown("**Glicko rating over time**")
        hist = profiles.rating_history_rd(fights, names, fid, as_of, ratings_as_of(as_of))
        if len(hist) < 3:
            st.info(f"{f['name']} has {len(hist)} UFC fight{'s' if len(hist) != 1 else ''} before this date: "
                    "a rating history needs at least 3.")
        else:
            st.altair_chart(rating_history_chart(hist), width="stretch", height=320)
            st.caption("Everyone starts at 1500 (dashed line). Each point is the rating after one fight night "
                       "(circle = win, cross = loss, diamond = draw or no contest). Shaded: rating ± "
                       "1.96 × RD, Glicko's usual 95% range; it is wide after a debut or a long layoff.")
    with right:
        st.markdown("**Last 5 fights**")
        st.dataframe(profiles.last_fights(fights, names, fid, as_of), hide_index=True, width="stretch",
                     column_config={"Date": st.column_config.TextColumn(width=90),
                                    "Result": st.column_config.TextColumn(width=60),
                                    "Method": st.column_config.TextColumn(width=150)})

    st.subheader("Division leaderboard")
    all_divs = sorted(everyone["division"].unique())
    pick = division if division in all_divs else f["division"]
    div = st.selectbox("Leaderboard division", all_divs, index=all_divs.index(pick))
    board = profiles.leaderboard(everyone, recs, div, as_of)
    st.caption(f"Top {profiles.TOP_N} active fighters (last UFC fight within {profiles.ACTIVE_DAYS} days "
               f"of {as_of:%d %b %Y}) by Glicko rating.")
    with st.expander("About these ratings"):
        st.caption("Ratings are one pool across all divisions, so "
                   "comparing ratings between divisions is only a loose guide. Division = weight class of "
                   "the fighter's latest fight.")
    if board.empty:
        st.info(f"No active fighters in {div} as of {as_of:%d %b %Y}.")
    else:
        st.dataframe(board, hide_index=True, width="stretch")


with fighters_tab:
    fighters_tab_body()
    footer()

with journal_tab:
    st.subheader("Prediction journal")
    log = journal.load()
    problems = journal.integrity_problems(log) if not log.empty else pd.DataFrame()
    if len(problems):
        st.warning("**The journal has entries that look wrong.** Nothing has been changed or deleted: "
                   "check these rows in the file yourself.\n\n"
                   + "\n".join(f"- Row {r.row} ({r.fighters}): {r.problem}" for r in problems.itertuples()))
    bad_chances = len(problems) and problems["problem"].str.contains("is not a chance").any()
    if not log.empty:
        waiting = journal.pending_by_date(log)
        n_wait = int(waiting["Waiting"].sum()) if len(waiting) else 0
        st.metric("Waiting for a result", f"{n_wait} of {len(log)}",
                  help="Saved predictions with no winner recorded yet")
        for when, n, fights_text in waiting.itertuples(index=False):
            with st.expander(f"Event date {when}: {n} waiting"):
                st.markdown("\n".join(f"- {f}" for f in fights_text.split("; ")))
    if log.empty:
        st.info("No saved predictions yet. Pick a matchup on **Predict a fight** and press "
                "**Save this prediction**; come back after the fight to record the winner.")
    elif bad_chances:
        st.info("Scoring is paused until the win chances listed above are fixed in the file.")
        st.dataframe(log, hide_index=False, width="stretch")
    else:
        sc = journal.score(log)
        k1, k2, k3 = st.columns(3)
        k1.metric("Finished fights scored", f"{sc['finished']} of {len(log)}")
        k2.metric("Accuracy", "–" if sc["accuracy"] is None else f"{sc['accuracy']:.0%}",
                  help="How often the model's favourite won")
        k3.metric("Log loss", "–" if sc["log_loss"] is None else f"{sc['log_loss']:.3f}",
                  help=f"Lower is better; a coin flip scores 0.693. Model's walk-forward test: "
                       f"{WALK_FORWARD['log_loss']:.3f}")
        if sc["finished"] == 0:
            st.caption("Record a winner below to start scoring. Draws and no contests aren't scored.")
        elif sc["finished"] < 20:
            st.caption(f"Only {sc['finished']} finished fight(s): expect these numbers to swing a lot.")
        if sc["finished"] > 0:
            journal_scorecard(log)

        all_journal_cols = st.toggle("Show all columns", value=False, key="journal_all_columns",
                                     help="Also show when each prediction was saved and the model version.")
        shown = log.rename(columns={
            "saved_at": "Saved", "fighter_a": "Fighter A", "fighter_b": "Fighter B",
            "fight_date": "Fight date", "p_a": "A win chance", "p_b": "B win chance",
            "model_version": "Model version", "actual_winner": "Actual winner"})
        st.dataframe(shown, hide_index=True, width="stretch",
                     column_order=None if all_journal_cols else
                     ["Fighter A", "Fighter B", "Fight date", "A win chance", "B win chance", "Actual winner"],
                     column_config={
                         "Fighter A": st.column_config.TextColumn(width=140),
                         "Fighter B": st.column_config.TextColumn(width=140),
                         "Fight date": st.column_config.TextColumn(width=90),
                         "A win chance": st.column_config.NumberColumn("A win", format="percent", width=70),
                         "B win chance": st.column_config.NumberColumn("B win", format="percent", width=70),
                         "Actual winner": st.column_config.TextColumn(width=130)})

        results_section(log)

        st.subheader("Record a result")
        r1, r2 = st.columns(2)
        pending = log["actual_winner"].eq("")
        order = list(log.index[pending]) + list(log.index[~pending])
        idx = r1.selectbox("Prediction", order, format_func=lambda i: (
            f"{log.at[i, 'fighter_a']} vs {log.at[i, 'fighter_b']} ({log.at[i, 'fight_date']})"
            + ("" if pending[i] else f" · {log.at[i, 'actual_winner']}")))
        row = log.loc[idx]
        if dt.date.fromisoformat(row["fight_date"]) > dt.date.today():
            r2.info("This fight hasn't happened yet.")
        else:
            choices = ["Not decided yet", row["fighter_a"], row["fighter_b"], journal.DRAW]
            current = row["actual_winner"] or "Not decided yet"
            winner = r2.radio("Actual winner", choices, index=choices.index(current), key=f"winner_{idx}")
            if r2.button("Save result", key=f"save_result_{idx}"):
                journal.set_result(idx, "" if winner == "Not decided yet" else winner)
                st.rerun()
    jp = journal.journal_path()
    shown = (lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)
    if jp.exists():
        st.download_button("Download journal as CSV", journal.export_bytes(jp), file_name="predictions.csv",
                           mime="text/csv", help="Saves a copy to your computer; nothing is sent anywhere.")
    st.caption(f"Stored privately in `{shown(jp)}` (not committed to git). Before every change, the previous "
               f"version is copied to `{shown(journal.backup_dir(jp))}` (newest {journal.KEEP_BACKUPS} kept).")
    footer()

with perf_tab:
    m = get_metrics()
    wf = WALK_FORWARD
    st.subheader("Walk-forward test")
    k1, k2, k3 = st.columns(3)
    k1.metric("Accuracy", f"{wf['accuracy']:.1%}", help="How often the model's favourite won")
    k2.metric("Log loss", f"{wf['log_loss']:.3f}", help="Lower is better; a coin flip scores 0.693.")
    k3.metric("Test fights", f"{wf['fights']:,}", help=wf["period"])
    st.write(f"**Headline: {wf['accuracy']:.1%} accuracy, log loss {wf['log_loss']:.3f}** on "
             f"**{wf['fights']:,} fights** ({wf['period']}).")
    with st.expander("How these were tested"):
        st.write("Each year was predicted by a model "
                 "trained only on fights before 1 January of that year (walk-forward testing). "
                 f"The app uses the same recipe retrained on every fight up to {data_end:%b %Y}.")

    wfp = get_walk_forward_predictions()
    if wfp is None:
        st.info("Run python src/evaluate.py to see the walk-forward calibration and confidence tiers.")
    else:
        view = scorecard.favourite_view(wfp["p_a"], wfp["a_won"])
        tiers = scorecard.tier_table(view)
        st.subheader("Walk-forward: confidence tiers and calibration")
        st.caption(f"The same {len(view):,} test fights, each counted once from the favourite's side.")
        # Stacked, full width: side by side, the tier table scrolled sideways on narrow screens.
        t1, t2 = st.container(), st.container()
        with t1:
            st.markdown("**Accuracy by confidence tier**")
            tier_dataframe(tiers)
            st.write(scorecard.strong_vs_lean(tiers))
            st.caption("Tiers are the app's own: coin flip under 55%, lean 55–65%, strong over 65%. "
                       "95% interval = Wilson interval for the accuracy.")
        with t2:
            st.markdown("**Calibration (walk-forward)**")
            st.altair_chart(favourite_calibration_chart(scorecard.calibration_bins(view)), width="stretch")
            st.caption("Dashed line = perfect. The number above each point is the fights in that bin.")

    st.subheader("Where it is weaker (descriptive only)")
    st.warning(error_analysis.WARNING, icon=":material/info:")
    weak = get_error_analysis()
    if weak is None:
        st.info("Run `python src/error_analysis.py` to see accuracy and log loss by slice.")
    else:
        st.dataframe(error_analysis.display_table(weak), hide_index=True, width="stretch",
                     height=35 * (len(weak) + 1) + 3, column_config={
                         "Slice": st.column_config.TextColumn(width=170),
                         "Group": st.column_config.TextColumn(width=115),
                         "Fights": st.column_config.TextColumn(width=55, alignment="right"),
                         "Accuracy (95% interval)": st.column_config.TextColumn(width=145, alignment="right"),
                         "Log loss (95% interval)": st.column_config.TextColumn(width=150, alignment="right")})
        st.caption("The walk-forward test fights, sliced six ways; 95% bootstrap intervals. "
                   f"Groups under {error_analysis.MIN_FIGHTS} fights say \"{error_analysis.TOO_FEW}\". "
                   + ("In these test fights, no group's log loss interval is clear of another's in the same slice. "
                      if not any("was harder" in r for r in error_analysis.readings(weak)) else
                      "Some groups' log loss intervals don't overlap: see the report, and remember that many "
                      "slices produce some gaps by chance. ")
                   + "Details: `reports/error_analysis.md`.")

    st.subheader("Single test window")
    st.write(f"The table below is a single test window: {m['test_fights']:,} fights "
             f"({m['test_period'].replace(' to ', ' – ')}), trained on "
             f"{m['train_period'].replace(' to ', ' – ')}. That window happened to be one of the "
             "model's better periods, so its numbers are higher than the headline.")

    rows = {"Our model (single window)": m["results"]["model (test)"], **m["baselines"]}
    # Shown as text so a missing value reads "–", not "None". Same display as before:
    # percent with up to 2 decimals (64.64%, 50%), log loss and Brier to 3 decimals.
    def pct_text(v):
        return "–" if v is None else f"{v * 100:.2f}".rstrip("0").rstrip(".") + "%"

    def dp3_text(v):
        return "–" if v is None else f"{v:.3f}"

    perf = pd.DataFrame([
        {"Method": k[:1].upper() + k[1:],
         "Accuracy": pct_text(v.get("accuracy")), "Log loss (lower = better)": dp3_text(v.get("log_loss")),
         "Brier (lower = better)": dp3_text(v.get("brier"))} for k, v in rows.items()])
    right = st.column_config.TextColumn(alignment="right")
    st.dataframe(perf, hide_index=True, width="stretch", column_config={
        "Accuracy": right, "Log loss (lower = better)": right, "Brier (lower = better)": right,
    })
    st.caption("Accuracy = how often the favourite won. Log loss and Brier score judge the percentages "
               "themselves and punish confident wrong answers. 'Always pick red corner' uses the corner, "
               "which UFC tends to give the favourite; our model deliberately ignores corners.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Can you trust the percentages?")
        st.caption("Calibration on the single test window above.")
        cal = pd.DataFrame(m["calibration"])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color=MUTED, strokeDash=[4, 3], strokeWidth=1.2).encode(x="x:Q", y="y:Q")
        pct = alt.Axis(format="%")
        line = alt.Chart(cal).mark_line(color=A_COLOR, strokeWidth=2, point=alt.OverlayMarkDef(
            color=A_COLOR, size=80, filled=True, stroke="white", strokeWidth=2)).encode(
            x=alt.X("predicted:Q", title="Model's predicted win chance", axis=pct, scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("actual:Q", title="How often that fighter actually won", axis=pct, scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("predicted:Q", title="Predicted", format=".0%"),
                     alt.Tooltip("actual:Q", title="Actually won", format=".0%"),
                     alt.Tooltip("fights:Q", title="Fights")])
        st.altair_chart(diag + line, width="stretch", height=380)
        st.caption("Dashed line = perfect: when the model says 70%, that fighter wins 70% of the time. "
                   "Points close to it mean the percentages can be taken at face value.")
    with c2:
        st.subheader("What the model has learned")
        w = pd.DataFrame(m["weights"])
        bars = alt.Chart(w).mark_bar(color=A_COLOR, cornerRadiusEnd=4, height=14).encode(
            x=alt.X("weight_per_sd:Q", title=["← having more of it hurts", "helps you win →"],
                    # 2 lines, right-aligned so they extend left under the stat names: at ~1100 px
                    # a centred one-line title was clipped ("…helps y").
                    axis=alt.Axis(titleAnchor="end", titleAlign="right")),
            y=alt.Y("feature:N", sort=alt.EncodingSortField("weight_per_sd", order="descending"), title=None,
                    axis=alt.Axis(labelLimit=0)),   # full stat names, no "…"
            tooltip=[alt.Tooltip("feature:N", title="Stat"),
                     alt.Tooltip("weight_per_sd:Q", title="Weight per 1 SD", format="+.3f"),
                     alt.Tooltip("odds_multiplier_per_sd:Q", title="Odds × per 1 SD", format=".2f"),
                     alt.Tooltip("one_sd_equals:Q", title="1 SD equals", format=".2f")])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
        st.altair_chart(zero + bars, width="stretch", height=30 * len(w) + 40)
        st.caption("Weights are per 1 standard deviation (SD), so stats measured in different units "
                   "can be compared. Hover a bar to see what 1 SD is for that stat.")
    footer()

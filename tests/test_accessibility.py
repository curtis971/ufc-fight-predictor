"""Accessibility guards: colour contrast (WCAG 2.1) in the light and dark themes, and
nothing that relies on colour alone.

Colours are read from app.py and .streamlit/config.toml (app.py isn't imported:
importing it would start the Streamlit page).
Run from the project folder:  python -m pytest tests/test_accessibility.py
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
THEME = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]


def constant(name: str) -> str:
    return re.search(rf'{name}\s*=\s*"(#[0-9a-fA-F]{{6}})"', APP).group(1)


def two_constants(a: str, b: str) -> tuple[str, str]:
    m = re.search(rf'{a}, {b}\s*=\s*"(#[0-9a-fA-F]{{6}})",\s*"(#[0-9a-fA-F]{{6}})"', APP)
    return m.group(1), m.group(2)


def luminance(h: str) -> float:
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(h[i:i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


BACKGROUNDS = [THEME["light"]["backgroundColor"], THEME["dark"]["backgroundColor"]]


def test_contrast_helper_matches_known_values():
    assert round(contrast("#000000", "#ffffff"), 2) == 21.0
    assert round(contrast("#777777", "#ffffff"), 2) == 4.48


def test_theme_text_and_primary_colours():
    for mode in ("light", "dark"):
        t = THEME[mode]
        assert contrast(t["textColor"], t["backgroundColor"]) >= 4.5
        assert contrast(t["primaryColor"], t["backgroundColor"]) >= 3.0      # toggles, focus rings
        assert contrast(t["linkColor"], t["backgroundColor"]) >= 4.5


def test_chart_graphics_reach_3_to_1_in_both_themes():
    a, b = two_constants("A_COLOR", "B_COLOR")
    for colour in (a, b, constant("MUTED")):
        for bg in BACKGROUNDS:
            assert contrast(colour, bg) >= 3.0, (colour, bg)


def test_small_chart_text_uses_the_halo():
    text, halo = two_constants("LABEL_TEXT", "LABEL_HALO")
    assert contrast(text, halo) >= 4.5
    # Every mark_text in the app goes through halo_text (no bare grey text on the chart).
    bare = [ln for ln in APP.splitlines() if "mark_text(" in ln and "halo" not in ln and "LABEL_" not in ln]
    assert bare == [], bare


def test_nothing_relies_on_colour_alone():
    # Win / loss / draw markers differ in shape, not only colour.
    assert 'range=["circle", "cross", "diamond", "diamond"]' in APP
    # Reference lines differ in dash and carry text labels.
    assert '"dash": ["dashed", "solid"]' in APP and '"50% (a coin)"' in APP
    # The probability bar names both fighters and their percentages.
    assert 'f\'<span>{swatch.format(A_COLOR)}{a_name} {p:.0%}</span>\'' in APP


def test_narrow_window_layout_guards():
    """At ~1100 px these used to clip (checked with screenshots, 1 Dec 2026): the Fighters tab's
    big numbers ("Feathe…"), the head-to-head tables and the weights chart title ("…helps y")."""
    assert 'st.container(key="profile_numbers")' in APP and ".st-key-profile_numbers" in APP
    assert "white-space: normal !important" in APP
    assert "st.table(meetings, hide_index=True)" in APP
    assert "st.table(h2h.opponents_table(" in APP
    assert 'titleAnchor="end"' in APP

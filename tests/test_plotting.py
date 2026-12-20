"""Tests for the colour scheme and Matplotlib style in ``noblackbox.plotting``.

Matplotlib is imported here under the plotting-helper exception in
``tests/CLAUDE.md``: only to read and restore rcParams and to normalise
colours. No figures are drawn.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import matplotlib as mpl
import numpy as np
import pytest

from noblackbox import plotting

HEX_COLOUR = re.compile(r"#[0-9a-f]{6}")

COLOUR_NAMES = [
    "PLASTER",
    "PLASTER_DEEP",
    "EUCALYPTUS",
    "BEIGE",
    "CARD",
    "EUCALYPTUS_DEEP",
    "TERRACOTTA",
    "SLATE",
    "OCHRE",
    "INK",
    "MUTED",
    "GRID",
    "EUCALYPTUS_TINT",
    "TERRACOTTA_TINT",
    "SLATE_TINT",
    "OCHRE_TINT",
    "DARK_BACKGROUND",
    "DARK_CARD",
    "DARK_BORDER",
    "DARK_CODE_BACKGROUND",
    "DARK_TEXT",
    "DARK_MUTED",
    "DARK_HEADING",
    "DARK_LINK",
    "DARK_DATE_BACKGROUND",
    "DARK_TAG_BACKGROUND",
]

# The dark-mode colours used for text on DARK_BACKGROUND.
DARK_TEXT_NAMES = ["DARK_TEXT", "DARK_MUTED", "DARK_HEADING", "DARK_LINK"]

# The settings apply_style changes. It must leave every other rcParams setting alone.
STYLE_KEYS = {
    "figure.dpi",
    "figure.facecolor",
    "savefig.facecolor",
    "axes.facecolor",
    "font.size",
    "text.color",
    "axes.labelcolor",
    "axes.titlecolor",
    "axes.edgecolor",
    "axes.titlesize",
    "axes.titleweight",
    "axes.spines.top",
    "axes.spines.right",
    "axes.grid",
    "axes.prop_cycle",
    "grid.color",
    "grid.linewidth",
    "xtick.color",
    "ytick.color",
    "lines.linewidth",
    "legend.frameon",
}


def _relative_luminance(hex_colour: str) -> float:
    """WCAG 2 relative luminance of an sRGB colour given as '#rrggbb'."""
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


@pytest.fixture(autouse=True)
def _restore_rcparams() -> Iterator[None]:
    """Undo any rcParams changes made by a test, so global state does not leak."""
    with mpl.rc_context():
        yield


# -- Colour constants -----------------------------------------------------------


@pytest.mark.parametrize("name", COLOUR_NAMES, ids=COLOUR_NAMES)
def test_colour_constant_is_seven_character_lowercase_hex(name: str) -> None:
    colour = getattr(plotting, name)

    assert isinstance(colour, str)
    assert HEX_COLOUR.fullmatch(colour), f"{name} = {colour!r} is not '#rrggbb' in lowercase"


def test_series_is_eucalyptus_deep_terracotta_slate_ochre_in_order() -> None:
    assert plotting.SERIES == (
        plotting.EUCALYPTUS_DEEP,
        plotting.TERRACOTTA,
        plotting.SLATE,
        plotting.OCHRE,
    )


def test_series_is_a_tuple() -> None:
    """A tuple, so the shared scheme cannot be changed in place by a caller."""
    assert isinstance(plotting.SERIES, tuple)


def test_series_colours_are_distinct() -> None:
    assert len(set(plotting.SERIES)) == len(plotting.SERIES)


def _contrast(foreground: str, background: str) -> float:
    """WCAG contrast ratio (L1 + 0.05) / (L2 + 0.05), lighter colour on top."""
    lighter, darker = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("PLASTER_DEEP", 5.0), ("EUCALYPTUS_DEEP", 6.6)],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_site_text_colours_have_documented_contrast_on_beige(name: str, expected: float) -> None:
    """Links and headings sit on the beige page, at the ratios the source comments give."""
    contrast = _contrast(getattr(plotting, name), plotting.BEIGE)

    # The source comments round the ratio to one decimal place, so allow half a unit
    # in that place.
    np.testing.assert_allclose(contrast, expected, atol=0.05)


def test_site_text_colours_meet_wcag_aa_on_beige() -> None:
    """Body text, captions, links and headings all reach 4.5:1 on the page."""
    for name in ("INK", "MUTED", "PLASTER_DEEP", "EUCALYPTUS_DEEP"):
        assert _contrast(getattr(plotting, name), plotting.BEIGE) >= 4.5, name


@pytest.mark.parametrize(
    ("name", "expected"),
    [("DARK_TEXT", 13.0), ("DARK_MUTED", 7.0), ("DARK_HEADING", 9.0), ("DARK_LINK", 9.0)],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_dark_text_colours_have_documented_contrast_on_dark_background(
    name: str, expected: float
) -> None:
    """Dark-mode text sits on DARK_BACKGROUND at the ratios the source comments give."""
    contrast = _contrast(getattr(plotting, name), plotting.DARK_BACKGROUND)

    # The source comments round the ratio to a whole number, so allow half a unit.
    np.testing.assert_allclose(contrast, expected, atol=0.5)


@pytest.mark.parametrize("name", DARK_TEXT_NAMES, ids=DARK_TEXT_NAMES)
def test_dark_text_colours_reach_documented_minimum_contrast(name: str) -> None:
    """The dark-mode comment says every text colour reaches at least 5.6:1."""
    assert _contrast(getattr(plotting, name), plotting.DARK_BACKGROUND) >= 5.6


# -- apply_style ----------------------------------------------------------------


def test_apply_style_returns_none() -> None:
    assert plotting.apply_style() is None


def test_apply_style_sets_colour_cycle_to_series_in_order() -> None:
    """Lines plotted without a colour take the series colours in order."""
    plotting.apply_style()

    colours = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert [mpl.colors.to_hex(c) for c in colours] == list(plotting.SERIES)


@pytest.mark.parametrize(
    ("key", "constant"),
    [
        ("text.color", "INK"),
        ("axes.labelcolor", "INK"),
        ("axes.titlecolor", "INK"),
        ("axes.edgecolor", "MUTED"),
        ("xtick.color", "MUTED"),
        ("ytick.color", "MUTED"),
        ("grid.color", "GRID"),
    ],
    ids=lambda v: v,
)
def test_apply_style_sets_text_axis_and_grid_inks(key: str, constant: str) -> None:
    plotting.apply_style()

    assert mpl.colors.to_hex(mpl.rcParams[key]) == getattr(plotting, constant)


@pytest.mark.parametrize(
    "key",
    ["figure.facecolor", "savefig.facecolor", "axes.facecolor"],
    ids=lambda v: v,
)
def test_apply_style_keeps_a_white_background(key: str) -> None:
    plotting.apply_style()

    assert mpl.colors.to_hex(mpl.rcParams[key]) == "#ffffff"


def test_apply_style_turns_the_grid_on() -> None:
    """The style sets a grid colour, so the grid must be shown for it to matter."""
    plotting.apply_style()

    assert mpl.rcParams["axes.grid"] is True


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("figure.dpi", 110.0),
        ("font.size", 10.5),
        ("axes.titlesize", 11.0),
        ("grid.linewidth", 0.6),
        ("lines.linewidth", 2.0),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_apply_style_sets_numeric_layout(key: str, expected: float) -> None:
    plotting.apply_style()

    # The values are set exactly; the tolerance only absorbs float representation.
    np.testing.assert_allclose(float(mpl.rcParams[key]), expected, rtol=1e-12)


def test_apply_style_makes_titles_bold() -> None:
    plotting.apply_style()

    assert mpl.rcParams["axes.titleweight"] == "bold"


@pytest.mark.parametrize("key", ["axes.spines.top", "axes.spines.right"], ids=lambda v: v)
def test_apply_style_hides_top_and_right_spines(key: str) -> None:
    plotting.apply_style()

    assert mpl.rcParams[key] is False


def test_apply_style_draws_legends_without_a_frame() -> None:
    plotting.apply_style()

    assert mpl.rcParams["legend.frameon"] is False


def test_apply_style_changes_only_the_documented_settings() -> None:
    """Every rcParam outside the documented list keeps its value."""
    before = dict(mpl.rcParams)

    plotting.apply_style()

    after = dict(mpl.rcParams)
    changed = {key for key in before if before[key] != after[key]}
    assert changed <= STYLE_KEYS, f"unexpected changes: {sorted(changed - STYLE_KEYS)}"


def test_apply_style_is_idempotent() -> None:
    """Calling it twice gives the same rcParams as calling it once."""
    plotting.apply_style()
    once = dict(mpl.rcParams)

    plotting.apply_style()

    assert dict(mpl.rcParams) == once

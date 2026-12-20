"""Colour scheme and Matplotlib style shared by the notes, the site and figures.

The ``DARK_*`` constants are for the site only: figures stay white in dark mode.
``docs/conf.py`` builds the site's themes from these constants. See "Figures" in
``docs/CLAUDE.md`` for the scheme and how to use it.
"""

from __future__ import annotations

import matplotlib as mpl

# -- Site accents -----------------------------------------------------------------
# For the site's links, highlights and backgrounds, not for figures.
PLASTER = "#ddb3a6"  # plaster pink: brand fill
PLASTER_DEEP = "#9a5444"  # links; 5.0:1 contrast on BEIGE
EUCALYPTUS = "#7fa39d"  # highlights: rules and underlines, never text
BEIGE = "#f7f1e8"  # page background
CARD = "#fffcf7"  # sidebar, code and panel background on the beige page

# -- Series colours for figures --------------------------------------------------
# Use them in this order. Checked with a colour vision deficiency simulation
# (Machado et al. 2009, full severity): every pair stays at least Delta E 14.1
# apart for deuteranopia, protanopia and tritanopia. Ochre is light (2.6:1 on
# white), so use it for lines at least 2 pt wide, fills or large markers.
EUCALYPTUS_DEEP = "#3b5b57"  # also the site's headings; 6.6:1 contrast on BEIGE
TERRACOTTA = "#c46f5c"
SLATE = "#5b6fa8"
OCHRE = "#c99a3a"
SERIES = (EUCALYPTUS_DEEP, TERRACOTTA, SLATE, OCHRE)

# -- Inks for text, axes and grid lines ------------------------------------------
INK = "#2e2a28"
MUTED = "#6e6661"
GRID = "#e9e1d6"

# -- Light tints, for backgrounds and shaded regions -----------------------------
EUCALYPTUS_TINT = "#e4eeec"
TERRACOTTA_TINT = "#f8e9e3"
SLATE_TINT = "#e6eaf4"
OCHRE_TINT = "#f8eedb"

# -- Dark mode, for the site only ------------------------------------------------
# The same plaster and eucalyptus on a warm charcoal. Every text colour reaches at
# least 5.6:1 on DARK_BACKGROUND. Figures don't change: they keep their white
# background and series colours, framed by a DARK_CARD panel.
DARK_BACKGROUND = "#221e1d"  # page background
DARK_CARD = "#2c2725"  # sidebar, panels and figure frames
DARK_BORDER = "#3e3734"  # hairlines and borders
DARK_CODE_BACKGROUND = "#2a2524"  # code blocks
DARK_TEXT = "#ece4dc"  # body text; 13:1 on DARK_BACKGROUND
DARK_MUTED = "#b3a8a0"  # captions and secondary text; 7:1
DARK_HEADING = "#a3c7c0"  # headings, light eucalyptus; 9:1
DARK_LINK = "#e8b9aa"  # links, light plaster; 9:1
DARK_DATE_BACKGROUND = "#2f4441"  # note, tip and hint admonitions
DARK_TAG_BACKGROUND = "#4a3530"  # highlights; important, warning and caution admonitions


def apply_style() -> None:
    """Set Matplotlib's defaults to the notes' figure style.

    Call it once, in a notebook's first figure cell. It changes
    ``matplotlib.rcParams`` for the rest of the session, including the colour
    cycle (``SERIES``) and a white figure background.
    """
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": MUTED,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.prop_cycle": mpl.cycler(color=list(SERIES)),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )

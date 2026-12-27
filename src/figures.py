"""
figures.py

Common style of all figures of the thesis: colours, fonts, sizes, method names and
saving. A change here affects all figures at once.

The figures reproduce those of the (German) thesis, so all text that appears INSIDE
a figure (method names, legend labels, units with decimal comma) stays German.

Usage in a notebook:
    import src.figures as F
    F.set_style()
    fig, ax = F.new_figure("half", height_cm=6)
    ...
    F.save(fig, "abb_4_1_aar_fehler")
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter

# ---------------------------------------------------------------------------
# 1  Page dimensions
# ---------------------------------------------------------------------------
# Text width of the thesis (A4, 2.5 cm margins -> 16 cm). Figures are created at exactly
# this width and NOT scaled in the document, so that all fonts appear at the same size.
TEXT_WIDTH_CM = 16.0
WIDTHS_CM = {
    "full": TEXT_WIDTH_CM,                     # full text width
    "half": (TEXT_WIDTH_CM - 0.4) / 2,         # two figures side by side
    "two_thirds": TEXT_WIDTH_CM * 2 / 3,       # single, not too wide graphic
}
CM = 1 / 2.54  # cm -> inch (matplotlib works in inches)

# ---------------------------------------------------------------------------
# 2  Fonts
# ---------------------------------------------------------------------------
# Sans-serif font in all figures; the first available font of the list is used.
# Sizes refer to the final size (figure not scaled in the document).
FONTS = ["Arial", "Liberation Sans", "DejaVu Sans"]
SIZE_TEXT = 8.5    # axis titles, legend
SIZE_SMALL = 7.5   # tick labels, annotations
SIZE_PANEL = 9.5   # panel letters (a), (b) ...

# ---------------------------------------------------------------------------
# 3  Colours
# ---------------------------------------------------------------------------
# Ink (text, axes, grid) - never label in a data colour.
INK = "#0b0b0b"          # main text
INK_2 = "#52514e"        # secondary text, axis titles
INK_MUTED = "#898781"    # ticks, guide lines
GRID = "#e1e0d9"         # fine grid lines
AXIS = "#c3c2b7"         # axis lines

# Methods: fixed colours in ALL figures. Otsu is the neutral reference (grey), the main
# model has the strongest colour (blue). Order and colours checked with a colour-vision
# deficiency script (red-green distance >= 9 Delta E; aqua < 3:1 contrast -> always label directly).
METHOD_COLOR = {
    "otsu":    "#6b6a66",   # grey   - reference
    "v4c":     "#2a78d6",   # blue   - main model CNN-VN (predecessor + successor)
    "v4b":     "#eb6834",   # orange - fallback model CNN-3V (3 predecessors)
    "v4a_v2":  "#1baf7a",   # aqua   - CNN-V (1 predecessor)
    "base_v2": "#6250d6",   # violet - CNN-0 (no temporal context, no haze)
}

# Names used in the thesis. Internal version names never appear in a figure.
METHOD_NAME = {
    "otsu":    "Otsu",
    "base_v2": "CNN-0",
    "v4a_v2":  "CNN-V",
    "v4b":     "CNN-3V",
    "v4c":     "CNN-VN",
}
# Fixed order in charts and tables (simple -> complex)
METHOD_ORDER = ["otsu", "base_v2", "v4a_v2", "v4b", "v4c"]

# Flagged scenes (exclusion list v2) and contamination: always a red diamond
FLAGGED_COLOR = "#e34948"
FLAGGED_MARKER = "D"

# Surface classes in maps. Mask values: 0 ice, 1 snow
# (or 1 bright snow, 2 dark snow in the bright/dark display).
ICE = "#33475b"            # dark slate blue
SNOW = "#dce9f8"           # very light blue (white would be invisible on paper)
SNOW_BRIGHT = "#dce9f8"
SNOW_DARK = "#86b6ef"      # medium blue, clearly separated from ice and bright snow
OUTLINE = "#0b0b0b"        # glacier outline

CMAP_SNOW_ICE = ListedColormap([ICE, SNOW])
NORM_SNOW_ICE = BoundaryNorm([-0.5, 0.5, 1.5], 2)
CMAP_BRIGHT_DARK = ListedColormap([ICE, SNOW_BRIGHT, SNOW_DARK])
NORM_BRIGHT_DARK = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)
for _cm in (CMAP_SNOW_ICE, CMAP_BRIGHT_DARK):
    _cm.set_bad(alpha=0)   # NaN (outside the glacier) stays transparent

# NSIR display: grey scale (bright = snow-like), fixed scale in all figures so that
# scenes can be compared directly.
CMAP_NSIR = mpl.colormaps["gray"].copy()
CMAP_NSIR.set_bad(alpha=0)
NSIR_MIN, NSIR_MAX = 0.0, 8.0

# Sequential scale (e.g. persistence frequency 0-1): one hue, light -> dark
CMAP_SEQ = ListedColormap(
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

# Legend labels of the surface classes (German, as in the thesis)
LABEL_SNOW, LABEL_ICE = "Schnee", "Eis"
LABEL_SNOW_BRIGHT, LABEL_SNOW_DARK = "heller Schnee", "dunkler Schnee"


# ---------------------------------------------------------------------------
# 4  Base settings
# ---------------------------------------------------------------------------
def set_style():
    """Set the matplotlib defaults. Call once per notebook."""
    mpl.rcParams.update({
        # Fonts
        "font.family": "sans-serif",
        "font.sans-serif": FONTS,
        "font.size": SIZE_TEXT,
        "axes.titlesize": SIZE_TEXT,
        "axes.labelsize": SIZE_TEXT,
        "xtick.labelsize": SIZE_SMALL,
        "ytick.labelsize": SIZE_SMALL,
        "legend.fontsize": SIZE_SMALL,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        # Axes: left and bottom only, thin and unobtrusive
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        # Grid: horizontal only, fine hairline behind the data
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        # Lines and markers
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "patch.linewidth": 0,
        # Legend without frame
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        # No title inside the figure - the caption belongs to the document
        "axes.titlelocation": "left",
        # Saving: text in SVG stays text (searchable and sharp)
        "svg.fonttype": "none",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
        # Proper minus sign instead of hyphen
        "axes.unicode_minus": True,
    })


# ---------------------------------------------------------------------------
# 5  Decimal comma
# ---------------------------------------------------------------------------
class CommaFormatter(ScalarFormatter):
    """Like the default formatter, but with a decimal comma (0,25 instead of 0.25)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def decimal_comma(ax, axes="xy"):
    """Switch the tick labels of the given axes to a decimal comma."""
    for a in axes:
        f = CommaFormatter(useOffset=False)
        f.set_scientific(False)
        (ax.xaxis if a == "x" else ax.yaxis).set_major_formatter(f)


def num(x, digits=3):
    """Number as German text, e.g. num(0.1023) -> '0,102' (for annotations)."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


# ---------------------------------------------------------------------------
# 6  Creating a figure
# ---------------------------------------------------------------------------
def new_figure(width="full", height_cm=6.0, nrows=1, ncols=1, **kwargs):
    """
    Create a figure at its final size.

    width     : "full", "half", "two_thirds" or a number in cm
    height_cm : height in cm
    kwargs    : passed on to plt.subplots (e.g. sharey=True,
                gridspec_kw={"width_ratios": [2, 1]})
    """
    w = WIDTHS_CM[width] if isinstance(width, str) else float(width)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(w * CM, height_cm * CM),
        layout="constrained", **kwargs,
    )
    return fig, axes


def panel(ax, letter, x=-0.02, y=1.02):
    """Panel letter, e.g. '(a)', at the top left above the axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes,
            fontsize=SIZE_PANEL, fontweight="bold", color=INK,
            ha="right", va="bottom")


# ---------------------------------------------------------------------------
# 7  Maps (scenes, masks)
# ---------------------------------------------------------------------------
def show_map(ax, arr, kind="nsir", outline=None, title=None):
    """
    Show a raster image without axes.

    kind    : "nsir" (grey scale, fixed range), "mask" (snow/ice),
              "hd" (ice/bright/dark snow), "rgb" (true colour, values 0-1, H x W x 3),
              "seq" (0-1, one hue light -> dark)
    outline : optional boolean mask of the glacier, drawn as a thin line
    title   : short column header (e.g. "Otsu"), small above the image
    """
    if kind == "nsir":
        im = ax.imshow(arr, cmap=CMAP_NSIR, vmin=NSIR_MIN, vmax=NSIR_MAX,
                       interpolation="nearest")
    elif kind == "mask":
        im = ax.imshow(np.ma.masked_invalid(arr), cmap=CMAP_SNOW_ICE,
                       norm=NORM_SNOW_ICE, interpolation="nearest")
    elif kind == "hd":
        im = ax.imshow(np.ma.masked_invalid(arr), cmap=CMAP_BRIGHT_DARK,
                       norm=NORM_BRIGHT_DARK, interpolation="nearest")
    elif kind == "seq":
        im = ax.imshow(arr, cmap=CMAP_SEQ, vmin=0, vmax=1,
                       interpolation="nearest")
    elif kind == "rgb":
        im = ax.imshow(np.clip(arr, 0, 1), interpolation="nearest")
    else:
        raise ValueError(f"unknown map kind: {kind}")

    if outline is not None:
        ax.contour(outline.astype(float), levels=[0.5], colors=OUTLINE,
                   linewidths=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=SIZE_SMALL, color=INK_2,
                     loc="center", pad=3)
    return im


def north_arrow(ax, x=0.93, y=0.95, length_pt=14, coords="axes fraction"):
    """
    Small north arrow with its tip at (x, y).

    coords    : "axes fraction" = x, y relative to the map panel (default),
                "figure fraction" = relative to the whole figure (e.g. next to the legend)
    length_pt : arrow length in points (fixed, so the arrow has the same size everywhere);
                the "N" sits below the arrow.
    The rasters are north-up, so the arrow points straight up. A white halo keeps arrow and
    letter readable on dark ice as well as on bright snow.
    """
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    a = ax.annotate("N", xy=(x, y), xycoords=coords,
                    xytext=(0, -length_pt), textcoords="offset points",   # N fixed below the tip
                    ha="center", va="top", fontsize=SIZE_SMALL, fontweight="bold",
                    color=INK, path_effects=halo,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9,
                                    mutation_scale=7, shrinkA=0, shrinkB=0))
    a.arrow_patch.set_path_effects(halo)     # halo around the arrow itself as well


def scale_bar(ax, pixel_m=10.0, length_m=500, color=INK, y0=-0.12, with_north_arrow=True):
    """
    Scale bar below the image, left-aligned.

    pixel_m          : pixel size in metres (1.0 if the axes are in metres)
    y0               : height in axes coordinates (negative = below the image)
    with_north_arrow : also draw a north arrow at the top right of the same panel
                       (maps need a scale AND a north arrow); False if the figure draws
                       the arrow itself or only one panel should get one
    """
    n_px = length_m / pixel_m
    x0 = 0.0
    xlim = ax.get_xlim()
    ax_width = abs(xlim[1] - xlim[0])
    ax.plot([x0, x0 + n_px / ax_width], [y0, y0], transform=ax.transAxes,
            color=color, linewidth=1.5, solid_capstyle="butt", clip_on=False)
    label = f"{length_m / 1000:g} km".replace(".", ",") if length_m >= 1000 else f"{length_m:g} m"
    ax.text(x0 + n_px / ax_width + 0.02, y0, label, transform=ax.transAxes,
            fontsize=SIZE_SMALL, color=color, va="center", clip_on=False)
    if with_north_arrow:
        north_arrow(ax)


def class_legend(fig_or_ax, kind="mask", **kwargs):
    """Legend of the surface classes (placed below or next to the maps)."""
    if kind == "mask":
        h = [Patch(facecolor=SNOW, edgecolor=AXIS, linewidth=0.5, label=LABEL_SNOW),
             Patch(facecolor=ICE, label=LABEL_ICE)]
    else:
        h = [Patch(facecolor=SNOW_BRIGHT, edgecolor=AXIS, linewidth=0.5, label=LABEL_SNOW_BRIGHT),
             Patch(facecolor=SNOW_DARK, label=LABEL_SNOW_DARK),
             Patch(facecolor=ICE, label=LABEL_ICE)]
    kwargs.setdefault("ncols", len(h))
    return fig_or_ax.legend(handles=h, **kwargs)


# ---------------------------------------------------------------------------
# 8  Saving
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("results/figures")   # set per notebook, e.g. F.OUTPUT_DIR = ctx.results_dir / "figures"


def save(fig, name, folder=None):
    """
    Save as SVG (vector) and PNG at 600 dpi.
    Names follow abb_<chapter>_<no>_<content> (German "Abbildung"), e.g. abb_4_1_aar_fehler.
    """
    folder = Path(folder) if folder else OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(folder / f"{name}.{ext}")
        # Keep the layout of the first drawing: the automatic layout would otherwise be computed
        # again and could shrink e.g. a colour bar a little more in every further output
        fig.set_layout_engine("none")
    print(f"saved: {folder / name}.svg/.png")

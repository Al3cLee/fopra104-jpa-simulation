"""Matplotlib style matching the report figures (sans-serif, inward ticks, colour-blind palette)."""
import matplotlib as mpl

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC3311", "#7B4EA3", "0.45"
COLUMN, DOUBLE = 3.4, 7.0

# measured operating points (coil current, uA)
OPERATING_POINTS = {80.0: "80 µA (≈Φ₀/4)", 125.0: "125 µA (gain)", 130.0: "130 µA (gain)"}


def apply():
    mpl.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],  # explicit list enables glyph fallback (□, ₀)
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "mathtext.fontset": "dejavusans",
        "axes.linewidth": .6, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.1,
        "legend.frameon": False, "axes.formatter.useoffset": False,
    })


def tag(ax, letter):
    ax.text(0.02, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=8, fontweight="bold")

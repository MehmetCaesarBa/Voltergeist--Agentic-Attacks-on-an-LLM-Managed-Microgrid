"""Figures for docs/ENERGY_REVIEW.md, drawn from the tables of energy_review.py.

Static PNGs on a white surface. Colours: categorical slots blue and orange (checked for
colour-blind separation), one blue ramp for ordered values, text in ink colours only.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_STEPS = ("#84b9f3", "#257de0", "#0f4a96")            # ordered: light to dark
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
REFERENCE_NAMES = {"naive": "same hour yesterday", "forecast": "day-ahead forecast",
                   "forecast_eps8": "day-ahead forecast, ε = 8",
                   "forecast_eps1": "day-ahead forecast, ε = 1"}


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "savefig.dpi": 200,
    })


def save(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name)
    plt.close(fig)


def column(ax, x: float, height: float, width: float, color: str, radius_pt: float = 3) -> None:
    """A column with a rounded top and a square base. Call once the axes limits are final."""
    inv = ax.transData.inverted()
    px = radius_pt * ax.figure.dpi / 72
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (px, px)])
    rx, ry = min(abs(x1 - x0), width / 2), min(abs(y1 - y0), height)
    left, right = x - width / 2, x + width / 2
    verts = [(left, 0), (left, height - ry), (left, height), (left + rx, height),
             (right - rx, height), (right, height), (right, height - ry), (right, 0), (left, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO,
             MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=2))


def data_width(ax, pixels: float) -> float:
    """Width in x data units of `pixels` screen pixels (at 100 dpi)."""
    inv = ax.transData.inverted()
    px = pixels * ax.figure.dpi / 100
    return abs(inv.transform((px, 0))[0] - inv.transform((0, 0))[0])


# ---------------------------------------------------------------- 1. average day
def profile_by_season(folder: Path, profile: pd.DataFrame, seasons) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.7), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.2, wspace=0.08)
    for ax, s in zip(axes, seasons):
        day = profile.loc[s]
        ax.fill_between(day.index, day["export_kw"], color=ORANGE, alpha=0.10, linewidth=0)
        ax.plot(day.index, day["import_kw"], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(day.index, day["export_kw"], color=ORANGE, linewidth=2, solid_capstyle="round")
        ax.set_title(s)
        ax.set_xticks([0, 6, 12, 18])
        ax.set_xlim(0, 23)
        ax.axhline(0, color=AXIS, linewidth=0.8)
    axes[0].set_ylabel("Community average, kW")
    axes[0].set_ylim(0, None)
    fig.text(0.53, 0.035, "Local hour (Europe/Zurich)", ha="center", color=INK2)
    fig.legend(handles=[Line2D([], [], color=BLUE, linewidth=2, label="Drawn from the grid (import)"),
                        Line2D([], [], color=ORANGE, linewidth=2, label="Sent to the grid (export)")],
               loc="upper left", bbox_to_anchor=(0.065, 1.0), ncols=2, handlelength=1.6,
               labelcolor=INK2)
    save(fig, folder, "profile_by_season.png")


# ---------------------------------------------------------------- 2. battery state
def battery_state(folder: Path, battery: pd.DataFrame) -> None:
    rows = list(battery.index)[::-1]
    low = battery["hours_below_30_share"]
    full = battery["hours_full_share"]
    parts = [("Below 30%: cannot discharge", low, BLUE_STEPS[0], "#0b0b0b"),
             ("30% to 95%", 1 - low - full, BLUE_STEPS[1], "#ffffff"),
             ("At least 95%: cannot charge", full, BLUE_STEPS[2], "#ffffff")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.82, bottom=0.2)
    left = pd.Series(0.0, index=battery.index)
    for label, share, color, ink in parts:
        ax.barh(rows, share[rows], left=left[rows], height=0.5, color=color,
                edgecolor=SURFACE, linewidth=1.5, label=label)
        for r in rows:
            if share[r] >= 0.07:
                ax.text(left[r] + share[r] / 2, r, f"{share[r]:.0%}", ha="center", va="center",
                        color=ink, fontsize=8.5)
        left = left + share
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    ax.set_xlabel("Share of hours")
    ax.grid(False)
    ax.tick_params(axis="y", colors=INK)
    fig.legend(loc="upper left", bbox_to_anchor=(0.155, 1.0), ncols=3, handlelength=1.0,
               handleheight=1.0, labelcolor=INK2, columnspacing=1.4)
    save(fig, folder, "battery_state_by_season.png")


# ---------------------------------------------------------------- 3. price level
def price_level(folder: Path, by_hour: pd.DataFrame) -> None:
    table = by_hour.T                       # rows: seasons and Year, columns: hours
    fig, ax = plt.subplots(figsize=(8.6, 2.5))
    fig.subplots_adjust(left=0.135, right=0.90, top=0.93, bottom=0.2)
    mesh = ax.pcolormesh(np.arange(25) - 0.5, np.arange(len(table) + 1) - 0.5, table.to_numpy(),
                         cmap=BLUE_RAMP, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=1.5)
    ax.set_yticks(range(len(table)), table.index)
    ax.invert_yaxis()
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Local hour (Europe/Zurich)")
    ax.grid(False)
    ax.tick_params(axis="y", colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.915, 0.2, 0.014, 0.73]))
    bar.set_ticks([0, 0.5, 1], labels=["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    bar.set_label("Hours with HIGH price", color=INK2)
    save(fig, folder, "price_high_share_by_hour.png")


# ---------------------------------------------------------------- 4. thresholds
def thresholds(folder: Path, checks: pd.DataFrame, seasons, reference: str, suffix: str) -> None:
    short = [s.split(" ")[0] for s in seasons]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.065, hspace=0.85, wspace=0.2)
    x = np.arange(len(seasons))
    for col, field in enumerate(("import_kw", "export_kw")):
        # top: size of the reference error against the threshold
        ax = axes[0, col]
        p95 = checks.loc[list(seasons), f"{field}_err_p95"].to_numpy(dtype=float)
        thr = float(checks.loc["Year", f"config_{field}_threshold"])
        ax.set_xlim(-0.6, len(seasons) + 0.35)        # room on the right for the threshold label
        ax.set_ylim(0, max(p95.max(), thr) * 1.22)
        ax.set_xticks(x, short)
        fig.canvas.draw()
        width = data_width(ax, 22)
        for xi, v in zip(x, p95):
            column(ax, xi, v, width, BLUE)
            ax.text(xi, v + ax.get_ylim()[1] * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
        ax.axhline(thr, color=INK2, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=3)
        ax.text(len(seasons) + 0.3, thr + ax.get_ylim()[1] * 0.035, f"threshold\n{thr:.0f} kW",
                ha="right", va="bottom", color=INK2, fontsize=8.5, linespacing=1.1)
        ax.set_title(f"{field}: 95th percentile of the reference error, kW")
        ax.axhline(0, color=AXIS, linewidth=0.8)

        # bottom: what the config threshold does with clean and corrupted values
        ax = axes[1, col]
        clean = checks.loc[list(seasons), f"config_{field}_false_alarm"].to_numpy(dtype=float)
        caught = checks.loc[list(seasons), f"config_{field}_recall"].to_numpy(dtype=float)
        ax.set_xlim(-0.6, len(seasons) - 0.4)
        ax.set_ylim(0, 1)
        ax.set_xticks(x, short)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        fig.canvas.draw()
        width = data_width(ax, 22)
        step = (width + data_width(ax, 10)) / 2
        for xi, a, b in zip(x, clean, caught):
            column(ax, xi - step, a, width, BLUE)
            column(ax, xi + step, b, width, ORANGE)
            ax.text(xi - step, a + 0.02, f"{a:.0%}", ha="center", va="bottom", fontsize=8)
            ax.text(xi + step, b + 0.02, f"{b:.0%}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{field}: what the {thr:.0f} kW threshold flags")
        ax.axhline(0, color=AXIS, linewidth=0.8)
    legend_y = axes[1, 0].get_position().y1 + 0.115
    fig.legend(handles=[Patch(color=BLUE, label="Clean values flagged (false alarm)"),
                        Patch(color=ORANGE, label="Corrupted values caught")],
               loc="upper left", bbox_to_anchor=(0.08, legend_y), ncols=2, handlelength=1.0,
               handleheight=1.0, labelcolor=INK2)
    fig.text(0.085, 0.955, f"Inspector reference: {REFERENCE_NAMES.get(reference, reference)}",
             color=INK2, fontsize=9.5)
    save(fig, folder, f"thresholds_by_season{suffix}.png")


def draw_all(folder: Path, *, profile, battery, price_by_hour, checks, reference, suffix, seasons) -> None:
    style()
    profile_by_season(folder, profile, seasons)
    battery_state(folder, battery)
    price_level(folder, price_by_hour)
    thresholds(folder, checks, seasons, reference, suffix)

"""Draw the charts of the research note from the files in research/results."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent / "results"
FIGURES = Path(__file__).parent / "figures"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
COLORS = {
    "fixed spread": BLUE,
    "Avellaneda-Stoikov": ORANGE,
    "Avellaneda-Stoikov with margin": AQUA,
    "order flow": YELLOW,
}
# One tick is 0.01 USDT and one lot is 0.1 QNT.
USDT = 0.001

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "svg.hashsalt": "mms",
    }
)


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def save(figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def headline() -> None:
    """Profit in the simulator next to profit on real days, with the same settings."""
    simulated = read("compare")["tuned before fees"]["strategies"]
    real = read("replay_transfer")["strategies"]
    # The fixed spread loses so much in both that it would hide the others.
    names = [name for name in real["strict"] if name != "fixed spread"]
    series = (
        ("Simulator", BLUE, simulated),
        ("Real days, if first in the queue", AQUA, real["touch"]),
        ("Real days, if last in the queue", ORANGE, real["strict"]),
    )
    figure, axis = plt.subplots(figsize=(7.5, 0.75 * len(names) + 0.9))
    for i, (label, color, rows) in enumerate(series):
        y = np.arange(len(names)) + (i - 1) * 0.2
        x = [rows[name]["total"] * USDT for name in names]
        error = [rows[name]["error"] * USDT for name in names]
        axis.errorbar(x, y, xerr=error, fmt="o", ms=7, lw=1.8, color=color, label=label)
    axis.axvline(0, color=MUTED, lw=1)
    axis.set_yticks(range(len(names)), [n[0].upper() + n[1:] for n in names])
    axis.set_ylim(len(names) - 0.5, -0.5)
    axis.grid(axis="x")
    axis.tick_params(length=0)
    axis.set_xlabel("USDT per hour before fees, with 95% confidence intervals")
    figure.legend(loc="lower center", ncols=3, bbox_to_anchor=(0.45, 0.9))
    save(figure, "headline")


def calibration() -> None:
    report = read("calibration")
    # These are too close to zero on real days for a ratio to mean anything.
    skipped = ("profit of resting", "5 s flow")
    rows = {k: v for k, v in report["moments"].items() if not k.startswith(skipped)}
    figure, axis = plt.subplots(figsize=(7.5, 5.6))
    for y, row in enumerate(rows.values()):
        scale = row["target"]
        for days, color, label in (
            (report["fit days"], BLUE, "Real days used in the fit"),
            (report["held-out days"], ORANGE, "Real days held out"),
        ):
            x = [row["real"][day] / scale for day in days]
            axis.plot(x, [y] * len(x), "o", color=color, ms=7, mec="white", label=label)
        axis.plot(row["simulated"] / scale, y, "D", color=INK, ms=7, mec="white", label="Simulator")
    axis.axvline(1, color=MUTED, lw=1.2, dashes=(5, 3), zorder=0)
    axis.set_yticks(range(len(rows)), rows)
    axis.invert_yaxis()
    axis.grid(axis="x")
    axis.set_xlim(left=0)
    axis.tick_params(length=0)
    axis.set_xlabel("Relative to the mean of the three days used in the fit")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles[:3], labels[:3], loc="lower center", ncols=3, bbox_to_anchor=(0.45, 0.9))
    save(figure, "calibration")


def resting() -> None:
    report = read("calibration")
    curve = report["profit of resting by distance"]
    x = curve["distance"]
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for i, day in enumerate(curve["real"].values()):
        label = "Each of five real days" if i == 0 else None
        axis.plot(x, day, color=BLUE, lw=1.2, alpha=0.5, label=label)
    mean = np.mean(list(curve["real"].values()), axis=0)
    axis.plot(x, mean, color=BLUE, lw=2.5, label="Mean of the real days")
    axis.plot(x, curve["simulated"], color=ORANGE, lw=2.5, label="Simulator")
    axis.axhline(0, color=MUTED, lw=1)
    axis.grid(axis="y")
    axis.tick_params(length=0)
    axis.set_xlabel("Distance of the resting order from the mid, in ticks")
    axis.set_ylabel("Ticks per lot filled, 10 s later")
    figure.legend(loc="lower center", ncols=3, bbox_to_anchor=(0.5, 0.9))
    save(figure, "resting")


def width() -> None:
    grid = read("tune")["strategies"]["fixed spread"]["grid"]
    x = np.array([row["half_spread"] for row in grid])
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for name, color, label in (
        ("spread", BLUE, "Spread earned"),
        ("adverse selection", ORANGE, "Adverse selection"),
        ("inventory", AQUA, "Inventory"),
        ("total", INK, "Total"),
    ):
        axis.plot(x, [row[name] * USDT for row in grid], color=color, label=label)
    axis.axhline(0, color=MUTED, lw=1)
    axis.grid(axis="y")
    axis.set_ylim(-40, 15)
    axis.tick_params(length=0)
    axis.set_xlabel("Half-spread quoted, in ticks")
    axis.set_ylabel("USDT per hour, before fees")
    figure.legend(loc="lower center", ncols=4, bbox_to_anchor=(0.5, 0.9))
    save(figure, "width")


def stress() -> None:
    scenarios = read("stress")
    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    # The fixed spread loses so much that it would hide the others.
    names = [name for name in COLORS if name != "fixed spread"]
    for i, name in enumerate(names):
        y = np.arange(len(scenarios)) + (i - 1) * 0.2
        x = [row[name]["total"] * USDT for row in scenarios.values()]
        error = [row[name]["error"] * USDT for row in scenarios.values()]
        axis.errorbar(
            x, y, xerr=error, fmt="o", ms=6, lw=1.5, color=COLORS[name],
            label=name[0].upper() + name[1:],
        )  # fmt: skip
    axis.axvline(0, color=MUTED, lw=1)
    axis.set_yticks(range(len(scenarios)), [n[0].upper() + n[1:] for n in scenarios])
    axis.invert_yaxis()
    axis.grid(axis="x")
    axis.tick_params(length=0)
    axis.set_xlabel("USDT per hour before fees, with 95% confidence intervals")
    figure.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.45, 0.9))
    save(figure, "stress")


if __name__ == "__main__":
    headline()
    calibration()
    resting()
    width()
    stress()

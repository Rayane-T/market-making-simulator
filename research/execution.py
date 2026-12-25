"""Measure what it costs to trade a large order quickly or slowly.

    python research/execution.py          # About 1 minute on 4 cores.
    python research/execution.py --draw   # Only draw the chart again.

Writes research/results/execution.json and research/figures/execution.png.
"""

import argparse
import json
from multiprocessing import Pool

import numpy as np
from calibrate import (
    DATA,
    FIT_DAYS,
    HELD_OUT_DAYS,
    LOT,
    RESULTS,
    SYMBOL,
    TICK,
    read_day,
    simulated_day,
)

from mms.sim.binance import depth, download, order_costs
from mms.sim.execution import SLICE_INTERVAL, execute, flow_impact, timing_risk, windows
from mms.sim.market import MarketParams

DAYS = FIT_DAYS + HELD_OUT_DAYS
QUANTITIES = [500, 2000, 10_000]
DURATIONS = [0, 10, 30, 60, 300, 900, 3600]
WINDOWS = [1, 10, 60, 300, 900, 3600]
SIZE_EDGES = [1, 10, 30, 100, 300, 1000, 3000, 10_000]

# Not used by the fit, the tuning or the tests of the strategies.
EXECUTION_SEEDS = range(50_000, 50_048)
FLOW_SEEDS = range(51_000, 51_048)

# Below this share filled, the book was too thin for the order to be possible.
FILLED = 0.99

# The square-root law: an order moves the price by Y * daily volatility * sqrt(share of
# the day's volume), and pays two thirds of that on average. Y is 0.9 for Bitcoin in
# Donier and Bonart (2015).
SQUARE_ROOT_Y = 0.9


def trade(job):
    return execute(*job)


def costs_of_day(day: str):
    download(SYMBOL, day, DATA, kinds=("bookTicker", "aggTrades", "bookDepth"))
    size, cost = order_costs(SYMBOL, day, DATA, TICK, LOT)
    return size, cost, depth(SYMBOL, day, DATA, 1, LOT)


def interval(values: np.ndarray) -> dict:
    error = 1.96 * values.std(ddof=1) / len(values) ** 0.5
    return {"mean": float(values.mean()), "error": float(error)}


def simulated(pool, params: MarketParams) -> list[dict]:
    rows = []
    for quantity in QUANTITIES:
        for duration in DURATIONS:
            jobs = [(params, seed, quantity, duration) for seed in EXECUTION_SEEDS]
            runs = pool.map(trade, jobs, chunksize=1)
            left = np.mean([run.left_behind for run in runs], axis=0)
            rows.append(
                {
                    "quantity": quantity,
                    "duration": duration,
                    "cost": interval(np.array([run.impact for run in runs])),
                    "filled": float(np.mean([run.filled for run in runs])),
                    "left after 1 s": float(left[0]),
                    "left after 30 s": float(left[29]),
                }
            )
            print(rows[-1], flush=True)
    return rows


def single_orders(days) -> list[dict]:
    """What real orders of each size paid when sent all at once."""
    size, cost = (np.concatenate(x) for x in zip(*((s, c) for s, c, _ in days), strict=True))
    rows = []
    for low, high in zip(SIZE_EDGES, SIZE_EDGES[1:], strict=False):
        chosen = (size >= low) & (size < high)
        rows.append(
            {
                "from": low,
                "to": high,
                "orders": int(chosen.sum()),
                "mean size": float(size[chosen].mean()),
                "cost": interval(cost[chosen]),
            }
        )
    return rows


def moves_by_flow(tapes, window: float = 300) -> list[dict]:
    """How far the mid moved in windows with little and with much net buying or selling."""
    flow, move = (np.concatenate(x) for x in zip(*(windows(t, window) for t in tapes), strict=True))
    rows = []
    for low, high in ((300, 1000), (1000, 3000), (3000, 10_000)):
        chosen = (np.abs(flow) >= low) & (np.abs(flow) < high)
        rows.append(
            {
                "from": low,
                "to": high,
                "mean flow": float(np.abs(flow[chosen]).mean()),
                "move": interval(np.sign(flow[chosen]) * move[chosen]),
            }
        )
    return rows


def estimate(
    quantity: int, duration: float, singles: list[dict], ticks_per_lot: float
) -> float | None:
    """Cost per lot if the price reacts to this order as it does to all real order flow.

    Each slice pays what single orders of its size paid, on top of what the slices
    before it did to the price. None if real orders as large as a slice are too rare.
    """
    count = max(1, round(duration / SLICE_INTERVAL))
    sizes = [row["mean size"] for row in singles]
    if quantity / count > sizes[-1]:
        return None
    slice_cost = np.interp(
        np.log(quantity / count), np.log(sizes), [row["cost"]["mean"] for row in singles]
    )
    return float(slice_cost + ticks_per_lot * quantity * (1 - 1 / count) / 2)


def measure() -> dict:
    params = MarketParams(**json.loads((RESULTS / "market.json").read_text()))
    with Pool() as pool:
        days = pool.map(costs_of_day, DAYS, chunksize=1)
        real = pool.map(read_day, DAYS, chunksize=1)
        flow_tapes = pool.map(simulated_day, [(params, seed) for seed in FLOW_SEEDS])
        runs = simulated(pool, params)

    singles = single_orders(days)
    impacts = {window: flow_impact(real, window) for window in WINDOWS}
    slope = impacts[60].ticks_per_lot
    by_day = [flow_impact([tape], 60).ticks_per_lot for tape in real]
    volume = np.mean([tape.trade_size.sum() for tape in real])
    volatility = np.mean([np.diff(t.mid[::600]).std() * 1440**0.5 for t in real])
    half_spread = np.mean([(t.ask - t.bid).mean() for t in real]) / 2
    return {
        "price in ticks": float(np.mean([tape.mid.mean() for tape in real])),
        "daily volume": float(volume),
        "daily volatility": float(volatility),
        "half spread": float(half_spread),
        "depth within 1%": {day: d for day, (_, _, d) in zip(DAYS, days, strict=True)},
        "simulated": runs,
        "single orders": singles,
        "flow impact": {str(window): impact._asdict() for window, impact in impacts.items()},
        "flow impact over 60 s by day": dict(zip(DAYS, by_day, strict=True)),
        "move over 300 s by flow": moves_by_flow(real),
        "flow impact over 60 s, simulated": flow_impact(flow_tapes, 60)._asdict(),
        "estimates": [
            {
                "quantity": quantity,
                "duration": duration,
                "order flow": estimate(quantity, duration, singles, slope),
                "lowest day": estimate(quantity, duration, singles, min(by_day)),
                "highest day": estimate(quantity, duration, singles, max(by_day)),
            }
            for quantity in QUANTITIES
            for duration in DURATIONS
        ],
        "square-root law": {
            str(quantity): float(
                half_spread + 2 / 3 * SQUARE_ROOT_Y * volatility * (quantity / volume) ** 0.5
            )
            for quantity in QUANTITIES
        },
        "timing risk": {str(duration): timing_risk(real, duration) for duration in DURATIONS},
    }


def draw(report: dict, quantity: int = 2000) -> None:
    from figures import BLUE, INK, MUTED, ORANGE, plt, save

    points = 1e4 / report["price in ticks"]  # Basis points per tick.
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    rows = [r for r in report["estimates"] if r["quantity"] == quantity and r["duration"]]
    x = [row["duration"] for row in rows]
    axis.fill_between(
        x,
        [row["lowest day"] * points for row in rows],
        [row["highest day"] * points for row in rows],
        color=BLUE,
        alpha=0.12,
        lw=0,
    )
    real = [row["order flow"] * points for row in rows]
    axis.plot(x, real, "o-", color=BLUE, ms=6, mec="white")
    law = report["square-root law"][str(quantity)] * points
    axis.plot([x[0], x[-1]], [law, law], color=MUTED, lw=1.5, dashes=(5, 3))
    runs = [
        r
        for r in report["simulated"]
        if r["quantity"] == quantity and r["duration"] and r["filled"] >= FILLED
    ]
    simulated = [r["cost"]["mean"] * points for r in runs]
    axis.plot([r["duration"] for r in runs], simulated, "o-", color=ORANGE, ms=6, mec="white")

    end = {"xytext": (10, 0), "textcoords": "offset points", "va": "center", "color": INK}
    axis.annotate(
        "Square-root law\n(Donier and Bonart)", (x[-1], law), **{**end, "xytext": (10, 10)}
    )
    axis.annotate(
        "Real order flow\n(shaded: five days)", (x[-1], real[-1]), **{**end, "xytext": (10, -14)}
    )
    axis.annotate("Simulator", (x[-1], simulated[-1]), **end)

    axis.set_xscale("log")
    axis.set_xticks(x, ["10 s", "30 s", "1 min", "5 min", "15 min", "1 hour"])
    axis.minorticks_off()
    axis.set_ylim(bottom=0)
    axis.grid(axis="y")
    axis.tick_params(length=0)
    axis.set_xlabel("Time taken to trade the whole order")
    axis.set_ylabel("Average cost, in basis points")
    save(figure, "execution")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw", action="store_true", help="do not measure again")
    path = RESULTS / "execution.json"
    if not parser.parse_args().draw:
        path.write_text(json.dumps(measure(), indent=1) + "\n")
    draw(json.loads(path.read_text()))


if __name__ == "__main__":
    main()

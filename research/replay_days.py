"""Run the strategies on recorded days, which neither the simulator nor they have seen.

    python research/replay_days.py transfer   # About 6 minutes on 4 cores.
    python research/replay_days.py tune       # About 20 minutes.

`transfer` keeps the settings that were best in the simulator. `tune` gives every
strategy a second chance: it learns and tunes on real days in February 2024, and is
judged on days in March. Both leave out the three days the simulator was fitted to.

Any strategy in evaluate.SETTINGS takes part.
"""

import argparse
import json
from multiprocessing import Pool

import numpy as np
from calibrate import DATA, FIT_DAYS, LOT, RESULTS, SYMBOL, TICK
from evaluate import (
    FEE,
    MIN_FILLS,
    RISK_AVERSIONS,
    RISK_MARGIN,
    SETTINGS,
    build,
    columns,
    pick,
    summary,
)

from mms.sim.binance import download, load, load_recording
from mms.sim.forecast import Forecast
from mms.sim.replay import Fill, replay
from mms.sim.strategies import FixedSpread

FEBRUARY = [f"2024-02-{day:02}" for day in range(1, 30)]
MARCH = [f"2024-03-{day:02}" for day in range(1, 31)]
TUNING_DAYS = FEBRUARY[::3]
MARCH_TEST_DAYS = [day for day in MARCH if day not in FIT_DAYS]
UNSEEN_DAYS = FEBRUARY + MARCH_TEST_DAYS


def run_day(job) -> list[list[list[float]]]:
    """All strategies on one day, by fill rule. Everything but the drawdown is per hour."""
    day, strategies = job
    download(SYMBOL, day, DATA)
    recording = load_recording(SYMBOL, day, DATA, TICK, LOT)
    output = []
    for fill in Fill:
        rows = []
        for strategy in strategies:
            result = replay(recording, strategy, fill)
            hours = (result.time[-1] - result.time[0]) / 3600
            row = columns(result)
            # Inventory is a level and drawdown is for the day, so they stay as they are.
            rows.append([x / hours for x in row[:6]] + row[6:])
        output.append(rows)
    return output


def run_days(pool, strategies, days) -> dict[str, np.ndarray]:
    """For each fill rule: results by strategy, then day, then column."""
    rows = np.array(pool.map(run_day, [(day, strategies) for day in days], chunksize=1))
    return {fill.value: rows[:, i].transpose(1, 0, 2) for i, fill in enumerate(Fill)}


def show(title: str, report: dict) -> None:
    for fill, strategies in report.items():
        for name, row in strategies.items():
            print(
                f"{title:10}{fill:8}{name:32}{row['total']:8.0f} ±{row['error']:5.0f}"
                f"   after fees {row['after fees']:8.0f} ±{row['after fees error']:5.0f}"
                f"   fills {row['fills']:6.1f}   drawdown {row['drawdown']:8.0f}",
                flush=True,
            )


def by_name(names, rows: dict[str, np.ndarray], price: float) -> dict:
    return {
        fill: {name: summary(row, price) for name, row in zip(names, block, strict=True)}
        for fill, block in rows.items()
    }


def transfer(pool, price: float) -> dict:
    tuned = json.loads((RESULTS / "tune.json").read_text())
    names = list(tuned["strategies"])
    strategies = [
        build(name, tuned["strategies"][name]["before fees"], tuned["learned"]) for name in names
    ]
    ladder = [f"risk aversion {gamma}" for gamma in RISK_AVERSIONS]
    strategies += [
        build(
            "Avellaneda-Stoikov with margin",
            {"risk_aversion": gamma, "margin": RISK_MARGIN},
            tuned["learned"],
        )
        for gamma in RISK_AVERSIONS
    ]
    rows = run_days(pool, strategies, UNSEEN_DAYS)
    n = len(names)
    output = {
        "days": UNSEEN_DAYS,
        "strategies": by_name(names, {fill: block[:n] for fill, block in rows.items()}, price),
        "risk aversion": by_name(ladder, {f: block[n:] for f, block in rows.items()}, price),
        "profit by day": {
            fill: {name: block[i, :, 3].round(1).tolist() for i, name in enumerate(names)}
            for fill, block in rows.items()
        },
    }
    show("transfer", output["strategies"])
    show("risk", output["risk aversion"])
    return output


def day_tape(day: str):
    download(SYMBOL, day, DATA)
    return load(SYMBOL, day, DATA, TICK, LOT, step=0.1)


def learn(pool) -> dict:
    """What evaluate.learn measures in the simulator, measured on the real tuning days."""
    tapes = pool.map(day_tape, TUNING_DAYS, chunksize=1)
    moves = np.concatenate([t.mid[600:] - t.mid[:-600] for t in tapes])
    forecast = Forecast.fit(tapes, horizon=5.0)
    distances = np.arange(1.0, 9.0)
    probes = run_days(pool, [FixedSpread(d) for d in distances], TUNING_DAYS)
    fills = probes[Fill.STRICT.value][:, :, 5].mean(axis=1)
    slope, _ = np.polyfit(distances, np.log(fills), 1)
    return {
        "volatility": float(moves.std() / 60**0.5),
        "decay": float(-slope),
        "forecast": forecast.weights,
        "forecast horizon": forecast.horizon,
    }


def tune(pool, price: float) -> dict:
    learned = learn(pool)
    print(json.dumps(learned), flush=True)
    settings = [(name, setting) for name, options in SETTINGS.items() for setting in options]
    rows = run_days(pool, [build(n, s, learned) for n, s in settings], TUNING_DAYS)
    output = {"learned": learned, "tuning days": TUNING_DAYS, "test days": MARCH_TEST_DAYS}
    for objective in ("before fees", "after fees"):
        chosen, tests = {}, {}
        for fill, block in rows.items():
            profit = block[:, :, 3]
            if objective == "after fees":
                profit = profit - FEE * price * block[:, :, 4]
            chosen[fill] = {}
            for name in SETTINGS:
                own = [i for i, (other, _) in enumerate(settings) if other == name]
                best = own[pick(profit[own], block[own][:, :, 5])]
                chosen[fill][name] = {
                    "setting": settings[best][1],
                    "profit when tuned": float(profit[best].mean()),
                }
            strategies = [build(n, c["setting"], learned) for n, c in chosen[fill].items()]
            tests[fill] = run_days(pool, strategies, MARCH_TEST_DAYS)[fill]
        output[objective] = {"chosen": chosen, "results": by_name(list(SETTINGS), tests, price)}
        print(objective, json.dumps(chosen))
        show(objective, output[objective]["results"])
    best = {}
    for fill, block in rows.items():
        busy = [i for i in range(len(settings)) if block[i, :, 5].mean() >= MIN_FILLS]
        profits = {i: float(block[i, :, 3].mean()) for i in busy}
        top = max(profits, key=profits.get)
        best[fill] = {
            "settings tried": len(busy),
            "settings that made money": sum(p > 0 for p in profits.values()),
            "best": settings[top],
            "profit": profits[top],
        }
    output["all settings on the tuning days"] = best
    print(json.dumps(best))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["transfer", "tune"])
    step = parser.parse_args().step
    price = json.loads((RESULTS / "calibration.json").read_text())["mean price in ticks"]
    with Pool() as pool:
        output = {"transfer": transfer, "tune": tune}[step](pool, price)
    (RESULTS / f"replay_{step}.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()

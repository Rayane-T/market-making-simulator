"""Fit the simulated market to real days, and compare it with days it was not fitted to.

    python research/calibrate.py          # Fit, about 7 minutes on 4 cores.
    python research/calibrate.py --check  # Only compare the saved parameters.

Writes research/results/market.json and research/results/calibration.json.
"""

import argparse
import json
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

from mms.sim.binance import download, load
from mms.sim.calibration import MAKERS, Objective, distance, fit, targets
from mms.sim.forecast import Forecast
from mms.sim.market import MarketParams, simulate
from mms.sim.moments import Tape, moments, resting_edge

SYMBOL, TICK, LOT = "QNTUSDT", 0.01, 0.1
FIT_DAYS = ["2024-03-25", "2024-03-26", "2024-03-27"]
HELD_OUT_DAYS = ["2024-03-28", "2024-03-29"]
FORECAST_HORIZONS = (1.0, 5.0, 10.0)
DISTANCES = (1, 2, 3, 4, 6, 8, 10, 12, 15)

RESULTS = Path(__file__).parent / "results"
DATA = Path(__file__).parent / "data"

START = MarketParams(
    volatility=2.45,
    jump_rate=0.05,
    jump_share=0.4,
    burst_rate=0.15,
    burst_continue=0.6,
    burst_gap=0.06,
    noise_reach=4,
    order_size_median=11,
    order_size_sigma=1.33,
    informed_rate=6,
    informed_edge=1.0,
    informed_size_ratio=3,
    makers=MAKERS,
    fastest_refresh=8,
    slowest_refresh=0.3,
    half_spread=0.7,
    widest_half_spread=25,
    quote_noise=0.5,
    maker_size=12,
    size_growth=0.7,
)


def read_day(day: str) -> Tape:
    download(SYMBOL, day, DATA)
    return load(SYMBOL, day, DATA, TICK, LOT, step=0.1)


def simulated_day(job: tuple[MarketParams, int]) -> Tape:
    params, seed = job
    return Tape.from_result(simulate(params, seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="do not fit again")
    check = parser.parse_args().check

    days = FIT_DAYS + HELD_OUT_DAYS
    with Pool() as pool:
        tapes = dict(zip(days, pool.map(read_day, days, chunksize=1), strict=True))
        real = dict(zip(days, pool.map(moments, tapes.values(), chunksize=1), strict=True))
        target = targets([real[day] for day in FIT_DAYS])

        if not check:
            fitted = fit(
                Objective(target, duration=1800.0),
                START,
                lambda f, points: pool.map(f, points, chunksize=1),
                generations=45,
                seed=1,
                report=lambda line: print(line, flush=True),
            )
            rounded = {name: float(f"{value:.4g}") for name, value in asdict(fitted).items()}
            rounded["makers"] = MAKERS
            (RESULTS / "market.json").write_text(json.dumps(rounded, indent=2) + "\n")
        params = MarketParams(**json.loads((RESULTS / "market.json").read_text()))

        # Seeds that neither the fit nor the strategies use.
        simulated_tapes = pool.map(simulated_day, [(params, 9000 + i) for i in range(48)])
        parts = pool.map(moments, simulated_tapes)
        simulated = {name: sum(part[name] for part in parts) / len(parts) for name in parts[0]}

    # Does what predicts prices in the simulator also predict them on real days?
    real_fit = [tapes[day] for day in FIT_DAYS]
    held_out = [tapes[day] for day in HELD_OUT_DAYS]
    forecasts = []
    for horizon in FORECAST_HORIZONS:
        from_real = Forecast.fit(real_fit, horizon)
        from_simulator = Forecast.fit(simulated_tapes[:24], horizon)
        forecasts.append(
            {
                "horizon": horizon,
                "real weights": from_real.weights,
                "simulator weights": from_simulator.weights,
                "real, tested on held-out days": from_real.r_squared(held_out),
                "simulator, tested on new simulated hours": from_simulator.r_squared(
                    simulated_tapes[24:]
                ),
                "simulator, tested on held-out days": from_simulator.r_squared(held_out),
            }
        )

    # The simulated hours are joined by averaging, weighted by the orders that reach
    # each distance.
    def simulated_edge(distance: int) -> float:
        counts = [
            int((t.trade_side * (t.trade_last_price - t.trade_mid) >= distance).sum())
            for t in simulated_tapes
        ]
        edges = [resting_edge(t, distance) for t in simulated_tapes]
        pairs = [(n, edge) for n, edge in zip(counts, edges, strict=True) if edge == edge]
        return sum(n * edge for n, edge in pairs) / sum(n for n, _ in pairs)

    report = {
        "symbol": SYMBOL,
        "mean price in ticks": float(sum(tapes[d].mid.mean() for d in FIT_DAYS) / len(FIT_DAYS)),
        "fit days": FIT_DAYS,
        "held-out days": HELD_OUT_DAYS,
        "distance": distance(simulated, target),
        "moments": {
            name: {
                "real": {day: real[day][name] for day in days},
                "target": mean,
                "tolerance": tolerance,
                "simulated": simulated[name],
            }
            for name, (mean, tolerance) in target.items()
        },
        "profit of resting by distance": {
            "distance": DISTANCES,
            "real": {day: [resting_edge(tapes[day], d) for d in DISTANCES] for day in days},
            "simulated": [simulated_edge(d) for d in DISTANCES],
        },
        "forecasts": forecasts,
    }
    (RESULTS / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{'':32}{'target':>9}{'simulated':>11}{'held out':>10}")
    for name, row in report["moments"].items():
        held = sum(row["real"][day] for day in HELD_OUT_DAYS) / len(HELD_OUT_DAYS)
        print(f"{name:32}{row['target']:9.3f}{row['simulated']:11.3f}{held:10.3f}")
    print(json.dumps(report["profit of resting by distance"]))
    for row in forecasts:
        print(json.dumps(row))


if __name__ == "__main__":
    main()

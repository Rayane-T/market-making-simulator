"""Tune the strategies, compare them on new seeds, and change the market under them.

    python research/evaluate.py tune          # About 11 minutes on 4 cores.
    python research/evaluate.py compare       # About 10 minutes.
    python research/evaluate.py ablate        # About 9 minutes.
    python research/evaluate.py risk          # About 6 minutes.
    python research/evaluate.py stress        # About 12 minutes.

Each step reads the results of the ones before it from research/results.
"""

import argparse
import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mms.sim.accounting import max_drawdown, profit_path, split_profit
from mms.sim.forecast import Forecast
from mms.sim.market import AgentParams, MarketParams, Result, simulate
from mms.sim.moments import Tape
from mms.sim.strategies import AvellanedaStoikov, FixedSpread, OrderFlow

RESULTS = Path(__file__).parent / "results"

# Seeds never overlap: what the strategies learn from is not what they are judged on.
FORECAST_SEEDS = range(10_000, 10_024)
TUNING_SEEDS = range(20_000, 20_040)
TEST_SEEDS = range(30_000, 30_400)
STRESS_SEEDS = range(40_000, 40_100)

# Binance's fee for a regular account's resting orders in USDT futures.
FEE = 0.0002

# A strategy that trades less than this per hour is not making a market.
MIN_FILLS = 10

# Every strategy gets 24 settings to choose from.
GAMMAS = np.geomspace(1e-4, 0.1, 24).tolist()
GAMMAS_WITH_MARGIN = [0.001, 0.003, 0.01, 0.03]
MARGINS = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
SETTINGS = {
    "fixed spread": [{"half_spread": 0.5 * i} for i in range(1, 25)],
    "Avellaneda-Stoikov": [{"risk_aversion": gamma} for gamma in GAMMAS],
    "Avellaneda-Stoikov with margin": [
        {"risk_aversion": gamma, "margin": margin}
        for gamma in GAMMAS_WITH_MARGIN
        for margin in MARGINS
    ],
}
SETTINGS["order flow"] = SETTINGS["Avellaneda-Stoikov with margin"]


def build(name: str, setting: dict, learned: dict):
    if name == "fixed spread":
        return FixedSpread(**setting)
    known = {"volatility": learned["volatility"], "decay": learned["decay"], **setting}
    if name == "order flow":
        forecast = Forecast(tuple(learned["forecast"]), learned["forecast horizon"])
        return OrderFlow(**known, forecast=forecast)
    return AvellanedaStoikov(**known)


def run(job) -> list[float]:
    """The columns that `summary` reads."""
    params, seed, strategy, agent, horizon = job
    result = simulate(params, seed, strategy=strategy, agent=agent)
    return columns(result, horizon)


def columns(result: Result, horizon: float = 10.0) -> list[float]:
    """Spread, adverse selection, inventory, total, volume, fills, mean absolute inventory
    and largest drawdown."""
    held = float(np.abs(result.inventory).mean())
    return [*split_profit(result, horizon), held, max_drawdown(profit_path(result))]


def run_all(pool, params, strategies, seeds, agent=None, horizon=10.0) -> np.ndarray:
    """Results by strategy, then seed, then column of `run`."""
    jobs = [(params, seed, strategy, agent, horizon) for strategy in strategies for seed in seeds]
    rows = pool.map(run, jobs, chunksize=4)
    return np.array(rows).reshape(len(strategies), len(seeds), -1)


def summary(rows: np.ndarray, price: float) -> dict:
    """Means per run, in ticks times lots. `error` is 1.96 standard errors of the total.

    The worst runs are the 5% with the lowest profit before fees.
    """
    spread, adverse, inventory, total, volume, fills, held, drawdown = rows.mean(axis=0).tolist()
    net = rows[:, 3] - FEE * price * rows[:, 4]
    scale = 1.96 / len(rows) ** 0.5
    return {
        "spread": spread,
        "adverse selection": adverse,
        "inventory": inventory,
        "total": total,
        "error": float(rows[:, 3].std(ddof=1) * scale),
        "deviation": float(rows[:, 3].std(ddof=1)),
        "volume": volume,
        "fills": fills,
        "mean absolute inventory": held,
        "drawdown": drawdown,
        "drawdown, 95th percentile": float(np.quantile(rows[:, 7], 0.95)),
        "mean of the worst runs": float(
            np.sort(rows[:, 3])[: max(1, round(0.05 * len(rows)))].mean()
        ),
        "after fees": float(net.mean()),
        "after fees error": float(net.std(ddof=1) * scale),
        "break-even fee in basis points": 1e4 * total / (volume * price) if volume else 0.0,
    }


def pick(profits: np.ndarray, fills: np.ndarray) -> int:
    """The setting with the most mean profit per standard deviation.

    If none makes money, the one that loses least. Settings that hardly trade are
    left out, because not trading would otherwise be hard to beat.
    """
    mean = np.where(fills.mean(axis=1) >= MIN_FILLS, profits.mean(axis=1), -np.inf)
    if mean.max() <= 0:
        return int(mean.argmax())
    return int((mean / profits.std(axis=1, ddof=1)).argmax())


def tape(job) -> Tape:
    return Tape.from_result(simulate(*job))


def learn(pool, params: MarketParams) -> dict:
    """What the strategies need to know, measured from public data and their own fills."""
    tapes = pool.map(tape, [(params, seed) for seed in FORECAST_SEEDS])
    moves = np.concatenate([t.mid[600:] - t.mid[:-600] for t in tapes])
    forecast = Forecast.fit(tapes, horizon=5.0)

    distances = np.arange(1.0, 9.0)
    probes = run_all(pool, params, [FixedSpread(d) for d in distances], FORECAST_SEEDS)
    fills = probes[:, :, 5].mean(axis=1)
    slope, _ = np.polyfit(distances, np.log(fills), 1)
    return {
        "volatility": float(moves.std() / 60**0.5),
        "decay": float(-slope),
        "fills per hour by distance": dict(zip(distances.tolist(), fills.tolist(), strict=True)),
        "forecast": forecast.weights,
        "forecast horizon": forecast.horizon,
    }


def tune(pool, params: MarketParams, price: float) -> dict:
    learned = learn(pool, params)
    print(json.dumps(learned, indent=2), flush=True)
    chosen = {}
    for name, settings in SETTINGS.items():
        strategies = [build(name, setting, learned) for setting in settings]
        rows = run_all(pool, params, strategies, TUNING_SEEDS)
        before = rows[:, :, 3]
        after = before - FEE * price * rows[:, :, 4]
        chosen[name] = {
            "before fees": settings[pick(before, rows[:, :, 5])],
            "after fees": settings[pick(after, rows[:, :, 5])],
            "grid": [
                {**setting, **summary(row, price)}
                for setting, row in zip(settings, rows, strict=True)
            ],
        }
        print(name, chosen[name]["before fees"], chosen[name]["after fees"], flush=True)
    return {"learned": learned, "strategies": chosen}


def compare(pool, params: MarketParams, price: float, tuned: dict) -> dict:
    output = {}
    for objective in ("before fees", "after fees"):
        names = list(SETTINGS)
        strategies = [
            build(name, tuned["strategies"][name][objective], tuned["learned"]) for name in names
        ]
        rows = run_all(pool, params, strategies, TEST_SEEDS)
        net = rows[:, :, 3] - (FEE * price * rows[:, :, 4] if objective == "after fees" else 0)
        pairs = {}
        for a, b in ((3, 2), (3, 0), (2, 1), (2, 0)):
            gap = net[a] - net[b]
            pairs[f"{names[a]} minus {names[b]}"] = {
                "mean": float(gap.mean()),
                "error": float(1.96 * gap.std(ddof=1) / len(gap) ** 0.5),
            }
        output[f"tuned {objective}"] = {
            "strategies": {n: summary(row, price) for n, row in zip(names, rows, strict=True)},
            "paired differences": pairs,
            "hourly profit": {n: row.round(2).tolist() for n, row in zip(names, net, strict=True)},
        }
        print(objective, json.dumps(output[f"tuned {objective}"]["strategies"], indent=1))
        print(json.dumps(pairs, indent=1), flush=True)
    # The split depends on when adverse selection stops and inventory risk starts.
    flow = build("order flow", tuned["strategies"]["order flow"]["before fees"], tuned["learned"])
    output["order flow by horizon"] = {
        str(horizon): summary(
            run_all(pool, params, [flow], TEST_SEEDS[:100], horizon=horizon)[0], price
        )
        for horizon in (1.0, 10.0, 60.0)
    }
    return output


def ablate(pool, params: MarketParams, price: float, tuned: dict) -> dict:
    """What the forecast adds when everything else is equal.

    Tuning can give the two strategies different margins, which hides this.
    """
    output = []
    for gamma, margin in ((0.01, 0.0), (0.03, 4.0), (0.03, 6.0), (0.03, 8.0)):
        setting = {"risk_aversion": gamma, "margin": margin}
        names = ("Avellaneda-Stoikov with margin", "order flow")
        strategies = [build(name, setting, tuned["learned"]) for name in names]
        without, with_forecast = run_all(pool, params, strategies, TEST_SEEDS)
        gap = with_forecast - without
        scale = 1.96 / len(gap) ** 0.5
        output.append(
            {
                **setting,
                "without": summary(without, price),
                "with": summary(with_forecast, price),
                "difference": {
                    name: {
                        "mean": float(gap[:, column].mean()),
                        "error": float(gap[:, column].std(ddof=1) * scale),
                    }
                    for name, column in (("spread", 0), ("adverse selection", 1), ("total", 3))
                },
            }
        )
        print(setting, json.dumps(output[-1]["difference"]), flush=True)
    return output


RISK_AVERSIONS = (0.001, 0.003, 0.01, 0.03, 0.1)
RISK_MARGIN = 8.0


def risk(pool, params: MarketParams, price: float, tuned: dict) -> list[dict]:
    """How risk aversion trades profit against drawdown, with the margin held fixed."""
    settings = [{"risk_aversion": g, "margin": RISK_MARGIN} for g in RISK_AVERSIONS]
    strategies = [
        build("Avellaneda-Stoikov with margin", setting, tuned["learned"]) for setting in settings
    ]
    rows = run_all(pool, params, strategies, TEST_SEEDS)
    output = [
        {**setting, **summary(row, price)} for setting, row in zip(settings, rows, strict=True)
    ]
    for row in output:
        print(json.dumps(row), flush=True)
    return output


def scenarios(params: MarketParams) -> dict[str, tuple[MarketParams, AgentParams]]:
    usual = AgentParams()
    changes = {
        "as calibrated": {},
        "informed traders look half as often": {"informed_rate": params.informed_rate / 2},
        "informed traders look twice as often": {"informed_rate": params.informed_rate * 2},
        "half the noise trading": {"burst_rate": params.burst_rate / 2},
        "twice the noise trading": {"burst_rate": params.burst_rate * 2},
        "volatility 30% lower": {"volatility": params.volatility * 0.7},
        "volatility 50% higher": {"volatility": params.volatility * 1.5},
    }
    result = {name: (replace(params, **change), usual) for name, change in changes.items()}
    for latency in (0.01, 0.2, 0.5):
        result[f"latency {latency * 1000:.0f} ms"] = (params, replace(usual, latency=latency))
    return result


def stress(pool, params: MarketParams, price: float, tuned: dict) -> dict:
    """The strategies keep the settings and the forecast they learned in the usual market."""
    names = list(SETTINGS)
    strategies = [
        build(name, tuned["strategies"][name]["before fees"], tuned["learned"]) for name in names
    ]
    output = {}
    for scenario, (market, agent) in scenarios(params).items():
        rows = run_all(pool, market, strategies, STRESS_SEEDS, agent)
        output[scenario] = {n: summary(row, price) for n, row in zip(names, rows, strict=True)}
        totals = {n: (round(s["total"]), round(s["error"])) for n, s in output[scenario].items()}
        print(scenario, totals, flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["tune", "compare", "ablate", "risk", "stress"])
    step = parser.parse_args().step

    params = MarketParams(**json.loads((RESULTS / "market.json").read_text()))
    price = json.loads((RESULTS / "calibration.json").read_text())["mean price in ticks"]
    with Pool() as pool:
        if step == "tune":
            output = tune(pool, params, price)
        else:
            tuned = json.loads((RESULTS / "tune.json").read_text())
            output = {"compare": compare, "ablate": ablate, "risk": risk, "stress": stress}[step](
                pool, params, price, tuned
            )
    (RESULTS / f"{step}.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()

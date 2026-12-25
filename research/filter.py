"""Does the particle filter help? In the simulator, and on recorded days.

    python research/filter.py fit        # About 5 minutes on 4 cores.
    python research/filter.py predict    # Under a minute.
    python research/filter.py tune       # About 16 minutes.
    python research/filter.py compare    # About an hour.
    python research/filter.py days       # About 40 minutes.

Each step reads the results of the ones before it, and of evaluate.py tune.
"""

import argparse
import json
from dataclasses import asdict, replace
from functools import partial
from multiprocessing import Pool

import numpy as np
from calibrate import DATA, LOT, RESULTS, SYMBOL, TICK
from evaluate import FORECAST_SEEDS, SETTINGS, TEST_SEEDS, TUNING_SEEDS, build, pick, run_all
from replay_days import MARCH_TEST_DAYS, TUNING_DAYS, UNSEEN_DAYS, day_tape

from mms.sim.accounting import split_profit
from mms.sim.binance import download, load_recording
from mms.sim.forecast import Forecast, feature_table
from mms.sim.market import SAMPLE_INTERVAL, MarketParams, simulate
from mms.sim.moments import Tape
from mms.sim.particle import FlowModel, ParticleFilter, filter_tape, fit
from mms.sim.replay import Fill, replay
from mms.sim.strategies import AvellanedaStoikov, FilteredValue

PREDICTION_SEEDS = range(50_000, 50_040)
AHEAD = 50  # Samples in 5 seconds.
PLAIN = "Avellaneda-Stoikov with margin"
EQUAL_SETTINGS = [(0.01, 0.0), (0.03, 4.0), (0.03, 6.0), (0.03, 8.0)]


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


PARAMS = MarketParams(**read("market"))
LEARNED = read("tune")["learned"]
KNOWN = {key: LEARNED[key] for key in ("volatility", "decay")}


def with_error(values) -> dict:
    values = np.asarray(values, float)
    return {
        "mean": float(values.mean()),
        "error": float(1.96 * values.std(ddof=1) / len(values) ** 0.5),
    }


def simulated_tape(seed: int) -> Tape:
    return Tape.from_result(simulate(PARAMS, seed))


def real_hours(day: str) -> list[Tape]:
    """Every third hour of a day, each as a tape of its own."""
    tape = day_tape(day)
    count = round(3600 / tape.step)
    hours = []
    for hour in range(TUNING_DAYS.index(day) % 3, len(tape.bid) // count, 3):
        samples = slice(hour * count, (hour + 1) * count)
        inside = (tape.trade_time >= hour * 3600) & (tape.trade_time < (hour + 1) * 3600)
        books = {k: getattr(tape, k)[samples] for k in ("bid", "ask", "bid_size", "ask_size")}
        trades = {
            k: getattr(tape, k)[inside]
            for k in ("trade_time", "trade_side", "trade_size", "trade_last_price", "trade_mid")
        }
        trades["trade_time"] = trades["trade_time"] - hour * 3600
        hours.append(replace(tape, **books, **trades))
    return hours


def fit_both(pool) -> dict:
    def report(i, missed, model):
        print(i, round(missed, 5), model, flush=True)

    each = partial(pool.map, chunksize=1)
    simulated = fit(pool.map(simulated_tape, FORECAST_SEEDS), run=each, report=report)
    hours = sum(pool.map(real_hours, TUNING_DAYS, chunksize=1), [])
    real = fit(hours, run=each, report=report)
    return {"simulator": asdict(simulated), "real tuning days": asdict(real)}


def scores(guess: np.ndarray, mid: np.ndarray) -> list[float]:
    """What a guess of the next move misses, the move itself, both squared."""
    move, guess = mid[AHEAD:] - mid[:-AHEAD], guess[:-AHEAD]
    return [float(x) for x in ((move - guess) @ (move - guess), move @ move)]


def linear(tape: Tape, weights) -> np.ndarray:
    return feature_table(tape) @ np.array(weights)


def explained(rows: np.ndarray) -> dict:
    """R squared of 5-second moves by predictor, and the gap between the first two.

    `rows` holds the scores by run, then predictor. The interval resamples the runs.
    """
    rng = np.random.default_rng(0)
    draws = rng.integers(len(rows), size=(2000, len(rows)))

    def r_squared(sums):
        return 1 - sums[..., 0] / sums[..., 1]

    pooled = r_squared(rows.sum(axis=0))
    resampled = r_squared(rows[draws].sum(axis=1))
    gap = resampled[:, 0] - resampled[:, 1]
    return {
        "filter": float(pooled[0]),
        "linear forecast": float(pooled[1]),
        "difference": float(pooled[0] - pooled[1]),
        "difference, 95% interval": np.quantile(gap, [0.025, 0.975]).tolist(),
        "runs where the filter wins": int((rows[:, 0, 0] < rows[:, 1, 0]).sum()),
        "runs": len(rows),
    }


def check_hour(job) -> tuple:
    """How close the filter gets to what only the simulator knows."""
    seed, model = job
    result = simulate(PARAMS, seed)
    tape = Tape.from_result(result)
    follower = ParticleFilter(model)
    arrival = np.ceil(tape.trade_time / SAMPLE_INTERVAL - 1e-9).astype(int).tolist()
    sides = tape.trade_side.tolist()
    guess, chances, informed, done = [], [], [], 0
    for i, book in enumerate(zip(tape.bid.tolist(), tape.ask.tolist(), strict=True)):
        first = done
        while done < len(arrival) and arrival[done] <= i:
            follower.on_trade(sides[done])
            done += 1
        guess.append(follower.on_quote(*book).fair_value)
        for k in range(first, done) if i else ():
            chances.append(follower.informed_chance[0 if sides[k] > 0 else 1])
            informed.append(result.trade_informed[k])
    guess = np.array(guess) - tape.mid
    line = linear(tape, LEARNED["forecast"])
    hidden = result.fair_value - tape.mid
    errors = [float(np.mean((hidden - g) ** 2)) for g in (0, line, guess)]
    links = [float(np.corrcoef(hidden, g)[0, 1]) for g in (line, guess)]
    return [scores(guess, tape.mid), scores(line, tape.mid)], errors, links, chances, informed


def predict(pool) -> dict:
    model = FlowModel(**read("filter_fit")["simulator"])
    parts = pool.map(check_hour, [(seed, model) for seed in PREDICTION_SEEDS], chunksize=1)
    rows, errors, links, chances, informed = zip(*parts, strict=True)
    errors, links = np.array(errors), np.array(links)
    chance, informed = np.concatenate(chances), np.concatenate(informed)
    groups = np.array_split(np.argsort(chance), 10)
    rank = np.argsort(np.argsort(chance))
    n = informed.sum()
    return {
        "next 5 s": explained(np.array(rows)),
        "distance to the hidden value": {
            name: float(errors[:, i].mean() ** 0.5)
            for i, name in enumerate(("mid", "linear forecast", "filter"))
        },
        "correlation with hidden value minus mid": {
            "linear forecast": with_error(links[:, 0]),
            "filter": with_error(links[:, 1]),
            "difference": with_error(links[:, 1] - links[:, 0]),
        },
        "informed trades": {
            "estimated share": float(chance.mean()),
            "true share": float(informed.mean()),
            "chance to rank an informed trade above a noise trade": float(
                (rank[informed == 1].mean() - (n - 1) / 2) / (len(informed) - n)
            ),
            "estimated and true share by tenth": [
                [float(chance[g].mean()), float(informed[g].mean())] for g in groups
            ],
        },
    }


def filtered(model: FlowModel, risk_aversion: float, margin: float, follow_flow=False):
    return FilteredValue(
        risk_aversion, margin=margin, model=model, follow_flow=follow_flow, **KNOWN
    )


def tune(pool) -> dict:
    model = FlowModel(**read("filter_fit")["simulator"])
    settings = SETTINGS[PLAIN]
    rows = run_all(pool, PARAMS, [filtered(model, **s) for s in settings], TUNING_SEEDS)
    best = settings[pick(rows[:, :, 3], rows[:, :, 5])]
    return {
        "before fees": best,
        "grid": [
            {**s, "profit": with_error(r[:, 3]), "fills": float(r[:, 5].mean())}
            for s, r in zip(settings, rows, strict=True)
        ],
    }


def against(reference: np.ndarray, rows: np.ndarray) -> dict:
    return {
        "profit": with_error(rows[:, 3]),
        "deviation": float(rows[:, 3].std(ddof=1)),
        "adverse selection": float(rows[:, 1].mean()),
        "fills": float(rows[:, 5].mean()),
        "gain": with_error(rows[:, 3] - reference[:, 3]),
    }


def compare(pool) -> dict:
    model = FlowModel(**read("filter_fit")["simulator"])
    output = {}
    for gamma, margin in EQUAL_SETTINGS:
        setting = {"risk_aversion": gamma, "margin": margin}
        strategies = {
            "mid": build(PLAIN, setting, LEARNED),
            "order flow": build("order flow", setting, LEARNED),
            "filter": filtered(model, gamma, margin),
        }
        if margin in (4.0, 8.0):
            strategies["filter, margin follows the flow"] = filtered(model, gamma, margin, True)
        rows = run_all(pool, PARAMS, list(strategies.values()), TEST_SEEDS)
        key = f"risk aversion {gamma}, margin {margin}"
        output[key] = {n: against(rows[0], r) for n, r in zip(strategies, rows, strict=True)}
        output[key]["filter minus order flow"] = with_error(rows[2][:, 3] - rows[1][:, 3])
        print(key, json.dumps(output[key]), flush=True)
    tuned = read("tune")["strategies"]
    best = {name: tuned[name]["before fees"] for name in (PLAIN, "order flow")}
    chosen = read("filter_tune")["before fees"]
    strategies = [build(name, setting, LEARNED) for name, setting in best.items()]
    rows = run_all(pool, PARAMS, [*strategies, filtered(model, **chosen)], TEST_SEEDS)
    output["each with its tuned settings"] = {
        "settings": {**best, "filter": chosen},
        **{n: against(rows[0], r) for n, r in zip([*best, "filter"], rows, strict=True)},
        "filter minus order flow": with_error(rows[2][:, 3] - rows[1][:, 3]),
    }
    print(json.dumps(output["each with its tuned settings"]), flush=True)
    return output


class Recorder(FilteredValue):
    """Keeps every estimate. On a recorded day they do not depend on the quotes."""

    def reset(self) -> None:
        super().reset()
        self.seen = []

    def see(self, observation):
        estimate = super().see(observation)
        self.seen.append(estimate.fair_value)
        return estimate


class Playback(AvellanedaStoikov):
    """The same strategy with the estimates already worked out."""

    values: list[float]

    def centre(self, observation) -> float:
        value = self.values[round(observation.time / SAMPLE_INTERVAL)]
        return super().centre(observation) - observation.mid + value


def check_day(job) -> dict:
    day, model, real_model, real_weights, settings = job
    download(SYMBOL, day, DATA)
    recording = load_recording(SYMBOL, day, DATA, TICK, LOT)
    recorder = Recorder(settings[0][0], margin=settings[0][1], model=model, **KNOWN)
    replay(recording, recorder)
    values = recorder.seen

    profits = {}
    for fill in Fill:
        for gamma, margin in settings:
            setting = {"risk_aversion": gamma, "margin": margin}
            playback = Playback(gamma, margin=margin, **KNOWN)
            playback.values = values
            strategies = {
                "mid": build(PLAIN, setting, LEARNED),
                "order flow": build("order flow", setting, LEARNED),
                "filter": playback,
            }
            for name, strategy in strategies.items():
                result = replay(recording, strategy, fill)
                hours = (result.time[-1] - result.time[0]) / 3600
                row = split_profit(result)
                key = f"{fill.value}, risk aversion {gamma}, margin {margin}"
                profits.setdefault(key, {})[name] = [row.total / hours, row.fills / hours]

    tape = day_tape(day)
    count = min(len(values), len(tape.bid))
    mid = tape.mid[:count]
    guess = np.array(values[:count]) - mid
    line = linear(tape, LEARNED["forecast"])[:count]
    output = {"profits": profits, "simulator": [scores(guess, mid), scores(line, mid)]}
    if day in MARCH_TEST_DAYS:
        guess = filter_tape([real_model], tape)[:count, 0]
        line = linear(tape, real_weights)[:count]
        output["real"] = [scores(guess, mid), scores(line, mid)]
    print(day, flush=True)
    return output


def days(pool) -> dict:
    models = read("filter_fit")
    simulated, real = (FlowModel(**models[k]) for k in ("simulator", "real tuning days"))
    weights = Forecast.fit(pool.map(day_tape, TUNING_DAYS, chunksize=1), 5.0).weights
    settings = [(0.03, 4.0), (0.03, 8.0)]
    chosen = read("filter_tune")["before fees"]
    chosen = (chosen["risk_aversion"], chosen["margin"])
    if chosen not in settings:
        settings.append(chosen)
    jobs = [(day, simulated, real, weights, settings) for day in UNSEEN_DAYS]
    parts = pool.map(check_day, jobs, chunksize=1)
    profits = {}
    for key in parts[0]["profits"]:
        by_name = {
            name: np.array([part["profits"][key][name] for part in parts])
            for name in parts[0]["profits"][key]
        }
        profits[key] = {
            name: {
                "profit": with_error(rows[:, 0]),
                "fills": float(rows[:, 1].mean()),
                "gain": with_error(rows[:, 0] - by_name["mid"][:, 0]),
            }
            for name, rows in by_name.items()
        }
        gap = by_name["filter"][:, 0] - by_name["order flow"][:, 0]
        profits[key]["filter minus order flow"] = with_error(gap)
    return {
        "days": len(parts),
        "profit by the hour": profits,
        "next 5 s, learned in the simulator": explained(np.array([p["simulator"] for p in parts])),
        "next 5 s, learned in February, tested in March": explained(
            np.array([part["real"] for part in parts if "real" in part])
        ),
    }


def main() -> None:
    steps = {"fit": fit_both, "predict": predict, "tune": tune, "compare": compare, "days": days}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=steps)
    step = parser.parse_args().step
    with Pool() as pool:
        output = steps[step](pool)
    text = json.dumps(output, indent=1)
    (RESULTS / f"filter_{step}.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

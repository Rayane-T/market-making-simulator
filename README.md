# market-making-simulator

**My simulator said these trading strategies made money. Real market data said they did
not.** This project builds a market from scratch, tests four market-making strategies in
it, and then checks the answer on 56 days of recorded quotes and trades.

![Profit of each strategy in the simulator and on real days](research/figures/headline.png)

A market maker quotes a price to buy and a price to sell, and hopes to earn the
difference. The risk is that the people who accept its prices know something it does not.

- **In the simulator,** the three strategies that control their inventory made 0.14 to 0.46
  USDT an hour before fees, with narrow confidence intervals.
- **On real days,** with the same settings, all of them lost money. This holds whether
  their orders are assumed to be first or last in the queue.
- **Tuned again on real data,** none of the 84 settings that traded regularly made money if
  their orders were last in the queue.
- **A particle filter** that estimates the hidden fair value predicted prices better in the
  simulator, and worse than no forecast at all on real days.

The [research note](research/README.md) explains why the simulator was wrong, what I fixed
and what is still missing. Two more notes cover the [particle
filter](research/particle-filter.md) and the [cost of trading a large
order](research/execution.md).

## What is in it

- **A matching engine in C++20.** It handles 5.7 to 8.5 million requests per second and is
  checked against a simple Python version on random orders.
- **A simulated market** with informed traders, noise traders and competing market makers,
  fitted to three days of Binance futures data.
- **Quoting strategies,** from a fixed spread to Avellaneda-Stoikov with a price forecast or
  a particle filter.
- **A replay** that runs the same strategies on recorded days.
- **Experiments** on separate seeds and days for tuning and testing, with confidence
  intervals, drawdowns and stress tests.

## Try it

You need Python 3.12 or newer, CMake 3.25 or newer, and GCC or Clang with C++20 support.

```sh
pip install '.[test]'
python -m pytest
```

```python
import json
from pathlib import Path

from mms.sim.accounting import split_profit
from mms.sim.market import MarketParams, simulate
from mms.sim.strategies import FixedSpread

params = MarketParams(**json.loads(Path("research/results/market.json").read_text()))
result = simulate(params, seed=1, duration=3600, strategy=FixedSpread(half_spread=2))
split_profit(result)
# Profit(spread=..., adverse_selection=..., inventory=..., total=..., ...)
```

The strategy trades in the same order book as everyone else, sees only public
information, and acts with a delay. The same seed gives every strategy the same fair value
and the same traders, so results can be compared pair by pair.

To use the matching engine on its own:

```python
import mms

book = mms.OrderBook()
book.submit(1, mms.Side.SELL, mms.OrderType.LIMIT, price=100, quantity=5)
book.submit(2, mms.Side.BUY, mms.OrderType.MARKET, price=0, quantity=3)
# [Accepted(id=2), Trade(maker_id=1, taker_id=2, ..., price=100, quantity=3)]
```

For large runs, `OrderBook.process` applies a NumPy array of requests in one call.

## Repeat the research

```sh
pip install '.[research]'
python research/calibrate.py              # Fit the market to real days.
python research/evaluate.py tune          # Also: compare, ablate, risk, stress.
python research/replay_days.py transfer   # Also: tune.
python research/filter.py fit             # Also: predict, tune, compare, days.
python research/execution.py
python research/figures.py
```

The data comes from Binance's public archive, which needs no account. The scripts download
about 450 MB. Everything together takes about four hours on 4 cores, and the results are
already in `research/results`.

## Work on the C++ code

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

You also need Ninja. The first configure downloads Catch2, the test library. The `debug` preset turns on the
address and undefined-behaviour sanitizers. Use `release` for an optimised build. Format
C++ code with `clang-format` 18 before pushing, as the GitHub checks use the same version.

### Speed

`build/release/bench/mms_benchmark` replays one million synthetic requests: 50% resting
orders, 35% cancels, 10% modifies and 5% market orders. On a cloud machine with a 2.1 GHz
Intel Xeon and GCC 13:

| Resting orders | Requests per second | p50 | p99 | p99.9 |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 8.5 million | 139 ns | 429 ns | 740 ns |
| 10,000 | 7.8 million | 151 ns | 434 ns | 753 ns |
| 100,000 | 5.7 million | 212 ns | 857 ns | 2,075 ns |

Latencies include about 30 to 40 ns for reading the clock. Throughput is timed separately,
without it.

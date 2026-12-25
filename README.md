# market-making-simulator

A market-making simulator built around a C++20 matching engine, calibrated to real
crypto futures data. The [research note](research/README.md) compares four quoting
strategies and explains where the simulator can and cannot be trusted.

## Build and test

You need CMake 3.25 or newer, Ninja, and GCC or Clang with C++20 support. The
first configure downloads Catch2, the test library.

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

The `debug` preset turns on the address and undefined-behaviour sanitizers. Use
`release` for an optimised build.

## Use it from Python

You need Python 3.12 or newer.

```sh
pip install '.[test]'
python -m pytest
```

```python
import mms

book = mms.OrderBook()
book.submit(1, mms.Side.SELL, mms.OrderType.LIMIT, price=100, quantity=5)
book.submit(2, mms.Side.BUY, mms.OrderType.MARKET, price=0, quantity=3)
# [Accepted(id=2), Trade(maker_id=1, taker_id=2, ..., price=100, quantity=3)]
```

For large simulations, `OrderBook.process` applies a NumPy array of requests in
one call and returns the events as an array. See `help(mms.OrderBook.process)`.

## Simulate a market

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

A hidden fair value moves at random. Other market makers follow it with a delay,
informed traders take quotes that are out of date, and noise traders trade for no
reason related to the price. The strategy trades in the same order book, sees only
public information, and has a delay of its own.

The same seed gives every strategy the same fair value and the same traders, so
results can be compared pair by pair.

## Calibrate to real data

```sh
pip install '.[research]'
python research/calibrate.py
```

This downloads five days of QNTUSDT futures data (about 40 MB) from Binance's
public archive, which needs no account. It fits the simulated market to three of the
days and compares it with the other two. The results are in `research/results`. Use
`--check` to compare without fitting again.

## Compare the strategies

```sh
python research/evaluate.py tune
python research/evaluate.py compare
python research/evaluate.py ablate
python research/evaluate.py stress
```

`tune` picks the settings of each strategy, `compare` runs them on 400 simulated
hours they were not tuned on, `ablate` measures what the forecast adds on its own, and
`stress` changes the market and the latency. Together they take about 40 minutes on
4 cores.

## Benchmark

```sh
cmake --preset release
cmake --build --preset release
build/release/bench/mms_benchmark
```

This replays one million synthetic requests at three book sizes: 50% resting orders,
35% cancels, 10% modifies and 5% market orders. On a cloud machine with a 2.1 GHz
Intel Xeon and GCC 13:

| Resting orders | Requests per second | p50 | p99 | p99.9 |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 8.5 million | 139 ns | 429 ns | 740 ns |
| 10,000 | 7.8 million | 151 ns | 434 ns | 753 ns |
| 100,000 | 5.7 million | 212 ns | 857 ns | 2,075 ns |

Latencies include about 30 to 40 ns for reading the clock. Throughput is timed
separately, without it.

## Contribute

Format C++ code with `clang-format` 18 before pushing. The GitHub checks use the
same version.

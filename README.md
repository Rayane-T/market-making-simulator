# Market-making simulator

A limit order book simulator for studying market-making strategies, with a C++20 matching
engine and Python research code. The simulated market is calibrated to QNTUSDT perpetual
futures on Binance. Strategies are evaluated both in simulation and by replay on 56 days of
recorded quotes and trades.

## Components

- **Matching engine** (C++20, `src/`): price-time priority, with limit, market,
  immediate-or-cancel and post-only orders. Tested against a reference implementation in
  Python.
- **Simulated market** (`python/mms/sim/market.py`): informed traders, noise traders and
  competing market makers trade around a latent fair value. Parameters are fitted to 24
  statistics from three days of data.
- **Strategies** (`python/mms/sim/strategies.py`): fixed spread, Avellaneda-Stoikov (2008),
  Avellaneda-Stoikov with an adverse selection margin, and variants centred on an order flow
  forecast or a particle filter estimate of the fair value.
- **Replay** (`python/mms/sim/replay.py`): runs the same strategies on recorded data, with
  orders assumed either first or last in the queue.

## Results

Mean profit in USDT per hour before fees, with 95% confidence intervals. Orders are 1 QNT,
about 140 USDT. Settings were chosen in simulation and kept fixed for the replay.

| Strategy | Simulation (400 hours) | Replay, first in queue (56 days) | Replay, last in queue (56 days) |
| --- | ---: | ---: | ---: |
| Fixed spread | -2.26 ± 0.92 | -1.46 ± 0.90 | -1.63 ± 0.89 |
| Avellaneda-Stoikov | 0.14 ± 0.04 | -0.31 ± 0.15 | -0.34 ± 0.16 |
| Avellaneda-Stoikov with margin | 0.38 ± 0.06 | -0.25 ± 0.15 | -0.34 ± 0.16 |
| Order flow forecast | 0.46 ± 0.06 | -0.17 ± 0.11 | -0.22 ± 0.12 |

![Mean profit in simulation and in replay, by strategy](research/figures/headline.png)

The inventory-aware strategies are profitable in simulation but not in replay. The main
cause identified is that the simulator underestimates adverse selection for orders resting
far from the mid price.

Methods, further results and limitations are in the research notes:

- [Strategy evaluation](research/README.md)
- [Particle filter for the latent fair value](research/particle-filter.md)
- [Execution cost of large orders](research/execution.md)

## Installation

Requires Python 3.12 or newer, and GCC or Clang with C++20 support.

```sh
git clone https://github.com/Rayane-T/market-making-simulator.git
cd market-making-simulator
python3 -m venv .venv
source .venv/bin/activate
pip install '.[test,research]'
python -m pytest
```

## Usage

Run a strategy in the simulated market for one hour:

```python
import json
from pathlib import Path

from mms.sim.accounting import split_profit
from mms.sim.market import MarketParams, simulate
from mms.sim.strategies import FixedSpread

params = MarketParams(**json.loads(Path("research/results/market.json").read_text()))
result = simulate(params, seed=1, duration=3600, strategy=FixedSpread(half_spread=2))
print(split_profit(result))
```

Profit is in ticks times lots, where 1,000 equals 1 USDT. The same seed gives every strategy
the same fair value path and the same traders.

Use the matching engine directly:

```python
import mms

book = mms.OrderBook()
book.submit(1, mms.Side.SELL, mms.OrderType.LIMIT, price=100, quantity=5)
print(book.submit(2, mms.Side.BUY, mms.OrderType.MARKET, price=0, quantity=3))
```

## Reproducing the results

```sh
python research/calibrate.py
for step in tune compare ablate risk stress; do python research/evaluate.py $step; done
for step in transfer tune; do python research/replay_days.py $step; done
for step in fit predict tune compare days; do python research/filter.py $step; done
python research/execution.py
python research/figures.py
```

The full run takes about four hours on 4 cores and downloads about 450 MB from
[Binance's public archive](https://github.com/binance/binance-public-data). No account is
needed. The outputs are already in `research/results` and `research/figures`.

## C++ development

Requires CMake 3.25 or newer and Ninja.

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

The `debug` preset enables the address and undefined-behaviour sanitizers. C++ code is
formatted with `clang-format` 18.

To run the benchmark:

```sh
cmake --preset release
cmake --build --preset release
build/release/bench/mms_benchmark
```

The workload is one million synthetic requests: 50% resting orders, 35% cancels, 10%
modifies and 5% market orders. Measured on a 2.1 GHz Intel Xeon with GCC 13:

| Resting orders | Requests per second | p50 | p99 | p99.9 |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 8.5 million | 139 ns | 429 ns | 740 ns |
| 10,000 | 7.8 million | 151 ns | 434 ns | 753 ns |
| 100,000 | 5.7 million | 212 ns | 857 ns | 2,075 ns |

Latencies include 30 to 40 ns of clock overhead.

## License

[MIT](LICENSE)

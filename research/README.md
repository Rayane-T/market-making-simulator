# Can a simple strategy make a market in a crypto future?

**In this simulator, only by quoting far from the price, and that is where the
simulator is too optimistic.** Close to the price, resting orders lose to informed
traders, in the simulator and in the real data alike. Skewing quotes against inventory
cuts risk by more than ten times. My order flow forecast works as a forecast, but adds
nothing measurable at the settings that make money.

## The market

The model follows QNTUSDT, a perpetual future on Binance, in March 2024. Its spread is
usually one to four ticks, so there is a real choice of where to quote. One tick is
0.01 USDT, about 0.7 basis points of the price.

A hidden fair value moves at random, with occasional jumps. Three groups trade around it
in the C++ order book:

- **Other market makers** quote around the fair value, but each refreshes only now and
  then, so some quotes are always out of date.
- **Informed traders** see the fair value and take quotes that are out of date.
- **Noise traders** send bursts of orders on one side for no reason.

The strategy sees only the public book and trades. Its orders arrive 50 ms after it
decides. It quotes 1 QNT (about 140 USDT) a side and holds at most 10.

## Does it look like the real market?

I fitted 19 parameters to 24 statistics from three days (25 to 27 March 2024), and
compared the result with two more days (28 and 29 March).

![Statistics of real days and of the simulator](figures/calibration.png)

Spread, volatility and the price move after a trade fit well. Three things do not:

- Real order flow keeps its direction for longer. The correlation between an order's side
  and the side five orders later is 0.09 in the data and 0.01 here.
- The simulator has fewer very large orders.
- The held-out days were calmer, with about half the orders and three quarters of the
  volatility. One set of parameters does not cover every day.

### The check that mattered most

My first version matched the usual statistics and was still badly wrong. Tuning
found a very profitable strategy that quoted about 30 ticks from the price. Large
simulated orders carried no information, so the price usually came back after them. In the
real data it often does not.

I now also fit what a small resting order earns per fill at 2, 4 and 8 ticks from the mid:

![Profit of a resting order by distance](figures/resting.png)

Up to 4 ticks, the simulator and the real days agree: resting orders lose money. Further
out they part. At 8 ticks an order makes 2.5 ticks per lot in the simulator, against 0.1
on average on the real days. At 12 ticks it is 7.5 against 0.5. Real days also differ a
lot from each other, from -3.8 to 5.7 at 12 ticks.

## The strategies

1. **Fixed spread** quotes the same distance either side of the mid.
2. **Avellaneda-Stoikov** (2008) moves both quotes against its inventory and widens them
   with volatility and risk aversion. I hold the time to the horizon at 60 seconds,
   because crypto never closes.
3. **Avellaneda-Stoikov with margin** adds a constant to the half-spread. The original
   model assumes that fills say nothing about the next price move, which is false here.
4. **Order flow** also replaces the mid by a forecast of the price in 5 seconds. The
   forecast is linear in four things: the sizes at the best prices, signed trade volume
   over about 1 and 10 seconds, and recent momentum.

Each strategy chose from 24 settings on 40 simulated hours, by mean profit over standard
deviation. Settings with fewer than 10 fills an hour were left out. The results below use
400 other hours. Every strategy faced the same 400 fair values and traders.

## Results

USDT per hour, with 95% confidence intervals. Adverse selection is how far the mid moves
against a fill in the next 10 seconds. Inventory is every move after that.

| | Spread | Adverse selection | Inventory | Profit before fees | Standard deviation | Fills |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed spread | 5.30 | -7.06 | -0.50 | **-2.26 ± 0.92** | 9.39 | 141 |
| Avellaneda-Stoikov | 0.59 | -0.43 | -0.02 | **0.14 ± 0.04** | 0.39 | 16 |
| Avellaneda-Stoikov with margin | 1.29 | -0.88 | -0.03 | **0.38 ± 0.06** | 0.57 | 22 |
| Order flow | 0.90 | -0.42 | -0.01 | **0.46 ± 0.06** | 0.57 | 12 |

**Quoting close loses.** The spread earned is real, but adverse selection is larger:

![Profit of the fixed spread by width](figures/width.png)

The fixed spread looked best at 5 ticks in tuning, with a profit of almost zero. On new
hours it lost.

**Inventory control is the biggest gain.** The fixed spread holds 4.8 QNT on average and
the others less than 0.2. Trading less is not the reason: at 12 ticks, with 23 fills an
hour, its profit still varies ten times more than that of Avellaneda-Stoikov with margin.

**The forecast does not explain the order flow strategy's lead.** It beats
Avellaneda-Stoikov with margin by 0.08 ± 0.06, but tuning also gave it a wider margin. With
identical settings, the forecast adds:

| Risk aversion | Margin | Profit without the forecast | What the forecast adds |
| ---: | ---: | ---: | ---: |
| 0.01 | 0 | -5.19 | 0.64 ± 0.07 |
| 0.03 | 4 | 0.12 | 0.02 ± 0.05 |
| 0.03 | 6 | 0.38 | 0.02 ± 0.05 |
| 0.03 | 8 | 0.45 | 0.01 ± 0.04 |

It helps a strategy that quotes close and loses anyway. Once the quotes are wide, such a
small shift hardly matters.

The forecast itself is weak but real. Fitted on simulated data only, it explains 0.3% of
the variance of 5-second moves on the two held-out real days. Fitted on real data, it
explains 0.6%. At 1 and 10 seconds the simulated version does not carry over.

**Fees take most of what is left.** A regular Binance account pays 0.02% on resting
orders, about 2.8 ticks per lot. With the settings above, only the order flow strategy
stays positive, at 0.14 ± 0.05 USDT an hour. Tuned again with fees included,
Avellaneda-Stoikov with margin and the order flow strategy pick the same settings and
make 0.22 ± 0.11 and 0.23 ± 0.11. The difference is 0.00 ± 0.07.

## Where it fails

**The profits come from where the simulator is least reliable.** With no inventory, the
tuned order flow strategy quotes about 18 ticks from the mid, and it earns about 4 ticks
per lot before fees. At 12 ticks the simulator already overstates what a fill is worth by
about 7. I do not think these profits would survive on the real market.

**It breaks when the market changes.** Each strategy kept its settings while I changed
the market, over 100 hours each:

![Profit under stress](figures/stress.png)

- With 50% more volatility, every strategy loses money.
- With 500 ms of latency, every strategy loses money.
- With half the noise traders, profits all but disappear.

The order flow strategy copes better with volatility and latency, but its wider margin
may be the reason.

**The other market makers do not fight back.** They never react to the strategy's quotes.
Real competitors would.

**There is only one market and one week.** Binance stopped publishing best quotes for
futures in March 2024, so newer days need another source.

## What I would do next

1. Replay the strategies on recorded quotes and trades instead of simulated ones.
2. Make the simulated price come back less after large orders, and keep order flow in one
   direction for longer.
3. Let volatility change over time, and let the strategy adapt its width to it.

## Reproduce it

```sh
pip install '.[research]'
python research/calibrate.py
python research/evaluate.py tune
python research/evaluate.py compare
python research/evaluate.py ablate
python research/evaluate.py stress
python research/figures.py
```

This takes about 50 minutes on 4 cores. The numbers are in `research/results`.

## Sources

- M. Avellaneda and S. Stoikov, "High-frequency trading in a limit order book",
  Quantitative Finance 8(3), 2008.
- [Binance public data](https://github.com/binance/binance-public-data)
- [Binance futures fees](https://www.binance.com/support/faq/360033544231)

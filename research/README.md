# Can a simple strategy make a market in a crypto future?

**My simulator said yes. Real data said no.** I built a simulated market, fitted it to
three days of real trading, and tuned four strategies in it. Three of them made money there.
On 56 real days that neither the simulator nor the strategies had seen, all of them lost.

![Profit of each strategy in the simulator and on real days](figures/headline.png)

The simulator agrees with real data close to the price, where informed traders beat resting
orders. It is too generous far from the price, and that is where tuning sent the
strategies.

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

## Results in the simulator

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

## Results on real days

The replay runs the same strategies on recorded quotes and trades, with the same 50 ms
delay. The data does not show the queue, so I ran each strategy twice. **Last in the queue**
fills an order only when the market goes through its price. **First in the queue** also
fills it when the market trades at its price. The truth lies in between.

I first kept the settings that were best in the simulator. The 56 days are all of February
and March 2024, without the three days of the fit and 31 March, which has no quotes. Profit
is in USDT per hour before fees, and the intervals treat each day as one observation.

| | Simulator | Real days, first in the queue | Real days, last in the queue |
| --- | ---: | ---: | ---: |
| Fixed spread | -2.26 ± 0.92 | -1.46 ± 0.90 | -1.63 ± 0.89 |
| Avellaneda-Stoikov | 0.14 ± 0.04 | -0.31 ± 0.15 | -0.34 ± 0.16 |
| Avellaneda-Stoikov with margin | 0.38 ± 0.06 | -0.25 ± 0.15 | -0.34 ± 0.16 |
| Order flow | 0.46 ± 0.06 | -0.17 ± 0.11 | -0.22 ± 0.12 |

**Tuning on real data does not rescue them.** I gave every strategy a second chance: it
measured volatility, fill rates and its forecast on ten real days in February, and chose
again from its 24 settings there. Of the 84 settings that filled at least 10 orders an hour,
none made money when last in the queue. When first in the queue, 14 did. The settings chosen
on those days then all lost in March, on 27 days they had not seen. The best was order flow,
at -0.47 ± 0.32 last in the queue and -0.45 ± 0.47 first in the queue.

This is a result about these simple strategies on this market. Real market makers use faster
connections, prices from other markets and lower fees.

**A better model of the simulator is not a better model of the market.** I also built a
[particle filter](particle-filter.md) that estimates the hidden fair value from the public
book and trades. In the simulator it explains 1.0% of 5-second price moves, against 0.6% for
the order flow forecast, and adds a little profit. On the 56 real days it explains -3.4%,
which is worse than predicting no move, and it does not change the losses. It learned the
rules of my simulator, and the real market does not follow them.

## Drawdown

Average profit hides how bad it can get, so I also measured the largest fall from an earlier
high. In the simulator, a run is one hour. On real days it is a full day, shown with orders
last in the queue. All figures are in USDT before fees, for the settings of the table above.

| | Simulator, average hour | Simulator, 1 hour in 20 | Real, average day | Real, 1 day in 20 |
| --- | ---: | ---: | ---: | ---: |
| Fixed spread | 12.4 | 24.8 | 71.0 | 172.0 |
| Avellaneda-Stoikov | 0.4 | 1.1 | 9.4 | 43.4 |
| Avellaneda-Stoikov with margin | 0.6 | 1.1 | 10.4 | 39.6 |
| Order flow | 0.5 | 1.1 | 8.1 | 31.8 |

**Risk aversion is the lever.** Here the margin stays at 8 ticks and only the risk aversion of
Avellaneda-Stoikov changes, on the 56 real days, last in the queue:

| Risk aversion | Profit per hour | Average daily drawdown | Average inventory in QNT | Fills per hour |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | -0.32 ± 0.31 | 29.6 | 2.5 | 25 |
| 0.003 | -0.21 ± 0.18 | 16.0 | 1.2 | 25 |
| 0.01 | -0.23 ± 0.13 | 10.6 | 0.6 | 23 |
| 0.03 | -0.20 ± 0.11 | 7.8 | 0.3 | 17 |
| 0.1 | -0.05 ± 0.04 | 3.2 | 0.1 | 5 |

Up to 0.01, the drawdown falls by almost two thirds with nearly the same number of fills. The
strategy sheds inventory faster, and the average profit does not clearly change. Beyond that
it also trades less. Inventory control limits the damage, but it does not create an edge.

## Where the simulator fails

**The profits come from where the simulator is least reliable.** With no inventory, the
tuned order flow strategy quotes about 18 ticks from the mid, and it earns about 4 ticks
per lot before fees. At 12 ticks the simulator already overstates what a fill is worth by
about 7. That is more than the whole profit, and the replay confirms it.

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

**It was fitted to three volatile days.** Volatility on the real tuning days in February was
about half the simulator's.

**There is only one market and two months.** Binance stopped publishing best quotes for
futures in March 2024, so newer days need another source.

**Large orders are priced badly too.** The [execution study](execution.md) finds that the
simulated book is far too thin, and that prices recover too fully after a large order.

## What I would do next

1. Let trades move the fair value itself, and make the simulated book deeper. Both this note
   and the execution study point there.
2. Give the strategies prices from a larger market, such as Bitcoin, which other market
   makers can see.
3. Let volatility change over time, and let the strategy adapt its width to it.

## Reproduce it

```sh
pip install '.[research]'
python research/calibrate.py
python research/evaluate.py tune
python research/evaluate.py compare
python research/evaluate.py ablate
python research/evaluate.py risk
python research/evaluate.py stress
python research/replay_days.py transfer
python research/replay_days.py tune
for step in fit predict tune compare days; do python research/filter.py $step; done
python research/execution.py
python research/figures.py
```

This takes about four hours on 4 cores. The numbers are in `research/results`.

## Sources

- M. Avellaneda and S. Stoikov, "High-frequency trading in a limit order book",
  Quantitative Finance 8(3), 2008.
- [Binance public data](https://github.com/binance/binance-public-data)
- [Binance futures fees](https://www.binance.com/support/faq/360033544231)

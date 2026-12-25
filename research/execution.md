# What does it cost to trade a large order quickly or slowly?

**The simulator says patience makes a large order almost free. Real order flow does not
support that.** For an order of 200 QNT (about 28,000 USDT), the simulated cost falls from
2.8 to 0.7 basis points as the order is spread from 30 seconds to an hour. An estimate from
real order flow stays above 9 at every speed. The two agree on one thing: past the first
few minutes, waiting saves less than a fifth of a basis point, while the risk that the
market moves away keeps growing.

![Cost of a 200 QNT order by time taken](figures/execution.png)

## What I measured

A trader buys a fixed quantity with one market order a second, in equal parts, over 10
seconds to an hour. The market is the one from the [main note](README.md): QNTUSDT futures
in March 2024. 200 QNT is about 3% of an average hour's volume. Costs are averages per unit
bought, against the mid at the start, before fees. One tick is 0.01 USDT, or 0.72 basis
points.

**In the simulator**, each run is paired with a run of the same market without the order.
The difference is what the order itself did, which removes the noise of the market's own
moves. Each figure averages 48 pairs.

**On real data** nobody can rerun the day without an order, and public trades do not say
who sent them. So I estimated the cost in two parts, from five days of trades:

- What single market orders of the same size as each part paid.
- How far the price moves per lot of net buying, by least squares over one-minute windows.
  Each part of the order pays for the move that the parts before it caused.

As an outside check, I used the square-root law. It says an order moves the price in
proportion to the daily volatility and to the square root of its share of the day's volume.
Donier and Bonart (2015) measured it on about a million Bitcoin orders whose traders were
known, and Sato and Kanazawa (2024) on the whole Tokyo Stock Exchange.

## Results for 200 QNT

Basis points. Risk is the standard deviation of the cost from the market's own moves, on
the real days.

| Time taken | Simulator | Real order flow | Range over five days | Risk |
| --- | ---: | ---: | ---: | ---: |
| At once | Only 10% filled | 12.9 | | 0 |
| 10 seconds | Only 72% filled | 10.4 | 9.5 to 13.0 | 2.9 |
| 30 seconds | 2.8 | 9.8 | 8.8 to 12.6 | 5.5 |
| 1 minute | 1.6 | 9.6 | 8.6 to 12.4 | 7.9 |
| 5 minutes | 0.9 | 9.4 | 8.3 to 12.3 | 18.5 |
| 15 minutes | 0.7 | 9.3 | 8.3 to 12.2 | 31.2 |
| 1 hour | 0.7 | 9.3 | 8.3 to 12.2 | 64.6 |

The square-root law gives 11.2 at any speed.

**Waiting is a poor trade here.** Going from one minute to one hour saves 0.9 basis points
in the simulator and 0.3 on the real estimate. It multiplies the risk by eight.

**Size matters more than speed.** Over five minutes, 50 QNT costs 2.9 basis points on the
real estimate and 200 QNT costs 9.4. In the simulator they cost 0.7 and 0.9.

## Why the simulator is wrong in both directions

**Fast orders are too hard.** Its book holds about 20 QNT a side. The real one had about
2,000 within 1% of the price. Of the 336 real orders between 100 and 300 QNT, the average
one paid 13 ticks.

**Slow orders are too cheap.** The other market makers know the fair value and return to it.
One second after the last part of the order, less than a tenth of a tick of its effect is
left when it took five minutes. A slow buyer therefore pays little more than half the spread
each time.

Real prices do not come back like that. Each lot (0.1 QNT) of net buying goes with a rise of 0.011 to
0.013 ticks, whether I measure over one second or fifteen minutes. If the effect faded, the
longer windows would show less.

## What this cannot show

- **The real estimate is a correlation, and probably too high.** Some traders buy because
  the price is about to rise. I tested the method inside the simulator, where the true
  answer is known: it gives 49 basis points for the one-hour order, and the truth is 0.7. In
  the simulator all lasting moves come from information, which is the worst case for the
  method. It does not prove the real figure is that far off, but only a fund's own orders
  could settle it.
- **The square-root law is borrowed.** Its size comes from another market, a decade earlier.
  That it lands close to my estimate is reassuring, not proof.
- **The estimate is a straight line, and real moves are not.** They grow more slowly than the
  flow does. For 1,000 QNT the line gives 44 basis points and the square-root law 24, so I
  would not use the line for orders that large.
- **Only market orders.** Resting orders could earn part of the spread, but may not fill. I
  left them out because the simulator is too generous to resting orders.
- **One market, five days.** The cost per lot differs by half between the cheapest and the
  dearest day.

## What I would change in the simulator

Let the fair value itself move with net order flow, by an amount fitted to real data, and
make the book deeper away from the price. Until then, it should not be used to decide how
fast to trade.

## Reproduce it

```sh
pip install '.[research]'
python research/execution.py
```

This takes about a minute on 4 cores, plus the download. The numbers are in
`research/results/execution.json`.

## Sources

- J. Donier and J. Bonart, ["A million metaorder analysis of market impact on the
  Bitcoin"](https://arxiv.org/abs/1412.4503), 2015.
- Y. Sato and K. Kanazawa, ["Strict universality of the square-root law in price impact
  across stocks"](https://arxiv.org/abs/2411.13965), 2024.
- [Binance public data](https://github.com/binance/binance-public-data)

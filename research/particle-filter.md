# Does a particle filter find the fair value?

**In the simulator, yes. On real data, no.** Simulated prices depend on a hidden fair
value, and the filter recovers part of it: it explains 1.0% of 5-second price moves,
against 0.6% for my order flow forecast. Quoting around it adds 0.04 to 0.07 USDT an hour,
barely more than the noise. On 56 real days it predicts worse than assuming no move, and
it does not change the losses of the strategy.

## How it works

The filter sees only the public book and trades. It assumes that:

- The fair value moves at random, with occasional jumps.
- Noise traders arrive at a constant rate, whatever the fair value.
- Informed traders look at the book now and then. They buy when the fair value is at least
  a tick above the ask, and sell when it is at least a tick below the bid. How often they
  look changes slowly, and is hidden too.
- A best price that changes is a noisy reading of the fair value. One that does not is no
  news.

Each of 16 particles is a guess of how often informed traders look, and carries the whole
distribution of the fair value on a grid of half ticks. This is a Rao-Blackwellised
particle filter. My first version guessed the fair value at random as well, but jumps are
rare, so it took more than 2,000 particles to come close to the same answer.

The parameters are those that best predict the mid over the next 0.5, 1 and 5 seconds.
Maximum likelihood, the usual choice, trusted the quotes too much and gave a fair value
that was a worse guess than the mid. The informed traders' one-tick edge is an assumption.
I chose it with a few simulated hours in view, because without it the filter reported a
rate far below the usual one in a usual market.

The strategy is Avellaneda-Stoikov with margin, centred on the estimate instead of the mid.

## Against the hidden value

40 simulated hours that nothing was fitted to:

| | Mid | Order flow forecast | Filter |
| --- | ---: | ---: | ---: |
| Typical distance to the fair value, in ticks (root mean square) | 1.68 | 1.61 | 1.56 |
| Correlation with the fair value minus the mid | | 0.28 | 0.37 |
| Share of 5-second moves explained | 0 | 0.57% | 1.01% |

The filter explains 0.44 points more, with a 95% interval of 0.36 to 0.52.

**It is less good at telling who is informed.** It ranks an informed trade above a noise
trade 74% of the time, where guessing gives 50%. But it puts the share of informed trades at
61%, and the true share is 85%.

## Profit in the simulator

400 hours, the same settings on every row, with a risk aversion of 0.03 unless stated. USDT
per hour before fees, with 95% confidence intervals:

| Margin | Around the mid | Filter adds | Order flow forecast adds | Filter minus forecast |
| ---: | ---: | ---: | ---: | ---: |
| 0 (risk aversion 0.01) | -5.19 | 0.77 ± 0.07 | 0.64 ± 0.07 | 0.14 ± 0.07 |
| 4 | 0.12 | 0.07 ± 0.05 | 0.02 ± 0.05 | 0.05 ± 0.06 |
| 6 | 0.38 | 0.07 ± 0.05 | 0.02 ± 0.05 | 0.05 ± 0.05 |
| 8 | 0.45 | 0.04 ± 0.05 | 0.01 ± 0.04 | 0.03 ± 0.05 |

At the settings that make money, the gain over the mid is just above the noise at two of
three, and the gain over the forecast is within it. Tuned on 40 separate hours, the filter
strategy picks a margin of 6 and makes 0.45 ± 0.05. The order flow strategy picks 8 and
makes 0.46 ± 0.06.

**Widening the quotes when flow looks informed did not help.** Scaling the margin with the
estimated informed rate cut profit by 0.09 at a margin of 4 and by 0.02 at 8. Quotes were
filled more often, so the margin shrank more than it should have.

## On real days

The 56 days of February and March 2024 that the simulator was not fitted to. Settings and
filter come from the simulator. Risk aversion is 0.03. In a strict replay, an order fills
only when the market goes through its price; in the other, as soon as it trades there.

| Margin | Fills | Around the mid | Filter adds | Filter minus forecast |
| ---: | --- | ---: | ---: | ---: |
| 4 | strict | -0.53 ± 0.24 | 0.02 ± 0.03 | 0.02 ± 0.03 |
| 6 | strict | -0.34 ± 0.16 | 0.02 ± 0.03 | 0.03 ± 0.03 |
| 8 | strict | -0.20 ± 0.11 | -0.01 ± 0.03 | 0.01 ± 0.03 |
| 4 | at the price | -0.43 ± 0.21 | -0.01 ± 0.03 | 0.03 ± 0.03 |
| 6 | at the price | -0.25 ± 0.15 | -0.02 ± 0.03 | 0.01 ± 0.03 |
| 8 | at the price | -0.15 ± 0.11 | -0.00 ± 0.04 | 0.01 ± 0.05 |

Every version loses money. One of the six differences from the forecast is larger than its
interval, which is weak evidence among six.

The prediction fails outright. This is the share of 5-second moves explained, where a
negative number is worse than predicting no move:

| Learned from | Tested on | Filter | Order flow forecast |
| --- | --- | ---: | ---: |
| The simulator | 56 real days | -3.43% | 0.40% |
| Ten days in February | 27 days in March | -1.23% | 0.68% |

Fitting the filter to real days does not rescue it: it lost to the forecast on all 27 days.

## Why it fails

The filter knows the rules of the simulator, and real markets do not follow them. I did not
find a single cause. What I can say:

- **When it strays far from the mid on real days, it is usually wrong.** The filter reads
  each change of a best price as news about the fair value, and real quotes probably change
  for many other reasons.
- **It ignores the sizes at the best prices.** The forecast uses them, and they help on real
  days. The forecast's other inputs beat the filter too, so this is only part of it.
- **Rare jumps are hard to measure, but are not the cause.** The largest event of a day
  dominates the estimate of how often prices jump, so it changes about a hundredfold between
  days. Setting a plausible rate by hand hardly changed the predictions.

The simple forecast makes fewer assumptions, so there is less to be wrong.

## Reproduce it

```sh
pip install '.[research]'
python research/evaluate.py tune
for step in fit predict tune compare days; do python research/filter.py $step; done
```

`filter.py` takes about two hours on 4 cores, plus the download. The numbers are in
`research/results/filter_*.json`.

## Sources

- N. Gordon, D. Salmond and A. Smith, "Novel approach to nonlinear/non-Gaussian Bayesian
  state estimation", IEE Proceedings F 140(2), 1993.
- A. Doucet, N. de Freitas, K. Murphy and S. Russell, "Rao-Blackwellised particle filtering
  for dynamic Bayesian networks", UAI 2000.
- [Binance public data](https://github.com/binance/binance-public-data)

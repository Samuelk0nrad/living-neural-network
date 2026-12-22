# Replaying the previous decision test

We ran the original Round 8 drivers again on starts 110000–110095.
The old drivers’ full visits, all shared measurements and all ten
choice and prediction statistics matched the [published records](../round-8/fresh-decisions.md)
exactly. Each new network observes the old driver trained with a
seed 100 lower. This check reuses the same twelve new model fits.

The two changes below have different references. The first compares
with the original Round 8 driver. The second keeps the training seed fixed
and changes only the training recipe. Lower cost is better. The interval
uses 20,000 paired resamples of twelve training seeds.

| Observer | Cost | Change vs Round 8 | Change vs new Original [95% interval] | Wins vs new Original | True endpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round 8 driver | 0.024961 | — | — | — | 0.018175 |
| Original | 0.024436 | -0.000525 | — | — | 0.017847 |
| Ridge | 0.024346 | -0.000614 | -0.000089 [-0.000537, +0.000393] | 5/12 | 0.018224 |
| Window | 0.026549 | +0.001588 | +0.002113 [+0.001176, +0.003075] | 1/12 | 0.020284 |
| Ridge + window | 0.027615 | +0.002654 | +0.003180 [+0.001801, +0.004850] | 0/12 | 0.022227 |
| Slope | 0.034496 | +0.009536 | +0.010061 [+0.007912, +0.012671] | 0/12 | 0.031253 |
| Ridge + slope | 0.035353 | +0.010392 | +0.010917 [+0.008741, +0.013832] | 0/12 | 0.032349 |
| Window + slope | 0.037439 | +0.012478 | +0.013003 [+0.010627, +0.015804] | 0/12 | 0.034703 |
| Matched | 0.038521 | +0.013561 | +0.014086 [+0.011796, +0.016526] | 0/12 | 0.035417 |
| Local | 0.025822 | +0.000861 | +0.001387 [+0.000104, +0.002662] | 3/12 | 0.020234 |
| Cross | 0.024535 | -0.000426 | +0.000099 [-0.000805, +0.001126] | 8/12 | 0.018455 |
| Matched + local | 0.030796 | +0.005835 | +0.006361 [+0.005463, +0.007300] | 0/12 | 0.026639 |
| Matched + cross | 0.037439 | +0.012478 | +0.013003 [+0.010274, +0.015998] | 0/12 | 0.034954 |

[Recorded observations](data/bridge.json) · [New starts](decisions.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

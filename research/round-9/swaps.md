# What changed inside the frozen model?

These diagnostics reuse the 10,752 choices in the [calibration study](calibration.md).
We exchanged whole functions between models from the same training
seed. Each source supplies its own features and motion gain. The
temporary regression and both calibration steps run again on the
same real history. No hybrid was trained or used to drive a visit.

The three intact combinations reproduce all saved decision statistics.
The last column holds the scoring calculation fixed and supplies
the measured future readings. Changing only the motion forecast
leaves that column identical. Lower missed reward is better.

## Original to Matched

| Motion | Prior | Correction features | Cost | Measured endpoints |
| --- | ---: | ---: | ---: | ---: |
| Original | Original | Original | 0.023917 | 0.017205 |
| Original | Original | Matched | 0.026577 | 0.020014 |
| Original | Matched | Original | 0.032816 | 0.029480 |
| Original | Matched | Matched | 0.036906 | 0.034872 |
| Matched | Original | Original | 0.024162 | 0.017205 |
| Matched | Original | Matched | 0.026940 | 0.020014 |
| Matched | Matched | Original | 0.032855 | 0.029480 |
| Matched | Matched | Matched | 0.036984 | 0.034872 |

The change from swapping one function may depend on the others.
Average its contribution over all six orders of replacement.
Positive means more missed reward. The intervals resample all
twelve paired seeds 20,000 times. They are descriptive.

| Replacement | Mean change [95% interval] | Lower cost | Higher cost |
| --- | ---: | ---: | ---: |
| Motion | +0.000174 [+0.000034, +0.000310] | 4 | 8 |
| Prior | +0.009485 [+0.008018, +0.010938] | 0 | 12 |
| Correction features | +0.003408 [+0.002584, +0.004215] | 0 | 12 |
| Total | +0.013067 [+0.010956, +0.015203] | 0 | 12 |

## Matched to Stop both

| Motion | Prior | Correction features | Cost | Measured endpoints |
| --- | ---: | ---: | ---: | ---: |
| Matched | Matched | Matched | 0.036984 | 0.034872 |
| Matched | Matched | Stop both | 0.036731 | 0.033599 |
| Matched | Stop both | Matched | 0.025719 | 0.020073 |
| Matched | Stop both | Stop both | 0.025370 | 0.019472 |
| Stop both | Matched | Matched | 0.036900 | 0.034872 |
| Stop both | Matched | Stop both | 0.036471 | 0.033599 |
| Stop both | Stop both | Matched | 0.025634 | 0.020073 |
| Stop both | Stop both | Stop both | 0.025447 | 0.019472 |

The change from swapping one function may depend on the others.
Average its contribution over all six orders of replacement.
Positive means more missed reward. The intervals resample all
twelve paired seeds 20,000 times. They are descriptive.

| Replacement | Mean change [95% interval] | Lower cost | Higher cost |
| --- | ---: | ---: | ---: |
| Motion | -0.000060 [-0.000203, +0.000092] | 8 | 4 |
| Prior | -0.011201 [-0.012589, -0.009768] | 12 | 0 |
| Correction features | -0.000276 [-0.000995, +0.000404] | 7 | 5 |
| Total | -0.011536 [-0.013578, -0.009457] | 12 | 0 |

## How would the initial prediction do on its own?

These choices used the same two-step movement forecasts without
a fitted correction. They never affected the subsequent history.
Selecting a command uniformly at random would miss
0.038166 on average.

| Model | Cost | Prior alone | Prior alone at measured endpoints |
| --- | ---: | ---: | ---: |
| Original | 0.023917 | 0.022372 | 0.016902 |
| Matched | 0.036984 | 0.046158 | 0.048005 |
| Stop both | 0.025447 | 0.022545 | 0.017612 |

Each attribution includes interactions with the calibration rule.
The functions share some weights in an intact network. This test
cannot determine which individual weight or update caused a change.

[Diagnostic design](swap-protocol.md) · [Frozen choices](data/swaps.json) · [Calibration states](saturation.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

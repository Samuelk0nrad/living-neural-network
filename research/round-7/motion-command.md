# Does better prediction translate to better control?

**Longer motion history improved short-term choices in every fit and
reduced closed-loop reward in every fit.** After a motor command had been
held steady, moving from eight to 32 observations cut the average reward
lost to a poor choice by 30.5% for attention and 25.8% for signed weighting.
Keep the [motion study's selection decision](motion.md).

## Does a longer history carry over to control?

On identical training visits of 128 commands, compare reading 32 past
movements with reading eight. The reward estimator still uses eight
outcomes. **Less regret** is better in this audit. **More reward** is
better in the separate [closed-loop visits](motion.md) across seven bodies.
Parentheses count improvements out of six paired training seeds.

| Longer history | Regret, independent | Regret, held | Control, 0 ms | Control, 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Attention | -0.002789 (6/6) | -0.004854 (6/6) | -0.06579 (0/6) | -0.12523 (0/6) |
| Signed | -0.002792 (6/6) | -0.004156 (6/6) | -0.07549 (0/6) | -0.13942 (0/6) |

The reduction in mean regret held in **32/32 conditions** for attention
and **32/32** for signed weighting. Those conditions combine two
history patterns, motor delays, elapsed times, target sources and ways
to display the target. Each condition averages the same six fits.

## What did each model predict?

The small signed model changed regret relative to the original by
-12.2% after independent commands and +1.4% after repeated commands.
Each entry below gives **independent / held** history. Independent commands
change every 80 ms. Held histories repeat each draw for 320 ms. This
changes the states visited. Each proposed command is tried for 160 ms
in both cases. The previous request may continue for the first 40 ms.
The [same 6,144 simulated states](command-audit-protocol.md) and menus
were reused across all predictors. Every score for the original matched
[Fixed 8](command-audit.md) in all 192 cells.

Motion and reward gap errors compare predicted effects with measured
effects relative to zero drive. We pool squared errors within each fit,
take the square root, then average the six fits. Rank accuracy covers all pairs.
Regret is the reward lost against the best command in the same menu.
Lower error and regret are better.

| Model | Motion RMSE | Gap RMSE | Ranks correct | Regret |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.04436 / 0.05494 | 0.02648 / 0.02622 | 75.63% / 72.35% | 0.01443 / 0.01686 |
| Attention | 0.04205 / 0.05392 | 0.02630 / 0.02596 | 77.49% / 72.68% | 0.01300 / 0.01653 |
| Signed | 0.04076 / 0.05440 | 0.02612 / 0.02682 | 78.67% / 72.28% | 0.01266 / 0.01709 |
| Wide | 0.04380 / 0.05458 | 0.02651 / 0.02630 | 75.59% / 71.80% | 0.01448 / 0.01719 |
| Wide attention | 0.04142 / 0.05416 | 0.02630 / 0.02620 | 77.83% / 72.31% | 0.01321 / 0.01683 |
| Wide signed | 0.04062 / 0.05459 | 0.02622 / 0.02678 | 78.78% / 71.57% | 0.01244 / 0.01774 |
| Long visits, original | 0.04412 / 0.05457 | 0.02628 / 0.02615 | 75.81% / 72.53% | 0.01432 / 0.01689 |
| Long visits, attention 8 | 0.04181 / 0.05379 | 0.02602 / 0.02597 | 78.11% / 72.95% | 0.01269 / 0.01593 |
| Long visits, attention 32 | 0.03040 / 0.04640 | 0.02383 / 0.02532 | 81.86% / 78.59% | 0.00990 / 0.01107 |
| Long visits, signed 8 | 0.04058 / 0.05375 | 0.02583 / 0.02661 | 78.81% / 72.98% | 0.01244 / 0.01612 |
| Long visits, signed 32 | 0.02994 / 0.04602 | 0.02381 / 0.02540 | 82.45% / 77.72% | 0.00965 / 0.01196 |

## What helped with held commands?

Each row subtracts the second model from the first on held histories.
Negative means less error or regret. Parentheses count fits with a
reduction. Long visits contain 128 training commands instead of 32,
which reduces the number of simulated worlds at the same training budget.

| Model | Compared with | Motion RMSE | Regret | Regret, 0 ms | Regret, 40 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Attention | Original | -0.001023 (6/6) | -0.000332 (5/6) | -0.000422 (5/6) | -0.000241 (4/6) |
| Signed | Original | -0.000542 (5/6) | +0.000229 (2/6) | +0.000424 (2/6) | +0.000033 (2/6) |
| Signed | Attention | +0.000481 (2/6) | +0.000560 (2/6) | +0.000846 (3/6) | +0.000274 (1/6) |
| Wide | Original | -0.000359 (4/6) | +0.000334 (2/6) | +0.000295 (2/6) | +0.000373 (2/6) |
| Wide attention | Wide | -0.000419 (4/6) | -0.000361 (5/6) | -0.000319 (5/6) | -0.000404 (4/6) |
| Wide signed | Wide | +0.000008 (3/6) | +0.000550 (2/6) | +0.000947 (2/6) | +0.000152 (2/6) |
| Wide signed | Wide attention | +0.000427 (1/6) | +0.000911 (1/6) | +0.001266 (1/6) | +0.000557 (2/6) |
| Wide attention | Attention | +0.000245 (2/6) | +0.000304 (1/6) | +0.000399 (1/6) | +0.000210 (1/6) |
| Wide signed | Signed | +0.000191 (2/6) | +0.000655 (0/6) | +0.000818 (1/6) | +0.000492 (1/6) |
| Long visits, original | Original | -0.000368 (5/6) | +0.000027 (3/6) | -0.000130 (4/6) | +0.000184 (2/6) |
| Long visits, attention 8 | Attention | -0.000129 (4/6) | -0.000599 (5/6) | -0.000643 (4/6) | -0.000556 (5/6) |
| Long visits, signed 8 | Signed | -0.000651 (6/6) | -0.000970 (4/6) | -0.001501 (4/6) | -0.000439 (5/6) |
| Long visits, attention 32 | Long visits, attention 8 | -0.007387 (6/6) | -0.004854 (6/6) | -0.006422 (6/6) | -0.003286 (6/6) |
| Long visits, signed 32 | Long visits, signed 8 | -0.007730 (6/6) | -0.004156 (6/6) | -0.005477 (6/6) | -0.002835 (6/6) |
| Long visits, attention 32 | Long visits, original | -0.008172 (6/6) | -0.005812 (6/6) | -0.007358 (6/6) | -0.004267 (6/6) |
| Long visits, signed 32 | Long visits, original | -0.008555 (6/6) | -0.004924 (6/6) | -0.006424 (6/6) | -0.003424 (6/6) |
| Long visits, signed 32 | Long visits, attention 32 | -0.000383 (5/6) | +0.000888 (2/6) | +0.000934 (2/6) | +0.000843 (0/6) |

## What happens with both held commands and a 40 ms motor delay?

Predicting no reward difference gives a gap error of **0.017685**.
0 of 11 models beat that mean. Correct ordering can still be useful
when the estimated size of an effect is wrong. The first pair of choice
columns compares each command with zero. The final two give full-menu
regret with the goal hidden or subtracted from the position readings.
Both use the same physical outcomes.

| Model | Gap RMSE | Correct vs zero | Cost vs zero | Hidden regret | Centered regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.019119 | 71.55% | 0.002304 | 0.013115 | 0.010033 |
| Attention | 0.018849 | 71.99% | 0.002304 | 0.012947 | 0.009718 |
| Signed | 0.020218 | 71.56% | 0.002356 | 0.013200 | 0.010014 |
| Wide | 0.019410 | 70.83% | 0.002398 | 0.013603 | 0.010290 |
| Wide attention | 0.019144 | 71.46% | 0.002378 | 0.012917 | 0.010168 |
| Wide signed | 0.019646 | 70.73% | 0.002461 | 0.013704 | 0.010494 |
| Long visits, original | 0.019714 | 71.58% | 0.002384 | 0.013431 | 0.010085 |
| Long visits, attention 8 | 0.019217 | 72.47% | 0.002269 | 0.012628 | 0.008926 |
| Long visits, attention 32 | 0.019534 | 78.17% | 0.001552 | 0.009759 | 0.005223 |
| Long visits, signed 8 | 0.019972 | 72.26% | 0.002325 | 0.012848 | 0.009488 |
| Long visits, signed 32 | 0.019029 | 76.95% | 0.001715 | 0.010522 | 0.006144 |

The [original audit](command-audit.md) exposed this condition before
this extension. These are exploratory reuses of training families and
development fits. Each fit gets one simulation seed. The two command
histories and four goal views are paired observations. This evaluation
does not test recovery, crashes, or sustained control after replanning.

**Next test.** Repeat the menu audit on states visited by both controllers
on the seven test bodies. At each state, give the two models the same
history and score every command from a private copy. First check whether
the 160 ms advantage survives. Then compare a single 80 ms command followed
by the same continuation policy for both models. This separates mistakes
on the states actually visited from the cost of a short planning horizon.

## Reproduce

The [scores](./data/motion-command.json) follow the same `cells` and
`metrics` order as the [command audit](./data/command-audit.json).
The [validator](../../lab/continual/attention/motion_command_results.py)
checks all 66 identities against the [training records](./data/motion.json),
all shared physical controls and the original scores. Verify from saved data.

```sh
.venv/bin/python -m lab.continual.attention.motion_command_results --check
.venv/bin/python -m unittest lab.tests.test_attention_motion_command
```

To repeat the [evaluation](../../lab/continual/attention/motion_command.py)
from the frozen files in `lab/.cache/r7/motion`, run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.motion_command --jobs 7 --output research/round-7/data/motion-command.json
.venv/bin/python -m lab.continual.attention.motion_command_results
```

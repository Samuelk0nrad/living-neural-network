# Does varying the reward scale teach better use of feedback?

**Keep the original labels.** All three changes reduced average
control with a 40 ms motor delay and reduced the moving target score.
None met the [selection rule](experience-protocol.md) for a fresh test.
The best change with ordinary timing was +0.00559 for the strong
curve, which beat the reference on five fits. With delay it won on
one fit. The combined gain of +0.00155 became −0.00423 when we left
out the rover. The cart fell 14 more times under ordinary timing.

All three maps increased the average benefit of correct ring feedback.
That difference can also grow when the model gets worse under the
wrong feedback. For the contrast map the benefit increased by 0.0373.
Only 0.0040 came from doing better with the correct ring reward.
The remaining 0.0333 came from scoring worse on the ring while
receiving center feedback. Both the mild and strong curves reduced
the actual ring score. These results give little support for better
feedback transfer.

## What we changed

The [earlier reward study](../round-5/reward-space.md) introduced
random functions of sensor readings. Those functions could change the
preferred physical state. Here training uses the same states, goals,
actions and sensor readings as the [80 ms reference](control.md).
We change only the numerical spacing of the rewards used in pretraining.

Each episode gets one sign `s`, either +1 or −1. A separate random
stream assigns 64 episodes of each sign within every combination of
physics family, wire layout and motor delay. The assignments are
identical across settings. For each original reward `r` we use the
same map on the original trajectory and all four outcomes at each fork.

| Setting | Reward during pretraining |
| --- | --- |
| base | `r` |
| mild | `r + 0.225 s (1 − r²)` |
| strong | `r + 0.45 s (1 − r²)` |
| contrast | `r + 0.45 s r (1 − r²)` |

All maps fix both endpoints of the range [−1, 1]. Their slopes are at
least 0.1 throughout, so they preserve the order of individual rewards.
The contrast map also preserves zero. Averaging the two signs at any
given input gives the original reward. Each trajectory receives only
one sign, so empirical average rewards can still shift.

An increasing map can change the ranking of **two-step averages**.
For example, the pair `1, −0.8` beats `0, 0` on average. Applying the
strong map with positive sign changes their means to 0.181 and 0.45.
In a follow-up check of all 196,608 training forks, the preferred
branch reversed in 27 cases for mild, 96 for strong and 154 for
contrast. Each is under 0.1%. This counts only strict reversals,
once per fork before repeating examples. Even when the preferred
branch stays the same, its advantage can grow or shrink.

## Matched evaluation

The [protocol](experience-protocol.md) was fixed at `447f498` before
scoring. We use 4,096 generated episodes per fit, eight passes, 8,192
Adam updates and the same 4,058 trainable weights. Each fit sees four
physics families and four wire layouts, with half the episodes delayed
by 40 ms. The two-step loss, minibatch order and initial weights stay
fixed. Evaluation keeps the original untransformed feedback, eight
recent rewards, a ridge of 0.001 and the same 5,000 proposed commands
per 20-second visit. The network receives no sign or setting label.

The [saved runs](./data/reward-shape.json) cover selection fits 340–345
and starts 44000–44023. Each fit gets four starts per body. The primary
averages weight seven bodies equally. Changes subtract the base setting.
Wins count positive paired changes out of six fits. Failures count
planar drone crashes, cart falls and quadcopter crashes in that order.
The separate goal checks score the final ten seconds under ordinary
timing. Benefits subtract the score on the same goal with feedback for
the center instead. These starts have been reused for selection.

| Setting | Ordinary | Δ | Wins | 40 ms | Δ | Wins | Failures | Delayed failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| base | +0.05141 | — | — | -0.09107 | — | — | 294 / 235 / 240 | 291 / 261 / 251 |
| mild | +0.04535 | -0.00605 | 3/6 | -0.11484 | -0.02377 | 2/6 | 296 / 256 / 241 | 294 / 274 / 247 |
| strong | +0.05700 | +0.00559 | 5/6 | -0.09356 | -0.00249 | 1/6 | 294 / 249 / 243 | 297 / 258 / 247 |
| contrast | +0.05689 | +0.00548 | 4/6 | -0.10776 | -0.01670 | 2/6 | 296 / 239 / 237 | 290 / 270 / 250 |

| Setting | Center | Ring | Ring benefit | Wins | Reversal | Moving | Moving benefit | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | +0.81684 | +0.37000 | +0.69261 | — | +0.26288 | +0.41456 | +0.16332 | — |
| mild | +0.81034 | +0.36890 | +0.70913 | 3/6 | +0.26468 | +0.39026 | +0.13632 | 2/6 |
| strong | +0.82755 | +0.36598 | +0.70320 | 4/6 | +0.26890 | +0.36586 | +0.12537 | 1/6 |
| contrast | +0.83299 | +0.37399 | +0.72993 | 4/6 | +0.23158 | +0.39527 | +0.14611 | 3/6 |

## Reproduce

The [runner](../../lab/continual/reward_shape.py) checks the reference
weights and every observed reference score against the
[original trials](./data/control-selection.json). The
[tests](../../lab/tests/test_reward_shape.py) check the transformations,
branch and history alignment, reference fit and common scoring format.
Add `--report-only` to print the tables from saved data. The middle
command regenerates only the training labels to count reversals.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.reward_shape --jobs 8 --output research/round-6/data/reward-shape.json
.venv/bin/python -W error -c 'from lab.continual.reward_shape import audit_labels; print(audit_labels())'
.venv/bin/python -W error -m unittest lab.tests.test_reward_shape
```

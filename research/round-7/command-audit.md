# Can the model tell which command will help?

**Fixed 8 avoids 59.2% of the reward lost by random choice over 160 ms.**
Its main weakness here is predicting the size of a command's effect after
the motor has been held steady. Making goal error visible also helps every
estimator. Neither finding calls for a new controller.

The [protocol](command-audit-protocol.md) was locked at `3bb7973`.
Each frozen estimator saw the same 6,144 simulated states. Trying every
command on a copy gives the actual mean reward at 80 and 160 ms. Regret
is the difference between the best command and the one the model chose.
Lower is better. The four versions of each state share physical outcomes.

## Which estimator picked better commands?

| Estimator | Regret | Change from Fixed 8 [95% interval] | Lower fits | Best chosen | Ranks correct | Gap RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | 0.015642 | — | — | 46.47% | 73.99% | 0.026372 |
| Adaptive 8/16 | 0.015191 | -0.000451 [-0.000605, -0.000304] | 6/6 | 46.81% | 74.25% | 0.026100 |
| Fixed 18 | 0.015474 | -0.000168 [-0.000520, +0.000135] | 3/6 | 46.19% | 73.68% | 0.026594 |
| Learned recency | 0.015313 | -0.000328 [-0.000582, -0.000075] | 4/6 | 46.43% | 73.96% | 0.026148 |
| Feedforward 18 | 0.015084 | -0.000558 [-0.000826, -0.000255] | 5/6 | 46.18% | 73.92% | 0.025102 |
| Attention 18 | 0.015173 | -0.000469 [-0.000725, -0.000190] | 5/6 | 46.20% | 73.90% | 0.025143 |
| Attention 8 | 0.015208 | -0.000434 [-0.000787, -0.000038] | 4/6 | 46.09% | 73.89% | 0.025152 |
| Attention 18, fixed goals | 0.014646 | -0.000996 [-0.001165, -0.000837] | 6/6 | 46.82% | 74.40% | 0.025040 |

Attention 18 changed regret by **+0.000089 [-0.000022, +0.000188]** against the
equally sized Feedforward 18 and improved 2/6 fits. Attention trained
on fixed goals had the lowest regret on these fixed targets. In the
[closed-loop trials](memory.md) it earned less than Fixed 8 at both motor
timings. Short forecasts alone cannot establish long-term control.

Each mean averages six paired fits. Intervals use the 2.5th and 97.5th
percentiles of all 46,656 ways to resample the six complete pairs with
replacement. They are descriptive and unadjusted for multiple comparisons.

## What changed when commands persisted?

Holding each past command for 320 ms raised motion error from
0.04436 to 0.05494 in the aggregate, with increases in 6/6 fits.
All eight estimators share that motion predictor. Motion and reward
columns show root mean square error for effects relative to the zero
command, followed by the error from predicting no effect. We average
squared errors within each fit before taking its square root.

| Fixed 8 | Motion / null | Reward gap / null | Ranks correct | Regret | Random | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 0.04993 / 0.06044 | 0.02637 / 0.03007 | 73.99% | 0.01564 | 0.03835 | 0.03810 |
| After 32 commands | 0.04940 / 0.06026 | 0.02800 / 0.03194 | 74.22% | 0.01718 | 0.04256 | 0.04212 |
| After 128 commands | 0.05044 / 0.06061 | 0.02462 / 0.02806 | 73.76% | 0.01410 | 0.03415 | 0.03408 |
| Uniform, immediate | 0.05071 / 0.07123 | 0.03196 / 0.04065 | 80.04% | 0.01592 | 0.05572 | 0.05489 |
| Held, immediate | 0.06377 / 0.07060 | 0.03177 / 0.03495 | 72.91% | 0.02214 | 0.04667 | 0.04667 |
| Uniform, 40 ms | 0.03693 / 0.04796 | 0.01950 / 0.02066 | 71.21% | 0.01293 | 0.02794 | 0.02771 |
| Held, 40 ms | 0.04437 / 0.04746 | 0.01912 / 0.01769 | 71.80% | 0.01157 | 0.02308 | 0.02313 |

After held commands with 40 ms delay, Fixed 8's reward gap error exceeded
the no-effect error in 5/6 fits, even though it usually ranked pairs
correctly. Smaller true effects also reduced the cost of random choices.
The history pattern, delay and elapsed time each change the states visited.
The later snapshot cannot isolate a benefit from longer memory.

## How much does seeing the target help?

| Fixed 8 | Motion / null | Reward gap / null | Ranks correct | Regret | Random | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reached, original | 0.04993 / 0.06044 | 0.03332 / 0.03408 | 70.54% | 0.02397 | 0.04510 | 0.04460 |
| Reached, centered | 0.04993 / 0.06044 | 0.02741 / 0.03408 | 76.18% | 0.01511 | 0.04510 | 0.04460 |
| Independent, original | 0.04993 / 0.06044 | 0.02236 / 0.02542 | 73.97% | 0.01272 | 0.03160 | 0.03159 |
| Independent, centered | 0.04993 / 0.06044 | 0.02044 / 0.02542 | 75.28% | 0.01077 | 0.03160 | 0.03159 |

Subtracting the target from positional readings lowered Fixed 8 regret
from 0.01834 to 0.01294 on identical states, commands and rewards.
The direction held for every estimator in each fit. Reached targets came
from the first 31 completed commands. Independently sampled targets have
different reward gaps, so raw regret across target types mixes task
difficulty with how targets were sampled.

## Can the model distinguish acting from doing nothing?

Percentages measure correct ordering with half credit for ties. Cost is
the mean reward lost when choosing between just those two commands.
The final column counts zero choices on the complete 19 or 21 command menu.

| Estimator | Two nonzero | Cost | Against zero | Cost | Zero chosen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | 74.02% | 0.004569 | 73.78% | 0.003112 | 0.085% |
| Adaptive 8/16 | 74.26% | 0.004444 | 74.10% | 0.003025 | 0.057% |
| Fixed 18 | 73.69% | 0.004520 | 73.53% | 0.003070 | 0.065% |
| Learned recency | 73.98% | 0.004451 | 73.78% | 0.003031 | 0.053% |
| Feedforward 18 | 73.94% | 0.004380 | 73.66% | 0.002988 | 0.065% |
| Attention 18 | 73.92% | 0.004414 | 73.67% | 0.003004 | 0.073% |
| Attention 8 | 73.92% | 0.004402 | 73.67% | 0.002995 | 0.061% |
| Attention 18, fixed goals | 74.43% | 0.004231 | 74.19% | 0.002878 | 0.069% |

**Next test.** At fixed training cost, vary how long simulated commands
persist. Check motion and reward effects with hidden goals under both
motor timings, then test closed-loop control on fresh mechanisms. These
new draws use familiar simulators and the planner normally replans after
80 ms. No model was trained or selected here.

## Reproduce

The [full precision scores](./data/command-audit.json) store one row per
128 menus in `cells` order, with columns in `metrics` order. The
[report](../../lab/continual/attention/command_results.py) checks checkpoint
identities against the [original fits](./data/memory.json), the full
schedule, shared controls and aggregate scores. Verify without weights.

```sh
.venv/bin/python -m lab.continual.attention.command_results --check
.venv/bin/python -m unittest lab.tests.test_attention_command_audit lab.tests.test_attention_command_results
```

To repeat the [audit](../../lab/continual/attention/command_study.py),
use the [same cached checkpoints](memory.md) and run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.command_study --jobs 5 --output research/round-7/data/command-audit.json
.venv/bin/python -m lab.continual.attention.command_results
```

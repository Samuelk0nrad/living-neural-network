# How should the 80 ms controller learn to predict rewards?

**Keep the current training ridge of 0.01 and comparison weight of 60,
with a ridge of 0.001 during control.** Only a training ridge of 0.003
beat the current combined score. Its advantage disappeared when we
excluded the rover. The current setting also gave the highest score
on the moving target. These are exploratory findings on six reused
selection fits. The live model is unchanged.

## What changed when we varied the training loss

Matching the training ridge to the deployment value of 0.001 reduced
the mean reward across ordinary and delayed control in all six paired
fits. The decline averaged 0.0149. The reaching and telescoping arms
accounted for most of it. With each body omitted in turn, the mean
decline across the remaining six ranged from 0.0102 to 0.0177.

The intermediate ridge of 0.003 gained 0.0059 on average. The rover
improved by 0.0562 across the two delays and won on all six fits.
Omitting the rover turns the average gain into a loss of 0.0025.
The moving goal score fell by 0.0659. No failure count improved.

Increasing the ridge to 0.03 or 0.1 helped after a goal reversal.
Each setting beat the current controller on that task in five of six
fits. Both lost ground in ordinary and delayed control on average.
They added 27 and 15 cart falls respectively across the two conditions.

Removing the extra comparison loss exposed a tradeoff. It helped ring
and reversed goals in five fits apiece, by 0.0500 and 0.0436 on average.
The benefit of receiving feedback for the ring instead of the center
increased by 0.0957 and rose in all six fits.
Ordinary control fell by 0.0192, and delayed control fell by 0.0610.
The largest loss under delay was 0.2951 on the telescoping arm, with
losses in every fit. Even excluding it, delayed reward fell by 0.0219
on the other six bodies. Cart falls rose by 8 on ordinary visits and
15 on delayed visits. These checks by body follow up on the averages.

Reducing the comparison weight from 60 to 20 lowered the combined
score by 0.0296 and lost on all six fits. Ordinary cart falls rose
by 23 and delayed falls by 3. The moving goal score fell by 0.0592.
Raising the weight to 180 cost 0.0056 in combined reward. The
telescoping arm improved by 0.0483, while the reaching arm lost 0.0271.
Across both delays the heavier weight produced 23 more cart falls,
five fewer planar drone crashes and six fewer quadcopter crashes.

## What the settings mean

The [current controller](control-choice.md) learns a shared prediction of
motion and reward. At each decision it fits a temporary reward correction
to the gap between its predictions and the last eight observed rewards.
The [fit](../../lab/continual/context.py) uses a constant term and learned
features of the sensor readings. Training differentiates through this fit,
so changing the fit can change which features the network learns. A
smaller ridge lets a short history influence predictions more strongly.
It can also amplify training gradients along directions that history
barely constrains. These runs measure the resulting control performance
and leave the mechanism behind any change open.

We tested two parts of the [training objective](../../lab/continual/rank_training.py)
one at a time, keeping all 4,058 model parameters trainable.

- **Ridge** adds a positive value to the diagonal of the matrix in the
  temporary fit. A larger value shrinks the correction more strongly.
  We swept 0.001, 0.003, 0.01, 0.03 and 0.1 with the comparison weight
  fixed at 60. The current training value is 0.01. Every evaluation
  here uses 0.001. At decision time the existing
  [slope adjustment](context-learning.md) also shrinks the correction
  when the learned prediction already tracks recent reward changes.
  This adjustment is absent from training, so matching the ridge alone
  still leaves a difference between the two procedures.
- **Weight** controls the additional loss for predicting how much better a
  command is than holding zero. Each command is held for two steps from
  the same measured history. Let `d` be half the error in the predicted
  difference between the two branches' mean rewards. The added loss is
  `weight × mean(d²) / 2`. We tested 0, 20, 60 and 180 at ridge 0.01.
  Weight zero keeps both branches and their absolute motion and reward
  losses. Only the extra comparison term disappears.

The two sweeps share the 0.01 and 60 baseline. Interactions between
different ridge values and comparison weights remain untested.

## How we matched the runs

Each fit uses the existing [mixed-delay trainer](../../lab/continual/latency_training.py)
with 4,096 generated episodes of 32 commands. For each combination of
four physics families and four wire layouts, 128 episodes have ordinary
timing and 128 have 40 ms of motor delay. At every fourth command the
simulator compares keeping the sampled command with holding zero for
two steps. It uses copies of the world so the original trajectory can
continue. Eight passes with 32 branch points per update give 8,192 Adam
updates. Every setting for a given fit starts with identical weights.
We checked this and the order of every history, branch command and target
by hashing the initial arrays and all optimizer inputs as training ran.

The [evaluation](../../lab/continual/control_selection.py) reuses the
six selection fits 340–345 and starts 44000–44023. Each fit gets four
starts per body with ordinary timing and the same four with a 40 ms motor
delay. Model weights stay fixed. History resets between visits. Each
20-second visit has 250 decisions and 5,000 proposals. The two-step
planner sees the same menus at each decision across settings, with each
motor vector scaled by its largest absolute component. The model picks
its own commands, so its subsequent observations can differ.

## Reading the results

The [saved runs](./data/train-penalty.json) include every measured trial.
The main scores average over seven bodies, four starts and six fits.
The mean gives ordinary and delayed scores equal weight. Wins count fits
that beat the current setting. The three counts correspond to ordinary,
delayed and combined performance. Changes use unrounded scores.
The interval gives the 2.5th and 97.5th percentiles of the mean change
across all 46,656 ordered bootstrap resamples of the six paired fits.
These are descriptive intervals on reused selection data with multiple
comparisons. They provide no independent transfer test.

Failures count planar drone crashes, cart falls and quadcopter crashes in
that order, across 24 visits per body. The separate goal checks use
ordinary timing and score the last ten seconds of a 20-second visit.
Ring and moving benefits subtract the score on the same goal when the
model receives feedback for the center instead.

### Control

| Ridge | Weight | Ordinary | Wins | 40 ms | Wins | Mean | Δ mean | Wins | 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.001 | 60 | +0.0398 | 2/6 | -0.1094 | 1/6 | -0.0348 | -0.0149 | 0/6 | [-0.0191, -0.0109] |
| 0.003 | 60 | +0.0621 | 4/6 | -0.0899 | 2/6 | -0.0139 | +0.0059 | 4/6 | [-0.0116, +0.0237] |
| 0.01 | 60 | +0.0514 | — | -0.0911 | — | -0.0198 | — | — | — |
| 0.03 | 60 | +0.0452 | 2/6 | -0.1147 | 2/6 | -0.0347 | -0.0149 | 2/6 | [-0.0299, -0.0004] |
| 0.1 | 60 | +0.0420 | 1/6 | -0.1084 | 2/6 | -0.0332 | -0.0134 | 2/6 | [-0.0370, +0.0158] |
| 0.01 | 0 | +0.0322 | 3/6 | -0.1520 | 1/6 | -0.0599 | -0.0401 | 1/6 | [-0.0723, -0.0133] |
| 0.01 | 20 | +0.0268 | 2/6 | -0.1257 | 1/6 | -0.0494 | -0.0296 | 0/6 | [-0.0413, -0.0189] |
| 0.01 | 180 | +0.0447 | 3/6 | -0.0956 | 3/6 | -0.0255 | -0.0056 | 2/6 | [-0.0314, +0.0239] |

### Failures and goal changes

| Ridge | Weight | Failures | Delayed failures | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 60 | 289 / 233 / 240 | 295 / 261 / 251 | +0.8066 | +0.3153 | +0.6354 | +0.2643 | +0.3665 | +0.1255 |
| 0.003 | 60 | 294 / 238 / 241 | 293 / 269 / 253 | +0.8049 | +0.3433 | +0.6617 | +0.2568 | +0.3487 | +0.0885 |
| 0.01 | 60 | 294 / 235 / 240 | 291 / 261 / 251 | +0.8168 | +0.3700 | +0.6926 | +0.2629 | +0.4146 | +0.1633 |
| 0.03 | 60 | 297 / 249 / 242 | 299 / 274 / 246 | +0.8264 | +0.3808 | +0.7264 | +0.2940 | +0.3944 | +0.1339 |
| 0.1 | 60 | 301 / 245 / 238 | 297 / 266 / 254 | +0.8482 | +0.3947 | +0.7535 | +0.3046 | +0.4090 | +0.1577 |
| 0.01 | 0 | 297 / 243 / 241 | 294 / 276 / 245 | +0.8367 | +0.4200 | +0.7883 | +0.3065 | +0.3924 | +0.1713 |
| 0.01 | 20 | 293 / 258 / 243 | 291 / 264 / 252 | +0.8180 | +0.3805 | +0.6967 | +0.2915 | +0.3554 | +0.0979 |
| 0.01 | 180 | 290 / 252 / 240 | 290 / 267 / 245 | +0.8384 | +0.3627 | +0.7057 | +0.2325 | +0.3977 | +0.1374 |

### Mean reward by body

Each score gives equal weight to ordinary and delayed visits.

| Ridge | Weight | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 60 | +0.1104 | +0.1162 | -0.8235 | -0.0662 | +0.5686 | -0.5397 | +0.3908 |
| 0.003 | 60 | +0.1730 | +0.1307 | -0.8223 | -0.0923 | +0.5785 | -0.5287 | +0.4637 |
| 0.01 | 60 | +0.1538 | +0.1543 | -0.8254 | -0.0678 | +0.5682 | -0.5294 | +0.4075 |
| 0.03 | 60 | +0.1041 | +0.1739 | -0.8334 | -0.1283 | +0.5615 | -0.5210 | +0.4000 |
| 0.1 | 60 | +0.1128 | +0.1483 | -0.8263 | -0.1022 | +0.5749 | -0.5407 | +0.4007 |
| 0.01 | 0 | -0.0056 | +0.1249 | -0.8265 | -0.1110 | +0.5542 | -0.5157 | +0.3603 |
| 0.01 | 20 | +0.0584 | +0.1508 | -0.8265 | -0.1216 | +0.5718 | -0.5424 | +0.3634 |
| 0.01 | 180 | +0.2020 | +0.1271 | -0.8230 | -0.1210 | +0.5697 | -0.5214 | +0.3884 |

## Reproduce

The [runner](../../lab/continual/train_penalty.py) verifies the default
weights against the earlier mixed-delay checkpoints and every default
outcome against the [original controller records](./data/control-selection.json).
All six reference checkpoints matched byte for byte, including their
digests in the [training budget study](./data/current-budget.json).
Every recorded ordinary, delayed and goal outcome matched exactly.
On a clean checkout, missing reference checkpoints are regenerated
independently. Add `--report-only` to validate the saved data and print
the tables without training.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.train_penalty --jobs 6 --output research/round-6/data/train-penalty.json
.venv/bin/python -W error -m unittest lab.tests.test_train_penalty
```

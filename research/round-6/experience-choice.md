# Can we improve the two-step predictor by changing its training examples?

**No setting qualified for a fresh training comparison.** We tested 9 settings across three experiments.
The [rule](experience-protocol.md) was fixed at `447f498` before
scoring. We used the [same selection code](../../lab/continual/refinement_choice.py)
as in the [earlier comparison](refinements.md). Each reference
reproduced the previous 80 ms controller on every development trial.

These experiments change the simulated motion, the way a goal
is scored or what happens after the first command. All still use
4,058 weights and two predictions, with 8,192 updates per fit.
All have the same control and calibration rules at evaluation.
There is no new runtime information or physics in the learner.

## How to read the tables

The first two numbers are changes in mean reward with ordinary
and delayed motors. Fits counts improvements among six paired
training runs for those two conditions. Minimum drops one body
at a time, then shows the worst change across the remaining six
and both timings. Failure changes list planar crashes, cart falls
and quad crashes. Negative is fewer failures. Losses counts
ordinary scores lower on average and in at least five pairs.

Each setting has 168 visits per timing across the same seven
bodies, with four starts per fit. These starts and six training
seeds have been used for many comparisons. A new experiment
needs independent starts and weights to establish whether a
change holds up.

## Disturbance training

[Design and interpretation](disturbance.md) · [All trials](./data/disturbance-training.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| repeat-hill | +0.00249 | -0.01813 | 3 / 1 | -0.01374 | +3 / +11 / -6 | +2 / +4 / -5 | 1 |
| repeat-steep | +0.00588 | -0.03161 | 4 / 0 | -0.01728 | +0 / -9 / -7 | +0 / +19 / -9 | 2 |
| repeat-well | -0.01711 | -0.03275 | 2 / 2 | -0.02979 | -3 / +16 / +3 | -5 / +12 / -4 | 1 |

## Reward shape

[Design and interpretation](reward-shape.md) · [All trials](./data/reward-shape.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| mild | -0.00605 | -0.02377 | 3 / 2 | -0.02106 | +2 / +21 / +1 | +3 / +13 / -4 | 1 |
| strong | +0.00559 | -0.00249 | 5 / 1 | -0.00423 | +0 / +14 / +3 | +6 / -3 / -4 | 2 |
| contrast | +0.00548 | -0.01670 | 4 / 2 | -0.01176 | +2 / +4 / -3 | -1 / +9 / -1 | 1 |

## Second action

[Design and interpretation](second-action.md) · [All trials](./data/second-action.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| common-random | -0.01469 | -0.04902 | 2 / 1 | -0.03975 | +1 / +10 / +0 | +0 / +20 / -1 | 2 |
| common-zero | -0.00716 | -0.00810 | 2 / 3 | -0.01179 | -1 / +11 / +1 | -6 / +1 / -5 | 1 |
| mixed | -0.00075 | -0.02145 | 3 / 2 | -0.01829 | +1 / +25 / -8 | +3 / +19 / +0 | 1 |

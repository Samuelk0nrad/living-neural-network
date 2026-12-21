# Which practice to try next?

We selected **one round of practice with independent probe commands**.
On six selection fits it improved the seven-body mean in every fit
and reduced all three failure counts. Higher averages were available,
but every better-scoring alternative increased at least one failure
count. The [new test](practice.md) found a smaller and less reliable
benefit. Treat these selection results as reasons for a choice.

## How to read the tables

The [earlier screen](closed-loop-training.md) used three development
fits. Below we used six different training seeds 340–345, four visits
per fit per mechanism (44000–44023), the immediate planner, 25 options,
100 ms per command and two forecasts. The tables compare each method
to the same base weights before practice with no extra correction.
The mean gives equal weight to all seven bodies. Change, fits ahead
and wins count positive paired differences. Planar, cart and quad
are changes in failure counts, so negative is better there. The last
three columns give changes in ring reward, benefit of correct ring
feedback and reward after a hidden goal flip.

## Whose actions to train on

Each continuation uses the same additional generated starts. In
**probe** the model visits the states and a fresh random command
competes with zero at each selected state. In **chosen** the command
selected by the planner competes with zero instead. In **random**
we use random paths and train on their actual commands against zero.
The choice of where to go can be independent of which alternatives
we evaluate once there. In particular, chosen lost 0.029 despite
improving changed goals.

The ordinary planner is called immediate. See [motion correction](motion-calibration.md)
for bias and hybrid variants and [command costs](command-scale.md) for
relJoint-5. We kept command cost as a separate comparison because
its reduction of 104 failures came with weaker reaching arm control.
[Training and correction trials](./data/adaptation-selection.json) ·
[Command cost trials](./data/scale-selection.json) ·
[Runner](../../lab/continual/adaptation_selection.py)

| Training | Correction | Extra updates | Mean | Change | Fits | Wins | Planar | Cart | Quad | Ring | Benefit | Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | immediate | 0 | -0.0013 | +0.0000 | 0/6 | 0/168 | 0 | 0 | 0 | +0.000 | +0.000 | +0.000 |
| base | bias-1.0 | 0 | -0.0069 | -0.0056 | 3/6 | 80/168 | 3 | -19 | -18 | -0.016 | -0.036 | -0.049 |
| base | bias-wire | 0 | +0.0162 | +0.0175 | 5/6 | 98/168 | 0 | 0 | -12 | -0.024 | -0.057 | -0.070 |
| base | hybrid-pooled | 0 | +0.0127 | +0.0140 | 4/6 | 89/168 | 9 | -5 | -6 | +0.011 | +0.001 | -0.019 |
| random | immediate | 512 | +0.0155 | +0.0168 | 4/6 | 92/168 | 9 | 2 | 1 | -0.038 | -0.048 | +0.005 |
| random | bias-1.0 | 512 | +0.0094 | +0.0107 | 4/6 | 90/168 | 9 | -14 | -18 | -0.045 | -0.067 | -0.040 |
| probe | immediate | 512 | +0.0230 | +0.0243 | 6/6 | 92/168 | -2 | -2 | -7 | +0.026 | +0.040 | +0.020 |
| probe | bias-1.0 | 512 | +0.0106 | +0.0119 | 4/6 | 88/168 | 9 | -13 | -13 | +0.005 | +0.022 | -0.008 |
| probe | bias-wire | 512 | +0.0300 | +0.0313 | 6/6 | 93/168 | 8 | -10 | -16 | +0.004 | +0.045 | -0.001 |
| probe | hybrid-pooled | 512 | +0.0263 | +0.0276 | 5/6 | 96/168 | 11 | -3 | -13 | +0.015 | +0.045 | +0.005 |
| chosen | immediate | 512 | -0.0300 | -0.0287 | 1/6 | 73/168 | 1 | 6 | -3 | +0.030 | +0.053 | +0.049 |
| base | relJoint-5 | 0 | +0.0161 | +0.0174 | 5/6 | 100/168 | -36 | -20 | -48 | +0.060 | +0.069 | -0.001 |
| probe | relJoint-5 | 512 | +0.0111 | +0.0125 | 5/6 | 95/168 | -33 | -21 | -50 | +0.077 | +0.113 | +0.024 |

## Collect again after training

Regenerate 1,024 worlds per round, using the updated model from
the previous round to collect new states. Continue each training
condition from its own weights. The **matched** condition trains on
identical alternative commands, goals, optimizer settings and worlds,
but reaches its states by random actions. These comparisons separate
the value of practicing at model-chosen states from simply adding
examples. They preserve the number of examples and updates. Collecting
with the planner costs extra inference.

| Source | Rounds | Extra updates | Mean | Change | Fits | Wins | Planar | Cart | Quad | Ring | Benefit | Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| probe | 1 | 512 | +0.0230 | +0.0243 | 6/6 | 92/168 | -2 | -2 | -7 | +0.026 | +0.040 | +0.020 |
| matched | 1 | 512 | +0.0314 | +0.0327 | 6/6 | 98/168 | 9 | -15 | -7 | -0.011 | -0.024 | -0.027 |
| probe | 2 | 1024 | +0.0342 | +0.0356 | 5/6 | 98/168 | 2 | -9 | -5 | -0.011 | +0.029 | +0.024 |
| matched | 2 | 1024 | +0.0178 | +0.0191 | 6/6 | 100/168 | 9 | -1 | -8 | -0.010 | -0.004 | -0.007 |
| probe | 3 | 1536 | +0.0201 | +0.0214 | 4/6 | 101/168 | 5 | -10 | -8 | +0.029 | +0.066 | +0.026 |
| matched | 3 | 1536 | +0.0165 | +0.0178 | 5/6 | 90/168 | 6 | -3 | -2 | -0.025 | -0.040 | -0.010 |
| random | 3 | 1536 | +0.0076 | +0.0089 | 4/6 | 89/168 | 7 | 1 | 1 | -0.017 | -0.014 | +0.007 |
| probe | 5 | 2560 | +0.0306 | +0.0319 | 6/6 | 102/168 | 3 | -28 | -5 | +0.001 | +0.040 | +0.041 |
| matched | 5 | 2560 | +0.0260 | +0.0273 | 5/6 | 101/168 | 12 | 6 | -6 | -0.011 | -0.021 | +0.001 |
| random | 5 | 2560 | +0.0233 | +0.0246 | 5/6 | 90/168 | 1 | -4 | -2 | -0.016 | -0.037 | -0.004 |

Round two had the highest average but added two planar crashes. Five
rounds improved hidden reversal scores and cost five times as many
extra updates, with three more planar crashes. The matched control
beat probe on the round-one selection mean. It also added nine planar
crashes and lost ground on all three changed-goal measures. We kept
that control in the [locked practice comparison](practice-protocol.md).
[Repeated collection trials](./data/refreshed-training.json) ·
[Runner](../../lab/continual/refreshed_training.py)

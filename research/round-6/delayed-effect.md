# Can training on a longer future fix a short plan?

**Keep the two-step targets.** We found real information in longer
futures. Our first attempt to teach that information to the short
planner failed on the six follow-up fits. This is a separate development
experiment. It has no influence on the [locked results](results.md).

## Why try it?

The [decision audit](decision-horizon.md) measured alternative actions
on private copies of a simulator. For example, on 72 active quadcopter
states, even the most favorable two-step winner lost about 0.120 mean
reward over the next second against the actual best one-second choice
when the old controller replanned after two commands. Ties at 200 ms
can hide differences in momentum that matter later.

That result uses simulator knowledge that a controller cannot see.
Here we asked whether the existing shared predictor can learn from
longer consequences during **pretraining only**. All training labels
came from generated systems. No decision or outcome from the audit
entered the model.

## How we tested it

At each of eight fork points per trajectory, both branches begin with
two held commands as in the [selected training recipe](choice.md).
We then continued for three or eight more commands. In one condition
both copies received zero commands. In another they received the
same fresh random sequence. As a stress test we also kept repeating
each branch's original command for the entire second. The last case
measures a different intervention.

The ordinary motion and reward labels remain at 100 and 200 ms.
Only the target for the **difference in mean rewards** uses the
longer future. For a mixing fraction of 0.25, that target uses 75%
of the measured two-step difference and 25% of the longer difference.
The [implementation](../../lab/continual/delayed_effect.py) folds this
extra gradient into the existing loss, without adding parameters or
live computation. The [tests](../../lab/tests/test_delayed_effect.py)
compare the resulting derivatives against the explicit formula, ensure
the history is unchanged and replay the random continuations.

Each of the 4,096 episodes still contributes 32 scored endpoints per
pass. Simulator calls per episode rise from 56 at two steps to 104 at
five and 184 at ten. Thus the longer training targets received an
advantage in simulation budget. All models used 8,192 updates, 25
proposals, the selected calibrated reward fit and the same exploration.

## First screen

Three pretraining seeds 330–332, four trials per body and fit.
The crash column counts planar crashes, cart falls and quad crashes
respectively. [Raw runs](./data/delayed.json)

| Target | Mix | Mean on seven | Cart reward | Tracker | Reversal | Failures |
|---|---:|---:|---:|---:|---:|---|
| Two steps | 1 | −0.064 | −0.355 | +0.539 | +0.208 | 151 / 159 / 119 |
| Five, zero | 1 | −0.086 | −0.331 | +0.460 | +0.233 | 148 / 157 / 119 |
| Five, random | 1 | −0.079 | −0.271 | +0.477 | +0.189 | 152 / 151 / 120 |
| Ten, zero | 1 | −0.098 | −0.245 | +0.401 | +0.094 | 147 / 146 / 120 |
| Ten, random | 1 | −0.116 | −0.300 | +0.416 | +0.118 | 148 / 151 / 122 |
| Ten, repeated command | 1 | −0.529 | −0.201 | −0.618 | −0.441 | 129 / 140 / 107 |
| Ten, zero | 0.25 | −0.048 | −0.350 | +0.536 | +0.160 | 152 / 160 / 118 |

Repeating commands cut the number of crashes by sacrificing nearly
all useful tracking. That failure would be invisible in a crash count
alone. A small contribution from the one-second target looked promising.

## Did it repeat?

On the [six selection fits](./data/delayed-selection.json), each
compared with the matching [two-step weights](./data/penalties.json),
the best earlier setting lost in all six fits.

| Target | Mix | Mean on seven | Cart reward | Tracker | Reversal | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Two steps | 1 | −0.040 | −0.295 | +0.530 | +0.204 | — |
| Ten, zero | 0.25 | −0.075 | −0.315 | +0.469 | +0.189 | 0 / 6 |
| Five, zero | 0.25 | −0.064 | −0.344 | +0.507 | +0.198 | 1 / 6 |
| Five, random | 1 | −0.100 | −0.334 | +0.389 | +0.156 | 0 / 6 |
| Ten, zero | 0.50 | −0.107 | −0.297 | +0.414 | +0.182 | 0 / 6 |

The selection job stopped after saving 16 of 24 complete checkpoints.
We kept those weights, trained the remaining eight with the same code
and reran scoring for all 24. No results were dropped. The selection
seeds had been used for earlier model choices. This comparison can
reject a direction but cannot certify a new default.

## Decision

The audit says useful information exists. The training result says the
current way of compressing it into one short prediction is unreliable.
A next test could let an identical frozen policy react to each branch's
measurements after the initial command. Two trajectories may need
different recoveries. Compare against new short episodes purchased with
the same number of simulator calls. Keep the two-step control until
there is an independent gain on new problems.

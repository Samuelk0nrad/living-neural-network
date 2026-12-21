# How much should the last eight rewards change the next command?

**Keep the information from recent rewards and test whether the
network already ranks those outcomes correctly.** In development,
calibrating this way improved the two-step model’s mean reward on all
seven bodies. The largest gains came on the sliding arm, tracker and
rover. Against the previous centered default it won 70 of 84 paired
visits. This result comes from three training seeds used for tuning.
See the [separate selection and confirmation plan](protocol.md).

## What changed

The [shared controller](../round-5/goals.md#reward-memory) predicts
reward from the sensor readings it expects after a proposed action.
Its pretrained estimate can be wrong about the goal, so it fits a
temporary correction to the last eight observed outcomes. The network
learns the features for that small regression during training. This
use of a differentiable fit follows the general idea in
[Bertinetto and colleagues](https://arxiv.org/abs/1805.08136).

For each planning call, score the **real** past readings again with the
current learned sensor weights but without the temporary correction.
Let `a` be those scores with their mean subtracted. Let `b` be the
corresponding observed rewards with their mean subtracted. The
[slope variant](../../lab/continual/context_learning.py) estimates their
relationship by fitting one regularized coefficient.

```text
slope = dot(a, b) / (dot(a, a) + 0.001)
fraction = clip(1 − 0.5 × slope, 0, 1)
new correction = mean correction + fraction × (correction − mean correction)
```

The mean correction is evaluated on the same valid history. Its
constant part cannot affect the ranking of commands. With a slope of
one, half the variation in the temporary correction remains. When the
pretrained estimate gets the direction wrong, retain the whole
correction. With one or zero past outcomes use the original estimate.
The multiplier 0.5 and penalty 0.001 are design choices. The slope
itself is fitted anew at every decision. The calculation measures
agreement over recent readings, which can differ from agreement about
the consequences of the next action.

The 4,058 network weights, motion model, eight-transition history,
exploration schedule, 25 proposals and two-step planner stay the same.
Only the way recent outcomes affect decisions changes. The model
receives no body name, reset flag, simulator state, future outcome or
goal location. Both forecast steps use the same calibration from real
experience. A checkpoint stores the underlying pretrained weights.
Apply `context_learning.calibrate(model, "slope")` after loading them.

## Why a fixed amount of correction is risky

The first tests made a large improvement simply by shrinking the
correction. For the two-step model, retaining one tenth of the
correction increased mean reward across the seven bodies from −0.271
to −0.062. But after a hidden goal reversal, second-half reward fell
from +0.286 to +0.023. A strategy that relies mostly on pretrained
goals can look good when the test goals resemble the training goals.

The first screening pass explored 76 combinations of source weights
and decision settings. Twenty-four were tried across all three fits.
We explored different ridge penalties, gain scales, fixed correction
sizes, penalties for extrapolation, leave-one-out fits, aligning
readings with earlier rewards and several measures of agreement.
The tests of penalties for uncertain estimates took inspiration from
[MOPO](https://papers.neurips.cc/paper/2020/hash/a322852ce0df73e204b7e67cbbef0d0a-Abstract.html).
They used the reward fit’s feature space here. They did not train an
offline policy. The reproducible comparison below covers the selected
controls and source-model ablations. It excludes the discarded tuning
grid. None of these visits are independent confirmation.

## Comparing bodies

For each source we train three fits, 330 through 332, with 4,096
synthetic episodes of 32 transitions per fit, eight passes and 8,192
updates. Each fit gets four evaluation seeds from the
[development screen](../../lab/continual/screen.py). The same seed
fixes the initial state, wiring, exploration draws and candidate sets.
Each visit lasts 200 decisions of 100 ms. Higher reward is better.

The **centered** column uses the previous default recipe, retrained
on these seeds. **One step** and **two steps** use the same adjacent
pairs, batch order and starting weights. The one-step model sees the
actual intermediate readings during training. The two-step model
predicts them and uses those predictions in its next forecast.
**With slope** applies calibration to those same two-step weights.
The last two columns compare with the centered default.

| Body | Centered | One step | Two steps | With slope | Difference | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Sliding arm | −0.266 | −0.171 | −0.168 | +0.317 | +0.583 | 12 / 12 |
| Two-joint arm | −0.068 | −0.134 | −0.168 | −0.066 | +0.002 | 9 / 12 |
| Planar drone | −0.882 | −0.869 | −0.863 | −0.859 | +0.023 | 9 / 12 |
| Cart and pole | −0.446 | −0.423 | −0.443 | −0.389 | +0.057 | 10 / 12 |
| Tracker | +0.141 | +0.155 | +0.165 | +0.445 | +0.304 | 12 / 12 |
| Quadcopter | −0.527 | −0.577 | −0.564 | −0.531 | −0.004 | 6 / 12 |
| Rover | +0.122 | +0.238 | +0.144 | +0.341 | +0.219 | 12 / 12 |
| Equal-weight mean | −0.275 | −0.254 | −0.271 | −0.106 | +0.169 | 70 / 84 |

Relative to the same two-step weights before calibration, the gain
was +0.165 with 67 wins in 84 visits. Relative to the centered default,
the gains averaged +0.176, +0.135 and +0.196 by fit. Total crashes or
falls changed from 162 to 152 on the planar drone, 173 to 164 on the
cart and 132 to 129 on the quadcopter. Both drones still crashed
frequently. The quadcopter lost a little reward despite fewer crashes.

## Changed objectives

Across each of four generated families and twelve evaluation seeds,
score the last ten seconds of a 20-second visit. On the
[ring task](../round-5/ring.md), compare two copies driven by
different feedback. Both paths are scored on the ring goal. **Effect**
is reward under ring feedback minus reward under center feedback.
**Reversal** is the score after the hidden offset flips at 10 seconds.
**Rescaled** repeats the reversal with a different scale on each
sensor. Report the native seven-body score separately.

| Weights and decision rule | Native | Center | Ring | Effect | Reversal | Rescaled |
|---|---:|---:|---:|---:|---:|---:|
| Centered | −0.275 | +0.552 | +0.313 | +0.352 | +0.223 | −0.013 |
| Centered, ridge penalty 1 | −0.079 | +0.488 | +0.192 | +0.186 | +0.005 | −0.064 |
| Centered, slope | −0.109 | +0.551 | +0.323 | +0.389 | +0.200 | −0.002 |
| One step | −0.254 | +0.544 | +0.261 | +0.367 | +0.207 | −0.060 |
| One step, slope | −0.117 | +0.552 | +0.289 | +0.375 | +0.134 | −0.017 |
| Two steps | −0.271 | +0.668 | +0.285 | +0.418 | +0.286 | +0.019 |
| Two steps, no correction | −0.096 | +0.535 | +0.047 | +0.000 | +0.001 | −0.042 |
| Two steps, ridge penalty 1 | −0.069 | +0.530 | +0.148 | +0.139 | +0.036 | −0.050 |
| Two steps, one tenth | −0.062 | +0.564 | +0.111 | +0.103 | +0.023 | −0.022 |
| Two steps, correlation | −0.130 | +0.624 | +0.327 | +0.401 | +0.259 | +0.032 |
| Two steps, full slope | −0.100 | +0.603 | +0.346 | +0.411 | +0.220 | −0.021 |
| Two steps, slope | −0.106 | +0.630 | +0.353 | +0.441 | +0.232 | −0.007 |

The ridge control raises the decision-time penalty from 0.01 to 1.
The one-tenth control shrinks the entire correction, including its
intercept. Correlation uses the positive part of the correlation
instead of half the fitted slope to reduce the correction. Full slope
uses the fitted slope directly. Each comparison here uses a single
rule across all bodies.

Calibrating the original centered model also gained 0.166 on the native
tasks. This accounts for most of the gain seen when changing both
training and calibration. The two-step model with slope retained more
response to changing rewards than the calibrated one-step model.
Compared with unadjusted two-step training it still lost 0.054 after the
reversal. The rescaled result remained close to zero. A useful next
comparison is to learn the amount of correction from prediction errors
on generated action alternatives and test it on fresh goals.

## Reproduce the selected comparisons

Run from the repository root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m lab.continual.context_learning --jobs 4 --output lab/.cache/r6/context/measure.json
uv run --locked python -W error -m unittest lab.tests.test_context_learning
```

The output contains 36 records, each with 28 native visits and 16
matched sets of changed-goal trials. The 924 native visits and 384
changed-goal sets that overlapped the initial screen reproduced exactly.
For NumPy 2.5.5 the development file's SHA-256 was
`a4db9e4b97a7affae71cb809a8a20b003bf0bcd7f38bcc72c08e0d60d302539a`.

The [tests](../../lab/tests/test_context_learning.py) check bounded
calibration, constant inputs, preserving the mean forecast, ignored
padding, wire permutations, independent copies, query order and
unchanged context. A control that drops the entire correction must
take identical actions under the two different rewards on the ring.

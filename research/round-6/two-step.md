# Does learning from the model's first prediction help?

21 December 2026. **Exploratory comparison on the six selection fits.**
The [controller](control-choice.md) scores each possible command twice,
at 80 and 160 ms. Here we change how it practices the second prediction
and keep the planner fixed. [Paired records](./data/forecast-feedback.json)

**Keep training through both predictions.** When the model uses its own
first prediction, letting the second error teach the first step helped
on all six fits in both timing conditions. Supplying the actual first
movement during training gave a small overall gain, but the result
depended on the body and timing. These measurements do not establish
which approach transfers better to new bodies.

## What “two steps” means

Imagine the controller considering a push. It predicts where the sensors
will be after 80 ms, adds that predicted movement to its history, then
predicts what another 80 ms of the same push would do. It adds the two
predicted rewards. The winning command runs for **80 ms**, then the
controller reads the actual sensors and plans again. It can change its
mind halfway through the imagined push.

Three details are easy to confuse.

- **Two time steps** give two supervised positions and rewards on each
  simulated path. The same network makes both predictions.
- **Two alternatives** give one training comparison from the same
  starting state. The simulator holds a random command on one copy and
  a zero command on another. Both copies inherit pending motor inputs.
  At deployment the planner considers 19 or 21 commands per decision.
- **One training stage** jointly updates the shared weights for motion,
  reward and sensor weighting. No separate second training stage follows.
  During a visit the model fits a temporary reward correction to the most
  recent eight outcomes and keeps all 4,058 learned parameters frozen.

## How to isolate the training choice

| Training method | Start of the second forecast | Can the second endpoint send error back through the first forecast? |
|---|---|---|
| Current (`path`) | Predicted first position and movement | Yes, through the position and the history |
| Teacher forcing (`teacher`) | Measured first position and movement | No |
| Detached (`detached`) | Predicted first position and movement | No |

With teacher forcing, a bad first prediction still incurs its own error.
The second prediction starts from the actual first position. Its history
receives the measured change, scaled and clipped like real input. The
position itself uses the full change. With detachment, both predictions
are exactly the same as the current method for the same weights. Only
the way the optimizer assigns credit changes.

All three methods score the two predicted positions against the same
measured endpoints. They estimate sensor weights and fit the reward
correction from the common history before the fork. The teacher never
gets the first reward as extra input. The objective includes motion error,
reward error and the same weight of 60 on the contrast between the two
branches' rewards. That contrast couples all four reward errors even when
the gradient through the first movement is blocked. Both calls still
train the same network.

## Does assigning credit across both predictions matter?

The current model beat detachment on 204 of 336 paired visits. It gained
0.03785 in ordinary conditions and 0.06537 with a hidden motor delay.
The combined gain stayed positive after excluding the rover (+0.03547)
or dropping any one fit (+0.04631 to +0.05581). Teacher forcing also
beat detachment on the combined score for every fit.

| Method | Ordinary | Fits ahead | 40 ms delay | Fits ahead | Combined | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Current | +0.05141 | — | −0.09107 | — | −0.01983 | — |
| Teacher forcing | +0.06445 | 3/6 | −0.09636 | 1/6 | −0.01595 | 3/6 |
| Detached | +0.01355 | 0/6 | −0.15643 | 0/6 | −0.07144 | 0/6 |

Scores are mean reward over the full visit. Each body and each timing
condition has equal weight in the combined score. Fits ahead counts
strict improvements over the current method. All methods use a two-step
planner here. This experiment leaves the value of planning one versus
two steps open.

## What changed when the teacher supplied the first movement?

Teacher forcing finished ahead on 90 of 168 ordinary visits and 79 of
168 delayed visits. It improved the ordinary mean by 0.01304, but only
three fits improved. The rover supplied about 86% of that gain. With
the rover omitted, the ordinary change shrinks to +0.00210 and the
combined change falls to −0.00035. The delayed mean fell by 0.00529,
with losses on five of six fits.

The tracker gained reward in both conditions. The cart lost reward and
fell more often in both. The delayed quad crashed eight fewer times.
Removing one fit at a time puts the teacher's combined change between
−0.00197 and +0.01214. Each fit used different starts. The 336 paired
visits therefore give six groups of observations, with the same weights
and some of the same initial conditions used repeatedly in each group.

### Reward changes from the current method

| Body | Teacher ordinary | Teacher delayed | Detached ordinary | Detached delayed |
|---|---:|---:|---:|---:|
| Telescoping arm | +0.02346 | −0.02901 | −0.04822 | −0.16220 |
| Reaching arm | −0.00416 | −0.05153 | −0.00222 | −0.04856 |
| Planar drone | +0.00408 | −0.00409 | +0.00729 | −0.00847 |
| Cartpole | −0.02050 | −0.01275 | −0.05431 | −0.05759 |
| Tracker | +0.01891 | +0.06203 | −0.03179 | −0.02546 |
| Quadcopter | −0.00920 | +0.01854 | +0.00385 | +0.00203 |
| Rover | +0.07872 | −0.02023 | −0.13959 | −0.15732 |

### Crashes and falls

Each cell counts events over 24 visits. One visit can contain many events.

| Method | Planar | Cart | Quad | Delayed planar | Delayed cart | Delayed quad |
|---|---:|---:|---:|---:|---:|---:|
| Current | 294 | 235 | 240 | 291 | 261 | 251 |
| Teacher forcing | 299 | 237 | 240 | 292 | 267 | 243 |
| Detached | 295 | 247 | 238 | 293 | 277 | 245 |

### Changed goals

These are separate checks on generated worlds. Scores cover the last
ten seconds. Feedback benefit compares the same objective when the
controller receives the correct rewards with its score when it receives
rewards for staying in the center. Each method gets 96 family and seed
pairs for fixed and reversed goals and 24 starts for the moving goal.

| Method | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
|---|---:|---:|---:|---:|---:|---:|
| Current | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Teacher forcing | +0.82718 | +0.35707 | +0.70701 | +0.26204 | +0.39513 | +0.14463 |
| Detached | +0.78404 | +0.33793 | +0.61697 | +0.23094 | +0.34095 | +0.13056 |

## Matched data and evaluation

Each fit uses 4,096 generated episodes of 32 commands across four physical
families and four sensor and motor layouts. Half the episodes within each
combination have a hidden 40 ms motor delay and half have none. Half the
episodes in each layout use goals drawn from the reached trajectory.
The goal stays fixed across both branches. Eight forks per episode give
32,768 paired examples. Eight passes with batches of 32 give 8,192 Adam
updates. All three methods use the same initial weights, worlds, actions,
goals, labels and minibatch order within each fit.

Selection fits 340–345 use four starts apiece, seeds 44000–44023. Each
method gets 168 ordinary visits and 168 with a hidden 40 ms delay across
seven bodies. Each visit lasts 20 seconds with 250 decisions and 5,000
proposals. All methods use the same `radius-square` proposals, full-slope
calibration and reward penalty of 0.001 at inference. The training penalty
is 0.01. No teacher is present during evaluation.

## Reproduce

The [experiment](../../lab/continual/forecast_feedback.py) delegates
generation and fitting to the same mixed-delay trainer. The
[tests](../../lab/tests/test_forecast_feedback.py) check matched data,
endpoint positions, shared memory and numerical derivatives. For the
detached derivative the test holds the intermediate prediction fixed as
it perturbs the weights.

From the repository root, using the project's Python environment, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest lab.tests.test_forecast_feedback
.venv/bin/python -m lab.continual.forecast_feedback --jobs 6 \
  --archives lab/.cache/r6/forecast-feedback \
  --output lab/.cache/r6/forecast-feedback/reproduced.json
```

Add `--verify-against lab/.cache/r6/latency-selection` when the original
`ends-4-{init}.npz` files are available. This run checked each of the
six retrained current models byte for byte against its original weights.
The optional directory is used only for that check. All three methods
train from scratch.

# Does repeated instability in training improve control?

21 December 2026. **Exploratory comparison on the six selection fits.**
The [fixed hill experiment](instability.md) produced strong initial
instability, but most trajectories quickly left the hill. We moved
the field repeatedly during training. The [screening rule](experience-protocol.md)
was fixed at `447f498` before scoring.
[Paired visits and physical diagnostics](./data/disturbance-training.json)

**Keep the current training mixture.** Moving the steep hill kept small
errors growing at 18.12% of final training forks, up from 1.09% with a
fixed hill. It improved ordinary control in four fits and reduced cart
falls by nine. Under a hidden motor delay it lost reward in all six fits
and the cart fell 19 more times. None of the three settings qualified
for an independent comparison.

## Transfer across bodies

Ordinary means immediate actuation. The 40 ms column adds an identical
hidden delay to every body. Changes compare each repeated field with
training without a field. Fits count improvements in six matched runs.
Combined reward weights both conditions equally. Worst omission removes
one body at a time and shows the smallest combined change across the
remaining six.

| Training | Ordinary | Change | Fits | 40 ms | Change | Fits | Combined change | Worst omission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No field | +0.05141 | +0.00000 | — | −0.09107 | +0.00000 | — | +0.00000 | — |
| Hill | +0.05390 | +0.00249 | 3/6 | −0.10919 | −0.01813 | 1/6 | −0.00782 | −0.01374 |
| Steep hill | +0.05729 | +0.00588 | 4/6 | −0.12267 | −0.03161 | 0/6 | −0.01286 | −0.01728 |
| Steep well | +0.03430 | −0.01711 | 2/6 | −0.12382 | −0.03275 | 2/6 | −0.02493 | −0.02979 |

The rule requires positive gains in both conditions with at least four
fits ahead in each, plus a positive worst omission. Every setting lost
on the combined average in four of six fits. Among the two settings
with equal and opposite steep gradients, the hill beat the well by
0.01207 on combined reward, with four fits ahead.

## Did the instability persist?

We compared each repeated field with the [matching fixed field](./data/unstable-training.json)
on the same training initializations and evaluation starts. First and
last give the percentage of all forks with growing errors at 240 ms
and 2.48 seconds into training episodes. Mean covers all eight forks.
Reward change and fits compare the repeated field with its fixed
counterpart on combined control reward. This comparison helps interpret
the intervention and was separate from the screening rule.

| Field | Fixed first | Fixed last | Fixed mean | Repeated first | Repeated last | Repeated mean | Reward change | Fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hill | 25.92% | 1.99% | 6.37% | 24.84% | 16.69% | 18.34% | −0.00117 | 3/6 |
| Steep hill | 33.15% | 1.09% | 5.80% | 33.35% | 18.12% | 20.86% | −0.01038 | 3/6 |
| Steep well | 0.74% | 2.69% | 2.24% | 0.66% | 0.80% | 0.81% | −0.01459 | 2/6 |

The steep hill changed the motion throughout the trajectory. The
percentage of all worlds still within 0.24 of an active hill along
its axis at the last fork rose from 1.55% to 32.59%. Affected
trajectories averaged 6.67 renewals in 32 commands. In 19.58% of all
two-command training windows a renewal occurred early enough for the
new force to act before the window ended.

The table gives the percentage of trajectories with growing errors
under the recorded command at each of the eight forks.

| Training | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No field | 0.92% | 0.42% | 0.31% | 0.25% | 0.22% | 0.22% | 0.23% | 0.24% |
| Hill | 24.84% | 19.29% | 18.05% | 17.21% | 16.87% | 16.91% | 16.85% | 16.69% |
| Steep hill | 33.35% | 20.02% | 19.79% | 19.13% | 18.77% | 18.88% | 18.83% | 18.12% |
| Steep well | 0.66% | 0.90% | 0.81% | 0.78% | 0.79% | 0.79% | 0.96% | 0.80% |

## What changed in the generated worlds

Ordinary training uses the existing 80 ms controller and no extra field.
Every other setting adds the [same local acceleration](instability.md)
as the earlier study to half the episodes in each family, layout and
delay group. The field begins at the initial position. It acts along
one random axis throughout that episode.

- A **hill** pushes away from the reference point. Its initial
  acceleration gradient is uniform from 12 to 36 per second squared.
- A **steep hill** triples that gradient.
- A **steep well** reverses the steep hill's force at the same relative
  position. It provides the matched stabilizing control.

After each independently sampled interval of 11–25 physics ticks
(220–500 ms), the reference point moves to the current driven position
plus or minus 0.06 along the same axis. Both signs are equally likely.
Only the field moves. The body keeps its position, velocity, actuator
state, queued command and goal. The new force begins on the next tick.

The three settings share the affected episodes, directions, underlying
strengths, renewal times and random signs. An independent stream keeps
the command sequence unchanged. At a training fork both copies inherit
the same event schedule. A later renewal uses the current position of
each copy, so the two new absolute reference points can differ.

## Measuring local sensitivity

Each fit has 4,096 generated episodes of 32 commands. The eight training
forks follow 3, 7, 11, 15, 19, 23, 27 and 31 commands. At every fork we
made a diagnostic copy and displaced its driven node by 0.0001 along
the sampled axis. The field reference, velocities and queued commands
stayed fixed at that instant. Both copies received the same command
twice, covering 160 ms. We also ran this probe with two zero commands.
These diagnostic copies never supplied training examples.

Growth means that the final distance between the copies exceeded
1.05 times the initial distance. It measures local sensitivity under
identical inputs. It does not show whether an agent learned to
counteract the disturbance. Renewal times come from a clock independent
of these forks. A window can contain at most one effective renewal.

### What the learner could distinguish

Over six fits each setting supplied 196,608 forks, including the
unchanged episodes. Inside counts forks within 0.24 of an active
field's origin along its axis. Held and zero growth refer to the
recorded command and the zero alternative. The next two columns count
episodes with growth on at least two or at least four recorded-command
forks. The wall column counts command endpoints touching a hard limit.
Percentages round to two decimal places.

| Training | Inside | Held growth | Zero growth | At least two | At least four | At wall | Position gap | Reward gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No field | 0.00% | 0.35% | 0.27% | 0.24% | 0.00% | 1.10% | 0.06489 | 0.02941 |
| Hill | 41.34% | 18.34% | 18.37% | 32.14% | 22.47% | 1.54% | 0.06489 | 0.02881 |
| Steep hill | 34.99% | 20.86% | 20.83% | 42.48% | 23.65% | 2.53% | 0.06457 | 0.02767 |
| Steep well | 48.89% | 0.81% | 0.77% | 0.87% | 0.02% | 0.86% | 0.06394 | 0.02980 |

Position gap measures the mean distance between the driven positions
after holding the recorded and zero commands for 160 ms, in the
simulator's own units. Despite much greater sensitivity, the steep hill
barely changed this separation. It did increase the fraction of command
endpoints at a wall from 1.10% to 2.53%.

We then checked the training labels directly as a **post hoc diagnostic**.
Reward gap is the mean absolute difference between the branches' two-step
mean rewards after goal relabeling. Relative to ordinary training it fell
by 2.05% on the hill and 5.90% on the steep hill. It rose by 1.32% in the
steep well. Each direction held in all six fits. Greater sensitivity to
small position errors gave the network no larger average reward contrast
between commands. This measurement alone cannot explain the transfer
scores.

## Where the scores changed

Each number is a change from training without an extra field. The first
three columns after the body name use immediate actuation.

| Body | Hill | Steep hill | Steep well | Delayed hill | Delayed steep hill | Delayed steep well |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | −0.00144 | −0.00873 | −0.03460 | −0.04715 | −0.08614 | −0.09777 |
| Reaching arm | −0.00968 | −0.02600 | −0.02664 | −0.06207 | −0.00002 | −0.01112 |
| Planar drone | +0.00544 | +0.00137 | +0.00629 | −0.00661 | −0.01084 | +0.00220 |
| Cart and pole | −0.04863 | +0.03954 | −0.06450 | −0.02264 | −0.06961 | −0.02423 |
| Tracker | −0.00065 | +0.00302 | −0.00741 | +0.01024 | −0.01630 | +0.00061 |
| Quadcopter | +0.02099 | +0.00540 | +0.00155 | −0.00264 | +0.02188 | +0.00455 |
| Rover | +0.05139 | +0.02657 | +0.00555 | +0.00398 | −0.06021 | −0.10351 |

The steep hill helped the delayed quadcopter in five of six fits. It
hurt the delayed cart, telescoping arm and planar drone in five fits
each. The table includes every fall or crash over 24 visits per body
and condition.

| Training | Planar | Cart | Quad | Delayed planar | Delayed cart | Delayed quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No field | 294 | 235 | 240 | 291 | 261 | 251 |
| Hill | 297 | 246 | 234 | 293 | 265 | 246 |
| Steep hill | 294 | 226 | 233 | 291 | 280 | 242 |
| Steep well | 291 | 251 | 243 | 286 | 273 | 247 |

### Changed goals

These separate tests score the last ten seconds of generated worlds.
Benefit subtracts the same objective's score under center feedback.
The hill increased ring benefit in all six fits, while moving-goal
benefit fell in five. The steep hill also reduced moving-goal reward
in five fits.

| Training | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No field | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Hill | +0.82803 | +0.38044 | +0.71389 | +0.29040 | +0.38511 | +0.11405 |
| Steep hill | +0.85582 | +0.38366 | +0.75449 | +0.25669 | +0.34946 | +0.09720 |
| Steep well | +0.83082 | +0.36360 | +0.70692 | +0.26494 | +0.37564 | +0.13137 |

## What stayed fixed

The controller uses 4,058 shared weights, eight recent outcomes,
two-step training and 8,192 updates per fit. Within each training
block half the episodes have a hidden 40 ms motor delay. Unaffected
episodes preserve the original trajectories. The reached-goal sampler
uses the same time indices. A changed trajectory can change the
coordinates of its sampled goal. No field, clock or simulator state
is passed to the controller.

Initialization seeds 340–345 pair with four starts each, seeds
44000–44023. Each setting has 168 ordinary and 168 delayed visits
across seven bodies. All visits use the same frozen weights for that
fit, full-slope correction at penalty 0.001, `radius-square` proposals,
250 decisions and 5,000 proposals over 20 seconds. The evaluation
bodies receive no extra acceleration field.

## Reproduce

The [runner](../../lab/continual/disturbance_training.py) saves the
training weights, verifies their SHA-256 digests before scoring and
checks the ordinary reference. The [tests](../../lab/tests/test_disturbance_training.py)
cover force reversal, matching clocks, copied branches, untouched
labels, diagnostic agreement and the original training path.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest lab.tests.test_disturbance_training
.venv/bin/python -m lab.continual.disturbance_training --jobs 8 \
  --archives lab/.cache/r6/disturbance \
  --output lab/.cache/r6/disturbance/reproduced.json
```

Add `--score-archives` to score an existing completed training
manifest. All six ordinary fits matched the original weights and
reproduced every saved [controller result](./data/control-selection.json).
The settings share previously used development seeds. A result here
alone cannot establish transfer to unfamiliar bodies.

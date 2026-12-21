# Does more simulated training improve the 80 ms controller?

**The clearest gain came from going from four passes to eight over
4,096 episodes.** This improved the average across both motor conditions
in all six fits, mainly by improving performance with delay. Increasing
to 16 passes gave the highest combined score, but almost all of the
additional gain came from the telescoping arm. Keep the existing eight
passes as the reference.

Doubling the number of episodes at the same update count did not give
a consistent advantage. At both 8,192 and 16,384 updates, the larger
sample won on three of six paired fits. These tests give no estimate of
how a larger network or a different range of physics would scale.

## What changed

The [selected controller](control-choice.md) learns from 4,096 simulated
episodes and visits each example eight times. We vary the episode count
and number of passes. All runs keep the same 4,058-parameter architecture,
two-step prediction objective, optimizer, 80 ms command interval, reward fit
with penalty 0.001 and command sampling. Every proposed motor vector
is multiplied by its largest absolute component.

Each 32-command training episode has eight points where the simulator
compares a held random command with holding zero for two commands.
An update uses 32 such comparisons. One pass over 4,096 episodes takes
1,024 optimizer updates. A pass over 8,192 takes 2,048.

- **Extra passes** hold the generated examples fixed. A single training
  run supplies all checkpoints for the same episode count and initial
  weights. The optimizer state and minibatch shuffle continue between
  checkpoints.
- **Fixed updates** double the episodes and halve the passes. At 8,192
  and 16,384 updates, each pair has the same number of training examples
  processed. The larger run pays for generating twice as much physics.
- **Fixed passes** double both episodes and optimizer updates. These
  comparisons combine both changes.

All runs use the same four simulation families and four wire layouts.
Within each combination half the episodes have no motor delay and half
have 40 ms of additional delay. There are 128 or 256 episodes per
family, layout and delay. The [generator](../../lab/continual/rank_training.py)
draws arrays whose shape depends on the episode count. Changing the count
changes the mapping from random draws to trajectories, goals and
delay assignments. Some draws overlap, but the larger data set does
not contain the smaller one as a fixed subset. For example, on fit 340
in the one-sensor, one-motor slide family the first commands match for
all 256 paired episodes. None of their complete 32-command sequences
recurs in the 512-episode group. The [tests](../../lab/tests/test_scale_current.py)
verify this directly.

## How to read the scores

The [runner](../../lab/continual/scale_current.py) uses the six existing
selection fits 340–345 and starts 44000–44023. Each fit gets the same
four starts on each of seven bodies at both delays. We use 20 seconds
per visit, 250 decisions and 5,000 proposals. Every evaluation starts
with empty history and fixed weights. All outcomes are in the
[budget records](./data/current-budget.json).

Each fit contributes equally. The equal mean gives ordinary and delayed
reward equal weight. Failure totals give planar drone crashes, cart falls
and quadcopter crashes in that order. The paired comparisons subtract
the first budget from the second. Fits count strictly positive changes.
The intervals are the 2.5th and 97.5th percentiles over all 46,656
ordered resamples of the six paired fit differences with replacement.
They describe variation across these six fits. These selection starts
were previously used to choose the controller.

The separate goal checks give feedback throughout and score only the
last ten seconds for a center, a ring, a reversed target or a moving
target. Ring and moving benefits compare each target score to the score
achieved when the controller receives center feedback instead.

### Control and failures

| Episodes × passes | Updates | Ordinary | 40 ms | Equal mean | Failures | Delayed failures |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4096x4 | 4,096 | +0.0456 | -0.1418 | -0.0481 | 293 / 240 / 234 | 295 / 270 / 249 |
| 4096x8 | 8,192 | +0.0514 | -0.0911 | -0.0198 | 294 / 235 / 240 | 291 / 261 / 251 |
| 4096x16 | 16,384 | +0.0603 | -0.0676 | -0.0036 | 296 / 240 / 241 | 300 / 273 / 244 |
| 8192x4 | 8,192 | +0.0642 | -0.0997 | -0.0177 | 298 / 231 / 239 | 293 / 259 / 247 |
| 8192x8 | 16,384 | +0.0396 | -0.0731 | -0.0168 | 297 / 253 / 243 | 296 / 271 / 253 |

### Paired changes

| Comparison | From | To | Ordinary | Fits | 40 ms | Fits | Equal mean | Fits | 95% interval |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Extra passes | 4096x4 | 4096x8 | +0.0058 | 4/6 | +0.0507 | 6/6 | +0.0283 | 6/6 | [+0.0134, +0.0423] |
| Extra passes | 4096x8 | 4096x16 | +0.0089 | 3/6 | +0.0235 | 4/6 | +0.0162 | 5/6 | [+0.0026, +0.0324] |
| Extra passes | 8192x4 | 8192x8 | -0.0246 | 1/6 | +0.0266 | 6/6 | +0.0010 | 2/6 | [-0.0079, +0.0121] |
| Fixed updates | 4096x8 | 8192x4 | +0.0128 | 4/6 | -0.0087 | 2/6 | +0.0021 | 3/6 | [-0.0226, +0.0274] |
| Fixed updates | 4096x16 | 8192x8 | -0.0207 | 1/6 | -0.0055 | 3/6 | -0.0131 | 3/6 | [-0.0335, +0.0078] |
| Fixed passes | 4096x4 | 8192x4 | +0.0186 | 4/6 | +0.0421 | 5/6 | +0.0303 | 5/6 | [+0.0093, +0.0521] |
| Fixed passes | 4096x8 | 8192x8 | -0.0118 | 2/6 | +0.0179 | 3/6 | +0.0031 | 3/6 | [-0.0248, +0.0328] |

### Changing goals

| Episodes × passes | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096x4 | +0.8281 | +0.3114 | +0.6457 | +0.2275 | +0.3819 | +0.1151 |
| 4096x8 | +0.8168 | +0.3700 | +0.6926 | +0.2629 | +0.4146 | +0.1633 |
| 4096x16 | +0.8619 | +0.3818 | +0.7575 | +0.2941 | +0.4221 | +0.1464 |
| 8192x4 | +0.8469 | +0.3693 | +0.7377 | +0.2647 | +0.4230 | +0.1564 |
| 8192x8 | +0.8568 | +0.3839 | +0.7667 | +0.3095 | +0.4205 | +0.1528 |

### Per-body reward

Each cell gives ordinary reward followed by reward with 40 ms of motor delay.

| Body | 4096x4 | 4096x8 | 4096x16 | 8192x4 | 8192x8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| polar | +0.4156 / -0.3204 | +0.4699 / -0.1623 | +0.5294 / -0.0002 | +0.5145 / -0.1866 | +0.5077 / -0.0149 |
| arm | +0.1454 / +0.0472 | +0.1961 / +0.1124 | +0.1477 / +0.0894 | +0.1963 / +0.0968 | +0.1815 / +0.0719 |
| raw_drone | -0.8298 / -0.8282 | -0.8343 / -0.8165 | -0.8267 / -0.8299 | -0.8281 / -0.8318 | -0.8326 / -0.8191 |
| cartpole | -0.0249 / -0.1635 | -0.0094 / -0.1261 | -0.0377 / -0.1751 | +0.0032 / -0.1074 | -0.0848 / -0.1603 |
| tracker | +0.6347 / +0.4281 | +0.6431 / +0.4933 | +0.6543 / +0.5516 | +0.6442 / +0.5193 | +0.6314 / +0.5447 |
| quad | -0.5100 / -0.5328 | -0.5261 / -0.5327 | -0.5275 / -0.5163 | -0.5181 / -0.5423 | -0.5519 / -0.5430 |
| rover | +0.4885 / +0.3769 | +0.4206 / +0.3944 | +0.4827 / +0.4073 | +0.4377 / +0.3539 | +0.4262 / +0.4088 |

## What the averages conceal

With 4,096 episodes, increasing from eight to 16 passes improved ordinary
reward by 0.0089 and delayed reward by 0.0235. The combined score rose
in five fits. On the telescoping arm alone the gains were 0.0595 and
0.1621. As a follow-up check, excluding that arm leaves changes of just
+0.0005 and +0.0003 across the other six bodies. They include both gains
and losses. With delay the tracker improved in all six fits, while the
reaching arm and cart each lost in five.

The longer run added two planar crashes, five cart falls and one
quadcopter crash without delay. With delay it added nine planar crashes
and twelve cart falls while avoiding seven quadcopter crashes.
On the changing goals the ring feedback benefit rose by 0.0648, but
the moving target benefit fell by 0.0170.

With 8,192 episodes, doubling the passes from four to eight improved the
delayed score in all six fits and hurt ordinary control in five. The
average across conditions changed by only +0.0010. At eight passes,
doubling episodes from 4,096 to 8,192 cost 18 extra ordinary cart falls
and improved the combined mean by only 0.0031.

These are exploratory comparisons on the original selection starts.
They provide no fresh transfer test. We did not change the live model.

## Reproduce

The [training recipe](../../lab/continual/latency_training.py) and
[selection evaluator](../../lab/continual/control_selection.py) are
unchanged. The default fit is checked against the earlier mixed-delay
weights and the [original controller records](./data/control-selection.json).
All six default files matched the archived files byte for byte. Every
ordinary, delayed and goal outcome matched exactly.
Cached weights come from `lab/.cache/r6/latency-selection/`. On a fresh
checkout, missing reference weights are regenerated with an independent
default fit. Add `--report-only` to print the tables from the saved data
without generating any new episodes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.scale_current --jobs 8 --output research/round-6/data/current-budget.json
.venv/bin/python -W error -m unittest lab.tests.test_scale_current
```

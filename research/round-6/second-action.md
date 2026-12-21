# What should happen after the first command in training?

**Keep training on repeated commands.** All three changes lowered
the average reward over seven bodies under both ordinary and delayed actuation. None met
the rule for a fresh comparison. Releasing both commands to zero after 80 ms helped on the
separate goal tests but produced eleven more cart falls with ordinary motors.

The [four-future comparison](averaged.md) found an unreliable advantage for long plans on
generated worlds. This experiment stays within 160 ms. During a live visit, the planner
imagines holding each proposal twice but actually sends only the first 80 ms. We tested the
effect of changing the next command in the simulation used to teach that forecast.

## A controlled change to pretraining

Each row starts with a command `a` compared with zero on two copies of the same situation.
The two inputs in parentheses are successive commands on one copy.

| Setting | First copy | Second copy |
| --- | --- | --- |
| base | (a, a) | (0, 0) |
| common-random | (a, b) | (0, b) |
| common-zero | (a, 0) | (0, 0) |
| mixed | (a, b) or (a, a) | (0, b) or (0, 0), respectively |

For `common-random` each motor of `b` is a fresh uniform draw between −1 and 1. Both copies
get that exact command. In `mixed` a separate random ordering picks four of the eight forks
in each episode. Their commands equal those in `common-random`. The remaining four forks
use the exact `base` pairs.

The main trajectory, wiring, goals, hidden delays, training order and first outcomes are
identical across settings. Each copy inherits the pending motor drive before its first command
and keeps its own queue thereafter. With a 40 ms delay the first half of the second command
still reflects the first input. Even sending zero can leave motion from that first input.

Both predictions use the [same network](two-step.md). The second uses its actual command and
the **predicted** first movement. Gradients still pass through both the predicted position
and the movement stored in the simulated history. Both rewards use the same pre-command
history and goal. The live planner is unchanged and always forecasts a repeated command.

Each fit has 4,058 weights and uses 4,096 episodes of 32 commands in four generated families
and four wiring layouts. Half the episodes have 40 ms of actuation delay. The original path
provides one outcome per fork and three extra commands supply the others. That costs 56
simulated commands per episode in every setting. Eight passes over 32,768 fork pairs in
batches of 32 give 8,192 updates.

## Did the labels change?

The gap is the absolute difference in mean reward between the two branches over both
commands, averaged over all 196,608 training pairs per setting across six fits. Each delay
column uses half of those pairs. Reversed counts the fraction of all pairs whose preferred
branch changed relative to the base labels. Ties count as unchanged.

| Second command | Ordinary gap | Reversed | 40 ms gap | Reversed |
| --- | ---: | ---: | ---: | ---: |
| base | 0.03916 | 0.00% | 0.01965 | 0.00% |
| common-random | 0.03161 | 1.56% | 0.01772 | 0.48% |
| common-zero | 0.03161 | 0.98% | 0.01772 | 0.32% |
| mixed | 0.03540 | 0.78% | 0.01869 | 0.22% |

With a shared random second command the gap shrank by about 19% on ordinary motors and
10% with delay. Fewer than two in a hundred pairs switched preference under either timing.
The labels only compare a random proposal against zero.
This diagnostic cannot tell us how well the learner orders all 19 or 21 live proposals.

## Did control improve?

The [rule](experience-protocol.md) was fixed at `447f498` before scoring.
These are development results on training seeds 340–345 and simulator seeds 44000–44023.
Each fit averages four starts per body across seven bodies with equal weight. Each visit uses
250 decisions over 20 seconds, 5,000 scaled proposals and the same reward correction.

Changes subtract the paired base fit. The Fits columns count gains among six pairs. Failure
counts list planar drone crashes, cart falls and quadcopter crashes in that order. Each body
has 24 visits per timing. Multiple failures can occur in one visit.

| Second command | Ordinary | Change | Fits | 40 ms | Change | Fits | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| base | +0.05141 | — | — | -0.09107 | — | — | 294 / 235 / 240 | 291 / 261 / 251 |
| common-random | +0.03672 | -0.01469 | 2/6 | -0.14008 | -0.04902 | 1/6 | 295 / 245 / 240 | 291 / 281 / 250 |
| common-zero | +0.04425 | -0.00716 | 2/6 | -0.09916 | -0.00810 | 3/6 | 293 / 246 / 241 | 285 / 262 / 246 |
| mixed | +0.05066 | -0.00075 | 3/6 | -0.11252 | -0.02145 | 2/6 | 295 / 260 / 232 | 294 / 280 / 251 |

With a common random command, the delayed telescoping arm alone lost 0.2263.
The mixed version nearly matched ordinary reward, but the rover gained 0.0648 while
the cart lost 0.1012. Its eight fewer ordinary quad crashes came with 25 additional
cart falls. With delay it produced 19 more cart falls and the same number of quad crashes.

### Reward by body

Each cell gives ordinary reward followed by reward with 40 ms of extra actuation delay.

| Body | base | common-random | common-zero | mixed |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.4699 / -0.1623 | +0.4347 / -0.3886 | +0.4289 / -0.2442 | +0.4780 / -0.2403 |
| Reaching arm | +0.1961 / +0.1124 | +0.1961 / +0.1436 | +0.1817 / +0.1614 | +0.2047 / +0.1232 |
| Planar drone | -0.8343 / -0.8165 | -0.8305 / -0.8165 | -0.8286 / -0.8209 | -0.8284 / -0.8244 |
| Cart and pole | -0.0094 / -0.1261 | -0.0428 / -0.2085 | -0.0495 / -0.1293 | -0.1106 / -0.1904 |
| Tracker | +0.6431 / +0.4933 | +0.6425 / +0.4882 | +0.6378 / +0.4879 | +0.6295 / +0.4793 |
| Quadcopter | -0.5261 / -0.5327 | -0.5248 / -0.5399 | -0.5242 / -0.5156 | -0.5041 / -0.5286 |
| Rover | +0.4206 / +0.3944 | +0.3818 / +0.3413 | +0.4635 / +0.3665 | +0.4854 / +0.3937 |

### Changed goals

These scores cover the final ten seconds of separate visits. Benefit compares a goal
under its own feedback with the score on that same goal under center feedback.

| Second command | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | +0.8168 | +0.3700 | +0.6926 | +0.2629 | +0.4146 | +0.1633 |
| common-random | +0.8194 | +0.4010 | +0.7335 | +0.2653 | +0.4063 | +0.1571 |
| common-zero | +0.8268 | +0.3870 | +0.7365 | +0.2910 | +0.4325 | +0.1735 |
| mixed | +0.8011 | +0.3533 | +0.7047 | +0.2857 | +0.3836 | +0.1403 |

The common zero command improved all six goal averages. Ring feedback benefit rose
by 0.0439, reversal reward by 0.0281 and moving reward by 0.0179. Each improved in
four of six fits. These reused starts can identify a tradeoff but do not establish that
it will recur. A shared second command also cannot model the controller reacting
differently to the two new observations. This experiment leaves that question open.

## Reproduce

The [runner](../../lab/continual/second_action.py) stores each fit’s archive digest and
all visit scores in the [selection record](./data/second-action.json). All six base
archives matched the [earlier eight-pass files](./data/current-budget.json) byte for byte.
All reference outcomes matched the [previous selection](./data/control-selection.json).
The [tests](../../lab/tests/test_second_action.py) check branch timing, labels, history,
gradients and the saved comparison.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.second_action --jobs 8 \
  --output research/round-6/data/second-action.json
.venv/bin/python -m lab.continual.second_action --report-only --labels --jobs 6 \
  --output research/round-6/data/second-action.json
.venv/bin/python -m unittest lab.tests.test_second_action
```

The `--report-only --labels` command regenerates the training examples to check their
reward gaps. It also checks that every prefix, first input and first outcome matches
the base case. It skips optimization and policy visits.

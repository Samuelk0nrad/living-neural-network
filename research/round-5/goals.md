# Does the learner discover what the body rewards?

The original generated tasks all rewarded bringing one or two readings close
to zero. A controller could do well by learning that convention once. This
[development test](protocol.md#is-the-objective-inferred-or-memorized)
changes which readings earn the highest reward without moving the physical
target, changing a sensor or revealing the new objective to the learner.

## Training

[The scoring code](../../lab/continual/goals.py) uses the position in reading
space **after** a command. Let x be the first two sensor readings, or the only
reading on a one-sensor body. The reward for a hidden optimum g is
`2 / (1 + sum((x − g)²) / 0.6²) − 1`. The simulator alone knows the
coordinates and the optimum. The network gets the resulting scalar reward.

Each of the four training layouts has 1,024 episodes of 32 commands.
The relabeling callback picks 341 centered episodes per layout, one third
rounded to the nearest episode. Each of the remaining 683 episodes gets an
independent uniform draw in [−0.55, +0.55] per target coordinate. That
optimum stays fixed for the episode. The random stream uses
`[training seed, 611, sensors, motors]`. It draws the offsets first, then
selects the centered episodes by permutation. Both training conditions
retain the same observations, commands, order and physical transitions.

## Paired development visits

Training seeds 0 through 2 each have four development seeds, 6000 through
6011 in total. Every seed has eight independent 20-second visits per model
and update rule. Each visit starts with a fresh copy of the learner.

| Body | Sensors / motors | Reward conditions |
|---|---|---|
| Slide | 2 / 2 | Centered, shifted, reversal |
| Contact | 5 / 4 | Centered, shifted, reversal |
| Arm | 8 / 2 | Original lab reward |
| Tracker | 4 / 2 | Original lab reward |

Centered and native visits use the unchanged body reward. The shifted
condition draws each coordinate independently from {−0.45, +0.45} using
`[development seed, 612, sensors, motors]`. Reversal starts with the same
shift and negates both coordinates after 100 commands. The first changed
reward follows command 101. The choice at command 101 still sees the reward
from command 100. No context or optimizer reset occurs.

The [original visit loop](../../lab/continual/lifetime.py) holds each
command for 100 ms. It starts with eight random commands, explores at 15%
afterwards and plans two decisions ahead across 25 proposals. The same seed
reproduces the initial state, exploration and candidate draws. After the
learner sees different rewards its actions and trajectory can diverge.

Record the first five seconds, whole visit, second half, crash count,
seconds 10–15 and seconds 15–20. Compare the reversal with the fixed shift
over those last two windows. Improvement can also arise from arriving in a
favorable physical state. The paired controls help distinguish that effect
from adapting to a change in reward. The tests cover these particular
offsets and reward functions. They do not establish arbitrary goal inference.

[Three tests](../../lab/tests/test_continual_goals.py) check training
alignment, fixed offsets, outcome timing, matched commands and physical
readings under identical actions, and exact parity with the original visits
for unchanged tasks.

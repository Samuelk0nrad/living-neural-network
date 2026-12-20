# Does the learner discover what the body rewards?

The original generated tasks all rewarded bringing one or two readings close
to zero. A controller could do well by learning that convention once. This
[development test](protocol.md#is-the-objective-inferred-or-memorized)
changes which values earn the highest reward without moving the physical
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

## From predicted movement to a score

The [physical predictor](ports.md) estimates a normalized change d for
each wire. The [reward readout](../../lab/continual/value.py) evaluates
the resulting readings x, equal to the current readings plus 0.1 d.
With S sensors, use the same 24 features at each sensor i. The vector
p_i contains the last eight changes divided by 0.1 and clipped to [−4,4].
The motion readout uses a learned 8 by 24 matrix M. The simpler absolute
readout omits its term.

```text
h_i(x) = tanh(x_i a + b + p_i M)
f(x) = tanh((sum_i h_i(x) / sqrt(S)) u + c)
e = predicted change / 0.1 − measured change / 0.1
loss = mean(sqrt(1 + e^2) − 1) + 0.5 mean((predicted reward − real reward)^2)
```

The feature vectors a, b and u and scalar c are learned. Errors in f
also train the physical prediction d. All readouts use 3,745 dynamics
parameters at width 48. The absolute variant has 73 more, the motion
variant adds another 192. Two imagined steps use the same proposed command.
Each candidate is scored by its sum of predicted rewards. A new search
follows every real observation.

## Reward memory

The [temporary version](../../lab/continual/context.py) starts with
the absolute readout. It fits the residual errors on at most eight
recent pairs of **observed** readings and rewards. The current action's
outcome is excluded. Rows are padded at the beginning of a life.
The validity vector v marks complete past outcomes. For each past reading,
concatenate its S feature vectors, divide by the square root of 24 S
and multiply by the corresponding validity bit. These rows form Z.
The same concatenation and scaling for the query gives z.

```text
K = Z Z^T + v v^T + 0.01 I
alpha = solve(K, v * (r − f(X)))
predicted reward = f(x) + (Z z + v)^T alpha
```

The final scalar term fits an intercept. The identity term regularizes
the solve. The correction can take the estimate outside the real reward
range. The agent fits it once before comparing the proposals, using the
same real evidence for both imagined steps. Predicted outcomes never
become observed rewards. A constant permutation of the columns across
memory and query leaves the inner products invariant. Changing the number
of sensors or motors clears this history. A silent rewiring at the same
size can make recent evidence misleading.

Training differentiates through the linear solve with a second solve
against the query similarities. This lets the model learn features in
which the last few errors can inform its next prediction. The
[gradient tests](../../lab/tests/test_continual_context.py) check every
array with directional finite differences, query timing, the initial
zero adjustment and equality under wire permutations. The eight-sample
limit, penalty, optimizer and planning method remain engineering choices.

## Learned weighting and changes of units

The [weighting experiment](../../lab/continual/relevance.py) multiplies
each h_i in both the current query and the temporary regression by
`1 + tanh(tanh(p_i W + b_g) u_g)`. W is 8 by 24, and b_g and u_g each
contain 24 coefficients. Setting u_g to zero makes every multiplier
one before training. The learned function uses the motion of the
corresponding wire only. Its gradients include the paths through the
past observations, base predictions and query. The same gain applies
to a wire throughout one planning call.

The [alignment study](../../lab/continual/alignment.py) changes only the
assignment of these gains at inference. The [units study](../../lab/continual/units.py)
rescales readings only after computing the original reward labels. It
keeps one scale per wire for the duration of a trajectory. This affects
inputs and physical prediction targets. With a fixed normalization of
0.1, the relative magnitude of the prediction loss also changes. That
is a limitation of the comparison. See the [design](integration.md)
and [complete results](results.md) before interpreting the gains.

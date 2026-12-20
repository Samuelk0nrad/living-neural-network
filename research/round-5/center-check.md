# Does centering the motion scores help again?

The [centering experiment](balanced.md) included a control that assigned
weights from the recent motion of each wire. That control looked
promising when the network subtracted the average score across wires
before applying the final nonlinearity. We selected it after seeing
those results. This protocol specifies the replication before fitting
fresh models. Keep the two sets of results separate.

## What stays the same?

Use the existing [training and evaluation code](../../lab/continual/balanced.py)
for both versions of the motion model. Each wire supplies eight recent
changes. The network computes a score z for each wire using shared
weights. The original gain is `1 + tanh(z)`. The centered gain is
`1 + tanh(z − mean(z))`, with the mean taken over the wires of one
example. Keep the same 4,058 parameters and train every layer.

For each initialization from 200 through 205, match the starting weights,
generated trajectories, original sensor units, [varied goal labels](goals.md)
and minibatch order. Use the same four development families and four
training layouts, 4,096 episodes of 32 decisions and eight passes with
128 examples per minibatch. Each model gets 8,192 Adam updates at 0.002.
Keep every run. No rover or tether is used.

For each test, give the two models the same fresh body, exploration draws
and command proposals. Freeze the weights and keep updating the temporary
fit on the latest eight real outcomes. Each trial lasts 200 decisions at
100 ms each. Start with eight random commands and use 15% exploration
thereafter. The planner scores 25 proposed commands over two steps. The
two controllers can choose different commands and reach different states.

## Five replication comparisons

Each training initialization gets eight consecutive test seeds per
comparison. Generated tests use 27000–27047. Native tests use
27100–27147. Define every paired difference as centered minus original.

| Comparison | Reward used for the decision |
|---|---|
| Quarter-size extras | Decisions 101–200 with the three extra readings reduced to one quarter |
| Original units | Decisions 101–200 with unchanged readings |
| Random units | Decisions 101–200 with an independent log-uniform factor from 0.25 to 4 on each wire |
| Arm | Mean over all 200 decisions with the native reward |
| Tracker | Mean over all 200 decisions with the native reward |

Use five shuffled readings and three motors in the generated tasks.
The [unit transformations](../../lab/continual/units.py) preserve the
physical problem and reward for any fixed command sequence. The hidden
optimum reverses after decision 100. Average the four families within
each test seed before computing paired wins or initialization means.
For each native body use its own score without averaging across bodies.

Judge each of the five comparisons separately. Require a positive
mean paired difference and a positive mean difference in at least
five of the six independent training runs for that comparison to
replicate. Use unrounded values, count only strict wins, and report
the mean, wins out of 48 pairs and all six training-seed means. Call
the five-part result replicated only if every comparison passes.
This is a prespecified decision rule for simulated tasks. The 48 pairs
share six trained models per condition.

## What if other readings earn the reward?

Add a separate negative control called `reassigned` using the original
units. For each generated test seed, draw two different indices without
replacement from the five readings **before** the external shuffle.
Use an independent random stream `[seed, 754]`, sort the pair and keep
it fixed for the full visit. Each of the ten unordered pairs has the same
probability, including the usual pair. Retain every draw. Reuse the
same draw across the four families and both models for that seed.
Only the simulator can see the pair. Save its zero-based indices as
`reward_pair` in the reassigned trial record.

Keep the original initial state, forces, motors, displayed readings,
permutation, exploration draws, proposals and hidden target. The two
coordinates of the target are still independently −0.45 or +0.45, and
both flip after decision 100. Only the two readings used in the
[distance reward](goals.md) change. The training targets remain
unchanged. Check that the same sequence of commands produces identical
physical readings in both tests.

This breaks the usual association between goal offsets and reward.
Some selected signals describe velocity, position or actuator response.
Two readings can be coupled, and their requested values may be
unreachable together. Compare the controllers within each paired
problem. A loss of the advantage would be consistent with reliance on
the original task structure, but differences in reachability can also
affect the result. A positive effect alone cannot show that the learner
identified the true reward channels.

## Other checks

Report whole-visit native rewards for all five public bodies, including
the planar drone, cart with pole and quadcopter. Include zero motor
commands, crashes or falls per visit and the [gain statistics](balanced.md)
for the learned conditions. Give the reassigned comparison and the
three additional native bodies separately as descriptive results.
They cannot rescue a failed replication. Limit any transfer claim to
the tasks where the evidence supports it.

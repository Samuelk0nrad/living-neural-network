# Which improvements reach a different kind of robot?

## Decision before opening the test

We have repeatedly used robot arms, a drone and procedurally generated
bodies to develop methods. The tether has already served as a separate
test. We now reserve a different mechanism, a [two-wheel rover](rover.md).
It has to turn to travel sideways. Its heading, motor wiring and wheel
response are hidden. The same goal offsets can require different
commands. No example from this family enters any pretraining set.
There are no rover-specific changes to the learner or its planner.

Lock the comparisons below before running any controller on a rover.
Use fresh model seeds 170–175 and eight paired lives per seed, 24000–24047.
The first eight belong to 170, the next eight to 171 and so on. The
simulator changes initial conditions, drive parameters and wiring, not
the control objective. We test transfer of motion and adaptation to
different bodies. We cannot infer transfer to a different reward or to
real hardware from this experiment.

### Returning to a body

Each life follows A → B → A → C → B → A. Each visit takes 200 actions,
or 20 simulated seconds. Use three independently wired rovers with
simulation seeds s, s + 100000 and s + 200000. Only B has an extra
100 ms command delay. Pausing a rover preserves its complete state.
The learner continues without a reset, body identifier, switch signal
or access to simulator internals. At each return a private copy from
the last visit branches off for the first 50 decisions, starting from
the same physical state and using the same exploration draws. No
information flows from that branch back to the main learner.

1. **Learning through change.** Compare [one possible training switch](switch-training.md)
   against intact episodes for the 3,750-weight gated recurrent model.
   Use the original 4,096 episodes, six passes, 768 updates and two
   offset readings. Primary outcome is mean reward over the first 50
   decisions of the three returns with slow updates. This is the closest
   replication of the earlier result. Also compare frozen weights,
   the difference from a paused learner, full visits and first encounters.
2. **Learning the memory itself.** Compare [learned and fixed wire histories](integration.md)
   with switches during training. Use 4,096 episodes with four interface
   shapes and four source families, eight passes and 8,192 updates. The
   4,002-weight network and the 4,010-weight reference receive scalar
   reward after acting. Neither knows the goal formula. Use the same
   primary outcome and controls. The number of wires stays constant on
   the rover. The test addresses generalization to new dynamics.

For each pair run both slow and frozen weights. Keep the 25-command
grid for the known objective, the 25 sampled proposals for the learned
reward and the original two-step planners. For each interface include
zero commands and random commands as context. Do not rank the two
interfaces against each other. Their information and budgets differ.

### Starting on a new body

Use the same 48 individual A starts for each model, once with and once
without the extra command delay. All parameters, wiring, target and
exploration draws are identical within a delay pair. Use the original
two-step grid search with a known goal and frozen weights. The two
variants share a seed and never count as two independent replications.

3. **Prediction horizon.** Keep all four [training schedules](mixed-horizon.md).
   The primary contrast is four-step position training minus measured
   history on the delayed rover, averaged over 200 decisions. Report
   the ordinary rover separately and the average of both. If the
   predeclared two-arm rule nominates a mixed schedule, check its
   average over both rovers against each pure schedule. The rover
   cannot select a schedule.
4. **Generated experience.** Retain all seven [data sources](branches.md).
   The primary contrast is one-step model-generated alternatives minus
   replay on the delayed rover over the first 50 decisions. Also report
   the ordinary rover, the full visit and the comparison with extra
   replay. Only call this a benefit at equal optimizer cost if it also
   beats extra replay. The model generating the alternatives takes
   4,096 updates of its own.

Use the original data, optimizer and update counts in each comparison.
Match the eight opening actions, 15% further exploration and command
proposals across each set of models. Include a stationary and a random
reference on each variant. These references never train a controller.

## Reading the results

Report the paired gain for each training seed, mean reward, and the
number of strictly better lives and ties. Count a direction as supported
on this family when the mean gain is positive and at least five of the
six training seeds favor it. This is a practical replication rule.
Six seeds and several contrasts do not establish statistical significance.
Also check the absolute score against both simple controls. A smaller
loss than a weak comparator is insufficient evidence of useful control.

Report all four tests, including any null or reversed effects. Rerunning
for verification must reproduce the published trials. If these results
inform later development, the rover becomes a development family and
we will need another untouched test. No tuning on this family is part
of this round.

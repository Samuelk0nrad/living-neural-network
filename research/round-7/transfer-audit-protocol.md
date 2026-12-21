# Where does the advantage of a longer motion history disappear?

On [generated states](reached-states.md), reading 32 movements instead of
eight helped both short forecasts and sustained control. The same models
lost reward on [seven other bodies](motion.md). Repeat the matched command
test there. Separate errors in predicted sensor motion from errors in how
predicted readings translate into reward. This is a diagnostic on existing
development visits. No model selection, training or new test starts.

## Reproduce the actual visits

Use the four frozen long-visit models from the [motion study](./data/motion.json).
Compare 32 against eight within attention and within signed weighting.
Use fits 340–345, four starts per fit in order from 44000–44023, and the
same seven bodies. Test both immediate motors and 40 ms of real motor
delay using the existing delay wrapper. Run 250 commands of 80 ms with
the original alternating 19/21 radius-square menus. Require exact agreement
with every saved visit, including early and late scores, proposal counts
and crashes. Compare cumulative reward and failures over the first 128
commands (10.24 s), then the whole 20 s.

## Score every command on a private copy

The primary checkpoints follow **32 and 128 commands**, matching the
generated-world audit. Both happen to have 19 proposals in these visits.
Also record checks after 9 and 223 commands with 21 proposals, covering
an early partial history and later control. Time and menu size differ
together. Keep both additional checks separate from the primary score.

At each checkpoint, let all four observers see the driver's completed
history, current readings and identical menu. Require the driver's restored
choice to agree with its real command. Compare each proposal held twice
from an exact copy of the physical state, pending motor request and random
streams. The true score is the mean of the two 80 ms rewards. Each reward
averages four 20 ms physics ticks. Preserve any target switches, crashes,
downtime and automatic resets. Every controller retains its own history
limit and the latest eight rewards. No branch outcome enters a live choice.

Measure [full-menu regret, rank agreement and errors relative to zero](command-audit-protocol.md#how-to-read-the-measurements).
Keep menus with identical rewards in the primary mean. Count them, count
histories with a failure in the preceding 32 commands or shorter available
prefix, and flag menus where at least one branch fails. Failures are the
body's recorded crash or fall events. A past event does not identify a
specific relaunch tick. Also report regret on non-flat menus without either
failure flag as a sensitivity check, giving its sample size.

## Which part of the prediction changed?

All the following scores are calculated **offline** on these exact
transitions. No controller receives substituted goals or outcomes.

1. **Exchange motion forecasts.** Each model predicts two sets of sensor
   readings, one for each endpoint, across the entire menu. Apply the
   eight- and 32-history reward readouts to each set within the same model
   family. Each readout retains its own correction fitted to the same
   eight real outcomes. Let *C(i,j)* be true menu regret using movement
   forecasts from *i* and the readout from *j*. The motion contribution is
   the mean difference *C(32,j) − C(8,j)* over both readouts. The readout
   contribution averages *C(i,32) − C(i,8)* over both motion predictions.
   Together they equal the observed change in regret. These are arithmetic
   contrasts. Both parts trained together and may interact.
2. **Supply measured endpoints to the frozen readout.** Compare its
   ranking with the actual reward using the true future readings offline.
   This removes sensor prediction error from that scoring pass. Visible
   endpoints may omit information about within-interval motion, hidden
   variables and resets. This is neither a usable policy nor an upper
   bound on performance.
3. **Use a known endpoint score.** Select four fixed pairs of distinct
   anonymous wires per body and start, drawing each pair independently.
   Draw a fixed target for each pair uniformly in [−0.55, 0.55]². Evaluate
   the [generated distance score](../../lab/continual/goals.py) directly
   on both predicted and measured endpoints. Compute regret and the cost
   of a random choice in these alternate objectives. Both sides use the
   exact same mapping. These wires may be unrelated to the native task or
   nearly constant. Compare only within the alternate objective. Repeat
   across the same four draws for every driver, observer, time and delay.
4. **Replan under a common controller.** Try each observer's preferred
   command once under native rewards. Give the same frozen Original model
   the true prefix and the resulting observation. Let it replan for nine
   more commands with matched menus. Compare mean 160 ms and 800 ms reward,
   including the first command. Report possible failures. The result is
   conditional on this continuation policy.

## How to compare the outcomes

Within each fit and timing average four starts, the four driver paths,
the two primary checkpoints and seven bodies equally. Compare six
paired fits. Report primary effects by body and by history source.
For the sensitivity check pool eligible menus within each fit, then
give each represented fit equal weight. No result can qualify a model.

If motion dominates and proxy choices also degrade, test more varied
motor and sensor dynamics in pretraining. If measured endpoints still
give poor native choices, test feedback with within-step averaging and
discontinuities. If the short advantage survives on actual states, test
longer replanned outcomes or failure avoidance before changing the model.
These checks use the same seven bodies that exposed the reversal.
They cannot establish a unique training cause or fresh generalization.

The planned cost is 1,344 visits with 336,000 live decisions, 5,376
checkpoints, 215,040 branch intervals for the complete menus and up
to 193,536 continuation decisions. Use four CPU workers at most.

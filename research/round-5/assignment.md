# Which signal weights actually matter?

The [relative weighting replication](center-check.md) found an advantage on
the tracker and arm. In the [first recorded tracker decision](./data/centered-decision.json),
two camera readings received weights near two and the two velocity
readings received weights near zero. We chose the question after seeing
this example. Check the original eight visits descriptively, then use
six new fits for the comparison below. No new rule enters the controller.

## Plan before running the comparisons

Train only the centered motion model using the [same pretraining](balanced.md).
Use initializations 250 through 255 and eight paired test seeds per fit,
32000 through 32047. Each gets the tracker and arm. Use every fit, the
same pretraining mix, 4,058 weights and 8,192 updates. Hold all weights
fixed during evaluation. Replay the same starting states, wiring,
exploration and 25 proposed actions on four independent copies per visit.
Keep the two-step planner and refit the reward correction on the latest
eight outcomes for every plan. Each 20-second visit has 200 decisions.

Change only the gains computed from the sensor history, before both
fitting the temporary correction and scoring hypothetical readings.

| Intervention | Operation |
|---|---|
| Aligned | Apply the learned gain to its own signal each time. |
| Mean | Give each signal the mean gain for this decision, preserving the total. |
| Rotated | Move the gains one slot around the shuffled array, preserving their distribution. |
| First | Keep the gains from the first planning call throughout this visit. |

The primary question is whether assigning different gains to the right
wires helps. For each body require higher mean whole-visit reward for
aligned than **both** rotated and mean, with a difference in the same
direction in at least five of the six training-seed means for each
contrast. Separately compare aligned with first to test the value of
recomputing gains. Include wins, ties, individual seed means, first five
seconds and last ten seconds. These are closed-loop comparisons. Future
histories may diverge as soon as the chosen commands differ.

After each unmodified visit, decode the two target-offset wires from
the simulator's permutation for analysis only. On the tracker the other
two wires measure speed. On the arm six other wires describe the joints.
Report average gain per wire within each group and the fraction of plans
where **both** target gains exceed every other gain. Count ties as failures.
Weight visits equally. High weights are not proof that the learner knows
what these wires mean. Randomly moving the weights can hurt a controller
that uses a reliable shortcut. No body labels or sensor positions are
available to its gain function.

The exploratory rerun uses the archived seed 200 on tracker seeds
27100–27107 and verifies the unmodified scores against the original
records. It stays out of the six-fit comparison.

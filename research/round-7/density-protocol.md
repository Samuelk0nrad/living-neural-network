# Can the model learn to combine readings from different numbers of sensors?

[Repeating every sensor](redundancy.md) four times changed 317 of
1,310 decisions outside ties. The motion predictions were effectively
unchanged. Rescaling the initial reward prediction reproduced the
changes, including the subsequent effect on how much the controller
trusts recent observations. That exceeded the one-in-ten threshold
in the [diagnostic plan](redundancy-protocol.md).

The new question is whether changing how this **existing** reward
estimate learns helps whole visits. More wires can convey genuinely
different evidence. Exact replication is one test case and cannot
settle how much to trust a real sensor.

## Change only the normalization of the initial reward estimate

Inside the initial prediction the model sums 24 learned features over S
sensors. Divide those sums by S raised to a power p, before projecting
to a scalar and adding the intercept. Fit every part of the controller
together from scratch. Make exactly the same change during training
and when acting. Keep the existing normalization of the temporary
reward fit, centered gain function, planning and feedback rule.

| Rule | Power | Added weights |
| --- | --- | ---: |
| Square root | Fixed at 0.5, the current calculation | 0 |
| Mean | Fixed at 1 | 0 |
| Scalar | A single number learned from the full training objective | 1 |
| Features | A number learned for each of the 24 features | 24 |

Initialize every learned power at 0.5. Use no clipping, additional loss
or special learning rate. A learned exponent is free to depart from
replication invariance. Compare powers and control on exactly the
same examples. The [mathematical note](channel-density.md) explains
why the mean has a special property and the assumptions that limit it.

## Vary how many related readings the model sees

Use the four original training layouts with 1, 2, 4 and 6 sensors.
Also train on a set with 1, 2, 12 and 36 sensors. Retain the same
original channels, targets, rewards, motor counts, motor requests and
delays. Additional sensors are normalized, random linear combinations
of the visible readings. Draw a new map for each episode, keeping it
fixed across that episode's history and forked outcomes. Shuffle the
combined readings. No other change to the simulated dynamics. These
additional readings are correlated and contain no extra information.
They can change the relative weight given to different tasks by the
training loss. They do not duplicate any particular evaluation body.

Cross both sensor sets with all four rules and the three small
predictors from [the GPU comparison](scale-protocol.md). Each uses
Adaptive 8/16. Use the same 32,768 generated episodes, 8,192 updates,
batch size 256, passes, rate, training seeds and 24 development starts.
This gives 126 new fits and 18 existing square-root controls. Verify
the earlier weights, data and measured visits. Measure all settings,
including failures. Do not select by training error or the learned
power itself.

## Decide once

Use the [same three-reference rule](physics-protocol.md). Each new
setting must improve both timing means with at least four of six
positive pairs at each timing, and retain a positive combined advantage
after omitting any one body. Require this against both CPU references
and the original-layout square-root GPU control of the same movement
type. Prefer fewer consistent losses, fewer failure types with higher
ordinary totals, a higher worst timing gain across these comparisons
and finally case name. To attribute an improvement specifically to
normalization, also require a win by these criteria against the
square-root rule on the **same** sensor set. To attribute one to the
expanded sensor set, compare the same rule and movement model on
both sets. These additional comparisons are diagnostics.

If a new setting qualifies, first record the choice in Git, then
retrain on seeds 720–731. Evaluate on starts 100000–100095, eight per
fit, including the other four bodies, goal changes, unannounced
changes to motor responses and timing. Apply the same [independent
checks](scale-protocol.md) against all three references. Use 20,000
paired resamples of twelve complete fits with `default_rng(7322)`.
Do not pick a saved file from this comparison. With no qualifier, the
previous recommendation stands.

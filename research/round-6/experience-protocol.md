# Which examples should the two-step predictor learn from?

21 December 2026. A [comparison of possible futures](averaged.md)
showed better choices on the cart and quadcopter when a simulator
could look further ahead. The same signal was weaker on the worlds
we use to train. We will keep both short forecasts and test three
assumptions about the examples the model learns from. Some training
may start in parallel with writing this plan. No variant is scored on
a test body before the plan is recorded.

## Change one assumption at a time

All studies reuse the shared 4,058 weights, 4,096 generated episodes
per fit, 8,192 updates, half of motors delayed by 40 ms across training
episodes, and the same [80 ms planner](control.md). All use anonymous
observations and commands and the same scalar feedback. Only the
generated training experience changes.

1. **Disturbance training.** In half the episodes a field renews its
   origin every 11–25 physics ticks, independent of the training forks.
   Place the new origin 0.06 units either side of the current driven
   position along the chosen axis. Try the ordinary hill, steep hill
   and steep well of the [earlier instability study](instability.md).
   The last two use opposite forces and the same events.
2. **Reward shape.** Transform every reward in an episode consistently,
   including the observed prefix and both alternatives. With balanced
   signs `s` use `r + s a (1 − r²)` for `a` of 0.225 and 0.45.
   Compare `r + s a r (1 − r²)` at 0.45, which also preserves zero.
   All three preserve ordering, range and mean over the two signs.
3. **Second action.** The current objective measures the same action
   twice against two zero commands. In each copy change the second
   command to the same new uniform draw, or to zero. A third setting
   uses a common random command at half the forks within each episode
   and keeps the existing repeated commands at the other half. Train on
   the actual commands used for the second prediction. Keep the planner
   unchanged.

## Screening and confirmation

Use the [previous rule](selection-protocol.md#which-new-recipes-warrant-an-independent-training-comparison)
and [selection code](../../lab/continual/refinement_choice.py) on
these nine new settings. Confirm each study's reference reproduces
the previous 340–345 files and outcomes on 44000–44023. Require
positive mean gains at both ordinary and 40 ms timing with at least
four improvements out of six at **each** timing. The average across
both timings must stay positive after omitting any one primary body.
Rank by fewest consistent ordinary losses, then fewest increased types
of ordinary failures, then largest smaller gain. Break ties by study
and setting names in alphabetical order. If nothing qualifies stop
without a fresh comparison.

Otherwise record one choice before training twelve fresh pairs at
540–551 with eight starts each from 72000–72095. Use the same
[full confirmation design and decision](motion-protocol.md#confirm-on-fresh-fits-and-a-new-body)
as in the motion test with all eleven bodies and `default_rng(620)`
for resampling. The wheel is now a known test. No test mechanism
becomes a training example. The comparison is against the same
80 ms training recipe and ordinary eight-outcome reward history.
A failure ends the study. Keep the individual file comparisons
separate.

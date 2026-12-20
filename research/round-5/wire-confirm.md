# Does the improvement in the combined model repeat?

The [first comparison](wire-path.md) trained a 4,002-weight network
on a mixture of one-step and four-step forecasts. It gained 0.096 in
early return reward on lab bodies and 0.163 on generated bodies with
slow updates. The mean drone crash count went from 23.75 to 23.46.
The change passed our development rule, but the result comes from
just 24 lives per route. We want an independent estimate before
deciding which training recipe to keep.

## Checks fixed before fitting

Use six new initializations, 230–235. For each, fit **measured history**
and **even mix** with the exact aligned switch generator, initialization,
optimizer, objective and update schedule from the original test. Score
eight new paired lives per training seed using 30000–30047 on the lab
route and 30100–30147 on the generated route. Keep the two-step planner,
slow and frozen controls, zero commands, 20-second visits and private
paused learner. No evaluation trajectory is reused for training. Neither
the tether nor the rover is part of this test. The route families are
familiar. This checks replication across new seeds.

Keep the development rule unchanged. With slow updates, require higher
mean early return reward and at least five of the six training runs
favoring the mix on **each** route, and no increase in mean drone crashes
across a full life. Show each part separately. A failure on one condition
is a failure of the joint rule. A lower mean crash count still requires
comparison to zero commands. No result here establishes safe control.

Report the two frozen comparisons, full returns, first encounters and
differences from the paused learner. If absolute control improves while
the paused copy's advantage grows, describe that as better control and
a remaining memory cost. Starting a return near the target can raise
early reward without recovering any lost skill.

Archive the mixed model from the first initialization, 230, regardless
of its score. This is a research example, with its own training recipe
and the existing flexible recurrent architecture. Keep the previous
models and live viewer unchanged.

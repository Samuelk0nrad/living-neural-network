# Which first command beats zero?

21 December 2026. A diagnostic to prioritize the next experiment.
The [four-future test](averaged.md) missed its rule. We kept both
short forecasts. The [nine training changes](experience-choice.md)
also failed the common development screen. Do not select or train a
controller on these new measurements.

## Why ask a separate question?

A planner picks a winner from about twenty proposals. Much of the
pretraining signal instead compares one **uniformly random** command to
zero. Looking back at the four sequences from the previous test,
we tried choosing independently between each nonzero proposal and
zero. We scored on one sequence at a time using the other three.
Choosing by a simple equal mix of measured short and longer rewards
reduced the cost of wrong choices by about 33% on the seven bodies
and 6% on the four generated families versus using the short rewards
alone. This was exploratory. The proposals were scaled, all commands
were immediate, and one model supplied the future choices.

## A fresh test of the idea

Use 64 starts 74000–74063 for all seven main bodies and the four
generated families with center feedback. Evaluate ordinary and 40 ms
delayed motors separately. Each starts from the same world and has
the same random draws in both timing conditions, though the history
can diverge. Complete ordinary fit 460 visits and take the same eight
[snapshots](replanning-protocol.md) per visit, including resets.

At each snapshot pair zero with a fresh uniform command, independent
of both the past and the future menus. For the random command minus
zero measure three differences in mean reward.

1. Short uses two repetitions, over 160 ms.
2. Long forces the command only once. Fit 460 replans for 14 more
   decisions based on the new observations in each copy. Average the
   1.20 second score over three sequences of future menus, adding
   two, three and four million to the seed. Compare one sequence
   separately to estimate the benefit of averaging.
3. Mixed uses the arithmetic mean of Short and Long.

Choose the random command only if the measured difference exceeds
1e-12. For the actual comparison, force just that first command,
then evaluate on a **different** sequence with one million added to
the seed. Fit 460 or 341 controls the remainder of the 1.20 seconds.
Share the future options across branches. Never share measurements.

## What counts as a useful result?

For a measured difference `d` on the new sequence, the loss from a
choice is `max(d, 0)` if we choose zero, or `max(−d, 0)` if we choose
the other command. Lower is better. Average over all states, weighting
each body equally within its group. Estimate descriptive 95% intervals
for the reduction in loss versus Short with 10,000 resamples of the
64 starting seeds, keeping all bodies and states paired (`default_rng(621)`).

Prefer testing the mixed signal in the next training experiment only
if it reduces average loss over Short for both groups, at both timings,
with both continuations. Report all eight differences and intervals.
A positive result does not imply the same gain can be learned. The
states here are from a trained controller. Our pretraining currently
uses random action histories, more wiring layouts and a broader mix
of goals. Keep the two-step predictor and all reported decisions fixed.

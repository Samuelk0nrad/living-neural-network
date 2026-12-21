# Can a faster control loop improve transfer at the same proposal budget?

21 December 2026. Locked before training initializations 420–431.
This is a new experiment after [practice](practice-protocol.md).
Only the following comparison can change the main controller.

## Decision before testing

Compare the existing [immediate planner](planning.md) with the same
4,058 weights trained from scratch at a shorter time interval. Pair
the initial weights, generated worlds, random command streams and
the optimizer schedule. Preserve the two-step objective, eight
observations of context, goal relabeling and calibration. Both use
8,192 updates on 4,096 episodes. Neither model receives a clock,
body label or the simulator state. No additional practice or cost.

- **80 ms.** Train on four physics ticks per command, predict two
  steps (160 ms), update every four ticks. Alternate 19 and 21 options
  per decision, always zero plus opposite pairs. 250 decisions.
- **100 ms.** Train on five ticks, predict two steps (200 ms),
  update every five ticks with the original 25 options. 200 decisions.

Each controller evaluates 5,000 options in 20 simulated seconds. We
match the directions of the shared proposal pairs at common start
times. The rest of the draws are independent across time. More
decisions require more overhead. This matches the number of proposals
and the duration of a visit, not wall time. The 80 ms model sees 20%
less physical time per training example, history and forecast.

We chose this setting on the [six selection runs](./data/interval-selection.json)
against the [immediate reference](./data/adaptation-selection.json).
All six improved, the mean gain was +0.0482 and failures changed by
−5, −46 and 0 on the planar drone, cart and quadcopter. The gain
depended on the interval and menu size. See [the full screen](command-interval.md).

## Paired measurements

Use eight seeds per initialization starting at `52000 + 8 × (init − 420)`.
Use the first fit and first seed for illustrations. Reset the context
between visits. Freeze the trained weights. Retain all failures.

1. Compare mean reward on the same seven bodies as before. Report the
   tray and crane separately. Count every planar crash, cart fall and
   quad crash. Score the full 1,000 ticks equally.
2. Hold out a **40 ms delay across all nine bodies**. The first two
   ticks receive zeros. Every subsequent tick receives the command
   selected two ticks earlier. The agent observes the result of its
   own requested command, without a delay indicator. Report the same
   seven-body average, each body and failures separately. This tests
   an unseen timing shift on familiar test mechanisms. The rover has
   been tested with a full decision of latency in an earlier round.
3. Reuse the [changed goals and sign switches](practice-protocol.md).
   Score generated tasks on every physics tick in the last ten seconds.
   Only feedback at the end of each command is visible to the agent.
   Both target reversals and motor sign flips take effect at 10 s.
   For motor flips report the next 2 s and 10 s, plus the same windows
   on unchanged motors for the arm, tracker and rover.
4. On the nine ordinary bodies also test both mismatches of training
   and control rates, the faster model with all 25 proposals (6,250
   options), and zero commands. These secondary controls cannot win
   this comparison. Zero commands use the original 100 ms grouping.

## Adoption

Report paired wins and per-fit changes, with descriptive 95% intervals
from 20,000 resampled blocks of 12 fits, using `default_rng(609)`.
Consistency requires a mean change of the same sign as at least 10
of the 12 changes. Adopt the faster model only with a consistent gain
on the primary seven-body mean, **no increase** in any of the three
ordinary failure totals, and no consistent losses on any of the nine
ordinary bodies, the delayed seven-body mean, ring, ring benefit,
reversal, moving score, moving benefit or either motor reversal window.
The delayed task is a stress test. Report delayed failures irrespective
of the adoption decision. Keep this study separate from the previous
three and preserve the original results even if a candidate fails.

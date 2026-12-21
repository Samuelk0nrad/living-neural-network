# Does longer history still help on states a controller reaches?

The [motion audit](motion-command.md) found a reversal. Reading 32
movements instead of eight improved local command choices after random
and repeated commands. The same change hurt [closed-loop reward](motion.md)
on seven other simulated bodies. This follow-up tests whether the pattern
changes when the controller itself chooses the past commands. Use generated
worlds only. This is exploratory and cannot change the selection decision.

## What stays matched

Use the frozen long-visit attention and signed models with eight or 32
movements, always comparing 32 against eight within the same method.
Verify all checkpoints against the [saved development fits](./data/motion.json).
Each estimator still uses eight reward outcomes. No weight updates.

Pair fits 340–345 with generator seeds 84000–84005 in order. Take the
first two of eight starts from each of four layouts and four families
in the [command audit](command-audit-protocol.md). That gives 32 starts
per fit. Repeat each with 0 and 40 ms motor delay from the start. Give
both timings identical initial conditions, wiring, hidden independent
target, sensor order and proposal menus. Use the original uncentered
readings. A target from a previously reached state could itself change
with the policy. Keep it independent and constant throughout.

Run **128 commands of 80 ms**. At 32 and 128 completed commands, query
the exact earlier audit menu for that start. The first start gets 19
candidates, the second 21. Elsewhere use fresh alternating 19/21 menus
with the same zero, opposite pairs and radius-square transformation.
Share these menus at each time across drivers. At 32 the driver's chosen
command also starts its next real interval. At 128 end the live path
before applying the queried command.

## Which histories matter?

1. Reproduce the earlier independent uniform and four-step repeated
   command paths on this subset. The old records contain means across
   eight starts, so regenerate the paths and verify the subset directly.
2. Select uniformly from each live menu, including zero, independently
   of the feedback. This keeps candidate support while removing planning.
3. Give each of the four controllers its own path from the same start.
   At each fork, let **all four** read the same completed transitions
   and rank the same menu. Use each estimator's own history limit.
4. Replay each driver's exact requests from the same initial conditions,
   shuffling time separately within commands 1–32 and 33–128. This keeps
   the full multiset of requested vectors at both checkpoints. These
   offline replays need not follow the original menu at each instant.
   They diagnose dependence on order and the states it creates. They
   supply no information to the live controller.

Record the mean reward over each real prefix and the recent command
power and mean squared change between successive requests on its last
32 steps. Check whether a controller generates a narrow or persistent
sequence. Power and changes alone cannot quantify identification quality.

## Which action was actually better?

For **every** history, measure each proposal on a fresh copy including
the request still in flight. Under delay that request remains active for
the first 40 ms. Use the [same two-step scoring rules](command-audit-protocol.md#how-to-read-the-measurements).
The primary comparison is the change in regret after holding a command
for 160 ms. Include rank agreement, motion and reward gap errors versus
zero and the cost of choosing randomly. Compare raw regret with the
available reward spread. Near a goal all commands may earn similar scores.

On the four controller paths also compare the proposals each predictor
actually prefers. Measure reward after **one** 80 ms command. Then use
the same frozen Original controller for nine further decisions on each
private branch. Give it the real prefix, the new outcome, matched future
menus and its own subsequent feedback. Compare mean reward at 160 ms
and 800 ms including the initial command. This isolates differences
between the initial choices under one common continuation. It does not
give either predictor credit for its own later policy. A continuation
can itself favor certain states.

For each timing report actual 128-command reward, regret on each source
of histories and continuation differences. Average starts, checkpoints
and the four live sources equally before comparing six paired fits.
Keep individual live sources separate as a check. A fork has four
scorers but only one physical history. Count wins by fit. These seeds
and command menus were used before and do not provide fresh confirmation.

## How to interpret a reversal

- If the advantage disappears only after policy choices, vary command
  correlations and policy-generated histories in pretraining at fixed
  example and update counts. Compare with the shuffled control.
- If held-command choices improve but common continuation gets worse,
  measure matched replanned targets during training and compare them
  with the existing held-command objective.
- If both still improve, examine states from the seven tested bodies in
  a separate study. A difference in transfer, longer trajectories or
  interacting policy choices remains possible.

State visitation, feedback and command order are coupled. The matched
fork isolates the initial choice on a given prefix. It cannot identify
a unique cause of the earlier closed-loop result.

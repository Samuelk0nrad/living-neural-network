# Does practice in states chosen by the model help?

21 December 2026. Locked before training fits 400–411 or running any
controller on the new suspended load. This is a separate study after
[training](protocol.md) and [planning](planning-protocol.md).

## One candidate

Train the [selected network](choice.md) and let it plan immediately.
Use its frozen copy to control 1,024 new synthetic worlds for 32 steps.
At each fourth step fork the current state and measure two-step outcomes
under a fresh random command and under zero. Continue the main trajectory
with the planner's actual choice. Train the original 4,058 parameters
on these pairs for **one** collection round, two passes, batches of 32,
512 extra updates with a fresh Adam optimizer at 0.0005. Keep the
two-step objective, goals, calibration and live planner unchanged.

On the [six selection fits](./data/adaptation-selection.json) this gained
0.0243 with all six averages higher, two fewer planar crashes, two fewer
cart falls and seven fewer quad crashes. Ring, feedback benefit and
reversal means improved. The planar reward change was slightly negative.
Training on chosen rather than independent probe actions lost 0.0287.
A second collection round gained 0.0356 but added two planar crashes.
Using random histories with the exact probes gained 0.0327 in round
one, with nine additional planar crashes and three lower changed-goal
scores. An error-dependent command cost reduced all three failure counts
on selection, but hurt the reaching arm. These exploratory choices come
from development. We favor one collection round because it is cheap,
uses an unchanged live controller, and preserved the changed-goal and
failure measures on selection.

## Paired comparisons

- **Practice** is the candidate above. **Base** is its exact starting
  checkpoint with no additional training. These two determine whether
  to adopt practice.
- **Matched** is the most important scientific control. Start from the
  same checkpoint and use the exact same generated worlds, goals,
  alternative commands, two-step forecasts, 512 updates and shuffle
  order. Reach each prefix using independent uniform random commands.
  Only the trajectory providing the starting state and context differs.
  Compare practice with matched to test the specific value of visiting
  states chosen by the model. The same number of examples and optimizer
  updates does not imply equal computational cost.
- **Random** uses the original random path command against zero on
  those random histories. This controls for ordinary extra training.
- **Cautious** uses the base with the `relJoint-5` cost fit on generated
  examples from development. Its coefficient is fixed by the
  [selection run](./data/scale-selection.json). It is a secondary
  test of failure counts and costs elsewhere.
- **Neutral** sends zero on all wires. Run on all nine mechanisms.
  No other alternative can replace the default on this test.

## Measurements and decision

For each of 12 new initializations, use eight visit seeds starting at
`50000 + 8 × (init − 400)`. Reserve initialization 400 for display.
Each mechanism gets the same start, random wiring, physics and candidate
sequence across methods. Keep 200 decisions at 100 ms per decision,
25 candidates, horizon two and no random overrides. Empty the history
at the start of each visit. Freeze all network weights during evaluation.

1. The primary metric remains mean reward on the same seven bodies.
   Keep the tray and [new crane](../../lab/continual/crane.py) separate.
   The crane has one anonymous trolley motor, five unlabeled readings
   and a passive swinging load. It pays for bringing that load to the
   target. No crane trajectories enter training or selection.
2. Count total planar crashes, cart falls and quad crashes separately.
   Preserve downtime and include every decision.
3. Keep the [last study's](planning-protocol.md) ring, feedback benefit,
   reversal, hidden moving goal and moving feedback benefit. Also flip
   motor signs silently at decision 101 on the reaching arm, tracker
   and rover. Average those three rewards equally over decisions
   101–120 and 101–200. Keep each window as its own measure. These
   are absolute scores after reversal. Check the same windows without
   reversal before drawing conclusions about recovery.
4. Require the average and at least 10 of 12 paired training-run
   differences to be positive for a consistent benefit, negative for
   a consistent decline. Report trial wins and 95% descriptive
   intervals from 20,000 resampled blocks of 12 fits, using
   `default_rng(608)`. Score simulated control, with no claims about
   transfer to hardware or lifelong retention.

Adopt practice only with a consistent primary improvement over base, no
increase in any of the three failure totals and no consistent decline on
any of the nine bodies, the five changed-goal measures or either switched
motor window. Only attribute improvement to **where the model practiced**
if the primary score also consistently beats matched. A gain over base
alone cannot answer that question. Keep the previous two studies intact.

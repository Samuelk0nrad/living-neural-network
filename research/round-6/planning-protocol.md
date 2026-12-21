# Does the model need forced exploration?

21 December 2026. Locked before training fits 380–391. This is a new
test after the [primary comparison](protocol.md). Its results cannot
change the earlier comparison or the choice of network.

## Reason to test this

An [exploratory replay](exploration-cost.md) of earlier visits found
that forcing random motor commands sometimes wastes useful experience.
On development and selection seeds we also tried opening moves,
different override rates, averaging proposals, ensembles and perturbing
the temporary reward fit. One random opening move scored higher on
selection than no overrides. We choose **no overrides** for this one
test because it removes the whole schedule, with no new constant or
special first move. We will not try a second setting on these seeds.

## What changes

Train the [selected transfer model](choice.md) once per initialization.
Reuse its exact weights and fixed calibration for both policies on every
body. Run a fresh 20-second visit, with empty context, for each policy.

- **Scheduled** forces random commands on decisions 1–8 and with
  probability 0.15 thereafter. This is the original test condition.
- **Immediate** plans from the first observation on all 200 decisions.
  The random set of 25 candidates at each decision stays identical.
  This costs more forecasts. No future measurements enter the planner.
- **Neutral** sends zeros on the eight physical bodies, for context.

Use training seeds 380–391. Give each fit eight visit seeds starting
at `48000 + 8 × (init − 380)`. Keep initialization 380 as the example
independent of how it does. Keep the two 100 ms prediction steps and
all other [evaluation details](protocol.md) unchanged.

## Measurements and decision

Keep the seven-body reward as primary. Report the tray separately.
It is now a familiar body. Reuse the ring score, benefit of correct
ring feedback and reward after reversal, over the final 100 decisions.

Add one new transfer question. On a tethered body (`cable`, excluded
from pretraining) with five readings and three motors, can the controller
follow a **continuously moving hidden goal**? Earlier studies used the
mechanism with other goals. The target moves in the first two readings
on a circle of radius 0.45. Sample a uniform phase, a random direction
and a uniform angular speed of 0.4–1.2 radians per second for each seed.
Use the ordinary distance reward after each command. On a matched visit
give the learner only center feedback. Score both against the moving
goal in the last ten seconds. Report both the true-feedback score and
its advantage over the mismatched feedback. Neither visit exposes the
target, speed, direction or clock to the learner.

Adopt immediate planning only if **all** conditions hold against scheduled.

- Mean reward over the original seven improves overall and in at least
  10 of the 12 fitted pairs.
- No increase in total failures on the cart, planar drone or quadcopter,
  counted separately.
- No consistent decline on any of the eight bodies, ring, ring feedback
  benefit, reversal, moving goal or moving feedback benefit. A decline
  is consistent if the mean difference is negative both overall and
  for at least 10 of the 12 fits.

Report strictly positive paired wins. Use 20,000 bootstrap samples of 12
whole fits with replacement, NumPy `default_rng(606)`, and report the
2.5th and 97.5th percentiles. These are descriptive intervals. See
[the runner](../../lab/continual/planning_check.py).

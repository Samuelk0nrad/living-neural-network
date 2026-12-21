# Can the network learn the movement caused by a command?

21 December 2026. Recorded after the first development runs and
before reading the six-fit selection results. The [rover audit](rover.md)
found that even a perfect scoring formula left most of the regret
during approach. Replacing only the predicted displacement caused
by an action removed most of it. This motivates a training change
that uses no rover data or privileged input.

## What changes during learning?

Use the [current 80 ms recipe](control.md) with the same 4,058
parameters, 4,096 generated episodes and 8,192 updates. In each
pair of simulated futures we already have measured movement after
a command and after zero. The [existing loss](rank-training.md)
fits movement and reward at both endpoints plus the difference
between mean rewards. Add a penalty for the difference between
**movements** at 80 and 160 ms. Use each endpoint's accumulated
displacement from the common start. Apply it to every sensor.

Write e for half the error on command minus neutral motion in units
of 0.1. The extra loss is the mean of `weight × (sqrt(1 + e²) − 1)`.
The [implementation](../../lab/continual/motion_study.py) compares
three ways to choose the weight.

- **Fixed** uses a coefficient of 1, 4, 16, 64 or 256.
- **Quiet** divides 1, 4 or 16 by 0.1 plus mean squared movement
  over the last two observed transitions in the clipped history.
- **Small** divides 1, 4 or 16 by 0.1 plus the mean square of the
  true half difference between the two branches at each endpoint,
  in the same units. This uses a label only while training.

Use the current model as the reference. All methods use the same
training episodes and optimizer schedule. At evaluation every
method has the same inputs, calibration, action proposals and
planning horizon. Any difference must come from the fitted weights.

## Choose a candidate

The exploratory runs used 330–332 and the [standard development
visits](search.md). We also tested changing the physics on these
three starts. All six changes reduced the delayed score. Leave
those changes out of the following comparison.

All eleven objectives enter a second comparison using 340–345
and 44000–44023. It is running as this plan is written. Score
ordinary and 40 ms conditions on the seven main bodies, both
equally weighted. Include the same changed-goal tests as in the
[command selection](control-protocol.md). Exclude a setting unless
the two mean gains are positive and the equally weighted gain
is positive in at least four of six training pairs. If none pass,
stop at selection.

Among eligible settings, prefer in order

1. Fewest consistent ordinary losses on the seven bodies, ring,
   ring benefit, reversal, moving goal and moving benefit. Require
   a negative mean and at least five negative fit differences to
   count a loss.
2. Fewest types of ordinary failures with an increased total
   (planar, cart and quad).
3. Largest smaller gain of the two conditions. Break exact ties by
   the order above.

## Confirm on fresh fits and a new body

Reserve 480–491, with eight starts per fit from 60000–60095.
The first fit and first start are for illustration. Match every
initialization, episode, menu and starting condition between
the one selected objective and the current 80 ms controller.
Compare both to zero commands. No data from evaluation bodies
enters training. Keep the 7-body average separate from tray,
crane, tanks and one new test, **an inverted pendulum with a
reaction wheel**. In the new body one motor accelerates the
wheel. Its reaction torque can keep the arm upright. Score cosine
of the arm's displacement from upright. No automatic reset.
The new body stays out of all selection runs.

Use immediate motors and 40 ms extra delay for the main conditions.
Also evaluate 60 ms from the start and added without notice ten
seconds in. Compare the last ten seconds to an unchanged visit.
Use the same goal, moving goal and hidden motor reversal tests as
the [previous confirmation](control-protocol.md). Measure the
tanks after the target swap separately. Report descriptive 95%
intervals from 20,000 paired resamples of the 12 whole training
runs, `default_rng(616)`. Keep all outcomes, including failures.

Apply the same decision rule against the **current 80 ms controller**.
Require a positive mean and at least ten positive fits of twelve for
ordinary and delayed scores separately, no increase in any ordinary
failure total and no consistent losses in the prior study's checks
or on the new pendulum. A consistent loss requires a negative mean
and at least ten negative fit differences. Keep the current release
if any condition fails. A gain in one mechanism or a lower forecast
error alone cannot change that decision.

# Can training at the planning horizon improve transfer?

The [centered model](center-check.md) predicts the reward for two
successive commands when it chooses an action. Its original training
gave it the true history before every forecast. Does making it use its
own predicted motion for a second training step help on a new body?
We change the loss in pretraining and keep the model, planner and
observations the same.

## Plan before fitting

Use six paired initializations, 320 through 325. For each, prepare
the same 4,096 generated episodes of 32 transitions and the same
[shifted rewards](goals.md) as the centered motion study. The
[generator](../../lab/continual/worlds.py) mixes sliding masses,
springs, rotors and contact. The four sensor and motor counts are
(1, 1), (2, 2), (4, 3) and (6, 2). No evaluation body generates
training data.

Split each trajectory into 16 consecutive non-overlapping pairs.
Shuffle the pairs using the same order in both runs. A batch contains
64 pairs of one shape. Each network has 4,058 weights and uses eight
passes, 131,072 measured transitions per pass and 8,192 Adam steps
at rate 0.002. Pairing changes minibatch order from the original study,
so compare the two freshly trained conditions here.

- **One step.** Flatten the pairs back to 128 rows per batch and use
  the existing loss, including the measured history for each row.
- **Two steps.** Start each pair from its first measured history. Roll
  the dynamics forward with the two recorded commands. For the second
  step append the first command and its predicted change, normalized
  and clipped to ±4 as in planning. Only measured outcomes before
  the pair enter the reward correction and the sensor weights, which
  are shared by both forecasts. Neither the intermediate observed
  reading nor its reward becomes an input to the second prediction.

At each endpoint compare cumulative displacement from the starting
reading with the measured cumulative displacement, in units of 0.1.
Use the original mean pseudo-Huber motion loss plus half the mean
squared error on that endpoint's absolute reward. Average the losses
equally over the two endpoints. Differentiate the second loss through
both motion forecasts, including the prediction inside the history.
The second recorded action can differ from the first during training.
The deployed planner holds each candidate constant over its two steps.

## Transfer and decision rule

Use the new [polar arm](../../lab/continual/polar.py) as the primary
transfer test. Keep it out of training and model selection. Use four
consecutive evaluation seeds per initialization, beginning at
`42000 + 4 × (init − 320)`. For each trial, also run the original
arm, tracker, planar drone, cart with a pole, quadcopter and
[rover](rover.md) as separate checks.

Start each trial with empty memory and fixed weights. All copies receive
the same initial body, wiring, exploration draws and candidate schedule.
Use 200 decisions of 100 ms, eight random opening actions, 15% exploration
thereafter and the [unchanged controller](../../lab/continual/balanced.py)
with 25 proposals. The reward correction uses up to eight actual outcomes.
Run two independent controls from the same start, one sending all zeros
and one always issuing the schedule's random command.

The primary outcome is the change in mean reward over the full 20 seconds
on the polar arm, two steps minus one. Average the four paired differences
within each training seed. Require a positive overall mean and positive
changes in at least five of the six fits to count this as improved transfer.
The reverse sign test indicates harm. Otherwise the direction is unresolved.
These are replication checks, without a significance claim.

Also compare full-visit reward to both controls, first-five-second and
last-ten-second reward, and the number of crashes or falls. Report
every body separately. Withhold a recommendation to replace the reference
model if any familiar body loses mean reward in at least five fits and
on average, or either drone or the cart has more crashes or falls on
average. The new checkpoint is always the two-step model from training
seed 320, regardless of its scores.

## Reproduction

From the repository root, run the following command and compare both
files with the [saved measurements](data/center-path.json) and
[checkpoint](center-path-320.npz).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked -m lab.continual.center_path --jobs 6 \
  --output lab/.cache/continual/center-path.json \
  --archive lab/.cache/continual/center-path-320.npz
```

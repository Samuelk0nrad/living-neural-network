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

Use the new [polar arm](polar.md) as the primary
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
average. Save both models from training seed 320 for comparison in
the viewer, regardless of their scores.

## Results

**Two-step training improved control of the unseen polar arm. Keep
the current default.** The new loss met the transfer criterion but
missed the crash criterion. On the quadcopter the two-step model
crashed four more times across 24 visits. The difference is small
and split across fits, but the plan required the mean to stay level
or fall.

On the polar arm the improvement was **+0.09170** over 20 seconds.
The six differences by training seed were +0.16857, +0.11393, +0.04198,
+0.08310, +0.06029 and +0.08235. The model beat zero commands in
22 of 24 visits and random commands in all 24. Mean reward remained
negative. The model still spent substantial time away from the goal.

[Watch the paired trial](http://127.0.0.1:8770/live.html?body=polar&model=path&reference=teacher&method=frozen&seed=42000&stop=1)
on a running lab. The first 20 seconds reproduce the first trial,
where reward changed from −0.871 to −0.370. That gain is larger
than the average. Use the full comparison below to judge the result.

| Polar arm | One step | Two steps | Change | Visits won | Fits improved |
|---|---:|---:|---:|---:|---:|
| First 5 s | −0.50717 | −0.41275 | +0.09443 | 19 / 24 | 6 / 6 |
| Full 20 s | −0.31682 | −0.22512 | +0.09170 | 16 / 24 | 6 / 6 |
| Last 10 s | −0.26100 | −0.14000 | +0.12101 | 19 / 24 | 6 / 6 |

The other six bodies had no consistent direction under the paired
reward rule. All numbers below are 20-second mean rewards. Win counts
compare two steps with one. Compare the four policies within a row
because reward has a different meaning on each body.

| Body | One step | Two steps | Zero | Random | Visits won | Fits improved |
|---|---:|---:|---:|---:|---:|---:|
| Polar arm | −0.317 | −0.225 | −0.707 | −0.794 | 16 / 24 | 6 / 6 |
| Two-joint arm | −0.158 | −0.163 | −0.792 | −0.786 | 12 / 24 | 3 / 6 |
| Tracker | +0.156 | +0.140 | −0.392 | −0.862 | 9 / 24 | 3 / 6 |
| Rover | +0.145 | +0.112 | −0.867 | −0.833 | 10 / 24 | 2 / 6 |
| Planar drone | −0.883 | −0.879 | −0.810 | −0.856 | 13 / 24 | 4 / 6 |
| Cart with pole | −0.390 | −0.387 | −0.107 | −0.299 | 14 / 24 | 3 / 6 |
| Quadcopter | −0.554 | −0.566 | −0.294 | −0.517 | 9 / 24 | 2 / 6 |

| Crashes or falls per visit | One step | Two steps | Zero | Random |
|---|---:|---:|---:|---:|
| Planar drone | 13.125 | 13.042 | 9.000 | 12.417 |
| Cart with pole | 13.625 | 13.625 | 10.667 | 12.708 |
| Quadcopter | 10.917 | 11.083 | 7.000 | 10.000 |

Both training methods still lose to both simple controls in mean
reward on flight and balance. A better result on one unfamiliar
mechanism is evidence about that mechanism alone. The comparison
changes both how the second state is obtained and which motion error
the loss penalizes, so it cannot identify either change as the cause.

## Reproduction

From the repository root, run the following command and compare the
files with the [saved measurements](./data/center-path.json),
[two-step checkpoint](center-path-320.npz) and
[one-step checkpoint](center-teacher-320.npz).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked -m lab.continual.center_path --jobs 6 \
  --output lab/.cache/continual/center-path.json \
  --archive lab/.cache/continual/center-path-320.npz \
  --teacher-archive lab/.cache/continual/center-teacher-320.npz
cmp research/round-5/data/center-path.json lab/.cache/continual/center-path.json
cmp research/round-5/center-path-320.npz lab/.cache/continual/center-path-320.npz
cmp research/round-5/center-teacher-320.npz lab/.cache/continual/center-teacher-320.npz
```

Independent retraining matched all three files byte for byte. The live
simulator reproduced both models' early reward, full reward and crash
count on all 28 saved body and seed pairs for training seed 320. The
[loss tests](../../lab/tests/test_continual_center_path.py) also compare
the analytic gradients with finite differences across all parameter
groups, including when a predicted reading saturates the history clip.

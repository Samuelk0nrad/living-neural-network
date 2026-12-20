# Does training through four steps help the predictor use timing evidence?

In the [first delay test](delay-check.md), varying transport delay in
training cut the delayed arm's two-step prediction error from 0.10102 to
0.06031 at matched poses. Yet substituting the **ordinary arm's history**
cut it further to 0.04800. The correct history lost all 48 comparisons.
On the ordinary arm the correct history won all 48 comparisons, but
varying delay raised error from 0.12572 to 0.18218.
These are paired means from the [recorded trials](./data/delay-check.json).

On a different training distribution, the [four-step loss](multistep.md)
helped delayed control and hurt ordinary control in the
[first run](./data/multistep.json). Both directions were weaker in the
[second run](./data/mixed-horizon.json). Here we test whether learning
to predict cumulative motion with varied delays improves sensitivity
to the timing of past actions and whether that helps closed-loop control.

## Plan fixed before fitting

Use training seeds 220–225. For each, generate the same [varied-delay
training data](delay-check.md#plan-fixed-before-fitting) once for three
copies of the same 3,745-weight predictor. Each sees 4,096 episodes of
32 decisions on sliding masses with or without a spring-coupled payload.
Each episode has a hidden delay of 0, 40, 80, 120 or 160 ms. All weights,
commands, observations and shuffles start identical across conditions.
No arm data or timing labels enter training.

Group the 131,072 transitions into consecutive four-step blocks within
each episode. Use 32 blocks per batch, eight passes, 8,192 Adam updates
at 0.002 and one optimizer per copy. Grouping changes how the one-step
baseline is shuffled relative to the earlier test. Compare only within
this new experiment.

* `teacher` predicts each change using up to eight previous commands and
  their measured responses.
* `path` starts with the same measured history, then feeds back its own
  predictions. Score cumulative motion after each of the four recorded
  commands and differentiate through the rollout.
* `mixed` uses each loss for exactly 512 batches per pass, following the
  [existing random schedule](mixed-horizon.md) independent of the shuffle.

Freeze every weight. Use eight trial seeds per training seed, 29000–29047
in order. Reuse the [two-step probe](delay-check.md#probe-from-the-same-point-in-time)
on ordinary and 100 ms delayed copies of each arm with identical starts,
targets, wiring and requested commands. Run 32 random openings and 32
[matched openings](delay-check.md#remove-the-difference-in-pose) separately.
Matched openings end at the same pose, at rest with no pending movement.
Their final braking and neutral commands change the distribution of
histories. Report both panels.

Independently start each controller from a fresh copy of the same arm
with empty history. Share the [first-visit schedule](../../lab/continual/lifetime.py)
across both arms and all three models. Explore for eight decisions and
with probability 0.15 thereafter. At other decisions use the ordinary
25-command grid and two-step planner. Realized commands can diverge
once planning starts. Score mean reward over all 200 decisions including
exploration. Also record the first 50 and last 100. No probe or other
controller's observation carries over.

## How to interpret the comparison

The primary comparison is `path` against `teacher`. Report `mixed`
against `teacher` separately. Do not select a schedule on these results.
For each contrast report the paired mean difference, strict trial wins
and the number of training seeds whose eight-trial averages improve.
Count a direction as supported when the mean improves and at least five
of six training seeds agree. These are descriptive checks on six fits
per condition. Trials from one fit share weights.

1. **Use of timing evidence.** At matched poses, compare each model's
   action-effect RMSE with eight correct pairs against the swapped
   history separately on each arm. Also compare its RMSE for the
   ordinary-minus-delayed effect against predicting zero difference.
   Require improvement on all three for evidence of useful timing
   sensitivity. To attribute an improvement to training, also compare
   each arm's swap advantage (swapped minus correct error) and the gap
   error against the teacher. A larger swap advantage alone could be
   caused by worse predictions for the wrong history.
2. **Forecast accuracy.** Compare full-history matched error against
   the teacher separately on both arms. Lower is better. Include
   predictions with 0, 2 and 4 pairs, predicting no effect, and the same
   measurements for random openings as diagnostics.
3. **Control.** Compare full-visit reward against the teacher on each arm.
   Higher is better. Claim a gain across both arms only if both improve.
   Report each tradeoff even if timing sensitivity improves.

The tests ask whether recent observations help forecast the effect of
commands in simulation. They cannot establish an internal delay estimate
in milliseconds or transfer to a real robot.

Run from the repository root with

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m lab.continual.delay_path --jobs 3 --output lab/.cache/continual/delay-path.json
```

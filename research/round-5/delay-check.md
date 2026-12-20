# Does recent motion tell the predictor when a command takes effect?

The [timing study](../round-4/timing.md) improved control on a simulated
arm with a 100 ms delay, at a cost on the ordinary arm. A controller
could do better by assuming a compromise delay across all bodies.
Here we test whether its predictions depend on evidence from the current
body. This is a simulation of the [proposed hardware replay](transfer-evidence.md).
We have no hardware measurements.

## Plan fixed before fitting

For each seed 210–215 initialize two copies of the 3,745-weight
[shared predictor](../../lab/continual/ports.py). Pretrain every weight
on the [round-four generator](../../lab/transfer/generate.py), a sliding
mass with or without a spring-coupled payload. Both copies get identical
placements, goals, randomized physics, wiring and requested commands.
Only the added transport delay differs. The first copy has zero delay
throughout training. For the other, sample a delay uniformly from 0, 40,
80, 120 and 160 ms once per episode. The test delay lies inside this
range and never occurs in training.

Use the ordinary one-step loss, 4,096 episodes of 32 actions, eight passes
in the same shuffled order, batches of 128 and 8,192 Adam updates at
0.002. Freeze both networks. They receive only the proposed command
and up to eight previous commands paired with observed changes. No
simulator parameter, reward, delay flag, arm identity or probe outcome
enters the predictor.

## Probe from the same point in time

Use eight trial seeds per training seed, 28000–28047 in order. Within
a trial, draw 32 independent sequences of eight opening commands and
one probe command, each component uniform in [−1, 1]. Each sequence
starts afresh on the [same arm](../../lab/transfer/heldout.py) with
the same pose, target, wiring and native motor lag. Give the delayed
copy an extra 100 ms command queue initially holding zero. Replay
identical requested commands on both copies.

After the eighth decision, fork each simulator. Hold the probe command
on one branch and its negative on the other for two decisions (200 ms).
The difference between final readings is the measured action effect.
The first decision alone would have zero effect on the delayed arm.
Predict the same difference by feeding back each branch's own predicted
motion. Neither branch supplies a training label.

At this single forecast point expose the most recent 0, 2, 4 or 8
command-response pairs, padding the rest with zeros. Also substitute
the other arm's complete history for this same opening sequence.
Record root mean square error over the 32 probes and two wires for
each history, plus the error of predicting zero action effect.
Shortening a history here is a test of the available evidence. It
does not time the first successful action in a continuous life.

## Remove the difference in pose

The delayed arm has executed one fewer command. Swapping histories
can change the implied pose, velocity and queued command as well as
timing. Run a second set of 32 independent probes per trial, with the
same draws across models and arms. Use six random commands in
[−0.6, 0.6], a seventh to bring the arm to rest and an eighth of zero.
This keeps both arms clear of joint limits during the opening.

Only the evaluator uses the [simulated joint response](../../lab/worlds/arm.py)
to construct this control. Each 100 ms decision retains the fraction
`a = (1 − DT / LAG)⁵` of the preceding speed. For commands `u₁…u₆`,
use `u₇ = −(a⁶ u₁ + a⁵ u₂ + … + a u₆)`. This cancels speed on either
signed motor ordering. The extra initial or final neutral decision
then leaves both arms at the same pose, at rest, with no pending motion.
The probe command is still uniform in [−1, 1]. This controlled ending
changes the distribution of movements, so report both sets separately.

## Decision rule

On the ordinary and delayed arms separately, compare the varied model
with eight correct pairs against its empty history, the swapped history
and the fixed-delay model with eight correct pairs. Lower error wins.
Keep the no-effect reference visible. A delay-specific advantage needs
to beat all three comparisons on the delayed arm and beat predicting
zero effect. Report any ordinary-arm cost separately. Only call this a
gain across both arms if it also improves on fixed training there.

For each probe, subtract the delayed action effect from the ordinary
one. Score the error of the predicted difference with eight pairs
against predicting no difference. On the matched-pose test, beating
that baseline and both swapped-history controls would support using
timing evidence in the predictions. Even that result cannot establish
an explicit estimate of delay in milliseconds.

Report paired means, strict trial wins and the eight-trial averages
for each training seed. Count a direction as supported when the mean
improves and at least five of the six training seeds agree. Probes from
the same start share wiring. The 48 paired trials share six trained
model pairs. This rule is descriptive. No controller, additional body
family or physical robot is evaluated.

Run from the repository root with

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m lab.continual.delay_check --jobs 3 --output lab/.cache/multistep/delay-check.json
```

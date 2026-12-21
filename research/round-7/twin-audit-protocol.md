# Does feedback reveal which command is better?

This diagnostic has **no vote in selection or confirmation**. The
[training comparison](learning-protocol.md) tests control. This follow-up
to the [reward evidence](reward-evidence.md) tests whether the trained
controller uses feedback to rank the same actions differently when the
objective changes. It never fits a model or updates the live agent.

## Freeze the inputs

Use the 90 Small files from the learning study. These are Original,
Attention and Signed on each of seeds 340–345, with unchanged training,
Opposite Labels, Opposite Contrast, Source Labels and Source Contrast.
Use Adaptive 8/16 for all. Check the saved weight fingerprints.

Use a single new [generated panel](../../lab/continual/attention/command_audit.py)
with seed 7333 for every fit. Take the first eight paths after 32 uniform
commands in each of four layouts and four physics families. Replay
each with 0 and 40 ms motor delay. This gives 128 starts and 256 paths.
Initial conditions, proposed actions, past requests, wire order and
objective draws match across timings. The physical response can differ.

At each path use the existing 19 or 21 radius-square proposals with
zero first. Hold each command on a separate simulator copy for two
80 ms periods, preserving pending motor commands. Score the mean of
the two [endpoint rewards](../../lab/continual/goals.py). The resulting
menu values and movements are common to every model.

For each start use the command audit's hidden goal, drawn independently
of the path, with each coordinate uniform on [−0.55, 0.55]. The original
objective scores the position pair or the only measured coordinate.

- **Opposite** scores those readings against the negative goal.
- **Source** retains the goal and scores two other assigned readings.
  For each four- or six-sensor start, draw one ordered pair uniformly
  from all distinct indices except (0,1) and (1,0), using the generator
  seeded by `[7333, 7334, layout, family]` in start order. A pair can
  overlap the original by one wire. Retain the assignment throughout.

Report Opposite on all 256 paths. Report Source and Opposite again
on the identical 128 paths with four or six sensors. The latter is the
direct comparison on shared support. No reached targets, recentering,
switches, input changes or future-dependent reward rules enter this test.

## Compare the same choice under two histories

Replay the anonymous readings and commands with the corresponding
sequence of completed rewards. The model never receives the chosen
wires, objective, coordinates of the goal, or outcomes of any proposed
command. Repeat with each alternate reward stream, keeping all other
inputs fixed. Motion forecasts must match across histories. Each
choice maximizes the mean predicted reward over both steps with first
index breaking exact ties.

For each objective compute regret, the best measured menu value less
the value of the command selected with the appropriate feedback.
**Matched** averages these two regrets equally. **Exchanged** scores
each choice under the other objective. Lower matched regret is better.
The feedback advantage is exchanged minus matched regret. Show the
two matched components separately. Keep every tie and report the share
of menus where no command is optimal for both objectives, the share of
changed choices and uniform-random regret.

Also rank the **measured endpoints** with the same temporary reward fit,
then repeat the matched and exchanged comparison. This offline substitution
removes forecast error for these observations. It gives the model unavailable
information and cannot establish an attainable performance bound.

Average paths equally within fit, then average the six fits. The overview
uses the corresponding training objective for each test, averages the
three predictors equally and counts how many reduce regret relative to
their own controls. Report every predictor and training combination,
including the other objective, in full. Compare paired changes in
matched regret with the same predictor's baseline and, for Contrast,
with Labels on identical data. Count strictly lower fit means.
A larger feedback advantage driven only by a worse exchanged
score fails to demonstrate improved inference. Credit a better objective
only if its matched regret also falls relative to both controls. These
are descriptive comparisons on common generated paths. The 90 files
do not give 90 independent samples of new worlds. This experiment
cannot establish transfer, long-run control or safety.

## Reproduce from frozen files

The [runner](../../lab/continual/attention/twin_audit.py) caches each
fit under `lab/.cache/r7/twin-audit/`. Use `--force` to replace cached
measurements. The default output is `lab/.cache/r7/twin-audit.json`.
After publication, the [report](../../lab/continual/attention/twin_audit_results.py)
reads `research/round-7/data/twin-audit.json` and checks identities against
the paired training records. It needs no model files.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.attention.twin_audit --jobs 4
.venv/bin/python -m lab.continual.attention.twin_audit_results
.venv/bin/python -m lab.continual.attention.twin_audit_results --check
```

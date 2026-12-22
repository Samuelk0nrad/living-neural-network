# Follow-up · What happens when we train through calibration?

22 December 2026. Registered separately during the [primary experiment](protocol.md).
We had seen five complete sets of the eight adaptation recipes, training
seeds 900–904. Ordinary and delayed reward declined in **all five** for
all four variants that trained through slope calibration. At this point
the complete paired choices and the sensor runs were still outstanding.
The following test uses no primary starts or training seeds. It may
explain the loss. It cannot change the primary decision.

## Why this test

The live model predicts a reward before local correction. On the recent
history it computes a regularized regression slope of rewards against
these predictions. The multiplier on the varying part of the local
correction is the clipped difference between one and that slope. During
training there are two ways to reduce tomorrow’s error. Learn features
that yield a better ridge correction, or change the slope that controls
how much of the correction survives. A similar path goes through how
the model weights the two histories. Which path matters is an empirical
question.

[Nichol, Achiam and Schulman](https://arxiv.org/abs/1803.02999) study
how approximate derivatives of inner learning steps affect meta-learning.
[Metz et al.](https://proceedings.mlr.press/v97/metz19a.html) describe
unstable and biased gradients when training learned optimizers. Those
settings involve different updates. Here the solve is closed form and
the suspect is a specific derivative of a scalar calibration step. We
can omit it without changing **any forward value at fixed weights**.
This produces a biased gradient. We will verify that the forward
predictions agree and that the derivatives change where intended.

## Locked treatments

All seven variants keep the 4,073-parameter network and the same
training examples and updates. Only three are repeat controls.

| ID | Forward calculation in training | How to differentiate |
| --- | --- | --- |
| original | Eight outcomes, 0.01 penalty, no slope | Original gradients |
| slope | Original with slope calibration added | Full gradients |
| stop-slope | Same as slope | Hold the slope fraction constant in the backward pass |
| matched | Exactly the live calculation | Full gradients |
| stop-matched | Same as matched | Hold the slope fraction constant in all four fits |
| stop-both | Same as matched | Also hold the short/long mixing weight constant |
| anchored | Score each example with Original and Matched | Average both full losses before a single update |

The last comparison asks whether preserving the simpler training
signal is enough. It adds a regression per example with no extra
examples, labels, optimizer updates or deployment work. Motion is
predicted once for both losses. No new weights or rules at deployment.
At test time all seven always use live Adaptive 8/16, two held
outcomes, 0.001 penalty and full slope calibration.

## New evidence and decision

Use training seeds 920–931, starts 144000–144095 and paired resampling
seed 9219. Repeat the 10,752 identical choices with these new Original
drivers, full visits on eleven mechanisms at four timings and the goal
and switch tests. Keep all other settings in [the first design](protocol.md).
Report costs with true endpoints to distinguish scoring from motion
errors. Keep the primary and follow-up evidence separate.

The planned recovery contrasts measure the difference in missed reward
from stop-slope vs slope, stop-matched vs matched, stop-both vs
stop-matched and anchored vs matched. Apply the same lower mean, upper
interval below zero, ten wins and Holm sign-test rule to this family of
four. Also report stop-both vs matched and every method vs Original.
Recovery of a loss alone does not justify replacing Original.
For a recommendation, compare the four possible replacements directly
against Original in a second family of four, with the same correction,
leave-one-body check and full driving requirements. Any increase in
ordinary planar crashes, cart falls or quad crashes vetoes adoption.
We will not select an individual file on these starts.

## Secondary check without the slope at prediction time

Added before generating any follow-up fits or results. Alongside
the seven decision observers, replay a second copy of each file
with slope calibration bypassed during all four regressions. Keep
the ridge at 0.001, both windows, held outcomes, gain, weights,
queries and motion predictions unchanged. Each copy must reproduce
its partner’s motion error exactly. It can choose a different
command. This isolates an inference change on the common histories.
The extra observers do not drive visits and have no vote in either
family of tests. A lower cost here alone cannot support deployment.

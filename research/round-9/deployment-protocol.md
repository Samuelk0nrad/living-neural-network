# Frozen deployment check · Does matching work in the other direction?

22 December 2026. A separate diagnostic recorded after the
[function swaps](swaps.md). The first five comparisons and their
decision criteria remain unchanged. No new weights will be trained
for this check.

## Why revisit the correction?

On the calibration histories, Original missed 0.023917 reward
when using the live correction and 0.022372 using its initial
reward estimate alone. Removing the slope adjustment **while
keeping the fitted correction** had the opposite effect. It raised
cost to 0.028643. An earlier [change of goal](../round-6/context-learning.md#changed-objectives)
showed how an older model could score well on ordinary tasks
while ignoring a new objective. A model that never uses reward
may pick good commands in a familiar task. Its choices cannot
depend on which feedback it gets when the goal changes.

We have matched training to deployment. Now freeze weights trained
by the original rule and match deployment to training. This checks
whether the mismatch itself is expensive, whether the correction
makes it harder to pick one command, and what adaptation buys during
a full visit. Keep both directions separate.

## Fixed weights and fresh starts

Use the twelve Original networks from the [replication](replication-protocol.md),
seeds 980–991. At registration they were still training. No decisions
or visits from those fits had been scored. Use separate simulator
starts 160000–160095, eight per fit, and resampling seed 16009.
Use every combination of three switches in the live estimator.

- Ridge penalty 0.01 or 0.001.
- The most recent eight outcomes or the existing adaptive mix
  of eight and sixteen with two temporarily held out.
- Apply the full ridge correction or calibrate its varying part
  with the existing slope rule.

The current rule uses 0.001, adaptive mixing and calibration. The
training rule uses 0.01, eight outcomes and the full correction.
Add one **Prior alone** control that sets the entire fitted
correction to zero. Its predictions must be independent of reward.
Every variant must load the same file within a seed, have identical
motion error on shared histories, and keep the same eight movements
for the motion forecast and feature gains. The prior-only control
must get exactly zero benefit from changing only the feedback on
the ring and moving goal tests.

## How to read the result

Compare all nine on 10,752 common choices driven by the current
rule. Repeat on the four extra mechanisms separately, for a further
6,144 choices per rule. Reproduce the full driver visits on both
sets. Measure each rule's own 20-second visits at four timings,
goals, motor switches and failures as in the [main protocol](protocol.md).

Two planned comparisons test **Prior alone** and **the training
rule** against the current live rule. Require lower mean cost,
a paired 95% interval below zero using 20,000 draws over training
seeds, ten wins and a one-sided sign test passing Holm across the
two comparisons at 0.05. Report the other settings and the three
factor effects descriptively. Preserve the omission, driving,
transfer and failure checks. Report the two feedback contrasts
even if ordinary reward improves. These checks guide interpretation
of the learned features. No file or deployment change can be
selected from this diagnostic.

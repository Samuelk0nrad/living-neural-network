# Choosing one shared controller for different motor speeds

21 December 2026. Locked while the joint selection search was running
and before training or testing any of the new fits. The two separate
selection studies already reported their ordinary and delayed scores.
This is a follow-up to the [variable delay experiment](latency.md).

## Why change command proposals and calibration together?

[Changing the distribution of command sizes](proposal-sampling.md)
helped when a motor responded late. Multiplying each proposed vector
by its largest absolute component preserves its direction, leaves
high authority available and makes many ordinary commands smaller.
It reduced the three ordinary failure totals by 8, 7 and 3 relative to
the variable-delay candidate on six development fits.

[Changing regularization](delay-calibration.md) had an independent
promising result. Fitting the temporary reward correction more
conservatively helped on the familiar bodies. In the first transfer
study, the stronger penalty also made matching a changed goal harder.
Test both interventions together and explicitly check changing goals.

## Choose once on the same six development fits

Keep the previous delay study's 80 ms mixed weights, paired starts,
5,000 proposals over 20 s, two-step planning and eight-outcome memory.
Cross three penalties (0.001, 0.003 and the pretrained 0.01) with four
proposal distributions. Compare unmodified vectors, vectors multiplied
by their own maximum absolute component, and two controls scaled to 75%
and 50%. The last two test whether simply limiting all commands would
have worked. Apply the same distribution everywhere. One chosen set of
hyperparameters will apply across every motor and body.

Compare each with the retrained 100 ms immediate planner. Count a
consistent gain or loss when its mean and at least five of the six
fit differences have that sign. Prefer joint settings in this order.

1. Positive consistent seven-body changes, both ordinary and at 40 ms.
2. Fewest consistent losses across the seven individual ordinary
   bodies, ring, ring benefit, reversal, moving goal and moving benefit.
3. Fewest types of ordinary failures whose total increased. Count
   planar drone, cart and quadcopter separately.
4. Largest smaller gain of the two conditions. Break exact ties by
   selection order.

Exclude the unchanged variable-delay policy from nomination. Show its
scores and all others in the selection record. If no new configuration
wins consistently in both conditions, stop at selection. These data
serve only to choose the next experiment.

## Fresh comparison

- Use 12 fresh initializations 460–471, each with eight visit seeds
  beginning at `56000 + 8 × (init − 460)`. Reserve the first fit and
  first seed for illustrations. All weights start from the same
  initialization within a pair. Regenerate training data with the same
  draws as the previous timing study. No data from evaluation bodies.
- Compare the nominated controller, the 100 ms immediate planner,
  its 80 ms variable-delay predecessor and zero motor commands. If
  both the penalty and sampling change, include both individual
  changes on the exact same 80 ms weights. No other settings will
  compete for adoption.
- Use seven primary bodies and three separate checks. In addition to
  the tray and crane, withhold **two connected tanks** from all model
  selection. Two reversible lagged pumps move levels coupled through
  a bottom port. The target heights switch after 500 physics ticks.
  The controller sees only signed, shuffled level errors and reward.
  Measure mean reward across 20 s and separately during the final
  ten seconds after the targets swap.
- Run all trained controllers with immediate motors and 40 ms extra
  delay on all ten bodies. Compare the proposed and original on
  60 ms from the start and a separate trial adding it at 10 s.
  Measure the [same effects](latency-protocol.md), including the
  change relative to each policy's own unchanged final ten seconds.
  Zero commands are evaluated once, as delay cannot affect them.
- Use the ordinary timing for new goals, ring, ring feedback benefit,
  reversal, moving goal, moving feedback benefit, silent motor flips
  and their unchanged control windows. Score all primary and component
  controllers with the same feedback tests. Keep all goal tests out
  of the seven-body average.

## Decision rule

Apply the same adoption conditions as the motor delay comparison
against the 100 ms immediate controller. Require a positive mean and
at least 10 of 12 positive fit differences **both** ordinarily and at
40 ms. Reject an increase in any ordinary failure total. Reject a
negative mean with at least 10 of 12 negative fit differences on any
ordinary body, the last ten seconds of the tank task, either 60 ms
score, ring, ring benefit, reversal, moving goal, moving benefit or
either motor flip window. Report delayed failures separately.

The smaller question of whether the new settings beat the prior
80 ms proposal uses the mean of the two matched primary conditions.
Require a positive average and ten of 12 positive paired fits before
crediting that gain. Use the same rule for claims about each component
and about better control of the new mechanism. Always report individual
bodies, failures, negative outcomes and all controls regardless of
the result. Descriptive 95% intervals resample all visits in a training
run together, 20,000 draws from `default_rng(612)`.

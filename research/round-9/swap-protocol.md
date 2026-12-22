# Diagnostic · Which learned function carries the loss?

A post hoc check recorded on 22 December 2026 after the
[calibration](calibration.md) and [saturation](saturation.md)
measurements. The slope correction was fully active much more often
for Matched. Its losses occurred in all three calibration states.
Can we reproduce the loss by substituting just one learned function?
This diagnostic reuses the same twelve sets of frozen weights and
10,752 choices. It cannot change the promotion criteria.

## Recombine existing predictions without training

Use the same twelve calibration training seeds, Original drivers,
decision histories, menu forks and two delays. Construct all eight
combinations of the following sources, each from Original or Matched.

1. Forecast motion with the first source.
2. Use the second source’s own motion gain and readout to give a
   reward estimate before correction, called the prior.
3. Use the third source’s gain and features for the temporary
   regression. Fit it to residuals against the prior from step two.

Recompute slope, mixing weight and ridge coefficients on the same
real history for each combination, including in the preliminary
fits. Exchange complete functions with compatible inputs. Never
pair a vector from one feature basis with a weight vector from
another. All three sources must come from the same training seed.
Repeat the comparison between Matched and Stop both to localize
the recovery. Also rank commands with each of the three priors
alone using its own movement predictions and no correction.

Require exact agreement with every archived decision statistic
for all three intact combinations, and exact driver visits. Verify
that changing the scoring functions never changes predicted motion,
and that changing the motion forecast never changes the diagnostic
using measured future observations. Inspect the complete table and
the cost of each single substitution. For a concise breakdown,
average each function’s marginal change in missed reward over all
six orders of substitution. The three averages must add to the
total change. Report paired intervals over the same twelve seeds.

A large contribution can include interactions with the calibration
rule. Gains influence both the prior and the regression, so this
test localizes the change to a calculation. It cannot identify an
individual parameter. These hybrids were never trained together and may be
poorly matched. No hybrid drives a visit, learns from the test set
or becomes a candidate controller.

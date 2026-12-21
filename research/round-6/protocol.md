# Round 6 · Search for one controller that transfers

21 December 2026. Set after starting development on 330–332, before
any confirmation fits or tests on the new mechanism. Development scores
can guide the design. Keep the final comparison separate.

## What counts as an improvement?

Use the same controller and settings on every body. The controller gets
anonymous readings, its own commands and one scalar reward. Only training
worlds can supply extra counterfactual outcomes. At evaluation no body
name, state, reset flag, reward formula, command hints, next observation,
other policy or evaluator can enter the controller.

We want a strong policy across bodies, including bodies where the
current model fails. Keep the number of proposals, exploration draws
and physical step fixed. Improve how the existing shared predictor
is trained, combines prior knowledge with observed outcomes, and
chooses actions. Any comparison that also changes the amount of data,
computation or lookahead must say so. No controller switch per body.

### Development

The [screen](../../lab/continual/screen.py) uses training seeds
330–332. Each fit gets four evaluation seeds, beginning at
`43000 + 4 × (init − 330)`. The seven development bodies are the
two-joint arm, sliding arm, rover, tracker, cart and pole, planar
drone and quadcopter. None of their trajectories enter the main
pretraining comparison. These bodies were already public last round.
Treat every exploratory score as development evidence only.

Compare the previous default training recipe, the one-step model
trained in pairs and the two-step model trained on the same pairs.
Additional candidates can change how training data are generated,
which commands and horizons are scored, how errors are weighted or
how recent outcomes affect predictions. Use the same one-step and
two-step references for every approach. Screening can start with one
fit. Report promising variants on all three. Check the effect of
using a different rule for planning or recent outcomes separately
from changes to training.

### A second set for selection

Use training seeds 340–345, four trials per fit starting at
`44000 + 4 × (init − 340)`. Once variants have been shortlisted,
compare them here against the centered default recipe and
two-step training. Include changed objectives as well as native
tasks to distinguish a faster learner from a model that assumes
every goal is near zero. We can reject or revise designs on this
set. Keep all such choices out of the final test.

### Confirmation

Lock one candidate and its ablations before testing on 360–371.
For each of those 12 new initializations use eight consecutive
trial seeds beginning at `46000 + 8 × (init − 360)`. Keep the
first initialization as the live example, regardless of its score.
Retrain the original centered model and the paired two-step model
for every initialization. Also run the old live checkpoint (seed 200)
on every trial to check the practical difference a viewer would see.
Include zero and uniformly random commands.

Use the same starts, physics, cable assignments, proposal sets,
and exploration draws for each paired trial. Reset context before
each visit and hold all network weights fixed. Retain causal
adaptation through the last eight commands and outcomes. Run
200 decisions per visit. Hold each command over five 20 ms physics
ticks. Explore for eight decisions and then with probability 0.15,
exactly as in [the viewer](../round-5/live.md). For every planned
decision compare the same 25 proposals. Random controls use the
exploration command at every step and zero controls never explore.

- **Main outcome.** Mean reward per visit, equally weighted across
  the seven development bodies. All seven have rewards bounded by
  −1 and +1. This weighting is a design choice. One unit need not
  have the same practical value on each body. Report the individual
  bodies, raw win counts and differences as well as the average.
  Average paired differences over trial seeds within each fit, then
  average fits. Require positive mean and at least 10 of 12 positive
  fit means against the retrained centered model for a general gain.
  Report a 95% resampling interval by resampling whole paired fits,
  keeping their bodies and trials together. It is descriptive.
- **New mechanism.** Reserve a tilting tray with a freely rolling ball
  for confirmation. No reward from the tray may inform the search.
  Use the same fit criterion and report this result separately.
  Random and zero controls provide context for absolute difficulty.
- **Failures.** Compare total falls or crashes separately for cart,
  planar drone and quadcopter. Include all downtime in reward.
  Count a reset once. A reduction in crashes need not mean that
  a drone can reach the target.
- **Changed goals.** Use the [ring](../round-5/ring.md) and a hidden
  reversal of a shifted goal on each of the four generated families.
  Give those tests the same controller, plan and number of proposals.
  On the ring compare two copies with the same physics but different
  reward feedback, both scored against the ring after 10 s. Score
  the shifted task on its new goal during the last 10 s.
- **Default decision.** A better average is worth publishing. To
  replace the general default, require the main general gain, no
  body with a negative mean in 10 of 12 fits and overall, no rise
  in mean falls or crashes on any of the three unstable bodies,
  and no consistent loss by the same fit rule on the new mechanism
  or either changed-goal task. A model missing that standard can
  be made available for comparison with explicit limitations.

If confirmation exposes a failure, keep the result. A further
redesign needs a new, declared test set and a separate transfer
question. Never turn a failed confirmation into a successful one
by choosing a different hyperparameter after seeing the results.

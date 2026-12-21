# Can we learn how much each observation should count?

Set before training any of the new memory estimators or testing them on
the development bodies. The [previous comparison](../round-6/history-results.md)
found a repeatable advantage on some hidden goals but more quadcopter
crashes. All tests below are simulations. Keep the published controllers
and their live defaults unchanged during research.

## Hold movement and planning fixed

Load the six existing 4,058-weight models from training seeds 340 through
345. Verify their hashes against the [training record](../round-6/data/current-budget.json).
Each has seen 4,096 generated visits, 8,192 parameter updates and a mix of
immediate and 40 ms delayed motors. Fit a new rule for weighting the
reward history only. Freeze the base network, including its feature
extractor, local calibration formula, motion model and sensor gains.

At a decision, assign a nonnegative weight to each past outcome. Use
weighted least squares for the regularized reward fit and the existing
calibration slope. Do this once per decision. Never feed an imagined
reward, alternative branch, hidden goal, event time, body label or future
input to this computation. All proposals share the result. Motion still
uses eight transitions. Forecast the next two observations, apply only
the first 80 ms, then measure and plan again. Keep the existing motor
menu, two-step objective and simulation clock.

## What changes in training?

Reuse the existing 4,096 visits with eight pairs of two-step branches in
each. A training point may see 3, 7, 11, 15, 19, 23, 27 or 31 measured
transitions. In the varied condition, retain half the original episode
goals. For a quarter of episodes draw two hidden targets and an
unannounced time to switch between them. For the other quarter use a
continuously moving hidden target. The two branches use the same target
at the same physical time. Change only the scalar feedback. Keep fixed
goals as a separate training control. Use the same episode and minibatch
order for the competing rules within each seed. Use eight passes over
32,768 forks in batches of 256. The objective uses both endpoint
errors and the original weight of 60 on the command comparison.

## Development comparisons

- The existing fixed eight and [adaptive 8/16](../round-6/adaptive-choice.md)
  estimators serve as baselines. Adaptive sees up to 18 outcomes.
- A fixed 18-outcome fit measures how much the history length alone helps.
- One learned weight per age tests learned recency alone.
- A shared feedforward network weights each outcome with the same
  inputs and parameter count as the attention model. It has no
  communication between different past rows inside its hidden layers.
- A one-block temporal transformer scores each outcome after considering
  the other observed outcomes. Its context contains at most 18 outcomes.
  An eight-outcome version holds the amount of history to the default.
- A second 18-outcome transformer gets the original fixed goals. Compare
  it with the one trained on varied goals at identical compute.

All learned variants use varied goals unless otherwise stated. The
first comparison is a small adjustment to the existing model. Test
changing how motion is learned separately. Measure single-decision CPU
latency including both forecasts at 19 and 21 proposals, count parameters,
check fixed permutations of the sensor and motor wires and check
causality and padding. No history above 31 will be called trained on
these episodes. A 128-step fit needs new experience.

## What justifies further testing?

Use the [same development visits](../round-6/selection-protocol.md),
44000–44023, with four matched starts per network for each of the
seven bodies. Also measure ring, reversal, moving goal and incorrect
feedback. Average a whole visit first, then average the seven bodies
equally. Record every crash and fall. We previously used these starts
to choose models. They cannot establish an improvement on new runs.

A candidate must improve on **both** fixed eight and adaptive at each
timing (ordinary and 40 ms delayed), with at least four of six positive
pairs at each timing against each reference. The mean advantage across
timings must stay positive when any one body is excluded. Favor fewer
consistent losses on the existing goal and body checks, then fewer types
of increased ordinary failures, then the largest worst mean advantage.
Use the case name to break an exact tie. For a claim specific to attention,
also require the varied 18-step attention model to beat its same-size
feedforward control on both means. Report the comparison even if it loses.

If any candidate qualifies, commit the choice before a fresh comparison
using 12 matched training seeds 600–611 and 96 new starts 80000–80095.
Require a positive mean and ten of twelve improvements at both timings
against both references, no increase in any ordinary failure total
and no consistent losses in the [independent checks](../round-6/history-protocol.md).
Test the four additional mechanisms separately. Include unannounced
changes and unchanged controls. No tuning on this confirmation group.
Without a qualifier, keep the current models and diagnose the failure
before committing to a larger architecture.

# Can recent rewards tell the learner which readings matter?

The [earlier tests](integration.md) found that weighting each reading
by its recent motion helped the controller after a hidden goal changed.
Reducing the three extra readings to a quarter of their size removed
much of the advantage. A fast signal might simply be measured in large
units. Can the same network learn to use the relationship between each
reading and the reward instead?

This is a development protocol, specified before fitting. The four
generated families have appeared in earlier tests. The tether stays
closed. Keep every seed and condition, including losses on familiar
tasks. This experiment leaves the reference controller unchanged.

## What changes during learning?

Use the [shared reward model](goals.md) with its eight-outcome temporary
ridge regression. The model learns one multiplier per reading using
the same 8 × 24 matrix and two 24-value vectors for every wire. Both
models start with identical predictions and all multipliers equal to
one. Train every layer with the same motion and reward prediction loss.
Only the eight inputs to the multiplier differ.

- **Motion** uses the original eight changes on a wire, divided by 0.1
  and clipped to the interval from −4 to 4.
- **Reward** uses the last eight completed outcomes. For each reading
  and for the observed reward, subtract its own mean and divide by its
  population standard deviation over valid rows. Multiply each
  standardized reading by the standardized reward at the same time.
  Supply the eight signed products in time order. Give padded rows
  and constant signals zero. A learner with no history gets zeros.

The average of those products over valid rows is the sample correlation
when both signals vary. The network gets the individual products and
learns how to use them. It receives no channel indices, scale factors,
body names, goal flags or target coordinates. The physical predictor
keeps its original motion history. The temporary fit still uses the
real past readings and rewards. The proposed command's outcome never
enters its own history. Both planning steps share this same evidence.

At evaluation add **Reversed**, a diagnostic using the trained Reward
weights. Reverse the order of valid past rewards only when computing
the multiplier inputs. The temporary regression and physical predictor
keep their correct inputs. This retains the set of observed scores but
changes their alignment with readings. Slow trends can persist under
reversal, so the diagnostic cannot establish causal relevance.

For a second evaluation-only diagnostic, **Magnitude**, reuse the Motion
weights and replace each valid gain input on a wire by the root mean
square of its valid clipped changes. Leave padded rows at zero. This
preserves the size of the motion while removing its sign and temporal
pattern. A loss can also reflect feeding the learned gain unfamiliar
inputs. Neither diagnostic alters the history used to predict movement.

## Matched pretraining

Use training seeds 90–95. For each pair keep the initialization, all
4,058 parameters, minibatch order, objective and optimizer fixed. Use
4,096 episodes of 32 decisions with the original units, four development
physics families and the original layouts of 1/1, 2/2, 4/3 and 6/2
readings and motors. Use the same [varied goal labels](goals.md)
as the earlier weighting study. Make eight passes with batches of 128,
giving 8,192 Adam updates at 0.002. No evaluation trajectory is used in
training. Reversed and Magnitude require no additional training runs.

## Tests and interpretation

Freeze model weights while continuing to update the eight-outcome
memory. Each visit lasts 200 decisions at 100 ms per decision. Preserve
the original eight opening random actions, 15% further exploration,
25 proposals and two-step planner. Reset the controller between visits.
Each training seed contributes four matched instances per test, in
successive blocks of four. Keep initial bodies, exploration draws
and proposals paired across methods. Different commands can lead to
different trajectories.

1. **Primary test.** On seeds 16000–16023, use the [unit tests](integration.md#can-varied-training-units-prevent-the-loss)
   with five shuffled readings and three motors. Reduce the three extra
   readings to a quarter of their size. The hidden reward optimum
   reverses after decision 100. Compare Reward minus Motion on mean
   reward during decisions 101–200. Average slide, lattice, rotors and
   contact within each instance before computing paired wins and the
   six training-seed means.
2. **Controls.** Repeat with original units and with independent random
   units for every wire, sampled uniformly in log space from 0.25 to 4.
   Preserve the earlier shuffling and rescaling streams 707 and 709.
   Compare Reward against Reversed and Motion against Magnitude in
   all three settings.
3. **Transfer.** On seeds 16100–16123, compare whole-visit native reward
   on the tracker and robot arm separately. Include zero motor commands
   as an absolute reference. Both bodies keep their native wiring and
   reward rules.

A positive primary difference across training seeds would support the
new representation on the quarter-size test. Check for regressions in
the original units and on the two native bodies before recommending a
change. Evidence for using the timing of rewards also requires an
advantage over Reversed. Only the multiplier inputs are invariant to
positive unit changes on a fixed history. Absolute readings, prediction
errors and the temporary regression can still depend on scale. The
Motion comparison changes both normalization and access to rewards.

## Related work

[Bertinetto and colleagues](https://arxiv.org/abs/1805.08136) trained
representations by differentiating through a small regression problem.
The existing controller already uses this principle for recent rewards.
[Iwata, Kumagai and Ida](https://proceedings.mlr.press/v258/iwata25b.html)
learned to assign regularization weights from a small task dataset across
different feature spaces. Here the network uses completed observations
to scale features in both the base prediction and temporary fit. The
eight products and the control experiment are specific to this study.

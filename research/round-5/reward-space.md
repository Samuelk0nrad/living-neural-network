# Does pretraining across reward shapes improve inference of a held-out objective?

## Rationale

This experiment keeps the existing centered `ContextPredictor`, temporary
eight-outcome reward fit, physical predictor, optimizer and two-step planner.
It changes only the distribution of scalar reward labels used during
pretraining. The hypothesis is that fitting reward residuals from a wider
distribution of smooth functions teaches the existing feature space to use a
short history of outcomes on a reward shape absent from training.

This is a meta-learning hypothesis, not a claim that arbitrary rewards can be
identified. Xu et al. train a prior over reward functions specifically for
few-demonstration inference and explicitly assume test tasks come from the
training task distribution ([Meta-IRL, ICML 2019](https://proceedings.mlr.press/v97/xu19d.html)).
Rakelly et al. define task variation to include reward functions and infer
task context from observed transitions, while separating task inference from
control ([PEARL, ICML 2019](https://proceedings.mlr.press/v97/rakelly19a/rakelly19a.pdf)).
The protocol therefore tests one held-out objective family and reports
reward prediction separately from control. Inverse-reward identifiability
results show that policies can be compatible with multiple reward functions;
claims must remain bounded by the observations and task distribution
([Cao, Cohen and Szpruch, Identifiability in IRL](https://arxiv.org/abs/2106.03498)).

## Matched pretraining

Train six paired initializations, 270 through 275, using the same four
layouts, worlds, episode order, starting weights, minibatches, optimizer,
learning rate, and budget as `balanced.fit(init, "motion", True)`: 4,096
episodes of 32 decisions, eight passes, 128 examples per minibatch, and
8,192 Adam updates. The baseline uses exactly that existing centered-motion
recipe and labels.

Use a separate random stream keyed by training seed, 755, sensor count
and motor count for choosing the relabeled episodes and their functions.
For the diverse condition, retain the baseline labels on half of the
episodes. Relabel the other half with a seeded random smooth scalar function
of the same first `min(2, sensors)` readings, sampled independently for each
episode. Use exactly 12 random Fourier features, frequencies drawn from
`Normal(0, 2²)` and phases from `Uniform(-pi, pi)`. Average the cosine features
and apply `tanh(2 * mean(cosine))` to keep labels bounded in `[-1, 1]`. Keep
function parameters hidden from the model. The number of features and scales
are fixed before evaluation.
The same physical observations and commands are used for both conditions;
only the scalar reward labels differ. Do not include an annulus, ring,
preferred radius, evaluation goal, test seed or test function parameters in
training. Both conditions have identical architecture, parameters, training
and closed-loop evaluation budgets.

## Held-out evaluation

Use the four generated families, five readings and three motors from
`ring.py`, with paired seeds 34000–34023 (four seeds per initialization).
The center objective is the existing first-two-reading score. The ring
objective is the held-out annulus of radius 0.6 and width 0.3 in `ring.py`.
Run a fresh agent for each condition and feedback, with the same initial
state, sensor wiring, physics, exploration draws and proposals. Each visit
uses the standard 200 decisions, eight initial random commands, 15 percent
exploration, 25 proposals and two-step planning. The learner receives the
assigned scalar feedback only. Its action occurs before the reward for that
action is observed.

For each model and seed, record ring feedback and center feedback outcomes,
scoring both realized trajectories on both reward functions. Record plans,
changed commands and first divergence as in `ring.py`. Keep zero-command and
fixed-random-command controls for baseline runs. Confirm same-command
physical observations are identical across feedback assignments and that
exploration commands remain paired.

### Reward prediction under controlled coverage

Closed-loop action differences can change the states available for reward
prediction. Therefore also measure inference on a pre-generated, common
exploratory trajectory for each family and evaluation seed plus 1,000 (seeds
35000–35023). Drive it with the scheduled random command stream and record the
initial reading before the first command. Update motion history after each
transition with the same `core.advance` normalization as the live agent.
Score the first query only after eight complete outcomes have entered context;
exclude those eight warmup queries. For both center and ring labels separately,
use actual next readings as input to the frozen reward model and compute RMSE.
Compare a cold query with the same readings and motion history but all reward
validity bits masked, and a warm query with the latest eight genuine outcomes.
The query outcome itself must not enter context. Report center and ring warm
and cold RMSE separately from control. State coverage and the 192 available
queries must be identical across both pretraining conditions.

## Primary comparisons and interpretation

For control, report last-half ring score under ring feedback minus ring
score under center feedback, and center score under center feedback minus
center score under ring feedback. Also show absolute cross-scored means,
paired wins, four-family means and six initialization means. Compare ring
feedback control with both zero and fixed-random controls. Average the four
families within each test seed before paired summaries. An improvement
requires positive overall mean and positive means on at least five of six
initializations; apply that rule independently to comparison with center
feedback and the absolute-control requirement.

For inference, report warm and cold reward RMSE and their paired difference,
first over all fixed-coverage queries and then per family and initialization.
An inference improvement requires lower warm RMSE for the diverse condition,
positive warm-versus-cold improvement, and a positive paired advantage in at
least five of six initializations. Do not use a control-score gain to claim
better reward inference if the held-out prediction metric does not improve.

These tests support claims only for the sampled smooth-function distribution,
the held-out annulus and evaluated state coverage. Similar rewards on the
visited states may be indistinguishable; a stationary body may already be
near the ring; and a correct reward predictor can still fail if the learned
dynamics or planner cannot reach high-reward states. Report coverage and
absolute control baselines to expose these cases.

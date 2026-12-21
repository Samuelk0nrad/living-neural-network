# Which movement should teach the model to score actions?

Exploratory follow-up fixed on 21 December 2026 after the
[fresh decision measurements](fresh-decisions.md) and before training
these variants. They reuse the same evaluation starts. They cannot
provide independent confirmation, change the nomination or replace the
live default.

## Motivation and research

The All pairs model missed 0.025487 reward per decision on the
original model's histories. Substituting exactly measured positions
reduced this to 0.019123. Most of the cost remained. That can happen
when the goal is ambiguous, a reward depends on an event between
measurements, or the scorer generalizes poorly. There is also a
training question. The scorer always learned from forecast readings.
An unreliable forecast may make the relationship between a reading
and its reward harder to learn.

[Dreamer, section 4 and equations 9–10](https://arxiv.org/pdf/1912.01603#page=6)
learns to predict reward from a latent state inferred using observations.
[Plan2Explore, algorithm 1 and section 5.1](https://proceedings.mlr.press/v119/sekar20a/sekar20a.pdf#page=3)
can fit a reward predictor by labeling past experience after exploration.
[TD-MPC2, equations 2–3](https://arxiv.org/pdf/2310.16828#page=4)
jointly trains latent predictions, reward and value with a stop-gradient
target for its representation. None tested our choice of inputs or
our controller. We borrow the idea of separating the supervision for
dynamics from the supervision for scoring alternatives. Our only inputs
during control remain the live readings, commands and reward history.

## Two controlled versions of post-training

Reload each of the twelve frozen physics checkpoints from the
[stage study](stages-protocol.md). Keep the original data pool,
minibatch order, optimizer restart, 4,096 second-phase updates, motion
loss, reward labels and All pairs objective on the 21-action sets.
For both ordinary pairs and larger sets compare the following.

| Training | Readings supplied to the scorer during training | Does reward error change motion parameters? |
| --- | --- | --- |
| Physics first, already tested | Forecast | Yes |
| Detached | Forecast | No |
| Measured | Current reading plus measured displacement | No |

During the second phase all three continue learning to predict movement
at both steps. All second-step motion predictions still start from the
network's first forecast. Compute temporary reward corrections from the
same real prefix. No alternative reward or endpoint enters that prefix.
The measured inputs are training targets available on the simulator
copies. **Every controller must score its own forecasts when deployed.**

Use the same data, initialization and optimizer for Detached and
Measured. Because the motion parameters receive only movement gradients
and the optimizer works per parameter, their final motion weights
must be identical. Verify that directly. The reward weights should
differ. At the same initial weights, Detached must predict the same
rewards and give the same reward-parameter gradient as Physics first.

## Comparisons

The main comparison is Measured against Detached. It isolates the
reading used for reward training. Compare each against Physics first
to see the overall control effect and the effect of stopping the
gradient. Keep the same 96 starts over eleven bodies, four timing
conditions, goal and motor changes. Compare equal-weighted seven-body
mean reward with the previous ten-of-twelve rule at both main timings
and all earlier failure and protected-measure vetoes. Show the
10,752 paired decisions under the unchanged driver. Report both the
cost of the choice using forecasts and the diagnostic cost when
given correct readings after the fact. Check that the common observations
and choices agree with the earlier studies. No tuning on this test.

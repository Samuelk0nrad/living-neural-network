# Does adaptive reward history transfer to other trained networks?

21 December 2026. Recorded after the [fit 341 comparison](adaptive-results.md)
and before training on seeds 520–531 or measuring starts 68000–68095.
The newest fixed-file comparison improved ring feedback and reversal
scores but had more ordinary drone crashes. The default stays at 460.
Here we ask whether the same change tends to help a new model from
the same training process. No new history lengths, selection rounds
or fallback rules are part of this test.

## Keep the weights identical within each pair

Train twelve new networks with the [80 ms recipe](control.md).
Each has 4,058 parameters, 4,096 generated episodes, a two-step
objective and 8,192 updates. Reuse each new file twice. Give the
two copies the same timing, motor menus, simulator starts and
feedback conditions. Keep the weights frozen in every evaluation.

1. The reference uses the latest eight rewards.
2. The only alternative uses the [chosen estimator](adaptive-choice.md).
   It uses errors on two recent rewards to combine estimates from up
   to eight and sixteen observations. Sensor gains and movement
   predictions use eight movements in both models.

Use eight new starts per training run, 20 seconds per visit, 5,000
proposals per model and visit. Include zero commands as a separate
control. Use the same eleven bodies, hidden goal tests, moving goal,
motor reversals, tank target change and four delay conditions as the
[motion comparison](motion-protocol.md). No held-out mechanism is
new to this project. The training seeds and evaluation starts are new.

## Decision and interpretation

Compare the seven primary bodies equally. Report changes on the other
four bodies separately. Use 20,000 paired resamples of twelve whole
training runs with `default_rng(619)`. Report counts of positive pairs
and all recorded failures. An improvement in ring feedback benefit
or after reversal counts as consistent for that measure only if the
mean improves and at least ten of twelve pairs improve.

Keep the [previous decision rule](motion-protocol.md) for whether to
recommend a change to the general training and control method. Require
consistent gains at ordinary and 40 ms timing separately, no increase
in any ordinary failure total, and no consistent losses in the same
body, goal, switching and longer-delay checks. A consistent loss has
a negative mean and at least ten negative fit differences. Keep the
fixed-file decision separate regardless of the outcome. Do not select
an individual network from this test.

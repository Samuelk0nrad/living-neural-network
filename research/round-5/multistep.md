# Does training on the model’s own forecasts help it plan?

The two-step planner feeds its first predicted change back into the
network. Ordinary training gives it a measured change instead. Here we
let later mistakes train the first prediction too. Every target comes
from a recorded simulation with the same commands. The separate
[branch experiment](branches.md) asks what happens when a second model
supplies additional labels.

## Why these comparisons?

- [Yang and colleagues, equation 2](https://proceedings.mlr.press/v100/yang20a/yang20a.pdf#page=3)
  predict each movement using earlier predictions and compare it with
  the measured movement. Errors made on successive movements can add up
  or cancel. A loss on the resulting position tests a different property.
- [Hafner and colleagues, figure 3](https://proceedings.mlr.press/v97/hafner19a/hafner19a.pdf#page=5)
  distinguish training on future observations from comparing predicted
  and inferred latent distributions. We can directly measure both wires.
  We use the observation idea without a latent model or decoder.
- [Lutter and colleagues, figure 3](https://arxiv.org/pdf/2109.14311#page=5)
  found that for longer training horizons prediction error could keep
  falling while planning reward fell too. Their shorter horizons motivate
  trying four steps here. [Benechehab and colleagues](https://arxiv.org/pdf/2402.03146#page=8)
  also found a strong one-step baseline in deterministic environments.
  We fix the horizon and loss weights before fitting.
- [Lambert and colleagues](https://proceedings.mlr.press/v120/lambert20a.html)
  found that one-step likelihood did not always track control reward.
  We test the actual decisions using private simulator copies and measure
  closed-loop control separately.

## Protocol fixed before fitting

For each initialization 120–125, generate 1,024 independent 32-decision
episodes equally divided between the four [training families](worlds.md).
Use randomized physics, two readings and two commands. Keep the tether
closed. Give three identical copies of the 3,745-weight predictor the
same 32,768 measured transitions, grouped into non-overlapping blocks
of four within each episode. Shuffle blocks in the same order each pass.
Use 32 blocks per batch, 16 passes and 4,096 Adam updates at 0.002.
Each model predicts 524,288 changes during training. Differentiating
through history requires extra computation.

| Condition | History inside each block | Error scored at each step |
|---|---|---|
| `teacher` | Measured changes | Predicted minus observed change |
| `delta` | Predicted changes | Predicted minus observed change |
| `path` | Predicted changes | Sum of change errors since the block began |

Use the existing pseudo-Huber loss with unit 0.1, averaged equally over
steps, examples and wires. For `path`, sum errors before applying the
loss. This gives earlier errors more opportunities to affect the loss.
Every block begins with up to eight preceding measured action and
response pairs, padded on the left with zeros. At step k the model
receives only its current history and command k. As in the planner, clip
normalized feedback to ±4 and leave the prediction in the loss unclipped.
Backpropagate through all four steps, including the feedback clip. No
reward, body identifier, physical constant or future observation enters
any rollout. No additional parameters or online updates are used.

## Development measurements

1. **Forecasts.** Evaluate on 64 fresh episodes per training family and
   on separate 200-decision random replays on the arm, delayed arm and
   raw drone. Starting after eight measured commands, restart forecasts
   every eight decisions on the real history. Report root mean square
   error in cumulative change at 1, 2, 4 and 8 decisions in original
   units and the corresponding error from predicting no movement.
   Eight steps tests beyond the training horizon.
2. **Command choice.** At replay offsets 8, 32, …, 176, fork the simulator
   for each of the 25 grid commands held for two steps. Compute the
   measured final squared goal distance for the model’s choice minus
   the best measured distance on this grid. Lower is better. These private
   probes never enter a history or change the replay. This diagnostic
   matches the planner’s objective at common states. During a real visit
   it replans after each action and can encounter different states.
3. **Control.** Run the unchanged frozen two-step planner and exploration
   schedule from `scale.test` with four paired lives per initialization
   (19000–19023). Compare whole-visit mean reward separately on the two
   arms. Also report the first five seconds, one-step action-effect error,
   drone reward and crashes. One-step effects on the delayed arm are zero
   by construction, so two-step choices are especially informative there.

The primary comparison is `path` against `teacher` on eight-step drift and
whole-visit reward on each arm. Report `delta` against the same baseline
to separate feedback from changing the error measure. Compare paired
differences for all six training seeds, averaging the four lives within
each seed. The 24 lives share six trained networks per condition. A gain
in forecasting alone cannot establish improved control.

Run from the repository root with

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m lab.continual.multistep --jobs 3 --output lab/.cache/multistep/results.json
```

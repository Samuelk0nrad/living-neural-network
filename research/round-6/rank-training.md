# Can the model learn which of two commands will work better?

**Training on two possible outcomes helped when the model put less
weight on its last few rewards.** On the seven development bodies, a
model trained to compare a random command with zero beat the old default
in 70 of 84 paired visits. It also fell or crashed less often. But
reducing the effect of recent rewards made adapting to changed goals
harder. We kept both the training recipe and a way to vary how much the
model relies on short-term experience for [further tests](protocol.md).

These are exploratory results from **three** training runs, used to
choose what to try next. The seven bodies were already public. The
runs do not measure performance on physical robots or on the separately
reserved test mechanism.

## How a training example works

Imagine a mass already moving left. If we keep its motors still for
another 200 ms, it may continue left. If we drive the motors to the
right, it may slow down but still finish left of where it began.
The training question is whether pushing improved the outcome compared
with leaving the motors still. The network gets to learn this from
two copies of the *same* simulated moment.

1. Generate a trajectory with a random command every 100 ms. At
   decisions 4, 8, 12 and so on through 32, copy the state before
   sending the next command.
2. On one branch, repeat the recorded command twice. On the other,
   send either its negative or zero twice. Hold each command over
   the same five 20 ms physics ticks used in the viewer.
3. Give both predictions exactly the same earlier readings, commands and
   scores. Each branch predicts its own second step from its first
   forecast. The model receives no measurements from between the
   forecast steps.
4. Train on the motion and reward at both endpoints. In the contrast
   conditions, also measure how far the predicted **difference between
   the two mean rewards** was from the observed difference. The
   original trajectory continues with its original random commands.

This extends the [two-step forecast](../round-5/center-path.md) and
[paired motion study](../round-5/action-effect.md) to compare rewards.
Two opposite commands can have the same harmful effect, so we also
tried a zero command as the alternative. The controller still proposes
zero and 12 pairs of opposite commands. All 25 proposals compete using
the same two-step forecast. No outcome from an unchosen command is
available to the deployed model.

The broader motivation comes from
[Farahmand, Barreto and Nikovski](https://proceedings.mlr.press/v54/farahmand17a.html),
who study learning dynamics for use in value estimation.
[Chen, Wang and Li](https://arxiv.org/abs/2608.22092) study the
information shared by alternative futures and how to learn action
effects from synchronized rollouts. Our experiment retains absolute
forecasts and adds a loss on one scalar reward difference.

## What changed during training?

Every variant uses the same 4,058 weights, the same four
[generated families](../round-5/worlds.md), four combinations of
sensor and motor counts, 4,096 trajectories of length 32 and
[shifted goals](../round-5/goals.md). The simulator draws no data
from any evaluation trajectory. Each fit collects 131,072 base
transitions. At 32,768 branch points it reuses one original
transition and simulates three more. That is **229,376 simulated
transitions** per fit, including 98,304 extra transitions compared
with ordinary training.

Each update uses 128 scored endpoints. A branch batch contains
32 starting histories and four endpoints per history. Eight passes
give 8,192 Adam steps at 0.002. The two mixed variants interleave
shuffled minibatches of ordinary one-step examples and branch
examples, with four passes over each dataset and the same number
of updates. The temporary reward fit uses the existing 0.01 ridge
penalty throughout training.

Let `e₁, e₂` be the predicted reward minus the measured reward for
the two endpoints of the recorded command. Let `e₃, e₄` denote the
same errors for its alternative. The
[training code](../../lab/continual/rank_training.py) uses the following
additional term on top of motion loss and absolute reward error.

```text
d = (e₁ + e₂ − e₃ − e₄) / 4
additional loss = weight × mean(d²) / 2
```

The half-difference keeps `d` in single-command units. Reversing the
order of the two branches negates `d` and leaves the loss unchanged.
The implementation supplies the corresponding extra signed derivatives
to the existing reward gradient and corrects its returned scalar loss.
The [unit tests](../../lab/tests/test_rank_training.py) check direct
predictions, numerical derivatives for all 16 parameter groups,
copied-state labels, history isolation and branch-order symmetry.

## How much of the gain came from training?

The [development screen](../../lab/continual/screen.py) uses training
seeds 330–332, four paired simulation seeds per fit, 43000–43011 in
total, and one 20-second visit per body and seed. All runs keep the
first eight random commands and 15% exploration thereafter. Weights
stay fixed throughout testing.

The entries below are mean rewards over seven equally weighted bodies.
Higher is better. Each column changes the penalty on the temporary
fit to the last eight real rewards **only during control**. A higher
penalty typically reduces that correction. Dashes mark settings we
did not try.

| Recipe | Alternative | Weight | 0.01 | 0.3 | 1 | 3 | 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| Original centered | — | — | −0.27525 | — | −0.07863 | — | — |
| Original two-step | — | — | −0.27096 | — | −0.06854 | — | — |
| `fork` | Opposite | 0 | −0.27439 | — | −0.06946 | −0.07568 | — |
| `gap` | Opposite | 12 | −0.27924 | −0.10840 | −0.05589 | −0.04335 | −0.07004 |
| `strong` | Opposite | 60 | −0.27204 | — | −0.07101 | −0.07425 | — |
| `zero_fork` | Zero | 0 | −0.28998 | — | −0.12941 | — | — |
| `zero` | Zero | 12 | −0.27292 | — | −0.08821 | −0.08472 | — |
| `zero_strong` | Zero | 60 | −0.27343 | −0.10631 | **−0.02631** | −0.04173 | −0.05118 |
| `mix_strong` | Opposite | 60 | −0.28811 | — | −0.07478 | — | — |
| `mix_zero_strong` | Zero | 60 | −0.27140 | — | −0.08551 | — | — |

The first run screened opposite commands. We then tried zero,
mixed training and different penalties on the same development set.
We added the matched `zero_fork` control after seeing promising
`zero_strong` results. The table covers 25 exploratory settings on
eight training recipes plus the two reference models.

- **Changing the penalty alone** improved the old default by 0.19662
  at penalty 1. This accounts for much of the 0.24894 gain over that
  default. Using the branch model with its original penalty of 0.01
  gained only 0.00182.
- **Changing the training at penalty 1** gained 0.05232 compared with
  the original centered model and 0.04222 compared with ordinary
  two-step training. Both comparisons favored `zero_strong` in 59
  of 84 visits and all three fit means.
- **Isolating the contrast term** gained 0.10309 in 62 of 84 visits
  compared with `zero_fork` at penalty 1. These two conditions also
  matched branch labels and training order. The three fit differences
  were +0.07371, +0.15556 and +0.08001.

| Body | Old default | `zero_strong` with penalty 1 | Wins over default | Falls or crashes, default → changed |
|---|---:|---:|---:|---:|
| Sliding arm | −0.266 | +0.562 | 12/12 | — |
| Two-joint arm | −0.068 | −0.077 | 6/12 | — |
| Planar drone | −0.882 | −0.845 | 10/12 | 162 → 150 |
| Cart and pole | −0.446 | −0.316 | 11/12 | 173 → 153 |
| Tracker | +0.141 | +0.551 | 12/12 | — |
| Quadcopter | −0.527 | −0.524 | 7/12 | 132 → 125 |
| Rover | +0.122 | +0.465 | 12/12 | — |

The two-joint arm lost 0.009 on average. The quadcopter still crashed
more than ten times per visit and gained less than 0.004 in mean
reward. These differences matter when choosing a shared controller.

## Do the choices themselves improve?

We also replayed all 84 original centered trajectories. At each of
[12 prespecified planned decisions per visit](../round-5/candidates.md),
each observer scored the same proposals using the same actual history.
Only after all observers had chosen did the evaluator run each of the
25 commands twice on private simulator copies. This gave 25,200 held
commands over 1,008 starting states. The original controller always
determined the next state. Every original visit mean was reproduced
exactly.

The numbers are measured rewards over those 200 ms, including resets.
The last column is the highest realized reward available among the
proposals, known only in hindsight.

| Starting state | Old default | Default, penalty 1 | `zero_fork`, penalty 1 | `zero_strong`, penalty 1 | Best available |
|---|---:|---:|---:|---:|---:|
| Sliding arm | −0.27581 | −0.27060 | −0.26780 | −0.26491 | −0.23595 |
| Two-joint arm | −0.05999 | −0.03931 | −0.02833 | −0.02675 | +0.10709 |
| Planar drone | −0.90109 | −0.89765 | −0.90055 | −0.90038 | −0.88145 |
| Cart and pole | −0.62312 | −0.59997 | −0.59818 | −0.59423 | −0.57219 |
| Tracker | +0.12845 | +0.15812 | +0.15593 | +0.16655 | +0.20261 |
| Quadcopter | −0.51850 | −0.51851 | −0.51851 | −0.51852 | −0.51825 |
| Rover | +0.13002 | +0.17081 | +0.17067 | +0.17942 | +0.21201 |

The two-joint arm illustrates the limits of this check. Switching one
command on the old policy's trajectory helped immediately. Using the
new model for the entire visit gave a small loss. Later choices bring
it to different states. On the sampled quadcopter states even the
best available command barely changed the near-term score.

## What if the goal changes?

The [calibration study](context-learning.md) estimates how well the
pretrained score agrees with recent feedback. Here we applied those
same rules to `zero_strong`. For each of the 12 seeds we also ran the
four generated families with five readings and three motors. We report
last-ten-second scores on 48 visits per condition. The
[ring comparison](../round-5/ring.md) scores both copies on the ring
objective. Gain means the advantage of receiving ring feedback over
receiving center feedback. The [goal reversal](../../lab/continual/units.py)
moves a hidden goal after ten seconds. The final column changes the
units of the sensor readings as well.

| Model and use of feedback | Seven bodies | Ring | Ring gain | Reversal | Reversal with random units |
|---|---:|---:|---:|---:|---:|
| Original centered model | −0.27525 | +0.31259 | +0.35235 | +0.22323 | −0.01336 |
| Contrast, original penalty | −0.27343 | +0.30358 | +0.44528 | +0.30906 | +0.03049 |
| Contrast, penalty 1 | −0.02631 | +0.15679 | +0.12521 | +0.04961 | −0.01478 |
| Contrast, retain one tenth | −0.05103 | +0.15322 | +0.14719 | +0.04461 | +0.01180 |
| Contrast, half slope | −0.09448 | +0.38883 | +0.44891 | +0.19080 | +0.01654 |
| Contrast, full slope | −0.06823 | +0.36758 | +0.41521 | +0.20239 | +0.00976 |

A fixed penalty of 1 was strong on the seven familiar tasks but
gave up much of the reward after the reversal. Full-slope calibration
kept more of the model's ability to respond to new objectives. Even
that version trailed the default on the reversal. The
[selection study](../../lab/continual/selection.py) calls this
training recipe `contrast` and tests several ways of using it on
new seeds.

## Reproduce the development comparisons

From the repository root, run the following to refit all models and
save the visit scores, changed-goal pairs and candidate audit.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m lab.continual.rank_training --jobs 3 --output lab/.cache/r6/rank-study.json
uv run --locked python -W error -m unittest lab.tests.test_rank_training
```

To rescore existing fitted weights, pass `--from-cache lab/.cache/r6`.
That option expects the original `centered` and `path` archives under
`reference/` and all eight training variants under `rank/`, each named
`{variant}-{init}.npz`. The numeric weights use the original centered
format. Inference settings belong to a trial. Loading the archive alone
uses a penalty of 0.01.

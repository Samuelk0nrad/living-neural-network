# Round 9 · Can the reward estimator choose better commands?

22 December 2026. Recorded before running the comparisons.
Only two questions are in scope. Can the network learn better
features by training through the adaptation used during deployment?
Can the same estimator learn how different sensors jointly affect
reward? The [previous round](../round-8/README.md) found that even
perfect future sensor endpoints left much of the cost of the
model's chosen actions. This motivates investigating the scorer.
It does not establish that the remaining loss is recoverable.

## Where the model differs today

Our reference is **Original training**, the 4,073-parameter small
attention predictor in the [Round 8 decision test](../round-8/fresh-decisions.md).
It missed 0.024961 reward there. This is a training recipe for
independently fitted networks. The live default is still Fit 460.

- [The GPU objective](../../lab/continual/attention/accelerated.py)
  already differentiates through a ridge regression on eight real
  outcomes with penalty 0.01. It uses the full fitted correction.
- [Loading the file](../../lab/continual/attention/motion.py) changes
  that penalty to 0.001. [Slope calibration](../../lab/continual/context_learning.py)
  reduces the varying part of the correction when the prior already
  predicts the variation in reward. It preserves the mean correction
  on the valid samples. Its own slope denominator uses 0.001.
- [Adaptive 8/16](../../lab/continual/adaptive_reward.py) fits two
  regressions on up to eight and sixteen observations, setting
  aside the latest two completed outcomes. It estimates a clipped
  mixing fraction by predicting those two outcomes, then refits
  both regressions including them. This requires up to eighteen
  stored outcomes. Until the longer prefix has extra evidence it
  uses the short fit. Exact ties use the short fit. Every gain
  computation uses the same latest eight movements, including
  during calibration. No future branch is available.

The earlier [training penalty study](../round-6/train-penalty.md)
found a loss from reducing the training penalty alone in an earlier
architecture. [Calibrating](../round-6/context-learning.md) and
[extending the context](../round-6/adaptive-results.md) at deployment
were separate studies. Matching more of the computation may help
or amplify noise. None of the three changes is assumed beneficial.

## Why these two tests

[Bertinetto et al.](https://arxiv.org/abs/1805.08136) differentiate
through small ridge regression problems to learn features that
support rapid adaptation. [Harrison et al., ALPaCA](https://arxiv.org/abs/1807.08912)
learn features and a prior for online Bayesian regression. These
are precedents for training through the actual small-data update.
Our estimator uses a point prediction with a calibrated ridge
correction. It does not estimate a posterior distribution.

[Zaheer et al., Deep Sets](https://arxiv.org/pdf/1703.06114#page=3)
describe shared transformations and symmetric pooling for unordered
inputs. [Lee et al.](https://proceedings.mlr.press/v97/lee19d.html)
use attention to model interactions in sets. Here the current
predictor already shares sensor weights, pools them, applies an
output nonlinearity and solves on their combined features. Its
features for a given reading are computed per wire before pooling.
We will let the other readings modulate these same features.
No sensor names, body labels or separate controller are introduced.

## Training interventions

Use the original paired examples and learning objective. Cross three
binary training choices in a complete eight-cell experiment. All
evaluations use the unchanged live rule including all three features.

| Name | Ridge penalty | Fit and mix 8/16 | Slope calibration |
| --- | ---: | --- | --- |
| original | 0.01 | No | No |
| ridge | 0.001 | No | No |
| window | 0.01 | Yes | No |
| ridge-window | 0.001 | Yes | No |
| slope | 0.01 | No | Yes |
| ridge-slope | 0.001 | No | Yes |
| window-slope | 0.01 | Yes | Yes |
| matched | 0.001 | Yes | Yes |

Differentiate through every active solve, the calibration fraction,
both predictions of the held outcomes and the mixing coefficient.
Use exact ties and clipping as at inference. Keep the 0.001 in
the calibration slope independent of the ridge factor. Confirm
cold starts, padding, saturation, ties and interior derivatives
against the existing CPU path. Motion always uses eight steps.

Add two training variants to each of **original** and **matched**.
For sensor i let hᵢ be its vector of 24 learned features after
the existing motion gain. Replace it in both the prior and the
temporary fit with

```
hᵢ × (1 + tanh(cᵢ W))
```

- **Cross** uses the mean of h over the other sensors at that same
  instant for cᵢ. Use zero if there is only one channel.
- **Local** uses hᵢ itself for cᵢ. It is the same-size control for
  the extra nonlinearity and parameters.

Use one shared 24 × 24 matrix W initialized to zero. This starts
both at the original function, adds 576 trainable weights to either
and permits no leakage between commands, times or examples. IDs are
`cross`, `local`, `matched-cross` and `matched-local`. Verify the
symmetry under wire permutations and the absence of cross terms
in the added local transform. All twelve models train jointly on
motion and reward. No additional policy or per-body rule is fitted.

## Matched resources and new data

Use training seeds 900–911 with the same base weights, 32,768 generated
visits per seed, 262,144 two-command forks, goal translations, 0/40 ms
delay, four training families and four sensor/motor layouts. Retain
up to eighteen earlier reward records from the very same paths.
Check that truncating the packed history to eight reproduces the
old data. Every fit runs the same 8,192 Adam updates in the same
order at batch size 256, learning rate 0.002, comparison weight
60. Use 32-bit GPU training and 64-bit CPU evaluation. Record time
and peak GPU allocation. Match examples and updates. Wall time can vary.
As a reproduction check refit the old baseline at seed 800 and
require it to match the Round 8 file before interpreting the study.

No additional goal inference, learner-generated data, transition
reward supervision or continual updates are part of this test.
Use the first seed, 900, for any illustrative checkpoints. Do
not choose a file based on how well a demonstration looks.

## What counts as evidence

**First measure the cost of the selected command.** The new original
controller drives all seven main bodies on 96 new starts per body
(140000–140095, eight per training seed) at ordinary and 40 ms
timing. Every observer sees identical real histories and candidate
commands. Use the same eight decision times as [Round 8](../round-8/protocol.md).
Commit each choice before simulating any alternatives. Regret is
the best two-step mean reward in the set minus the chosen command's
mean over the same 160 ms. Include ties and failures. This gives
10,752 paired decisions per model. Match the driver to its full
visits exactly. Report forecast errors, the best rate excluding
all-tied situations and the cost with true endpoints as diagnostics.
Check each body and omit each in turn. Repeat the diagnostic with
the old Round 8 drivers on their original starts as a bridge to
0.024961. Pair the new seed with the old seed 100 lower. Keep this
second set separate from the primary evidence.

**Then measure driving.** Every model drives its own 20-second
visits on all eleven bodies and the same new starts. Keep 250
decisions with 5,000 total candidates, replanning after 80 ms.
Test ordinary timing, constant 40 and 60 ms delays, a surprise
60 ms delay, ring, reversed and moving goals and motor swaps.
Report individual transfer mechanisms separately. The held-out
bodies are absent from training, but have been studied in earlier
rounds. Fresh starts do not make those designs unseen to the researchers.

**Decision rules.** Pair entire training seeds. Use the same 20,000
paired bootstrap draws (seed 9109) throughout. The three primary
regret contrasts compare `matched`, `cross` and `matched-cross`
with `original`. Require a lower mean, a 95% interval below zero,
at least ten of twelve fits better and a one-sided paired sign test
passing Holm correction across the three contrasts at 0.05. Exclude
ties from the sign test only. Report effect sizes against every
matched reference. To credit interactions specifically require
a reduction against Local at the same settings too, with at least
ten fits and an interval below zero. For the combination, also
check each single intervention. Other effects are diagnostic.
A benefit that reverses when a single body is removed is narrow.

For a control recommendation also require the [existing whole-visit
checks](../round-8/protocol.md) against Original. Both main reward
means must improve with at least ten paired wins each. Veto a
consistent protected loss or an increase in any ordinary planar
crashes, cart falls or quad crashes. A recipe that only improves
decisions cannot qualify for deployment. The
current default stays unless a separately tested file passes the
project's deployment comparison. If a substantial effect suggests
a refinement within these two questions, record it separately
before testing on further fresh data. Never pool a follow-up
with this primary study or pick a new winner on the same starts.

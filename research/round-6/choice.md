# Model choice before confirmation

21 December 2026. This note freezes the choice under the [protocol](protocol.md).
No policy has been evaluated on the tray or on the confirmation seeds yet.

## Choice

Use **reach-zero with full slope calibration and a temporary fit penalty
of 0.001** (`reach-zero / p0.001`). Use the same settings on every body.
Keep initialization 360 for the viewer even if it is weak. Only this
candidate can replace the default in this experiment.

- Preserve all 4,058 trainable values, the original training penalty
  of 0.01 and the shared two-step planner.
- Generate 4,096 episodes of 32 commands in the four training families.
  At each fourth command, fork from the state before executing it.
  Measure the actual command held for two steps and zero held for two.
  These forks cost three extra simulator steps per branch point.
- In half of the training episodes, use a randomly selected state
  reached on the main path as a goal. Translate the training goal
  readings and recompute rewards on the prefix and all forks consistently.
  The other half use the original distribution of shifted goals.
- Train motion, endpoint rewards and the difference between the two
  mean rewards together. Give the squared error in half the difference
  a weight of 60. Use 32 matched pairs per update, eight passes and
  8,192 updates. The network never sees the alternative outcomes while
  choosing a live action.
- During control, fit the temporary correction on the last eight real
  outcomes with ridge penalty 0.001. Estimate the slope of measured
  reward against the pretrained prediction on those same observations.
  Retain the fraction `clip(1 − slope, 0, 1)` of the correction, preserving
  the mean prediction over that window. The slope uses a separate 0.001
  regularizer on its denominator. This is a general statistical rule
  chosen by us. The simulator never selects a controller or a setting.

## Why this model

On training seeds 340–345, we compared [23 configurations](./data/selection.json),
[16 combinations](./data/extra.json), [10 mixtures with hidden training goals](./data/mix.json)
and [14 settings for the temporary reward fit](./data/penalties.json).
These 63 complete comparisons were adaptive. Exploratory partial runs
also informed the search. They do not measure performance on new seeds.

We preferred the highest seven-body mean among models whose average
improved on **all seven** bodies, whose three crash totals did not rise
and whose ring score, benefit from correct ring feedback and reversal
score did not fall on average. These are selection preferences chosen
after exploration. The separate default criteria remain unchanged.

| Setting | Seven-body mean | Ring | Ring feedback benefit | Reversal |
|---|---:|---:|---:|---:|
| Centered default recipe | −0.279 | 0.301 | 0.430 | 0.194 |
| Reach-zero, penalty 0.01 | −0.025 | 0.276 | 0.459 | 0.140 |
| Reach-zero, penalty 0.001 | −0.040 | 0.309 | 0.493 | 0.204 |
| Reach-zero, penalty 0.0001 | −0.063 | 0.348 | 0.545 | 0.221 |

The choice gained 0.239 against the centered recipe and won 151 of
168 paired visits. It improved the main mean in all six fits, with 22
fewer planar drone crashes, 36 fewer cart falls and 14 fewer quad crashes.
The tiny ring and reversal gains were each positive in only three of
six fits. The highest raw control score sacrificed both. We are willing
to give up 0.015 mean reward for a better chance of retaining adaptation.

## Locked comparisons

Run [transfer_check.py](../../lab/continual/transfer_check.py). The case
names below are also the keys for interpreting the raw results.

| Case | What it tests |
|---|---|
| transfer | Selected model with both training and reward calibration |
| training | Identical weights with the old temporary fit |
| stronger_penalty | Identical weights with slope calibration and the old penalty of 0.01 |
| centered | Retrained previous default |
| calibration | The same centered weights with the new calibration and penalty |
| path | Previous two-step recipe, ordinary consecutive commands |
| calibrated_path | Same path weights with new calibration and penalty |
| relabel | Consecutive commands with reached goals and new calibration |
| contrast | Matched branches with original goals and new calibration |
| live | Previous fixed checkpoint, initialization 200 |
| neutral, random | Zero commands and uniform random commands |

Follow the [predeclared criteria](protocol.md) against **centered**.
For the ring, flag a consistent decline in either the score under
correct feedback or its benefit over center feedback. For the reversal
use the mean during the last ten seconds. Require the average and at
least 10 of 12 fit differences to have the indicated sign before
calling an effect consistent. Count any increase in crashes separately
on each unstable body. For resampling intervals, draw 20,000 samples
of 12 whole fit indices with replacement using NumPy default_rng(600)
and take the 2.5th and 97.5th percentiles. Keep the new tray separate
from the seven-body average.

# Does reversing the coordinate signs improve control?

**Averaging motion across two representations of the sensor readings
helped a little in development.** It improved average reward by 0.0122
and reduced quadcopter crashes by six across 12 visits. It required two
model evaluations per planned step. The reward difference was positive
in two of three training runs. Keep it as a candidate for comparison.

## What the learner sees

We used the `future` [pretraining recipe](../../lab/continual/diverse_training.py)
with [full-slope calibration](context-learning.md). A second view of a
sensor uses the opposite sign for the present reading, all past
readings and all changes. For motors the sign change applies to the
previous commands and the entire current proposal set. Rewards and
validity markers keep their original signs. Both views use the same
4,058 weights and the same eight real transitions.

For example, the model can score the same movement with positive
values to the left or to the right. After averaging, the controller
issues the selected physical command in the original coordinates.
The [implementation](../../lab/continual/symmetry.py) never reverses
the equipment during a trial. The [silent motor change](../round-5/motor-switch.md)
tested that different question. Averaging equivalent representations
is a general technique studied by
[Chen, Dobriban and Lee](https://proceedings.neurips.cc/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html).

We tested two ways to combine forecasts.

- **Separate paths** let each view forecast both steps, then average the
  predicted rewards for each proposal.
- **Shared path** first converts each predicted displacement to the
  original coordinates and averages them. Both views score that common
  endpoint and forecast the next step from it. The controller still
  compares the sum of the two mean rewards.

Every average includes the original view. Sensor and motor each add
one view with the indicated signs reversed. Joint reverses both at
once. Four uses every combination. The reward estimate is calibrated
separately in each view using only measurements available before the
decision.

On the shared path, both motor conventions give identical inputs to
the reward readout once the predicted movement is fixed. We score each
distinct sensor view once. A replay that summed the duplicates changed
12 cart or planar drone visits through rounding in close ties. Counting
each distinct readout once restores agreement with the initial test.

## Same training, same trials

We screened on training seed 330 first, then checked 331 and 332.
Each used four evaluation seeds from the [development set](protocol.md),
giving 84 paired 20-second visits across seven bodies per rule. The
baseline matches the original frozen controller on every visit.
Crashes and falls include all 12 visits of each unstable body.

| Forecasts | Mean reward | Difference | Wins | Planar crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|
| Original | −0.03645 | — | — | 153 | 156 | 126 |
| Separate, sensor | −0.02951 | +0.00694 | 44 / 84 | 153 | 154 | 126 |
| Separate, motor | −0.03782 | −0.00137 | 47 / 84 | 154 | 147 | 127 |
| Separate, joint | −0.01788 | +0.01857 | 47 / 84 | 155 | 148 | 128 |
| Separate, four | −0.03364 | +0.00281 | 42 / 84 | 153 | 152 | 127 |
| Shared, sensor | −0.02425 | +0.01220 | 47 / 84 | 153 | 152 | 120 |
| Shared, joint | −0.02266 | +0.01378 | 40 / 84 | 156 | 150 | 127 |
| Shared, four | −0.04150 | −0.00506 | 39 / 84 | 156 | 157 | 122 |

Separate paths with joint reversal gave the highest average but added
two crashes on each drone. A shared path with sensor reversal improved
mean reward on six bodies. The two-joint arm lost 0.0008. The three
fit-level differences averaged across bodies were +0.0271, +0.0214
and −0.0118. Quadcopters still averaged ten crashes per visit.

The table focuses on complete sign changes. Exploratory checks also
averaged only the motion or only the reward estimates and varied the
underlying model. On fit 330, separate joint reversal improved the
`future` model with half-slope calibration by 0.0062 but reduced the
original two-step model with the same calibration by 0.0066. The
command below reproduces the table, excluding these pilot checks.

## Does it respond to new objectives?

We ran the [ring](../round-5/ring.md) and hidden goal reversal on
the four generated families for 48 matched trials per rule. All
columns measure the second half of a visit. **Effect** subtracts
the ring reward of a controller that received center feedback from
that of its copy receiving ring feedback. Both paths are scored on
the ring. These diagnostics cover the baseline and five variants.

| Forecasts | Center | Ring | Effect | Reversal |
|---|---:|---:|---:|---:|
| Original | +0.6340 | +0.2861 | +0.4078 | +0.0714 |
| Separate, sensor | +0.6301 | +0.2619 | +0.3706 | +0.1485 |
| Separate, joint | +0.6086 | +0.2641 | +0.3649 | +0.1656 |
| Shared, sensor | +0.6370 | +0.3052 | +0.4413 | +0.1412 |
| Shared, joint | +0.6473 | +0.2640 | +0.3974 | +0.1478 |
| Shared, four | +0.6562 | +0.2614 | +0.4010 | +0.1583 |

The shared sensor version gained on the ring and reversal in all
three fits. It won only 24 of 48 individual ring trials and 29 of
48 reversal trials. After reversal it still trailed the previous
[centered model](context-learning.md) at +0.223. These results guide
selection. They do not establish transfer to new mechanisms.

## Reproduce

Run from the repository root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m lab.continual.symmetry --jobs 3 --output lab/.cache/r6/symmetry/measure.json
uv run --locked python -W error -m unittest lab.tests.test_symmetry
```

After the duplicate correction, all 672 native visits and 288
changed-goal sets matched the initial implementation. The NumPy 2.5.5
output has SHA-256
`bbeb515c24d2d586017cb1671ceb6bdf66ab12682a986954f2bacf97265b4a29`.

The [tests](../../lab/tests/test_symmetry.py) compare ordinary
forecasts to independently transformed histories, verify sign
invariance, check both shared displacements and ensure imagined
actions never overwrite real history.

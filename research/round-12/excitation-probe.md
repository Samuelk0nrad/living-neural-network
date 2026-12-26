# What does a short motor experiment reveal?

**Repeating one balanced sequence made each motor harder to identify.** With six joints and 24 commands, a local ridge fit recovered the direction of each motor’s effect with mean cosine 0.476 under repetition, 0.731 under independent white commands and 0.796 when the balanced pattern was redrawn every eight steps. Even reordering the same eight commands each period recovered most of the gap. A frozen neural model showed a smaller, less consistent benefit.

These are exploratory measurements on [LinkWorld](../../lab/continual/loop/link_world.py), a simulated planar arm with anonymous motor and sensor ports. They measure one-step identification. They do not establish that a controller earns more reward by exploring this way.

## What a local fit can recover

Each joint count used 1,024 starts. Every schedule began from the same draws of geometry, pose, wiring, motor delays and sensor calibration. The table gives mean endpoint cosine after 24 commands of 40 ms each, with total squared command matched **within each life**. The last column gives the paired difference from white with a descriptive 95% interval.

| Joints | White | Repeated | Renewed | Signed single motors | Renewed minus white |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.923 | 0.826 | 0.955 | 0.956 | +0.032 [0.026, 0.038] |
| 4 | 0.829 | 0.679 | 0.877 | 0.866 | +0.048 [0.042, 0.054] |
| 6 | 0.731 | 0.476 | 0.796 | 0.775 | +0.065 [0.058, 0.071] |

White draws each motor independently and uniformly. The [balanced generator](../../lab/continual/loop/pulse.py) selects signed, shifted, nonconstant Walsh columns. Their means and pairwise dot products vanish over a complete period of 4, 8 or 8 commands for 2, 4 or 6 joints. Repetition and renewal share the first period and amplitude. Renewal redraws the pattern every subsequent period. The single-motor control shuffles one positive and one negative pulse per port in each block of twice the joint count.

We rescaled each schedule by one positive factor per life. Mean squared command-vector length was 0.49, reduced for all schedules together if needed to respect the ±1 port limit. The [full results](probes/excitation/scheduled.csv) also include independent random signs, native amplitudes and a longer history. At six joints, removing the energy match gave 0.719, 0.475 and 0.794 for white, repeated and renewed. Extending the matched histories to 48 steps gave 0.790, 0.477 and 0.848. Extra repeats barely helped.

### Why the order matters

Delayed motors make the previous command relevant. For a period of length P, zero-mean periodic columns and their cyclic lags span at most P − 1 dimensions. Zero padding at the first step adds at most one. A six-joint fit needs 12 independent columns to distinguish all current and previous command coefficients. An eight-step repeating pattern cannot supply them, even though its six current columns are orthogonal.

At 24 steps the combined command matrix had full rank in **68.0%, 23.7% and 0%** of repeated histories in increasing joint order, versus 100% for both white and renewed histories. We counted singular values above 10⁻⁹. This diagnostic covers commands alone. It does not measure conditioning of the full regression.

To isolate timing, we kept the exact same set of simultaneous command vectors in every block. Both controls shared the first random permutation. Repeating that order versus shuffling anew gave cosine gains of +0.139, +0.227 and +0.354 for the fresh order. At six joints the scores were 0.430 and 0.784, with paired difference +0.354 [0.343, 0.365]. Full rank rose from zero to 1,023 of 1,024 lives. Changing order also changes motion during measurement. Scoring at a common initial pose still favored renewal over repetition, 0.796 versus 0.476 at six joints.

## What ordinary policy commands reveal

We also recorded 24 full-rate commands from each of two public controllers on four-joint arms. We replayed the commands and verified every original observation before comparing permutations. **The same offline ridge fit** scored all five histories. A whole-row shuffle moves all motors together. Independent shuffles preserve each motor’s values and total energy while breaking the original coordination.

| Controller | Original | Shuffle rows | Shuffle each motor | Shared circular shift | Independent shifts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Longer online | 0.614 | 0.635 | 0.803 | 0.625 | 0.793 |
| Flight Long | 0.626 | 0.638 | 0.807 | 0.642 | 0.803 |

The [independent shuffle gains](probes/excitation/policy.csv) were +0.189 [0.169, 0.208] and +0.181 [0.162, 0.199], positive for all eight fits of each controller. Against the **original policy endpoint** the shuffled estimates still scored 0.792 and 0.800. Independently shifting each motor in time also helped relative to a shared shift, while preserving each port’s Fourier magnitudes. Circular shifts introduce a wrap boundary. Replaying a permutation also breaks the original feedback relationship.

Individual ports were active. The least variable port had mean standard deviation 0.538 and 0.539 for the two controllers. The weakest linear combination of motors had standard deviation only 0.086 and 0.081, rising to 0.427 and 0.429 after independent shuffling. We measured this with the smallest singular value of the time-centered command matrix divided by the square root of the history length.

## What the frozen neural model actually predicted

This separate comparison used the first three public [Longer](capacity-design.md) fits, 1240–1242, after 8,192 physics updates and after a further 24,576 goal updates. The [pulse evaluator](../../lab/continual/loop/pulse_eval.py) supplied the real recurrent history. Each checkpoint then forecast the two opposite pulses using its native single-call readout. No weights changed. The table gives **cosine / skill** averaged over the three fits.

| Stage | Joints | White | Repeated | Renewed |
| --- | ---: | ---: | ---: | ---: |
| Physics | 2 | 0.755 / 0.732 | 0.623 / 0.739 | 0.720 / 0.816 |
| Physics | 4 | 0.593 / 0.767 | 0.543 / 0.732 | 0.610 / 0.793 |
| Physics | 6 | 0.426 / 0.560 | 0.412 / 0.524 | 0.456 / 0.623 |
| Goals | 2 | 0.309 / −0.682 | 0.296 / −0.654 | 0.324 / −0.589 |
| Goals | 4 | 0.235 / −0.319 | 0.247 / −0.281 | 0.259 / −0.251 |
| Goals | 6 | 0.198 / −0.215 | 0.194 / −0.200 | 0.219 / −0.170 |

After physics training, renewal changed cosine relative to white by −0.035 [−0.069, −0.004], +0.016 [−0.002, 0.035] and +0.030 [0.009, 0.050]. At six joints the [tip-only gain](probes/excitation/neural.csv) was just +0.001 [−0.037, 0.039]. After goal training, predicting zero had lower squared error than the renewed forecast in [all nine fit and joint-count combinations](probes/excitation/neural_by_fit.csv). The mean conceals substantial variation. With six joints and renewal, goal fits 1240, 1241 and 1242 scored 0.406, 0.417 and −0.165 on cosine.

Here each joint count used 96 separate starts, native amplitudes and float32 simulation. Repetition and renewal matched energy within lives. White could differ. The shorter 28-step draw allowed motor changes during the 24-command history in 32, 35 and 47 lives respectively. The ridge experiments used longer draws that kept wiring fixed and integrated in double precision. These differences prevent a direct comparison of the two estimators’ absolute scores.

## Measurement and limits

For each life, the regression predicts the increment of each of the 2M + 2 sensors using all M current commands, all M preceding commands and that sensor’s two previous increments. Prehistory is zero at rest. Each predictor column is normalized to unit length before ridge fitting with penalty 0.0001. We undo normalization and use the current-command coefficients because history is identical across the two test branches. Neither simulator parameters nor fork outcomes enter the fit.

For each motor, we fork the physical endpoint twice, retaining the queued command, velocity and filtered drives. Only that port receives ±0.7, with all others zero. The difference between the next two sensor vectors divided by 1.4 is the measured response over 40 ms. Neural forecasts use the same units. We use sensor identities only to score the two calibrated tip-displacement readings separately.

**Cosine** compares predicted and measured vectors across sensors, then averages equally over motors and lives. A zero vector scores zero. This keeps a few strong motors from dominating, but small effects can have unstable directions. **Skill** is one minus summed squared error divided by summed squared measured response. It tests magnitude too, giving larger effects more influence. We pool within each neural checkpoint before averaging.

Estimator choice matters. Dropping every lag changed six-joint matched cosine to 0.472 white, 0.403 repeated and 0.441 renewed. Raising the ridge penalty to 0.01 improved Longer online’s policy-history skill from −0.264 to 0.756. Its original versus independently shuffled cosine gap persisted at 0.556 versus 0.760. Poor recovery by one fit cannot establish that the information is absent.

## Replay

Run the [tests](../../lab/tests/test_loop_excitation_probe.py) and [probe](../../lab/continual/loop/excitation_probe.py) from the repository root in an environment with PyTorch 2.13.0 and NumPy 2.5.5.

```sh
export CUDA_VISIBLE_DEVICES= PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest lab.tests.test_loop_excitation_probe
python -B -m lab.continual.loop.excitation_probe
```

Default replay verifies the [22 checkpoint hashes](probes/excitation/checkpoints.csv), regenerates the measurements and checks each CSV field. Float tolerances are 10⁻⁶ relative and 10⁻⁷ absolute. Append `--out` and a new directory name to write a separate copy. No GPU, training cache or saved response matrices are needed.

| Experiment | Batches and random seeds | Descriptive 95% intervals |
| --- | --- | --- |
| P018, imposed schedules | Eight batches of 128 per size, starting at 2218000, 2218100 and 2218200. Tape length 208. | Normal approximation over paired lives |
| P030, policy replay | Fits 1241–1248, 96 lives each. Torch seed 2231000 + 100 × (fit − 1241), consecutive controller seeds starting there. Add 2000 for permutations and 4000 for shifts. Tape length 112. | Paired t intervals on eight fit means |
| P027, neural forecasts | Six batches of 16 per size, starting at 2227000, 2227100 and 2227200. | 4,000 percentile bootstrap draws of whole lives paired across patterns and fixed fits, seed 2227300 |

Batch seeds advance by one within each size. The comparisons share starts and have no correction for multiple tests. They cover these public simulations and a single 40 ms response horizon.

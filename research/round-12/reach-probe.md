# Can the controller steer a coupled two-joint arm?

[Round 12](README.md) · [Paired forecasts](pair-probe.md) · [Per-start records](local-study/reach/link-world.npz)

On targets requiring both joint angles to change, the online checkpoints held the fingertip within 0.10 arm lengths for the entire last second in **192/240 visits**. Swapping the same commands between ports reduced that to 13 holds. With zero reward input there were 11 holds. Cutting either port or freezing feedback eliminated them. Each comparison uses the same 80 starts and three trained controllers.

This exploratory development screen shows that the controllers can steer this simulated arm using feedback. The earlier paired forecast screen supplied the commands on a different arm. Here the controller chooses both commands throughout an eight-second reach. The results leave open how it uses individual readings, whether it plans explicitly and how well it transfers to other bodies.

## What counts as a reach?

Distances use full arm extension as one unit. End is final distance to the target. Late averages the last 25 post-step distances. Gain subtracts late distance from initial distance, so positive values mean the tip got closer. A hold requires all 25 distances to be at most 0.10. Reward averages all 200 post-step scores, each 2 / (1 + (distance / scale)²) − 1 with scale drawn from 0.25–0.70.

Net measures displacement from the starting tip position and path sums all tip travel. Both gives the fraction of steps when both absolute joint speeds exceeded 0.01 rad/s. Power averages squared raw commands over ticks and ports. It carries no reward penalty. Zero and random commands run once per start and pair with every fit. Other rows weight all three fits equally.

Brackets give pointwise 95% percentile intervals over starts. Each panel uses the same 8,192 bootstrap draws of 80 starts with replacement (NumPy seed 4939000). Each draw keeps all fits, conditions and scores of a start together. These intervals condition on the three fits and omit uncertainty from retraining, exploratory design choices and multiple comparisons.

## Targets requiring both angles to change

The best possible one-joint miss averaged 0.21874. In 231/240 online visits, late distance fell more than 10⁻⁶ below that start’s bound. Mean maximum absolute excursions from the two starting angles were 0.937 and 1.133 radians.

Mean initial distance was 0.62634. The tip began within 0.10 on 0 of 80 starts. The online checkpoints improved in 240/240 visits and held the target in **192/240** (80.0%, 95% interval 73.75%–85.83%).

| Controller or intervention | End | Late | Gain | Reward | Net | Path | Both | Power | Held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero commands | 0.626 | 0.626 | +0.000 | -0.157 | 0.000 | 0.000 | 0.00% | 0.000 | 0/80 |
| Random commands | 0.817 | 0.821 | -0.195 | -0.243 | 0.804 | 3.539 | 96.74% | 0.330 | 0/80 |
| Physics | 0.809 | 0.810 | -0.184 | -0.276 | 0.756 | 1.486 | 93.92% | 0.006 | 2/240 |
| Goals | 0.183 | 0.175 | +0.451 | +0.575 | 0.662 | 2.026 | 81.83% | 0.227 | 117/240 |
| Online | 0.046 | 0.046 | +0.580 | +0.834 | 0.623 | 1.384 | 75.67% | 0.119 | 192/240 |
| Swap ports | 0.695 | 0.698 | -0.072 | -0.083 | 0.789 | 2.070 | 74.15% | 0.119 | 13/240 |
| Cut port 0 | 0.448 | 0.446 | +0.180 | +0.077 | 0.558 | 1.210 | 14.75% | 0.061 | 0/240 |
| Cut port 1 | 0.487 | 0.486 | +0.140 | +0.053 | 0.489 | 1.095 | 14.45% | 0.059 | 0/240 |
| Freeze feedback | 0.901 | 0.900 | -0.273 | -0.245 | 1.035 | 16.773 | 99.48% | 0.635 | 0/240 |
| Zero reward input | 0.412 | 0.413 | +0.214 | +0.154 | 0.598 | 2.936 | 96.63% | 0.395 | 11/240 |

Holds by fit (1240 / 1241 / 1242), each out of 80, were 0 / 2 / 0 for physics, 36 / 34 / 47 for goals and 67 / 66 / 59 for online.

| Online minus reference | Gain | Reward | Holds (percentage points) |
|---|---:|---:|---:|
| Zero commands | +0.580 [+0.515, +0.649] | +0.991 [+0.898, +1.083] | +80.00 [+73.75, +85.83] |
| Random commands | +0.775 [+0.688, +0.865] | +1.077 [+0.991, +1.162] | +80.00 [+73.75, +85.83] |
| Physics | +0.764 [+0.707, +0.822] | +1.110 [+1.037, +1.181] | +79.17 [+72.92, +85.00] |
| Goals | +0.130 [+0.094, +0.167] | +0.259 [+0.198, +0.323] | +31.25 [+21.67, +40.83] |
| Swap ports | +0.652 [+0.552, +0.756] | +0.918 [+0.790, +1.044] | +74.58 [+67.50, +81.25] |
| Cut port 0 | +0.400 [+0.361, +0.442] | +0.758 [+0.675, +0.841] | +80.00 [+73.75, +85.83] |
| Cut port 1 | +0.440 [+0.387, +0.495] | +0.781 [+0.693, +0.863] | +80.00 [+73.75, +85.83] |
| Freeze feedback | +0.854 [+0.812, +0.896] | +1.080 [+1.034, +1.123] | +80.00 [+73.75, +85.83] |
| Zero reward input | +0.367 [+0.323, +0.413] | +0.680 [+0.602, +0.759] | +75.42 [+68.75, +81.67] |

## Ordinary starts

Mean initial distance was 0.47165. The tip began within 0.10 on 4 of 80 starts. The online checkpoints improved in 238/240 visits and held the target in **200/240** (83.3%, 95% interval 77.92%–88.33%).

| Controller or intervention | End | Late | Gain | Reward | Net | Path | Both | Power | Held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero commands | 0.472 | 0.472 | +0.000 | +0.154 | 0.000 | 0.000 | 0.00% | 0.000 | 4/80 |
| Random commands | 0.955 | 0.956 | -0.485 | -0.225 | 0.811 | 3.657 | 97.03% | 0.331 | 0/80 |
| Physics | 0.795 | 0.790 | -0.319 | -0.153 | 0.708 | 1.500 | 93.51% | 0.006 | 2/240 |
| Goals | 0.120 | 0.120 | +0.352 | +0.766 | 0.503 | 1.674 | 78.18% | 0.192 | 145/240 |
| Online | 0.045 | 0.044 | +0.428 | +0.902 | 0.469 | 1.112 | 74.89% | 0.098 | 200/240 |
| Swap ports | 0.582 | 0.588 | -0.116 | +0.073 | 0.531 | 1.635 | 73.80% | 0.098 | 17/240 |
| Cut port 0 | 0.325 | 0.322 | +0.149 | +0.403 | 0.348 | 0.941 | 13.72% | 0.048 | 40/240 |
| Cut port 1 | 0.358 | 0.352 | +0.119 | +0.395 | 0.332 | 0.973 | 13.67% | 0.050 | 41/240 |
| Freeze feedback | 1.025 | 1.010 | -0.538 | -0.225 | 1.015 | 14.056 | 98.93% | 0.490 | 0/240 |
| Zero reward input | 0.382 | 0.385 | +0.087 | +0.316 | 0.505 | 3.003 | 96.34% | 0.387 | 20/240 |

Holds by fit (1240 / 1241 / 1242), each out of 80, were 1 / 1 / 0 for physics, 44 / 44 / 57 for goals and 65 / 68 / 67 for online.

| Online minus reference | Gain | Reward | Holds (percentage points) |
|---|---:|---:|---:|
| Zero commands | +0.428 [+0.356, +0.504] | +0.748 [+0.646, +0.847] | +78.33 [+71.25, +85.00] |
| Random commands | +0.913 [+0.803, +1.024] | +1.128 [+1.048, +1.207] | +83.33 [+77.92, +88.33] |
| Physics | +0.747 [+0.683, +0.813] | +1.055 [+0.992, +1.120] | +82.50 [+77.08, +87.50] |
| Goals | +0.076 [+0.050, +0.105] | +0.136 [+0.096, +0.180] | +22.92 [+14.17, +31.25] |
| Swap ports | +0.544 [+0.464, +0.626] | +0.829 [+0.729, +0.931] | +76.25 [+69.17, +82.92] |
| Cut port 0 | +0.279 [+0.233, +0.327] | +0.499 [+0.418, +0.585] | +66.67 [+57.50, +75.42] |
| Cut port 1 | +0.309 [+0.247, +0.375] | +0.508 [+0.408, +0.611] | +66.25 [+58.33, +74.17] |
| Freeze feedback | +0.966 [+0.927, +1.005] | +1.127 [+1.094, +1.161] | +83.33 [+77.92, +88.33] |
| Zero reward input | +0.341 [+0.296, +0.388] | +0.587 [+0.515, +0.659] | +75.00 [+68.75, +81.25] |

## How the starts were selected

One CPU LinkWorld batch of 4,096 candidates used Torch seed 4909000. The ordinary sample takes rows 0–79 without filtering. For the challenge we kept the first 80 later rows where the target misses both one-joint circles by more than 0.15. With one angle fixed at its initial value, the other can move the tip along a circle. For each pivot, take the absolute difference between its distance to the target and its distance to the initial tip. The smaller of these two misses is the bound. Reaching within 0.10 then requires both angles to change, although drag can move an unpowered joint.

Across the entire pool 521 candidates passed. The first challenge start was row 82 and the last was row 652. We skipped 493 rows in the scan from row 80 through 652. The remaining 3,443 rows were unused. The ordinary and challenge panels included 30 and 28 programmed motor changes respectively. Selection used geometry before any controller ran. No failures or motor changes were excluded. The challenge favors longer initial distances and difficult geometry. Its rates apply only to that filter. This is a replay of the original public screen with a single generator seed, without independent confirmation.

## What the controller saw

Each arm starts at rest with two freely rotating joints, variable link lengths, rotor inertia, damping and tip drag that couples the joints. A second pose supplies the reachable target. Six readings encode target minus fingertip in x and y, two phase-shifted sine encoders and two signals sampled from cosine encoders, speed and drive. Readings are permuted, signed and scaled by 0.55–1.5. The two motor ports have random order, polarity, gain, delay and response time. A motor can weaken or reverse partway through. The controller receives no wiring, pose, selection or event labels.

All nine Longer checkpoints use fixed weights and fresh recurrent state. Physics had 8,192 prediction updates with external motor commands. Its own motor output is a diagnostic baseline. Goals added 24,576 updates. Online names a further 12,288 updates of prior practice. During these visits only recurrent state evolves. Rhythm forces the second pass at 40 ms in every 80 ms cycle with price 0.25. Each pass gets the previous step’s reward, initially zero. Per-start seed 4919000 + pool row drives NumPy noise with [seed, 121311], one uniform draw in [−1, 1] per motor per cycle reused at the second pass. Starts, noise and motor events match across checkpoints.

## What the controls test

Zero leaves the arm at rest. Random uses independent uniform commands in [−1, 1] every 40 ms with no power matching. Swap exchanges the online command sequence between raw ports, preserving power. Each cut zeros one raw port. All three replays preserve the other dynamics and event timing. They measure delivery effects at fixed issued commands and cannot assess recovery after a failure.

Freeze repeats the readings and reward observed after 25 steps. Clock, noise and recurrent updates continue. Such atypical feedback can drive unstable movement. Zero reward input instead keeps readings fresh and supplies zero reward from the start. Both interventions still score true rewards. Replay checks the first 26 issued commands under freeze and the first command under zero reward against online.

## Sources and reproduction

The archive records all candidate bounds, selected rows, change times, per-visit measurements and full checkpoint SHA-256 digests. The links show the first 12 digest characters. Fit 1240 online matches the viewer’s `r12-long` weights.

| Fit | Physics | Goals | Online |
|---|---|---|---|
| 1240 | [`bbdd36f1251d`](capacity/models/longer-1240-physics.npz) | [`1eac39c5352e`](capacity/models/longer-1240-goals.npz) | [`c2b27de05631`](capacity/models/longer-1240-online.npz) |
| 1241 | [`0918c06a9155`](capacity/models/longer-1241-physics.npz) | [`50fb47fb904c`](capacity/models/longer-1241-goals.npz) | [`5fd844488af3`](capacity/models/longer-1241-online.npz) |
| 1242 | [`d8f4fc43ca6e`](capacity/models/longer-1242-physics.npz) | [`567afa625099`](capacity/models/longer-1242-goals.npz) | [`b4172deb2ef8`](capacity/models/longer-1242-online.npz) |

From the repository root, the first command checks and scores the records with NumPy and the archived checkpoints. The second requires the original Torch CPU environment and compares every measurement with a fresh run. Neither needs a local training cache.

```sh
python -m lab.continual.loop.reach_probe
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_probe --replay
```

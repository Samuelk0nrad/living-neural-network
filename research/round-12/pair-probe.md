# Can the model predict a hand movement driven by two motors?

[Round 12](README.md) · [Physics checkpoints](pretrain-probe.md) · [Paired records](local-study/pairs/)

On arms with three or five joints, the physics checkpoints scored **91.35%** on hand direction at 40 ms, weighting each coordinate by how much it moved. After goal practice the best score was **66.10%** (`keep_motion`). The whole sensor packet can hide this gap. With `finer`, packet direction was 96.09% and hand direction was 63.63%.

Two joints changed angle relative to coasting in 100% of the full-strength 40 ms tests. We supplied the motor pair and tried all four sign combinations. The model never had to select a pair, adjust its movement from feedback or finish a reach. These tests establish how well a forecast describes two simultaneous commands. They leave coordinated control untested.

## Immediate commands at full strength

The hand coordinates measure target minus fingertip. Each paired effect compares a sign combination with zero command from the same moving state. A single effect takes half the difference between positive and negative commands on one port. Direction weights each coordinate by its absolute true effect and gives ties half credit. Skill is one minus squared error divided by squared true effect, summed before division. Zero skill matches predicting no effect. Gain compares predicted and true root mean square (RMS) effects.

| Checkpoint | Single hand direction | Paired packet direction | Paired hand direction | Hand skill | Hand gain | Reward advantage captured | Best sign pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| `longer` | 93.09% | 99.38% | 91.35% | 0.661 | 0.947 | 70.50% | 48.12% |
| `relative` | 50.83% | 68.00% | 52.48% | -100.979 | 9.943 | 15.21% | 30.37% |
| `keep_motion` | 70.25% | 95.97% | 66.10% | -0.039 | 0.604 | 46.50% | 34.10% |
| `small` | 64.05% | 96.16% | 62.97% | -0.021 | 0.523 | 33.80% | 32.54% |
| `finer` | 67.29% | 96.09% | 63.63% | 0.052 | 0.337 | 40.75% | 35.30% |
| `finer_shuffled` | 56.92% | 93.50% | 54.22% | -0.059 | 0.345 | 43.79% | 35.53% |
| `read` | 52.27% | 69.54% | 52.63% | -11.393 | 3.290 | 14.59% | 30.58% |
| `read_finer` | 51.00% | 76.52% | 51.96% | -29.344 | 5.330 | 13.84% | 30.27% |
| `weak_motion` | 60.68% | 92.58% | 58.98% | -0.766 | 1.025 | 32.10% | 34.58% |

For each pair and start, rank the four signs by predicted reward. Choosing the actual best over choosing uniformly at random would gain 0.01082 reward on average. Capture divides the summed actual improvement of the forecast choice by that available improvement. Best sign pair counts choices within 10⁻¹² of the maximum. Reward averages the final two 20 ms integration steps. The motion lessons supplied no direct reward forecast loss. This ranking uses that output once and never measures policy return.

Each score weights six ratios equally, one per layout and training fit. The physics parents averaged 92.36% on three joints and 90.35% on five. Parent comparisons change the entire goal-training stage. The narrower comparison rotates signed motion labels between training lives while keeping the compression and loss weight fixed. Correct pairing helped predict movement without a clear gain in choice.

| Difference | Hand direction (points) | Hand skill | Reward capture (points) |
|---|---:|---:|---:|
| `longer` minus `keep_motion` | +25.252 [+23.650, +26.895] · 6/6 | +0.701 [+0.642, +0.766] · 6/6 | +23.999 [+11.208, +36.649] · 5/6 |
| `longer` minus `finer` | +27.720 [+26.193, +29.219] · 6/6 | +0.609 [+0.580, +0.637] · 6/6 | +29.745 [+22.282, +37.864] · 6/6 |
| `finer` minus `finer_shuffled` | +9.413 [+7.682, +11.193] · 6/6 | +0.111 [+0.090, +0.134] · 6/6 | -3.033 [-10.939, +5.438] · 3/6 |

Pointwise 95% percentile intervals use 4,096 resamples of the 56 starts within each layout, seed 2383000. All commands and checkpoints stay paired within each start. Counts show how often the first checkpoint scored higher across the six comparisons. The intervals condition on these three fits and omit uncertainty from comparing several lessons or training again.

## How much did the two motors interact?

Each private query pools the old recurrent state before inserting the new commands. Each motor column then sees only its own command. Averaging the columns makes the predicted effect exactly additive in real arithmetic. This restriction applies to the single forecast call. Later recurrent updates can exchange information.

The physical test compares two calculations. The sum adds the two isolated effects with their signs intact. The interaction is (D++ − D+− − D−+ + D−−) / 4, where D is change relative to coasting. Each error or interaction below is an RMS divided by the RMS paired effect. The different joints evolve independently. Rotating the links and scoring distance introduce interactions.

| Strength | Held for | Hand sum error | Hand interaction | Reward sum error | Reward interaction | Capture by sum | Capture by fit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 40 ms | 0.38% | 0.38% | 0.98% | 0.98% | 100.000% | 100.000% |
| 0.25 | 80 ms | 1.11% | 1.11% | 2.81% | 2.78% | 100.000% | 100.000% |
| 0.25 | 160 ms | 3.17% | 3.17% | 8.96% | 8.31% | 99.936% | 99.939% |
| 0.25 | 320 ms | 8.23% | 8.18% | 26.63% | 22.15% | 96.501% | 97.434% |
| 1 | 40 ms | 1.52% | 1.52% | 4.12% | 4.02% | 99.999% | 99.999% |
| 1 | 80 ms | 4.45% | 4.44% | 13.68% | 12.24% | 99.831% | 99.831% |
| 1 | 160 ms | 12.72% | 12.54% | 37.72% | 29.46% | 92.616% | 95.858% |
| 1 | 320 ms | 33.58% | 30.59% | 92.63% | 40.66% | 74.630% | 97.016% |

At 40 ms the physical effects nearly add, so getting individual effects wrong can dominate the hand error. At 320 ms summation misses more. The last column subtracts the interaction times the sign product from each true reward, fitting an additive model to those same four outcomes. Both capture columns use privileged physics. Neither measures learned performance or bounds the best possible choice.

## History, strength and transport delay

Swapping the entire recurrent state with the preceding life in each block of eight preserves the current packet and noise but can assign unrelated histories to wires. With 40 ms delivery delay, every tested command has zero effect at 40 ms, so normalized scores are undefined. The false RMS column shows the predicted hand displacement in arm lengths. At 80 ms the physical effects exactly match the immediate 40 ms effects. The last column scores the same delayed-state forecast there. It received no horizon input.

| Checkpoint | Quarter strength | Swapped memory | False RMS at 40 ms | Delayed direction at 80 ms |
|---|---:|---:|---:|---:|
| `longer` | 92.79% | 49.98% | 0.00900 | 66.12% |
| `keep_motion` | 66.48% | 49.79% | 0.00943 | 46.41% |
| `finer` | 64.83% | 49.80% | 0.00509 | 46.01% |
| `finer_shuffled` | 55.52% | 49.91% | 0.00549 | 47.27% |

## Reproduction

This exploratory extension of the public speed servo has equal links of total length one. Joint zero and the middle joint retain the original shoulder and elbow. Added hinges start straight with ±1.4 radian limits. Seeds 2382000–2382111 alternate layouts in blocks of eight. Each start has a reachable target drawn from uniform joint angles, signed and permuted ports, and 20 random command ticks before the fork. The target need not require two joints to reach. All untested motors receive zero.

The two records bind the three 8,192-update physics parents (1240–1242) and 24 goal endpoints (1,024 further updates) to the [precision screens](local-study/screens/). They store the signed single-motor contributions before summation, decoded only for analysis, and matched physical differences. A direct query check covers every singleton and the first pair in the first block of each layout at both strengths. Maximum disagreement was 1.53e-07 and maximum apparent interaction was 4.77e-08, consistent with float32 rounding.

Run the first command offline with NumPy. The second compares every stored array with a fresh CPU measurement and requires the original training environment and local `sprint/precision-{a,b,c}` weights.

```sh
python -m lab.continual.loop.pair_probe
python -m lab.continual.loop.pair_probe --replay
```

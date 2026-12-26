# Can the controller reach with three and five joints?

[Round 12](README.md) · [Paired forecasts](pair-probe.md) · [Three-joint records](local-study/reach-many/arm-3.npz) · [Five-joint records](local-study/reach-many/arm-5.npz)

With live feedback, the controllers held the target for the entire final second in **73.8%** of three-joint visits and **53.0%** of five-joint visits. Rotating the same commands across the joints yielded 0 holds across both arms. On five joints, mean reward over the whole episode was -0.020.

Three independently trained Longer online fits controlled equal-link arms from rest. Each fit used the same 56 public starts per arm, giving 168 visits per layout. Weights stayed fixed and recurrent state started fresh. The layouts used different targets and wiring, so their difference cannot isolate the cost of extra joints. This exploratory screen reuses the original starts and fits.

Touch means any sample within 0.10 arm lengths. Hold requires all 50 samples in the final second inside. Late averages those distances. Inside and reward average all 400 post-step samples over eight seconds. Reward per sample is 1 − 2 tanh(distance / 0.4). Hand travel in arm lengths and summed joint travel in radians use 40 ms endpoints and omit reversals between them.

Brackets give pointwise 95% percentile intervals from 4,096 paired resamples of 56 starts per layout (NumPy seed [49104, joints]). Each draw keeps all fits and controls together. The intervals condition on these fits and omit retraining and design uncertainty. Lower late distance is better.

## 3 joints

Full feedback held in **124/168 visits** (73.8%). Fits 1240 / 1241 / 1242 held on 41 / 41 / 42 of 56 starts each. All three held on 33 starts, two held on 10, one held on 5 and none held on 8.

| Condition | Touch | Hold | Inside | Late | Reward | Hand travel | Joint travel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full feedback | 76.8% | 124/168 | 53.79% | 0.174 | +0.221 | 2.67 | 10.70 |
| Frozen input | 22.6% | 1/168 | 0.74% | 0.862 | -0.789 | 6.95 | 18.83 |
| Rotated replay | 6.0% | 0/168 | 0.18% | 0.756 | -0.737 | 3.54 | 11.14 |
| Other target | 10.7% | 5/168 | 2.47% | 0.785 | -0.726 | 2.67 | 10.70 |
| Zero | 0.0% | 0/56 | 0.00% | 0.927 | -0.786 | 0.00 | 0.00 |
| Random | 3.6% | 0/56 | 0.16% | 0.883 | -0.795 | 4.42 | 12.30 |
| Feasibility check | 100.0% | 56/56 | 65.29% | 0.000 | +0.462 | 1.21 | 3.02 |

| Full minus reference | Hold (percentage points) | Late distance |
|---|---:|---:|
| Zero | +73.8 [+64.3, +82.7] | -0.753 [-0.844, -0.666] |
| Random | +73.8 [+64.3, +82.7] | -0.710 [-0.798, -0.626] |
| Frozen input | +73.2 [+63.7, +82.1] | -0.688 [-0.763, -0.615] |
| Rotated replay | +73.8 [+64.3, +82.7] | -0.582 [-0.683, -0.483] |

At least 3 joints moved by 0.05 rad in each full visit. At the end 2.86 joints on average still differed by that much. Mean net hand displacement was 0.806. Mid-cycle updates changed a command in 100.0% of cycles.

The single-joint miss bound averaged 0.1984 (minimum 0.1502). Late distance beat it in 130/168 full visits. The feasibility check used commands up to 0.37460 in magnitude and had maximum final-second error 4.9e-15.

| Fit 1240 only | Hold | Late |
|---|---:|---:|
| Full feedback | 41/56 | 0.165 |
| Zero reward input | 0/56 | 0.629 |
| Fixed hand readings | 11/56 | 0.322 |

## 5 joints

Full feedback held in **89/168 visits** (53.0%). Fits 1240 / 1241 / 1242 held on 29 / 30 / 30 of 56 starts each. All three held on 22 starts, two held on 6, one held on 11 and none held on 17.

| Condition | Touch | Hold | Inside | Late | Reward | Hand travel | Joint travel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full feedback | 63.7% | 89/168 | 40.68% | 0.252 | -0.020 | 3.95 | 25.13 |
| Frozen input | 19.0% | 0/168 | 0.32% | 0.938 | -0.860 | 7.08 | 30.54 |
| Rotated replay | 9.5% | 0/168 | 0.96% | 0.746 | -0.751 | 4.38 | 25.41 |
| Other target | 9.5% | 8/168 | 4.50% | 0.941 | -0.751 | 3.95 | 25.13 |
| Zero | 0.0% | 0/56 | 0.00% | 1.124 | -0.866 | 0.00 | 0.00 |
| Random | 5.4% | 0/56 | 0.63% | 1.003 | -0.871 | 4.82 | 20.58 |
| Feasibility check | 100.0% | 56/56 | 63.46% | 0.000 | +0.390 | 1.79 | 4.39 |

| Full minus reference | Hold (percentage points) | Late distance |
|---|---:|---:|
| Zero | +53.0 [+41.7, +63.7] | -0.873 [-0.959, -0.784] |
| Random | +53.0 [+41.7, +63.7] | -0.751 [-0.846, -0.654] |
| Frozen input | +53.0 [+41.7, +63.7] | -0.686 [-0.766, -0.601] |
| Rotated replay | +53.0 [+41.7, +63.7] | -0.495 [-0.575, -0.417] |

At least 5 joints moved by 0.05 rad in each full visit. At the end 4.71 joints on average still differed by that much. Mean net hand displacement was 0.921. Mid-cycle updates changed a command in 100.0% of cycles.

The single-joint miss bound averaged 0.1785 (minimum 0.1501). Late distance beat it in 106/168 full visits. The feasibility check used commands up to 0.37270 in magnitude and had maximum final-second error 4.4e-15.

| Fit 1240 only | Hold | Late |
|---|---:|---:|
| Full feedback | 29/56 | 0.270 |
| Zero reward input | 0/56 | 0.710 |
| Fixed hand readings | 3/56 | 0.572 |

## Geometry and feedback

Starts 4910200–4910255 and 4910300–4910355 use three and five joints respectively. The first and middle joints start at 0.5 and 1.5 radians and the rest at zero. Each target comes from a uniform in-limit pose draw (seed [start, 49102]). With only one joint moving the tip traces a circle around its pivot. We keep the first pose whose target misses every such circle by more than 0.15, even ignoring joint stops. A hold therefore requires multiple joints to move, without establishing that every joint was necessary. A separate check drives toward the sampled pose at constant commanded speeds for 3.2 s then coasts. Only this check receives the pose and wiring.

Signed, permuted readings carry joint sines, cosines, speeds and two target offsets. Each 80 ms cycle forces two updates with shared action noise. Each command drives the signed, permuted motors immediately for two 20 ms steps. The next update gets the new readings and mean step reward, initially zero.

Zero and uniform random commands in [−1, 1] run once per start. Frozen input repeats initial readings and zero reward with matched noise and ongoing recurrent updates. Rotated replay shifts decoded commands one joint cyclically, preserving power. Other target scores the exact movements against the next target with wraparound. Neither replay tests recovery with fresh feedback. Fit 1240 also ran with only reward zeroed or only hand offsets fixed at their initial values. These changes can introduce unfamiliar inputs. They do not identify how the controller uses feedback or establish transfer to moving targets or delays.

## Reproduction

The records include per-start poses, targets, circle misses and measurements. The archived Longer online checkpoints are [1240 `c2b27de05631`](capacity/models/longer-1240-online.npz), [1241 `5fd844488af3`](capacity/models/longer-1241-online.npz), [1242 `b4172deb2ef8`](capacity/models/longer-1242-online.npz).

Use NumPy to score the records or repeat the visits on one CPU with the archived weights.

```sh
python -m lab.continual.loop.reach_many
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_many --replay
```

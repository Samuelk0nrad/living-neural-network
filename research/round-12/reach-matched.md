# How do three and five joints compare on the same targets?

[Round 12](README.md) · [Original reaches](reach-many.md) · [Matched records](local-study/reach-matched/visits.npz)

On 53 common targets the three-joint arm held 83/159 times and the five-joint arm 82/159. The five-joint arm touched more often (100 vs 85). Of visits that touched in time, 16/98 missed the final hold with five joints and 0/83 with three. The interval for holds still allows an advantage for either arm.

The original 73.8% vs 53.0% hold comparison used different targets. Matching changes the sample, especially for three joints. The original gap did not persist here. This exploratory comparison cannot assign that change entirely to target difficulty or isolate the cost of extra joints.

| Outcome | 3 joints | 5 joints | Five minus three [95% interval] |
|---|---:|---:|---:|
| Touched | 85 | 100 | +9.4 [+2.5, +17.0] pp |
| First touched too late | 2 | 2 | +0.0 [-2.5, +2.5] pp |
| Touched in time, missed hold | 0 | 16 | +10.1 [+5.0, +15.7] pp |
| Held | 83 | 82 | -0.6 [-9.4, +8.2] pp |
| Touched, finished outside | 0 | 9 | +5.7 [+1.9, +10.1] pp |
| Final-second distance | 0.319 | 0.258 | -0.061 [-0.121, -0.008] |
| Whole-visit reward | -0.132 | -0.025 | +0.106 [+0.020, +0.199] |

Counts use all 159 visits per arm. Differences in counts are expressed in percentage points of all visits. A touch means any sample within 0.10 arm lengths. A hold requires all 50 final samples inside. The first of those samples is at 7.02 s, the last at 8.00 s. A first touch after 7.02 s is too late. Finishing outside after a touch can overlap either kind of missed hold. Distance is in arm lengths. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples.

Pointwise percentile intervals resample 53 paired starts 4,096 times with replacement (NumPy seed 5012701), keeping the three fixed fits together. They omit uncertainty from training and target selection.

| Holds | 3 joints | 5 joints |
|---|---:|---:|
| Longer online 1240 | 28/53 | 26/53 |
| Longer online 1241 | 26/53 | 29/53 |
| Longer online 1242 | 29/53 | 27/53 |
| Targets from 3 joints, all fits | 37/69 | 38/69 |
| Targets from 5 joints, all fits | 46/90 | 44/90 |

## Where did motion go?

| Measurement | 3 joints | 5 joints |
|---|---:|---:|
| Command opposed carried speed | 16.4% | 15.5% |
| Travel lost at joint stops | 17.4% | 9.7% |
| Cancellation between joints | 41.3% | 57.7% |
| Final-second hand travel | +0.283 | +0.402 |
| Final-second progress from coasting | -0.031 | -0.068 |
| Final-second progress beyond coasting | +0.040 | +0.078 |

Before and through the first touched 40 ms packet, a larger share of joint motion canceled in the five-joint arm. It lost a smaller share to joint stops. Misses contribute all eight seconds. More cancellation can also help stabilize a hand. These measurements alone cannot explain individual failures.

Without stops, each joint moves for 40 ms at the weighted mean of its prior speed (72%) and commanded speed (28%). We weight angular travel by the length of the joint’s hand Jacobian column averaged along the straight segment between observed joint poses. First measure the share of absolute weighted terms canceled by opposite signs within each joint. Then measure the share of remaining travel lost to limits. Finally measure the share of executed travel that cancels when adding joint vectors to obtain the hand displacement. Each fraction pools travel across visits and has its own denominator.

Final-second values are mean sums in arm lengths over the last 25 packets. Each packet compares its actual reduction in distance with a zero command from the same state, preserving motion and limits. The two progress rows add to actual progress. The arm receives normal feedback throughout. Coasting is a local calculation and does not simulate a full second of zero commands.

## How we matched the goals

Of 112 public starts, 56 missed every single-joint circle by more than 0.15 on both layouts. The pose search found no witness on the other arm for seeds 4910301, 4910312, 4910323. That does not establish infeasibility. The search tried straight extra joints and random settings from 4,096 candidate rows (NumPy seed [5012700, joints], first row set to zero), solving for the root and middle joint by the cosine rule. On the original layout we kept the original pose. Driving to each witness for 3.2 s then coasting gave maximum final-second error 4.9e-15. The controller never saw the witness poses.

The remaining 23 three-joint and 30 five-joint targets each ran on both arms with the same start seed. Initial hand distances averaged 1.143 and 1.136. Link lengths, starting hand positions, sensor and motor counts, wiring and noise shapes differ. Every visit on its original layout reproduced the original measurements exactly.

## Reproduction

The archive stores the selected seeds, poses, measurements, packed 20 ms touch histories and motion totals. The frozen checkpoints are [1240 `c2b27de05631`](capacity/models/longer-1240-online.npz), [1241 `5fd844488af3`](capacity/models/longer-1241-online.npz), [1242 `b4172deb2ef8`](capacity/models/longer-1242-online.npz). The first command checks the records and regenerates this report with NumPy. The second runs the controllers again and compares every array.

```sh
python -m lab.continual.loop.reach_matched
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_matched --replay
```

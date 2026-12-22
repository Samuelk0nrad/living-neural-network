# Round 10 · Do the controllers fit the 80 ms interval?

[Study protocol](protocol.md) · [Raw nanosecond samples](data/timing.json.gz) · [Measurement code](../../lab/continual/trust/timing.py)

These measurements cover local CPU control in the simulator. The clock includes menu generation, the controller’s normal prediction, feedback adjustment and action selection, plus reading the completed observation and updating memory. The physics step has its own timer. Startup, model loading, rendering, network traffic and physical sensor or actuator delays are outside the controller measurement.

## During parallel experiments

**2 of 66,000 controller decisions exceeded 80 ms.** After the warm-up, 1 of 52,800 warm decisions exceeded it. The slowest warm decision took 119.453 ms on quad with `sequence-value` (fit 1002, decision 80).

2026-12-22T11:50:26 to 2026-12-22T11:53:27 UTC. One math thread on logical CPU 6 of 28 on Intel(R) Core(TM) i7-14700K. Python 3.13.13, NumPy 2.5.5, scipy-openblas 0.3.34.237.2. The one-minute system load average at visit starts ranged from 26.86 to 28.53. The visit loops took 178.24 s of elapsed time and 175.28 s of process CPU time, including physics.

All durations below are milliseconds. Misses count decisions strictly over 80 ms.

| Decisions | Count | p50 | p95 | p99 | Max | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First, including menu bank | 264 | 1.796 | 5.580 | 5.972 | 7.360 | 0 |
| All controller cycles | 66,000 | 1.664 | 5.025 | 5.567 | 119.453 | 2 |
| Warm controller cycles | 52,800 | 1.685 | 5.036 | 5.570 | 119.453 | 1 |
| Warm, 19 options | 26,400 | 1.664 | 4.838 | 5.369 | 15.914 | 0 |
| Warm, 21 options | 26,400 | 1.700 | 5.111 | 5.665 | 119.453 | 1 |
| All including physics | 66,000 | 1.719 | 6.263 | 6.790 | 120.922 | 2 |

### Time by controller

Percentiles and warm maximum use 2,400 decisions per method. The last two columns include all 3,000 decisions per method, including the initial menu bank and all warm-up cycles.

| Method | p50 | p95 | p99 | Warm max | Warm misses | All max | All misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 1.563 | 4.241 | 4.620 | 11.052 | 0 | 11.052 | 0 |
| `prior` | 1.087 | 3.672 | 3.880 | 4.304 | 0 | 4.912 | 0 |
| `fit-cross` | 1.893 | 5.939 | 6.347 | 8.226 | 0 | 8.226 | 0 |
| `fixed` | 1.546 | 4.879 | 5.242 | 15.914 | 0 | 15.914 | 0 |
| `recent` | 1.633 | 4.931 | 5.311 | 14.556 | 0 | 87.368 | 1 |
| `extended` | 1.704 | 4.915 | 5.223 | 8.168 | 0 | 8.168 | 0 |
| `switch-value` | 1.890 | 5.082 | 5.299 | 38.795 | 0 | 38.795 | 0 |
| `switch-win` | 1.874 | 4.961 | 5.182 | 5.691 | 0 | 5.691 | 0 |
| `switch-nohistory` | 1.832 | 5.040 | 5.259 | 7.749 | 0 | 7.749 | 0 |
| `sequence-value` | 1.814 | 5.051 | 5.375 | 119.453 | 1 | 119.453 | 1 |
| `sequence-pool` | 1.802 | 4.919 | 5.226 | 9.197 | 0 | 9.197 | 0 |
| `sequence-error` | 1.863 | 4.973 | 5.247 | 6.269 | 0 | 8.394 | 0 |
| `sequence-margin` | 1.852 | 5.087 | 6.497 | 8.269 | 0 | 8.269 | 0 |
| `sequence-margin-pool` | 1.859 | 5.082 | 5.414 | 7.513 | 0 | 12.514 | 0 |
| `relative-shared` | 1.826 | 4.876 | 5.115 | 5.641 | 0 | 5.641 | 0 |
| `relative-action` | 1.846 | 4.884 | 5.128 | 6.879 | 0 | 6.879 | 0 |
| `relative-regret` | 1.809 | 5.000 | 5.205 | 7.565 | 0 | 7.565 | 0 |
| `relative-regret-shared` | 1.798 | 5.000 | 5.338 | 17.183 | 0 | 17.183 | 0 |
| `relative-residual` | 1.816 | 5.358 | 5.637 | 11.754 | 0 | 11.754 | 0 |
| `relative-direction` | 1.779 | 4.956 | 5.216 | 8.052 | 0 | 8.052 | 0 |
| `switch-replan2` | 1.881 | 5.078 | 5.296 | 7.994 | 0 | 7.994 | 0 |
| `switch-replan10` | 1.677 | 5.083 | 5.360 | 10.042 | 0 | 10.042 | 0 |

### Decisions over 80 ms

Decision numbers start at one. Each row gives the controller phases in milliseconds. The last column subtracts process CPU time from elapsed time for the **whole visit** of 250 decisions. A large difference is consistent with waiting for CPU time, but it cannot identify why a particular decision ran long.

| Method | Layout | Fit | Decision | Menu | Predict and choose | Observe | Total | Visit elapsed − CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recent` | Arm | 1001 | 39 | 65.500 | 21.737 | 0.131 | 87.368 | 406.393 |
| `sequence-value` | Quad | 1002 | 80 | 0.022 | 119.279 | 0.152 | 119.453 | 205.075 |

### Time by layout

Each warm row pools 13,200 cycles across 22 methods. Sensors exclude the reward channel. The last four columns give individual phase medians. Physics is separate from controller time.

| Layout, sensors/motors | p50 | p95 | p99 | Max | Misses | Menu | Predict and choose | Observe | Physics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rover 2/2 | 1.418 | 1.593 | 1.663 | 4.017 | 0 | 0.017 | 1.306 | 0.096 | 0.056 |
| Arm 8/2 | 2.001 | 2.245 | 2.399 | 10.476 | 0 | 0.018 | 1.874 | 0.107 | 0.195 |
| Quad 38/4 | 4.799 | 5.489 | 6.084 | 119.453 | 1 | 0.020 | 4.638 | 0.139 | 0.747 |
| Wheel 3/1 | 1.527 | 1.700 | 1.743 | 38.795 | 0 | 0.016 | 1.409 | 0.103 | 0.038 |

Run SHA-256 over compact, sorted JSON is `f722599ebc3a8ad60181871918f1d4dec8b5c5e524da59ea3c960a95bc2e574c`.

## Repeat measurement

**0 of 66,000 controller decisions exceeded 80 ms.** After the warm-up, 0 of 52,800 warm decisions exceeded it. The slowest warm decision took 4.403 ms on quad with `recent` (fit 1002, decision 248).

2026-12-22T12:46:25 to 2026-12-22T12:48:10 UTC. One math thread on logical CPU 6 of 28 on Intel(R) Core(TM) i7-14700K. Python 3.13.13, NumPy 2.5.5, scipy-openblas 0.3.34.237.2. The one-minute system load average at visit starts ranged from 2.99 to 12.43. The visit loops took 102.96 s of elapsed time and 102.65 s of process CPU time, including physics.

All durations below are milliseconds. Misses count decisions strictly over 80 ms.

| Decisions | Count | p50 | p95 | p99 | Max | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First, including menu bank | 264 | 1.058 | 3.180 | 3.209 | 3.240 | 0 |
| All controller cycles | 66,000 | 0.944 | 2.961 | 3.224 | 4.403 | 0 |
| Warm controller cycles | 52,800 | 0.953 | 2.971 | 3.232 | 4.403 | 0 |
| Warm, 19 options | 26,400 | 0.939 | 2.869 | 3.140 | 4.352 | 0 |
| Warm, 21 options | 26,400 | 0.961 | 3.025 | 3.302 | 4.403 | 0 |
| All including physics | 66,000 | 0.970 | 3.604 | 3.864 | 5.506 | 0 |

### Time by controller

Percentiles and warm maximum use 2,400 decisions per method. The last two columns include all 3,000 decisions per method, including the initial menu bank and all warm-up cycles.

| Method | p50 | p95 | p99 | Warm max | Warm misses | All max | All misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 0.920 | 2.510 | 2.691 | 2.827 | 0 | 2.827 | 0 |
| `prior` | 0.719 | 2.138 | 2.168 | 2.259 | 0 | 2.743 | 0 |
| `fit-cross` | 1.119 | 3.414 | 3.684 | 3.900 | 0 | 3.906 | 0 |
| `fixed` | 1.004 | 2.870 | 3.065 | 3.718 | 0 | 3.718 | 0 |
| `recent` | 0.977 | 2.934 | 3.135 | 4.403 | 0 | 4.403 | 0 |
| `extended` | 0.978 | 2.841 | 3.008 | 3.185 | 0 | 3.185 | 0 |
| `switch-value` | 1.117 | 2.989 | 3.090 | 3.286 | 0 | 3.286 | 0 |
| `switch-win` | 1.048 | 2.953 | 3.113 | 3.290 | 0 | 3.290 | 0 |
| `switch-nohistory` | 1.083 | 2.950 | 3.090 | 3.252 | 0 | 3.252 | 0 |
| `sequence-value` | 1.119 | 2.945 | 3.088 | 3.270 | 0 | 3.270 | 0 |
| `sequence-pool` | 1.083 | 2.913 | 3.103 | 3.643 | 0 | 3.643 | 0 |
| `sequence-error` | 1.068 | 2.947 | 3.135 | 3.488 | 0 | 3.488 | 0 |
| `sequence-margin` | 1.094 | 3.011 | 3.190 | 3.357 | 0 | 3.357 | 0 |
| `sequence-margin-pool` | 1.091 | 3.013 | 3.118 | 3.292 | 0 | 3.292 | 0 |
| `relative-shared` | 1.087 | 2.913 | 3.066 | 3.251 | 0 | 3.251 | 0 |
| `relative-action` | 1.079 | 2.938 | 3.074 | 3.293 | 0 | 3.293 | 0 |
| `relative-regret` | 1.087 | 2.933 | 3.046 | 3.249 | 0 | 3.249 | 0 |
| `relative-regret-shared` | 1.056 | 2.899 | 3.069 | 3.236 | 0 | 3.236 | 0 |
| `relative-residual` | 1.060 | 3.101 | 3.244 | 3.545 | 0 | 3.654 | 0 |
| `relative-direction` | 1.022 | 2.909 | 3.061 | 3.750 | 0 | 3.750 | 0 |
| `switch-replan2` | 1.066 | 2.985 | 3.113 | 3.359 | 0 | 3.359 | 0 |
| `switch-replan10` | 1.119 | 2.942 | 3.107 | 3.245 | 0 | 3.278 | 0 |

### Time by layout

Each warm row pools 13,200 cycles across 22 methods. Sensors exclude the reward channel. The last four columns give individual phase medians. Physics is separate from controller time.

| Layout, sensors/motors | p50 | p95 | p99 | Max | Misses | Menu | Predict and choose | Observe | Physics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rover 2/2 | 0.807 | 0.891 | 0.909 | 1.134 | 0 | 0.010 | 0.742 | 0.056 | 0.031 |
| Arm 8/2 | 1.162 | 1.282 | 1.354 | 1.521 | 0 | 0.010 | 1.090 | 0.061 | 0.102 |
| Quad 38/4 | 2.856 | 3.202 | 3.416 | 4.403 | 0 | 0.011 | 2.767 | 0.078 | 0.394 |
| Wheel 3/1 | 0.866 | 0.953 | 0.971 | 1.362 | 0 | 0.010 | 0.798 | 0.059 | 0.021 |

Run SHA-256 over compact, sorted JSON is `52c2b65be79e8c566f4d70a40d0a192865e5c342b1fe075b5c70e1ed6070ef9f`.

## How to read these timings

Each run includes all 22 methods and all twelve fits, 1000–1011. For a fit, each controller starts on the same body with the same seed and identical command menus. The model drives itself and observes the consequences of its own choices. Readings can diverge. The baseline, prior and cross-feature controllers use their ordinary evaluation implementations. The 3D inspector and comparison ghost would add work.

Each visit covers 20 simulated seconds without waiting between commands. Every decision offers 19 or 21 proposals in alternation. That gives 5,000 commands per visit, 250 decisions and four 20 ms physics ticks per decision. Predictions look two decisions ahead. The first 50 decisions warm up the controller from empty memory. The remaining 200 form the warm sample. The separate first-decision figure includes generating the proposal bank, which recurs only at a new visit here.

For fit 1000 plus offset i the starting seed is 44004 + i. Layouts rotate in the order Rover, Arm, Quad and Wheel. Wheel is from the transfer group. Each layout therefore has three starts per method. Layout differences can also reflect the assigned weights and starts. Random seed 11016 shuffles fit order and independently shuffles controller order inside each fit.

The timer uses `perf_counter_ns` and includes time spent waiting for CPU scheduling inside each phase. We add the three controller phases per decision before computing percentiles. Misses use the exact 80,000,000 ns threshold. We retain every sample. Repeated decisions share a controller and a trajectory.

The parallel run overlapped other training and simulation work. CPU affinity restricts the timing process to one logical CPU. Other processes may share that CPU, its sibling, cache and memory bandwidth. System load averages give context and do not measure contention on a particular core.

These are observed elapsed times. A finite sample on a general-purpose OS cannot bound future worst-case latency, certify hard real-time performance or establish small speed differences between methods.

## Reproduce

The offline check matches the [training records](data/training.json.gz), regenerates the proposed command fingerprints, validates the phase samples and schedule, and rebuilds this page. It requires no training cache or GPU. Add `--visits` when the full driving archive is installed to cross-check every checkpoint fingerprint.

```sh
.venv/bin/python -W error -m lab.continual.trust.timing --check
```

For another measurement, restore the 1000–1011 base and post-training files under `lab/.cache/r10/`. Pick one available logical CPU. The published run used CPU 6. Run after training and evaluation have stopped to reduce contention. The repeat stays in the local timing cache and leaves the published measurements unchanged.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 6 .venv/bin/python -W error -m lab.continual.trust.timing --collect repeat
.venv/bin/python -W error -m lab.continual.trust.timing --inspect repeat
```

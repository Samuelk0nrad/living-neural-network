# Will a decision fit inside 80 ms?

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

[Cost protocol](budget-plan.md) · [Raw nanosecond samples](data/timing.json.gz) · [Reward at each budget](budgets.md)

**After the other experiments stopped, 0 of 48,000 controller decisions exceeded 80 ms.** The slowest took 16.29 ms. During concurrent experiments we counted 76 misses, including 60 from the 128-forecast search. These are elapsed times on the same machine.

Two passes on Intel(R) Core(TM) i7-14700K, logical CPU 4, Python 3.13.13, NumPy 2.5.5, one BLAS thread. Layouts rotate over rover, arm, quadcopter and wheel. Each pass covers 16 policies, 12 blocks each, and 250 decisions per block. For each policy that yields 3,000 controller samples and 2,400 after removing the first 50 decisions per block.

All durations are milliseconds. Controller time includes proposal draws, model inference, selection and the update from the real observation. A miss exceeds 80 ms. Loop misses also include four physics ticks. We exclude file loading, network transport, browser rendering and the optional command inspection. Host scheduling can interrupt a controller even when its median is small.

## Other experiments running

The one-minute host load ranged from 29.8 to 48.5 across blocks. This is system load averaged over the preceding minute, so it can include recently completed jobs.

| Method | Median | 95th | 99th | Max | Misses | Warm 99th | Warm misses | Loop misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 2.137 | 13.260 | 25.460 | 79.606 | 0 | 23.370 | 0 | 2 |
| Direct | 2.135 | 18.238 | 28.856 | 61.754 | 0 | 30.809 | 0 | 0 |
| Refinement | 3.171 | 21.646 | 31.879 | 83.285 | 1 | 32.495 | 1 | 2 |
| Hybrid | 2.909 | 12.805 | 24.841 | 104.167 | 1 | 26.548 | 1 | 2 |
| Uniform draws | 2.930 | 12.408 | 20.709 | 137.494 | 2 | 19.415 | 2 | 2 |
| Full strength | 3.094 | 7.258 | 12.133 | 39.225 | 0 | 12.398 | 0 | 0 |
| Direct alone | 2.188 | 7.200 | 21.328 | 33.408 | 0 | 23.183 | 0 | 0 |
| Direct without history | 2.177 | 7.069 | 8.166 | 19.782 | 0 | 7.699 | 0 | 0 |
| Hybrid without history | 3.001 | 16.149 | 19.850 | 301.321 | 4 | 19.578 | 2 | 4 |
| Rank in two batches | 3.959 | 15.152 | 24.113 | 64.725 | 0 | 19.170 | 0 | 0 |
| Rank · 11 | 1.953 | 8.851 | 15.205 | 169.040 | 2 | 14.388 | 2 | 2 |
| Direct · 11 | 2.134 | 11.115 | 20.637 | 74.425 | 0 | 21.617 | 0 | 0 |
| Refinement · 11 | 2.328 | 6.548 | 18.382 | 90.641 | 1 | 7.249 | 0 | 1 |
| Hybrid · 11 | 3.092 | 13.192 | 23.615 | 71.984 | 0 | 24.044 | 0 | 0 |
| Rank · 40 | 3.886 | 26.840 | 54.135 | 89.865 | 5 | 57.211 | 5 | 11 |
| Rank · 128 | 6.249 | 66.272 | 95.450 | 176.132 | 60 | 94.821 | 50 | 71 |

## Second pass after the experiments

The one-minute host load ranged from 4.7 to 16.4 across blocks. This is system load averaged over the preceding minute, so it can include recently completed jobs.

| Method | Median | 95th | 99th | Max | Misses | Warm 99th | Warm misses | Loop misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.930 | 2.937 | 3.073 | 3.320 | 0 | 3.092 | 0 | 0 |
| Direct | 0.983 | 2.995 | 3.119 | 3.300 | 0 | 3.124 | 0 | 0 |
| Refinement | 1.273 | 3.295 | 3.431 | 3.618 | 0 | 3.428 | 0 | 0 |
| Hybrid | 1.294 | 3.333 | 3.457 | 3.680 | 0 | 3.457 | 0 | 0 |
| Uniform draws | 0.940 | 2.959 | 3.095 | 3.755 | 0 | 3.067 | 0 | 0 |
| Full strength | 0.957 | 2.920 | 3.067 | 3.262 | 0 | 3.063 | 0 | 0 |
| Direct alone | 0.982 | 3.157 | 3.342 | 3.565 | 0 | 3.347 | 0 | 0 |
| Direct without history | 0.996 | 2.992 | 3.119 | 3.305 | 0 | 3.124 | 0 | 0 |
| Hybrid without history | 1.299 | 3.325 | 3.459 | 3.647 | 0 | 3.463 | 0 | 0 |
| Rank in two batches | 1.224 | 3.243 | 3.363 | 3.564 | 0 | 3.373 | 0 | 0 |
| Rank · 11 | 0.843 | 2.213 | 2.408 | 2.450 | 0 | 2.408 | 0 | 0 |
| Direct · 11 | 0.893 | 2.261 | 2.440 | 2.506 | 0 | 2.440 | 0 | 0 |
| Refinement · 11 | 1.197 | 2.594 | 2.785 | 2.921 | 0 | 2.792 | 0 | 0 |
| Hybrid · 11 | 1.201 | 2.590 | 2.691 | 2.830 | 0 | 2.700 | 0 | 0 |
| Rank · 40 | 1.255 | 4.596 | 4.735 | 4.935 | 0 | 4.738 | 0 | 0 |
| Rank · 128 | 2.580 | 15.475 | 15.879 | 16.285 | 0 | 15.916 | 0 | 0 |

The two-batch Rank control retains the original commands, makes a nine-probe pass and a second pass for the remainder, and restores the original tie order. This isolates the cost of splitting prediction. A lower command count need not yield proportionately lower latency. Observed timings are machine-specific and provide no hard real-time guarantee.

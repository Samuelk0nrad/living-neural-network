# Can an L4 reproduce the desktop precision runs?

**All 24 model files matched byte for byte.** Replaying the returned weights on the desktop CPU reproduced all 43,758 numeric fields in the archived scores, including individual starts. These runs repeat existing seeds and add no independent evidence of learning.

## CPU scores

Each panel starts from its original width-128 parent after 8,192 physics updates. Each of the eight lessons gets 1,024 updates of 16 lives × 24 decisions. Both machines scored on CPU in float32. The forecast test used seed 2320000 and 16 history steps. Steering used seed 2320001, five layouts, 32 starts per layout and 64 decisions per start.

Reward is the mean across eight lessons. The signed difference is desktop replay minus the CPU score recorded alongside L4 training. The last two columns give maximum absolute differences.

| Panel | Training seed | Replay reward | Mean difference | Lesson reward | Any field |
|---|---|---|---|---|---|
| A | 2260100 | -0.05242976 | +8.41e-08 | 5.66e-07 | 0.00136 |
| B | 2260101 | -0.05604902 | +1.41e-07 | 9.19e-07 | 0.000385 |
| C | 2260102 | -0.06589114 | -7.08e-08 | 7.32e-07 | 0.000864 |

The largest difference was final-quarter motor power for panel A, `read_finer`, start 14 (zero-based). Changing CPU instruction dispatch locally also moved that measurement. The exact cause of the cross-machine differences remains unresolved.

## Timing

One packed update advances all eight lessons. A ran alone. B and C ran simultaneously on one L4. Panel time includes setup, training, saving and CPU scoring within the worker.

| Panel | Desktop train s | L4 train s | L4 train updates/s | Score s | Panel s | Panel updates/s |
|---|---|---|---|---|---|---|
| A | 35.24 | 28.19 | 36.33 | 11.08 | 44.77 | 22.87 |
| B | 36.43 | 61.02 | 16.78 | 12.51 | 78.03 | 13.12 |
| C | 36.63 | 61.05 | 16.77 | 12.16 | 77.67 | 13.18 |

| L4 launch | Training updates/s | Wall s | End-to-end updates/s |
|---|---|---|---|
| A | 36.33 | 46.61 | 21.97 |
| B + C | 33.55 | 79.84 | 25.65 |

Training throughput divides total updates by the longer training interval for parallel runs. It excludes checkpoint writes and assumes aligned starts. End-to-end throughput uses measured launch-to-exit time, including startup, checkpointing and scoring. It excludes installation and transfers.

The desktop GPU was shared and device loads differed. The single and concurrent runs used different training seeds and parents. One launch each cannot establish a hardware speedup or a concurrency effect.

Run `python -m lab.continual.loop.l4_pilot --check` offline to check the record against `precision-a`, `precision-b` and `precision-c`. The checker verifies the paired SHA-256 digests, desktop rewards and arithmetic. Timings and full-score differences are recorded measurements. The checker does not run training or replay models.

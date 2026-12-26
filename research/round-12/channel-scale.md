# What grows when a controller gets more sensors and motors?

**Parameter counts stayed fixed across all six layouts** at 101,640 for width 128 and 399,880 for width 256. From 4 sensors and 2 motors to 128 sensors and 24 motors, the pair count and hidden state grew **384×**. Storage retained for backward grew **316.5×** and **318.6×** respectively.

At both widths, doubling sensors at two motors or doubling motors at 38 sensors doubled state size and raised retained storage by about 1.93×. Doubling both counts from 38 × 8 to 76 × 16 quadrupled state size and raised retained storage by about 3.9×.

## Two lives, two recurrent steps

Each row uses one synthetic mechanism batch in float32. **State** counts one batched hidden state. **Saved** counts unique nonparameter storage retained for backward. Times are median CPU milliseconds on the calling thread for the entire batch over seven repetitions after warmup. The [observations](channel-scale.json) include every sample.

| Width | Sensors × motors | Parameters | State B | Saved B | Policy ms | Train ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 × 2 | 101,640 | 8,192 | 72,186 | 0.719 | 5.410 |
| 128 | 8 × 2 | 101,640 | 16,384 | 139,226 | 0.898 | 5.975 |
| 128 | 38 × 4 | 101,640 | 155,648 | 1,204,578 | 5.337 | 11.114 |
| 128 | 38 × 8 | 101,640 | 311,296 | 2,328,194 | 9.391 | 15.527 |
| 128 | 76 × 16 | 101,640 | 1,245,184 | 9,113,586 | 36.094 | 43.424 |
| 128 | 128 × 24 | 101,640 | 3,145,728 | 22,848,738 | 88.744 | 108.644 |
| 256 | 4 × 2 | 399,880 | 16,384 | 141,818 | 1.470 | 8.697 |
| 256 | 8 × 2 | 399,880 | 32,768 | 274,394 | 2.050 | 9.369 |
| 256 | 38 × 4 | 399,880 | 311,296 | 2,380,130 | 14.084 | 23.054 |
| 256 | 38 × 8 | 399,880 | 622,592 | 4,601,474 | 27.516 | 35.840 |
| 256 | 76 × 16 | 399,880 | 2,490,368 | 18,018,290 | 102.472 | 117.537 |
| 256 | 128 × 24 | 399,880 | 6,291,456 | 45,180,130 | 253.455 | 298.048 |

## Why the costs differ

The [recurrent cell](../../lab/continual/loop/cell.py) shares two affine maps across all sensor–motor pairs. For width `D`, the maps and biases contain `2D(3D + 9) + 8(D + 1)` parameters. Each pair keeps its own vector, so one hidden state takes `4 B S M D` bytes for `B` lives, `S` sensors and `M` motors. Doubling width therefore doubles state storage while increasing the parameter count by 3.93×.

The [factored training pass](../../lab/continual/loop/factor_training.py) reuses projections along shared axes. Over `T` steps we counted `B T [2D(SMD + MD + S(D + 2) + 6M) + 9SMD]` forward multiply-accumulates in four mix projections, attention logits and the readout. This excludes pooling, nonlinearities, simulation and backward. The [NumPy policy](../../lab/continual/loop/policy.py) projects a dense packet at every pair.

Just before backward, an untimed pass counted each underlying storage once across live views, including retained inputs and simulator tensors. Weak references let discarded saves expire. Logical bytes in the JSON include repeated views and weights. **Neither count measures peak training memory.** Saved bytes exclude gradients, workspaces, optimizer state and allocator overhead. Batch size, unroll length, precision and autograd implementation can change the result.

## What was timed

- **Policy** covers two `receive` and `issue` pairs on precomputed packets, including motor selection. It excludes stream construction and simulation.
- **Train** covers [control](../../lab/continual/loop/pulse.py), including simulation, loss and backward. Power and smoothness coefficients were each 0.01. Batch generation and gradient clearing were outside the clock. There were no auxiliary forecasts or optimizer steps.

The 26 December 2026 run used one thread pinned to logical CPU 16 on a shared Intel Core i7-14700K. CPU time excludes scheduling delays. The columns cover different work and cannot establish speedups, GPU performance or control quality. A 40 ms deadline needs end-to-end wall-clock tail latency on the target device.

## Reproduce

From the repository root, the [measurement](../../lab/continual/loop/channel_scale.py) checks the published JSON and both checkpoint hashes offline. The [tests](../../lab/tests/test_loop_channel_scale.py) also compare the table with the raw observations. Both commands use only the Python standard library.

```sh
python -m lab.continual.loop.channel_scale validate
python -m unittest lab.tests.test_loop_channel_scale
```

For a new CPU run use a fresh filename and a training environment. The original used Python 3.13.13, NumPy 2.5.5 and PyTorch 2.13.0+cu130 with CUDA hidden. The [baseline](models/post-physics-1240.npz) and [wider model](capacity/models/wider-1240-online.npz) are both at step 3,072. Each width uses seeds 5011900 through 5011905 in table order. Commands agreed within 4.18 × 10⁻⁷ across implementations. Instrumented and ordinary gradients matched exactly. Weights stayed unchanged.

```sh
python -m lab.continual.loop.channel_scale generate channel-rerun.json
python -m lab.continual.loop.channel_scale validate --rerun channel-rerun.json
```

The rerun check verifies the grid, seeds, formulas, storage bounds, command agreement and timing samples. It allows machine-dependent measurements to differ from the published bytes.

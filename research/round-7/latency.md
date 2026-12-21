# Does the controller meet the 80 ms deadline on one CPU?

**All 36,000 warm decisions finished within 80 ms.** The slowest
controller decision took 3.102 ms. The highest 99th percentile was
2.423 ms for the adaptive rule on the quadcopter. The 18-outcome
attention model took 2.148 ms at that percentile on the same layout.
On this machine, the measured costs leave room to test richer histories.
Only the [control trials](./memory.md) measure whether those histories help.

## Time from menu creation through memory update

Cells show **p50 / p95 / p99 in milliseconds**. Column headings give
the sensor and motor counts. Each cell covers 1,000 decisions on one
simulated body. The first eight estimators share fit 341. Its fixed-eight
base is byte-identical to the released 341 file. Live 460 uses the
[separate viewer checkpoint](../round-6/file-results.md). The last layout
is a generated sliding world with extra projected readings. Its cost
says nothing about control of a physical eight-motor machine.

| Estimator | Rover 2 / 2 | Arm 8 / 2 | Quad 38 / 4 | Generated 30 / 8 |
|---|---:|---:|---:|---:|
| Fixed 8 | 0.281 / 0.297 / 0.307 | 0.477 / 0.503 / 0.540 | 1.515 / 1.618 / 1.646 | 1.323 / 1.365 / 1.380 |
| Adaptive 8/16 | 0.461 / 0.532 / 0.544 | 0.743 / 0.851 / 0.868 | 2.092 / 2.314 / 2.423 | 1.866 / 2.112 / 2.142 |
| Fixed 18 | 0.295 / 0.311 / 0.319 | 0.519 / 0.544 / 0.559 | 1.671 / 1.717 / 1.749 | 1.423 / 1.466 / 1.501 |
| Learned recency | 0.303 / 0.318 / 0.324 | 0.507 / 0.529 / 0.541 | 1.544 / 1.592 / 1.648 | 1.357 / 1.403 / 1.430 |
| Feedforward 18 | 0.345 / 0.360 / 0.368 | 0.552 / 0.575 / 0.587 | 1.582 / 1.625 / 1.648 | 1.392 / 1.435 / 1.462 |
| Attention 18 | 0.363 / 0.380 / 0.388 | 0.561 / 0.587 / 0.600 | 1.621 / 1.669 / 2.148 | 1.411 / 1.457 / 1.475 |
| Attention 8 | 0.339 / 0.355 / 0.360 | 0.529 / 0.555 / 0.697 | 1.504 / 1.546 / 1.568 | 1.321 / 1.364 / 1.380 |
| Attention 18, fixed goals | 0.362 / 0.379 / 0.383 | 0.567 / 0.592 / 0.605 | 1.609 / 1.654 / 1.671 | 1.396 / 1.438 / 1.455 |
| Live 460 | 0.282 / 0.299 / 0.313 | 0.479 / 0.502 / 0.519 | 1.514 / 1.564 / 1.594 | 1.306 / 1.348 / 1.370 |

The [raw measurements](./data/latency.json) include 500 decisions with
19 candidates and 500 with 21 for every cell. On the quad, Attention 18
had median times of 1.528 and 1.646 ms respectively. The controller
statistics include four menu bank refills per cell. The most expensive
menu took 1.520 ms. A refill occurs less than 1% of the time, so p99
alone can hide its cost.

## Where the time goes for Attention 18

All numbers are milliseconds. The first decision includes the initial
menu bank. The next four columns give separate warm medians. The
final column gives p99 for the complete loop including physics.
Percentiles come from individual cycle totals. Adding component
percentiles would give a different result.

| Layout | First decision | Menu | Choose | Read and update | Physics | Full loop p99 |
|---|---:|---:|---:|---:|---:|---:|
| Rover | 0.783 | 0.009 | 0.332 | 0.021 | 0.028 | 0.418 |
| Arm | 0.991 | 0.009 | 0.529 | 0.022 | 0.094 | 0.698 |
| Quad | 2.155 | 0.010 | 1.579 | 0.029 | 0.476 | 2.651 |
| Generated | 2.471 | 0.010 | 1.373 | 0.025 | 0.073 | 1.551 |

- **Menu** includes the [ordinary proposal generator](../../lab/continual/command_interval.py),
  construction of opposite pairs, zero and the [radius-square transform](../../lab/continual/proposal_sampling.py).
  The generator prepares its bank on the first request of every 250-command
  block. Blocks advance the menu seed while the body and memory continue.
- **Choose** calls the real [agent](../../lab/continual/context.py)
  with frozen weights. It fits the reward correction on measured outcomes,
  passes the validity mask for measured history to the first forecast,
  shifts it for the imagined transition, scores every candidate twice and
  sums the two scores. It then copies the winning command and sends it once.
- **Physics** covers the simulator's four 20 ms ticks and its internal
  sensor and reward calculations. Only the time spent inside the simulator
  step is excluded from the controller deadline. Across all models the
  slowest full loop including simulation took 3.464 ms.
- **Read and update** retrieves the resulting sensor vector, appends the
  reward, computes the change and advances actual motion and reward history.

## Conditions and limits

We ran the [benchmark](../../lab/continual/attention/latency.py) on
21 December 2026 with one Python process pinned to logical CPU 6 of an
Intel Core i7-14700K. Python 3.13.13, NumPy 2.5.5 and SciPy OpenBLAS
0.3.34.237.2 used single-thread settings. We timed elapsed wall time
with `perf_counter_ns` in a continuous loop without sleeping. A miss
means the summed menu, choice and update durations exceeded 80,000,000 ns.

Each layout starts fresh at seed 44004. We first send 32 seeded random
commands through its simulator and record all real outcomes. This fills
both memory windows before **any** model choice. The first choice of
each new agent took 0.694 to 3.198 ms across 36 model-layout pairs.
This is a cold decision with populated memory. It excludes process
startup, checkpoint loading, body construction and prefill. The first
50 choices, including that first one, are excluded from warm statistics.

Each model follows its own actions after prefill. One run in fixed
order cannot resolve small differences reliably. On the quad, Attention 18
and its fixed-goal counterpart use the same operations. Their medians
were 1.621 and 1.609 ms, yet p99 differed by 0.477 ms. CPU scheduling, other
workloads, clock speed and the observed trajectory can all affect timing.
These local measurements exclude physical sensor and motor I/O, network
traffic, rendering and operating-system deadline guarantees.

## Reproduce

Check the [six tests](../../lab/tests/test_attention_latency.py), original
weight identities and saved timing summaries without training or retiming.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest -v lab.tests.test_attention_latency
.venv/bin/python -m lab.continual.attention.latency --check
```

For a new measurement, recreate missing [estimator files](../../lab/continual/attention/fit.py)
from the released 341 weights using a Python environment with CPU PyTorch.
The measured files used PyTorch 2.13.0 on the CPU for training. Inference
uses NumPy. Choose an available logical CPU for the timing command.

```sh
lab/.cache/r7/env/bin/python -m lab.continual.attention.fit --base research/round-6 --init 341
taskset -c 6 .venv/bin/python -m lab.continual.attention.latency \
  --base research/round-6 --output lab/.cache/r7/latency-repeated.json
```

To benchmark a different compatible network, call
`latency.measure(net, seed, samples=1000, warmup=50, prefill=32)`.
It preloads at least the largest of 32, the requested prefill and both
memory lengths. Each layout returns `cold_ns` and `samples_ns` ordered
as menu, choose, physics and observe. Under `us`, the `controller` summary
excludes simulator time and `loop` includes it. Both use **microseconds**.

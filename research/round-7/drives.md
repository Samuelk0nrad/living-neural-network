# Can the frozen predictors use real voltages to forecast a belt drive?

**A short average beat every model on both recordings.** It used exactly
the eight clipped speed changes and the starting speed available to the
predictor, without seeing the planned voltages. This held over the
full test periods and at four times shared by all three models.

The correct voltage sequence still helped in some comparisons. On the
current benchmark split, fit 460 beat all 64 shuffles on both records.
Its advantage over holding voltage on the higher-amplitude record was
only 0.0013 RMSE. From the last measured sample alone, holding voltage
beat fit 460 at the four shared times taken together on both records,
under either initialization rule. The effect of knowing future commands
depends on how we score it.

This is an exploratory stress test of long forecasts. The [live
planner](../round-6/two-step.md) ordinarily forecasts just two commands
before acting and measures again after one. The [Round 7 reward memory
study](memory-protocol.md) keeps the motion predictor fixed. Changing
reward history cannot affect these forecasts.

## Which observations are available?

The [Coupled Electric Drives benchmark](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives)
records voltage and filtered pulley speed every 20 ms. The speed sensor
loses direction. We use both variable-amplitude records, 11 (low) and 12
(high), of the same physical machine. Indices run from 0 to 499. Taking
sample 0 as time zero, scoring starts at 8.20 or 8.08 seconds.

| Source | Measured speeds allowed | Scored samples | Count |
|---|---|---|---:|
| [Current loader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py#L74-L92) | 0–399 and 400–409 | 410–499 | 90 |
| [Rufolo et al. §6.2.2](https://arxiv.org/pdf/2610.13411#page=17) | 0–399 and 400–403 | 404–499 | 96 |

We match the permitted measurements and scoring indices. The paper
conditions on a long record and initializes its test query with 26
training and four test samples. Our models see only eight transitions
per forecast and run at different rates. The two starts overlap and
include different points in the oscillation. Differences between them
cannot isolate the value of six additional measurements.

We read the full-precision `DATAUNIF.MAT` vectors used by the loader.
[Round 5](../round-5/drives.md) and [Round 6](../round-6/recordings.md)
already used rounded CSV versions of these recordings, including the
test portions, in rolling forecasts. These are development results.
No recording changed the network weights. No physical commands were
issued. The recordings show only what happened under the actual plan.

## Full test periods

All errors are root mean squared errors (RMSE) in the recorded speed
units, lower is better. First is the first scored index. Fits 460 and
341 operate at 80 ms. Fit 380 operates at 100 ms. Adaptive 341 shares
341's motion weights.

| First | Record | Fit | Plan | Hold | Shuffle | Better / 64 | Last | Phase last | Recent | Mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 410 | 11 | 460 | 0.6747 | 0.7169 | 0.8284 | 0 | 0.8375 | 1.0080 | 0.4546 | 0.4194 |
| 410 | 11 | 380 | 0.6794 | 0.7319 | 0.7482 | 0 | 0.8375 | 1.0080 | 0.4398 | 0.4194 |
| 410 | 11 | 341 | 0.8587 | 0.8805 | 0.8566 | 33 | 0.8375 | 1.0080 | 0.4546 | 0.4194 |
| 410 | 12 | 460 | 1.5166 | 1.5179 | 1.6920 | 0 | 1.4678 | 1.6682 | 0.8492 | 0.6388 |
| 410 | 12 | 380 | 1.5391 | 1.4870 | 1.5220 | 36 | 1.4678 | 1.6545 | 0.8771 | 0.6388 |
| 410 | 12 | 341 | 1.5294 | 1.4684 | 1.5209 | 37 | 1.4678 | 1.6682 | 0.8492 | 0.6388 |
| 404 | 11 | 460 | 0.5500 | 0.5831 | 0.5923 | 4 | 0.8635 | 0.8000 | 0.4135 | 0.4427 |
| 404 | 11 | 380 | 0.4991 | 0.6606 | 0.5523 | 0 | 0.8635 | 0.7854 | 0.4248 | 0.4427 |
| 404 | 11 | 341 | 0.5981 | 0.6255 | 0.5880 | 40 | 0.8635 | 0.8000 | 0.4135 | 0.4427 |
| 404 | 12 | 460 | 0.9558 | 0.9946 | 0.9798 | 20 | 1.3272 | 1.2172 | 0.7226 | 0.6870 |
| 404 | 12 | 380 | 0.9393 | 1.2750 | 1.0399 | 0 | 1.3272 | 1.1975 | 0.7599 | 0.6870 |
| 404 | 12 | 341 | 0.9725 | 1.0381 | 1.0167 | 21 | 1.3272 | 1.2172 | 0.7226 | 0.6870 |

- **Plan** uses the recorded voltages in order. **Hold** repeats the
  last completed voltage block at each forecast origin.
- **Shuffle** takes the square root of the mean squared error over
  64 permutations and all scored samples. Each permutation reorders
  whole native command blocks independently within each phase. **Better**
  counts shuffles with lower whole-period error than Plan. Reordering
  preserves the values and breaks temporal patterns. These controls
  share a recording and do not give independent trials or a p-value.
- **Last** repeats the latest allowed speed throughout. **Phase last**
  repeats each phase's own starting speed.
- **Recent** starts from the same phase speed and subtracts the eight
  encoded changes in reverse order. It averages those nine reconstructed
  readings and keeps that average fixed. **Mean** instead uses all 400
  training speeds on this record. We added Recent after seeing Mean win,
  to check whether the extra history explained the result.

## One common starting point

From sample 409 or 403, score only 400, 800, 1,200 and 1,600 ms ahead.
These are samples 429, 449, 469 and 489 or 423, 443, 463 and 483.
Each cell combines just those four errors. Every fit can reach all four
times in one uninterrupted forecast. [Saved data](./data/drives.json)
include the individual predictions and targets.

| First | Record | Fit | Plan | Hold | Last | Recent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 410 | 11 | 460 | 0.5941 | 0.4816 | 0.8419 | 0.3915 |
| 410 | 11 | 380 | 0.4884 | 0.3024 | 0.8419 | 0.3848 |
| 410 | 11 | 341 | 0.8406 | 1.2376 | 0.8419 | 0.3915 |
| 410 | 12 | 460 | 1.2813 | 1.0510 | 1.5092 | 0.8546 |
| 410 | 12 | 380 | 1.1555 | 0.8952 | 1.5092 | 0.8052 |
| 410 | 12 | 341 | 1.3453 | 1.6592 | 1.5092 | 0.8546 |
| 404 | 11 | 460 | 0.6552 | 0.6163 | 0.9454 | 0.3092 |
| 404 | 11 | 380 | 0.4523 | 0.5783 | 0.9454 | 0.3117 |
| 404 | 11 | 341 | 0.6524 | 0.7486 | 0.9454 | 0.3092 |
| 404 | 12 | 460 | 1.0280 | 0.9665 | 1.3652 | 0.5821 |
| 404 | 12 | 380 | 0.9323 | 1.3230 | 1.3652 | 0.6815 |
| 404 | 12 | 341 | 1.1436 | 1.0968 | 1.3652 | 0.5821 |

## Clock alignment and causality

The [runner](../../lab/continual/attention/drives.py) interleaves four or
five independent forecasts to score every recorded timestamp. If the
first scored sample is `s` and a model step spans `k` raw samples, the
origins run from `s − k` to `s − 1`. Each predicts every kth reading
after its own origin. For example, the 80 ms model starts at samples
406–409 to forecast 410–413, then continues to 414–417 and so on.
All phases stop receiving measured speeds before sample 410. This gives
one prediction per target without interpolation. It is a collection of
native forecasts, unlike a single trajectory at 20 ms.

Each history row pairs the previous motor command with the speed change
it produced. Row positions run oldest to newest. The [network](../../lab/continual/ports.py)
has learned weights for each lag and gets no absolute clock, record ID or
separate position embedding. Voltage at sample `t` drives the interval
through `t + 1`. Divide by 3 V as before, average within each command
block, and keep only endpoint speeds. Divide changes by 0.1 and clip
to ±4 in the history. Sum predicted changes in the original units,
feeding only imagined changes back into subsequent history rows.

The ordered forecast for sample `t` uses commands only through `t − 1`.
The shuffle control has access to the entire known plan for its phase.
Neither receives any scored measurement. At start 410, 42 of 90 planned
80 ms blocks and 56 of 90 planned 100 ms blocks contain voltage changes.
Averaging loses the switch times. Block alignment, clipping, hidden
direction and long extrapolation all remain possible sources of error.
These data cannot separate them or establish how a different command
would have moved the belt.

## Reproduce

Use the [original archive and digest](../round-5/drives.md#reproduce-from-the-original-files)
at `lab/.cache/continual/coupled-drives.zip`. Run from the repository root.
The [tests](../../lab/tests/test_memory_drives.py) independently verify
the shared forecast times and check that future readings cannot enter
predictions. Add `--report-only` to the first Python command to check
the stored results and model hashes without the archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.attention.drives --output research/round-7/data/drives.json
.venv/bin/python -W error -m unittest lab.tests.test_memory_drives
```

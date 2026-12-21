# Do the viewer models predict a real belt drive?

**The new model predicts speed slightly better than repeating the last
reading, but knowing the upcoming commands did not help at 400 ms.**
At this horizon the [80 ms checkpoint](control-ends-460.npz) reduced
mean error by 2.9% compared with repeating the last speed, improving
on all five recordings. The [100 ms checkpoint](reach-zero-380.npz)
reduced mean error by 1.9%, improving on three recordings. The newer
file beat the older one on three of five. These comparisons use a
single pair of checkpoints and one physical machine.

When we withheld the voltage plan and repeated the last completed input
instead, the 80 ms network's mean 400 ms error **fell** from 0.8935 to
0.8889. The real voltage plan helped it on just one recording at that
horizon. The previous network's mean error rose from 0.9027 to 0.9067.
Predicting some motion from history is encouraging. The results give
little evidence that the new predictor can tell what those commands
will do on this machine.

## What was measured

The [Coupled Electric Drives benchmark](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives)
records a voltage command and a filtered pulley speed signal on a CE8
belt drive. The sensor loses the direction of rotation. The three
two-level inputs (1, 2, 3) share a switching pattern at different
amplitudes. The other two inputs (11, 12) vary in amplitude. Each
recording contains 500 samples spaced 20 ms apart. See T. Wigren and
M. Schoukens, *Coupled Electric Drives Data Set and Reference Models*,
Uppsala University, 2017, sections 1–2 in the
[original archive](https://uu.diva-portal.org/smash/get/diva2%3A1165531/FULLTEXT01.zip).

The [first motor study](../round-5/drives.md) and [sensor scale study](../round-5/signal-scale.md)
already used these recordings. They are development evidence. No
recorded measurement updated the viewer networks, and neither network
selected or sent a physical command. The experiment measures offline
forecast error. It cannot establish hardware control, performance on
another device or a benchmark leaderboard result.

## Forecast errors

Lower is better. Each cell averages five root mean squared errors, one
per recording, in the original speed signal's units. Horizons are in ms.
One and two native steps end at different times for the two files. Only
the 400 ms rows have identical endpoints. The aligned rows use the
subset of 19 origins on both native clocks. Those starts are already in
the full comparison.

| Checkpoint | Horizon (ms) | Frozen | Last speed | Last slope | Linear fit | Hold voltage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 80 | 0.6835 | 0.6930 | 1.2679 | 1.0694 | 0.6779 |
| 80 ms | 160 | 0.9092 | 0.9309 | 2.2538 | 1.3670 | 0.9149 |
| 80 ms | 400 | 0.8935 | 0.9205 | 4.6977 | 1.6004 | 0.8889 |
| 80 ms | 400 aligned | 0.9012 | 0.9100 | 4.9187 | 1.6616 | 0.8979 |
| 100 ms | 100 | 0.8379 | 0.8340 | 1.4381 | 1.1465 | 0.8347 |
| 100 ms | 200 | 0.8176 | 0.8240 | 2.1429 | 1.2489 | 0.8205 |
| 100 ms | 400 | 0.9027 | 0.9205 | 3.7831 | 1.6298 | 0.9067 |
| 100 ms | 400 aligned | 0.9062 | 0.9100 | 4.2190 | 1.6507 | 0.9297 |

### Matched 400 ms endpoints by record

| Input | Last speed | Frozen 80 | Hold 80 | Linear fit 80 | Frozen 100 | Hold 100 | Linear fit 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9115 | 0.8810 | 0.8674 | 1.7221 | 0.8763 | 0.8816 | 1.8046 |
| 2 | 1.6835 | 1.6682 | 1.6381 | 3.6952 | 1.6928 | 1.6846 | 4.0796 |
| 3 | 0.3442 | 0.3050 | 0.3012 | 0.4783 | 0.2819 | 0.2791 | 0.5054 |
| 11 | 0.6034 | 0.5972 | 0.5926 | 0.9392 | 0.6213 | 0.6210 | 0.6990 |
| 12 | 1.0600 | 1.0160 | 1.0452 | 1.1670 | 1.0413 | 1.0670 | 1.0604 |

### Magnitude of speed changes over 400 ms

| Checkpoint | Measured change | Predicted change | Effect of providing the voltage plan |
| --- | ---: | ---: | ---: |
| 80 ms | 0.9205 | 0.1672 | 0.1012 |
| 100 ms | 0.9205 | 0.2260 | 0.1376 |

For each recording we compute the root mean square change from the
last measured speed, then average the five magnitudes. Both models
understate the motion. The newer model's predicted change is only
18% of the measured change by this measure. The last column gives the
root mean square difference between the two forecasts with and without
the upcoming voltage plan. Changing the plan affects the forecast even
when it does not help accuracy.

### Other horizons

The 80 ms model improved slightly over the last speed at one and two
steps. At 100 ms the old model lost to the last speed by 0.0039, then
improved on it at 200 ms. Both simple linear predictors did worse on
average. On the 19 aligned origins the newer file's gain over the last
speed shrank to 1.0%. The 76 origins overlap and share histories, so
their errors cannot be treated as independent measurements.

## How to read the comparison

- **Frozen** uses the actual 3,745 motion weights inside each
  4,058-weight viewer model. The speed forecast adds the predicted
  changes to the most recent speed. No reward, proposal sampling,
  calibration or online updates enter this calculation.
- **Last speed** keeps the latest reading unchanged. **Last slope**
  linearly extends the last native speed change.
- **Linear fit** uses [the earlier causal baseline](../../lab/continual/drives.py).
  It predicts a change from the same clipped eight-row history and
  the next command, with ridge penalty 0.01 and an unpenalized intercept.
  At each origin it fits up to 32 completed transitions on that record
  and clock phase. This gives it extra learning history. It never fits
  to readings inside the forecast.
- **Hold voltage** repeats the last completed voltage block throughout
  the frozen network's forecast. Only the network's input changes.
  The measured target remains the outcome of the real command sequence.
  This check measures whether knowing the upcoming voltages helps
  prediction. There is no measurement of what the alternate command
  would have caused.

## Timing and signal limits

Use the [same two files as the viewer comparison](checkpoints.md).
Start forecasts at samples 100, 105, …, 475, or 2.0–9.5 s. Each prediction
ends after one native block, two blocks or 20 raw ticks. At 400 ms
the 80 ms file makes five predictions and the 100 ms file makes four.
All later steps use the model's own predicted changes. Future readings
are used only for scoring and become history at later origins.

To end the measured history exactly at each origin, the 80 ms predictor
uses four separate sampling phases. Each starts at the corresponding
offset of 0, 20, 40 or 60 ms from the first measurement. The 100 ms
predictor always starts at offset zero. The 19 aligned origins use
offset zero for both. The eight history rows span 640 and 800 ms
respectively. Differences can come from the weights, the sampling or
the time covered by the history.

Read voltage on row `t` as the command until row `t + 1`. Divide by
3 V as in the earlier study. Retain constant commands exactly and
average only the command samples within each changing block. Speed
comes directly from the block endpoints. The early change at sample
349 on records 11 and 12 is included. This loses the timing of changes
within a block, particularly at 80 ms.

| Interval | Changing command blocks in 400 ms plans | Clipped changes in measured histories |
| --- | ---: | ---: |
| 80 ms | 517 / 1,900 (27.2%) | 1,559 / 3,040 (51.3%) |
| 100 ms | 8 / 1,520 (0.5%) | 1,490 / 3,040 (49.0%) |

Counts include repeated blocks across overlapping forecasts. The
deployed encoding divides speed changes by 0.1 and clips at ±4. Roughly
half the history values exceed that range on this apparatus. This may
limit transfer. The comparison does not isolate a cause.

## Reproduce

The [runner](../../lab/continual/recorded_motion.py) checks the source
archive against the [original SHA-256](../round-5/drives.md#reproduce-from-the-original-files)
and records both checkpoint digests in the [saved errors](./data/recordings.json).
Run from the repository root. Download the source only if it is missing.

```sh
mkdir -p lab/.cache/continual
test -f lab/.cache/continual/coupled-drives.zip || curl -fLSs 'https://uu.diva-portal.org/smash/get/diva2%3A1165531/FULLTEXT01.zip' -o lab/.cache/continual/coupled-drives.zip
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.recorded_motion --jobs 2 --output research/round-6/data/recordings.json
.venv/bin/python -W error -m unittest lab.tests.test_recorded_motion
```

Add `--report-only` to the runner command to check the model digests and
print the error tables without the external archive.

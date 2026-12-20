# Can simulated experience help predict a real motor?

## The question and the data

Use public measurements of a CE8 belt drive. The [Coupled Electric Drives
benchmark](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives)
describes the apparatus. T. Wigren and M. Schoukens, *Coupled Electric Drives
Data Set and Reference Models*, Uppsala University, 2017, supply the report
and two CSV files in their [original archive](https://uu.diva-portal.org/smash/get/diva2%3A1165531/FULLTEXT01.zip).
See sections 1.1 and 2 of that report. A motor pair drives a spring-loaded
pulley. Its speed sensor loses the direction of rotation. The recordings
contain the requested voltage and a filtered signal representing speed.

This is an external prediction probe on prerecorded hardware data. There
is no motor connection, control decision, reward or hardware intervention.
We do not follow the public leaderboard split. No score here can be compared
with that leaderboard. We chose the data after the simulator studies and
inspected the metadata, column headers, example rows and command timing to
design the test. This protocol precedes training or scoring on these records.

Use all three two-level input records (`u1`, `u2`, `u3`) and both varying
input records (`u11`, `u12`). Pair each column with the corresponding
`z` column. Each has 500 samples, one per 20 ms. The two-level records
share a switching pattern at three amplitudes. The five records come
from one apparatus. Do not count them as five independent robots.

## Commitments before scoring

1. Train the existing 3,745-weight [shared predictor](ports.md) from six
   initializations, 280 through 285. Use 4,096 generated episodes of 32
   decisions, the four standard mechanisms and four layouts, eight passes
   and 8,192 updates at 0.002. Use only simulated motion and command data.
   No real example, motor description, sensor type or label enters that fit.
2. Start a private copy for every method, record and sampling interval.
   Use input voltage divided by 3 V, the highest positive command level in
   the report. Leave speed in the recorded units. Do not fit a scale to a
   complete recording. A model sees a single input and output channel.
3. At the primary interval of 100 ms take samples 0, 5, …, 495. Verify
   voltage timing within each of the 99 used five-tick intervals and use
   the correction below.
   Treat the command on row t as the input for the transition t to t+1.
   The final command without a complete output is unused.
   For a secondary comparison keep every 20 ms sample and use five
   times as many transitions over the same physical time. The eight-row
   history and 32-row fitting window then cover less physical time and
   the learner gets more updates. The interval comparison changes all
   three things and cannot isolate a single cause.
4. Predict first, then update from the newly recorded observation.
   Supply the recorded **future commands** as a known open-loop plan,
   including any changes of command during the forecast. Never supply
   future readings. Within a forecast roll forward on the network's own
   predictions, with no weight change. After each real interval assimilate
   only the first real transition. Do not train on an imagined rollout.
5. The first 2 seconds allow history and online updates to accumulate.
   Score 76 forecast starts per record from 2.0 through 9.5 seconds,
   every 100 ms, for **100, 200 and 400 ms** forecasts. Compare the same
   target samples on both grids. Also report the starts from 2.0–4.9 s
   and 5.0–9.5 s separately. Errors may be correlated. A late segment
   can be easier even if a model learns nothing.

### Timing correction before fitting

The input validation step found an early change on sample 349 (counting
from zero) in records 11 and 12. In those two 100 ms intervals the first
four samples agree and the final one differs. The other 493 intervals
have a constant voltage. The original assumption of 495 constant holds
failed. Retain all intervals, use the mean of the five known command
values for a varying interval, and use the exact first value for constant
holds. Keep all original commands at 20 ms. No speed measurement enters
the command conversion. We made this correction before running any model
on the recordings.

## Controls and decision

Evaluate pretrained weights frozen, updating slowly (0.0001), or at
the original rate (0.001). Also start from the matching random weights
with both rates. The online methods all use the standard Adam update on
the latest 32 measured transitions. Include two simple baselines.

- Persistence predicts the current speed at every horizon.
- A linear fit predicts a change from the same clipped eight-row history
  and next command, with an intercept. Refit on up to 32 real examples,
  with a squared-weight penalty of 0.01 excluding the intercept. Feed
  predictions back into its own history too.

The primary comparison uses **100 ms forecasts at the 100 ms interval**
with updates at 0.001. Compute root mean squared error (RMSE) separately
on each record. Average the five RMSEs equally for one trained model.
Call pretraining helpful only if the pretrained model reduces mean error
versus the matched model starting from scratch, beats persistence, and
both changes are positive in at least five of the six fits. Check the
same criterion against frozen weights before attributing a gain to
online adaptation. Compare with the linear baseline even if the above
checks pass. Report any reversal across records, time scales or horizons.
The slower learning rate and finer sampling are diagnostics. They cannot
rescue a failed primary test.

The six fits share the same recordings. They measure sensitivity to
training, not variation between machines. A strong linear result could
reflect the short sampling interval or a narrow operating range. A failure
of simulated pretraining could reflect the choice of signal units,
sensor ambiguity, contact, motor dynamics or mismatch of time scales.
No result establishes general transfer or successful closed-loop control.

## Reproduce from the original files

Run these commands from the repository root. The archive stays in the
ignored local cache. The experiment checks its SHA-256 digest before
reading the two named CSV members directly in memory. The repository
includes the derived errors and links to the original measurements.

```sh
mkdir -p lab/.cache/continual
curl -fLSs 'https://uu.diva-portal.org/smash/get/diva2%3A1165531/FULLTEXT01.zip' -o lab/.cache/continual/coupled-drives.zip
uv run --locked -m lab.continual.reproduce --only drives --jobs 3
```

Expected digest of the zip archive is
`4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e`.
The original report and measurements are not redistributed.

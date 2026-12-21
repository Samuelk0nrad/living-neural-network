# Does averaging the training weights make control more reliable?

21 December 2026. **Exploratory selection study.** Compare parameter
averages with the final update of the [same controller](control-choice.md)
on the six selection fits. All methods use the same command rule on
every body. No new test bodies, confirmation fits or viewer trials
enter this comparison.

**Keep the final weights.** Ten of the eleven averages improved the
ordinary rover score. Every average lowered ordinary cart reward and
moving-goal reward, and every one increased at least one ordinary failure
total. These six fits give little reason to expect a general improvement.

The **last 1,024 updates** gave the highest average reward in both
conditions. Combined reward improved by 0.01263 on average, with five
fits ahead. The rover accounted for 78% of that gain. Excluding the
rover leaves +0.00328 across the other six bodies. Ordinary cart falls
rose from 235 to 246. Cart reward, moving-goal reward and reversal reward
each fell in five of six fits. Variation across fits declined in each
condition separately, yet increased slightly for their combined score.

**EMA 128** was the only method that reduced the standard deviation of
combined scores, from 0.02710 to 0.02113. Delayed scores varied 59% less
by the same measure. Its combined gain was only 0.00157. Ordinary
failures rose by five planar crashes, twenty cart falls and five quad
crashes. The worst combined fit also got slightly worse. Lower spread
alone gives little assurance of better control.

As a sensitivity check, we dropped each of the six fits in turn and
recomputed the paired averages and standard deviations. The gain for
the final 1,024 updates remained positive in every subset, ranging from
+0.00906 to +0.01670 combined. For EMA 128 that range spanned both
signs, from -0.00111 to +0.00623. Its delayed spread fell in every
subset, but combined spread increased in one. Each fit used different
starts. A comparison giving every fitted network the exact same starts
would help separate training variability from visit variability.

## What changed on each body

These are paired reward changes relative to the final weights. The two
variants below stood out for their combined mean and spread respectively.

| Body | Mean 1024 ordinary | Mean 1024 delayed | EMA 128 ordinary | EMA 128 delayed |
|---|---:|---:|---:|---:|
| Telescoping arm | +0.03168 | +0.06031 | +0.03976 | +0.03628 |
| Reaching arm | +0.02843 | +0.01020 | -0.06009 | -0.02139 |
| Planar drone | +0.00957 | -0.01194 | +0.01216 | -0.01478 |
| Cartpole | -0.05438 | -0.02671 | -0.08227 | +0.00504 |
| Tracker | +0.00506 | +0.01752 | +0.02304 | +0.02351 |
| Quadcopter | -0.00289 | -0.02746 | -0.00744 | -0.00349 |
| Rover | +0.09770 | +0.03975 | +0.07000 | +0.00169 |

## Scores on seven bodies

Changes and fit wins use the final unaveraged network as reference. The combined column gives equal weight to the two conditions.

| Weights | Ordinary | Change | Fits ahead | 40 ms delay | Change | Fits ahead | Combined | Change | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Final | +0.05141 | — | — | -0.09107 | — | — | -0.01983 | — | — |
| Mean 32 | +0.05508 | +0.00367 | 3/6 | -0.11171 | -0.02064 | 1/6 | -0.02832 | -0.00849 | 1/6 |
| Mean 128 | +0.06421 | +0.01280 | 5/6 | -0.09475 | -0.00368 | 2/6 | -0.01527 | +0.00456 | 1/6 |
| Mean 512 | +0.06013 | +0.00872 | 5/6 | -0.08321 | +0.00786 | 4/6 | -0.01154 | +0.00829 | 4/6 |
| Mean 1024 | +0.06786 | +0.01645 | 4/6 | -0.08226 | +0.00881 | 4/6 | -0.00720 | +0.01263 | 5/6 |
| Mean 2048 | +0.05689 | +0.00549 | 3/6 | -0.10125 | -0.01019 | 2/6 | -0.02218 | -0.00235 | 3/6 |
| Mean 4096 | +0.05647 | +0.00506 | 3/6 | -0.10737 | -0.01631 | 2/6 | -0.02545 | -0.00562 | 2/6 |
| Mean 8192 | +0.02064 | -0.03076 | 2/6 | -0.14534 | -0.05427 | 0/6 | -0.06235 | -0.04252 | 0/6 |
| EMA 32 | +0.05769 | +0.00628 | 3/6 | -0.08477 | +0.00630 | 3/6 | -0.01354 | +0.00629 | 3/6 |
| EMA 128 | +0.05072 | -0.00069 | 4/6 | -0.08723 | +0.00384 | 4/6 | -0.01826 | +0.00157 | 4/6 |
| EMA 512 | +0.06110 | +0.00969 | 2/6 | -0.09916 | -0.00809 | 3/6 | -0.01903 | +0.00080 | 2/6 |
| Endpoints | +0.04300 | -0.00841 | 2/6 | -0.11510 | -0.02403 | 1/6 | -0.03605 | -0.01622 | 2/6 |

## Variation across the six fits

SD is the sample standard deviation of fit averages. Worst is the lowest combined fit average. Weight difference gives the mean Euclidean distance from the final parameters divided by their norm.

| Weights | Ordinary SD | Delayed SD | Combined SD | Worst | Weight difference |
|---|---:|---:|---:|---:|---:|
| Final | 0.03157 | 0.03754 | 0.02710 | -0.03992 | 0.00% |
| Mean 32 | 0.03518 | 0.03914 | 0.03410 | -0.07100 | 0.76% |
| Mean 128 | 0.02831 | 0.03485 | 0.03042 | -0.04472 | 1.45% |
| Mean 512 | 0.03580 | 0.03236 | 0.02810 | -0.03717 | 2.54% |
| Mean 1024 | 0.02700 | 0.03408 | 0.02868 | -0.04327 | 3.45% |
| Mean 2048 | 0.02936 | 0.05242 | 0.03635 | -0.05785 | 5.62% |
| Mean 4096 | 0.03832 | 0.03673 | 0.03694 | -0.07088 | 11.21% |
| Mean 8192 | 0.04912 | 0.03443 | 0.03509 | -0.10998 | 25.63% |
| EMA 32 | 0.02677 | 0.03860 | 0.02827 | -0.04480 | 1.07% |
| EMA 128 | 0.03280 | 0.01549 | 0.02113 | -0.04254 | 1.94% |
| EMA 512 | 0.03343 | 0.05640 | 0.04366 | -0.05810 | 4.27% |
| Endpoints | 0.04594 | 0.04173 | 0.03987 | -0.08352 | 8.30% |

## Failures and rover performance

Failure totals list planar drone crashes, cart falls and quad crashes in that order. Each body contributes 24 visits per condition.

| Weights | Ordinary failures | Delayed failures | Ordinary rover | Delayed rover | Ordinary cart reward |
|---|---:|---:|---:|---:|---:|
| Final | 294 / 235 / 240 | 291 / 261 / 251 | +0.42061 | +0.39439 | -0.00940 |
| Mean 32 | 298 / 237 / 246 | 289 / 274 / 249 | +0.40446 | +0.36936 | -0.02122 |
| Mean 128 | 297 / 239 / 242 | 285 / 269 / 254 | +0.47642 | +0.39235 | -0.03168 |
| Mean 512 | 298 / 258 / 243 | 290 / 273 / 247 | +0.48472 | +0.45354 | -0.09842 |
| Mean 1024 | 294 / 246 / 241 | 297 / 271 / 252 | +0.51831 | +0.43414 | -0.06378 |
| Mean 2048 | 286 / 255 / 239 | 298 / 275 / 250 | +0.51405 | +0.41197 | -0.09726 |
| Mean 4096 | 297 / 253 / 236 | 301 / 267 / 244 | +0.47802 | +0.44877 | -0.07941 |
| Mean 8192 | 295 / 234 / 231 | 288 / 274 / 243 | +0.47539 | +0.39658 | -0.00969 |
| EMA 32 | 299 / 257 / 241 | 287 / 265 / 243 | +0.49482 | +0.44282 | -0.10081 |
| EMA 128 | 299 / 255 / 245 | 293 / 265 / 252 | +0.49061 | +0.39608 | -0.09167 |
| EMA 512 | 289 / 241 / 240 | 295 / 271 / 252 | +0.49323 | +0.35873 | -0.04638 |
| Endpoints | 295 / 245 / 240 | 296 / 263 / 249 | +0.43234 | +0.32050 | -0.05572 |

## Changed goals

These are absolute scores on the last ten seconds of the generated goal checks. The two benefit columns compare feedback for the actual objective with center feedback.

| Weights | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
|---|---:|---:|---:|---:|---:|---:|
| Final | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Mean 32 | +0.83235 | +0.37323 | +0.71240 | +0.28435 | +0.38605 | +0.18159 |
| Mean 128 | +0.83578 | +0.37230 | +0.72013 | +0.27277 | +0.34357 | +0.07962 |
| Mean 512 | +0.84455 | +0.34937 | +0.71147 | +0.28299 | +0.39713 | +0.13098 |
| Mean 1024 | +0.83095 | +0.39136 | +0.73270 | +0.25856 | +0.38333 | +0.12757 |
| Mean 2048 | +0.81487 | +0.35890 | +0.72054 | +0.25549 | +0.36818 | +0.11697 |
| Mean 4096 | +0.81887 | +0.34312 | +0.69378 | +0.26347 | +0.37224 | +0.14764 |
| Mean 8192 | +0.82056 | +0.34631 | +0.70146 | +0.19358 | +0.35442 | +0.10262 |
| EMA 32 | +0.83888 | +0.36440 | +0.71714 | +0.25598 | +0.37549 | +0.12261 |
| EMA 128 | +0.83373 | +0.34666 | +0.70232 | +0.26767 | +0.39937 | +0.17275 |
| EMA 512 | +0.83340 | +0.36351 | +0.71427 | +0.25293 | +0.35862 | +0.10325 |
| Endpoints | +0.83366 | +0.35076 | +0.69209 | +0.26645 | +0.40091 | +0.14933 |

## How the averages are computed

The [trainer](../../lab/continual/averaged_training.py) collects weights
after each update to the [mixed-delay model](latency-training.md).
Training uses 4,096 generated episodes of 32 commands, half with immediate
actuation and half with a fixed 40 ms delay. It retains the same two-step
branch targets, data order and Adam updates. Eight passes of 1,024 updates
produce one trajectory per initialization. All 4,058 final parameters
matched the previously saved model byte for byte on each of the six fits.
Every unaveraged visit, goal and moving-feedback record also matched the
[original selection](./data/control-selection.json).

The eleven alternatives were fixed before scoring. Each uses weights
from one training run. No parameters are averaged between different
initializations.

- **Mean** averages every post-update vector in a suffix of length
  32, 128, 512, 1,024, 2,048, 4,096 or 8,192. The longest suffix includes
  the first update and excludes the random initialization.
- **EMA** weights a vector from `k` updates ago by `2^(-k/h)`, normalized
  over all 8,192 samples. Half-lives `h` are 32, 128 and 512 updates.
- **Endpoints** averages only the final updates of passes 5, 6, 7 and 8.

The experiment tracks all alternatives simultaneously. Each running
average uses one auxiliary vector of 4,058 numbers and simple arithmetic
during training. There are no additional simulated training episodes,
optimizer updates or evaluation-time networks. Each alternative deploys
one model with the same inference cost.

## Evaluation

The [shared evaluator](../../lab/continual/control_selection.py) keeps
80 ms commands, a two-decision planning horizon, penalty 0.001 and the
same radius-square proposal transformation. It scores 5,000 candidates
over 20 seconds. A visit starts from an empty context with frozen
weights and immediate planning.

Each fit from 340 through 345 receives four matched visit seeds per body
from 44000–44023. Ordinary and delayed runs each use the same seven bodies
and starts. The delay adds 40 ms to every command. Additional matched
checks test ring feedback, reversed targets and moving goals. Feedback
benefit subtracts the score of the same objective under center feedback.

For each fit the primary scores average 28 visits in each condition.
The combined score weights ordinary and delayed control equally. Counts
of fits ahead compare paired means. Standard deviations are sample standard
deviations across the six fit means. Each fit sees a different group of
starts, so this spread includes the effect of the starts. It does not
isolate sensitivity to random initialization. These are exploratory
comparisons on previously used selection data.

## Reproduce

From the repository root, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m unittest lab.tests.test_averaged_training
.venv/bin/python -W error -m lab.continual.averaged_training --jobs 7 \
  --verify-against lab/.cache/r6/latency-selection \
  --output research/round-6/data/averaging.json
```

Omit `--verify-against` when the original six checkpoints are unavailable.
The runner always retrains the models from scratch. The option additionally
checks every unaveraged weight before evaluating the alternatives.
The [raw results](./data/averaging.json) retain the per-visit measurements,
weight checks and relative Euclidean distances from each final model.
The full comparison took 5 minutes 22 seconds with seven single-threaded
workers on a shared machine. It evaluated 72 model instances over 8,064
visits, including the paired goal checks.
The [tests](../../lab/tests/test_averaged_training.py) compare the streaming
calculations against direct averages and independently record a reduced
run of the unchanged optimizer.

# What does forced exploration cost?

**Planning helps on the two arms, tracker and rover. On the drones, cart and
tray, its decisions still cost reward even when the comparison receives the
same exploratory commands.** With the benchmark's exploration schedule, the
model beat the matched zero control in 382 of 384 visits on the first four
bodies, 32 of 288 on the three unstable bodies and 42 of 96 on the tray.

This is a **post hoc diagnosis** of the
[completed comparison](./data/confirmation.json). We reused its outcomes and
seeds to investigate a failure after seeing it. The
[locked protocol](protocol.md#confirmation), published benchmark results,
inference settings and live policy are unchanged. Any change to exploration
would need a fresh independent test before adoption.

## What was paired

We loaded the original 12 `reach-zero` fits, numbered 360–371, and applied
the locked `p0.001` calibration. Every 20-second visit started with empty
memory. The weights stayed frozen. The model still used the latest eight
observations and rewards and evaluated 25 candidate commands over two steps.
A command lasted 0.1 seconds. All 200 decisions counted, including downtime.

For each body and trial seed we kept the initial state, cables, physics and
the entire [sequence of proposals and random actions](../../lab/continual/lifetime.py).
We varied which commands were forced and who chose on the remaining steps.

- **Scheduled** forces the first eight random commands and then the original
  draws at probability 0.15. Across the 96 seeds this forced 27–49 commands
  per visit, averaging 37.01 including the first eight.
- **Eight** forces just the same first eight commands. All decisions from
  step 9 onward are free.
- **None** never overrides the chosen command. The model still sees random
  proposals and can move immediately. Across the seven familiar bodies it
  selected a nonzero command on 96% of decisions in this condition.

At each free decision, **plan** uses the frozen transfer model and **zero**
sends a vector of zeroes. Neutral in the original benchmark means zero
commands throughout. That still produces thrust in both the
[planar drone](../../lab/worlds/drone.py) and the
[quadcopter](../../lab/worlds/quad.py). The
[tray](../../lab/continual/tray.py) starts level with its ball at rest, so
continuous zero commands leave the ball at its original distance from the
goal. Zeroing commands after the opening can leave the ball moving.

## Mean reward over 200 decisions

Higher is better. Each body has 96 trials. The seven-body mean weights the
first seven equally and keeps the new tray separate. The original transfer
run is the scheduled plan column. The original zero control is the first
numeric column.

| Body | Always zero | Scheduled zero | Scheduled plan | Eight zero | Eight plan | Plan from start |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | −0.5628 | −0.6545 | −0.0647 | −0.6199 | −0.0367 | +0.0111 |
| Telescoping arm | −0.7180 | −0.7552 | +0.3294 | −0.7489 | +0.3848 | +0.4322 |
| Reaching arm | −0.7484 | −0.7806 | −0.0324 | −0.7735 | +0.0059 | +0.0385 |
| Planar drone | −0.8281 | −0.8395 | −0.8685 | −0.8353 | −0.8686 | −0.8657 |
| Cart and pole | −0.1036 | −0.1558 | −0.3038 | −0.1219 | −0.3014 | −0.1672 |
| Tracker | −0.3684 | −0.7339 | +0.5291 | −0.6374 | +0.5864 | +0.6204 |
| Quadcopter | −0.2707 | −0.4253 | −0.5230 | −0.3276 | −0.5151 | −0.5005 |
| Rover | −0.9025 | −0.8911 | +0.4160 | −0.8950 | +0.4510 | +0.5198 |
| Tilting tray | −0.7531 | −0.7936 | −0.8376 | −0.7894 | −0.8532 | −0.8279 |

Removing the later forced commands raised the seven-body mean by 0.0280
with a descriptive 95% interval of +0.0209 to +0.0350. Removing the opening
as well added 0.0478, with an interval of +0.0319 to +0.0653. Both increases
held in all 12 fit means. The trajectory changes after the first different
command, including what the model learns from the resulting feedback.
These comparisons measure the whole effect on a visit. They cannot isolate
the immediate disruption of an action from the information it provides.

### How much of the gap comes from exploration?

The first two columns add to the third, apart from rounding. The first is
the effect of forcing the benchmark commands on a zero controller. The
second replaces the zero controller with the model at free decisions while
keeping that schedule. The last two columns instead measure the effect of
adding forced commands when the model chooses all remaining actions.
A negative number means the named change cost reward.

| Body | Forcing on zero | Planning given schedule | Transfer vs always zero | Later forcing on planner | Opening on planner |
|---|---:|---:|---:|---:|---:|
| Seven-body mean | −0.0917 | +0.5897 | +0.4981 | −0.0280 | −0.0478 |
| Telescoping arm | −0.0372 | +1.0846 | +1.0474 | −0.0554 | −0.0474 |
| Reaching arm | −0.0322 | +0.7482 | +0.7160 | −0.0383 | −0.0326 |
| Planar drone | −0.0113 | −0.0291 | −0.0404 | +0.0000 | −0.0029 |
| Cart and pole | −0.0522 | −0.1480 | −0.2002 | −0.0024 | −0.1342 |
| Tracker | −0.3655 | +1.2630 | +0.8976 | −0.0573 | −0.0340 |
| Quadcopter | −0.1547 | −0.0976 | −0.2523 | −0.0079 | −0.0145 |
| Rover | +0.0114 | +1.3071 | +1.3185 | −0.0350 | −0.0688 |
| Tilting tray | −0.0405 | −0.0440 | −0.0845 | +0.0156 | −0.0253 |

The opening mattered particularly on the cart. Forcing it reduced the
planner's mean by 0.1342. The later overrides cost another 0.0024, with a
descriptive interval spanning zero. For the tray the later overrides were
associated with a gain of 0.0156, with an interval from −0.0030 to +0.0365.
The effect of exploration depends on the decisions that would replace it.

### Does planning help after identical initial experience?

Here both copies receive the same first eight commands and rewards. We
compare only decisions 9–200, with no more forced actions. A win means a
strictly higher mean reward on the matched visit. The identical prefix also
means the signs of the differences are the same for whole visits.

| Body | Zero after eight | Plan after eight | Planning gain | Visits won | Positive fits |
|---|---:|---:|---:|---:|---:|
| Seven-body mean | −0.6258 | −0.0183 | +0.6075 | 407/672 | 12/12 |
| Telescoping arm | −0.7498 | +0.4312 | +1.1809 | 94/96 | 12/12 |
| Reaching arm | −0.7743 | +0.0376 | +0.8119 | 95/96 | 12/12 |
| Planar drone | −0.8384 | −0.8731 | −0.0347 | 14/96 | 0/12 |
| Cart and pole | −0.1370 | −0.3239 | −0.1870 | 13/96 | 0/12 |
| Tracker | −0.6435 | +0.6313 | +1.2748 | 96/96 | 12/12 |
| Quadcopter | −0.3432 | −0.5385 | −0.1953 | 0/96 | 0/12 |
| Rover | −0.8949 | +0.5073 | +1.4022 | 95/96 | 12/12 |
| Tilting tray | −0.7909 | −0.8573 | −0.0664 | 52/96 | 5/12 |

The tray is a useful warning about win counts. The model won 52 of 96 visits
but had a lower mean. Over whole visits the average win was +0.0630 and the
average loss was −0.2135. Some losses were much larger than the gains.

### Paired gains under all three schedules

Every comparison below subtracts the matching zero control over all 200
steps. Brackets give descriptive 95% intervals from 20,000 resamples of the
12 paired fits. All bodies and trial seeds within a fit stay together.
Counts give visits won, then fits with positive mean gain. We looked at many
comparisons on the same seeds. These intervals describe variation among
the fits and do not account for that search.

| Body | Scheduled gain | Visits, fits | Eight gain | Visits, fits | No forcing gain | Visits, fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.5897 [+0.5790, +0.5998] | 414/672, 12/12 | +0.5832 [+0.5700, +0.5966] | 407/672, 12/12 | +0.5739 [+0.5626, +0.5847] | 431/672, 12/12 |
| Telescoping arm | +1.0846 [+1.0350, +1.1304] | 95/96, 12/12 | +1.1337 [+1.0830, +1.1922] | 94/96, 12/12 | +1.1502 [+1.1054, +1.1959] | 95/96, 12/12 |
| Reaching arm | +0.7482 [+0.7152, +0.7820] | 95/96, 12/12 | +0.7794 [+0.7473, +0.8129] | 95/96, 12/12 | +0.7869 [+0.7496, +0.8243] | 95/96, 12/12 |
| Planar drone | −0.0291 [−0.0367, −0.0235] | 18/96, 0/12 | −0.0333 [−0.0462, −0.0224] | 14/96, 0/12 | −0.0375 [−0.0497, −0.0279] | 20/96, 0/12 |
| Cart and pole | −0.1480 [−0.1684, −0.1274] | 10/96, 0/12 | −0.1795 [−0.2056, −0.1510] | 13/96, 0/12 | −0.0636 [−0.0886, −0.0412] | 29/96, 0/12 |
| Tracker | +1.2630 [+1.2325, +1.2946] | 96/96, 12/12 | +1.2238 [+1.1902, +1.2572] | 96/96, 12/12 | +0.9889 [+0.9531, +1.0209] | 96/96, 12/12 |
| Quadcopter | −0.0976 [−0.1068, −0.0884] | 4/96, 0/12 | −0.1875 [−0.2010, −0.1747] | 0/96, 0/12 | −0.2299 [−0.2428, −0.2160] | 0/96, 0/12 |
| Rover | +1.3071 [+1.2744, +1.3395] | 96/96, 12/12 | +1.3461 [+1.3066, +1.3817] | 95/96, 12/12 | +1.4223 [+1.3896, +1.4530] | 96/96, 12/12 |
| Tilting tray | −0.0440 [−0.0720, −0.0146] | 42/96, 3/12 | −0.0638 [−0.1219, −0.0150] | 52/96, 5/12 | −0.0748 [−0.0972, −0.0513] | 23/96, 0/12 |

Planning from the first decision still lost to zero on all 12 fit means for
each of the three unstable bodies and the tray. On the quadcopter it lost
every individual visit. This rules out forced exploration as the sole
explanation for the failures observed here. The test does not distinguish
poor motion forecasts, inaccurate rewards, limited planning depth or
difficulty identifying the controls.

## Crashes and falls

Counts include resets across all 96 visits per body. The other five bodies
do not record crashes or falls. Repeated failures within a visit count
separately. The first two columns come from the original benchmark.

| Body | Previous live | Retrained centered | Always zero | Scheduled zero | Scheduled plan | Eight zero | Eight plan | Plan from start |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Planar drone | 1270 | 1276 | 864 | 973 | 1225 | 864 | 1216 | 1208 |
| Cart and pole | 1363 | 1354 | 1027 | 1085 | 1221 | 1042 | 1216 | 1098 |
| Quadcopter | 1060 | 1057 | 672 | 796 | 994 | 671 | 994 | 957 |

The transfer model reduced failures relative to both older models. With
identical forced commands, replacing zero with planning added 252 planar
crashes, 136 cart falls and 198 quad crashes. Even planning immediately
left 344, 71 and 285 more failures respectively than always sending zero.

## Reproduction

The [runner](../../lab/continual/exploration_cost.py) checks every recorded
transfer and neutral visit against the corresponding row of
[confirmation.json](./data/confirmation.json). In the archived run all 1,536
replays matched exactly in early, overall and late reward and crash count.
Four additional conditions per visit brought the total to 4,608. Retraining
fit 360 from its seed reproduced all 384 of its archived visit records. The
[tests](../../lab/tests/test_exploration_cost.py) cover the draw sequence,
zero control, private memory, unchanged weights and aggregation.

Run these commands from the repository root with the project's locked
environment. The optional archives directory contains the numeric
`reach-zero-360.npz` through `reach-zero-371.npz` checkpoints saved by
[the original confirmation runner](../../lab/continual/transfer_check.py).
Omit `--archives lab/.cache/r6/confirm` to retrain those twelve fits from
their seeds. The runner reapplies the same calibration in either case.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m unittest lab.tests.test_exploration_cost
uv run --locked -m lab.continual.exploration_cost --jobs 4 \
  --archives lab/.cache/r6/confirm \
  --output lab/.cache/r6/exploration/visits.json \
  --summary lab/.cache/r6/exploration/summary.json
```

The raw JSON stores the source file digest, all six outcomes per body and
seed, the original count of exploratory commands, the mean over the first
eight decisions and the mean after them. The summary includes the matched
contrasts, failure totals, resampling intervals and each fit's difference.

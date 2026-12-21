# Does less stable training physics improve transfer?

**Keep the current training mixture.** We added an invisible hill to some simulated worlds. A
small departure from the start causes a push away from it along a random axis. Across six paired
development fits, all three hill mixtures reduced average reward with immediate actuation. The
existing model also led all three when we averaged immediate and delayed performance.

The steep hill in half of training episodes came closest. It reduced quadcopter crashes by five
with immediate actuation and by eight with a 40 ms delay. Cart falls went up by six and seven
respectively. Across all seven bodies it gave up 0.00593 immediately and gained 0.00097 with the
delay. Three of the six fits improved on the two-condition mean.

## How large were the changes?

We reused the [development group](control-choice.md). Each training initialization from 340 to
345 had four matching starts per body and condition, for 24 starts per body and 168 visits per
condition in each row. Simulator seeds ranged from 44000 to 44023. No fresh holdouts were
evaluated.

“Ordinary” means the current mixed-delay pretraining without an extra field. The fractions give
the share of training episodes that received a field. “Fits” counts positive paired changes
versus ordinary pretraining. Each fit averages its seven bodies and four visits per body equally.
The last two columns give equal weight to immediate actuation and an added 40 ms delay.

| Training mix | Immediate | Change | Fits | 40 ms | Change | Fits | Mean change | Fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | +0.0514 | — | — | -0.0911 | — | — | — | — |
| Hill ¼ | +0.0465 | -0.0049 | 2/6 | -0.1028 | -0.0117 | 1/6 | -0.0083 | 1/6 |
| Hill ½ | +0.0369 | -0.0145 | 1/6 | -0.0898 | +0.0012 | 3/6 | -0.0066 | 3/6 |
| Well ½ | +0.0435 | -0.0079 | 2/6 | -0.0894 | +0.0017 | 3/6 | -0.0031 | 3/6 |
| Steep hill ½ | +0.0455 | -0.0059 | 3/6 | -0.0901 | +0.0010 | 4/6 | -0.0025 | 3/6 |
| Steep well ½ | +0.0453 | -0.0061 | 2/6 | -0.1057 | -0.0146 | 3/6 | -0.0103 | 4/6 |

The quarter mixture lost in five of six combined comparisons. At one half, the moderate hill
produced a small delayed gain over ordinary training, with only three fits ahead. The steep well
illustrates why both the size of the change and the count matter. Two losses of 0.0374 and 0.0566
outweighed four wins.

## Does the sign matter?

We also reversed the field to pull displaced worlds back toward the starting point. Each sign
comparison uses the same affected episodes, directions, command sequences and field strengths.
The final column shows how the average paired difference changes when dropping each of the six
fits in turn.

| Comparison | Mean change | Fits | Omitting one fit at a time |
| --- | ---: | ---: | ---: |
| Hill ¼ minus Ordinary | -0.00828 | 1/6 | -0.01038 to -0.00701 |
| Hill ½ minus Ordinary | -0.00665 | 3/6 | -0.00995 to -0.00239 |
| Steep hill ½ minus Ordinary | -0.00248 | 3/6 | -0.00967 to +0.00704 |
| Hill ½ minus Well ½ | -0.00355 | 2/6 | -0.00897 to +0.00015 |
| Steep hill ½ minus Steep well ½ | +0.00786 | 4/6 | +0.00318 to +0.01546 |

The steep hill beat its steep well control, while the moderate hill trailed its moderate well.
The steep hill’s comparison with ordinary training can flip sign if one fit is left out. With six
fits and several related comparisons, treat these small differences as exploratory.

## What changed in pretraining?

A pushing field and its sign-reversed pulling control let us ask whether an advantage came
specifically from unstable motion. We used the same
[four generated world families](../round-5/worlds.md). The
[earlier diversity study](diverse-training.md) replaced
whole worlds and changed sensor layouts. Here the only change was a smooth local acceleration on
the driven node.

For each selected episode we drew a unit axis **u** uniformly in the plane. With `s` the
displacement along that axis from the starting position, a hill adds the following acceleration.

```text
a = k × s × exp(−0.5 × (s / 0.24)²) × u
```

At the starting point the extra acceleration is zero. A small departure increases the outward
push. The push peaks at a displacement of 0.24 in the world's own units, then fades. This limits
repeated driving into boundary stops. A well flips the sign of the same force. Moderate `k` is
uniform from 12 to 36 per second squared. Steep fields triple that episode’s draw. Each 20 ms
integration tick adds `a × 0.02` to velocity before the normal damped step. Springs, gravity,
contacts, motor response and the observation map remain unchanged. Other forces can still
overcome this perturbation.

We kept [the deployed 80 ms recipe](control.md) fixed. Each fit used 4,096 generated episodes of
32 commands, eight passes, 8,192 updates and 4,058 weights. The two branches compare an executed
command with zero, held twice. The learner saw the same anonymous signals as before. No angle,
direction, episode type or stability labels were added.

- A separate random stream draws the axis, strength and episode order. We selected exactly one
  quarter or one half within each family, wiring layout and training delay. The quarter is a
  subset of the half. The sign and strength comparisons use the same selected episodes. Half of
  each training block had 40 ms motor delay and half had none.
- For every fit and variant we verified raw starts, goals, actuator maps and all generated
  commands against ordinary worlds. Every unmodified episode preserved its observations
  throughout the 32 commands. The reached-goal sampler used the same frame indices. Changed paths
  can change the coordinates of the chosen goals.
- All six ordinary fits reproduced the saved weights byte for byte and matched **every** body
  visit and changed-goal result in the [selection record](./data/control-selection.json). The
  same inference penalty of 0.001, full slope correction, radius-square proposals and two-command
  horizon applied everywhere. Each 20 s visit used 250 decisions and 5,000 proposals.

## Did the generated motion actually become more sensitive?

We repeated each generated trajectory with the driven node displaced by 0.0001 along the same
random axis. The field’s anchor, spring rest positions, motor delays and commands stayed fixed.
We counted a trajectory as growing if the separation of the two driven nodes increased by more
than 25% after 400 ms.

We also repeated the perturbation at the **eight actual training forks per episode**, holding the
recorded proposal for two commands. This shorter 160 ms probe counted growth above 5%. Each
fraction pools all episodes or all forks, including the unchanged ones. The diagnostic copies
never supplied training examples.

“Inside field” counts all forks where the assigned field was active and the displacement along
its axis was within 0.24 of the start. In this region the hill amplifies small departures and the
well opposes them. The slope reverses beyond it. “At boundary” is the fraction of unperturbed
command endpoints where either driven coordinate was at a hard limit. Growth here measures local
sensitivity under a chosen command sequence. It cannot establish long-term chaotic dynamics.

| Training mix | Changed per fit | Inside field | Growing at 400 ms | Growing at forks | At boundary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0.00% | 1.31% | 0.35% | 1.10% |
| Hill ¼ | 1024 | 7.53% | 17.50% | 3.35% | 1.22% |
| Hill ½ | 2048 | 15.10% | 33.97% | 6.37% | 1.31% |
| Well ½ | 2048 | 34.96% | 0.68% | 4.04% | 0.96% |
| Steep hill ½ | 2048 | 8.93% | 48.24% | 5.80% | 1.66% |
| Steep well ½ | 2048 | 45.70% | 0.68% | 2.24% | 0.86% |

A steeper hill produced more early growth, yet fewer sensitive training forks than a moderate
hill at the same dose. With steep hills the share of all worlds inside the locally unstable
region fell from **46.81% at the first fork** (240 ms) to **1.55% at the last** (2.48 s). The
share of forks with growing separation fell from **33.15% to 1.09%** over the same period.
Ordinary training produced 0.92% and 0.24%. Contact, hard limits and the slope outside the
central region can also change the measured separation.

This suggests a more focused next test. Keep eight forks per episode and compare short, matched
segments around repeated disturbances with the current long trajectories. Measure whether
sensitive decisions keep appearing after the first few commands, and whether the same learner
responds better to disturbances in unfamiliar bodies. A higher growth rate at startup alone gave
little evidence of better control.

## Which bodies changed?

The first number is the ordinary training reference’s reward. All subsequent columns are
**differences** from that reference on identical starts. A 40 ms label indicates an added
actuation delay.

| Body | Ordinary | Hill ¼ | Hill ½ | Well ½ | Steep hill ½ | Steep well ½ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.4699 | -0.0132 | -0.0266 | +0.0110 | +0.0180 | +0.0026 |
| Telescoping arm · 40 ms | -0.1623 | +0.0357 | -0.0450 | +0.0485 | -0.0145 | -0.0144 |
| Reaching arm | +0.1961 | -0.0144 | -0.0523 | +0.0196 | -0.0331 | -0.0387 |
| Reaching arm · 40 ms | +0.1124 | +0.0009 | +0.0238 | -0.0063 | +0.0328 | -0.0453 |
| Planar drone | -0.8343 | +0.0087 | +0.0034 | +0.0032 | +0.0000 | +0.0068 |
| Planar drone · 40 ms | -0.8165 | -0.0090 | -0.0120 | -0.0105 | -0.0080 | -0.0082 |
| Cart and pole | -0.0094 | -0.0142 | -0.0561 | -0.0955 | -0.0275 | +0.0439 |
| Cart and pole · 40 ms | -0.1261 | -0.0314 | +0.0471 | -0.0289 | -0.0280 | -0.0102 |
| Tracker | +0.6431 | +0.0145 | -0.0085 | -0.0131 | +0.0137 | -0.0004 |
| Tracker · 40 ms | +0.4933 | -0.0018 | +0.0173 | -0.0010 | +0.0310 | +0.0134 |
| Quadcopter | -0.5261 | -0.0054 | -0.0013 | +0.0042 | +0.0113 | -0.0105 |
| Quadcopter · 40 ms | -0.5327 | -0.0141 | +0.0073 | -0.0000 | +0.0058 | +0.0019 |
| Rover | +0.4206 | -0.0100 | +0.0397 | +0.0155 | -0.0239 | -0.0462 |
| Rover · 40 ms | +0.3944 | -0.0621 | -0.0299 | +0.0099 | -0.0122 | -0.0395 |

The moderate hill helped the cart with delayed commands in five of six fits. That mean gain of
0.0471 came with a loss of 0.0561 when commands arrived immediately. All five altered mixtures
lost on the delayed planar drone.

### Failure counts

Each cell counts all crashes or falls in 24 visits. The planar drone, cart and quadcopter can
each fail repeatedly in a visit.

| Training mix | Planar | Cart | Quad | Planar, 40 ms | Cart, 40 ms | Quad, 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 294 | 235 | 240 | 291 | 261 | 251 |
| Hill ¼ | 291 | 240 | 239 | 296 | 269 | 246 |
| Hill ½ | 296 | 250 | 236 | 298 | 250 | 244 |
| Well ½ | 294 | 258 | 245 | 295 | 270 | 250 |
| Steep hill ½ | 297 | 241 | 235 | 292 | 268 | 243 |
| Steep well ½ | 293 | 223 | 238 | 286 | 266 | 250 |

### Changed goals

These are absolute mean rewards or differences in the final ten seconds. Ring benefit compares a
ring-shaped objective under matching feedback with that same objective scored under center
feedback. Moving benefit repeats the comparison for a moving goal. Reversal switches a hidden
target after ten seconds. The changes never enter training.

| Training mix | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | +0.8168 | +0.3700 | +0.6926 | +0.2629 | +0.4146 | +0.1633 |
| Hill ¼ | +0.8296 | +0.3524 | +0.6995 | +0.2638 | +0.3953 | +0.1370 |
| Hill ½ | +0.8292 | +0.3952 | +0.7441 | +0.2601 | +0.3805 | +0.1311 |
| Well ½ | +0.8085 | +0.3548 | +0.6853 | +0.2903 | +0.3899 | +0.1483 |
| Steep hill ½ | +0.8293 | +0.3861 | +0.7264 | +0.2760 | +0.3682 | +0.0970 |
| Steep well ½ | +0.8225 | +0.3510 | +0.6857 | +0.2527 | +0.3805 | +0.1321 |

The moderate hill on half of episodes increased the ring feedback benefit by 0.0515 on average,
gaining in five of six fits. Only 0.0252 of the gain came from better ring performance with
matching feedback. The rest came from scoring worse under center feedback. The moderate well
improved the hidden reversal in all six fits, but every altered mixture lowered both the mean
moving-goal score and its feedback benefit.

## Reproduce

The [runner](../../lab/continual/unstable_training.py) accepts only the six development fits for
this experiment. Its control always checks saved selection trajectories. When the original
`lab/.cache/r6/latency-selection/ends-4-{340..345}.npz` files are present it checks all reference
weights as well. This run used those files. Training archives are separate from the
[raw measured visits and diagnostics](./data/unstable-training.json).

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.unstable_training --jobs 6 \
  --output research/round-6/data/unstable-training.json
.venv/bin/python -m lab.continual.unstable_training --summarize \
  --output research/round-6/data/unstable-training.json
.venv/bin/python -m unittest lab.tests.test_unstable_training
```

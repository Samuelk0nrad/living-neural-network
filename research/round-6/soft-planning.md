# Do smaller commands help when the predicted rewards are close?

**The largest improvement came from removing forced random commands.**
On the three development fits, the mean reward went from −0.0636 with
the original greedy planner and exploration schedule to −0.0045 with
greedy planning at every step. Averaging the commands at a temperature
of 0.0002 brought the latter to +0.0030. This second gain is small and
sensitive to temperature. The average fell at both 0.0001 and 0.0003.

The experiment used only [development](protocol.md) fits 330–332 and
simulation seeds 43000–43011. We chose the follow-up grid and goal
checks after looking at these results. All numbers describe this
search. The [locked comparison](choice.md) and its default remain
unchanged.

## How the command changes

The [planner](../../lab/continual/soft_planning.py) uses the frozen
reach-zero model with full slope calibration and a temporary fit penalty
of 0.001. At each planned step, the model predicts two rewards per
proposal. For proposal `i`, let `q[i]` be their mean. The controller
sends the weighted mean of all proposals, with weights proportional to
`exp((q[i] − max(q)) / temperature)`. The 25 commands include zero,
12 random vectors and their negatives. Opposing commands cancel exactly
when their scores tie. A large predicted advantage concentrates the
weight on the best proposal.

This changes the action space. The weighted mean can be a **new command
whose outcome was never scored**. Even two good commands can have a poor
average. The planner makes no extra forecast to validate that average.
The reward spread reflects the model's preferences, which may be
wrong. It does not measure uncertainty about the physics.

Every scheduled planning call has the same 25 proposals at the same
time index. The model still learns from its last eight real transitions
with fixed network weights. No body name or failure signal enters
the planner. The same temperature applies on every body.

- **Scheduled** uses the first eight random commands and a 15% random
  chance thereafter. This matches the locked experiment.
- **Eight** keeps only the first eight random commands.
- **None** plans from step one. The proposal set is still random.
  Planning more often increases computation per visit.

In the tables, *zero* means zero on planned steps. Only the zero row
under *None* sends zero for the whole visit. *Greedy* chooses the highest
scoring proposal exactly as before. Other numbers give the temperature
in reward units. For the adaptive rows we multiplied the indicated
coefficient by the standard deviation of either the 25 forecasts
(*forecast*) or the last eight available real rewards (*reward*).
A zero scale gives greedy selection. The reward variant also uses
greedy selection until a real reward is available. Normalizing by forecast spread removes sensitivity to its
absolute size. These are experimental inference rules with no new
trained parameters.

## Paired development results

Each configuration has 84 visits of 200 decisions each. We averaged
four visits per body per fit and gave the seven bodies equal weight.
Failure counts total 12 visits per body, including every reset. The
scheduled greedy results match all 84 visits of the two-step reference
in the [delayed training experiment](./data/delayed.json).

| Change | Mean gain | Paired wins | Gain on fits 330, 331, 332 |
|---|---:|---:|---:|
| Remove forced exploration, keep greedy | +0.0591 | 60/84 | +0.0777, +0.0672, +0.0325 |
| Add averaging at 0.0002 with exploration already off | +0.0074 | 48/84 | +0.0054, +0.0120, +0.0049 |
| Change both together | +0.0666 | 56/84 | +0.0832, +0.0791, +0.0374 |

Removing forced exploration raises planning calls from 166.3 to 200
per visit on average, about 20% more. On that same budget, averaging at
0.0002 helped the quadcopter (+0.0671, 17 fewer crashes) and the rover
(+0.0451), but hurt the reaching arm (−0.0708). There were three fewer
planar crashes and one extra cart fall. The drone, cart and quad all
scored worse than sending zero commands throughout. Reduced crashes
compared with greedy planning leave substantial control failures.

With the original schedule, the best fixed temperature was 0.0001.
Its gain of 0.0280 came with four additional planar crashes. Neither
of the adaptive scales produced a convincing improvement. The largest
overall mean (+0.0123 with temperature 0.00001 and no forced exploration)
came with four more planar crashes than greedy on the same schedule.

## Response to changed goals

The goal checks each use 48 matched visits across four generated
families. The ring score and hidden reversal use the final ten seconds.
Feedback benefit subtracts the ring score under center feedback from
the ring score when the model receives ring feedback. Both runs begin
with fresh memory, the same physics and the same proposal sets.

| Exploration | Rule | Ring | Ring feedback benefit | Reversal |
|---|---:|---:|---:|---:|
| scheduled | greedy | +0.3270 | +0.4391 | +0.2079 |
| scheduled | 0.0001 | +0.3026 | +0.3906 | +0.1810 |
| scheduled | 0.0002 | +0.3226 | +0.4330 | +0.1386 |
| none | greedy | +0.3505 | +0.5248 | +0.2271 |
| none | 0.00001 | +0.3569 | +0.5221 | +0.1863 |
| none | 0.0002 | +0.3392 | +0.5211 | +0.2295 |

At 0.0002 with forced exploration off, the ring score fell by 0.0113
against greedy on the same schedule. Feedback benefit fell by 0.0037,
and reversal improved by 0.0024. This gives little evidence of a
general improvement in adaptation. With exploration on, the same
temperature reduced reversal reward by 0.0693.

A useful next test would compare greedy and 0.0002 with no forced
exploration against the existing planner on fresh trials. Keep the
two greedy schedules as separate controls. For the quadcopter, the
averaged commands reduced crashes but still lost to zero in all
12 visits. A new experiment should retain that absolute baseline.

## Full development sweep

### Scheduled exploration

| Rule | Mean | Telescoping | Reaching | Drone | Cart | Tracker | Quad | Rover | Drone crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | -0.6406 | -0.591 | -0.829 | -0.835 | -0.161 | -0.766 | -0.405 | -0.897 | 121 | 137 | 94 |
| greedy | -0.0636 | +0.360 | -0.042 | -0.854 | -0.355 | +0.539 | -0.506 | +0.411 | 151 | 159 | 119 |
| 0.00001 | -0.0526 | +0.353 | -0.005 | -0.851 | -0.309 | +0.560 | -0.505 | +0.389 | 154 | 153 | 116 |
| 0.00003 | -0.0602 | +0.365 | -0.004 | -0.858 | -0.335 | +0.524 | -0.504 | +0.392 | 157 | 157 | 115 |
| 0.00005 | -0.0564 | +0.374 | +0.021 | -0.856 | -0.340 | +0.529 | -0.492 | +0.369 | 153 | 157 | 113 |
| 0.0001 | -0.0356 | +0.403 | -0.004 | -0.861 | -0.293 | +0.553 | -0.491 | +0.444 | 155 | 152 | 115 |
| 0.0002 | -0.0650 | +0.336 | -0.084 | -0.852 | -0.288 | +0.530 | -0.478 | +0.382 | 152 | 149 | 112 |
| 0.0003 | -0.0652 | +0.406 | -0.021 | -0.854 | -0.364 | +0.520 | -0.469 | +0.325 | 155 | 162 | 114 |
| 0.001 | -0.0811 | +0.409 | -0.116 | -0.865 | -0.332 | +0.556 | -0.492 | +0.272 | 153 | 159 | 110 |
| 0.003 | -0.1793 | +0.304 | -0.198 | -0.850 | -0.298 | +0.471 | -0.464 | -0.221 | 143 | 152 | 109 |
| 0.01 | -0.2697 | +0.164 | -0.297 | -0.843 | -0.244 | +0.296 | -0.447 | -0.517 | 134 | 148 | 104 |
| 0.03 | -0.3843 | -0.094 | -0.436 | -0.844 | -0.206 | -0.128 | -0.437 | -0.544 | 121 | 140 | 101 |
| 0.1 | -0.5326 | -0.406 | -0.638 | -0.836 | -0.228 | -0.451 | -0.405 | -0.764 | 119 | 144 | 98 |

### Eight initial random commands

| Rule | Mean | Telescoping | Reaching | Drone | Cart | Tracker | Quad | Rover | Drone crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | -0.6296 | -0.701 | -0.829 | -0.837 | -0.103 | -0.669 | -0.349 | -0.919 | 108 | 131 | 84 |
| greedy | -0.0413 | +0.490 | -0.015 | -0.861 | -0.283 | +0.586 | -0.539 | +0.333 | 157 | 150 | 125 |
| 0.0001 | -0.0647 | +0.413 | -0.072 | -0.861 | -0.370 | +0.546 | -0.495 | +0.388 | 154 | 162 | 112 |
| 0.001 | -0.1131 | +0.386 | -0.179 | -0.852 | -0.320 | +0.550 | -0.473 | +0.096 | 151 | 155 | 110 |
| 0.003 | -0.2196 | +0.274 | -0.227 | -0.848 | -0.246 | +0.512 | -0.442 | -0.559 | 138 | 147 | 105 |
| 0.01 | -0.4181 | -0.246 | -0.608 | -0.830 | -0.201 | +0.103 | -0.452 | -0.694 | 118 | 140 | 100 |
| 0.03 | -0.5765 | -0.446 | -0.758 | -0.835 | -0.172 | -0.508 | -0.401 | -0.914 | 109 | 136 | 91 |
| 0.1 | -0.6146 | -0.607 | -0.786 | -0.837 | -0.157 | -0.630 | -0.366 | -0.918 | 108 | 135 | 85 |

### No forced exploration

| Rule | Mean | Telescoping | Reaching | Drone | Cart | Tracker | Quad | Rover | Drone crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | -0.5751 | -0.682 | -0.705 | -0.832 | -0.086 | -0.499 | -0.299 | -0.923 | 108 | 126 | 84 |
| greedy | -0.0045 | +0.461 | +0.014 | -0.853 | -0.185 | +0.628 | -0.532 | +0.436 | 150 | 138 | 124 |
| 0.00001 | +0.0123 | +0.464 | +0.012 | -0.859 | -0.167 | +0.625 | -0.491 | +0.502 | 154 | 137 | 115 |
| 0.00003 | +0.0035 | +0.481 | -0.005 | -0.862 | -0.197 | +0.625 | -0.485 | +0.467 | 154 | 141 | 111 |
| 0.00005 | -0.0123 | +0.501 | -0.060 | -0.856 | -0.182 | +0.632 | -0.496 | +0.374 | 151 | 138 | 110 |
| 0.0001 | -0.0152 | +0.479 | -0.006 | -0.860 | -0.155 | +0.622 | -0.489 | +0.303 | 150 | 136 | 108 |
| 0.0002 | +0.0030 | +0.476 | -0.057 | -0.855 | -0.192 | +0.633 | -0.465 | +0.481 | 147 | 139 | 107 |
| 0.0003 | -0.0360 | +0.404 | -0.150 | -0.854 | -0.094 | +0.570 | -0.468 | +0.340 | 148 | 130 | 108 |
| 0.001 | -0.1059 | +0.372 | -0.141 | -0.863 | -0.114 | +0.575 | -0.466 | -0.105 | 144 | 132 | 108 |
| 0.003 | -0.2737 | +0.182 | -0.406 | -0.852 | -0.114 | +0.417 | -0.461 | -0.682 | 134 | 128 | 103 |
| 0.01 | -0.5461 | -0.597 | -0.654 | -0.834 | -0.228 | -0.184 | -0.397 | -0.930 | 113 | 145 | 93 |
| 0.03 | -0.5843 | -0.595 | -0.707 | -0.834 | -0.167 | -0.470 | -0.392 | -0.926 | 108 | 137 | 91 |
| 0.1 | -0.5850 | -0.639 | -0.708 | -0.833 | -0.155 | -0.486 | -0.350 | -0.924 | 108 | 134 | 79 |
| forecast × 0.02 | -0.0073 | +0.500 | -0.041 | -0.858 | -0.136 | +0.619 | -0.519 | +0.385 | 155 | 133 | 123 |
| forecast × 0.05 | -0.0001 | +0.544 | -0.025 | -0.854 | -0.196 | +0.609 | -0.494 | +0.415 | 154 | 140 | 121 |
| forecast × 0.1 | -0.0166 | +0.507 | -0.043 | -0.854 | -0.180 | +0.621 | -0.489 | +0.321 | 149 | 137 | 117 |
| forecast × 0.2 | -0.0397 | +0.482 | -0.025 | -0.847 | -0.147 | +0.575 | -0.499 | +0.184 | 147 | 134 | 122 |
| reward × 0.001 | -0.0258 | +0.434 | -0.059 | -0.855 | -0.206 | +0.627 | -0.539 | +0.418 | 152 | 141 | 120 |
| reward × 0.003 | -0.0138 | +0.453 | -0.061 | -0.862 | -0.160 | +0.606 | -0.532 | +0.460 | 150 | 134 | 123 |
| reward × 0.01 | -0.0020 | +0.478 | -0.009 | -0.864 | -0.152 | +0.635 | -0.539 | +0.437 | 154 | 133 | 124 |
| reward × 0.03 | -0.0241 | +0.399 | -0.043 | -0.847 | -0.209 | +0.603 | -0.510 | +0.438 | 139 | 141 | 123 |

## Reproduce

From the repository root, reuse the development archives or build the
three missing checkpoints. Regenerating a checkpoint trains the original
two-step model only. These commands do not call any held-out policy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - <<'PY'
from lab.continual import delayed_effect, demo, screen, soft_planning

for init in screen.INITS:
    path = soft_planning.ARCHIVES / f"2-zero-1.0-{init}.npz"
    if not path.exists():
        model, _ = delayed_effect.fit(init, 2, "zero", 1.0)
        demo.save(model, path)
PY

out=lab/.cache/r6/soft
.venv/bin/python -m lab.continual.soft_planning --jobs 6 --output "$out/base.json"
.venv/bin/python -m lab.continual.soft_planning --jobs 6 --follow-up --output "$out/follow-up.json"
.venv/bin/python -m lab.continual.soft_planning --jobs 6 --goals --output "$out/goals.json"
.venv/bin/python -m unittest lab.tests.test_soft_planning
```

The first sweep covers all three schedules with zero, greedy, and
temperatures 0.0001, 0.001, 0.003, 0.01, 0.03 and 0.1. The follow-up
adds smaller fixed temperatures on two schedules and two adaptive
variants with no forced exploration. The JSON files preserve the fit,
trial seed, body or goal family, scores, and the number of failures on
each native visit. `planned_power` averages squared command components
over planned decisions only. It measures command size, with no claim
about physical energy use.

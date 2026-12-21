# How much history and model capacity help the 80 ms controller?

21 December 2026. **Exploratory comparison on the six selection fits.**
We change one setting at a time in the [current controller](control-choice.md)
and retrain from scratch. [Full paired results](./data/capacity.json)

**Keep eight observations and 48 dynamics units.** This setting gave
the highest mean reward in ordinary conditions and under a hidden
40 ms motor delay. It beat the seven alternatives in 34 of 42 paired
fit comparisons on combined reward. Excluding the rover left the same
setting ahead of all seven on average.

The best delayed score was still −0.09107, with 261 cart falls over
24 visits. Changing the size of the network or its history alone left
a substantial control problem.

## Reward on seven bodies

History counts completed commands. Width counts hidden units in the
dynamics network. Scores are mean reward over the full visit. The
combined score weights ordinary and delayed visits equally. Change
compares that score with 8 / 48. We count strict improvements among
six paired fits and 336 paired visits.

| History / width | Ordinary | Fits ahead | 40 ms | Fits ahead | Combined | Fits ahead | Change | Visits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 48 | −0.03413 | 0/6 | −0.16013 | 1/6 | −0.09713 | 0/6 | −0.07730 | 111 |
| 6 / 48 | +0.03197 | 1/6 | −0.12466 | 1/6 | −0.04634 | 1/6 | −0.02652 | 141 |
| 8 / 48 | +0.05141 | — | −0.09107 | — | −0.01983 | — | +0.00000 | — |
| 12 / 48 | +0.02691 | 0/6 | −0.12858 | 0/6 | −0.05084 | 0/6 | −0.03101 | 149 |
| 16 / 48 | +0.04254 | 3/6 | −0.15636 | 0/6 | −0.05691 | 1/6 | −0.03708 | 146 |
| 8 / 24 | +0.04920 | 2/6 | −0.11909 | 2/6 | −0.03494 | 2/6 | −0.01511 | 151 |
| 8 / 72 | +0.04180 | 2/6 | −0.09367 | 3/6 | −0.02594 | 2/6 | −0.00611 | 163 |
| 8 / 96 | +0.04116 | 2/6 | −0.11393 | 2/6 | −0.03638 | 2/6 | −0.01655 | 149 |

## What longer and shorter histories changed

The eight-command history won 22 of the 24 paired comparisons against
the other four lengths on combined reward. Those comparisons reuse
the same six baseline fits. Leaving any single fit out still put eight
commands ahead of each of the four alternatives.

- **Four commands** helped the cart and quadcopter. Ordinary cart falls
  went from 235 to 208. Delayed quad crashes went from 251 to 237.
  At the same time ordinary planar drone crashes rose from 294 to 304
  and ordinary rover reward dropped by 0.25710. Four commands lost
  on combined reward in all six fits.
- **Six commands** recovered much of that reward. The combined gap
  narrowed to 0.02652, but five fits still lost. The rover remained
  particularly sensitive to delayed control, losing 0.12085.
- **Twelve commands** improved ring and reversed-goal scores in all
  six fits. The cart fell 25 more times in ordinary conditions and
  26 more with a delay. For fit 341 alone the ordinary count rose from 32 to
  47 across four visits. All six fits lost in both timing conditions.
- **Sixteen commands** raised ring reward by 0.17622 and reward after
  goal reversal by 0.13542.
  Moving-goal reward fell by 0.09743. All six fits agreed on each of
  those directions. Delayed control lost 0.06529 on average, with lower
  mean reward on every body and in every fit. Fit 345 was essentially
  tied under delay (−0.00004).

The goal checks suggest testing how the model uses older evidence.
One way to distinguish the effects of longer motion and reward histories
would be to mask older rows separately in each input to one frozen
model. That comparison would hold the learned weights fixed.

## What changed with network width

Each width alternative beat the current model in two of six paired
fits on combined reward. All three increased the number of cart falls
in both timing conditions.

- **24 units** reduced the weight count by 60% and the measured time per
  decision by 17%. Ordinary reward fell by just 0.00220. Delayed reward
  fell by 0.02802, with losses on every body and 24 extra cart falls.
- **72 units** came closest on combined reward, down 0.00611. Removing
  one fit at a time put the difference between −0.01427 and +0.00165.
  With the hidden delay, the rover gained 0.07846 and the telescoping
  arm lost 0.07700.
- **96 units** more than tripled the parameter count. Decisions took
  37% longer in the controlled timing check. Combined reward fell by
  0.01655 and cart falls increased by 10 ordinary and 19 delayed.

## Differences by fit and body

Each entry is the change in combined reward relative to 8 / 48. The
first table gives the six fit averages. The second gives body averages
across those fits. Polar is the telescoping arm, Arm is the reaching arm,
Planar is the planar drone and Quad is the quadcopter.

| History / width | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 48 | −0.16008 | −0.06987 | −0.06102 | −0.03470 | −0.07216 | −0.06599 |
| 6 / 48 | −0.05790 | −0.00464 | −0.02803 | +0.01697 | −0.04106 | −0.04444 |
| 12 / 48 | −0.03170 | −0.04630 | −0.03535 | −0.00493 | −0.02917 | −0.03859 |
| 16 / 48 | −0.04750 | −0.04012 | −0.06030 | −0.04306 | −0.04283 | +0.01133 |
| 8 / 24 | −0.04785 | +0.00745 | −0.03487 | +0.01683 | −0.02798 | −0.00425 |
| 8 / 72 | −0.04487 | −0.01027 | −0.01013 | +0.02621 | −0.03231 | +0.03473 |
| 8 / 96 | −0.06391 | −0.01446 | +0.00334 | −0.02138 | −0.03476 | +0.03186 |

| History / width | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 48 | −0.15318 | −0.10626 | −0.00735 | +0.05683 | −0.15086 | +0.02800 | −0.20831 |
| 6 / 48 | −0.08064 | −0.01892 | −0.00338 | +0.00499 | −0.02854 | +0.01022 | −0.06934 |
| 12 / 48 | −0.04741 | −0.06708 | −0.00215 | −0.10685 | −0.01379 | +0.01386 | +0.00636 |
| 16 / 48 | −0.04361 | −0.08034 | −0.00032 | −0.03589 | −0.05135 | +0.00016 | −0.04821 |
| 8 / 24 | −0.00646 | −0.00644 | −0.00049 | −0.07174 | −0.01065 | −0.00465 | −0.00535 |
| 8 / 72 | −0.05223 | +0.00595 | −0.00392 | −0.03814 | −0.00373 | +0.00760 | +0.04172 |
| 8 / 96 | −0.01044 | −0.03493 | −0.00405 | −0.06347 | −0.00957 | −0.01196 | +0.01854 |

## Crashes and falls

Each cell counts events over 24 visits. A visit can contain many events.
The first three columns after the setting give ordinary counts.

| History / width | Planar | Cart | Quad | Delayed planar | Delayed cart | Delayed quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 48 | 304 | 208 | 231 | 298 | 257 | 237 |
| 6 / 48 | 300 | 232 | 236 | 288 | 261 | 241 |
| 8 / 48 | 294 | 235 | 240 | 291 | 261 | 251 |
| 12 / 48 | 302 | 260 | 238 | 298 | 287 | 244 |
| 16 / 48 | 289 | 246 | 240 | 285 | 273 | 251 |
| 8 / 24 | 300 | 248 | 242 | 291 | 285 | 251 |
| 8 / 72 | 293 | 241 | 235 | 293 | 277 | 243 |
| 8 / 96 | 298 | 245 | 241 | 294 | 280 | 251 |

## Changed goals

These separate tests score the final ten seconds on generated worlds.
Each setting gets 96 family and seed pairs for center, ring and reversal
and 24 starts for the moving goal. Benefit measures the change in the
actual objective's score when the model receives the correct feedback
instead of center feedback.

| History / width | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 48 | +0.68564 | +0.23445 | +0.42137 | +0.15363 | +0.29539 | +0.07733 |
| 6 / 48 | +0.79454 | +0.30872 | +0.59588 | +0.21172 | +0.37533 | +0.10797 |
| 8 / 48 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| 12 / 48 | +0.87202 | +0.49603 | +0.89150 | +0.34965 | +0.37099 | +0.10169 |
| 16 / 48 | +0.88492 | +0.54622 | +0.95938 | +0.39830 | +0.31713 | +0.05618 |
| 8 / 24 | +0.82907 | +0.35912 | +0.69222 | +0.26113 | +0.39490 | +0.18195 |
| 8 / 72 | +0.82664 | +0.37003 | +0.69757 | +0.28239 | +0.36924 | +0.09621 |
| 8 / 96 | +0.81129 | +0.37241 | +0.68028 | +0.28335 | +0.40942 | +0.15105 |

## Which parts of the model change

The current controller keeps the last eight commands and outcomes, up
to 640 ms. Its dynamics network uses 48 hidden units per channel. The
reward readout and sensor weighting use 24 features in all runs.

- Changing **history** changes the window for dynamics, sensor weighting
  and the temporary reward fit together. A wider window also introduces
  more learned input weights and makes the temporary regression larger.
  Windows are zero padded until enough observations arrive. Training
  forks follow 3, 7, 11, 15, 19, 23, 27 and 31 commands. Six of eight
  forks fill an eight-command window. Only four fill a 16-command window.
  A longer history would get more practice on longer training episodes.
- Changing **width** changes the dynamics network, including the square
  matrix that mixes shared sensor information. The memory length and
  reward model dimensions stay fixed. All parameters train together,
  so the resulting reward model can still learn different weights.

## What stayed fixed

Every setting uses the [same two-step training](two-step.md). A training
fit sees 4,096 generated episodes of 32 commands in four families and four
sensor and motor layouts. Half the episodes per family and layout have a
hidden 40 ms motor delay. Both alternatives inherit pending commands at
each fork. The reached goals, reward labels, order of examples and
optimizer schedule are paired within each initialization. Different
shapes necessarily change the random initialization of some weights.

Eight forks per episode and eight passes through batches of 32 give
8,192 Adam updates. The loss covers motion, reward and the reward
contrast with weight 60. Each network uses the same training penalty
of 0.01. Inference uses the full-slope correction with penalty 0.001,
`radius-square` command proposals and a frozen network.

Each fit uses four different simulation seeds. Fits 340–345 cover
44000–44023, with identical starts across settings. Each method gets
168 ordinary visits and 168 with a hidden 40 ms delay across seven
bodies. A visit takes 20 simulated seconds, with 250 decisions and
5,000 proposals. Every proposal gets two predictions 80 ms apart.

The comparison uses existing development bodies and seeds. Each fit
shares its weights across all its visits, and different fits also have
different starts. Count the six fits when judging consistency. A large
number of visit scores cannot substitute for fresh training runs.
The same number of updates also need not suit every network size. This
study tests capacity at the current data and update budget. It leaves
open what a wider network could learn from more generated episodes.

## What the costs include

| History / width | Window (ms) | Parameters | KiB | Motion MACs | Fit CPU s | Assessment CPU s | Choice µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 48 | 320 | 3,386 | 26.5 | 76,416 | 45.3 | 43.4 | 224.9 |
| 6 / 48 | 480 | 3,722 | 29.1 | 88,512 | 57.3 | 39.7 | 228.2 |
| 8 / 48 | 640 | 4,058 | 31.7 | 100,608 | 50.1 | 31.7 | 229.6 |
| 12 / 48 | 960 | 4,730 | 37.0 | 124,800 | 85.9 | 41.4 | 239.5 |
| 16 / 48 | 1280 | 5,402 | 42.2 | 148,992 | 106.4 | 50.5 | 245.1 |
| 8 / 24 | 640 | 1,610 | 12.6 | 38,208 | 58.1 | 36.7 | 190.1 |
| 8 / 72 | 640 | 7,658 | 59.8 | 187,200 | 75.8 | 55.1 | 273.1 |
| 8 / 96 | 640 | 12,410 | 97.0 | 297,984 | 85.2 | 42.1 | 314.8 |

The storage column counts 64-bit parameter values only. At history
`H` and width `W`, the total is `W² + (3H + 6)W + 24H + 122`
parameters. The temporary reward fit solves an `H × H` linear system
at each decision.

For a reproducible measure of part of the inference cost, consider two
motors and two sensors. The average menu has 20 candidates. The
[dynamics network](../../lab/continual/ports.py) processes the shared
history once, then 20 predicted histories for the next step. Its dense
matrix products require an average of `21 × (6HW + W²) + 80W`
multiply-accumulates (MACs) per decision. The final term covers two
sensor outputs per command at both steps. The count excludes pooling,
elementwise operations, activation functions and the entire reward fit.

CPU seconds are medians over six single-threaded runs per setting.
The fit includes data generation and optimization. The
assessment includes the physics simulations, all native visits and
the changed-goal checks, totaling 28,000 decisions per fit. On this
shared machine the reference alone took 40.2–77.0 CPU seconds to train
and 23.3–52.6 to assess. Small timing differences give weak evidence
about the cost of the network itself. Timings vary on reruns.

The **choice time** isolates `choose()` on one process after the
parallel runs finish. For each fit, the eight models replay the same
31-command prefix from their first two-sensor, two-motor training
episode. They keep that history fixed while considering the 250 menus
from the fit's first selection seed. After two warm-up calls per model,
the order rotates every ten decisions. Each timed block covers five
19-command and five 21-command menus. The table gives the median CPU
microseconds per decision across 150 block averages for each setting.
This includes the temporary reward fit and both predictions. It excludes
generating menus, updating the history and running the simulator.

## Reproduce

The [experiment](../../lab/continual/capacity.py) constructs a centered
motion model at the requested dimensions and uses the existing data
generator, loss, optimizer and assessment. The [tests](../../lab/tests/test_capacity.py)
check the history actually used during control, identical labels and
recent history across dimensions, and exact retraining at the reference
size.

From the project root, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest lab.tests.test_capacity
.venv/bin/python -m lab.continual.capacity --jobs 7 \
  --archives lab/.cache/r6/capacity \
  --output lab/.cache/r6/capacity/reproduced.json
```

The runner checks every baseline visit and goal score against the
[saved controller results](./data/control-selection.json). Add
`--verify-against lab/.cache/r6/latency-selection` when the original
`ends-4-{init}.npz` files are available. All six retrained baselines
matched the saved scores exactly and the saved weights byte for byte.
The original archives are used only for verification. Specifying
`--archives` writes per-fit results and weights with their dimensions
to the requested directory and enables the decision timing check.
Use `capacity.load(path)` and then `selection.configure(net, "p0.001")`
to restore a controller.

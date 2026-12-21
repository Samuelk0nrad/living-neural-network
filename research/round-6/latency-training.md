# Training with hidden motor delays

21 December 2026. **Exploratory development study.** The preceding timing
experiment exposed a loss when a motor command arrived late. This follow-up
asks whether training on delayed physics can recover that loss while
preserving control when the command arrives immediately.

**Training with some latency helped delayed control on all three fits.**
Splitting episodes evenly between 0 and 40 ms (`ends`) gained 0.18792
with delayed motors and 0.00824 on average with immediate motors over
the clean 80 ms control. The latter gain depended on one fit. A fixed
20 ms delay (`one`) performed almost as well when both test conditions
received equal weight. These data support testing both on fresh fits.
They leave open whether randomization adds anything beyond practicing
with a modest delay.

## Development results

The shares give percentages of training episodes delayed by 0, 20 and
40 ms respectively. Scores are mean rewards, with higher better. Both
change columns use the 80 ms clean model as the reference. The last
column averages the two test conditions equally as a descriptive
summary. The frequency of delayed commands in deployment is unknown.

| Recipe | Hold | Shares | Ordinary | Change | 40 ms delay | Change | Equal mean |
|---|---:|---|---:|---:|---:|---:|---:|
| clean | 100 ms | 100 / 0 / 0 | −0.00446 | −0.04071 | −0.20032 | +0.04602 | −0.10239 |
| clean | 80 ms | 100 / 0 / 0 | +0.03625 | — | −0.24634 | — | −0.10505 |
| light | 80 ms | 75 / 12.5 / 12.5 | +0.03844 | +0.00219 | −0.16645 | +0.07988 | −0.06401 |
| mixed | 80 ms | 50 / 25 / 25 | +0.03567 | −0.00057 | −0.11220 | +0.13414 | −0.03826 |
| ends | 80 ms | 50 / 0 / 50 | +0.04449 | +0.00824 | −0.05841 | +0.18792 | −0.00696 |
| heavy | 80 ms | 25 / 25 / 50 | +0.03641 | +0.00016 | −0.08595 | +0.16039 | −0.02477 |
| one | 80 ms | 0 / 100 / 0 | +0.05747 | +0.02122 | −0.07349 | +0.17285 | −0.00801 |
| two | 80 ms | 0 / 0 / 100 | −0.03956 | −0.07580 | −0.01506 | +0.23128 | −0.02731 |

Using only the matching 40 ms training delay gave the best delayed score
and the worst ordinary score. Both results held against the clean 80 ms
model in every fit. A model trained exclusively on the intermediate
20 ms delay scored best overall with ordinary motors.

Both `ends` and `one` use a mean training delay of 20 ms. The difference
between them, `ends` minus `one`, was −0.01298 under ordinary actuation
and +0.01508 with the 40 ms delay. Their equally weighted difference
was +0.00105 with fit differences of +0.02859, −0.03233 and +0.00688.
The gap is small relative to the variation between fits.

### Paired checks

Each win counts one higher visit mean among 84 paired trials. Fit counts
compare each of three training initializations after averaging its 28
trials. Trials sharing a fit cannot substitute for more independent fits.

| Recipe | Reference | Ordinary change | Wins | Fits ahead | Delayed change | Wins | Fits ahead |
|---|---|---:|---:|---:|---:|---:|---:|
| ends | clean 80 ms | +0.00824 | 50 | 1 | +0.18792 | 62 | 3 |
| ends | clean 100 ms | +0.04895 | 57 | 3 | +0.14190 | 62 | 3 |
| one | clean 80 ms | +0.02122 | 41 | 2 | +0.17285 | 61 | 3 |
| one | clean 100 ms | +0.06193 | 47 | 3 | +0.12682 | 63 | 3 |

### Where control changed

The following changes use clean 80 ms as the reference. Each body
contributes 12 trials per condition.

| Body | ends ordinary | one ordinary | ends delayed | one delayed |
|---|---:|---:|---:|---:|
| Polar arm | +0.10605 | +0.01968 | +0.53894 | +0.46795 |
| Reaching arm | −0.08007 | −0.02849 | +0.09142 | +0.12342 |
| Planar drone | +0.00910 | +0.00335 | −0.00828 | −0.01672 |
| Cartpole | −0.05274 | +0.08912 | +0.12865 | +0.15785 |
| Tracker | −0.04330 | −0.06886 | +0.26268 | +0.21036 |
| Quad | +0.01425 | +0.00716 | +0.02220 | +0.01794 |
| Rover | +0.10441 | +0.12661 | +0.27986 | +0.24915 |

Excluding the polar arm leaves a delayed gain of +0.12942 for `ends`
and +0.12366 for `one`. Both lost ordinary reward on the reaching arm
and tracker. The delayed planar drone lost reward with both recipes.
The absolute delayed scores remain low. The `ends` polar arm reached
+0.05222 with the delay versus +0.61648 without it.

Failures are totals in the order planar crashes, cart falls and quad
crashes. The ordinary `ends` controller incurred five extra cart falls
relative to clean 80 ms. The `one` recipe incurred one extra planar
crash with delayed motors.

| Recipe | Ordinary | Delayed |
|---|---:|---:|
| clean 100 ms | 150 / 138 / 124 | 155 / 144 / 122 |
| clean 80 ms | 155 / 122 / 125 | 151 / 151 / 126 |
| light | 149 / 122 / 123 | 150 / 147 / 124 |
| mixed | 149 / 124 / 119 | 151 / 134 / 126 |
| ends | 146 / 127 / 120 | 147 / 139 / 125 |
| heavy | 153 / 117 / 120 | 150 / 135 / 123 |
| one | 151 / 110 / 123 | 152 / 133 / 124 |
| two | 155 / 131 / 121 | 154 / 121 / 124 |

This study uses a fixed latency within each visit. It cannot establish
recovery from timing changes during a life, show that the network
estimates the hidden delay, or establish transfer to real motors.
The same development outcomes informed the shortlist, so further
comparison needs independent fits.

## What changed in training

Each synthetic episode draws a delay of zero, one or two physics ticks
(0, 20 or 40 ms). The delay stays fixed throughout the episode. The
previous request starts at zero. During each command the actuator keeps
receiving that previous request for the chosen delay, then receives
the new one. The ordinary actuator dynamics still apply. Each
alternative branch inherits the request pending at its
fork. The model records the command it sent and sees the resulting
observations and rewards. It never receives the delay, a clock, the
executed command or a body identifier.

The [trainer](../../lab/continual/latency_training.py) assigns exact
mixtures within each of 16 layout and physics-family combinations. A
separate random stream shuffles the delay groups in a common order
across mixtures, preserving the original starts, motor arrays and
goal-sampling draws. The same label transformation applies to each path
and its alternatives. A reached goal can move because its sampled
endpoint now comes from a different trajectory.

Each fit uses 4,096 generated worlds, 32 commands each, eight forks per
world, two branches of two commands at each fork and the original
contrast weight of 60. The first outcome of the commanded branch is
shared with the main path, so this costs 229,376 simulated command
intervals per fit. All fits use the same 4,058 parameters, 8,192
optimizer updates and full-slope calibration with penalty 0.001.

## Comparison

All six candidate recipes train and act at 80 ms. Two clean controls
train and act at 80 and 100 ms respectively. Each model starts planning
immediately with frozen weights, a fresh context and a two-decision
horizon. At 80 ms the controller receives 250 observations after its
actions and alternates 19 and 21 candidates per decision. At 100 ms
it receives 200 and scores 25 candidates per decision. Both score
5,000 candidates over 20 simulated seconds. Their physical history spans
and computation per second differ.

Each recipe uses three development fits (330–332), four visit seeds per fit
(43000–43011) and all seven development bodies. Every run repeats the
same start under ordinary actuation and under a hidden 40 ms delay via
[the timing wrapper](../../lab/continual/timing_check.py). We pair by
fit, body and visit seed. The two conditions each contain 84 visits per
recipe. These are three training replications. No evaluation trajectory
enters training. The 60 ms delay is reserved and never used here.

All 168 ordinary clean control visits matched the published
[80 ms](./data/interval-training.json) and [100 ms](./data/command-interval.json)
records exactly, including their failure counts. The full run used
24 fits, 1,344 visits and 6.72 million candidate sequences. It took
4 minutes 3 seconds on eight single-threaded workers sharing the host
with other experiments. Runtime depends on the concurrent load.

## Reproduce

From the repository root, using the project's NumPy environment, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m unittest lab.tests.test_latency_training
.venv/bin/python -W error -m lab.continual.latency_training --jobs 8 \
  --output research/round-6/data/latency-training.json
```

The [raw file](./data/latency-training.json) stores `trials` for ordinary
actuation and `delayed` for 40 ms, with a `mean` reward per visit.
The [tests](../../lab/tests/test_latency_training.py) independently
replay each training family one tick at a time, including the pending
commands on both forks. They also check that the clean controls reproduce
the original interval-training weights and updates on reduced fits.

# Replaying the 221 early pilots

These are exploratory measurements. The [search record](../search.md)
describes their role in deciding what to test. To reproduce them from the
repository root in the project environment, run

```sh
.venv/bin/python -W error research/round-6/pilots/rerun.py --jobs 5 --check
```

[The runner](rerun.py) sets OpenMP, MKL and OpenBLAS to one thread
before importing NumPy. It starts a fresh temporary directory, prints
its path and writes 44 numeric checkpoints there. It then scores 221
configurations and writes a new `pilots.json` in the same directory.
The directory remains available for inspection. No existing checkpoint,
trial cache or pilot script is required. Omit `--jobs` for one worker.

The optional `--check` reads [the archive](../data/pilots.json) only
after writing all generated scores. It checks body and visit coverage,
unique configuration keys, seven rewards and three failure counts per
row. A missing, extra or changed row exits with an error. The comparison
uses the recorded precision of eight decimals. It ignores presentation
order and descriptive metadata. NumPy 2.5.5 generated the original
measurements. Changes to numeric kernels can affect discrete choices.

On 21 December 2026 the full reproduction matched **221 of 221**
summaries, including all 1,547 rounded rewards and 663 failure totals.
We ran the training and scoring functions in two successive five-worker
pools sharing one new temporary directory. Training took 9 minutes 39
seconds and scoring took 8 minutes 19 seconds on the shared machine.

For quick checks of the configuration grid, checkpoint handling,
aggregation and forecast arithmetic, run

```sh
.venv/bin/python -W error -m unittest lab.tests.test_training_pilots
```

## What is replayed

| Study | Fits | Rows | Settings |
|---|---|---:|---|
| Combined | 330 | 57 | 19 training recipes crossed with three correction rules |
| Trust, fixed | 330–332 | 84 | Seven sources and four fixed correction rules |
| Trust, learned | 330 | 48 | Three sources, four feature sets and four objectives |
| Reinforce | 330 | 12 | Three sources and four feature sets optimized on simulated returns |
| Response | 340–341 | 20 | Two sources and five ways to scale a temporary correction |

The two trust groups share a label in the archive. Some studies reuse
the same freshly trained network. In particular, `view` and `projection`
both refer to the projected reached-goal model with wider sensor layouts.
The original training procedures live under
[lab.continual](../../../lab/continual/). The four combined cases without
a matching preset use its dataset generators, losses and training loop
directly. The doubled-data variants use 8,192 episodes and 16,384 updates.
Other variants use 4,096 episodes and 8,192 updates. The enlarged
networks have hidden width 96. The remaining networks have width 48.

[The pilot controls](pilot_controls.py) preserve the experimental
readout calculations outside the deployed model. The supervised trust
coefficients train on 512 synthetic episodes per layout, seeded with
the fit number plus 9,000,000. They scale a temporary reward correction
using the slope, correlation, variance or error of recent predictions.
The objectives measure the error of the predicted command advantage,
whether the correct command wins, the same outcome weighted by the
advantage magnitude, or which of the two readouts is more accurate.
Each coefficient fit uses 160 Adam steps at learning rate 0.1.

The reinforcement search uses 16 generations of 12 candidates, keeping
four at a time. Each generation shares 12 synthetic starts and 48
decisions across candidates. After eight random actions, the planner
considers six pairs of opposite commands and a zero command. The code
retains the original unused noise draw so subsequent commands come from
the same random stream. The response trials test two extrapolation
limits, two ways to measure agreement with the observed rewards, and
a ridge penalty of 0.02.

Each summary uses seven bodies and four visits per body. Development
starts use seeds 43000–43011, and the two partial selection fits use
44000–44007. The original controller explores for eight decisions
and then overrides 15% of decisions in expectation. Each visit uses
200 decisions with a two-step planner. Means average the four
whole-visit rewards for each body. Failures sum planar drone crashes,
cart falls and quad crashes separately across those four visits.
The archive contains 6,188 visits in aggregate. It stores neither
individual trajectories nor the auxiliary changed-goal checks run
during early selection. The replay covers the published summaries.

# Does training on the model’s own motor histories help?

**Yes, on three development fits.** We let the controller drive generated
worlds and then tested a fresh random command against zero at states it had
actually visited. Three rounds of this training raised mean reward from
−0.00446 to +0.04667. The gain over equal amounts of extra random training
was smaller, between +0.01690 and +0.03229 depending on the control.

The largest advantage came from balancing the cart. The controller still
crashed frequently on both drones. The [full trial records](./data/closed-loop-training.json)
cover a search on development seeds with multiple attempts on the same
starts. It does not change the
[locked benchmark](results.md) or establish that a new policy is ready to
replace the current one.

## The comparison that separates histories from training time

The [reference](choice.md) uses the 4,058-weight shared predictor trained on
generated worlds. In the **random** continuation, new independent motor
commands generate the history. At a sampled decision we compare holding
that command for two steps with sending zero twice.

For a stricter control, we changed the query on both sides. **Matched**
retains the independent random history but tests a fresh uniform command
against zero. **Probe** tests exactly those same two commands from the
history the model created by driving. The two methods share the same initial
physics, wiring, goals, training queries, optimizer settings, batch order
and number of updates. The states they reach can be different.

These are paired differences for `probe-round3`, three successive rounds
of collecting data and updating the model. The `fixed` control collects
new trajectories with the starting model in all three rounds. The three
numbered columns are mean differences for each training seed.

| Comparison | Gain | 330 | 331 | 332 | Visits won |
|---|---:|---:|---:|---:|---:|
| `reference` | +0.05113 | +0.03169 | +0.03544 | +0.08625 | 49/84 |
| `random-round3` | +0.01690 | +0.00914 | +0.02359 | +0.01797 | 44/84 |
| `matched-round3` | +0.03229 | +0.02684 | +0.03146 | +0.03856 | 49/84 |
| `fixed-round3` | +0.03338 | −0.00897 | +0.05410 | +0.05500 | 48/84 |

All seven body means rose relative to the starting model. Compared with
the matched random-history control, two declined. Removing the cart from
this descriptive comparison leaves a gain of +0.01193 across the other
six. The corresponding gain over the ordinary random continuation without
the cart is +0.00559.

| Body | Start | Random | Matched | Probe | Gain vs start | Gain vs matched | Wins vs matched |
|---|---:|---:|---:|---:|---:|---:|---:|
| Telescoping arm | +0.46103 | +0.57243 | +0.49706 | +0.56680 | +0.10576 | +0.06974 | 8/12 |
| Reaching arm | +0.01398 | −0.02504 | +0.03438 | +0.02037 | +0.00639 | −0.01401 | 5/12 |
| Planar drone | −0.85324 | −0.85963 | −0.85912 | −0.85184 | +0.00140 | +0.00728 | 8/12 |
| Cart and pole | −0.18469 | −0.12603 | −0.19572 | −0.04130 | +0.14339 | +0.15442 | 9/12 |
| Tracker | +0.62785 | +0.66630 | +0.64620 | +0.64130 | +0.01345 | −0.00490 | 5/12 |
| Quadcopter | −0.53169 | −0.50937 | −0.52353 | −0.52121 | +0.01048 | +0.00232 | 7/12 |
| Rover | +0.43554 | +0.48973 | +0.50140 | +0.51255 | +0.07701 | +0.01115 | 7/12 |

Relative to the starting model, the three-round probe had one fewer planar
drone crash, 17 fewer cart falls and the same number of quadcopter crashes.
Relative to the matched control it had five fewer planar crashes and 20
fewer cart falls but two more quadcopter crashes. The reaching arm trailed
the matched control on all three fit means. Small positive averages on the
other bodies can hide reversals between fits.

## What changes during pretraining?

A controller influences the observations on which its next actions depend.
[Ross, Gordon and Bagnell](https://proceedings.mlr.press/v15/ross11a.html)
study this distribution shift in imitation learning. Here a synthetic
simulator gives outcomes for multiple actions from the same visited state.
There is no expert action to copy. The short branches also draw inspiration
from [Janner and colleagues](https://arxiv.org/abs/1906.08253), although in
our experiment the simulator supplies the labels directly. The predictor
does not certify its own forecasts.

1. Make 1,024 new 32-decision episodes, 64 per combination of four
   [synthetic world families](../round-5/worlds.md) and four sensor/motor
   layouts, (1,1), (2,2), (4,3) and (6,2). First run the original random
   command sequence. Assign the [usual goals](diverse-training.md#goals),
   using a reached endpoint in half the episodes and the original mix of
   visible and hidden goals elsewhere.
2. Restart those exact worlds. The goal is already fixed before the
   controller takes its first step. It sees anonymous readings and reward.
   Each decision compares zero and 12 pairs of opposite random commands
   over two predicted steps. Execute just the first command and observe
   the simulator. No random command overrides the choice.
3. Before decisions 4, 8, …, 32, fork the generator into private copies.
   Measure two successive applications of the chosen command, of zero
   and of a fresh uniform command. Only the chosen command advances the
   main trajectory. Only observations from that trajectory enter the
   next decision.
4. Choose one pair of branches per state. Train the original
   [two-step prediction and reward difference loss](rank-training.md),
   with contrast weight 60 and training penalty 0.01. Update all weights
   with fresh Adam state, batch size 32, rate 0.0005 and two passes unless
   specified below. Each pass sees 8,192 paired examples. An ordinary
   round adds 512 updates to the original 8,192.
5. Freeze the resulting model and optionally repeat on newly generated
   worlds. History collection and evaluation use the same
   [full-slope calibration](context-learning.md) with penalty 0.001.
   For assessment, always plan immediately, use the normal 25 proposals
   per decision and start each visit with empty context.

The actor changed the training distribution substantially. Just before the
first round’s branch points, the mean of the most recently observed reward
was +0.57476 for the model and +0.00110 for the random history. Mean
absolute change between the last two commands fell from 0.66675 to 0.58602
per motor. These are measurements on generated trajectories. They don't
measure performance on the seven evaluation bodies.

## All development attempts

We used [development fits](protocol.md#development) 330–332, each with
four simulator seeds per body from 43000–43011. Each visit covered 200
decisions with crash downtime included. A row averages all 84 visits,
giving all seven bodies equal weight. Wins compare the paired visit mean
against the starting model. Positive fits compare the corresponding means
over all 28 visits in each fit. Failure columns list planar crashes, cart
falls and quadcopter crashes. We never collected training histories or
labels from these evaluation bodies.

### One round

We first compared `random`, `probe`, `chosen` and `contest`. The latter two
compare the selected command with zero and with a fresh uniform command,
respectively. Probe led this group. We then tested equal mixtures of probe
and random (`mixed`), probe and chosen (`dual`), and probe and contest
(`challenge`). Each mixture replaces half the rows per layout, preserving
the number of updates. The `slow-` runs use rate 0.00015 and `long-` runs
make eight passes for 2,048 updates.

We added the matched control to isolate which history the model used.
The `hard` run takes the pair with the largest absolute error in the
predicted difference of mean rewards. The `mix-hard` run replaces half
the probe examples with those hard pairs.

| Method | Mean reward | Gain vs start | Visits won | Positive fits | Failures |
|---|---:|---:|---:|---:|---:|
| `reference` | −0.00446 | — | — | — | 150 / 138 / 124 |
| `random` | +0.01368 | +0.01814 | 43/84 | 1/3 | 155 / 144 / 122 |
| `matched` | +0.01983 | +0.02429 | 41/84 | 3/3 | 149 / 136 / 118 |
| `probe` | +0.04247 | +0.04693 | 56/84 | 2/3 | 148 / 129 / 117 |
| `chosen` | +0.01619 | +0.02065 | 51/84 | 1/3 | 146 / 137 / 119 |
| `contest` | +0.01420 | +0.01865 | 47/84 | 1/3 | 149 / 135 / 120 |
| `mixed` | +0.03560 | +0.04006 | 55/84 | 2/3 | 156 / 131 / 120 |
| `dual` | −0.01047 | −0.00601 | 49/84 | 2/3 | 157 / 136 / 118 |
| `challenge` | −0.00628 | −0.00182 | 43/84 | 2/3 | 149 / 132 / 123 |
| `hard` | +0.00889 | +0.01335 | 45/84 | 2/3 | 152 / 130 / 119 |
| `mix-hard` | +0.01889 | +0.02335 | 47/84 | 3/3 | 152 / 133 / 119 |
| `slow-random` | −0.00040 | +0.00405 | 42/84 | 1/3 | 154 / 141 / 120 |
| `slow-probe` | +0.02765 | +0.03211 | 52/84 | 3/3 | 153 / 136 / 122 |
| `long-random` | −0.04884 | −0.04438 | 40/84 | 1/3 | 155 / 141 / 124 |
| `long-probe` | +0.03625 | +0.04071 | 55/84 | 3/3 | 148 / 130 / 123 |

### Collect again after each update round

Each round adds a new set of 1,024 worlds and resets Adam. The probe
collector uses the latest weights from that continuation. In the
`fixed` control the actor always uses the initial weights while the
student keeps learning. Both begin with exactly the same first round.
The random and matched controls continue training on the corresponding
fresh random trajectories.

| Method | Mean reward | Gain vs start | Visits won | Positive fits | Failures |
|---|---:|---:|---:|---:|---:|
| `random-round2` | +0.01720 | +0.02166 | 49/84 | 2/3 | 153 / 137 / 123 |
| `matched-round2` | +0.00482 | +0.00928 | 57/84 | 2/3 | 152 / 132 / 119 |
| `fixed-round2` | +0.01880 | +0.02326 | 49/84 | 3/3 | 152 / 130 / 125 |
| `probe-round2` | +0.03923 | +0.04369 | 53/84 | 3/3 | 151 / 131 / 125 |
| `random-round3` | +0.02977 | +0.03423 | 47/84 | 3/3 | 151 / 132 / 121 |
| `matched-round3` | +0.01438 | +0.01884 | 43/84 | 3/3 | 154 / 141 / 122 |
| `fixed-round3` | +0.01329 | +0.01775 | 45/84 | 2/3 | 151 / 136 / 122 |
| `probe-round3` | +0.04667 | +0.05113 | 49/84 | 3/3 | 149 / 121 / 124 |
| `random-round4` | +0.01673 | +0.02119 | 49/84 | 3/3 | 151 / 141 / 125 |
| `matched-round4` | −0.00210 | +0.00236 | 45/84 | 2/3 | 151 / 136 / 121 |
| `fixed-round4` | +0.01919 | +0.02364 | 48/84 | 2/3 | 152 / 137 / 127 |
| `probe-round4` | +0.03307 | +0.03753 | 50/84 | 3/3 | 147 / 128 / 116 |

We chose round three of probe for further investigation after comparing
its four checkpoints. The fourth round lowered average reward even as
it reduced crashes. Refreshing the collector improved round three by
0.03338 over keeping it fixed, with a gain in two of the three fit means.
The fixed collector still gained 0.01775 over the starting model.

### Pool all four rounds

We also restarted at the original checkpoint, combined the four data
collections, shuffled them together and trained for 2,048 updates with
one optimizer. The mixed pool takes half its rows from probe and half
from matched. This changes presentation order and optimizer resets
together. It cannot tell us which change mattered.

| Method | Mean reward | Gain vs start | Visits won | Positive fits | Failures |
|---|---:|---:|---:|---:|---:|
| `pool-probe` | −0.03014 | −0.02568 | 48/84 | 2/3 | 154 / 137 / 123 |
| `pool-random` | +0.01277 | +0.01723 | 45/84 | 2/3 | 155 / 139 / 125 |
| `pool-matched` | +0.02649 | +0.03094 | 48/84 | 2/3 | 151 / 137 / 119 |
| `pool-mixed` | +0.04028 | +0.04474 | 52/84 | 3/3 | 150 / 135 / 125 |

The pooled probe result is a warning about instability. It improved two
fit means but lost 0.18362 on fit 330, including a loss of about 0.68 on
the rover. Additional data alone did not guarantee improvement.

## Cost and reproducibility

An ordinary probe round runs 32,768 decisions through the model, with
1,638,400 network endpoint predictions. The shared collection code takes
56 simulator transitions per episode on the random path including forks,
and 80 on its model-driven counterpart. That is 139,264 simulator
transitions per round, five physics ticks each. Three rounds add 417,792
transitions and 1,536 optimizer updates. The random controls match the
number of training examples and updates at each round. They need fewer
simulator calls because they can skip the model-driven visit. Timings on
this shared machine varied with load.

Retraining fit 330 from scratch on one CPU worker took 43.46 seconds for
the starting model and another 67.47 seconds for the three rounds. Both
sets of weights matched their archived copies exactly. Replaying all
32,768 choices of the first collection with the ordinary scalar controller
agreed on every command. The [tests](../../lab/tests/test_closed_loop_training.py)
also compare forecasts with partial histories, reconstruct every fork
on small generated batches and check the random control against the
original training generator.

The complete rerun from saved starting models took 6 minutes 44 seconds
with three workers. It includes 31 conditions on each of three fits, or
2,604 evaluation visits. The 84 fit and condition combinations already
tested before adding the fixed collector reproduced every recorded visit.
The 81 fine-tuned checkpoints from those earlier runs matched byte for byte.

Run the [complete development screen](../../lab/continual/closed_loop_training.py)
from the repository root. Supply the numeric `2-zero-1.0-{init}.npz`
files from the [two-step reference](delayed-effect.md) or omit
`--archives lab/.cache/r6/delayed` to recreate them. The optional
`--weights` directory receives every checkpoint. The JSON file records all
visits, fit identities, additional update counts and collection diagnostics.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m unittest lab.tests.test_closed_loop_training
uv run --locked -m lab.continual.closed_loop_training --jobs 3 \
  --archives lab/.cache/r6/delayed \
  --weights lab/.cache/r6/closed-loop/reproduced \
  --output lab/.cache/r6/closed-loop/results.json
```

For just the three-round probe model, call
`closed_loop_training.fit(330, rounds=3)`. The returned number counts
additional updates. Configure the returned model using
`selection.configure(model, "p0.001")` for inference.

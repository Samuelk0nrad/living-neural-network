# Reproduce Round 5

All commands run from the repository root. The simulator studies and all
saved figures run without external data, model services, GPUs, the private
exam, saved lives or a running server. The [motor forecast](drives.md) and
[signal units test](signal-scale.md) use public archives. Only rerunning
these two experiments needs a download. The published
run used Python 3.13.13 and NumPy 2.5.5 on a Linux x86-64 CPU. The repository
lockfile records the Python packages.

## Start with the saved experiments

```sh
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked -m lab.continual.report --check
uv run --locked -m lab.continual.demo
uv run --locked -m lab.continual.demo --recurrent
uv run --locked -m lab.continual.demo --joint
uv run --locked -m lab.continual.demo --joint --body arm
uv run --locked -m lab.continual.demo --centered
uv run --locked -m lab.continual.demo --joint --timeline --output lab/.cache/joint-life.json
uv run --locked -m lab.continual.demo --joint --weights research/round-5/wire-mixed-230.npz --seed 30000
uv run --locked -m lab.continual.rover_replay --output lab/.cache/rover-life.json
```

The first check recomputes [the first studies](results.md), the
[additional comparisons](comparisons.md) and the compact
[dashboard data](../../lab/watch/static/study.json) in memory from the
[raw files](./data). It fails on stale output. Omitting `--check`
regenerates those three published files. The demos replay two arm choices,
one tracker choice, six-visit lifetimes and both rover controllers. The
rover example includes 1,000 physical ticks per visit plus the starting
pose, with online updates both enabled and disabled.
Use `--body tracker --seed 6001` for another choice or `--output` to save
a replay. The recurrent demo uses a two-signal model and a fixed goal.
The joint demo uses a learned state on every wire. Without a body it
replays the six visits across arm, drone and tracker. With a body it
gives all 25 proposals, the real outcome and the memory before and after
the choice.

[Living Lab](http://127.0.0.1:8770/dashboard.html) reads the saved study
and research notes. If the lab already runs, open that address directly.
Otherwise run `uv run --locked -m lab.watch --dashboard`. Use
`--no-browser` to serve without opening a tab, or `--port 8771` if needed.
The dashboard does not start training, change a live brain or poll a flight.
Open [Live 3D](http://127.0.0.1:8770/live.html) on the same server
or start it directly with `uv run --locked -m lab.watch --live-3d`.
The [viewer](live.md) runs each model in a new private simulation.
The benchmark remains at `/results.html` and the classic viewer at `/`.

## Navigating the dashboard

The [main page](http://127.0.0.1:8770/dashboard.html) opens the arm
comparison for the 4,058-weight model in the [sensor test](center-check.md).
Select a body to see its 48 comparisons with zero input, then **Compare
approaches** to see all six training runs. **Generated** shows the earlier
4,010-weight model on the 12 development trials per mechanism. Each body
has its own reward. Compare methods within one study and body.

- [How it works](http://127.0.0.1:8770/dashboard.html#model?memory=fixed) follows one
  decision. Select a dot or its rank. The two models see the same arm
  and proposal list. The diamond is the command each actually sent.
  **Learned memory** shows 80 recorded values before and after its choice.
  **Signal weights** opens the first tracker decision. **One lifetime**
  follows 1,200 issued commands. **Rover replay** lets you scrub, play,
  change the visit and compare learning with frozen weights.
- [Learning and memory](http://127.0.0.1:8770/dashboard.html#memory)
  opens the reserved family. **Fresh trials** repeats the original
  route. **First tests** compares 30 candidates. **New bodies** asks
  if previous experience beats a fresh start. **Flexible wires** compares
  fixed history with a learned state at a similar model size.
- [Body control](http://127.0.0.1:8770/dashboard.html#control)
  compares approaches on each body. **Goal changes** and **Extra
  readings** test adaptation when the hidden reward optimum moves.
  **New family** reports the independent tether check.
- [Pretraining](http://127.0.0.1:8770/dashboard.html#scale) varies one
  factor at a time. Use **Measure** to separate control from prediction.
- [Model tests](http://127.0.0.1:8770/dashboard.html#experiments)
  groups the follow-up studies by question. Pick a question and a measure,
  then select a bar for the change from the named reference. Expand the
  scores to check all training seeds. Positive gain means improvement,
  including when error or crashes decrease.
- [Notebook](http://127.0.0.1:8770/dashboard.html#notes) contains the
  design, decisions, failures and measured tables. **Jump to a section**
  appears on long notes. The page address tracks selections. Browser
  back and forward restore them. The menu closes with Escape.

To package the whole study into a single local file, run
`uv run --locked -m lab.continual.offline`. Open the printed HTML path
directly. The default destination is `lab/.cache/living-lab.html`. Use
`--output` to choose another file. This contains the seven dashboard pages
and all current notes, with inline modules, styles, illustrations and
measurements. The live viewer, older benchmarks, original source and
raw files are external links. The export validates the published tables
first. Run it again after changing the study.

## Retrain and compare

```sh
uv run --locked -m lab.continual.reproduce --only demos
uv run --locked -m lab.continual.reproduce --jobs 6 --only gated switch-returns
uv run --locked -m lab.continual.reproduce --jobs 6 --only motor-switch candidates center-path
uv run --locked -m lab.continual.reproduce --jobs 6
```

The last command retrains all 45 simulation studies and checks all
twelve numeric archives. Rerun the two hardware prediction studies
with the [motor recordings](drives.md#reproduce-from-the-original-files)
and [tank measurements](signal-scale.md#original-sources-and-reproduction).
The default run checks all published tables without requesting the data.
Retraining is a substantial CPU job. Use fewer workers on a small
machine. The [runner](../../lab/continual/reproduce.py) sets each worker
to one math-library thread. The number of workers only changes which
jobs run together. Outputs keep the same seed order. Each invocation
creates its own directory under `lab/.cache/round-5-*` and prints the path.
It never rewrites measurements or model files in the study.

A comparison uses exact bytes for the JSON and weight archives, and exact
values for the visits in each recurrent lifetime. The checks are deliberately strict.
A different NumPy version changes the recorded metadata. Different CPU
instructions or numerical libraries can also change rounding, chosen
actions and the later trajectory. Keep the new directory to diagnose a
difference. Passing this check establishes reproducibility in that setup.
It does not add more independent training seeds.

### Files and study names

Each table row lists the names accepted by `--only`. Each name except
`demos` is also the stem of a raw JSON file. The
[experiment runner](../../lab/continual/run.py) writes trials by job index,
never completion order. Trials record summary statistics, not every tick.
The raw files store NumPy version, the settings specific to that study and
a list of runs. Each run has an initialization index and its own trials or
lifetimes. Pair by initialization, instance seed, route, body, task and
layout where applicable. Visits within a lifetime are dependent.

| Requested studies | Training seeds | Evaluation seeds and purpose |
|---|---|---|
| `rules`, `rates`, `retention`, `recurrent`, `gated`, `extra`, `switch-returns` | 0–2 | 3000–3011, 30 learning configurations |
| `progression`, `switch-arrivals` | 10–15 | 7000–7047, six new arms per life |
| `generalize`, `objective`, `condition` | 0–2 | 6000–6011, nine body interfaces and reward tests |
| `scale` | 0–2 | 5000–5011, matched data, compute and physics controls |
| `confirm-memory` | 20–25 | 8000–8047 and 8100–8147, original and tether routes |
| `confirm-control` | 20–25 | 9000–9047 and 9100–9147, native bodies and reversals |
| `confirm-scale` | 20–25 | 9200–9247, target supplied on tether |
| `mixed` | 30–35 | 10000–10023 and 10100–10123, lab and generated routes |
| `channels` | 30–35 | 10200–10223, readings crossed with motor count |
| `relevance` | 40–45 | 11000–11023, learned weighting on four families |
| `alignment` | 50–55 | 12000–12023, same model with three gain assignments |
| `units` | 60–65 | 13000–13023 and 13100–13123, varied units and native control |
| `joint` | 70–75 | 14000–14023 and 14100–14123, memory and switches crossed on flexible wires |
| `memory-probe` | 80–85 | 15000–15023 and 15100–15123, changes during training and state at returns |
| `wire-probe` | 90–95 | 16000–16023 and 16100–16123, motion or reward evidence |
| `branches` | 100–105 | 17000–17023, learned alternatives, simulation, matched replay |
| `meta-fit` | 110–115 | 18000–18023 and 18100–18123, pretraining to adapt after a step |
| `multistep` | 120–125 | 19000–19023, forecasting several actions |
| `action-effect` | 130–135 | 20000–20023, opposite action pairs |
| `cadence` | 140–145 | 21000–21023 and 21100–21123, timing of switches |
| `balanced` | 150–155 | 22000–22023 and 22100–22123, relative sensor scores |
| `mixed-horizon` | 160–165 | 23000–23023, equal versus gradual mixing |
| `fresh` | 170–175 | 24000–24047, four prior hypotheses on a new rover |
| `stream` | 180–185 | 25000–25023 and 25100–25123, recurrent state between batches |
| `wire-path` | 190–195 | 26000–26023 and 26100–26123, full recurrent forecasts |
| `center-check` | 200–205 | 27000–27047 and 27100–27147, repeat and reassigned rewards |
| `delay-check` | 210–215 | 28000–28047, matched poses and swapped histories |
| `delay-path` | 220–225 | 29000–29047, timing cues after cumulative training |
| `wire-confirm` | 230–235 | 30000–30047 and 30100–30147, joint model repeat |
| `ring` | 240–245 | 31000–31023, a new objective on familiar physics |
| `assignment` | 250–255 | 32000–32047, changing only which wire receives each weight. Seed 200 also replays 27100–27107 separately |
| `episode-replay` | 260–265 | 33000–33023 and 33100–33123, selecting past experience |
| `reward-space` | 270–275 | 34000–34023 for control and 35000–35023 for reward prediction |
| `drives` | 280–285 | Same five recorded motor inputs and speed outputs across all fits |
| `signal-scale` | 290–295 | Reused motor recordings and a new physical pump and tank system |
| `motor-switch` | 300–305 | 40000–40023, hidden motor reversal with steady and switched training |
| `candidates` | 310–315 | 41000–41023, all proposals from matched simulator states |
| `center-path` | 320–325 | 42000–42023, one-step and two-step training compared on a new telescoping arm and six familiar bodies |
| `demos` | 0, 70, 170, 200 | 6000 arm, 3000 two-signal lifetime, 14000 flexible lifetime, 24000 rover, 27100 tracker |

The [protocol](protocol.md), [confirmation](confirmation.md) and
[follow-ups](integration.md) specify budget, evaluation order, offsets,
controls and interpretation. The physical seeds include extra offsets
for individual bodies. The numbers above identify the pairing unit.
Every confirmation condition has six training initializations and eight
lives each. Counts of winning lives do not remove shared training effects.
The [aggregation code](../../lab/continual/results.py) uses unrounded
differences. The dashboard JSON retains eight decimal places.

For a quick pipeline check with smaller budgets, run a separate study.
This is outside the published comparison.

```sh
uv run --locked -m lab.continual.memory --screen gated --episodes 64 --seeds 1 --lives 1 --output lab/.cache/round-5-small.json
```

### Saved models

The twelve numeric archives hold pretrained parameters and a format identifier.
They contain no optimizer, replay buffer, body state or personal session.
[Loading](../../lab/continual/demo.py) checks names, shapes, types and
finite values with pickle disabled. Select the corresponding architecture.
The two fixed histories use `motion-0` for the first arm example and
`fixed-switch-170` for the rover. The three flexible recurrent archives
use `wire-gru-70` for the first study, `wire-switch-170` for the rover
and `wire-mixed-230` for a mixture of short and longer forecasts.
`switch-gru-0` belongs to the two-wire experiment. `centered-motion-200`
belongs to the tracker example. The [motor reversal test](motor-switch.md)
pairs `centered-motion-300` with `motor-switch-300`. The [two-step test](center-path.md)
pairs `center-teacher-320` with `center-path-320`. All of these archives
keep the first initialization.

`demos` checks six archives and their decisions or lifetimes.
`wire-confirm` checks `wire-mixed-230`. The two paired studies recreate
and verify their four files with `--only motor-switch center-path`.
`--only candidates` recreates `centered-motion-310` for the first
[command ranking trial](candidates.md) and checks the measurements.
To save another copy of an earlier model, use
the demo or rover replay command with `--train-to`, or the wire path
runner with `--confirm --archive`. Use a fresh path for each new run.

```text
SHA-256
ba1b93573f08ba808e12b62b7f092c99364c6b2a3f53fd52eb5686fc4ddffc77  center-path-320.npz
e233685b6c8aeceb7bfb00ef1f31304fcb6b36887ebbf989dc295cb558518b25  center-teacher-320.npz
355069c216fcf4293c155f3b700eb4e519425ea0e1545d57999a32122c2a2c0a  centered-motion-200.npz
625b399ee3df71c24a02100049e840ef865d77f959be8d510cc46e6057b51395  centered-motion-300.npz
4b7ee47c3bf964037d830556d20fc561120c0432a8b404042d3ac9adb146dc4c  centered-motion-310.npz
b3c3ed2fac526c3494286e7e0e88dc52e433b8b12851cb807023be055028bddd  fixed-switch-170.npz
a20c4a6c3aa08e0b0d3ab0cdd67002721b540cee9f81fda4cfb3c1ce633b2630  motion-0.npz
0f4cfd738dc3097652c6f0ef541c002617b6df583f5525b0e9483ca47927f732  motor-switch-300.npz
c76ca8de7ed3ee87e647107db1c17041431592ee338a781ca8163e211e2d61d6  switch-gru-0.npz
b0f2cb9594331e233142df6eeb4bf08781a42e2be679bf72290aa4e2ca9fbda4  wire-gru-70.npz
2fd9af299d930d9ec7b5a3ea217d8cf835a13a30336c45f08bfc7c7aa345684d  wire-mixed-230.npz
bac0678dbf2645462022c5f6d4f73570300d9fed9fa74df10f425eb5493c520e  wire-switch-170.npz
```

### Test code, data and navigation

The lab tests cover gradients, causality, permutation symmetry, paired
controls, lifetime isolation, saved models and report generation. The
[live simulation tests](../../lab/tests/test_live_experiment.py) check
the actual model outputs against saved experiments, including motor
reversal and independent alternatives. [Playback tests](../../lab/tests/test_live_viewer.mjs)
check pacing, pausing and visits across bodies. The
JavaScript checks use Node's built-in test runner. The last two commands
also check the archived controller work.

```sh
uv run --locked python -W error -m unittest discover -s lab/tests
node --test lab/tests/*.mjs
PYTHONPATH=. uv run --locked python -W error research/branches/1.1.1-experiments/check.py
PYTHONPATH=. uv run --locked python -W error research/branches/1.2.1-experiments/test_eyes.py
```

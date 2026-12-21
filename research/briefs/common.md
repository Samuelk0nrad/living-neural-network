# What every builder needs to know

## Current direction · 21 December 2026

Read [the tree](../TREE.md), the [round 5 decisions](../round-5/README.md)
and [follow-up findings](../round-5/findings.md) first.
The original controller builds are paused at
[`pre-general-pretraining`](https://github.com/Samuelk0nrad/living-neural-network/tree/pre-general-pretraining).
Leave those measurements and the private exam separate from transfer work.

- Prefer improving how the shared model learns. When a body exposes a
  weakness, test whether better training or a general change helps other
  bodies too. Avoid adding a separate rule or component per failure.
- The three priorities are continual learning, a general world model
  and generating experience for pretraining. Separate the findings on
  the two-signal recurrent model, the shared interface and the joint
  learner. The joint model is a comparison within these priorities.
  Keep at most three research directions active.
- Compare learning from scratch with frozen and continually learning
  copies of the same pretrained model. Keep whole test families out of
  pretraining and tuning. Measure prediction, control and retention
  separately. Record the seeds, data budget, failures and limitations.
- Keep transfer results out of the scratch benchmark. That benchmark
  still requires a fresh core per life. In the transfer studies, pretrained
  weights are an explicit experimental condition. The tether, rover,
  telescoping arm, ring objective and public motor and tank recordings
  have already been evaluated. Choose fresh evidence for a new
  confirmation. The physical datasets test forecasting only.
- Use [Live 3D](../round-5/live.md) to understand a decision on a saved
  model. Keep the aggregate measurement as the basis for a conclusion.
  The viewer's branch outcomes stay outside learning and selection.

## Archived controller brief

The remainder records the original instructions for the controller
experiments. It applies when reproducing those experiments. It does
not schedule new runs.

You are one of up to three builders working at the same time in the same checkout
(`/home/samuel/dev/app/living-neural-network`). Each of you builds one branch of a
research tree. This file holds what is common; your brief holds what is yours.

(Builders started before noon on 19 December were given an earlier version of this
file, `level2-common.md`. This one replaces it for everybody who starts later.)

Your work will take hours, and your memory of this conversation will be summarised
along the way. This file and your brief stay where they are: read both again whenever
that has happened.

## The project

A hobby project: a "living" brain for a future robot. It runs all the time, learns all
the time, takes whatever sensors and motors are plugged in, and is not built for one
task. For now everything is simulation, in NumPy, and speed is not a goal.

It grows as a tree. Three root brains were built and measured (level 1). Four different
AI models then studied them and proposed improvements (round 2), and the best of those
were selected as child branches. At most three branches are followed at a time;
`research/TREE.md` shows which are running, which are parked and which ideas wait.
Files of branches that are not yours (running, parked or finished) are not yours to
change.

## Read first

1. `lab/README.md`: the bench, what a brain is, the five rules, the lives, the scores,
   the exam rule.
2. `research/TREE.md`: the tree so far, what every branch taught, and the ideas that
   were not chosen.
3. The notes of the branch you build on (`research/branches/`), completely: what it
   is, what was tried, where it fails and why.
4. `research/round-2/evaluation.md`: the round-2 ideas sorted into families, with the
   risks. Then the sections of the four idea reports that your brief names
   (`research/round-2/ideas-*.md`). The reports contain measured diagnoses; the test
   scripts behind them are in `research/round-2/experiments/`.
5. The code you build on, and `lab/layers.py` if you build a layer.

The idea reports disagree with each other in places and contain guesses, and so does
your brief where it says so. Treat them as leads, not as instructions: measure before
you believe, and say so when a claim does not hold.

## Files

- Create and edit only the files your brief names. Result files go to
  `research/results/` with your brain's name as prefix; your notes go to
  `research/branches/`.
- The measuring scripts behind the numbers in your notes go to
  `research/branches/<your branch id>-experiments/`, runnable from the repository root
  and without paths into a scratch folder, with a short `README.md` that says what
  each one measures. Throwaway scripts and logs stay in your own scratchpad. (A
  scratchpad can be wiped by a reboot: do not keep the only copy of anything that
  matters there.)
- Never edit: `lab/worlds/`, `lab/life.py`, `lab/suite.py`, `lab/bench.py`,
  `lab/api.py`, `lab/plugs.py`, `lab/layers.py`, `lab/brains/__init__.py`, the brain
  files of other branches, the reference brains (`noise.py`, `tumble.py`),
  `network.py` and everything else outside `lab/` and `research/`,
  `research/tree.json`, `research/TREE.md`, `research/briefs/`, `research/tools/`. If you think one of
  them has a bug or a missing hook, say so in your final message; do not change it.
- The working tree is shared. Only the lead commits and pushes. Keep other
  builders' changes intact.

## The exam rule

Do not run, read or tune on the exam: not `lab/worlds/exam.py`, not the tracker's
`rough` option, not the lives `exam_*`. `--lives all` leaves them out. Only the
project lead runs them. The result files of measured brains contain the lead's exam
numbers; do not use those either.

Use the lead's public baseline copies under `lab/.cache/open/` when available.
They contain only public lives scored together on seeds 0–2. Leave seeds
above 2 for the independent check. The lead can refresh the copies after a
baseline has been verified.

The lives `rough_drone`, `rough_arm`, `rough_cartpole` and `rough_pilot` (in the bench
since the afternoon of 19 December) are standard lives, not exam lives: they are part
of `--lives all`, and you may read `lab/worlds/rough.py` and use that wrapper in your
own scripts. It refuses the tracker and the exam's bodies, because those in rough form
are the exam; do not build them another way.

The lives `look` and `look_twin` (in the bench since the late afternoon of 19
December) are not exam lives either. They use the body `scene`: the tracker's task,
with a camera picture of 128 x 128 x 3 numbers per tick as an extra sense. You may
read `lab/worlds/scene.py`. They are not part of `--lives all`, because a brain
without a front end for pictures cannot take 49,152 numbers per tick: ask for them
with `--lives camera`, or together with the rest with `--lives all,camera`. Their
score is called `camera` and stands outside `overall`, like `rough`. Unless your
brief names them, they are not yours to worry about.

## The brain rules (from `lab/README.md`, they hold for layers too)

No knowledge of the worlds (no world imports, no guessing from port names, sizes or
value ranges; using a port's kind, size, modality and shape for generic machinery is
fine). One set of numbers for every world and every life. It lives: created once,
never reset, always learning, nothing loaded from an earlier run. All randomness from
`self.rng`. A tick stays under about 5 ms on one core (10 ms in `forager`, `see`,
`hear`, `quad`; 20 ms in `scene`). These are guidelines that are checked at hand-in;
nothing in the bench enforces them.

A change that helps one body because it quietly assumes that body is a failure, even
if the number goes up. When you add a mechanism, ask what it would do in a body it has
never met.

## Running things

```sh
OMP_NUM_THREADS=1 uv run -m lab.bench <brain> --lives tracker,arm --jobs 4 --name <brain>-try1
OMP_NUM_THREADS=1 uv run -m lab.bench "<brain>:option=1.5" --lives blink --scale 0.25 --jobs 3 --name <brain>-x
OMP_NUM_THREADS=1 uv run -m lab.bench "<layer>:inner='<brain>'" --lives pilot --name <layer>-<brain>
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python path/to/your/script.py     # own scripts, from the repo root
```

- This machine has 28 logical CPUs. Sustained runs on the fast cores reached
  100 °C on 20 December. Builders shared the cooler cores with the lead.
  Prefix long commands here with `nice -n 8 taskset -c 16-27`, use the number
  of workers agreed with the lead and keep NumPy at one thread per worker.
- A full life is 60,000 ticks or more. At 3 ms per tick that is 3 minutes per seed, so
  a full-length run of a few lives takes many minutes. Run long things in the
  background with a generous timeout (the default background limit of 30 minutes has
  killed runs here before) and do something else meanwhile.
- When you wait for a run in a shell loop, wait for its result file or for the word
  `saved` in its log. Never wait with `pgrep -f "<text of the command>"`: the waiting
  shell's own command line contains that text, so `pgrep -f` always finds a process
  (the waiter itself) and the loop never ends. This has stalled the lead once and a
  builder for 50 minutes.
- `--scale 0.25` makes every life four times shorter. Short runs are noisy: a single
  life moves by 0.1 to 0.2 between settings that should not matter, so compare means
  over three seeds and several lives. Several known failures only appear late in a
  life (after minutes), so judge those on full-length lives.
- The bench prints means over the seeds. Since the afternoon of 19 December a result
  file also holds every seed alone (`per_seed` and `stats_per_seed` in each life), and
  `--per-seed` prints them. Look at the seeds one by one before you believe a mean: in
  several lives two good seeds and one that sits at a wall give a mean that describes
  none of them.
- The bench publishes the final file atomically at the end. Use
  `--resume <branch>-builder` to save a checkpoint after each successful
  life and seed. `lab.bench.run(..., resume="...")` can do the same from a
  script. Leave `official-*` labels for the independent check.
  `lab.life.live(life, seed, brain=...)` runs one life and gives
  you the record. `watch=` gives a function the world at every tick: for measuring
  only, never for a brain. Examples: `research/round-2/experiments/` and
  `research/branches/1.3-experiments/`.
- `research/tools/show.py` prints result files as tables (`--wide` side by side,
  `--seeds` every seed alone) and `research/tools/compare.py` lists every number that
  differs between two result files. `research/tools/official.sh` is the lead's: it
  runs the exam.
- The milliseconds per tick that the bench prints are inflated while the machine is
  busy. Measure cost once at the end, alone, on one life.
- To watch a brain: `uv run -m lab.watch <brain> --world quad --port 8791` (pick your
  own port above 8780; never 8770, and stop your server when done).
- The first run of a life computes its three reference runs and caches them; that is
  normal and can take a minute.

## What to hand in

1. The brain file(s) named in your brief, loadable as `uv run -m lab.bench <brain>`.
2. `research/branches/<id>-<name>.md`, in the form of the existing branch notes:
   the idea; what was built, with the exact maths so that someone could rebuild it;
   results (the bench table of your final version, and for every ingredient a
   comparison with it switched off); what worked and what did not, with numbers; dead
   ends; weak spots and why; next ideas, ranked. Plain language, no undefined
   abbreviations: the reader is a hobbyist, not an ML researcher.
3. A final run of your final code on the lives your brief names, saved in
   `research/results/` (full length, 3 seeds). The project lead runs the complete
   bench and the exam afterwards.
4. A final message with: what you built; the numbers against the parent on your
   target lives and on the lives that must not get worse; what did not work; what is
   still open. Say for every number whether it is from a full-length three-seed run
   or from something shorter, and mark guesses as guesses.

If the idea turns out not to work, that is a result: stop, and write down exactly
what you tried and what you learned. Do not rescue a number with a trick that breaks
the rules.

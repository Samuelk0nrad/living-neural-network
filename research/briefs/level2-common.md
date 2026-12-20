# Level 2 builds: what every builder needs to know

You are one of three builders working at the same time in the same checkout
(`/home/samuel/dev/app/living-neural-network`). Each of you builds one child branch of
a research tree. This file holds what is common; your task message holds what is yours.

## This is a restart

The six builds were started once before and stopped after about a quarter of an hour,
because the project was paused, not because of anything the builders did. The first
builder of your branch left an unfinished draft of your brain file on disk (your brief
says where). Nobody has reviewed it, nothing was measured with it, and no notes were
written. It is yours now. Read it as a colleague's first sketch: it may hold good ideas,
and it may hold mistakes and choices that were never tested. Keep, change or throw away
what you like, and do not assume that anything in it works.

Your work will take hours, and your memory of this conversation will be summarised
along the way. This file and your brief stay where they are: read both again whenever
that has happened.

## The project

A hobby project: a "living" brain for a future robot. It runs all the time, learns all
the time, takes whatever sensors and motors are plugged in, and is not built for one
task. For now everything is simulation, in NumPy, and speed is not a goal. Three root
brains were built and measured (level 1). Four different AI models then studied them
and proposed improvements (round 2). You build one bundle of those improvements.

Six bundles were planned. The project owner wants only three branches followed at a
time, so three are being built now: `steady` (the planner's repaired core), `senses`
(front ends for pictures and sound) and `reflex` (a learned reflex for flight). The
other three (`belief`, `reinforcer2`, `spiker2`) are parked: their half-built files
are in `lab/brains/`, nobody is working on them, and they are not yours to change.

## Read first

1. `lab/README.md`: the bench, what a brain is, the five rules, the lives, the scores,
   the exam rule.
2. `research/TREE.md`: the tree so far and the lessons of level 1.
3. `research/branches/<your parent>.md`: what your parent brain is, what was tried,
   where it fails and why.
4. `research/round-2/evaluation.md`: the round-2 ideas sorted into families, with the
   risks. Then the sections of the four idea reports that your task names
   (`research/round-2/ideas-*.md`). The reports contain measured diagnoses; the test
   scripts behind them are in `research/round-2/experiments/`.
5. The code you build on, and `lab/layers.py` if you build a layer.

The idea reports disagree with each other in places and contain guesses. Treat them
as leads, not as instructions: measure before you believe, and say so when a claim
does not hold.

## Files

- Create and edit only the files your task names. Result files go to
  `research/results/` with your brain's name as prefix; your notes go to
  `research/branches/`.
- Never edit: `lab/worlds/`, `lab/life.py`, `lab/suite.py`, `lab/bench.py`,
  `lab/api.py`, `lab/plugs.py`, `lab/layers.py`, `lab/brains/__init__.py`, the brains
  of other branches (`planner.py`, `reinforcer.py`, `spiker.py`, `noise.py`, and the
  files of the other level-2 builders), `network.py` and everything else outside
  `lab/` and `research/`, `research/tree.json`, `research/TREE.md`. If you think one
  of them has a bug or a missing hook, say so in your final message; do not change it.
- No git commits, no pushes, no stash, no checkout, no branch changes. The working
  tree is shared and nothing here is committed yet.
- Scratch scripts and logs go to your own scratchpad, not into the repo.

## The exam rule

Do not run, read or tune on the exam: not `lab/worlds/exam.py`, not the tracker's
`rough` option, not the lives `exam_*`. `--lives all` leaves them out. Only the
project lead runs them.

## The brain rules (from `lab/README.md`, they hold for layers too)

No knowledge of the worlds (no world imports, no guessing from port names, sizes or
value ranges; using a port's kind, size, modality and shape for generic machinery is
fine). One set of numbers for every world and every life. It lives: created once,
never reset, always learning, nothing loaded from an earlier run. All randomness from
`self.rng`. A tick stays under about 5 ms on one core (10 ms in `forager`, `see`,
`hear`, `quad`).

A change that helps one body because it quietly assumes that body is a failure, even
if the number goes up. When you add a mechanism, ask what it would do in a body it has
never met.

## Running things

```sh
OMP_NUM_THREADS=1 uv run -m lab.bench <brain> --lives tracker,arm --jobs 4 --name <brain>-try1
OMP_NUM_THREADS=1 uv run -m lab.bench "<brain>:option=1.5" --lives blink --scale 0.25 --jobs 3 --name <brain>-x
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python /path/to/your/script.py     # own scripts, from the repo root
```

- The machine has 28 cores and three builders. Use at most 6 jobs at a time (one bench
  run with `--jobs 6`, or the same number of own processes). For roughly the first 45
  minutes it is more crowded: the planner is being re-measured on the whole bench with
  16 processes. Until that has finished, use at most 2 jobs. It has finished when this
  prints 22:
  `python3 -c "import json; print(len(json.load(open('research/results/planner.json'))['lives']))"`
- A full life is 60,000 ticks or more. At 3 ms per tick that is 3 minutes per seed, so
  a full-length run of a few lives takes many minutes. Run long things in the
  background with a generous timeout (the default background limit of 30 minutes has
  killed runs here before) and do something else meanwhile.
- `--scale 0.25` makes every life four times shorter. Short runs are noisy: a single
  life moves by 0.1 to 0.2 between settings that should not matter, so compare means
  over three seeds and several lives. Several known failures only appear late in a
  life (after minutes), so judge those on full-length lives.
- Results are written at the end of a bench run only. `lab.bench.run(...)` from a
  script saves nothing; `lab.life.live(life, seed, brain=...)` runs one life and gives
  you the record (see `research/round-2/experiments/` for examples).
- The milliseconds per tick that the bench prints are inflated while the machine is
  busy. Measure cost once at the end, alone, on one life.
- To watch a brain: `uv run -m lab.watch <brain> --world quad --port 8791` (pick your
  own port above 8780; never 8770, and stop your server when done).
- The first run of a life computes its three reference runs and caches them; that is
  normal and can take a minute.

## What to hand in

1. The brain file(s) named in your task, loadable as `uv run -m lab.bench <brain>`.
2. `research/branches/<id>-<name>.md`, in the form of the existing branch notes:
   the idea; what was built, with the exact maths so that someone could rebuild it;
   results (the bench table of your final version, and for every ingredient a
   comparison with it switched off); what worked and what did not, with numbers; dead
   ends; weak spots and why; next ideas, ranked. Plain language, no undefined
   abbreviations: the reader is a hobbyist, not an ML researcher.
3. A final run of your final code on the lives your task names, saved as
   `research/results/<brain>.json` (full length, 3 seeds). The project lead runs the
   complete bench and the exam afterwards.
4. A final message with: what you built; the numbers against the parent on your
   target lives and on the lives that must not get worse; what did not work; what is
   still open. Say for every number whether it is from a full-length three-seed run
   or from something shorter, and mark guesses as guesses.

If the idea turns out not to work, that is a result: stop, and write down exactly
what you tried and what you learned. Do not rescue a number with a trick that breaks
the rules.

# Experiments behind `1.1-steady.md`

Everything runs from the repository root with `PYTHONPATH=.` and `OMP_NUM_THREADS=1`.

| file | what it does |
|---|---|
| `run.py` | runs one (brain, life, seed) and keeps the bench metrics plus per-seed diagnostics: performance per minute, share of ticks at a wall (tracker family) or joint stop (arm) per minute, pinned time (share of ticks at a tracker wall with valence below -0.8), norm of the valence weights per minute. Also a small command-line runner. |
| `sched.py` | runs a queue file (`spec|life|seed|scale` per line) with at most 6 jobs at a time (or the number in an optional limit file), appending one JSON line per finished job; finished jobs are skipped on a restart. |
| `table.py` | prints the mean and per-seed metrics of one or more result files (`--curves` adds the per-minute curves and pinned time). |
| `trace_tumble.py` | follows one tracker-family life every 5 s: valence, time at a wall, run-and-tumble state, command size (the `motor_flip` traces in the notes). |
| `cost.py` | CPU time per tick of several brains, alternating, on one life. |
| `parity.py` | checks that the final `lab/brains/steady.py` computes exactly what snapshot `v7` computed with `oneway=True` (and the core exactly what `v7` computes with its defaults), and that steady with every repair off is the planner up to rounding. |
| `snaps/` | frozen copies of the brain file at the stages that produced the numbers. |
| `queues/` | the queue files that were run (one letter per batch). |
| `results/` | the raw result lines of every batch (`<letter>.jsonl`). |

## Specs

A spec is what `lab.bench` takes (`steady`, `planner`, `steady:option=value,...`), or
`@<snapshot>:option=value,...` for a file in `snaps/`:

- `v1`: the core at an earlier stage (valence memory 40 s by default, `lam_valence=0.9995`).
  It still has every option that was tried: `heads` (Astra), `ports='hinge'` (Opus'
  rings), `shrink` (Opus), `shape`/`ports='ramp'`, `ports=''` (no port features).
- `v4`: the final core (ingredients 1–3, valence memory 200 s) plus the stuck alarm
  (`stuck=1.0`) and Fable's run and tumble (`tumble=True`: 0.5 s, no rest rate).
- `v7`: `v4` plus one-way muscles (`oneway=True`) and the run-and-tumble options
  `patience` and `rest`. With the defaults it computes exactly what `v4` computes, and
  `@v7:oneway=True` computes exactly what the final `steady` computes (`parity.py`).
- Queue `F2` runs the final file itself (`steady:...`); it was run as a copy
  (`@final`) so that editing the file could not change runs in progress.

`v1` and `v4` give the same arithmetic up to rounding when `v1` gets `lam_valence=0.9999`
(the rollouts sum in a different order); the two runs differ by up to 0.05 on a life,
which is the noise level of one setting.

## Batches

| queue | what | used in the notes for |
|---|---|---|
| v1x | the first check of `v1` against the planner (arm, cartpole, drone, tracker, `plug_motor`); run before the queue files existed, so it has no queue file | first sight of the arm repair |
| A, B | one recipe or ingredient changed at a time on `v1` (arm, cartpole, drone; tracker, `plug_motor`, `two_bodies`) | recipe comparison, earlier ablations |
| C | `v1` on the remaining lives, valence memory 200 s and never, more recipes, planner and `v1` cartpole seeds 3–8 | memory table, recipe comparison |
| D | `v4` with and without the stuck alarm, Fable's run and tumble, one-way muscles (run on a snapshot `v5`, which computes exactly what `v7` computes; the queue says `v7`) | ingredient 4 table (stopped at 84 of 114 jobs) |
| E | planner, 8 tracker-family lives, for its pinned time | pinned time table |
| H | `v7`: patient run and tumble, one-way muscles on `blink`/`lose_sensor`/arm, core cartpole seeds 3–8 | ingredient 4 table, memory table |
| I | `v7:oneway=True` on the remaining lives | ingredient 4 table, pinned time table |
| F2 | the final file with one ingredient switched off at a time, final cartpole seeds 3–8 | "Each ingredient switched off" |

To rerun a batch:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.1-experiments/sched.py \
    research/branches/1.1-experiments/queues/H.txt /tmp/H.jsonl
uv run python research/branches/1.1-experiments/table.py /tmp/H.jsonl
```

A full-length job takes 2–8 minutes on one core; a queue of 30 jobs takes about half
an hour with 6 at a time.

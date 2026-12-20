# Measuring scripts of branch 1.3.1 (`reflex2`)

The scripts behind the numbers in `../1.3.1-reflex2.md`. They measure; none of them is
part of a brain. Several read the world directly (position, speed, crashes, the target)
or decode the life's wiring, which a brain may never do.

Run them from the repository root, for example:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.3.1-experiments/fly.py "reflex2:inner='tumble'" open 20 0
```

| script | what it measures | arguments |
|---|---|---|
| `fly.py` | flight, minute by minute: share of time in the air, crashes, balls reached, valence, speed, tilt, turning, height, distance to the target and speed toward it; where the crashes happened and whether the loop held; the layer's statistics every row. Copied from `../1.3-experiments/fly.py` and extended (speed toward the target while held, the instrument brains `axis` and `oracle`) | `<brain> <course> <minutes> <seed> [minutes per row] [events]`. Courses: `open` (the room of `pilot`), `mixed` (the room of `course`). Events as `name@minute,...`, for example `flip:rotors@4,flip:rotors@7`. `"reflex2:inner='tumble'"` puts any real brain inside; `reflex2+axis`, `reflex2+oracle`, `reflex2+wander:sigma=0.5` put a test brain from `inners.py` inside; `"reflex2:reach_max=0.45+axis"` sets layer options too |
| `inners.py` | test brains: `Still`, `Wander` (from the parent), `AxisTumble` (run and tumble on one request wire at a time: straight runs instead of circles), `Oracle` (an instrument that reads the world and the layer's own family and asks for the request that best moves the body toward the ball; until the loop holds, the planner flies) | used by `fly.py` |
| `requests.py` | what a request does once the loop holds: the planner flies first, then +1 and −1 on each request wire for 2 s with 2 s rest; the body-frame velocity after 0.25, 0.5, 1 and 2 s, turning, height change, velocity 2 s after the end; repeatability, directions reached (singular values), opposite requests | `[layer spec] [seed] [minutes before] [rounds] [full]`; `full` sets reach to its largest value at the start of the test |
| `planner_diag.py` | why the planner inside does not fly to the ball: plan-score spread (as the parent's `planspread.py`), speed toward the target, the forward model's imagined change over one plan (1, 5 and 25 ticks) against what happened, per group of wires, and the size (imagined over true) and direction (cosine) of the imagined change over 1 and 5 ticks, whether the valence model ranks "0.5 m closer to the ball" above "0.5 m farther", the valence model's weights on the target wires, and whether the imagined target change points toward the ball | `<seed> <minutes> [course] [layer options]` |
| `harm.py` | in bodies that need no reflex: how often the layer acted, the falls it saw, and its own motor-trial ticks after each fifth of the life | `<life> <seed> <scale> [layer] [options]` |
| `cost.py` | milliseconds per tick of the layer alone and of the inner brain inside it | `<life> <seed> <scale> [layer]` |
| `benchnums.py` | the bench numbers (`lab.bench.run` and its printed table) for some lives and seeds, plus the layer's statistics per seed (reach, the brain's and the loop's falls, let-gos, trial ticks, share of time held); nothing saved. Used for `rough_pilot` and for `noise` inside | `<brain spec> <lives> [seeds, e.g. 0,1,2] [jobs] [scale]` |
| `perseed.py` | the bench numbers of one life for one seed, nothing saved (copied from the parent) | `<brain> <life> <seed>` |
| `summ.py` | sums up `fly.py` logs named `<tag>-<course>-<seed>.log` (copied from the parent): last half in the air, crashes per minute, valence, speed toward the target, balls | `[folder] <tag> ...` (default folder: this one); needs `uv run` for NumPy |
| `ablations.txt` | the options and runs behind the table "Every ingredient switched off" | |

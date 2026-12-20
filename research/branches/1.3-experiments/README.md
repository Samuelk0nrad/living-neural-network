# Measuring scripts of branch 1.3 (`reflex`)

The scripts behind the numbers in `../1.3-reflex.md`, written by the builder of that
branch and copied here from its scratch folder by the project lead, so that they are
not lost and the next branch can use them. Only the paths were changed. They measure;
none of them is part of a brain. Several read the world directly (position, speed,
crashes), which a brain may never do.

Run them from the repository root:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.3-experiments/fly.py reflex open 8 0
```

| script | what it measures | arguments |
|---|---|---|
| `fly.py` | flight, minute by minute: share of time in the air, crashes, targets reached, valence, speed, tilt, turning, height, distance to the target; where the crashes happened and whether the loop was holding | `<brain> <course> <minutes> <seed> [minutes per row] [events]`. Courses: `open` (the room of `pilot`), the others as in `lab/worlds/quad.py`. Events as `name@minute,name@minute`, for example `flip:rotors@4,flip:rotors@7`. `reflex+still` and `reflex+wander:sigma=0.3` put a test brain from `inners.py` inside the layer; `"reflex:inner='tumble'"` puts any real brain inside |
| `rough.py` | the same with noisy senses and a rescue that is never the same twice (changed inside the test process only; `lab/worlds` is untouched) | `<seed> <minutes> <noise> <jitter> [brain] [course]`. `noise`: standard deviation added to every sense wire. `jitter` 1: tilt up to 5 degrees, height 1.2 to 1.8 m, a little spin and speed |
| `requests.py` | what a request does: 3 minutes under the planner, then +1 and -1 on each motor for 2 s with 2 s rest; speed, tilt, turning and displacement after each | `[reflex options, e.g. seed=1,authority=0.2]` |
| `planspread.py` | while the loop holds: how far apart the planner's 64 plan scores are (in units of its temperature), and the body's speed toward the target | `<seed> <minutes> <course>` |
| `cost.py` | milliseconds per tick of the layer alone and of the planner inside it | `<life> <seed> <scale>` |
| `harm.py`, `plainharm.py` | in a body that needs no reflex: how often the layer saw a fall or acted; and the plain planner on the same life | `<life> <seed> <scale> [reflex options]` |
| `letgo4.py` | the last second before each time the loop let go | `<seed> <minutes> <course> <how many to show>` |
| `perseed.py` | the bench numbers of one life for one seed, nothing saved | `<brain> <life> <seed>` |
| `summ.py` | sums up a set of `fly.py` logs named `<tag>-<course>-<seed>.log` in this folder | `<tag> ...` |
| `cand.py` | runs another script with a candidate file standing in for `lab/brains/reflex.py` | `<candidate.py> <script.py> [arguments]` |
| `inners.py` | test brains: `Still` (always zero), `Wander` (smooth random commands) | used by `fly.py` |
| `diagpost.py` | a diagnostic layer that drops chosen wires from the pose. It uses knowledge of the quadcopter's wiring, so it is a tool for finding causes and never a brain | used by `fly.py` as `drop:drop='beacon'+planner` |
| `ablations.txt` | the options behind the table "Every ingredient switched off" | |

`requests.py`, `planspread.py`, `cost.py`, `harm.py` and `letgo4.py` import the class
`Reflex` from `lab/brains/reflex.py` directly; to use them on another brain file, run
them through `cand.py` or copy and adapt them.

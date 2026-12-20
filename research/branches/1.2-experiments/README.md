# Measuring scripts of branch 1.2 (`senses`)

The scripts behind the numbers in `../1.2-senses.md`, written by the builder of that
branch and copied here from its scratch folder by the project lead, so that they are
not lost. They measure; none of them is part of a brain. Several read the world
directly, which a brain may never do. `data/` holds the per-seed outputs the tables in
the notes were made from.

Run them from the repository root, for example:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.2-experiments/perseed2.py "senses;planner" see,hear 0.25 6 6
```

| script | what it measures |
|---|---|
| `perseed.py`, `perseed2.py` | like the bench, but prints learn and final for every seed, and the cost per tick. Several brain specs separated by `;` |
| `probe.py`, `probe2.py`, `probe_final.py` | the front end apart from any brain: how well a straight-line fit reads the truth (where the target and the decoy are, the valence) off the features (`data/probe_final.log`) |
| `probe_sq.py` | the ways to squeeze a flat vector from a ready-made network into 12 numbers |
| `probe_cca.py` | the dead end "keep the directions that move with my own motion" |
| `invariant.py` | in a body with vector ports only, `senses` around a brain gives the same valence at every tick as the brain alone |
| `ideal.py` | the planner given noise-free "ideal ears" computed from the truth, to tell the front end's limit from the planner's (`data/ideal.log`) |
| `teach.py` | the expert drives for some minutes while the brain learns, then the brain drives alone |
| `diag_hear.py` | one `hear` life in 10-second steps: valence, share of time at a wall, distance |
| `timing.py`, `timing2.py` | cost per tick, measured as processor time with the brains alternated |

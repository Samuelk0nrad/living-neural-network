# Measuring reflex2

These scripts produce the measurements in [the branch notes](../1.3.1-reflex2.md).
They may read the simulator and decode the wiring. The layer and its three pilots
only see the normal brain interface.

## Reproduce the measurements

Run from the repository root with the project's Python environment. The full
matrix is long. Each group runs one job at a time and skips completed logs in
the output directory. Use a fresh directory after changing code or options.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EX=research/branches/1.3.1-experiments
LOG=/tmp/reflex2-measurements
uv run python "$EX/matrix.py" "$LOG" flights controls question requests
uv run python "$EX/matrix.py" "$LOG" cost
uv run python "$EX/collect.py" "$LOG" "$LOG/summary" --archives research/results
uv run python -m unittest discover -s "$EX" -p 'test_*.py'
```

The `flights` group comprises `planner`, `steady` and `tumble`. Each runs seeds
0, 1, 2 for 20 minutes in both rooms. The open-room planner runs also record a
10-minute model audit and a separate movement test on a copy at minute six.
The movement test takes exactly 100 ticks per push and 100 ticks per stop.
See [ablations.txt](ablations.txt) for the controls. Run `cost` on its own.
The optional `--archives` check compares six final counters per direct
flight with the archived builder run to the precision printed by `fly.py`.

The [records](records/) preserve each seed and each diagnostic. In
`flights.csv`, `late_` means the second half of a flight. Approach speed
is the mean velocity projected toward the current ball, only while the
loop is engaged and the body is airborne. Air time counts every airborne
tick, even if the loop has not engaged. Scores in the bench use the last
five minutes and the bench reference policies. Raw valence has no such
normalization.

## Individual checks

| Script | What to run or measure |
|---|---|
| `fly.py` | `SPEC open 20 SEED 2` or `SPEC mixed 20 SEED 2` for two-minute rows. A sixth argument can schedule events, e.g. `flip:rotors@4,flip:rotors@7` or `weak_rotor@4,weak_rotor@7`. Use `--requests 6` for the six-minute movement test, `--coast 60` for one minute of zero commands after the flight, or `--sustain` for four-second pushes against a matched zero command. These three options use copies of an open-room flight without events. |
| `inners.py` | Measurement pilots for `fly.py`. Use `reflex2+axis` to try one request wire at a time, `reflex2+oracle` for the instrument that can see the target and the wiring, `reflex2+still` for zero commands, or `reflex2+wander:sigma=0.5` for random commands. |
| `planner_diag.py` | `SEED 10 open`, also available as `fly.py reflex2 open 20 SEED 1 --audit 10`. Replays actual requests with the model frozen at each decision and scores predictions after 1, 5 and 25 ticks. Checks each sampled candidate score against the planner's own score and separates changes due to the ball from all other inputs. |
| `requests.py` | `reflex2 SEED 6 2 full`. After a six-minute warm-up, set reach to its maximum once and run two rounds of eight signed commands. Report velocities in the body's frame, turn rate, height change, stops, coverage and repeatability. Omit `full` to keep earned reach. |
| `cost.py` | `pilot 0 1`. Measure CPU time inside the layer and its inner planner separately. The wall time also includes the simulator and waiting for the scheduler. |
| `harm.py` | `LIFE SEED 1`. Count motor-trial ticks after each fifth of a life, together with the last trial tick and the layer's activity. |
| `benchnums.py` | `SPEC pilot,course 0,1,2 1` for the bench's per-seed scores and layer statistics without saving a result file. The experimental pilot `"reflex2:inner='test_push'"` holds a random full request for ten seconds. |
| `perseed.py`, `summ.py` | `perseed.py SPEC LIFE SEED` prints one bench life. `summ.py LOGDIR tumble steady` summarizes matching flight logs. |
| `test_ports.py`, `test_trials.py` | Synthetic checks for excess and disconnected request wires, ports added after a jump, and both motor-trial limits. |

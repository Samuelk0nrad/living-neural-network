# The project lead's tools

Small scripts the lead uses to measure and compare brains. All run from the repository
root. Builders may use `show.py` and `compare.py`; `official.sh` runs the exam and is the
lead's alone.

| script | what it does |
|---|---|
| `official.sh <brain> [name]` | Measures every standard life and the exam at full length on three seeds, then verifies the builder's original `<name>-builder.json` where available. `CAMERA=1` adds the camera lives. `RECORD_FLIGHTS=1` saves 3D playback of the measured flights |
| `merge.py <base> <extra>` | merges a run on further lives into a brain's result file and recomputes the scores |
| `compare.py <a> <b> --verify` | checks the brain, scale, seed list, metrics per seed and pooled, curves, events, command faults, errors, jerk, prediction and shared statistics. The repeat must include every original life. Wall time is excluded. It reports when the two memory windows differ |
| `refresh_memory.py --jobs 3 <names>` | reruns the two memory lives, verifies the unchanged measurements, preserves old scores under `memory_v1` and replaces the result atomically |
| `archive_memory.py steady planner reinforcer` | independently recalculates both windows from the archived valence traces and reference runs without fitting any model or editing a published file |
| `open_lives.py steady planner` | exports development baselines under `lab/.cache/open/` without exam lives, private scores or fresh seeds. Run by the lead |
| `continuous.py stack` | keeps one brain in the live viewer's simulation across five bodies, a camera failure, changing motors and other events. Checks commands and forecasts on every tick. `--save PATH` keeps the event record |
| `flight_paths.py reflex2-tumble` | counts hits, surface types at impact and target approaches from full measured flight recordings |
| `flight_warnings.py reflex2-tumble [--test other-run]` | calibrates passive warnings on the original first halves, then tests them on the second halves. See the [method and limits](../round-3/flight-evidence.md) |
| `flight_actions.py --run 0 1 2` | Tests short requests in copies at warning times. The untouched copy must agree with the real flight on every tick. Use `--show 0 1 2` to print the stored comparison |
| `flight_timing.py --show 0 1 2 3 4 5` | Checks whether a different request could have helped before an impact, given its time in hindsight |
| `flight_follow.py --show 0 1 2 3 4 5 12 13 14 15 16 17` | Counts actual impacts and targets when each intervention changes the entire following route |
| `flight_recovery.py reflex2-tumble reflex2-tumble-fresh --by-seed` | Splits crashes by time since launch, counts interrupted runs and follows successive relaunches. Add `--whole` to include the first half |
| `flight_launch.py --run 0 1 2` | Isolates position and deliberate motor testing at relaunch in four copies of the same state. Use `--show` instead to read the saved outcomes |
| `interaction.py steady belief-steady echo echo-belief` | Compares two proposed changes separately and together on matching tasks and seeds |
| `live_storage.py` | Measures the controller and estimator covariance bytes after visiting every live layout |
| `paired.py <before> <after> --lives pilot,course` | prints changes per seed as Markdown. Requires the same full set of seeds and the same duration. `--seeds 3,4,5` selects a subset without changing the reference scale |
| `spans.py` | simulates two actions from identical states to check how well an action's effect can be predicted at different horizons. It counts surviving pairs |
| `show.py [--wide] [--seeds] <names>` | prints result files as tables, side by side or with every seed alone |
| `warm.py <processes>` | computes the bench's reference runs ahead of time; needed after any change in `lab/worlds/` or `lab/life.py` |
| `rekey.py <old stamp> <new stamp>` | after a change that only adds something (a new world, a new option that existing lives do not use): copies the cached reference runs of the lives that did not change to the new stamp, so that they are not all computed again. The stamp is what `lab.bench._source_stamp()` returns: note it before the change (the stamps so far are in `research/TREE.md`, "Ideas about the test bench"). Check a few lives afresh afterwards. Never after a change to an existing body or to `lab/life.py` |
| `rough.py <names>` | the four rough lives beside the same bodies with exact senses |
| `rough_parts.py <brain> <body> <processes>` | a brain behind each ingredient of a rough life alone (noise, late readings, slow motors) and together |
| `memory_windows.py <brain> [processes]` | what a brain still knows when it returns to a body or a wiring: the bench's comparison with windows of 2 to 30 seconds, each stretch against the expert in the same seconds, and what happens in the two minutes after the return. Without a number of processes it prints again from the saved run in `data/` |

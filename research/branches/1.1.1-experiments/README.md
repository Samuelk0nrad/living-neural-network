# Echo experiments

Run these commands from the repository root in an environment with the lab's
dependencies. Each run uses at most three workers and one thread per worker.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=research/branches/1.1.1-experiments
run_echo_experiment() { nice -n 8 taskset -c 16-25 .venv/bin/python -u "$@" ; }
```

The processor selection above is for the shared lab machine. Omit
`taskset -c 16-25` on a machine without those cores. The commands below print
the results. Add `--out some-new-name.jsonl` to keep a fresh copy. On interruption
rerun with the same options, output file and unchanged source plus `--resume`.
That last switch works in `run.py`, `flip.py` and `generalize.py`.

## Initial tests

`jitter.py` recorded the values just inside the controller, also when the
`belief` filter sat in front of it. One two-second block per number.
`jitter.txt` uses a preliminary threshold. The file also records per-wire medians.

```sh
run_echo_experiment "$D/jitter.py" --seconds 24
```

`run.py` runs each brain from birth and reports its first minute, all minutes,
last requested minutes, one-step prediction skill, jerk and CPU time per tick.
It scores each short life against its own seed's expert, random and motionless
drivers. The full bench instead pools those references across seeds. The
first three pilots included any time spent computing missing references in
their timing, so do not use those times as the controller cost.

`draft.py` preserves the first implementation. In `pilot1.jsonl`,
`pilot2.jsonl` and `pilot3.jsonl` the saved name `echo` means this draft,
with one tick of repeated-feeling suppression by default. In the first two
files `last` covers the last minute. Results are one JSON object per seed and
life, in finish order. The first pair used seed 0.

```sh
run_echo_experiment "$D/run.py" --variant draft --scale .125 \
  echo echo:stride=5 echo:cross=False echo:prior=5.0 echo:taps=4
run_echo_experiment "$D/run.py" --variant draft --scale .15 \
  echo:stride=5,skip=0 echo:stride=5,skip=10 echo:stride=5,skip=10,cross=False \
  echo:stride=5,skip=10,prior=5.0 echo:stride=1,skip=8 echo:stride=1,skip=8,cross=False
run_echo_experiment "$D/run.py" --variant draft --scale .30 --seeds 0,1,2 --metric 3 \
  echo:stride=5,skip=10
```

`variants.py` tries adding features to the draft with five-tick windows and a
ten-tick pause. `pairs` adds all fast sensor-trace pairs including squares.
`cubic` multiplies each pair by each fast command trace. `split` adds absolute
command and absolute fast command trace plus products of the latter with fast
sensor traces, so it can fit different effects in the two directions.
`direct` adds the product of each fast sensor trace and each proposed command.
`pilot4.jsonl` compares them on the arm, the weakest of the three with this
draft. Use `pilot3.jsonl` for the control with the same seeds and timing.

```sh
run_echo_experiment "$D/run.py" --variant variants --lives rough_arm --scale .30 --seeds 0,1,2 --metric 3 \
  echo:pairs=True echo:cubic=True echo:split=True echo:direct=True echo:pairs=True,cubic=True echo:prior=5.0
```

## Checks and reporting

`check.py` runs deterministic tests without any world or privileged input.
`report.py` groups rows of a JSONL file by life and setting. It shows the
mean and each seed's final score. For the steering diagnostic it sums pair
counts and gives equal weight to each seed with at least one valid pair.

```sh
run_echo_experiment "$D/check.py"
run_echo_experiment "$D/report.py" "$D"/pilot*.jsonl
```

## Motion over a block

`pilot5.jsonl` compares the two ways of carrying a candidate's history in
`lab/brains/echo.py`. Both versions use five ticks per prediction, no
short-term companion. `interpolate=False` holds the endpoint reading and
the mean command. `interpolate=True` uses each planned command and linearly
interpolates the readings across the block.

```sh
run_echo_experiment "$D/run.py" --scale .30 --seeds 0,1,2 --metric 3 \
  echo:interpolate=False,short=0,extra=0,quiet=0.3 echo:interpolate=True,short=0,extra=0,quiet=0.3
```

## Hidden reversal

`flip.py` creates an additional life out of the public rough wrapper. Four
minutes in, reverse the first cable of the motor port without informing the
brain and let it go on for four more minutes. Each row gives the score in
the last minute before the reversal, first minute after it, all four minutes
after it and last minute. The reference scores are per segment and seed.
The `short` array is the fraction of ticks using the quicker fit in each
ten-second block.

```sh
run_echo_experiment "$D/flip.py" --minutes 4 echo:short=0,extra=0,quiet=0.3 echo:short=20,margin=0.2,extra=0,quiet=0.3
run_echo_experiment "$D/flip.py" --minutes 4 echo:short=20,margin=0.2,extra=10,quiet=0.3 \
  echo:short=20,margin=0.5,extra=10,quiet=0.3 echo:short=0,extra=10,quiet=0.3
```

The first command gives `flip.jsonl`, before extending plans. The second
gives `flip10.jsonl`, after extending them by ten ticks. The later records
spell out the settings that were still implicit in the earlier experiments.

## Later parts of a plan

`pilot6.jsonl` measures two planning alternatives in `future.py`, with the
20-second companion enabled. `late` multiplies each piece's weight by its
one-based position. `extra` holds the last proposed command for two more
pieces. Both preserve the total weight so the selection temperature keeps
its meaning. The first setting uses the ordinary planning loop.

```sh
run_echo_experiment "$D/run.py" --variant future --seeds 0,1,2 --metric 3 --scale .30 \
  echo:short=20 echo:short=20,late=True echo:short=20,extra=10
```

## Full measurements

The following full runs use the regular bench with builder seeds 0, 1 and 2.
Keep the resume labels separate. `handin.py` checks the result files for
missing seeds, errors, bad commands and nonfinite scores. It prints each
seed and compares with the lead's public baseline exports when those are
available. It can also run without those local cache files.

```sh
run_echo_experiment -m lab.bench echo --jobs 3 --resume echo-builder --name echo --per-seed \
  --lives rough_drone,rough_arm,rough_cartpole,tracker,cartpole,drone,arm,motor_flip,arm_flip,plug_sensor,lose_sensor,plug_motor,junk,two_bodies,blink
run_echo_experiment -m lab.bench "belief:inner='echo'" --jobs 3 --resume echo-belief-builder --name echo-belief --per-seed \
  --lives rough_drone,rough_arm,rough_cartpole,blink,plug_sensor,lose_sensor
run_echo_experiment "$D/handin.py"
```

`layer_preflight.jsonl` was a seed-0 smoke test for the second combination.
For lives with multiple segments the short-run helper scores only segment 0.
Use the full bench results for every statement about plugging or failed devices.

```sh
run_echo_experiment "$D/run.py" "belief:inner='echo:quiet=0.3'" --seeds 0 --scale .15 --metric 1 \
  --lives rough_drone,rough_arm,rough_cartpole,blink,plug_sensor,lose_sensor
```

`layer_gate.jsonl` compares the original and revised thresholds on the arm
with the filter. All pilots before this comparison used `quiet=0.3`.
The measured brain uses `quiet=0.15`. The two lines below also verify its
SHA-256 and reproduce that comparison.

```sh
sha256sum lab/brains/echo.py
run_echo_experiment "$D/run.py" --seeds 0,1,2 --scale .15 --metric 1 --lives rough_arm \
  "belief:inner='echo:quiet=0.15'" "belief:inner='echo:quiet=0.3'"
```

The measured checksum is `97615225d4660d83c92fd7d75ebe7036afb06875856aaad5e0886f94b208b54c`.

## Components and diagnostic probes

`components.jsonl` compares the unchanged parent and the effects of individual
settings. `clean_gate.jsonl` checks the effect of using the second predictor
even on smooth readings. Same three seeds and six minutes, last three minutes
scored. `short=0` disables the quick alternative. `memory=20` gives the main
predictor 20 seconds of memory. For Steady, changing `lam` to 0.9999 gives its
original model about 200 seconds of memory.

```sh
run_echo_experiment "$D/run.py" --seeds 0,1,2 --scale .30 --metric 3 \
  steady steady:lam=0.9999 echo:short=0,memory=20,sensors=False,motors=False \
  echo:short=0,sensors=False,motors=False echo:short=0,memory=20 echo:short=0 \
  echo echo:sensors=False echo:motors=False echo:cross=False echo:skip=0 \
  echo:stride=1 echo:extra=0 echo:prior=5.0
run_echo_experiment "$D/run.py" --seeds 0,1,2 --scale .30 --metric 3 \
  --lives drone,arm,cartpole echo echo:gate=False
```

`steering.py` compares the two predictors reading the same stream while Echo
drives. Each probe starts two extra copies at the same state and tries two
held commands. Only the diagnostic sees the copies or their clean readings.
`cost.py` measures CPU time spent inside the controller, one worker at a time.
`generalize.py` compares frozen controllers on further combinations of noise,
delay and lag in the same three bodies. Four minutes per life, last two scored,
with a separate set of references per seed. The rows save the conditions.
The corresponding measurements are `steering.jsonl`, `cost.jsonl` and
`generalize.jsonl`.

```sh
run_echo_experiment "$D/steering.py" --seconds 360 --warm 180 --every 23 echo
run_echo_experiment "$D/cost.py" --seconds 60
run_echo_experiment "$D/generalize.py" --minutes 4
run_echo_experiment "$D/report.py" "$D"/{components,clean_gate,steering,cost,generalize}.jsonl
```

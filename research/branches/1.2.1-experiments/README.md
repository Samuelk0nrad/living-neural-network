# Reproducing the camera branch

Run from the repository root with the project's Python environment. The commands
below pin jobs to the efficiency cores of the measurement machine. Adjust the
CPU list on other machines. Each worker uses a single numerical thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
X=research/branches/1.2.1-experiments
run_eyes_python() { nice -n 8 taskset -c 16-25 .venv/bin/python -u "$@"; }
run_eyes_python "$X/test_eyes.py" -v
```

## Bench runs

Use the following commands in sequence. The main and random controls are
20 minutes per life, seeds 0, 1 and 2. Repeat names leave the initial results
alone. A resume label can reuse complete lives with the same code and settings.

```sh
run_eyes_python -m lab.bench eyes --lives look,look_twin,see,hear --jobs 3 --per-seed --resume eyes-builder --name eyes-replay
run_eyes_python -m lab.bench "eyes:weights='random'" --lives look,look_twin --jobs 3 --per-seed --resume eyes-control --name eyes-random-replay
run_eyes_python -m lab.bench "senses:inner='steady'" --lives look,look_twin,see,hear --jobs 3 --per-seed --name eyes-formula-replay
```

The shorter comparisons each run for ten minutes. Their final scores cover
minutes 5 to 10. The bench adds `-x0.5.json` to each control's output name.
The matched baseline reuses the first half of each full run. Each life has
one uninterrupted phase and the brain never receives the end time.

```sh
run_eyes_short() {
    run_eyes_python -m lab.bench "$1" --lives look,look_twin --jobs 3 --per-seed --scale 0.5 --resume "$2" --name "$2"
}
run_eyes_short "eyes:babble=0" eyes-no-babble
run_eyes_short "eyes:kappa=0" eyes-no-threshold
run_eyes_short "eyes:depth='pixels'" eyes-pixels
run_eyes_short "eyes:depth='conv1'" eyes-conv1
run_eyes_python "$X/paired_runs.py"
```

`paired_runs.py` checks that the two full runs have identical valence on
every tick before the earlier eye opens. It then scores the pretrained
prefixes with the ten-minute reference lives and writes `paired-runs.json`.
By default it uses the two resume labels above. If the cache moved after a
bench change, provide the full-run checkpoint directories with
`--builder-cache` and `--control-cache`. Running `run_eyes_short eyes eyes-short`
also gives the ten-minute baseline from scratch.

## What can be read from the camera, and how much it costs

```sh
run_eyes_python "$X/measure_offsets.py" --jobs 3
run_eyes_python "$X/measure_offsets.py" --jobs 3 --wait-full-window
run_eyes_python "$X/late_camera.py" --jobs 3
run_eyes_python "$X/cost.py" 2 still "senses:inner='steady'" eyes "eyes:weights='random'"
```

- `measure_offsets.py` writes `offsets.json`. All front ends see identical
  pictures from a random driver. The first three minutes allow learning from
  valence. Closed eyes remain silent after that point. A separate linear model
  learns to read offsets on the next 90 seconds and is tested on the last 90.
  It trains on either the same appearance or both other appearances. The score
  is the fraction of squared error removed beyond knowing the puck's position,
  averaged over the two axes. A negative score means adding the camera hurt.
  True offsets and positions are only used by this measuring script.
  `twin-maps.png` shows the first evaluation frame of each twin life.
  It uses Matplotlib, already present in the project.
  The optional follow-up `--wait-full-window` makes the first decision at
  minute 3 instead of minute 1. It compares fire 3, random fire 3 and the
  first convolution, saving a separate `offsets-delayed.json`.
- `late_camera.py` writes `late-camera.json`. In two matched ten-minute
  tracking runs, one controller gains a uniform grey camera at minute 3.
  The experiment checks that both drivers match until the camera arrives
  and records motor perturbations and raw valence before, during and after
  the five-minute exploration limit.
- `cost.py` writes `cost.json`. It times each brain separately with the world
  included, twice in the order shown. Run it with the other experiments stopped.
  It records process CPU time per tick, including start-up and occasional slow
  fits. The stationary world gives an approximate baseline for the simulation.
- `test_eyes.py` checks the convolutions, pooling, image shapes, random control,
  movement, unplugging and reattaching, blank pictures, constant valence,
  memory limits, streaming regression and the separation of probe data.

## Verifying the frozen file

The simulator needs only the supplied archive. To verify the conversion against
the original publication, run these commands. The converter checks the
source SHA-256 before parsing and `--check` compares each array without
overwriting the installed weights. Omit `--check` to generate a new archive
at a different destination.

```sh
SOURCE=$(mktemp)
curl --fail --location --output "$SOURCE" https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth
run_eyes_python "$X/convert.py" --check "$SOURCE" lab/brains/weights/squeezenet1_1.npz
rm "$SOURCE"
```

`check_network.py` is an optional sanity check on photographs. Supply the
original checkpoint, a text file with one ImageNet label per line and one or
more photos. It needs Pillow for opening the photos.

## Earlier diagnostics

These scripts can reproduce the exploratory procedure on new recordings.
Large recordings are deliberately left out of the repository.

| Script | Purpose |
| --- | --- |
| `collect.py` | Make an 8-bit recording with labels for analysis. Accepts a world seed such as 0, 1000 or 2000, a mixture of expert and random driving, or random driving alone. |
| `collect_life.py` | Record a driving brain through the bench wiring. Accepts a bench seed such as 0, 1 or 2. |
| `probe.py` | Compare map selection, combinations and network depths on a recording. Fitting the middle cell alone is a diagnostic that assumes where the body is. The brain searches every cell. |
| `probe_eye.py` | Fit an eye on the first half of a recording and score the second half. It uses a different sampling rate and threshold from the full camera runs. A failed fit stays closed throughout the test. |
| `trace.py` | Print minute-by-minute valence, time at walls and how well the strongest response follows the target and first other object. Match each reading to the frame before the motor command. |

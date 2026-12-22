# Reproduce Round 9

Run from the root of the repository. The archive checks and the
[Live 3D models](live.md) only need the normal CPU environment.
Training used an RTX 4080 SUPER with Python 3.13.13, NumPy 2.5.5,
PyTorch 2.13.0+cu130 and 32-bit updates. CPU evaluation uses 64-bit
weights restored from the saved numerical values. Limit each process
to one math thread to keep the parallel evaluations reproducible.

## Check the published evidence without training

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
py=.venv/bin/python
r=lab.continual.adaptation
for cohort in adaptation calibration sensors selection replication
do
  "$py" -W error -m "$r.report" --cohort "$cohort" --check
done
"$py" -W error -m "$r.saturation" --check
"$py" -W error -m "$r.swaps" --check
"$py" -W error -m "$r.deployment" report --check
"$py" -W error -m "$r.timing" --check
"$py" -W error -m "$r.live_files"
"$py" -W error -m unittest discover -s lab/tests -p 'test_adaptation*.py'
"$py" -W error -m unittest lab.tests.test_live_adaptation
"$py" -W error -m lab.continual.report --check
"$py" -W error -m lab.continual.offline
```

Open `lab/.cache/living-lab.html` to compare the results offline. The
[study page](http://127.0.0.1:8770/dashboard.html#research?group=adaptationConfirm)
also runs with the viewer. To check all nineteen example pairs, run

```sh
.venv/bin/python -m lab.watch --live-3d --no-browser --port 8770
```

and in a second shell at the repository root run

```sh
.venv/bin/python -W error -m lab.continual.adaptation.live_check --port 8770
```

The check reads the guide links and verifies both controllers on each
link. It compares all 250 actions and rewards, counts 5,000 proposals
and four poses per decision and matches the visit totals to the
archive. For the main controller, the final inspection must reproduce
its last reward. The check then reads the served dashboard and rebuilds
the 21-command examples from the installed files. It checks the
driver’s scores, choices and all measured outcomes at four checkpoints
on Rover, Tracker, the reaching arm and connected tanks, at both
timings. That makes 32 situations with 672 simulated alternatives.
The viewer can load a single file without archives or training caches.

```python
from lab.continual.adaptation import live_files

original = live_files.load("r9-original")
cross = live_files.load("r9-cross")
```

## Train one pair

The optional GPU environment stays separate. The following example
trains two models with the same seed and examples. The first is the
original model. The second trains through the full live estimator.
To isolate the effect of interactions, use `local cross` instead.
Set `workers` to suit the available CPU capacity.

```sh
out=lab/.cache/r9
workers=8
uv venv --python "$py" "$out/env"
gpu="$out/env/bin/python"
uv pip install --python "$gpu" torch==2.13.0 numpy==2.5.5
"$gpu" -W error -m unittest lab.tests.test_adaptation_training
"$gpu" -W error -m "$r.study" reproduce --resume
"$gpu" -W error -m "$r.study" train --cases original matched --inits 900 --resume
"$py" -W error -m "$r.evaluate" visit --cases original matched --inits 900 --jobs "$workers" --resume
```

The optional training tests check the 32-bit differentiable scorer
against the separate 64-bit implementation on the same histories and
predicted observations. They use actual seed 900 Matched and Matched
+ Cross files with 256 paired examples on each of four layouts. The
test requires mean absolute error below 0.00001 on the predicted
difference between commands and maximum error below 0.0005. This
checks scoring at frozen weights. The training gradients can still
depend on precision.

The first reproduction checks the old seed 800 control against the
[Round 8 archive](../round-8/data/fresh.json). Each model’s weight file,
eight loss averages, hashes of both data lengths and update schedule,
and separate timing file are in the cohort cache. The primary models
use `lab/.cache/r9/fresh/`. Follow-ups use `calibration/`,
`sensors/`, `selection/` and `replication/`.
A single pair has no vote on its own.

## Repeat one fit per recipe

This shorter check retrains the first scheduled seed in each of the
five studies. The 40 fits include all nineteen examples in Live 3D.
It compares the weights’ fingerprints, loss histories, input data,
update order and configuration with the recorded measurements.
Elapsed time and memory use can differ. These repeats never enter
the results as additional observations. We reproduced all 40 from a clean
copy of the training code on the same GPU. Each weight file also
matched the original cached file byte for byte. This does not
guarantee identical files on another GPU or library version.

Use the GPU environment above. Choose an empty output folder so this
check cannot read existing fitted weights. The code only needs the
published training records for comparison.

```sh
repeat=$(mktemp -d "$out/verify-XXXXXXXX")
"$gpu" -W error - "$repeat" <<'PY'
import json
import sys
from pathlib import Path
from lab.continual.adaptation import evaluate, study

for name in study.COHORTS:
    p = evaluate.Protocol(name, "original")
    seed = p.INITS[0]
    folder = Path(sys.argv[1]) / name
    study.train(folder, p.PRIMARY, [seed], resume=False)
    archive = json.loads(p.source.read_text())
    reference = [r for r in archive["training"] if r["init"] == seed]
    fresh = study.records(folder, p.PRIMARY, [seed])
    for a, b in zip(reference, fresh, strict=True):
        assert {k: v for k, v in a.items() if k != "time"} == {
            k: v for k, v in b.items() if k != "time"
        }
    print(name, seed, len(fresh), "matching files and losses")
PY
```

## Rebuild every experiment

Use the same variables and environments as above. The existing cache
can resume interrupted work. The `reproduce` command verifies every
Round 8 driver for the historical comparison before running it.

```sh
"$gpu" -W error -m "$r.study" reproduce --all-drivers --resume
for cohort in adaptation calibration sensors selection replication
do
  "$gpu" -W error -m "$r.study" train --cohort "$cohort" --resume
  "$py" -W error -m "$r.evaluate" visit --cohort "$cohort" --jobs "$workers" --resume
  "$py" -W error -m "$r.evaluate" decisions --cohort "$cohort" --jobs "$workers" --resume
  if test "$cohort" = replication
  then
    "$py" -W error -m "$r.evaluate" transfer --cohort replication --jobs "$workers" --resume
  fi
  if test "$cohort" = adaptation
  then
    "$py" -W error -m "$r.evaluate" bridge --jobs "$workers" --resume
  fi
  "$py" -W error -m "$r.validate" --cohort "$cohort" --cache --rebuild --wiring
done
"$py" -W error -m "$r.saturation" --collect --jobs "$workers" --check
"$py" -W error -m "$r.swaps" --collect --jobs "$workers" --check
"$py" -W error -m "$r.deployment" choices --jobs "$workers" --resume
"$py" -W error -m "$r.deployment" visit --jobs "$workers" --resume
"$py" -W error -m "$r.deployment" report --collect --check
```

The [saturation diagnostic](saturation.md) replays the seven trained
calibration models and their diagnostic copies. It checks every driver
hash, all common measurements and all decision scores before comparing
the [group counts and sums](data/saturation.json).
The [function swaps](swaps.md) also require exact reconstruction
of all three intact networks on these histories. Every combination
records the ordered source fingerprints in one digest.

The [frozen deployment comparison](deployment.md) reuses the twelve
Original files from the replication cache, so it needs no further
training. It stores visits and observations on new starts in
`lab/.cache/r9/deployment/`. The final `--collect --check` reads
that cache and requires an exact match to the [combined archive](data/deployment.json).
Each rule must reproduce the same movement error. The control that
ignores reward must have exactly zero benefit from feedback on
every ring and moving goal trial.

For a new [latency measurement](selection-times.md), pin the timing
process to one available logical CPU, for example
`taskset --cpu-list 6 "$py" -m "$r.timing" --collect`. Do this only
in a checkout intended for recording new times. It replaces that
checkout’s [raw samples](data/selection-times.json.gz). For an
independent recheck of the existing samples, use `--check`.

`--cache` compares local weights, settings, losses, raw visits and
decision records with the archive. `--rebuild` regenerates both lengths
of training data and each deterministic shuffle. `--wiring` runs
the live scorer on synthetic prefixes with a simultaneous permutation
of sensor channels, motor channels and candidate order. It keeps
the reward coordinate in place. This uses all four training layouts
plus the eight, thirty and thirty-eight sensor layouts.
Timing and allocation
measurements are descriptive. A different numerical environment can
change training, and even a small weight difference can change later
actions. An exact identity check will then fail. Keep that run separate.

To publish a new complete measurement in a separate checkout, replace
`--cache` with `--collect` for the specified cohort. This writes
validated JSON to `research/round-9/data`. Regenerate its Markdown with
`"$py" -m "$r.report" --cohort "$cohort"`. Each of the following
commands restores the first scheduled files from one cache. The
installer verifies their fingerprints before replacing any file.
The final check in each command needs all three studies’ original
archives and the other demo files, as provided in this repository.

```sh
"$py" -m "$r.live_files" --copy "$out/fresh"
"$py" -m "$r.live_files" --cohort replication --copy "$out/replication"
"$py" -m "$r.live_files" --cohort selection --copy "$out/selection"
"$py" -m lab.continual.report
```

Rerun the archive, offline page and live checks above.

## Where each number comes from

| Cohort | Training and visits | Same-history choices | Study design |
| --- | --- | --- | --- |
| adaptation | [144 fits](data/visits.json) | [New drivers](data/decisions.json) and [old drivers](data/bridge.json) | [Main](protocol.md) |
| calibration | [84 fits](data/calibration.json) | [Seven training methods with and without slope correction](data/calibration-decisions.json) | [Learning signals](calibration-protocol.md) |
| sensors | [96 fits](data/sensors.json) | [Eight models](data/sensors-decisions.json) | [Interaction placement](sensor-protocol.md) |
| selection | [120 fits](data/selection.json) | [Ten models and three uniform copies](data/selection-decisions.json) | [Sensor weighting](selection-protocol.md) |
| replication | [36 fits](data/replication.json) | [Seven main bodies](data/replication-decisions.json) and [four extra bodies](data/replication-transfer.json) | [Replication](replication-protocol.md) |
| deployment | [Nine rules on the same twelve files](data/deployment.json) | Seven main bodies and four extra bodies in the same archive | [Frozen rules](deployment-protocol.md) |

One decision record averages eight matched starts for a training
seed, body, timing and decision index. The observer order and metric
names are stored in the file. The driver’s entire visit is checked by
hash against the corresponding driving record. The original decisions
in the bridge must also recover every archived common value and driver
measurement exactly. Summaries give the same weight to each training
seed. No resampling treats the thousands of decisions as independent
training runs.

[Study overview](README.md) · [Code](../../lab/continual/adaptation/) · [Saved example files](live.md)

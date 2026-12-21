# Reproducing Round 7

Run at the repository root. The [Round 6 setup](../round-6/reproduce.md)
pins the original simulator and inference environment. The two optional
training paths use a separate PyTorch environment. All saved weights
are numeric NumPy arrays. Inference and report checks need no GPU.

## Check the archived experiments

```sh
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
py=.venv/bin/python
r=lab.continual.attention
out=lab/.cache/r7
mkdir -p "$out"
# Check saved analyses, without an optimizer or a simulation run.
for report in choice recovery_results command_results reached_results motion_choice motion_command_results horizon_results checkpoint_choice latency transfer_audit_results redundancy_results scale_choice gpu_files_shortlist gpu_files_choice model_latency_results physics_choice unseen_results compute_results gpu_file_results volume_choice density_choice twin_audit_results live_files
do
  "$py" -W error -m "$r.$report" --check || exit 1
done
for study in width twins
do
  "$py" -W error -m "$r.learning_choice" "$study" --check || exit 1
done
for study in scale physics volume width
do
  "$py" -W error -m "$r.confirm_results" "$study" --check || exit 1
done
"$py" -W error -m "$r.drives" --report-only --output research/round-7/data/drives.json
"$py" -W error -m lab.continual.report --check
"$py" -W error -m lab.continual.offline
"$py" -W error -m unittest discover -s lab/tests
node --test lab/tests/*.mjs
```

The offline file `lab/.cache/living-lab.html` includes the measurements
and notebook. For the live service use the [viewer instructions](../round-6/README.md).
The [recorded drive test](drives.md) documents how to run with the
original archive. The recordings were reused from earlier research.

## Verify the live models

The [16 packaged model files](live.md) use training seed 341. The
`live_files --check` step above verifies both the training and
evaluation records, hashes, numeric arrays and runtime settings. The
reward transformer uses the existing Round 6 predictor plus its
own learned weights. The [live guide](live.md) lists one example
per file. Start a viewer with `uv run --locked -m lab.watch --live-3d`.
In a second terminal at the repository root, run

```sh
.venv/bin/python -W error -m lab.continual.attention.live_check --port 8770
```

Use the port of the running viewer. The check opens a separate local
connection, runs each pair for 250 decisions and checks 4,000 steps
with 16,000 poses per side. It checks full, early and late mean reward
to absolute tolerance 1e-14, failure counts, the proposal budget and
the last command inspection against the archived run or live outcome.
It leaves any sessions open in other tabs alone.

The original training cache is optional. With that cache available,
`"$py" -m "$r.live_files" --check --verify "$out"` also checks that
each demo is byte-identical to the source file. To restore a missing
packaged file from the original cache, use
`"$py" -m "$r.live_files" --copy "$out"`. It accepts only the recorded
hashes. Fresh training on other hardware can produce different weights.

## Generate reference networks

The first six files are sufficient for the memory and motion studies.
The [exact-file screen](checkpoint-choice.md) requires all 42. The
following command preserves existing files and verifies every digest
against the original ordered manifest. Keep the same NumPy and BLAS
versions and one thread per process for checks of individual bytes.

```sh
"$py" -W error - <<'PY'
from lab.continual import demo, latency_training
from lab.continual.attention import checkpoints

for init in checkpoints.FILES:
    path = checkpoints.source(init)
    if not path.exists():
        net, steps = latency_training.fit(init, "ends", ticks=4)
        assert steps == 8192
        demo.save(net, path)
checkpoints.verify_files()
PY
workers=6
"$py" -W error -m "$r.checkpoints" --jobs "$workers" --output "$out/checkpoints.json"
cmp "$out/checkpoints.json" research/round-7/data/checkpoints.json
```

## Learn a way to weight feedback

These 30 estimators use CPU double precision, one PyTorch thread per
process. Each learns on a fixed motion model. An independent rerun
matched the bytes of all 30 weight archives and their training records.
For optional hardware acceleration use a compatible CUDA build of PyTorch.
The measured runs used Python 3.13, NumPy 2.5.5 and PyTorch 2.13.0+cu130.

```sh
uv venv --python "$py" "$out/env"
gpu="$out/env/bin/python"
uv pip install --python "$gpu" torch==2.13.0 numpy==2.5.5
"$gpu" -W error -m unittest lab.tests.test_attention_trust lab.tests.test_attention_accelerated \
    lab.tests.test_attention_power lab.tests.test_attention_density lab.tests.test_attention_width \
    lab.tests.test_attention_twin_data lab.tests.test_attention_twin_loss lab.tests.test_attention_learning
"$gpu" -W error -m "$r.fit"
for item in screen:memory recovery_study:recovery command_study:command-audit
do
  module=${item%:*}
  file=${item#*:}.json
  "$py" -W error -m "$r.$module" --jobs "$workers" --output "$out/$file" || exit 1
  cmp "$out/$file" "research/round-7/data/$file" || exit 1
done
```

The [latency study](latency.md) measures timing separately. Use the
optional training environment for its `fit` command. Wall times and
individual decision timings vary with hardware and system load.

## Train the whole model

The joint-run references compare saved outcomes, body visits
and all parameter arrays against the earlier 80 ms study. Original
and wide networks are refitted for validation if the earlier archives
are absent. The [longer history test](horizon-results.md) contains
per-run timing information. Compare the records after excluding those
durations with `horizon_results.comparable`.

```sh
"$py" -W error -m "$r.motion" --jobs "$workers" --output "$out/motion.json"
cmp "$out/motion.json" research/round-7/data/motion.json
"$py" -W error -m "$r.motion_choice" --check --verify "$out/motion"
"$py" -W error -m "$r.motion_command" --jobs "$workers" --output "$out/motion-command.json"
cmp "$out/motion-command.json" research/round-7/data/motion-command.json
"$py" -W error -m "$r.reached_study" --jobs "$workers" --output "$out/reached-states.json"
cmp "$out/reached-states.json" research/round-7/data/reached-states.json
"$py" -W error -m "$r.horizon" --jobs "$workers" --output "$out/horizon.json"
"$py" -W error -m "$r.horizon_results" --compare "$out/horizon.json" --verify "$out/horizon"
```

Replay the [forecast and choice checks](transfer-audit.md) and
[duplicate sensor test](redundancy.md) using the saved motion and
CPU references.

```sh
"$py" -W error -m "$r.transfer_audit_study" --jobs "$workers" --output "$out/transfer-audit.json"
"$py" -W error -m "$r.redundancy" --jobs "$workers" --output "$out/redundancy.json"
cmp "$out/transfer-audit.json" research/round-7/data/transfer-audit.json
cmp "$out/redundancy.json" research/round-7/data/redundancy.json
```

## Run the GPU comparison

The [design](scale-protocol.md) specifies six training schedules, three
motion predictors and two inference settings. The trainer loads the same
nested examples into GPU memory and captures four graphs, one per layout.
It resets the parameters and Adam buffers after warm-up. It measures
the full 8,192 updates separately from setup. Export and testing use
the same controller code as CPU training.

```sh
"$gpu" -W error -m "$r.scale" --jobs "$workers" --output "$out/scale.json"
```

The local cache holds one archive and training record per fit. Add
`--resume` to reuse completed work after an interruption. Use the
ordinary interpreter and `--evaluate-only` with those archives to
regenerate the visits without training. Different GPU kernels, floating
point order and hardware can change the resulting weights and actions.
The gradient and optimizer tests check agreement on identical inputs.
They do not require a long trajectory on two devices to be identical.

## Check scaling, forecasts and frozen files

The archived [selection](scale.md) is a training comparison. The
[shortlist](gpu-shortlist.md) is a separate choice among files. The
first three checks below expect the original weights, their training
records and data. A local retraining that produces different weights
can still run experiments. Keep the results separate from the archived
decisions. Use `--check` without `--verify` to check the published
calculations directly. The [full timing study](model-latency.md)
explains how to capture its raw samples. The [forecast test](unseen.md)
uses PyTorch on the CPU.

```sh
"$py" -W error -m "$r.scale_choice" --check --verify "$out/scale"
"$py" -W error -m "$r.gpu_files_shortlist" --check --verify "$out/scale"
"$py" -W error -m "$r.unseen_results" --check --verify
"$gpu" -W error -m "$r.unseen" --jobs "$workers" --output "$out/unseen.json"
"$py" -W error -m "$r.gpu_files" --jobs "$workers" --output "$out/gpu-files.json"
cmp "$out/gpu-files.json" research/round-7/data/gpu-files.json
```

To test the selected file alone, the three frozen networks are
included in the repository. This step works before running any
training. Use one available core for latency. Keep the first timed
sample even if repeating a measurement to check system load. The
original comparison used CPU 6.

```sh
"$py" -W error -m "$r.gpu_file_confirm" visits --folder research/round-7 \
    --jobs "$workers" --output "$out/gpu-file-confirm.json"
taskset -c 6 "$py" -W error -m "$r.gpu_file_confirm" timing --folder research/round-7 \
    --output "$out/gpu-file-latency.json"
```

## Change one aspect of training

The [physics](physics-protocol.md), [training time](compute-protocol.md),
[experience volume](volume-protocol.md), [sensor count](density-protocol.md),
[optimizer and paired goals](learning-protocol.md) tests reuse the full
GPU comparison and saved controls. Run only the studies of interest.
Each separates learning from controller evaluation. The time-matched
study uses saved GPU durations to choose update counts. For a new
machine pass `--times "$out/scale"` in both phases to set local
budgets. Rerunning the training phase of `compute` replaces its cached
fits. Use a fresh cache or pass a separate `--folder` if preserving an
earlier run.

```sh
for study in compute physics_study volume density
do
  "$gpu" -W error -m "$r.$study" --train-only || exit 1
  "$py" -W error -m "$r.$study" --evaluate-only --jobs "$workers" || exit 1
done
for study in width twins
do
  "$gpu" -W error -m "$r.learning" "$study" --train-only || exit 1
  "$py" -W error -m "$r.learning" "$study" --evaluate-only --jobs "$workers" || exit 1
done
"$py" -W error -m "$r.width_probe"
"$py" -W error -m "$r.twin_audit" --jobs "$workers"
```

These commands leave new results under `lab/.cache/r7`. They never
replace the published reports. With matching checkpoints, add the
corresponding `--verify` argument to an archived check, for example
`"$py" -m "$r.physics_choice" --check --verify "$out/physics"`. It
compares checkpoint fingerprints, training data and control records.
The volume study also writes `volume-times.json`. Wall times and
peak memory belong to the machine and run that produced them.

## Confirm a preselected training method

Only `scale`, `physics`, `volume` and `width` had a qualifying
nominee. Neither `density` nor `twins` qualified. The runner reads the
selection from the archive and stops if nothing qualified. Each
uses fresh training seeds, eight test starts per fit and twelve
independent fits. The two CPU controls share their weights. The
separate matched GPU control, where present, also trains from scratch.
Each checkpoint file test above uses a different set of seeds.

```sh
study=scale
"$py" -W error -m "$r.transfer_confirm" "$study" cpu --jobs "$workers"
"$gpu" -W error -m "$r.transfer_confirm" "$study" gpu
"$py" -W error -m "$r.transfer_confirm" "$study" evaluate --jobs "$workers" --resume
"$py" -W error -m "$r.confirm_results" "$study" --check --verify "$out/$study-confirm"
```

The last command checks the published report against the local
training records and weight files. It rebuilds each run from the
individual starts and compares every recorded measurement with the
archive. It also regenerates the GPU training examples on the CPU and
checks the data hashes, including the unchanged examples in matched
pairs. It needs the local runs and can take several minutes. Use
`--check` alone to check the published numbers from the archive.

For a separate raw comparison after running the three phases above,
use `cmp "$out/$study-confirm.json" "research/round-7/data/$study-confirm.json"`.
Visit chunks are reusable only with matching weights, controller settings
and simulator starts. A changed software stack may give different
weights even from the same examples.

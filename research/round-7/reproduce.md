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
for report in choice recovery_results command_results reached_results motion_choice motion_command_results horizon_results checkpoint_choice latency
do
  "$py" -W error -m "$r.$report" --check || exit 1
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
"$gpu" -W error -m unittest lab.tests.test_attention_trust lab.tests.test_attention_accelerated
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

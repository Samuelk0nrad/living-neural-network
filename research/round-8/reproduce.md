# Reproduce the comparison

Run from the root of the repository. The archive checks and the live
viewer use the normal CPU environment. The optional training environment
is separate. Training used an RTX 4080 SUPER, Python 3.13.13, NumPy
2.5.5 and PyTorch 2.13.0+cu130.

## Check the published results

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
py=.venv/bin/python
r=lab.continual.decisions
out=lab/.cache/r8
workers=8
for part in development development-decisions fresh fresh-decisions
do
  "$py" -W error -m "$r.results" "$part" --check
done
"$py" -W error -m "$r.stage_results" --check
"$py" -W error -m "$r.generated" report --check
"$py" -W error -m "$r.coverage" report --check
"$py" -W error -m "$r.scoring" report --check
"$py" -W error -m "$r.balance" report --check
"$py" -W error -m "$r.live_files" --check
"$py" -W error -m lab.continual.report --check
"$py" -W error -m lab.continual.offline
```

These commands recover selection from all 270 training records, compare
the predictions and visits with the correct controls, and check the
published tables. The last two also reconstruct [one actual rover
decision](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives)
at both timings for all six files. Open `lab/.cache/living-lab.html`
to see the dashboard without a server. Live simulations need the viewer.

```sh
"$py" -m lab.watch --live-3d --no-browser --port 8770
```

In another terminal at the same root, verify every link in the
[live guide](live.md) with the actual simulation service. Change the
port if necessary.

```sh
.venv/bin/python -W error -m lab.continual.decisions.live_check --port 8770
```

This runs 250 decisions and 5,000 proposals per controller per link.
The six training recipes must agree with the development visits.
The two completed schedules must agree with their archived test visits.
The motion-only checkpoint never entered that contest. The check runs
it separately through the evaluation code and compares both outcomes.
The check also verifies both controllers' exact commands and step
rewards against the evaluation code at all 250 decisions. It inspects
the final choice in every trial. Other sessions are untouched.

## Load the same network before and after goal training

The motion and goal examples in `research/round-8/stages/` use seed 800,
chosen before the fresh runs. They use the same initialization and
the second phase starts from the first file. The first file has
untrained reward weights. Use it for movement, never as evidence of
goal-directed behavior. The third example, Restart, trained on rewards
from the beginning. It shares the optimizer reset with Physics first.

```python
from lab.continual.attention import scale
from lab.continual.decisions import stages, study

plan = stages.nominated()
model = plan.gpu["candidate"][1]
folder = study.FOLDER / "stages"
world = scale.load(folder / f"world-{model}-800.npz", model, "adaptive")
restart = scale.load(folder / f"restart-{model}-800.npz", model, "adaptive")
trained = scale.load(folder / f"physics-{model}-800.npz", model, "adaptive")
stages.physics_check(world, 800, model)
```

The inference loader sets a reward penalty of 0.001 and read-only
weights. For training, `stages.starting_model` copies the arrays into
a fresh trainable network at 0.01 and creates no optimizer state.
Every second phase starts a fresh optimizer. The uninterrupted Joint
reference keeps the original optimizer. The stage report checks all
four of Joint's initial blocks of 1,024 updates against the matched
restart's eight blocks of 512 updates. Each pair of block averages
must agree before the restart.

## Rerun training and evaluations

Use the [Round 7 training setup](../round-7/reproduce.md#learn-a-way-to-weight-feedback)
or make the optional environment in a fresh directory.

```sh
mkdir -p "$out"
uv venv --python "$py" "$out/env"
gpu="$out/env/bin/python"
uv pip install --python "$gpu" torch==2.13.0 numpy==2.5.5
"$gpu" -W error -m unittest lab.tests.test_decision_data lab.tests.test_decision_loss lab.tests.test_decision_pretrain lab.tests.test_decision_scoring lab.tests.test_decision_balance
"$py" -W error -m unittest lab.tests.test_decision_study lab.tests.test_decision_stages lab.tests.test_decision_coverage lab.tests.test_decision_generated lab.tests.test_decision_dashboard
```

## Train just one network in two stages

After setting up the GPU environment above, the following commands
independently run the two stages for initialization 800. The first
command saves a reusable motion model. It receives no rewards. The
second restores that file, starts a new optimizer and learns from
both movement and rewards. The first four environment variables and
`PYTHONPATH` at the top also apply here.

```sh
model=$("$py" -c 'from lab.continual.decisions.stages import nominated; print(nominated().gpu["candidate"][1])')
"$gpu" -m "$r.learn" pretrain --out "$out/one/world"
"$gpu" -m "$r.learn" posttrain --world "$out/one/world/$model-800.npz" --out "$out/one/goals"
```

To start from the published pretraining file, skip the `pretrain` call
and pass `--world "research/round-8/stages/world-$model-800.npz"`.
The original comparison uses the same generated data pool across both
stages. To try a new sample without changing the saved network, run

```sh
"$gpu" -m "$r.learn" posttrain --world "research/round-8/stages/world-$model-800.npz" \
  --data-seed 130000 --out "$out/one/new-goals"
```

This draws fresh trajectories and goals from the same world generator.
It reproduces the first extra post-training run in the
[separate-pool test](reuse.md). Use
`--method pairs`, `soft`, `regret`, `effects` or `zero` to change the
post-training objective. Set `--init` and `--model` consistently in
both phases to train a different network. The output folder contains
weights, a record of the parent, dataset and minibatch order, and
timings. Use a new folder for each run to keep existing files.

For the [reward training test](scoring.md), repeat the second phase
with the same motion file and data. By default `--reward-input joint`
lets the reward loss change the motion model. `detached` blocks this
gradient. `measured` also uses the actual endpoint readings as inputs
to the reward loss. The deployed models always use their forecasts.

```sh
for input in detached measured
do
  "$gpu" -m "$r.learn" posttrain --world "research/round-8/stages/world-$model-800.npz" \
    --reward-input "$input" --out "$out/one/$input"
done
```

## Recreate the full study

For the development decision audit, the unchanged predictors must drive
the original visits. The reports already contain those visits, but this
audit needs the weights. If `lab/.cache/r7/scale` is empty, the following
command recreates just the 54 required original predictors. The data and
optimizer order use the [unchanged control recipe](../round-7/scale-protocol.md).

```sh
"$gpu" -W error - <<'PY'
from lab.continual import file_trials, selection
from lab.continual.attention import motion, physics_choice, scale
from lab.continual.decisions import study

study.gpu()
original = physics_choice.scale_references()
for init in selection.INITS:
    inputs = scale.prepare(init)
    for model in study.MODELS:
        path = motion.checkpoint(scale.OUTPUT, model, init)
        if not path.is_file():
            scale.fit(init, model, scale.OUTPUT, *inputs)
        if file_trials.fingerprint(path) != original["training"][model, init]["sha256"]:
            raise ValueError(f"Different control for {model} at {init}")
        scale.measure(init, model, "adaptive", scale.OUTPUT, resume=True)
PY
```

Use the commands below to run all comparisons. Training shares one GPU.
The `--jobs` option controls CPU simulation workers. The study generates
data once per training seed and trains the five methods over nine
architectures. The stage study reuses the weights, visits and decisions
of Joint from the primary test. Run it in the same fresh directory.
The three additional schedules for [reuse](reuse-protocol.md) run
with the other stages and share the same archive. The first six
checkpoints per initialization use one pool. Only the remaining
three use new examples and the two designated parent files or the
same fresh initialization. The [reward supervision study](scoring-protocol.md)
takes the same motion checkpoints as the first stage and repeats
post-training with two ways of supplying readings to the scorer.
The two final movement models per seed must match exactly. The
[balance study](balance-protocol.md) trains a third variant from
those same physics checkpoints. It computes its two scaling constants
from each seed's actual second-half draws. The local verification
also regenerates the 73,728 development situations that motivated it.
None of these commands overwrites the published records.

```sh
"$gpu" -W error -m "$r.study" --jobs "$workers" --resume
"$py" -W error -m "$r.audit" development --jobs "$workers" --resume
"$gpu" -W error -m "$r.confirm" gpu --resume
"$py" -W error -m "$r.confirm" cpu --jobs "$workers"
"$py" -W error -m "$r.confirm" evaluate --jobs "$workers" --resume
"$py" -W error -m "$r.audit" fresh --jobs "$workers" --resume
"$gpu" -W error -m "$r.stages" gpu --resume
"$py" -W error -m "$r.stages" evaluate --jobs "$workers" --resume
"$py" -W error -m "$r.stages" audit --jobs "$workers" --resume
"$py" -W error -m "$r.generated" run --jobs "$workers" --resume
"$gpu" -W error -m "$r.coverage" gpu --resume
"$gpu" -W error -m "$r.scoring" gpu --resume
"$gpu" -W error -m "$r.balance" gpu --resume
"$py" -W error -m "$r.coverage" evaluate --jobs "$workers" --resume
"$py" -W error -m "$r.scoring" evaluate --jobs "$workers" --resume
"$py" -W error -m "$r.balance" evaluate --jobs "$workers" --resume
"$py" -W error -m "$r.coverage" audit --jobs "$workers" --resume
"$py" -W error -m "$r.scoring" audit --jobs "$workers" --resume
"$py" -W error -m "$r.balance" audit --jobs "$workers" --resume
```

`--resume` reuses files in the local cache. For a different training
design use a new directory. The fresh and staged commands read the
**published** nomination even when a rerun of development would choose
differently. This keeps the question fixed.

## Check a local rerun

The full match below checks the exact checkpoints, regenerated samples
and per-start measurements. Use it with the original caches including
the original hardware timings. Wall times are measured separately in
each run. They will differ on a new run. New software or hardware can
also change weights or choices. For those runs compare the results
separately instead of replacing a published result to make a check pass.

```sh
for part in development development-decisions fresh fresh-decisions
do
  "$py" -W error -m "$r.results" "$part" --check --verify "$out/${part%-decisions}"
done
"$py" -W error -m "$r.stage_results" --check --verify "$out/fresh"
"$py" -W error -m "$r.generated" report --check --verify "$out/fresh"
"$py" -W error -m "$r.coverage" report --check --verify "$out/fresh"
"$py" -W error -m "$r.scoring" report --check --verify "$out/fresh"
"$py" -W error -m "$r.balance" report --check --verify "$out/fresh"
"$py" -W error -m "$r.live_files" --check --verify "$out/development"
```

The original archives are [development](data/development.json),
[development choices](data/development-decisions.json),
[fresh visits](data/fresh.json), [fresh choices](data/fresh-decisions.json),
[additional stages](data/stages.json), [stage choices](data/stages-decisions.json),
[new generated worlds](data/generated.json), [coverage visits](data/coverage.json),
[coverage choices](data/coverage-decisions.json), [scoring visits](data/scoring.json),
[scoring choices](data/scoring-decisions.json), [balance visits](data/balance.json)
and [balance choices](data/balance-decisions.json). Follow-up archives
store only the additional runs. Join them with the fresh archive
using `stage_results.validate` or `coverage.validate`. Both
`scoring.validate` and `balance.validate` check the new files against
the fresh and stage archives.
The reproduction checks include failed comparisons, falls and crashes.

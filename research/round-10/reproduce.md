# Reproduce Round 10

[Findings](README.md) · [Study design](protocol.md) · [Training budgets](training.md) · [Independent checks](audit.md) · [Live 3D](live.md)

Run these blocks in Bash from the repository root. Start with the small CPU checks. Refitting or generating simulator histories requires the separate training environment. The study used Python 3.13.13, NumPy 2.5.5, PyTorch 2.13.0+cu130 and an NVIDIA GeForce RTX 4080 SUPER. The ordinary controller and the portable results reader use NumPy.

## Inspect a real model without training

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
py=.venv/bin/python
r=lab.continual.trust

"$py" -W error -m "$r.portable" --init 1000 --case relative-regret --body cartpole
"$py" -W error -m "$r.portable" --init 1020 --case rank --body arm --condition delayed
"$py" -W error -m "$r.live_files" --visits
"$py" -W error -m "$r.installed" --check --live
```

The first two commands reconstruct a controller, run 250 decisions with 5,000 proposals and compare every saved summary field to that visit. Use `--seed` to select any of the eight simulator starts assigned to the chosen fit. The next two commands replay both sides of the ten study links and the six installed-file checks, including the actual Live 3D controller code. Neither requires a running server.

To check a running project viewer as well, run `.venv/bin/python -W error -m lab.continual.trust.live_check --port 8770` in another shell with the same environment variables. This checks the served dashboard, scripts and notes. Over a separate WebSocket it reproduces the ten guide links, verifies every issued command and reported reward against a new simulation using the archive weights, checks 3D pose counts and inspects the final action. It leaves existing tabs alone.

The first group uses fits 1000–1011 with starts 170000–170095, the repeat uses 1020–1031 with starts 180000–180095. Fit position `j` receives the eight consecutive starts beginning at the group’s first start plus `8 * j`. The installed files use 190000–190095. Those last starts compare fixed weights and give no further training-seed evidence.

To load one of the fitted models in Python, use the same path as the portable replay.

```python
from lab.continual.trust import portable

controller, fingerprint = portable.load(1000, "relative-regret")
print(fingerprint)
```

## Recompute the published findings on a CPU

Use the variables from the first block. The archive checks work in a checkout with no local training cache. The first command checks file contents against the study manifest. The analytical checks also cross-reference architecture, split, checkpoint, simulation and scorer identities.

```sh
(cd research/round-10/data && sha256sum --check SHA256SUMS)
"$py" -W error -m "$r.analysis" --check
"$py" -W error -m "$r.notes" --check
"$py" -W error -m "$r.selectivity" --check
"$py" -W error -m "$r.share" --check
"$py" -W error -m "$r.twins"
"$py" -W error -m "$r.paired_training" --check
"$py" -W error -m "$r.reliability" check
"$py" -W error -m "$r.recovery" --check
"$py" -W error -m "$r.timing" --check --visits
"$py" -W error -m unittest discover -s lab/tests -p 'test_trust*.py'
"$py" -W error -m unittest lab.tests.test_live_trust
"$py" -W error -m lab.continual.report --check
"$py" -W error -m lab.continual.offline
node --test lab/tests/*.mjs
```

Tests that exercise the optional training code skip themselves in a NumPy-only environment. The HTML export is `lab/.cache/living-lab.html`. It includes the saved measurements and notes. To simulate a new visit interactively, run `.venv/bin/python -m lab.watch --live-3d --no-browser --port 8770` and use the [study](http://127.0.0.1:8770/dashboard.html#research?group=trust) or [viewer examples](live.md). Restarting the simulation clears its short-term state.

## What we verified on 22 December 2026

- **Whole visits.** The [archive tests](../../lab/tests/test_trust_archive.py) counted 92,928 visits in the first group and 25,344 in the repeat. This covers 11 bodies, four timing conditions, 96 starts and 22 or six controllers. Each visit contains 250 decisions and 5,000 proposals. A separate calculation using the individual rows reproduced the dashboard’s main reward means, reversal scores and paired win counts. The many visits share just 12 independent fit blocks in each group.
- **Independent replays.** The [report quality](reliability.md) and [autonomous recovery](recovery.md) reruns matched the archived numerical digests. The running viewer served the archived dashboard, scripts and 29 study notes, including the preceding literature review. A new WebSocket session matched the issued command and returned reward at every step on both sides of all ten links.
- **Clean copy.** We copied the repository files to an empty directory without a training cache or a local virtual environment. Using the existing CPU interpreter, we verified the 32 manifest entries, ran the two CPU blocks above after environment setup and regenerated the offline dashboard. The result matched the working copy byte for byte. This checks the published numbers, notes and viewer files. It does not repeat the full neural network training run.

## What is in the archive?

The [data directory](data/) contains the inputs for the calculations as well as derived tables. Gzipped JSON is ordinary UTF-8 JSON. Load the NPZ files with `allow_pickle=False`. Files with the `repeat-` prefix refer only to the 12 fresh fits.

| Files | Contents and limits |
| --- | --- |
| `bases.npz` | All 36 base networks, including the separate Fit cross models. Each key begins with fit and role. |
| `training.json.gz`, `weights.npz` | Training settings, source and stream digests, example counts, minibatch fingerprints, timing and the numeric scorer weights. The first study includes tuning grids, replanning metadata and the development diversity pilots. |
| `decisions.npz` | The completed 16-row histories, current menus, measured two-command returns, failures and frozen driver choices. Fit cross choices are present only for the first group. Row order is fit, mechanism, delay, start, checkpoint. The mask distinguishes real commands from padding. |
| `visits.json.gz` | Individual controller-driven scores and failures, grouped by method and fit. The simulator can regenerate each trajectory. |
| `stress.json.gz` | Paired cable coverage, draw and rollout hashes, and aggregates by fit, event, delay and layout. The full command-by-command traces stay in the local simulation cache. |
| `results.json.gz`, `dashboard.json` | Derived statistics and compact dashboard data. Recompute from the preceding sources and the paired tests. |
| `twins.json.gz`, `paired-training.json.gz` | Matched goal tests and the small pilot that also paired examples during training. These preserve per-fit measurements, settings and digests. |
| `reliability.npz` | Extra matched control weights, alternative true outcomes, decision indices for both evidence assignments and input digests. |
| `recovery.npz` | Per-path records of independent control under changing report quality. See [the experiment](recovery.md) for the recorded fields. |
| `share.json.gz`, `selectivity.json.gz` | Forecast-sharing and selective reversion checks with separate fit-level measurements. |
| `timing.json.gz`, `installed.json.gz` | CPU timings and the direct comparison of three installed files, including menu and action fingerprints. |
| [Viewer weights](live/) | The ten numeric files needed to run ten preset configurations independently of the research archive. |

The archive supports statistical reanalysis and exact checks of individual saved visits. It omits generated training tensors, most full trajectories, and optimizer state. To independently reconstruct the missing inputs, generate them from the seeds below. The simulator uses true reward to score branches, while the policy receives only the scheduled report.

## Rebuild the training environment

The remaining blocks recompute experiments. Use a disposable checkout if intending to replace any archived files. `--resume` accepts matching local records. Remove that option to retrain where supported. The first group writes under `lab/.cache/r10` and the replication under its `repeat` subdirectory. Development bases use the earlier `lab/.cache/r9/replication` path.

```sh
workers=8
uv venv --python "$py" lab/.cache/r10/env
gpu=lab/.cache/r10/env/bin/python
uv pip install --python "$gpu" torch==2.13.0 numpy==2.5.5
"$gpu" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

Use as many CPU workers as the machine can sustain with one math thread each. The commands below run sequentially for clarity. Separate training streams and visit shards can run concurrently. Changing library builds, floating-point reductions or hardware can change fitted parameters and decisions near a tie. A digest mismatch must be investigated before combining records. The checks intentionally fail when a source identity changes.

One cable job and the repeat visit pool were interrupted during collection. Both resumed from their validated shards. For the repeat visit pool, 245 of 480 non-baseline start groups had completed before the restart. The 96 Original groups were collected separately. Publication checks every expected fit, controller, start and condition, including the failures.

### Pilots

```sh
"$gpu" -W error -m lab.continual.adaptation.study train --cohort replication --cases original --inits {980..987} --resume
"$gpu" -W error -m "$r.generate" --inits {980..983} --splits train dev --resume
"$gpu" -W error -m "$r.generate" --inits 980 --splits mini --resume
"$gpu" -W error -m "$r.diversity"
```

Fits 980–981 are exploratory. Each of the [forecast switch](switch.md), [sequence](sequence.md) and [relative ranking](relative.md) notes includes its pilot script. Fits 982–983 test [example weighting](balance-pilot.md). Fits 984–985 test [data diversity](diversity.md) and are included in the first training archive. Fits 986–987 test [training with paired goals](paired-training.md). Their commands appear below. None enters the two groups of 12.

### First group of 12 independent fits

```sh
"$gpu" -W error -m "$r.spec" --resume
"$gpu" -W error -m "$r.generate" --inits {1000..1011} --splits post tune --resume
"$gpu" -W error -m "$r.horizon" --resume
"$gpu" -W error -m "$r.fit" --resume
"$gpu" -W error -m "$r.fit" --cases switch-replan2 switch-replan10 --resume

read -r -a cases <<< "$("$py" -c 'from lab.continual.trust.choices import ALL; print(" ".join(ALL))')"
"$py" -W error -m "$r.visits" --cases "${cases[@]}" --jobs "$workers" --resume
"$py" -W error -m "$r.common" --jobs "$workers" --resume
"$gpu" -W error -m "$r.stress" --resume
```

The generated post-training and tuning splits contain 65,536 and 16,384 menus per fit. Only the two replanning variants consume the extra continuation labels. Run the Original visits before collecting common histories. Collection checks that the driver’s return and failures coincide with its own complete visits.

### Independent group and data interventions

```sh
"$gpu" -W error -m "$r.replication" base --resume
"$gpu" -W error -m "$r.replication" fit --resume
"$py" -W error -m "$r.replication" visits --jobs "$workers" --resume
"$py" -W error -m "$r.replication" common --jobs "$workers" --resume
"$gpu" -W error -m "$r.stress" --repeat --resume
```

### Publish research files from the local cache

The following commands replace the named study assets. The frozen viewer files are independently fingerprinted. A different training run cannot silently replace a preset.

```sh
"$py" -W error -m "$r.archive" training visits stress repeat-training repeat-visits repeat-stress
"$py" -W error -m "$r.portable" --publish
"$py" -W error -m "$r.live_files" --copy lab/.cache/r10 --visits
"$py" -W error -m "$r.installed" --run --jobs "$workers" --resume
"$py" -W error -m "$r.installed" --publish
"$gpu" -W error -m "$r.twins" --publish --resume
"$gpu" -W error -m "$r.paired_training" --run
"$py" -W error -m "$r.paired_training" --publish
"$gpu" -W error -m "$r.reliability" train --resume
"$gpu" -W error -m "$r.reliability" simulate --resume
"$py" -W error -m "$r.reliability" publish
"$gpu" -W error -m "$r.recovery" --publish
"$py" -W error -m "$r.share" --tune
"$py" -W error -m "$r.share" --publish
"$py" -W error -m "$r.analysis"
"$py" -W error -m "$r.selectivity"
"$py" -W error -m "$r.notes"
"$py" -W error -m lab.continual.report
"$py" -W error -m lab.continual.offline
```

For a strict repeat of the intervention, run `train` and `simulate` without `--resume`, then `"$py" -m "$r.reliability" compare`. This compares the full numerical digest with the archive before changing any published file. For a strict repeat of the autonomous visits, use `"$gpu" -m "$r.recovery" --compare` after the reliability archive is available.

### Timing and integrity

The [timing study](timing.md) uses the fitted models in the local training cache. Use an available CPU in place of logical core 6 if necessary. Collect the first sample during concurrent simulation and the second after stopping the other jobs. The CPU load and operating system schedule affect elapsed times.

```sh
taskset -c 6 "$py" -W error -m "$r.timing" --collect busy
taskset -c 6 "$py" -W error -m "$r.timing" --collect repeat
"$py" -W error -m "$r.timing" --publish busy repeat
"$py" -W error -m "$r.timing" --check --visits
```

After reviewing a newly generated archive, update its file manifest with `(cd research/round-10/data && LC_ALL=C sha256sum *.json *.json.gz *.npz ../live/*.npz > SHA256SUMS)`. The manifest checks the exact published bytes. Timestamps, compression and wall times can differ on a rerun even when the underlying decisions agree.

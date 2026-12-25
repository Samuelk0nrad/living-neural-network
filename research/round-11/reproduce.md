# Reproduce Round 11

[Findings](README.md) · [Study design](protocol.md) · [Checks and limits](audit.md) · [Live examples](live.md)

Run these blocks in Bash from the repository root. Start with the portable CPU path. It reads the stored proposal weights and the frozen [Round 10](../round-10/reproduce.md) predictors. A local training cache is optional. Use the same thread settings for all commands, including the viewer service.

## Replay actual visits

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
py=.venv/bin/python
r=lab.continual.proposals
"$py" -W error -m "$r.live_files"
"$py" -W error -m "$r.replay" --case hybrid-utility --init 1020 --body quad --condition trials
"$py" -W error -m "$r.replay" --study followup --case hold-direct-select --init 1020 --body arm --condition delayed
"$py" -W error -m "$r.live_check"
```

Each replay runs 250 decisions and compares the recorded summary fields for that method, start, body and timing. For fit number `1020 + j` with `0 ≤ j < 12`, use one of eight consecutive seeds beginning at `210000 + 8*j` for the main and budget studies or `230000 + 8*j` for the follow-up. Omit `--seed` to use the first. The live check runs both sides of all eight saved comparisons and checks the proposed commands, chosen actions, resulting rewards and poses against a separate simulation. It also checks the alternative commands on the final decision.

## Check the archive and rebuild the offline dashboard

Keep the variables from the first block. The contents of the manifest are relative to the study folder. The numerical chapters are regenerated in memory and checked against the stored text. This path uses no training datasets or GPU.

```sh
(cd research/round-11 && sha256sum --check data/SHA256SUMS)
for m in direct_study direct_scale headroom paired cable rerank selection horizon budget followup timing
do
  "$py" -W error -m "$r.$m"
done
for m in refine_audit hybrid_pilot hybrid_swaps hybrid_scale axes visits reports
do
  "$py" -W error -m "$r.$m" --check
done
"$py" -W error -m "$r.replay" --sample
"$py" -W error -m "$r.axes" --replay 1020 230000 16
"$py" -W error -m lab.continual.report --check
"$py" -W error -m lab.continual.offline
"$py" -W error -m unittest discover -s lab/tests -p 'test_proposals*.py'
"$py" -W error -m unittest lab.tests.test_live_proposals
node --test lab/tests/*.mjs
```

The sample runs one 20-second visit for each of the 9 primary policies and controls, 6 budget variants and 12 follow-up variants. It varies the body, seed and timing. The offline output is `lab/.cache/living-lab.html`. Use a recent Node.js for the dashboard tests. Tests of optional training operations skip when PyTorch is absent. For the entire Python suite use `"$py" -W error -m unittest discover -s lab/tests`.

For live inference start `.venv/bin/python -m lab.watch --live-3d --no-browser --port 8770`. Open the [comparison dashboard](http://127.0.0.1:8770/dashboard.html#research?group=proposals) or any [viewer example](live.md). In a second shell with the same thread settings, run `.venv/bin/python -W error -m lab.continual.proposals.live_check --port 8770` to check the served files, notes and the eight comparisons over WebSockets. The viewer itself loads only the numeric weights under `live`. The independent checks additionally read the saved evidence under `data`.

## Repeat the learning experiments

We used Python 3.13.13, NumPy 2.5.5, PyTorch 2.13.0+cu130 and a GeForce RTX 4080 SUPER. The exact numerical comparisons are for this stack. A different device, math library, driver or thread count can change floating-point results. Timing will vary even on this machine. The separate training environment keeps CUDA out of the viewer.

```sh
uv venv --python "$py" lab/.cache/r11/env
gpu=lab/.cache/r11/env/bin/python
uv pip install --python "$gpu" torch==2.13.0 numpy==2.5.5
"$gpu" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

Regenerate the two pilot datasets. A development set is measured directly by each evaluation. The scale studies share the larger training sets. The comparison commands below leave the published results in place.

```sh
"$gpu" -W error -m "$r.dataset" --inits {1000..1004} --splits pilot
"$gpu" -W error -m "$r.dataset" --inits {1001..1004} --splits train
for m in direct_study direct_scale
do
  "$gpu" -W error -m "$r.$m" --run --compare
done
for m in refine_audit hybrid_pilot hybrid_swaps hybrid_scale
do
  "$gpu" -W error -m "$r.$m" --compare
done
```

Recreate the main states and replay all 144 generator and decision-rule fits. The first 48 learn the direct and hybrid methods and their history controls. The next 48 change how commands are ranked. The last 48 change the horizon of the reward labels. The cable check runs all 110,592 visits again. Omit `--resume` when you need an independent regeneration from the seeds.

```sh
"$gpu" -W error -m "$r.dataset" --inits {1020..1031} --splits train
"$gpu" -W error -m "$r.fit" --replay
"$gpu" -W error -m "$r.rerank" --replay
"$gpu" -W error -m "$r.horizon" --replay
"$gpu" -W error -m "$r.cable" --compare
"$py" -W error -m "$r.selection" --compare --jobs 6
```

To produce replacement files in a disposable copy, run `fit` without `--replay`, replace `--replay` with `--train` for `rerank` and `horizon`, and use `--collect` for `cable` and `selection`. The [direct](direct.md), [refinement](refine.md), [hybrid](hybrid.md) and [independent sliders](axes.md) pages describe the separate diagnostic archives.

## Collect new measurements

These commands write data. Use a separate copy when comparing against the original. The cached units under `lab/.cache/r11` support interruption. Use `--resume` only within a run with unchanged code and settings. The job counts below can be reduced. Each worker uses a single BLAS thread.

```sh
"$py" -W error -m "$r.headroom" --run --jobs 6
"$py" -W error -m "$r.visits" --jobs 20 --resume
"$py" -W error -m "$r.visits" --publish
"$py" -W error -m "$r.paired" --collect --publish --jobs 6 --resume
"$py" -W error -m "$r.budget" --collect --resume --jobs 8
"$py" -W error -m "$r.followup" --collect --resume --jobs 18
```

For timing, choose one available logical CPU. Collect the first pass during concurrent experiments and repeat after they finish. Preserve both measurements. The original measurements used logical CPU 4. In the first command run the timer in another terminal while the longer collection above is active.

```sh
taskset -c 4 "$py" -W error -m "$r.timing" --collect busy
taskset -c 4 "$py" -W error -m "$r.timing" --collect repeat --publish
"$py" -W error -m "$r.live_files" --install
"$py" -W error -m "$r.reports"
"$py" -W error -m lab.continual.report
"$py" -W error -m lab.continual.offline
```

Inspect changed numbers before updating the interpretation. The manifest covers every file under `data` and `live` except the manifest itself. Refresh it only after reviewing a new archive.

```sh
(cd research/round-11 && find data live -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > data/SHA256SUMS)
```

# Does longer physics pretraining improve local control?

[Original physics study](pretraining-design.md) · [Scaling study](capacity-design.md) · [Round 12](README.md)

Registered on 26 December 2026 before fitting these continuations or measuring these starts. The earlier scaling study lengthened physics, goal and online practice together. Here we change only the physics budget. We reuse eight existing pairs of training seeds, so the new evidence concerns this training comparison on fresh simulator starts. It does not provide eight more independent replications of the earlier study.

## Training

Use every fit from **1240 through 1247**. Keep the shared recurrent controller at width 128 with 101,640 parameters. Use the same initialization seed and physics stream within each pair. The physics stage uses random commands and prediction losses, 256 lives of 48 steps per update and a cosine learning rate starting at 0.0014.

| Condition | Physics updates | Goal updates | Online updates |
| --- | ---: | ---: | ---: |
| Short | 2,048 | 6,144 | 3,072 |
| Long | 8,192 | 6,144 | 3,072 |

The short physics parent is the original `models/physics-{i}-2048.npz`. Its existing goal endpoint, `models/physics-{i}-8192.npz`, already includes 6,144 goal updates. Reuse that endpoint and `models/post-physics-{i}.npz` in place. The long parent is **only** `capacity/models/longer-{i}-physics.npz` at 8,192 prediction updates. Discard the longer goal and online schedules from the scaling study. Check the original file hashes against the source lists in its trials and verify the recipes, steps, histories and predecessor identities.

For both conditions use a fresh AdamW optimizer at each boundary, the same clipping limit of 0.5 and a new cosine schedule over each complete stage. Goal practice uses `cohort.recipe("base", i)`, 256 lives of 48 steps, initial rate 0.0014 and stream `i`. Online practice uses `post.schedule(i)`, 80 lives of 64 steps, initial rate 0.0007 and stream `i + 200`. The trainer resets each stream after graph warmup. Paired worlds, disturbances and random inputs match by construction. Commands, visited states and feedback can diverge. More physics changes the number of generated examples, optimizer steps and length of the physics cosine together.

## Check the archived control before training

On CUDA, replay the first 512 goal updates from the short physics parent of fit 1240 in a temporary directory. Keep the full 6,144-update cosine. Check the cached step-2,560 reference against its registered SHA-256 and the archived goal history. Require byte-identical values in all four weight arrays and the six reported metrics. The restarted report has local step 512. The original report has cumulative step 2,560. This check covers the first goal interval only.

If that check fails, stop before training the new arm or opening the starts. Investigate the discrepancy. If exact reproduction proves infeasible, a separate matched control would refit **both** continuations from the original physics parents under one fixed execution environment, with the same recipes and paired streams for all eight fits. Record that change before running it. Do not mix archived and refitted controls.

## Visits and decision

Assign starts **2210000–2210063** in consecutive groups of eight. Fit `i` starts at `2210000 + 8 × (i − 1240)`. Run each final controller with fresh memory on the same initial worlds and wiring at 0 and 40 ms motor delay. Each 20-second visit uses 1,000 native 20 ms physics ticks and two fresh readings and commands per 80 ms cycle. Force both calls for all 250 cycles. Keep the standard price input of 0.25 and score physical reward. Freeze weights throughout. Save the eight standard per-visit fields and replay every value exactly.

The primary score is mean reward over polar, arm, raw drone, cartpole, tracker, quad and rover, weighting bodies, delays and starts equally within each fit. Subtract Short from Long within fit. Average the eight paired differences and report all eight. Use a two-sided percentile interval from 20,000 resamples of eight paired fits with replacement, using NumPy `default_rng(2210064)`. Require **all four** conditions.

1. At least seven of eight differences are strictly positive. Ties count toward the denominator.
2. The mean gain is at least 0.01.
3. The 2.5th percentile of the resampled means is strictly positive.
4. For each of raw drone, cartpole and quad, total failures summed over fits, delays and starts do not increase. Fewer failures on one body cannot compensate for more on another.

Report the four additional bodies (tray, crane, tanks and wheel) separately, plus reward by body and delay and failure counts by delay. These are descriptive. Finish all eight pairs regardless of interim performance. There is no checkpoint selection, hidden evaluation or deployment decision.

## Reproduction

From the repository root use the [Round 12 environments](reproduce.md). The CUDA check alone needs the original cache file `lab/.cache/r12/fits/physics-1240/step-2560.npz`. It never writes to the original training folders.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
module=lab.continual.loop.pretrain_scale
lab/.cache/r7/env/bin/python -u -m "$module" --verify &&
  lab/.cache/r7/env/bin/python -u -m "$module" --train --resume &&
  .venv/bin/python -m "$module" --evaluate --resume --jobs 4 &&
  .venv/bin/python -m "$module" --replay --jobs 4
```

Use `--fits 1240 1241` or another subset to divide the work. Recovery state stays in `lab/.cache/r12/fits`. Save only the long arm’s new goal and online endpoints in `pretrain-scale/models` and one paired file per fit in `pretrain-scale/trials`. Evaluation, replay and reporting use portable files only. Replay reads the recorded measurements without overwriting them.

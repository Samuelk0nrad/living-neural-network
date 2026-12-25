# Reproduce Round 12

[Overview](README.md) · [Architecture](architecture.md) · [Independent results](results.md) · [Live examples](live.md)

Run these Bash commands from the repository root. Start with the portable CPU path. It reads NumPy weights and recorded arrays without the training environment. The model inputs exclude simulator state and the outcomes of rejected actions. Private copies of the world are used in training and in specific diagnostic tests.

## Validate the saved experiment

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
py=.venv/bin/python
r=lab.continual.loop
"$py" -W error -m "$r.report"
"$py" -W error -m "$r.interference"
"$py" -W error -m "$r.lookback"
"$py" -W error -m "$r.timing" --replay
```

The report command validates checkpoint provenance and measurement identities. It recomputes paired differences, confidence intervals, Holm tests, the safety comparison, diagnostic baselines and pilot tables. It checks the derived notes and the Round 12 dashboard field by field. The timing command replays all measured layouts and schedules. A timing replay verifies physical outcomes and the calls made. Durations vary with hardware and load.

```sh
"$py" -W error -m "$r.development" --replay recall --folder lab/.cache/r12/quick --jobs 3
"$py" -W error -m lab.continual.report --check
"$py" -W error -m lab.continual.offline
"$py" -W error -m unittest discover -s lab/tests -p 'test_loop*.py'
node --test lab/tests/test_dashboard.mjs
```

The offline dashboard is written to `lab/.cache/living-lab.html`. Use a recent Node.js. Training tests skip in the lightweight environment. The fixed-history memory replay uses the archived pilot weights. It checks the paired goal cues and real motion under an interruption, independently of the original training cache.

## Read the archive

* `models/index.json` tracks the direct, single and stream checkpoints. The pretraining and online files contain their own training schedules and predecessor hashes. `data/manifest.json` covers the paired checkpoints, study arrays, time samples and development index. `development/index.json` identifies pilot and width checkpoints, their schedules, source checkpoints and trial arrays.
* `data/evidence.json` contains aggregate results including paired training-block differences. In `data/*.npz`, read the named axes before indexing values. The native control score is the mean reward over 20 seconds. The starts are matched by training block, simulator, motor lag and wiring. The three original studies use 400000, 410000 and 420000 as their starting offsets. The allocation study uses 450000. The timing archive covers three starts per layout beginning at 445000. The [goal study](utility-design.md) starts at 460000 and uses independent cables beginning at 461000. Its primary score covers ten seconds after a hidden goal change.
* `development/trials` contains the exploratory interventions and trajectories summarized in [the pilot tables](measurements.md). Checkpoint file names end in the saved update step. The schedule can run longer than an intermediate snapshot. The development index includes the exact arguments for each comparison. File paths in early archives may point to a local training cache. The portable loader resolves the pilot name and step against the archived files.
* `data/latency.json.gz` stores phase samples in nanoseconds. The CPU timing test includes a prospective immediate command time and the work attributed to each packet. It also measures how long the synchronous simulation actually holds the next measurement before computing a command.

On 25 December, after the timing rehearsal and before the recorded timings, we added the exact Long Mixed and Long Changing viewer files. We shuffle all twelve controllers within each of four layouts and three starts, then replay all 144 visits independently. A timed visit has 250 intervals of 80 ms. Both additional files take every available 40 ms packet. Comparisons exclude network transport and rendering.

## Re-simulate the paired studies

This is much slower than checking the saved evidence. The first command is a manageable subset. The second completes the primary, allocation and goal replays and compares every recorded field. Those commands share an isolated folder under `lab/.cache/r12/replays`. Use a new name to force a fresh run. The additional experiments have their own replay commands. The ordinary report and live model files stay untouched.

```sh
"$py" -W error -m "$r.replay" --name fresh --fits 1240 --jobs 8
"$py" -W error -m "$r.replay" --name fresh --jobs 8
"$py" -W error -m "$r.request_value" --replay --jobs 8
"$py" -W error -m "$r.between" --replay --jobs 8
"$py" -W error -m "$r.opportunity" --replay --jobs 8
"$py" -W error -m "$r.spare_exchange" --replay --jobs 8
"$py" -W error -m "$r.private_timing" --replay --jobs 8
"$py" -W error -m "$r.silent_value" --replay --jobs 6
"$py" -W error -m "$r.depth_return" --replay --jobs 6
"$py" -W error -m "$r.lasting" --replay --jobs 6
"$py" -W error -m "$r.temporal" --replay --jobs 6
"$py" -W error -m "$r.duration" --replay --jobs 6
"$py" -W error -m "$r.duration" --replay --jobs 6 --frequency
"$py" -W error -m "$r.warm_eval" --replay --jobs 6
"$py" -W error -m "$r.coverage_eval" --replay --jobs 6
"$py" -W error -m "$r.coverage_eval" --refinement --replay --jobs 6
"$py" -W error -m "$r.flight" --refinement --replay --jobs 4
"$py" -W error -m "$r.coverage_curves" --replay --jobs 4
"$py" -W error -m "$r.device_effects" --replay --jobs 2
"$py" -W error -m "$r.batch_scale" --replay --jobs 2
"$py" -W error -m "$r.flight_budget_eval" --replay --jobs 4
"$py" -W error -m "$r.long_wiring" --replay --jobs 3
"$py" -W error -m "$r.rover_history" --replay --jobs 4
"$py" -W error -m "$r.wiring_reset" --replay --jobs 4
"$py" -W error -m "$r.state_distance" --replay --jobs 2
"$py" -W error -m "$r.coverage_eval" --recovery --replay --jobs 6
"$py" -W error -m "$r.flight" --recovery --replay --jobs 4
"$py" -W error -m "$r.coverage_eval" --batching --replay --jobs 6
"$py" -W error -m "$r.flight" --batching --replay --jobs 4
"$py" -W error -m "$r.coverage_eval" --changing --replay --jobs 6
"$py" -W error -m "$r.flight" --changing --replay --jobs 4
"$py" -W error -m "$r.change_starts" --replay --jobs 4
"$py" -W error -m "$r.blind_panel" --replay --jobs 6
"$py" -W error -m "$r.demo_selection" --verify
"$py" -W error -m "$r.demo_trials" --development reference original reordered persistent long_1240 long_1241 long_1242 long_1243 --replay --jobs 3
"$py" -W error -m "$r.demo_trials" --rehearsal --replay --jobs 3
"$py" -W error -m "$r.demo_blind" --replay --jobs 3
"$py" -W error -m "$r.flight" --replay --jobs 4
"$py" -W error -m "$r.motor_noise" --replay --jobs 8
"$py" -W error -m "$r.numerics" --replay --jobs 8
"$py" -W error -m "$r.equal" --replay --jobs 8
"$py" -W error -m "$r.response_learning" --replay --jobs 8
"$py" -W error -m "$r.capacity" --replay --jobs 8
"$py" -W error -m "$r.cadence" --replay --jobs 8
"$py" -W error -m "$r.refit" --replay --jobs 8
"$py" -W error -m "$r.exposure" --replay --jobs 8
"$py" -W error -m "$r.lifetime_eval" --replay --jobs 10
"$py" -W error -m "$r.history_probe" --replay --jobs 8
"$py" -W error -m "$r.volatility" --replay --jobs 8
"$py" -W error -m "$r.purposes" --replay --jobs 8
"$py" -W error -m "$r.teaching" --replay --jobs 6
series=$("$py" -c 'from lab.continual.loop.consequence import SERIES; print(*SERIES)')
for group in $series; do
  "$py" -W error -m "$r.consequence" --series "$group" --replay --parts native wiring preference --jobs 8
done
for group in capacity $series; do
  "$py" -W error -m "$r.followthrough" --series "$group" --replay --jobs 8
done
"$py" -W error -m "$r.installed" --replay --jobs 8
"$py" -W error -m "$r.duration_fixed" --replay --jobs 8
"$py" -W error -m "$r.frequency_fixed" --replay --jobs 8
"$py" -W error -m "$r.physical_fixed" --replay --jobs 6
"$py" -W error -m "$r.endurance" --replay --jobs 8
"$py" -W error -m "$r.motor_strength" --replay --jobs 6
```

Use `--part control` for the original three studies, `--part timing` for the allocation and schedule exchange tests or `--part goals` for the hidden goal study. The replay interface uses block numbers 1240–1251 throughout. For example, `--part goals --fits 1240` selects independent parent 201260. The utility program itself expects the actual parent numbers 201260–201271. Each 20-second visit has 250 intervals of 80 ms. A full-rate controller can act twice in each interval. Exact schedules, file identities and labels must agree. Floating-point comparisons use an absolute tolerance of 1e-8 with no relative tolerance. Running on another numerical stack can yield different trajectories.

[Shortlist errors](shortlist-design.md) and [self-estimation](assessment-design.md) are derived from the same complete action trials. Rebuilding the report checks them against the original action measurements. The [purpose comparison](purposes-design.md) uses the goal study's original fit numbers. The [one-step teaching test](teaching-design.md) uses 1240–1251. First [set up the training environment and the gpu variable](#train-from-scratch-or-replay-every-development-test). The first two commands repeat the teaching and horizon optimizers on three CPU workers and check the temporary copies. The next three replay the [local motor derivatives](actor-design.md), [duration effects](time-credit-design.md) and [request gradients](depth-audit-design.md). The next two commands check every 2.56-second prefix, the continued visits in the [same training worlds](practice-length-design.md) and the [later reading intervention](later-readings.md). The final two repeat the order and fall diagnostics on CPU. These commands preserve the saved models.

```sh
"$gpu" -u -m "$r.teaching" --retrain --jobs 3
CUDA_VISIBLE_DEVICES="" "$gpu" -u -m "$r.temporal" --retrain --jobs 3
"$gpu" -u -m "$r.actor_credit" --replay --jobs 2
"$gpu" -u -m "$r.time_credit" --replay --jobs 2
"$gpu" -u -m "$r.depth_audit" --replay --jobs 2
"$gpu" -u -m "$r.practice_length" --replay
"$gpu" -u -m "$r.later_readings" --replay
"$gpu" -u -m "$r.practice_order" --replay
"$gpu" -u -m "$r.fall_audit" --replay --jobs 2
```

For the [numerical check on splitting batches](review.md), rerun the following command on one CPU thread in the training environment. The original run used CPU 24 on this host. All generated inputs and starting commands must agree between the full batch and its halves. The number of later contacts that diverge can depend on the machine and numerical libraries.

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. "$gpu" -W error -m "$r.batch_precision"
```

## Optional CPU check for the longest visits

The full lifetime replay above uses the original NumPy implementation. On the study machine a [separate evaluator](../../lab/continual/loop/fast_projection.py) can reuse equal parts of the wide network's sensor and motor sums within one life. It follows the accumulation order of the single-threaded OpenBLAS Haswell kernel on this installation. It has no role in training or the viewer. Other installations can use the original commands without a compiler.

The following optional commands target the original Alder Lake instruction set with AVX2 and fused multiply-add. The compiler must keep the indicated addition order. Before applying the optimization, each worker checks every allowed active batch size on the **actual weights and layout** against NumPy. An incompatible processor, library, weight layout or different test result stops the requested wide comparison. Packets without the required repeated values use the original operation. Every accelerated visit still independently runs its 20-second check in ordinary NumPy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p lab/.cache/r12
cc -O3 -march=alderlake -mavx2 -mfma -fno-fast-math -ffp-contract=off -fPIC -shared \
  lab/continual/loop/fast_projection.c -o lab/.cache/r12/checked-projection.so
"$py" -W error -m "$r.fast_projection" --stress
CHECK_PACKED_CPU=1 "$py" -W error -m unittest lab.tests.test_loop_fast_projection
"$py" -W error -m "$r.lifetime_eval" --packed-projection --replay --fits 1240 --cases s64 s256 --jobs 2
```

The same flag is available for the long visit collector with `--evaluate`. Replay always starts a new simulation. It checks all seven time windows, every requested reading and the hash of the issued commands, rewards and call counts.

The `refit` and `exposure` collectors also accept `--packed-projection` during evaluation and replay. Their controller chooses readings and earns the primary score using ordinary NumPy throughout. The checked operation only runs in the five comparisons with preassigned readings. The narrow controls always use NumPy. To compare either archive with an independently executed reference, run the replay commands above without this flag.

### Optional device check for the largest observations

The long collector has one more optional execution path to keep CPU load down. On this host the largest observation layout has 38 sensors and four motors. Each life produces 152 rows for the 776 to 512 projection in a width-256 network. The [CUDA kernel](../../lab/continual/loop/device_projection.cu) reproduces the same three partial sums as the reference for each row and output lane. The [wrapper](../../lab/continual/loop/device_projection.py) checks the real weights against the original multiplication for batches of one through eight lives before every such visit. Every other layout uses the checked CPU implementation above. Predictions, memory, motor choices, body physics, reward calculations and the separate 20-second NumPy visit retain the original code.

Compile the CPU check above first. These extra commands are for the RTX 4080 SUPER used here. Both flags controlling CUDA arithmetic matter. The device test runs on synthetic data and separate starts.

```sh
/opt/cuda/bin/nvcc -arch=sm_89 -O3 -std=c++17 -shared -Xcompiler -fPIC --fmad=false --ftz=false \
  lab/continual/loop/device_projection.cu -o lab/.cache/r12/checked-device.so
CHECK_DEVICE_PROJECTION=1 "$py" -W error -m unittest lab.tests.test_loop_device_projection
"$py" -W error -m "$r.lifetime_eval" --device-projection --replay --fits 1240 --cases s64 --jobs 2
```

Each worker holds a separate device context and uses one stream per accelerated visit. Leave room for all workers if training at the same time. A failed gate or device error stops the visit. The checks do not claim portable bitwise equality on other BLAS libraries or processors. The archived results can still be checked without CUDA using the NumPy replay.

## Replay the external simulator

Follow the [separate simulation environment instructions](external-design.md) before this optional step. The ordinary report and viewer do not import MuJoCo. All of these commands require the exact benchmark files. To collect new arrays, substitute `--evaluate --resume` for `--replay` after finishing the training commands below.

```sh
"$bench" -m "$r.external" --replay --jobs 6
"$bench" -m "$r.response_scale" --replay --jobs 6
"$bench" -m "$r.crossed" --replay --jobs 6
"$bench" -m "$r.unseen" --replay --jobs 6
"$bench" -m "$r.duration_transfer" --replay --jobs 6
"$bench" -m "$r.duration_transfer" --replay --jobs 6 --frequency
"$bench" -m "$r.warm_transfer" --replay --jobs 6
"$bench" -m "$r.lifetime_transfer" --replay --jobs 6
"$bench" -m "$r.coverage_transfer" --replay --jobs 6
"$bench" -m "$r.coverage_transfer" --refinement --replay --jobs 6
```

## Verify the viewer

In one terminal start `.venv/bin/python -m lab.watch --live-3d --no-browser --port 8770`. Use the thread settings from the first block in both terminals. In the other, run `.venv/bin/python -W error -m lab.continual.loop.verify_live --port 8770`. It opens the [documented presets](live.md) via the local WebSocket and compares them with independent simulator calls. Fit 460 stays installed. The clock describes simulation time. Browser speed does not measure neural inference time.

## Train from scratch or replay every development test

The training runs used Python 3.13.13, NumPy 2.5.5, PyTorch 2.13.0+cu130 and a GeForce RTX 4080 SUPER. Use a matching PyTorch CUDA build. The numerical archive is tied to that stack. GPU, driver and math library changes can alter results, including the sign of a close difference.

```sh
uv venv --python "$py" lab/.cache/r12/training-env
gpu=lab/.cache/r12/training-env/bin/python
uv pip install --python "$gpu" torch==2.13.0 numpy==2.5.5
"$gpu" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
"$gpu" -W error -m "$r.development" --replay all --folder lab/.cache/r12/reproduced --jobs 8
"$gpu" -W error -m "$r.interference" --gradients
"$gpu" -W error -m "$r.interference" --replay
"$gpu" -W error -m "$r.domain" --replay --jobs 6
series=$("$py" -c 'from lab.continual.loop.consequence import SERIES; print(*SERIES)')
for group in $series; do
  "$gpu" -W error -m "$r.consequence" --series "$group" --replay --parts practice --jobs 6
done
```

To verify the [warm-up](warmup-design.md) on a CUDA device, use the published checkpoints and run the test module directly. This checks three 512-step prefixes in temporary directories, including every protected parameter and the exact joint control. Ordinary unit tests use short CPU examples.

```sh
"$gpu" -u -m lab.tests.test_loop_warmup
"$gpu" -u -m unittest lab.tests.test_loop_lifetime lab.tests.test_loop_continuity lab.tests.test_loop_history_probe
"$gpu" -u -m "$r.lifetime_check"
```

The [lifetime protocol](lifetime-design.md) uses a separate stream for the hardware check. It compares every gradient, the carried state and training statistics from captured and eager GPU operations, then trains through an interruption and checks the final file byte for byte. It leaves no new model in the archive. For a smaller simulator replay select one existing file with `"$py" -m "$r.lifetime_eval" --replay --fits 1240 --cases varied --jobs 6`. Each visit in this study lasts 655.36 seconds of simulated time. Reducing the number of cases leaves the length intact.

On one GPU the [parallel runner](../../lab/continual/loop/lifetime_parallel.py) can process several independent fits of the same treatment together. It replaces the corresponding single-fit training commands. Give each training folder to one process at a time. The first check below uses temporary folders, including a restart where one fit has advanced farther than its neighbor. The second requires the first serial training snapshots for fits 1240–1242 in the local cache. It reads them without changing them. The third command trains the remaining five fits. Use the same command after an interruption.

```sh
"$gpu" -u -m "$r.lifetime_check" --cases exchange --group 1240 1241
"$gpu" -u -m "$r.lifetime_check" --cases s64 --existing --group 1240 1241 1242
"$gpu" -u -m "$r.lifetime_parallel" --resume --fits 1243 1244 1245 1246 1247 \
  --cases s64 s256 s1024 s4096 varied hold clear exchange
```

Batching changes how the card schedules work. Each controller keeps its own parameters, starting file, random stream, loss reductions, gradient limits and optimizer. State exchanges stay inside the original set of lives for one fit. All layouts replay one at a time and reuse temporary storage. See the [verification results](review.md#can-independent-training-runs-share-a-gpu-batch).

The lifetime trainer includes both the original five practice lengths and the three [continuity treatments](continuity-design.md). To split them use `--cases s64 s256 s1024 s4096 varied` and `--cases hold clear exchange`. All start from the final wider, longer-trained controller. The native evaluation also includes the two original controls, `--cases longer expanded`. The external simulator runs all ten together to check identical initial states. Run the [memory intervention](history-design.md) after the two original native control files are available. It verifies the original uninterrupted trace before saving each result.

The [gradient comparison](interference.md) has its own measurement file, `development/interference.npz`. The portable report verifies its inputs and checks the derivatives against numerical changes. The two optional CPU runs in the training environment isolate the shared recurrent weights and repeat the full perturbation experiment.

The training-world diagnostic needs PyTorch, even for replay. It uses CPU tensors. Other trajectory checks do not need CUDA. Reuse an existing compatible environment by setting `gpu` directly. To train an individual pilot from its recorded predecessor, run the following command. Pick any key in the pilot index in place of aq3072. Use a new output directory for each independently regenerated checkpoint.

```sh
"$gpu" -u -m "$r.development" --fit aq3072 --folder lab/.cache/r12/retrained-aq
"$gpu" -u -m "$r.scale" --train --resume
```

Use a separate clean working copy for a full training run. Preserve the published weights and evidence elsewhere. In that copy start with empty Round 12 output directories for models, data, capacity, cadence, refit, volatility, consequences, followthrough, between, spare, private-timing, motor-noise, numerics, equal, installed, external, feedback, crossed, messages, unseen, purposes, teaching, actor, silent-value, depth-audit, depth-return, time-credit, lasting, temporal, duration, duration-fixed, duration-transfer, frequency, frequency-fixed, frequency-transfer, warmup, warm-transfer, exposure, practice-length, later-readings, lifetime, lifetime-transfer, history, endurance, motor-strength, coverage and coverage-transfer. Also start without requests.npz. Keep the development archive for the pilot measurements. Use an empty local cache for Round 12. The training commands check the parents of the continuations. Avoid concurrent writers to the model index.

Run the warm-up comparison after the original physics and capacity runs. Keep their local snapshots until the warm-up step has copied and checked the 512th goal update of each reused control. For one block, add `--fits 1240` to `warmup`, `warm_eval` and `warm_transfer`. The [failure audit](stability-design.md) reads the duration and frequency arrays directly when building the report.

Run [physical coverage](coverage-design.md) after the frequency comparison. Its six continuations use CPU training with four PyTorch threads and denormal flushing in the same environment as the GPU jobs. One block can be selected with `--fits 1240` on `coverage`, `coverage_eval` and `coverage_transfer`. The two independent training groups used `--cases continuous lag fresh` and `--cases focus familiar clear`. A serial execution draws the same sequence of exogenous events. Checkpoints coincide with completed four-window lives and include the thread count so changing it cannot silently resume a job. The exploratory external pilot motivated this design and is outside the registered archive.

The [six refinements](refinement-design.md) continue the same parents in separate `refinement` and `refinement-transfer` directories. Start with empty copies of these two directories when rebuilding. Train both [matched GPU controls](device-design.md) first. The follow-ups and their controls use one host thread, CPU-generated events, CUDA graphs and fused AdamW. Record the device settings and parent digest in each checkpoint. The two CPU controls remain separate. The Varied schedule changes mechanisms at life boundaries and never changes the history of the ordinary practice draws. Preserve and Varied take the frozen reference from the original parent before restoring an interrupted student.

The [batch-size comparisons](device-design.md) use eleven additional GPU schedules for fit 1240, plus one fourfold extension of Extended. The latter is `batch_scale --train --resume --cases long_run` and is also part of the full command below. Its first four milestones and endpoint come from the same training folder. Keep the training folders for GPU Lag, Extended and these twelve schedules until `batch_scale --evaluate` has archived the norm before global clipping and multiplier for every update. The portable check compares these records to the training histories, checks the prefixes and recomputes clipping per layout. Replay reproduces the visits from the saved weights. Validating every optimizer step from its inputs requires retraining. The separate `device_effects` comparison pairs the CPU and GPU training results on the original physical starts for each of the twelve fits.

The [independent duration study](flight-budget-design.md) reuses the ordinary Extended checkpoint from each corresponding training run. The longer files start from the same parent within each pair. The [long motor pilot](long-wiring-design.md) has only one additional training run and shares its control measurements with the discovery cohort. Keep these files in their individual directories. Its validation compares all unchanged endpoint flights with their original visits, including the complete crash tapes for the first 20 seconds.

The fixed-weight gradient check requires the training environment on one CPU thread. It uses the parent, original CPU Lag at step 512 and original CPU Lag at the end of training. The 512-step file is also part of `coverage_curves`. The two collectors check that any existing copy is identical. Run `"$gpu" -W error -m "$r.gradient_share" --replay` to regenerate the complete measurement. The portable report recomputes estimates from the saved dot products and energies without Torch.

The [independent look-back check](review.md) uses the four supplied directions as fixed inputs. The portable command prints the signed reward estimates. In the training environment use `"$gpu" -W error -m "$r.lookback" --replay` on one CPU thread to reproduce the 64 parent windows and 512 signed changes. The two files in `lookback` belong to the external diagnostic and are checked by SHA-256. No collaborator code, paths or additional dependencies are needed. Replaying a direction does not independently recover how it was fitted.

The [recovery comparison](recovery-design.md) uses the Lag and Focus data streams and two new training runs per fit. Keep the 1240 training checkpoints for the six original continuations, Extended and Preserve through the first run of `coverage_curves --evaluate`. It copies the required intermediate files into `coverage-curves/models` before scoring. The portable replay needs no training cache. The [order check](../../lab/continual/loop/practice_order.py) reruns the first 32 optimizer steps and paired comparison branches on CPU. The [derivative check](../../lab/continual/loop/fall_audit.py) uses a separate double-precision simulation. Both require the training environment but no GPU.

The same curve replay verifies the [six intermediate mixtures](development.md) of the parent with Focus or Lag. It reconstructs the arrays in single precision from the saved endpoints and checks each visit against the `interior` array in `coverage-curves/visits.npz`. No mixed model is eligible for the formal panels.

The [batch order test](batching-design.md) uses the matched GPU Lag files, alongside three schedules that rearrange the same examples, Split as a numerical control and two [restart schedules](restart-design.md). A resume starts at the boundary of a complete group of eight updates. Blended and Split calculate each update from two sets of 40 rows, so training time can differ despite using the same sample and optimizer budgets.

The [rover histories](rover-history-design.md) use the original 96 physical starts. Run them after obtaining the models for the three long refinements and the two restart methods. Repeat every autonomous visit and compare five trace digests per delay and training block. Only actual autonomous drives supply rewards. The separate [development curves](../../lab/continual/loop/coverage_curves.py) record command saturation for all eleven bodies.

The [wiring study](motor-memory-design.md) separates the first and last six blocks of the original tracker visits. It uses existing trial arrays. The [state intervention](wiring-reset-design.md) collects by branching each common prefix. Replay simulates each trajectory independently from birth and checks its boundary digests. Both use the same zero-delay starts as the original physical panel.

The [separate memory prediction](state-distance-design.md) reuses the first eight development starts. Each parent supplies a single packet trace for the comparison. The state array stores one distance per packet and start. Recover the locked rounding and the unrounded sensitivity from that array. Neither replay changes a controller file.

The [changing worlds](changing-design.md) use six additional continuations from the original parent at the Lag budget. Each training variant has a distinct directory and records the intervention in its checkpoint. The paired motor changes keep the original physical impulses and queued commands. The offset comparison shares its random draws and leaves the sensors unchanged. Run the new native and flight panels with `--changing`.

The additional `change_starts` run recomputes the original eight starts for each learned controller and adds 24 starts per fit for the tracker and hidden goals. It tests each external tracker motor individually as well. Validation compares every overlapping unrounded reward from both sources.

The [independent panel](blind-design.md) is bound to the exact weights, protocol, and held-out source code. Replaying a released panel requires no key. The command above verifies the commitment before running either body. The original blind procedure requires `blind_panel --freeze` before the evaluator receives the body source, followed by a public commit of the list and only then release of the source. Never replace that list for a new model. A subsequent run on the same bodies is an open evaluation.

```sh
"$gpu" -u -m "$r.replicate" --train
"$gpu" -u -m "$r.allocation" --train --resume
"$gpu" -u -m "$r.utility" --train --resume
"$gpu" -u -m "$r.between" --train --resume
"$gpu" -u -m "$r.opportunity" --train --resume
"$gpu" -u -m "$r.private_timing" --train --resume
"$gpu" -u -m "$r.depth_return" --train --resume
"$gpu" -u -m "$r.equal" --train --resume
"$gpu" -u -m "$r.response_learning" --train --resume
"$gpu" -u -m "$r.capacity" --train --resume
"$gpu" -u -m "$r.refit" --train --resume
"$gpu" -u -m "$r.exposure" --train --resume
"$gpu" -u -m "$r.lifetime" --resume
"$gpu" -u -m "$r.warmup" --resume
"$gpu" -u -m "$r.duration" --train --resume
"$gpu" -u -m "$r.duration" --train --resume --frequency
"$gpu" -u -m "$r.coverage" --resume
"$gpu" -u -m "$r.coverage" --resume --cases gpu_lag gpu_focus
"$gpu" -u -m "$r.coverage" --resume --cases twin swing gentle extended preserve varied
"$gpu" -u -m "$r.coverage" --resume --cases attached attached_focus
"$gpu" -u -m "$r.coverage" --resume --cases reversed alternating blended split ramped matched_sum
"$gpu" -u -m "$r.coverage" --resume --cases rewire flips both_changes quiet fixed_offset new_offset
"$gpu" -u -m "$r.batch_scale" --train --resume
"$gpu" -u -m "$r.flight_budget" --resume --fits 1241 1242
"$gpu" -u -m "$r.flight_budget" --resume --fits 1243 1244
"$gpu" -u -m "$r.flight_budget" --resume --fits 1245 1246
"$gpu" -u -m "$r.flight_budget" --resume --fits 1247 1248
"$gpu" -u -m "$r.long_wiring" --train --resume
"$gpu" -u -m "$r.volatility" --train --resume
"$gpu" -u -m "$r.teaching" --train --resume --jobs 3
CUDA_VISIBLE_DEVICES="" "$gpu" -u -m "$r.temporal" --train --resume --jobs 3
series=$("$py" -c 'from lab.continual.loop.consequence import SERIES; print(*SERIES)')
for group in $series; do
  "$gpu" -u -m "$r.consequence" --series "$group" --train --resume
done
"$py" -u -m "$r.replicate" --evaluate --jobs 8
"$py" -u -m "$r.allocation" --evaluate --resume --jobs 8
"$py" -u -m "$r.exchange" --resume --jobs 8
"$py" -u -m "$r.request_value" --collect --jobs 8
"$py" -u -m "$r.between" --evaluate --resume --jobs 8
"$py" -u -m "$r.opportunity" --evaluate --resume --jobs 8
"$py" -u -m "$r.spare_exchange" --evaluate --resume --jobs 8
"$py" -u -m "$r.private_timing" --evaluate --resume --jobs 8
"$py" -u -m "$r.depth_return" --evaluate --resume --jobs 6
"$py" -u -m "$r.silent_value" --evaluate --resume --jobs 6
"$py" -u -m "$r.motor_noise" --evaluate --resume --jobs 8
"$py" -u -m "$r.numerics" --evaluate --resume --jobs 8
"$py" -u -m "$r.equal" --evaluate --resume --jobs 8
"$py" -u -m "$r.response_learning" --evaluate --resume --jobs 8
"$py" -u -m "$r.utility" --evaluate --resume --jobs 8
"$py" -u -m "$r.capacity" --evaluate --resume --jobs 8
"$py" -u -m "$r.cadence" --evaluate --resume --jobs 8
"$py" -u -m "$r.refit" --evaluate --resume --jobs 8
"$py" -u -m "$r.exposure" --evaluate --resume --jobs 8
"$py" -u -m "$r.lifetime_eval" --evaluate --resume --jobs 10
"$py" -u -m "$r.history_probe" --evaluate --resume --jobs 8
"$gpu" -u -m "$r.practice_length" --resume
"$gpu" -u -m "$r.later_readings" --resume
"$py" -u -m "$r.volatility" --evaluate --resume --jobs 8
"$py" -u -m "$r.purposes" --evaluate --resume --jobs 8
"$py" -u -m "$r.teaching" --evaluate --resume --jobs 6
"$gpu" -u -m "$r.actor_credit" --evaluate --resume --jobs 2
"$gpu" -u -m "$r.time_credit" --evaluate --resume --jobs 2
"$gpu" -u -m "$r.depth_audit" --evaluate --resume --jobs 2
"$py" -u -m "$r.temporal" --evaluate --resume --jobs 6
"$py" -u -m "$r.duration" --evaluate --resume --jobs 6
"$py" -u -m "$r.duration" --evaluate --resume --jobs 6 --frequency
"$py" -u -m "$r.warm_eval" --evaluate --resume --jobs 6
"$py" -u -m "$r.coverage_eval" --evaluate --resume --jobs 6
"$py" -u -m "$r.flight" --evaluate --resume --jobs 4
"$py" -u -m "$r.coverage_eval" --refinement --evaluate --resume --jobs 6
"$py" -u -m "$r.flight" --refinement --evaluate --resume --jobs 4
"$py" -u -m "$r.coverage_curves" --evaluate --jobs 4
"$py" -u -m "$r.device_effects" --evaluate --jobs 2
"$py" -u -m "$r.batch_scale" --evaluate --jobs 2
"$py" -u -m "$r.flight_budget_eval" --evaluate --resume --jobs 4
"$py" -u -m "$r.long_wiring" --evaluate --resume --jobs 3
"$gpu" -u -m "$r.gradient_share" --evaluate
"$gpu" -u -m "$r.practice_order" --collect
"$gpu" -u -m "$r.fall_audit" --evaluate --resume --jobs 2
"$py" -u -m "$r.coverage_eval" --recovery --evaluate --resume --jobs 6
"$py" -u -m "$r.flight" --recovery --evaluate --resume --jobs 4
"$py" -u -m "$r.coverage_eval" --batching --evaluate --resume --jobs 6
"$py" -u -m "$r.flight" --batching --evaluate --resume --jobs 4
"$py" -u -m "$r.rover_history" --evaluate --resume --jobs 4
"$py" -u -m "$r.wiring_reset" --evaluate --resume --jobs 4
"$py" -u -m "$r.state_distance" --evaluate --resume --jobs 2
"$py" -u -m "$r.coverage_eval" --changing --evaluate --resume --jobs 6
"$py" -u -m "$r.flight" --changing --evaluate --resume --jobs 4
"$py" -u -m "$r.change_starts" --evaluate --resume --jobs 4
for group in $series; do
  "$gpu" -u -m "$r.consequence" --series "$group" --evaluate --resume --jobs 6
done
# The long-horizon check verifies the entire 160 ms prefix against the saved native trials.
"$py" -u -m "$r.lasting" --evaluate --resume --jobs 6
for group in capacity $series; do
  "$py" -u -m "$r.followthrough" --series "$group" --evaluate --resume --jobs 8
done
```

To regenerate the external measurements, use the [separate simulation environment](external-design.md) after training the full set of controllers. The report requires every set of arrays. Verifying the original arrays only requires the ordinary environment.

```sh
export MUJOCO_GL=egl
"$bench" -u -m "$r.external" --evaluate --resume --jobs 6
"$bench" -u -m "$r.response_scale" --evaluate --resume --jobs 6
"$bench" -u -m "$r.crossed" --evaluate --resume --jobs 6
"$bench" -u -m "$r.unseen" --evaluate --resume --jobs 6
"$bench" -u -m "$r.duration_transfer" --evaluate --resume --jobs 6
"$bench" -u -m "$r.duration_transfer" --evaluate --resume --jobs 6 --frequency
"$bench" -u -m "$r.warm_transfer" --evaluate --resume --jobs 6
"$bench" -u -m "$r.lifetime_transfer" --evaluate --resume --jobs 6
"$bench" -u -m "$r.coverage_transfer" --evaluate --resume --jobs 6
"$bench" -u -m "$r.coverage_transfer" --refinement --evaluate --resume --jobs 6
```

The final steps below apply to the **exact** published weights. The live loader checks fingerprints. If a training runtime changes a file, keep it as a new experiment and use its separate trial measurements. A different checkpoint cannot represent the installed viewer file. For a report on a fresh checkout with the original published arrays, skip collection and run only the three report commands. Time collection assumes Linux with logical CPU 4 available. Select an available CPU on your machine.

```sh
"$py" -u -m "$r.installed" --evaluate --jobs 8
"$py" -u -m "$r.duration_fixed" --evaluate --jobs 8
"$py" -u -m "$r.frequency_fixed" --evaluate --jobs 8
"$py" -u -m "$r.physical_fixed" --evaluate --jobs 6
"$py" -u -m "$r.endurance" --evaluate --resume --jobs 8
"$py" -u -m "$r.motor_strength" --evaluate --resume --jobs 6
"$py" -u -m "$r.blind_panel" --evaluate --resume --jobs 6
taskset -c 4 "$py" -u -m "$r.timing" --collect
"$py" -m "$r.report" --write
"$py" -m lab.continual.report
"$py" -m lab.continual.offline
```

The full experiment can take hours. The optimizer, random state and progress files remain in the local cache. The portable weight archives contain no optimizer or live recurrent state. A resumed training run verifies its architecture, update number and parent. A completed training or evaluation block is reused only after checking its identity.

## Checks for physical training on the GPU

The [device amendment](device-design.md) fixes the mapping between training devices and comparison files. The portable check reads all final CPU and GPU files, including eleven unscored CPU endpoints retained separately. The following tests need the training environment. The last three compare eager and captured gradients and verify optimizer continuation. On a machine without CUDA, omit the opt-in environment variable to run the host checks only.

```sh
LAB_CUDA_WINDOWS_TESTS=1 "$gpu" -W error -m unittest lab.tests.test_loop_cuda_windows lab.tests.test_loop_physical_devices
```

The same eight independent starts can be measured together for the historical guard tests. Each signal uses the original time step and score window. To verify the serial bridge, replay original physical block 1240, which was recorded by the earlier one-start-at-a-time implementation.

```sh
"$py" -m lab.continual.loop.coverage_eval --fits 1240 --replay --jobs 1
```

For the physical schedules that use complete batches, the [parallel command](../../lab/continual/loop/coverage_parallel.py) can replace the matching single-fit calls. For example, after training the first three Lag controls independently, compare the first saved checkpoints for two of them, test a deliberately interrupted Preserve run in temporary directories, and train the next three Lag controls.

```sh
"$gpu" -W error -m unittest lab.tests.test_loop_coverage_group lab.tests.test_loop_coverage_parallel
"$gpu" -u -m "$r.coverage_parallel" --verify --existing --cases gpu_lag --fits 1240 1241
"$gpu" -u -m "$r.coverage_parallel" --verify --cases preserve --fits 1240 1241
"$gpu" -u -m "$r.coverage_parallel" --resume --cases gpu_lag --fits 1243 1244 1245
```

All controllers keep their original 80 lives per batch. Only independent full batches can be packed this way. Split and Blended still run individually through `coverage`. Within Preserve and Varied each controller sees only its own original reference. The reference stays frozen even after a restart. The two verification commands leave the study files unchanged.

## Research selection of one frozen network

The modules named `demo_*` implement the [version-one selection protocol](demo-design.md). They evaluate the research file. They do not run a presentation or change the live default. The release archive should use the read-only verification and replay commands above. Both the training decision and the file selection are write-once records. Fresh starts and the two hidden tasks cannot select the weights.

To reproduce the **original training procedure** in an independent pre-selection checkout, use the same Long Changing parents and the 16,384-update Both changes file from the commands above. The additional pilots group the eight ordinary layouts into consecutive groups of four. One also continues the physical and recurrent state across those windows. The command that chooses between them sees only the original 24 development starts. It decides whether single-wire practice is needed before starting the four longer continuations.

```sh
"$gpu" -u -m "$r.demo_training" --pilot reordered --resume
"$gpu" -u -m "$r.demo_training" --pilot persistent --resume
"$py" -W error -m "$r.demo_trials" --development reference original reordered persistent --resume --jobs 3
"$py" -W error -m "$r.demo_trials" --development reference original reordered persistent --replay --jobs 3
"$py" -W error -m "$r.demo_selection" --recipe
"$gpu" -u -m "$r.demo_training" --final 1240 1241 --resume
"$gpu" -u -m "$r.demo_training" --final 1242 1243 --resume
"$py" -W error -m "$r.demo_trials" --development long_1240 long_1241 long_1242 long_1243 --resume --jobs 3
"$py" -W error -m "$r.demo_trials" --development long_1240 long_1241 long_1242 long_1243 --replay --jobs 3
```

For the original decision, the evaluator first committed all the inputs and code. Only then could it create the selection with `"$py" -W error -m "$r.demo_selection" --freeze "$(git rev-parse HEAD)"`. It checks the current commit, clean sources, weights, recipes and development data. The selection binds the exact file and inference settings. The independently supplied source must still be absent. Commit this receipt and the main panel separately from the hidden measurements. Once the source has been disclosed, another experiment needs different hidden mechanisms to be blind.

Score the 96 new starts with `"$py" -W error -m "$r.demo_trials" --rehearsal --resume --jobs 3`. Use `"$py" -W error -m "$r.demo_blind" --resume --jobs 3` after the original panel measurement. Both commands have a separate replay mode, shown above. The trial code checks split timing and control histories. The independent hidden-body measurement checks matching initial readings against the original 19 entries. Its checkpoint is fixed across all twelve blocks.

For small independent checks of scheduling, restarts and scope of motor changes on the study device, run the opt-in tests below. They compare grouped training to separate optimizers on small workloads. This does not guarantee bit-for-bit identity of a new 65,536-update training run across devices or software versions.

```sh
LAB_CUDA_WINDOWS_TESTS=1 "$gpu" -W error -m unittest lab.tests.test_loop_ordinary_life.DeviceReplay
"$py" -W error -m unittest lab.tests.test_loop_demo lab.tests.test_loop_demo_feedback lab.tests.test_loop_blind_panel
```

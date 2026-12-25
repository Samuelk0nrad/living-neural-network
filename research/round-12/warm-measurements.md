# How we measure a motor warm-up

This protocol compares [six ways to train the same recurrent controller](warmup-design.md). We use 12 paired training seeds, 1240–1251. Sequential and some Immediate joint checkpoints already appeared in earlier work. The simulator starts here are new. No evaluation changes a weight, chooses a training checkpoint or supplies a rejected command's outcome to a controller. The [second simulator](warm-transfer-design.md) has its own protocol.

## Physical control

For fit `i`, use the eight starts beginning at `1140000 + 8 × (i − 1240)` on every body and at both 0 and 40 ms motor delay. Each visit lasts 20 seconds. Match starts, wiring and noise within each fit. Once the network starts issuing its own commands, physical states can diverge.

| Checkpoint | Physical test | Forecast tests |
| --- | --- | --- |
| Physics | None, since the training commands were random | Shared across all arms |
| Warm, after 512 goal updates | One command every 80 ms | All arms |
| Goals, after 6,144 goal updates | One command every 80 ms | All arms |
| Online, after 3,072 additional updates | Fresh sensor and feedback packets every 40 ms | All arms |

Each active policy sends its own continuous motor output. The [80 ms evaluator](../../lab/continual/loop/drive.py) and [40 ms evaluator](../../lab/continual/loop/streaming.py) account for the actual motor delay. A comparison between Goals and Online changes both training and operating frequency. It cannot isolate the effect of more training.

The primary endpoint averages physical reward equally over the eight starts, both delays and seven main bodies within each fit. These bodies are Polar, Arm, Raw drone, Cartpole, Tracker, Quad and Rover. Report Tray, Crane, Tanks and Wheel separately as a transfer check within this simulator. Count every fall or crash on Raw drone, Cartpole and Quad by body and delay, including repeated events in one visit.

## Two primary comparisons

1. **Motor warm-up minus Immediate joint** compares the initial freeze with immediate updates to the whole controller.
2. **Warm-up + rehearsal minus Joint + rehearsal** repeats that comparison with rehearsal after the initial 512 updates.

Only the final Online main reward enters the primary family. Use the existing [paired statistics](../../lab/continual/loop/statistics.py). Resample the 12 within-fit differences 20,000 times with seed 12009 and report the 2.5th and 97.5th percentiles of mean change. Apply one-sided exact sign tests, excluding exact ties, then Holm adjustment over the two primary tests. Support requires positive mean change, a positive lower bound, at least ten improving fits and adjusted probability below 0.05. Passing here does not qualify a controller for deployment.

Everything else is descriptive. Compare Gradual release minus Immediate joint, Immediate joint minus Sequential, Warm-up + rehearsal minus Motor warm-up, Joint + rehearsal minus Immediate joint, and Warm-up + rehearsal minus Immediate joint. The interaction subtracts comparison 1 from comparison 2 inside each fit. Report earlier stages and transfer with the same paired intervals. The unit of uncertainty is the fitted network. Sensor readings, bodies, alternative commands and starts do not increase the number of fits.

## Movement and feedback on unseen histories

After each stage, replay the [same random-command challenge](../../lab/continual/loop/retention.py) on 128 held-out spring cables per fit. Seed the batch at `1150000 + 1000 × (i − 1240)`. Supply the actual previous command, new observation and feedback every 80 ms. Ask the same network to predict displacement and feedback for the next random command before stepping the cable.

Report mean absolute error for sensor displacement and feedback separately during observation 1, observations 2–8 and observations 9–48. These are ages of accumulated history. The prediction horizon stays at 80 ms throughout. Weight the three windows by 1, 7 and 40 to give each step the same influence. Compare displacement to predicting no motion or repeating the last displacement. Compare feedback to repeating the previous feedback. The Online auxiliary target uses 40 ms, so the 80 ms cable test also changes its horizon.

Use only one Physics reader per fit. At Warm, the two rehearsal pairs must reproduce their respective unrehearsed prefixes. On fixed histories, changing only the motor output row must preserve the Physics forecasts exactly. This equality follows from the controller wiring and provides a check on the measurement. Compare whole-history errors within each fit with the same descriptive paired intervals used for control. A negative mean change indicates lower error.

## Action effects on identical physical histories

Use the final Sequential controller as the sole driver at full rate on each main body and delay. At 80 ms interval indices 0, 3, 8, 16, 32, 63, 125 and 224, present every reader with the sent command and the same six uniform alternatives. Every reader receives the driver's actual observations, feedback and commands. Commit all forecasts before simulating [private copies](../../lab/continual/loop/effects.py). Change only the first command on each copy. Preserve the motor queue, real waiting time and noise, and let Sequential react to the subsequent fresh observations. Verify that the sent branch reproduces the observed future exactly. Independently compare the driver's reward and failure count with an unbranched rollout.

Score mean physical reward over the first 40 ms and over all 160 ms. Weight correct pair order by absolute true reward difference. Ignore true ties and give a predicted tie half credit. Also score the six alternatives alone. At 40 ms with 40 ms motor delay, every outcome must be identical and ordering is undefined. The 160 ms comparison includes reactions to the first action and exceeds the one-step training horizon. The pre-online readers also receive a different packet frequency here.

Compare the realized reward of a reader's highest forecast with the sent command, averaging uniformly over exact forecast ties. Compare the best realized reward among the seven with the same sent command to show the available gain. The latter is identical for all readers. A better offline ranking cannot establish that the trained motor output uses that ranking or that substituting commands repeatedly would improve control.

## Extra recurrent updates

On the seven main bodies, repeat the final visit with the same weights and three additional schedules. Every condition has price input 0.25, the same time budget and fresh memory at the start. Only Fresh gets the extra sensor and feedback packet.

| Schedule | At the start of each 80 ms interval | After 40 ms |
| --- | --- | --- |
| Once | Observe and issue | Keep the command |
| State | Observe and issue | Update recurrent state privately and keep the command |
| Private | Observe and issue | Update state privately and allow a revised command |
| Fresh | Observe and issue | Observe again and allow a revised command |

The private update reuses the known packet and noise with zero elapsed input. State minus Once isolates carrying the private state forward while holding the current command fixed. Private minus Once also includes the chance to change the current motor command. Fresh minus Private changes the available information and feedback timing at equal call count. These [schedule interventions](followthrough-design.md) test fixed weights. They do not establish that the network can decide when to make another update.

## Reproduction

Use the [CPU environment](reproduce.md) from the repository root with the archived stage checkpoints. Each fit produces one atomic file in `warmup/trials`, with hashes of its 19 checkpoints, one shared intervention trace and the individual reader forecasts. The [evaluator](../../lab/continual/loop/warm_eval.py) verifies the source identities, clocks, shapes and common-history checks before accepting a completed fit. The separate model inventory validates training ancestry.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.loop.warm_eval --replay --jobs 3
```

Replay recomputes all measurements and requires exact equality with every archived array. It leaves the files untouched. To collect new trials, replace `--replay` with `--evaluate --resume`. Add `--fits 1240` to restrict either command to one complete training block. The summary and report use all twelve.

# Does the network need more experience, more capacity or continued forecasting?

We recorded this design on 23 December 2026 after the first development runs and before training any of the new scaling runs or evaluating the 470000 series. The earlier experiments already used the baseline weights. They informed the choice of recipes. This is a small controlled replication, separate from the [twelve-run online comparison](online-design.md).

## Change one aspect of training

Start with the first eight paired training blocks, seeds 1240–1247. All four conditions use the same recurrent cell, readouts, anonymous interfaces and continuous motor outputs. Retain the same number of lives per update, per-life duration, layout sequence, optimizer, starting learning rates and seeds as the baseline. Each stage has its own new optimizer and cosine learning-rate schedule.

| Name | Width | Parameters | Physics updates | Goal updates | Online updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Baseline | 128 | 101,640 | 2,048 | 6,144 | 3,072 |
| B · Longer | 128 | 101,640 | 8,192 | 24,576 | 12,288 |
| C · Wider | 256 | 399,880 | 2,048 | 6,144 | 3,072 |
| D · Retain | 128 | 101,640 | 2,048 | 6,144 | 3,072 |

- **A** uses the actual [physics](pretraining-design.md) and [online](online-design.md) files. At the end of pure physics training, the behavior so far consists of random motor commands used to learn predictions.
- **B** multiplies all three update counts by four and stretches each cosine schedule accordingly. This gives four times the generated lives. It also gives more optimizer steps, so it cannot isolate a data-only effect.
- **C** doubles the recurrent width. It is about 3.93 times the parameter count. Initial weights differ in shape. Changing width without retuning learning rates or adding training does not measure the best possible performance at that size.
- **D** starts from the identical physics file as A and repeats the same goal schedule with continued practice predicting the effects of commands. Every fourth step a detached local replay supervises motion, reward, absolute error, relative effects and win probability using the existing readout, with auxiliary weight 0.065. The online recipe is identical to A. This repeats the AC → AI pilot idea. The extra computation trains the same set of weights.

Physics and goal practice use 256 lives of 48 steps per update. Online practice uses 80 lives of 64 steps each. The physical inputs start from matched random streams. Commands and subsequent states can diverge. Equal update counts do not imply equal computational cost. We record final checkpoints only for each stage and include no performance-based stopping.

## Planned measurements

Use eight new simulator starts per block beginning at 470000 + 8 × block, each lasting 20 seconds. Give every method matching bodies, wiring and 0 or 40 ms motor delay. Measure all seven main bodies, all four supplementary bodies and falls and crashes individually. The earlier goal checkpoint acts every 80 ms. The final online checkpoint receives every available 40 ms reading. No test updates weights.

The primary measure is final online mean physical reward, weighted equally across the seven main bodies and two delays within each training block. Compare B, C and D separately against A. Resample the eight paired block differences 20,000 times with seed 12009 for a two-sided percentile interval. Use one-sided exact sign tests, remove only exact ties and adjust the three probabilities jointly with Holm. Require a positive mean and lower limit and an adjusted probability below 0.05 for support in this small study. Report all block differences, delays, supplementary bodies and failures even when a comparison falls short. These eight blocks cannot satisfy the twelve-block deployment criteria. No controller can replace the installed default through this experiment.

### Where does any difference come from?

1. After physics and again after goals, replay identical random commands for 48 observations spaced 80 ms apart on each of 128 held-out cables per block. Use seed 471000 + 1000 × block. Score absolute sensor displacement error, using actual movement and constant velocity as references. Weight observations equally, including the first one.
2. On final controllers at the [eight assessment points](../../lab/continual/loop/confidence.py), compare the chosen command with six fresh alternatives from the same state on each main body. Use the same physical lag and fresh readings after intervening. Verify that replaying the chosen command recovers the actual outcomes. The network never sees the outcomes of rejected commands at inference.
3. Compare predicted and realized reward differences at 40 and 160 ms. Use [the action effect test](effect-design.md), including gap-weighted ordering among the seven commands, the estimated and actual advantage of the issued command over the six alternatives, mean absolute advantage error, tie frequency and sensor error for the first 40 ms. A predicted tie gets half credit. Exclude true ties from ordering. If the delay makes every action equivalent at 40 ms, report ordering as undefined. All four models learn a 40 ms target. The 160 ms test measures transfer to a longer horizon.
4. To separate changes in visited states from forecast quality, also force each reader to follow A's actual history. Compare forecasts of identical commands and sensor changes on that history, with A continuing the simulation. The history, actual rewards and candidate set are held fixed across the readers. The predictions can never change A's behavior. Treat this as a separate diagnostic.

The timing and horizon comparisons are descriptive. A gain in forecasting or predicting the order of alternatives alone cannot establish that the controller uses the differences to make better choices. No result here demonstrates learned planning or continual weight adaptation.

## Follow-up · train the wider network for longer

Added on 23 December at 15:32 UTC. We had seen A, B and C for the first block, and training for D was in progress. No combined checkpoint had been trained. In block 1240, B improved primary reward from +0.24652 to +0.31696, while C reached +0.20826. One possibility is that the wider network needs more experience. Another is that simply doing more updates helps either size equally. The observations that suggested this comparison also enter the follow-up, so treat it as exploratory. The original three tests and their correction stay unchanged.

Train **Wider + longer** from scratch for the same eight blocks. Use 399,880 weights, 8,192 physics updates, 24,576 goal updates and 12,288 online updates. This is the exact width and initialization of C with the learning-rate schedules and generated experience budget of B. Test every trained file, with the same clocks, starts, prediction checks, [disturbances and extra calls](followthrough-design.md) and [external simulator](external-design.md). The cost is higher. This is an interaction test without compute matching.

Within each block, call the new final online reward X. Report three additional contrasts as a **separate family**, using the same paired intervals, sign tests and Holm correction as above.

1. **More experience at large width**, X − C.
2. **More parameters at long duration**, X − B.
3. **Does width increase the benefit of experience?** Compute (X − C) − (B − A) within each block before resampling. A positive interaction alone does not establish that X is best.

Training a different learning rate or collecting data from a different distribution could change the result. Failure to see an interaction would leave those questions open.

## Reproduction

Use the [Round 12 environment](reproduce.md). Run from the repository root with the original A checkpoints in `research/round-12/models`. The following commands replay recorded trials and summarize the paired comparisons without training. An independent replay reads the saved weights, re-simulates all measurement arms and compares every recorded array with absolute tolerance 10⁻⁸ and no relative tolerance. It leaves the archive unchanged.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.loop.capacity --replay --jobs 8
.venv/bin/python -c 'from lab.continual.loop import capacity; print(len(capacity.validate()), capacity.summary()["tests"])'
```

To train the additional models, use a checkout containing the baseline files with an unused `capacity` directory and the training environment active. A partial batch can use `--fits 1240` or `--cases wider` for one run or one condition. Without filters, evaluation includes the original four conditions, the combined follow-up and all eight training blocks.

```sh
python -u -m lab.continual.loop.capacity --train --resume --cases longer wider retain expanded
python -u -m lab.continual.loop.capacity --evaluate --resume --jobs 8
```

Training writes recovery state every 512 updates under `lab/.cache/r12/fits`. Only the three stage endpoints go into `research/round-12/capacity/models`. A is referenced in place, including the physics file reused by D. The 40 case-by-fit trial files are in `research/round-12/capacity/trials`. With `--resume`, completed artifacts are checked and reused. Use `--replay` to remeasure an existing trial. The trial identity includes the actual A online weights used to produce matched histories. The summary preserves both the pooled gap-weighted action order and the individual fit values, since the total absolute action gap can vary across fits.

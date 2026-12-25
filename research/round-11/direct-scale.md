# Scaling the direct command generator

**Taking more optimization steps gave the most consistent improvement.** Going from 256 to 1,024 updates increased selected reward for all four seeds at both widths and both dataset sizes. The mean gains ranged from 0.000387 to 0.000616. All four comparisons reuse the same four seeds and development paths, so the sixteen gains are correlated.

Increasing the number of training decisions from 8,192 to 32,768 at eight passes helped at both widths. Holding optimizer steps fixed changed the picture. The difference between the two data budgets then ranged from −0.000091 to +0.000059 across settings. At this scale repeated passes over fewer worlds remained competitive.

With the larger dataset and 1,024 steps, widening the network increased average selected reward by 0.000043. The fraction of new motor coordinates above 0.95 in magnitude rose from 75.10% to 81.88%. In the smaller width, increasing steps on the larger dataset raised the measured advantage of using the correct records from 0.000286 to 0.001158. The model became more sensitive to context and continued to favor strong movements. The setup cannot tell us whether either change is useful on a longer autonomous trajectory.

## Plan recorded before scoring

22 December 2026. A diagnostic follow-up to the [direct pilots](direct.md). Can the generator improve by seeing more distinct training visits, taking more optimizer steps, or increasing hidden width? Keep the Round 10 backbone and Rank scorer frozen. Keep the primary direct-select formula, command budgets, loss, optimizer, deployment code and primary nomination unchanged. Only the generator changes.

Cross two widths (16 and 48), two training set sizes (8,192 and 32,768 decisions) and two update counts (256 and 1,024). Fit every combination on seeds 1001–1004. The hidden widths give 2,865 and 11,665 fitted generator parameters. Record the input, schedule and weight fingerprints. Use batch size 256 in all cells.

- At eight passes over the data, increasing the number of examples also quadruples the updates. Compare these two cells to measure what happens when increasing both budgets together.
- At a fixed 256 updates, the small set gets eight passes and the large set gets two. At 1,024 updates these counts become 32 and eight. These comparisons isolate replacing repeated experience with additional examples at a matched optimizer budget.
- At a fixed size and step count, widths see identical minibatches in identical order with identical draws. A wider network takes more operations. We match optimizer steps and report elapsed time separately.

## What overlaps

Use stream 11004 for the full training split. For each of four physics families and four layouts, take 32 complete pairs out of 128 without replacement, using a fresh stream keyed by seed, layout and family. Reuse those same pairs at all eight checkpoints. This samples 512 pairs total for the small set, entirely contained in the 2,048 pairs of the large set. The earlier direct pilots trained on a different stream, 11002. Both studies score on the same development stream 11003. Neither the four frozen predictors nor those development paths supply new evidence beyond these four pilot blocks.

Use the actual true reward that Rank selects as the principal readout. Report the best available return separately. On each common state retain nine probes and add the same number of generated options from the same private random draws. Compare all cells with the original sampler, sign rounding and a diagnostic that shifts both histories together to the preceding simulator pair while preserving the original state and final ranker inputs. This one shift is a sensitivity test. It is not the full reassignment average used in the direct pilot. Report how often the absolute magnitude of a generated motor coordinate exceeds 0.95.

We use only generated worlds with one, two or three motors. Two of the four layouts have two motors. Every fit and intervention uses 4,096 held-out decisions, with repeated checkpoints within a visit. These are one-decision comparisons under the original driver with a 160 ms hold. They cannot establish autonomous driving, large-motor transfer or an asymptotic scaling law. The findings cannot change the comparison on the native bodies.

## Reproduction and limits

The second GPU run reproduced all 32 sets of fitted weights and every recorded decision score exactly. It took 3 minutes 34 seconds using the cached training states while other jobs shared the GPU. Elapsed times are excluded from the comparison. Different hardware or numerical libraries can change the results.

The [numeric archive](data/direct-scale.npz) contains the 32 proposal checkpoints, row indices for each small sample, training and schedule fingerprints, per-decision best and selected rewards, saturation counts, timings and development identifiers. The [reader](../../lab/continual/proposals/direct_scale.py) checks the fitted tensors and recomputes the original sample, minibatch and proposal-noise schedules. It verifies both baseline and sign-control results against the earlier [direct pilot](data/direct-pilot.json), then rebuilds the tables using only NumPy. [Tests](../../lab/tests/test_proposals_direct_scale.py) also check that the shorter runs see exactly the start of the corresponding longer schedules.

From the repository root, the first two commands after environment setup use no training cache. The GPU command rebuilds missing training streams, refits all eight configurations per seed, measures the original and shifted visits and checks the numerical archive, excluding elapsed training time.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.proposals.direct_scale
.venv/bin/python -W error -m unittest lab.tests.test_proposals_direct_scale
lab/.cache/r7/env/bin/python -W error -m lab.continual.proposals.direct_scale --run --compare
```

To rebuild the tables and archive from newly reviewed local measurements, run the final command with `--publish` in place of `--run --compare`. The two widths use the same generator implementation. Each of the 32 post-training runs is independent of every other run's optimizer state. The original source networks, driving paths, shared training rows and three tested motor counts make this an exploratory comparison within a fixed setup.

## Scale measurements

Original sampler mean selected reward 0.275407. Sign-only control 0.278645. Higher reward is better. Best is the true return of the most rewarding option in hindsight. Record benefit is the selected reward minus the result of shifting only the generator's history. Saturation counts the fraction of generated coordinates above 0.95 in absolute value. Seconds are median wall times for the training call on the RTX 4080 SUPER with other tasks running. The first call can include device initialization. Data generation, evaluation and validation are separate.

| Width | States | Passes | Updates | Selected | Best | Record benefit | Saturation | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 8,192 | 8 | 256 | 0.278719 | 0.308948 | +0.000274 | 66.10% | 1.318 |
| 16 | 8,192 | 32 | 1,024 | 0.279336 | 0.307516 | +0.001832 | 68.22% | 3.659 |
| 16 | 32,768 | 2 | 256 | 0.278778 | 0.309061 | +0.000286 | 67.83% | 1.711 |
| 16 | 32,768 | 8 | 1,024 | 0.279244 | 0.309039 | +0.001158 | 75.10% | 4.064 |
| 48 | 8,192 | 8 | 256 | 0.278932 | 0.309508 | +0.000462 | 77.85% | 1.073 |
| 48 | 8,192 | 32 | 1,024 | 0.279327 | 0.307126 | +0.001907 | 74.03% | 3.979 |
| 48 | 32,768 | 2 | 256 | 0.278900 | 0.309614 | +0.000392 | 80.21% | 1.692 |
| 48 | 32,768 | 8 | 1,024 | 0.279287 | 0.309300 | +0.001134 | 81.88% | 4.531 |

### Paired changes in selected reward

Positive numbers favor the larger budget. More data increases 8,192 to 32,768 states. Wider increases hidden width from 16 to 48. More updates increases 256 to 1,024 optimizer steps. The first two rows change data and update counts together. The remaining rows change one factor at a time.

| Comparison | Mean | 1001 | 1002 | 1003 | 1004 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| More data at eight passes, width 16 | +0.000525 | +0.000232 | +0.001067 | +0.000026 | +0.000776 | 4 / 4 |
| More data at eight passes, width 48 | +0.000355 | +0.000242 | +0.000540 | +0.000397 | +0.000242 | 4 / 4 |
| More data, width 16, 256 updates | +0.000059 | +0.000143 | +0.000014 | -0.000068 | +0.000147 | 3 / 4 |
| More data, width 16, 1,024 updates | -0.000091 | -0.000766 | +0.000728 | -0.000290 | -0.000037 | 1 / 4 |
| More data, width 48, 256 updates | -0.000031 | -0.000022 | +0.000164 | +0.000081 | -0.000349 | 2 / 4 |
| More data, width 48, 1,024 updates | -0.000040 | -0.000454 | +0.000364 | -0.000239 | +0.000168 | 2 / 4 |
| Wider, 8,192 states, 256 updates | +0.000213 | +0.000076 | +0.000100 | -0.000125 | +0.000800 | 3 / 4 |
| Wider, 8,192 states, 1,024 updates | -0.000008 | -0.000225 | -0.000063 | +0.000196 | +0.000060 | 2 / 4 |
| Wider, 32,768 states, 256 updates | +0.000122 | -0.000089 | +0.000250 | +0.000023 | +0.000304 | 3 / 4 |
| Wider, 32,768 states, 1,024 updates | +0.000043 | +0.000087 | -0.000427 | +0.000246 | +0.000266 | 3 / 4 |
| More updates, width 16, 8,192 states | +0.000616 | +0.000997 | +0.000339 | +0.000316 | +0.000813 | 4 / 4 |
| More updates, width 16, 32,768 states | +0.000466 | +0.000089 | +0.001054 | +0.000093 | +0.000629 | 4 / 4 |
| More updates, width 48, 8,192 states | +0.000396 | +0.000696 | +0.000176 | +0.000637 | +0.000074 | 4 / 4 |
| More updates, width 48, 32,768 states | +0.000387 | +0.000264 | +0.000376 | +0.000316 | +0.000591 | 4 / 4 |

### Change in selected reward relative to the original sampler

The three columns use the corresponding motor count only. A motor count also identifies a subset of sensor layouts, so the columns cannot isolate the effect of adding a motor to an otherwise identical body.

| Width | States | Updates | One motor | Two motors | Three motors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 8,192 | 256 | +0.001718 | +0.003716 | +0.004099 |
| 16 | 8,192 | 1,024 | +0.001851 | +0.004384 | +0.005095 |
| 16 | 32,768 | 256 | +0.001668 | +0.003709 | +0.004398 |
| 16 | 32,768 | 1,024 | +0.001821 | +0.004185 | +0.005158 |
| 48 | 8,192 | 256 | +0.001688 | +0.003939 | +0.004533 |
| 48 | 8,192 | 1,024 | +0.001807 | +0.004499 | +0.004877 |
| 48 | 32,768 | 256 | +0.001697 | +0.003952 | +0.004372 |
| 48 | 32,768 | 1,024 | +0.001766 | +0.004137 | +0.005481 |

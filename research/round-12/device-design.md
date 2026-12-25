# Which files are compared after moving training to the GPU?

[Original coverage](coverage-design.md) · [Refinements](refinement-design.md) · [Learning from falls](recovery-design.md) · [Practice order](batching-design.md) · [Restarts](restart-design.md) · [Changes](changing-design.md)

Recorded on 25 December before running the new GPU implementation, before scoring any of the four follow-up panels and while the two unseen bodies remained sealed.

## Reason for the change

The processor reached 100°C under concurrent training and evaluation. We paused all five CPU training jobs. The three jobs feeding the GPU could run on one efficiency core while the card stayed busy. We reduced the load, kept the original CPU work on a restricted set of efficiency cores and moved the follow-up training to the GPU. This is a hardware decision. The controller, eligibility criteria, hypotheses, number of independent fits, training examples and evaluation starts remain the same.

At the change there were eight complete blocks of the original study, four more original weights from block 1248 and eleven completed but unscored follow-up weights. The latter are archived separately under `development/cpu-prefix` for provenance. Twin, Swing and Gentle finished on 1240, 1241 and 1246, Twin also finished on 1247 and Attached finished on 1240. Partial checkpoints for Twin 1242, Swing 1247 and Attached Focus 1240 reached 768, 768 and 128 steps respectively. We exclude every CPU follow-up from the registered comparisons and retrain every fit from its original parent. No follow-up result was used to choose which weights to keep.

## Two sets of controls

Numerical changes can change simulated contacts, commands and later states. The [precision check](review.md) demonstrates why a control needs the same execution path. A GPU run is a new fit even when its random inputs match.

| Measurement | Which Lag and Focus files it uses |
| --- | --- |
| Original six-way coverage, transfer, state distance, numerical derivative check and original history comparisons | Original CPU runs |
| Refinements, their transfer test, learning from falls, practice order, restarts and changing worlds, including their flight and adaptation visits | New GPU controls, paired by parent and exogenous draws |
| Fixed viewer files and the 19 sealed conditions | Original CPU Lag and Focus, plus the designated GPU follow-ups |

The new controls have distinct paths and digests. Share a control across follow-ups only when the recipe is identical. Never average CPU and GPU versions. Start all GPU runs from the same original frozen Long Changing weights, with fresh AdamW moments. Draw exogenous parameters and events on the CPU in the original order, including opportunity tapes and quotes. Keep the same world and record of the last packet across windows. Use the same objectives, bounds, 0.5 global clip, optimizer schedule, full 80 rows and 64 intervals as each registered recipe. Use the same GPU matrix precision and fused optimizer for both sides of each training contrast. Verify continuation from saved groups and compare captured and eager training before relying on the results.

Keep the sealed primary result tied to the original Lag files. The additional six conditions were already exploratory. The exact-file test assesses a particular set of installed files. Comparisons across devices in the development curves, exploratory history checks and fixed or sealed comparisons describe those files. They cannot isolate the effect of a training recipe. The two sets of controls add no new entrants to the sealed test. Keep its tasks hidden until the original panel of file hashes is frozen.

## Interpretation of the auxiliary loss

The collaborator revisited the proposed conflict between the flight and ordinary prediction gradients on one parent. When commands and context were controlled, even the sign of the estimate depended on the comparison. We withdraw that pilot as evidence for interference. The predeclared Quiet intervention remains an independent test of removing **all** auxiliary training on the rig. The experiment cannot by itself assign a result to particular forecasts.

## Development question about sample count

An independent collaborator measured 96 batches of 80 generated flight histories at frozen weights. They estimated that the squared mean gradient was only about 3.3% of the typical squared gradient on one batch for the parent and 0.9% for the original CPU Lag model, using control alone. Those are preliminary estimates supplied by the collaborator. Even an accurately estimated direction for the local training objective could harm recovery or control in a different simulator.

[McCandlish and colleagues](https://arxiv.org/abs/1812.06162) use gradient noise to estimate when adding more examples to an update becomes less useful. Their analysis motivates a larger batch and a measurement of gradient dispersion. It supplies no recommended value for this controller. [Malladi and colleagues](https://arxiv.org/abs/2205.10287) study scaling several Adam parameters together. A learning rate change alone is a limited stress test here. Our practice can carry the same world into four successive updates and can change the motor actions, states, rewards and contact decisions as the model learns.

Evidence from other flight tasks points in both directions. [Heeg and colleagues](https://arxiv.org/pdf/2410.15979#page=4) found very similar final performance among several numbers of parallel environments when backpropagating through a quadrotor simulation. Even one came close. [Back to Newton's Laws, Table S1](https://arxiv.org/html/2407.10648v2) reports 50,000 updates with 64 examples of 150 steps each. That is 480 million simulated steps in a different task. Neither study sets a target for our anonymous wiring, shared practice or crash recovery.

### One parent, six ways to spend the training budget

Specified before fitting these alternatives. Use fit 1240 only. Start from exactly the same Long Changing parent, flight distribution, four-window groups, ordinary ratio, and cost for additional readings as GPU Lag. Each update uses 64 ticks. A group of 80 here means simultaneous rows, including continuations. Four consecutive flight updates share the rig within each row. We do not count them as four independent bodies.

| Recipe | Rows | Updates | Initial rate | Local bound | Flight ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU Lag | 80 | 1,024 | .0007 | 4 | 2,621,440 |
| Wider batch, equal ticks | 1,024 | 80 | .0007 | 4 | 2,621,440 |
| Wider batch | 1,024 | 1,024 | .0007 | 4 | 33,554,432 |
| Wider batch, high rate | 1,024 | 1,024 | .0021 | 4 | 33,554,432 |
| Looser limit | 80 | 1,024 | .0007 | 16 | 2,621,440 |
| Wider batch, looser limit | 1,024 | 1,024 | .0007 | 16 | 33,554,432 |

The local derivative limit acts on both commands and memory. Divide it by rows times steps as in the original trainer. Keep the final parameter gradient norm limit at 0.5. Hold all AdamW settings fixed apart from the stated rates. Stretch the cosine over the scheduled number of updates in each row. The wider groups use the same generator and seeds but generate different arrays from the narrow batch. Within a batch size and matching update count the external draws match exactly. At equal ticks both the step count and the number of rate changes differ. At equal updates, the larger batches see 12.8 times as much experience. Neither contrast isolates the effect of variance in the optimizer.

Use the final files only. Score the parent and all six rows on the 24 development starts at 1280000–1280023 on eleven native bodies at both delays. Report flight reward, failures and clear visits, the ten other bodies, the rover, recovery after a tracker motor inversion and hidden goal reversal. For the latter checks use the first eight of the same starts. These starts and the hypothesis have already been explored. No significance claim, live default, new entrant to the sealed panel or choice of checkpoint follows from this screen. The design is separate from the [order comparison](batching-design.md) which uses fixed batch size throughout.

### Separating batch size and clipping

A second message from the collaborator pointed out that averaging more examples could reduce the typical gradient norm enough to escape the 0.5 limit. An unchanged threshold can therefore change the relative weight of flight and ordinary practice. We added these three checks before running the GPU schedules.

| Additional recipe | Rows | Updates | Initial rate | Parameter norm limit | Local bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wider batch, scaled clip | 1,024 | 1,024 | .0007 | 0.5 × √(80/1024) | 4 |
| Medium batch, scaled clip | 320 | 1,024 | .0007 | .25 | 4 |
| Medium batch, equal ticks and rate to Extended | 320 | 1,024 | .0004 | .5 | 4 |

The last row supplies the same 10,485,760 flight ticks as Extended with one quarter of the optimizer steps. Use Extended and GPU Lag from the follow-up comparison. Save the unclipped norm and multiplier at each optimizer step for fit 1240. Report the clipping rate and relative effect per layout. Scaling a single threshold does not guarantee that the two update distributions match.

For both Lag and Focus, compare the original CPU file with the new GPU version on the same eight original starts per fit and all eleven bodies, at both motor delays. Report each of the twelve paired differences. This measures sensitivity to the combined training implementation and arithmetic change. Two backends on the same draws are insufficient to estimate the full variance across retraining.

### Correcting the gradient estimate

The collaborator corrected the initial estimate by excluding comparisons within the same four windows and resampling entire groups. They reported about 3.4% for the parent and 0.9% for CPU Lag with motor and reading cost only. Their corresponding numbers for the full objective were 10.2% and 1.0%. The smaller mean gradient near the end could simply reflect learning. We will independently compute the same comparison at frozen weights, including an intermediate CPU Lag checkpoint at step 512. Use one host thread, stream 7700001, the 96 rig windows in the first 192 positions and derivatives after the local bounds and before the global clip. Each network drives its own lives. Measure agreement only between distinct groups and resample the 24 groups. Avoid extrapolating a precise number of useful rows when the estimate is near or below zero.

### Equal experience with a faster learning rate

Added before fitting any sample-count treatment. The collaborator pointed out that the wider updates get only one twelfth or one quarter as many optimizer steps at equal experience. Fixed rates answer whether simple batching works, yet the reduced step count could outweigh any improvement in gradient quality. Retain the fixed rates and add two further rows with the same draws and a higher initial rate.

| Matched to | Rows | Updates | Initial rate | Parameter norm limit | Local bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU Lag | 1,024 | 80 | .0007 × √(1024/80) | .5 | 4 |
| Extended | 320 | 1,024 | .0004 × √(320/80) | .5 | 4 |

Only the learning rate changes within each equal-experience pair of wide batches. This tests the rate component of a square-root scaling rule. We keep the original AdamW moments and epsilon. Success or failure here cannot validate or reject the full scaling prescription. The step count ratio for the first pair is exactly 12.8.

Use all 24 development starts for both tracker and goal changes. Show the previously specified first eight separately so that the effect of this change is visible. The collaborator measured substantial variation between sets of eight starts in the earlier trials. More starts improve the comparison for these files. All schedules still share a single parent, and every comparison on this page is exploratory.

### Does the same recipe keep improving?

The other possibility is that the 1,024-update runs stop too early. Our [earlier CPU pilot](development.md) still showed substantial movement between 1,024 and 4,096 updates of Extended. The independent collaborator suggested a fourfold extension as a check on this limit. We specified this addition after the first two GPU controls, Twin, Swing and Gentle had trained on fit 1240, before inspecting any scores for the new batch-size comparison or training its additional models.

From the same parent and stream, train **one** version of Extended with 16,384 updates, 80 rows, 64 ticks, initial rate .0004, local bound 4 and parameter norm limit .5. Stretch the original cosine schedule to the new duration. This gives 41,943,040 flight ticks and the same number on earlier bodies. Set aside snapshots at 1,024, 2,048, 4,096, 8,192 and 16,384 updates. Score each on the same 24 starts and show the same first-eight check. Record the full path, even if a shorter run looks better.

Compare the two 4,096-update files to see the effect of stretching the rate schedule at equal experience. Compare the next two doublings on the same trajectory, and compare the two full training endpoints. The latter comparison changes experience, optimizer steps and the rate schedule together. Include all eleven bodies and both adaptation checks. These are measurements of one training run. No selection, new deployment or change to the sealed panel follows.

For the main budget comparison, use **completed schedules** at 1,024 (Gentle), 4,096 (Extended) and 16,384 updates. All three use a full cosine from .0004. The intermediate measurements describe the course of the last run. They never substitute for the endpoint. Before fitting the 16,384-step version we set a descriptive threshold of +.10 over Extended for a substantial further flight improvement. This is motivated by the collaborator's estimate of variation across 24 development starts. Smaller gains remain uncertain. A gain on flight alone does not establish a general improvement.

For each start, average the two delay scores before taking the paired difference. Show its mean and the 2.5th and 97.5th percentiles over 20,000 resamples of the 24 start indices with replacement, using NumPy default_rng with seed 1281600. This interval measures variation across these familiar starts for two specific files. It cannot describe the variation across retraining.

## Matching the lower learning rate across all three batch sizes

Before the first additional batch-size run, we added a 1,024-row schedule at the same starting rate of 0.0004 as Gentle and the 320-row lower-rate schedule. All three have 1,024 updates, identical clipping and the same parent. The larger groups consume more simulated experience. Compare both against Gentle and compare 0.0007 against 0.0004 at 1,024 rows.

The independent reviewer found that taking a step of 0.001 from the parent could reduce flight reward even when the gradient direction was informative. Those steps used the control objective without optimizer momentum. They motivate an equal-rate control but cannot predict the best training schedule. All higher-rate tests and the original evaluation rules remain in place.

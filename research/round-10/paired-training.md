# Round 10 pilot · Can paired training teach a better response to a changed goal?

[Earlier paired test](twins.md) · [Relative ranking](relative.md) · [Training and replay](../../lab/continual/trust/paired_training.py) · [Tests](../../lab/tests/test_trust_paired_training.py) · [Evidence](data/paired-training.json.gz)

**Paired examples improved goal assignment on both seeds. The additional contrast loss made it worse.** After the first surprise, Twins improved the assignment measure D by 2.76% over its batching control. Mean cable cost fell just 0.28%, with opposite signs across the two fits, while ordinary development cost rose 0.60% on average and increased in both fits. This is a reason to test data composition further. Keep the existing live recommendation.

## Plan recorded before running the pilot

The [earlier paired test](twins.md) found that a history of recent outcomes can help a scorer select actions for two different goals while the body follows an identical trajectory. Can that skill improve if the same scorer sees matched situations during training? Test this in two exploratory fits. Keep the 22 methods and qualification rules of [Round 10](confirmation.md) unchanged.

Use frozen Round 9 Original bases 986 and 987. Post-train the existing `relative-regret` scorer with its 16 hidden units and 801 trainable parameters. Every treatment uses 32,768 training menus, eight complete passes, batches of 256, 1,024 Adam steps at 0.003 and the same initialization per seed. The scorer sees only the usual sixteen completed records and the forecasts for the current 19 or 21 commands. The simulator privately measures rewards for a two-step hold. No new inputs, parameters, decision code or special behavior at deployment.

| Treatment | Source of training examples | Ordering and objective |
| --- | --- | --- |
| Standard | Ordinary generated training split | Default independent row shuffle, original ranking loss |
| Batched | Exactly the same examples | Keep neighboring source pairs together for half of every batch, original loss |
| Twins | Retain half the original rows. Replace the paired half with reward twins | Same batch positions as Batched, original loss |
| Contrast | Exactly the same examples as Twins | Same batches as Twins, add a ranking loss on the difference between twins |

Each ordinary layout, family and checkpoint block contributes 256 menus. Retain the first 128 as the common half. For each pass shuffle the retained rows and the 8,192 adjacent two-row groups of the other half independently. Each batch contains 128 retained rows and 64 groups. Use that same order for Batched, Twins and Contrast. Batched controls for the change in order. The Twins comparison measures a change in the data distribution, including the prevalence and timing of changes, the driving policy and the fitted normalization statistics. The Contrast comparison isolates the loss on identical data. Match the number of examples and optimizer updates. The extra contrast requires additional arithmetic.

**Training pairs.** For each base, use a separate stream indexed by training layout and physics family. Use all four ordinary training layouts and four training families, with delays of 0 or 40 ms. Draw 64 base pairs per cell for 1,024 pairs. In A the target stays put and one reward is falsely reported for the opposite target. In B the target really reverses, and all reports are truthful. Randomly assign the unmodified Live driver in A to 32 pairs per cell and the driver in B to the other 32. Both copies execute that driver's chosen command for the entire trajectory. Require identical physical readings, action proposals and prior forecasts. The corrected forecasts may differ only after the reports distinguish the two goals. Score both twins at 1, 2, 3, 4, 6, 8, 12 and 16 reports since the event, including the surprise as report 1. This yields 16,384 menus, even if some observations are uninformative. The driver and event schedule only determine which training data we collect.

**Contrast.** For each paired menu form the score vector `s = predicted_A − predicted_B` and the target vector `y = measured_A − measured_B`. Divide the scores by the pooled root mean square of the existing centered prior and corrected scores across both twins, floored at 0.000001. For every pair of valid commands with `y[i] > y[j]`, give weight `y[i] − y[j]` to the following loss, averaging over all unordered valid pairs.

```text
softplus((s[j] − s[i]) / scale) − log(2)
```

The subtraction sets the value for tied contrasts to zero and leaves gradients unchanged. Identical predictions therefore yield zero contrast value. When a shared scorer has identical inputs, its two gradients also cancel. With distinct inputs, an initial tie can still be learned from. Command-independent offsets contribute nothing. On the paired half give equal weight to the usual loss and to the contrast. The full loss is ½ ordinary + ¼ ordinary ranking on twins + ¼ contrast. This objective may improve the directions of changes while sacrificing absolute choice quality.

**Evaluation.** Train all treatments before scoring. Use fresh ordinary development menus, 8,192 per seed, and the original [matched cable procedure](twins.md) on the same two development seeds. The cable bodies, 3 sensors with 4 motors and 7 sensors with 3 motors, and delays of 20 or 60 ms appear only in evaluation. Per fit use 256 fresh physical pairs, both driver paths and both twins. Score after 1, 2, 3, 4, 8, 16 and 24 completed reports. Show report 1 separately and weight the other six checkpoints equally in the summary, regardless of spacing. Original and Prior give unchanged reference points.

Let a and b be the chosen commands for A and B. Use the paired measure `D = ((Y_A(a) − Y_A(b)) + (Y_B(b) − Y_B(a))) / 2`. Larger D means more benefit from assigning those two commands to their own worlds. Also report the mean reward missed relative to each menu’s best valid action for A, B and their average. Lower missed reward is better. Repeat while swapping only the extra history records and keeping each menu's own correction intact. Report 1 must give identical decisions, zero D and no swap effect. A swap can create an inconsistent input. Both trajectories are supplied by the existing drivers, so this cannot establish autonomous recovery. Retain all ties and all fits. Two training seeds support a pilot only.

## What changed

**The order control mattered.** The ordinary Batched control reduced cable cost by 0.93% and increased D by 6.20% against Standard. That is a larger change than replacing half of its examples with matched pairs. Both fits moved in the same direction. Grouping, update order and small numerical effects of computing normalization in a different row order can all matter. Two seeds cannot tell us whether this particular schedule is reliably better.

**Timing matters for the data change.** On the third report, Twins improved D on both fits against Batched and cut mean cable cost by 0.000724. The largest gains for true reversals came from fit 987. At report 24, beyond the last paired training checkpoint, D fell and absolute cost rose on both fits. Over the six checkpoints after report 1, the cost of a false reward rose on both fits. True reversal cost fell on 987 and was essentially flat on 986. Gains on the paired test thus came with a cost elsewhere.

**The extra loss made history swaps more disruptive.** Against Twins, Contrast reduced D by 5.40% on average and increased cable cost by 0.70% and ordinary development cost by 0.59%. All three directions held for each seed. The penalty for exchanging the extra history increased again. A larger penalty alone is weak evidence of useful adaptation. Here part of that increase came from poorer decisions with mismatched evidence.

The most promising follow-up would test whether batching alone helps on fresh fits and whether a smaller paired fraction can retain the early reversal improvement without the ordinary and late losses. Freeze those comparisons before evaluation. No new treatment is selected here.

## Reproduce the pilot

The [ordinary generator](../../lab/continual/trust/generate.py) uses training stream 10012 and development stream 10013. Training pairs use `[fit, 10046, layout, family]` and the [held-out cable assay](../../lab/continual/trust/twins.py) uses `[fit, 10041, layout]`. Both use development bases 986 and 987, disjoint from the assay’s 1000–1011 and 1020–1031 fits. The paired generator verifies shared physical state, proposals, prior predictions and the first outcomes of the chosen commands against private copies. Neither the unchosen labels nor the pairing information are arguments to the deployed scorer.

To check the aggregate cells, base identities, data pairing, checkpoint counts, schedule, causal checks at the first report, bounds, per-goal identities and generated tables offline, run the following from the repository root. This check uses the [archived base metadata](../round-9/data/replication.json) and the compressed pilot results. Regenerating the trajectories and verifying those raw hashes requires the full run.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.trust.paired_training --check
```

For the complete experiment, use the [Round 9 training environment](../round-9/reproduce.md#train-one-pair) with the two original source files and their metadata, or rebuild them with the first Python command. The runs here used a single RTX 4080 SUPER and one CPU math thread. Training used float32 and the existing deployment functions used NumPy float64. The training-only `fit(case, history, menu, rewards, *, seed, device)` returns the usual weight dictionary. Use `compose` to prepare the mixed rows. Evaluation calls `scoring.Rule("relative-regret", weights)` for every learned treatment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=lab/.cache/r9/env/bin/python
test -x "$py" || py=lab/.cache/r7/env/bin/python
"$py" -W error -m lab.continual.adaptation.study train --cohort replication --cases original --inits 986 987 --resume
"$py" -W error -m unittest -v lab.tests.test_trust_paired_training lab.tests.test_trust_relative
nice -n 15 "$py" -u -W error -m lab.continual.trust.paired_training --run --device cuda
.venv/bin/python -W error -m lab.continual.trust.paired_training --compare
```

The run saves local weights and results under `lab/.cache/r10/paired-training/`. The comparison checks all archived fields apart from elapsed times. A second full run on this machine reproduced the training data fingerprints, all eight sets of weights, every selection fingerprint and every result cell exactly. The batched trainer also matched the original optimizer output exactly when a test supplied the standard ordering. Floating-point trajectories can differ across devices. The separate `--publish` command rebuilds the archived evidence and tables from the local run.

## Measured outcomes

**Reward figures are in thousandths.** A cost of 34 means 0.034 missed reward per choice. Cable averages the decisions at reports 2, 3, 4, 8, 16 and 24. Ordinary averages all 8,192 development decisions per fit. Live always uses the corrected forecast. Prior omits the correction.

A is the single false reward. B is a genuine reversal. Swap exchanges only the extra histories. History gain is swap cost minus matched cable cost. Random assignment is cable cost plus D/2, the expected cost of randomly exchanging the two already chosen commands half the time. This separates their general usefulness from assigning them to the correct goal.

| Method | Ordinary | Cable | D | A cost | B cost | Swap cost | Swap D | History gain | Random assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 43.306 | 38.820 | 0.000 | 48.258 | 29.383 | 38.820 | 0.000 | 0.000 | 38.820 |
| Live | 30.207 | 34.991 | 9.393 | 40.972 | 29.011 | 34.991 | 9.393 | 0.000 | 39.688 |
| Standard | 29.924 | 34.439 | 8.982 | 40.929 | 27.950 | 35.307 | 7.263 | 0.867 | 38.930 |
| Batched | 29.906 | 34.121 | 9.539 | 40.374 | 27.867 | 35.414 | 6.861 | 1.294 | 38.890 |
| Twins | 30.087 | 34.026 | 9.803 | 40.476 | 27.577 | 35.680 | 6.087 | 1.654 | 38.928 |
| Contrast | 30.265 | 34.266 | 9.274 | 40.984 | 27.548 | 36.056 | 5.461 | 1.790 | 38.903 |

### What changed at each step?

Each row subtracts the named control from the treatment. Negative cost changes are improvements. Positive D changes favor correct assignment. A larger history gain can also arise from a deterioration when the history is exchanged.

| Difference | Fit | Δ ordinary | Δ cable | Δ D | Δ A cost | Δ B cost | Δ history gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Batched − Standard | 986 | -0.017 | -0.459 | +0.184 | -0.537 | -0.382 | +0.396 |
| Batched − Standard | 987 | -0.018 | -0.179 | +0.930 | -0.572 | +0.215 | +0.457 |
| Twins − Batched | 986 | +0.137 | +0.100 | +0.097 | +0.195 | +0.006 | +0.183 |
| Twins − Batched | 987 | +0.224 | -0.288 | +0.430 | +0.009 | -0.586 | +0.537 |
| Contrast − Twins | 986 | +0.186 | +0.342 | -0.571 | +0.571 | +0.113 | +0.064 |
| Contrast − Twins | 987 | +0.171 | +0.137 | -0.487 | +0.445 | -0.171 | +0.208 |

### By completed report, pooled over both fits

The second report distinguished 2,048 of 2,048 training pairs and 512 of 512 held-out physical pairs. Each held-out checkpoint includes 1,024 paired choices counting the two driver paths. Those paths can coincide. The first report gave identical choices, as required. The different-command rate compares twins. The swap rate counts individual decisions affected by exchanging the additional histories.

| Reports | Method | Cost | D | Swap cost | Swap D | Different commands | Changed on swap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Prior | 38.141 | 0.000 | 38.141 | 0.000 | 0.0% | 0.0% |
| 1 | Live | 38.352 | 0.000 | 38.352 | 0.000 | 0.0% | 0.0% |
| 1 | Standard | 38.092 | 0.000 | 38.092 | 0.000 | 0.0% | 0.0% |
| 1 | Batched | 38.461 | 0.000 | 38.461 | 0.000 | 0.0% | 0.0% |
| 1 | Twins | 38.752 | 0.000 | 38.752 | 0.000 | 0.0% | 0.0% |
| 1 | Contrast | 38.625 | 0.000 | 38.625 | 0.000 | 0.0% | 0.0% |
| 2 | Prior | 38.669 | 0.000 | 38.669 | 0.000 | 0.0% | 0.0% |
| 2 | Live | 39.735 | 2.142 | 39.735 | 2.142 | 46.5% | 0.0% |
| 2 | Standard | 38.705 | 1.841 | 38.502 | 1.087 | 39.3% | 16.7% |
| 2 | Batched | 37.577 | 3.961 | 38.607 | 0.708 | 40.2% | 16.5% |
| 2 | Twins | 37.453 | 3.980 | 39.776 | -1.106 | 40.8% | 19.9% |
| 2 | Contrast | 37.406 | 3.976 | 39.879 | -1.408 | 38.5% | 18.5% |
| 3 | Prior | 38.115 | 0.000 | 38.115 | 0.000 | 0.0% | 0.0% |
| 3 | Live | 38.366 | 2.887 | 38.366 | 2.887 | 52.6% | 0.0% |
| 3 | Standard | 37.573 | 2.747 | 38.708 | -0.588 | 46.3% | 15.7% |
| 3 | Batched | 37.002 | 3.632 | 38.384 | -0.603 | 45.3% | 16.7% |
| 3 | Twins | 36.279 | 4.532 | 38.508 | -0.740 | 45.0% | 18.7% |
| 3 | Contrast | 37.350 | 3.273 | 38.335 | -0.172 | 43.1% | 20.0% |
| 4 | Prior | 41.632 | 0.000 | 41.632 | 0.000 | 0.0% | 0.0% |
| 4 | Live | 39.064 | 5.458 | 39.064 | 5.458 | 53.1% | 0.0% |
| 4 | Standard | 38.026 | 6.022 | 40.708 | 1.260 | 49.9% | 14.9% |
| 4 | Batched | 38.600 | 5.698 | 41.246 | 0.627 | 48.8% | 17.4% |
| 4 | Twins | 37.893 | 6.685 | 41.230 | 0.241 | 49.0% | 20.1% |
| 4 | Contrast | 38.171 | 6.354 | 42.199 | -0.698 | 47.1% | 19.7% |
| 8 | Prior | 39.058 | 0.000 | 39.058 | 0.000 | 0.0% | 0.0% |
| 8 | Live | 35.116 | 10.740 | 35.116 | 10.740 | 62.6% | 0.0% |
| 8 | Standard | 34.941 | 9.597 | 36.113 | 7.854 | 56.8% | 12.3% |
| 8 | Batched | 34.474 | 9.757 | 35.545 | 8.175 | 55.8% | 13.6% |
| 8 | Twins | 34.940 | 9.752 | 36.049 | 6.878 | 57.0% | 16.4% |
| 8 | Contrast | 34.847 | 9.511 | 35.807 | 6.805 | 53.5% | 17.9% |
| 16 | Prior | 39.650 | 0.000 | 39.650 | 0.000 | 0.0% | 0.0% |
| 16 | Live | 30.473 | 17.571 | 30.473 | 17.571 | 56.2% | 0.0% |
| 16 | Standard | 30.638 | 16.090 | 30.810 | 16.404 | 51.4% | 7.5% |
| 16 | Batched | 30.372 | 16.397 | 31.768 | 14.955 | 52.0% | 10.3% |
| 16 | Twins | 30.484 | 16.789 | 30.657 | 16.103 | 52.8% | 10.7% |
| 16 | Contrast | 30.577 | 16.247 | 31.296 | 15.021 | 50.3% | 12.5% |
| 24 | Prior | 35.796 | 0.000 | 35.796 | 0.000 | 0.0% | 0.0% |
| 24 | Live | 27.193 | 17.561 | 27.193 | 17.561 | 59.5% | 0.0% |
| 24 | Standard | 26.754 | 17.594 | 26.999 | 17.563 | 56.1% | 6.0% |
| 24 | Batched | 26.698 | 17.790 | 26.936 | 17.304 | 57.6% | 6.5% |
| 24 | Twins | 27.109 | 17.078 | 27.860 | 15.145 | 57.1% | 10.8% |
| 24 | Contrast | 27.243 | 16.281 | 28.817 | 13.217 | 55.9% | 12.1% |

### By training fit and goal

For each goal the D term is the true reward of the command chosen in that world minus the reward of the command chosen in the other world, measured in the first world. Average A and B to obtain D. The first report marks the event itself. No hidden event flag enters the model.

#### Fit 986

| Method | Ordinary | Cable | D | A cost | B cost | Swap cost | Swap D | History gain | Random assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 44.398 | 40.244 | 0.000 | 50.383 | 30.104 | 40.244 | 0.000 | 0.000 | 40.244 |
| Live | 30.707 | 36.159 | 8.851 | 42.688 | 29.630 | 36.159 | 8.851 | 0.000 | 40.585 |
| Standard | 30.399 | 35.341 | 9.245 | 42.072 | 28.610 | 36.255 | 7.382 | 0.914 | 39.963 |
| Batched | 30.382 | 34.881 | 9.429 | 41.535 | 28.228 | 36.191 | 7.159 | 1.310 | 39.596 |
| Twins | 30.519 | 34.982 | 9.526 | 41.730 | 28.234 | 36.474 | 6.218 | 1.493 | 39.745 |
| Contrast | 30.706 | 35.323 | 8.956 | 42.300 | 28.347 | 36.880 | 5.663 | 1.557 | 39.801 |

<details>
<summary>Paired outcomes · Fit 986 by report</summary>

| Reports | Method | Cost | D | Swap cost | Swap D | Different commands | Changed on swap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Prior | 35.087 | 0.000 | 35.087 | 0.000 | 0.0% | 0.0% |
| 1 | Live | 36.776 | 0.000 | 36.776 | 0.000 | 0.0% | 0.0% |
| 1 | Standard | 35.819 | 0.000 | 35.819 | 0.000 | 0.0% | 0.0% |
| 1 | Batched | 36.386 | 0.000 | 36.386 | 0.000 | 0.0% | 0.0% |
| 1 | Twins | 36.649 | 0.000 | 36.649 | 0.000 | 0.0% | 0.0% |
| 1 | Contrast | 36.613 | 0.000 | 36.613 | 0.000 | 0.0% | 0.0% |
| 2 | Prior | 38.818 | 0.000 | 38.818 | 0.000 | 0.0% | 0.0% |
| 2 | Live | 39.376 | 1.111 | 39.376 | 1.111 | 43.4% | 0.0% |
| 2 | Standard | 39.022 | 0.078 | 37.781 | 0.873 | 37.5% | 15.4% |
| 2 | Batched | 38.071 | 1.026 | 36.862 | 2.112 | 37.1% | 16.0% |
| 2 | Twins | 37.437 | 1.926 | 37.877 | -0.201 | 37.9% | 16.8% |
| 2 | Contrast | 37.638 | 1.994 | 37.848 | -0.076 | 37.9% | 15.2% |
| 3 | Prior | 39.521 | 0.000 | 39.521 | 0.000 | 0.0% | 0.0% |
| 3 | Live | 40.857 | 0.749 | 40.857 | 0.749 | 49.8% | 0.0% |
| 3 | Standard | 38.823 | 2.400 | 41.137 | -2.130 | 45.5% | 13.7% |
| 3 | Batched | 37.633 | 3.422 | 40.481 | -2.041 | 43.9% | 16.0% |
| 3 | Twins | 37.621 | 3.772 | 39.624 | -1.525 | 44.1% | 16.3% |
| 3 | Contrast | 38.898 | 2.441 | 39.303 | -0.526 | 41.8% | 17.1% |
| 4 | Prior | 44.692 | 0.000 | 44.692 | 0.000 | 0.0% | 0.0% |
| 4 | Live | 40.094 | 6.577 | 40.094 | 6.577 | 50.8% | 0.0% |
| 4 | Standard | 39.170 | 8.515 | 42.428 | 2.531 | 50.4% | 14.6% |
| 4 | Batched | 39.312 | 8.030 | 43.236 | 0.818 | 47.9% | 17.8% |
| 4 | Twins | 39.500 | 8.134 | 43.036 | 0.962 | 48.6% | 18.0% |
| 4 | Contrast | 39.314 | 8.024 | 45.092 | -1.012 | 47.9% | 17.8% |
| 8 | Prior | 39.153 | 0.000 | 39.153 | 0.000 | 0.0% | 0.0% |
| 8 | Live | 35.539 | 10.231 | 35.539 | 10.231 | 64.8% | 0.0% |
| 8 | Standard | 35.001 | 9.559 | 36.143 | 7.807 | 60.9% | 11.8% |
| 8 | Batched | 34.579 | 9.236 | 35.860 | 7.880 | 59.0% | 15.1% |
| 8 | Twins | 34.844 | 9.183 | 36.499 | 6.559 | 59.8% | 14.5% |
| 8 | Contrast | 35.226 | 8.458 | 35.844 | 6.853 | 55.9% | 17.1% |
| 16 | Prior | 41.583 | 0.000 | 41.583 | 0.000 | 0.0% | 0.0% |
| 16 | Live | 32.376 | 16.843 | 32.376 | 16.843 | 59.4% | 0.0% |
| 16 | Standard | 31.710 | 17.059 | 31.900 | 17.301 | 56.6% | 6.3% |
| 16 | Batched | 31.584 | 16.983 | 32.380 | 16.833 | 56.8% | 9.1% |
| 16 | Twins | 31.622 | 17.167 | 32.241 | 16.435 | 56.8% | 8.6% |
| 16 | Contrast | 32.176 | 15.954 | 32.817 | 15.421 | 53.7% | 11.3% |
| 24 | Prior | 37.697 | 0.000 | 37.697 | 0.000 | 0.0% | 0.0% |
| 24 | Live | 28.712 | 17.595 | 28.712 | 17.595 | 59.2% | 0.0% |
| 24 | Standard | 28.319 | 17.861 | 28.140 | 17.909 | 57.6% | 4.8% |
| 24 | Batched | 28.111 | 17.879 | 28.330 | 17.349 | 57.8% | 5.7% |
| 24 | Twins | 28.866 | 16.977 | 29.570 | 15.076 | 58.4% | 9.5% |
| 24 | Contrast | 28.688 | 16.862 | 30.378 | 13.316 | 57.8% | 11.9% |

</details>

<details>
<summary>A · False reward · Fit 986 by report</summary>

| Reports | Method | Cost | D term | Swap cost | Swap D term |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Prior | 46.017 | 0.000 | 46.017 | 0.000 |
| 1 | Live | 41.187 | 0.000 | 41.187 | 0.000 |
| 1 | Standard | 44.127 | 0.000 | 44.127 | 0.000 |
| 1 | Batched | 44.659 | 0.000 | 44.659 | 0.000 |
| 1 | Twins | 45.701 | 0.000 | 45.701 | 0.000 |
| 1 | Contrast | 45.296 | 0.000 | 45.296 | 0.000 |
| 2 | Prior | 52.518 | 0.000 | 52.518 | 0.000 |
| 2 | Live | 51.084 | -2.225 | 51.084 | -2.225 |
| 2 | Standard | 52.157 | -1.309 | 50.038 | -0.007 |
| 2 | Batched | 50.969 | -0.656 | 47.920 | 2.698 |
| 2 | Twins | 49.887 | 1.639 | 50.411 | -1.683 |
| 2 | Contrast | 50.157 | 0.996 | 49.337 | 0.121 |
| 3 | Prior | 52.669 | 0.000 | 52.669 | 0.000 |
| 3 | Live | 50.819 | -0.767 | 50.819 | -0.767 |
| 3 | Standard | 47.759 | 2.810 | 51.220 | -2.936 |
| 3 | Batched | 46.937 | 3.583 | 49.903 | -1.698 |
| 3 | Twins | 47.440 | 3.092 | 48.364 | -0.710 |
| 3 | Contrast | 49.091 | 1.653 | 48.180 | 0.768 |
| 4 | Prior | 62.388 | 0.000 | 62.388 | 0.000 |
| 4 | Live | 48.871 | 8.532 | 48.871 | 8.532 |
| 4 | Standard | 49.513 | 10.755 | 53.906 | 3.714 |
| 4 | Batched | 50.006 | 10.345 | 55.170 | 1.699 |
| 4 | Twins | 50.014 | 9.890 | 54.653 | 2.616 |
| 4 | Contrast | 50.447 | 9.626 | 58.587 | -0.327 |
| 8 | Prior | 47.116 | 0.000 | 47.116 | 0.000 |
| 8 | Live | 41.923 | 8.757 | 41.923 | 8.757 |
| 8 | Standard | 40.822 | 9.215 | 42.994 | 7.381 |
| 8 | Batched | 40.077 | 8.900 | 42.957 | 6.862 |
| 8 | Twins | 40.817 | 8.679 | 44.060 | 6.044 |
| 8 | Contrast | 41.516 | 7.768 | 43.255 | 6.802 |
| 16 | Prior | 48.445 | 0.000 | 48.445 | 0.000 |
| 16 | Live | 36.248 | 17.146 | 36.248 | 17.146 |
| 16 | Standard | 35.285 | 18.046 | 35.440 | 18.124 |
| 16 | Batched | 34.757 | 18.331 | 35.929 | 17.651 |
| 16 | Twins | 34.773 | 18.463 | 36.331 | 16.746 |
| 16 | Contrast | 35.681 | 17.488 | 37.086 | 15.556 |
| 24 | Prior | 39.166 | 0.000 | 39.166 | 0.000 |
| 24 | Live | 27.183 | 19.975 | 27.183 | 19.975 |
| 24 | Standard | 26.895 | 19.860 | 26.806 | 19.789 |
| 24 | Batched | 26.463 | 20.104 | 26.961 | 19.004 |
| 24 | Twins | 27.448 | 19.254 | 28.991 | 16.424 |
| 24 | Contrast | 26.909 | 19.308 | 29.743 | 14.458 |

</details>

<details>
<summary>B · Reversal · Fit 986 by report</summary>

| Reports | Method | Cost | D term | Swap cost | Swap D term |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Prior | 24.157 | 0.000 | 24.157 | 0.000 |
| 1 | Live | 32.365 | 0.000 | 32.365 | 0.000 |
| 1 | Standard | 27.511 | 0.000 | 27.511 | 0.000 |
| 1 | Batched | 28.113 | 0.000 | 28.113 | 0.000 |
| 1 | Twins | 27.598 | 0.000 | 27.598 | 0.000 |
| 1 | Contrast | 27.929 | 0.000 | 27.929 | 0.000 |
| 2 | Prior | 25.118 | 0.000 | 25.118 | 0.000 |
| 2 | Live | 27.668 | 4.447 | 27.668 | 4.447 |
| 2 | Standard | 25.887 | 1.465 | 25.523 | 1.753 |
| 2 | Batched | 25.173 | 2.708 | 25.805 | 1.527 |
| 2 | Twins | 24.987 | 2.213 | 25.343 | 1.280 |
| 2 | Contrast | 25.119 | 2.991 | 26.359 | -0.273 |
| 3 | Prior | 26.373 | 0.000 | 26.373 | 0.000 |
| 3 | Live | 30.895 | 2.265 | 30.895 | 2.265 |
| 3 | Standard | 29.887 | 1.989 | 31.053 | -1.325 |
| 3 | Batched | 28.329 | 3.262 | 31.059 | -2.383 |
| 3 | Twins | 27.801 | 4.451 | 30.883 | -2.340 |
| 3 | Contrast | 28.705 | 3.230 | 30.425 | -1.821 |
| 4 | Prior | 26.996 | 0.000 | 26.996 | 0.000 |
| 4 | Live | 31.317 | 4.622 | 31.317 | 4.622 |
| 4 | Standard | 28.827 | 6.274 | 30.951 | 1.347 |
| 4 | Batched | 28.618 | 5.715 | 31.301 | -0.063 |
| 4 | Twins | 28.986 | 6.378 | 31.420 | -0.692 |
| 4 | Contrast | 28.181 | 6.423 | 31.598 | -1.697 |
| 8 | Prior | 31.190 | 0.000 | 31.190 | 0.000 |
| 8 | Live | 29.156 | 11.705 | 29.156 | 11.705 |
| 8 | Standard | 29.180 | 9.904 | 29.292 | 8.233 |
| 8 | Batched | 29.080 | 9.571 | 28.762 | 8.899 |
| 8 | Twins | 28.872 | 9.687 | 28.938 | 7.074 |
| 8 | Contrast | 28.936 | 9.149 | 28.434 | 6.904 |
| 16 | Prior | 34.721 | 0.000 | 34.721 | 0.000 |
| 16 | Live | 28.504 | 16.540 | 28.504 | 16.540 |
| 16 | Standard | 28.135 | 16.073 | 28.361 | 16.478 |
| 16 | Batched | 28.410 | 15.636 | 28.830 | 16.014 |
| 16 | Twins | 28.472 | 15.870 | 28.151 | 16.125 |
| 16 | Contrast | 28.671 | 14.420 | 28.547 | 15.287 |
| 24 | Prior | 36.228 | 0.000 | 36.228 | 0.000 |
| 24 | Live | 30.241 | 15.214 | 30.241 | 15.214 |
| 24 | Standard | 29.743 | 15.862 | 29.473 | 16.030 |
| 24 | Batched | 29.758 | 15.654 | 29.698 | 15.694 |
| 24 | Twins | 30.284 | 14.699 | 30.148 | 13.727 |
| 24 | Contrast | 30.467 | 14.415 | 31.013 | 12.175 |

</details>

#### Fit 987

| Method | Ordinary | Cable | D | A cost | B cost | Swap cost | Swap D | History gain | Random assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 42.213 | 37.397 | 0.000 | 46.132 | 28.661 | 37.397 | 0.000 | 0.000 | 37.397 |
| Live | 29.708 | 33.823 | 9.935 | 39.256 | 28.391 | 33.823 | 9.935 | 0.000 | 38.791 |
| Standard | 29.448 | 33.538 | 8.718 | 39.785 | 27.291 | 34.359 | 7.145 | 0.821 | 37.897 |
| Batched | 29.430 | 33.360 | 9.649 | 39.214 | 27.506 | 34.637 | 6.563 | 1.278 | 38.184 |
| Twins | 29.654 | 33.071 | 10.079 | 39.223 | 26.919 | 34.885 | 5.956 | 1.814 | 38.110 |
| Contrast | 29.825 | 33.208 | 9.592 | 39.667 | 26.748 | 35.231 | 5.259 | 2.023 | 38.004 |

<details>
<summary>Paired outcomes · Fit 987 by report</summary>

| Reports | Method | Cost | D | Swap cost | Swap D | Different commands | Changed on swap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Prior | 41.194 | 0.000 | 41.194 | 0.000 | 0.0% | 0.0% |
| 1 | Live | 39.929 | 0.000 | 39.929 | 0.000 | 0.0% | 0.0% |
| 1 | Standard | 40.365 | 0.000 | 40.365 | 0.000 | 0.0% | 0.0% |
| 1 | Batched | 40.536 | 0.000 | 40.536 | 0.000 | 0.0% | 0.0% |
| 1 | Twins | 40.855 | 0.000 | 40.855 | 0.000 | 0.0% | 0.0% |
| 1 | Contrast | 40.638 | 0.000 | 40.638 | 0.000 | 0.0% | 0.0% |
| 2 | Prior | 38.520 | 0.000 | 38.520 | 0.000 | 0.0% | 0.0% |
| 2 | Live | 40.095 | 3.174 | 40.095 | 3.174 | 49.6% | 0.0% |
| 2 | Standard | 38.388 | 3.604 | 39.224 | 1.302 | 41.0% | 18.0% |
| 2 | Batched | 37.083 | 6.896 | 40.352 | -0.696 | 43.4% | 17.0% |
| 2 | Twins | 37.469 | 6.033 | 41.674 | -2.011 | 43.8% | 23.0% |
| 2 | Contrast | 37.173 | 5.959 | 41.910 | -2.741 | 39.1% | 21.7% |
| 3 | Prior | 36.710 | 0.000 | 36.710 | 0.000 | 0.0% | 0.0% |
| 3 | Live | 35.875 | 5.024 | 35.875 | 5.024 | 55.5% | 0.0% |
| 3 | Standard | 36.323 | 3.094 | 36.280 | 0.954 | 47.1% | 17.7% |
| 3 | Batched | 36.372 | 3.842 | 36.287 | 0.834 | 46.7% | 17.5% |
| 3 | Twins | 34.937 | 5.292 | 37.393 | 0.045 | 45.9% | 21.1% |
| 3 | Contrast | 35.802 | 4.104 | 37.367 | 0.182 | 44.3% | 22.9% |
| 4 | Prior | 38.573 | 0.000 | 38.573 | 0.000 | 0.0% | 0.0% |
| 4 | Live | 38.034 | 4.338 | 38.034 | 4.338 | 55.5% | 0.0% |
| 4 | Standard | 36.882 | 3.530 | 38.988 | -0.011 | 49.4% | 15.1% |
| 4 | Batched | 37.888 | 3.365 | 39.257 | 0.435 | 49.8% | 17.0% |
| 4 | Twins | 36.287 | 5.236 | 39.424 | -0.479 | 49.4% | 22.2% |
| 4 | Contrast | 37.028 | 4.683 | 39.305 | -0.384 | 46.3% | 21.7% |
| 8 | Prior | 38.963 | 0.000 | 38.963 | 0.000 | 0.0% | 0.0% |
| 8 | Live | 34.693 | 11.249 | 34.693 | 11.249 | 60.4% | 0.0% |
| 8 | Standard | 34.881 | 9.635 | 36.083 | 7.902 | 52.7% | 12.8% |
| 8 | Batched | 34.369 | 10.278 | 35.230 | 8.470 | 52.5% | 12.1% |
| 8 | Twins | 35.036 | 10.321 | 35.600 | 7.197 | 54.3% | 18.4% |
| 8 | Contrast | 34.468 | 10.565 | 35.771 | 6.757 | 51.2% | 18.7% |
| 16 | Prior | 37.717 | 0.000 | 37.717 | 0.000 | 0.0% | 0.0% |
| 16 | Live | 28.569 | 18.298 | 28.569 | 18.298 | 53.1% | 0.0% |
| 16 | Standard | 29.565 | 15.121 | 29.720 | 15.507 | 46.1% | 8.6% |
| 16 | Batched | 29.161 | 15.810 | 31.156 | 13.077 | 47.1% | 11.5% |
| 16 | Twins | 29.345 | 16.411 | 29.073 | 15.771 | 48.8% | 12.9% |
| 16 | Contrast | 28.979 | 16.540 | 29.775 | 14.621 | 46.9% | 13.6% |
| 24 | Prior | 33.896 | 0.000 | 33.896 | 0.000 | 0.0% | 0.0% |
| 24 | Live | 25.674 | 17.528 | 25.674 | 17.528 | 59.8% | 0.0% |
| 24 | Standard | 25.189 | 17.328 | 25.858 | 17.217 | 54.5% | 7.2% |
| 24 | Batched | 25.284 | 17.701 | 25.543 | 17.259 | 57.4% | 7.3% |
| 24 | Twins | 25.352 | 17.179 | 26.150 | 15.214 | 55.9% | 12.1% |
| 24 | Contrast | 25.797 | 15.700 | 27.256 | 13.118 | 53.9% | 12.3% |

</details>

<details>
<summary>A · False reward · Fit 987 by report</summary>

| Reports | Method | Cost | D term | Swap cost | Swap D term |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Prior | 56.070 | 0.000 | 56.070 | 0.000 |
| 1 | Live | 41.348 | 0.000 | 41.348 | 0.000 |
| 1 | Standard | 48.643 | 0.000 | 48.643 | 0.000 |
| 1 | Batched | 49.096 | 0.000 | 49.096 | 0.000 |
| 1 | Twins | 49.774 | 0.000 | 49.774 | 0.000 |
| 1 | Contrast | 50.245 | 0.000 | 50.245 | 0.000 |
| 2 | Prior | 53.737 | 0.000 | 53.737 | 0.000 |
| 2 | Live | 49.125 | 1.728 | 49.125 | 1.728 |
| 2 | Standard | 50.321 | 2.698 | 50.373 | 0.992 |
| 2 | Batched | 47.661 | 6.979 | 51.241 | -1.605 |
| 2 | Twins | 49.082 | 4.687 | 53.029 | -2.752 |
| 2 | Contrast | 48.999 | 4.171 | 53.688 | -3.277 |
| 3 | Prior | 48.681 | 0.000 | 48.681 | 0.000 |
| 3 | Live | 45.106 | 3.655 | 45.106 | 3.655 |
| 3 | Standard | 45.848 | 2.837 | 46.987 | -1.650 |
| 3 | Batched | 45.748 | 3.906 | 45.982 | -0.436 |
| 3 | Twins | 45.170 | 4.490 | 47.393 | 0.231 |
| 3 | Contrast | 46.558 | 3.114 | 48.408 | -0.644 |
| 4 | Prior | 49.314 | 0.000 | 49.314 | 0.000 |
| 4 | Live | 45.902 | 3.988 | 45.902 | 3.988 |
| 4 | Standard | 44.906 | 3.047 | 46.737 | 0.910 |
| 4 | Batched | 46.550 | 3.368 | 47.512 | 1.705 |
| 4 | Twins | 44.828 | 4.843 | 47.249 | 0.753 |
| 4 | Contrast | 45.663 | 4.517 | 47.482 | 0.662 |
| 8 | Prior | 45.683 | 0.000 | 45.683 | 0.000 |
| 8 | Live | 39.345 | 9.009 | 39.345 | 9.009 |
| 8 | Standard | 40.067 | 7.851 | 41.268 | 6.687 |
| 8 | Batched | 39.572 | 8.260 | 39.967 | 7.625 |
| 8 | Twins | 40.032 | 8.159 | 41.074 | 6.078 |
| 8 | Contrast | 39.662 | 8.132 | 40.727 | 6.009 |
| 16 | Prior | 42.624 | 0.000 | 42.624 | 0.000 |
| 16 | Live | 29.341 | 19.579 | 29.341 | 19.579 |
| 16 | Standard | 31.194 | 16.164 | 30.487 | 17.192 |
| 16 | Batched | 29.615 | 17.024 | 34.035 | 13.188 |
| 16 | Twins | 30.253 | 17.411 | 30.002 | 16.850 |
| 16 | Contrast | 30.102 | 17.668 | 30.877 | 15.689 |
| 24 | Prior | 36.753 | 0.000 | 36.753 | 0.000 |
| 24 | Live | 26.717 | 18.599 | 26.717 | 18.599 |
| 24 | Standard | 26.376 | 18.025 | 26.508 | 18.626 |
| 24 | Batched | 26.136 | 18.563 | 26.110 | 18.652 |
| 24 | Twins | 25.973 | 18.515 | 27.969 | 15.261 |
| 24 | Contrast | 27.021 | 16.435 | 29.372 | 13.477 |

</details>

<details>
<summary>B · Reversal · Fit 987 by report</summary>

| Reports | Method | Cost | D term | Swap cost | Swap D term |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Prior | 26.319 | 0.000 | 26.319 | 0.000 |
| 1 | Live | 38.509 | 0.000 | 38.509 | 0.000 |
| 1 | Standard | 32.086 | 0.000 | 32.086 | 0.000 |
| 1 | Batched | 31.977 | 0.000 | 31.977 | 0.000 |
| 1 | Twins | 31.936 | 0.000 | 31.936 | 0.000 |
| 1 | Contrast | 31.031 | 0.000 | 31.031 | 0.000 |
| 2 | Prior | 23.302 | 0.000 | 23.302 | 0.000 |
| 2 | Live | 31.064 | 4.619 | 31.064 | 4.619 |
| 2 | Standard | 26.454 | 4.510 | 28.074 | 1.611 |
| 2 | Batched | 26.506 | 6.813 | 29.463 | 0.212 |
| 2 | Twins | 25.857 | 7.379 | 30.319 | -1.269 |
| 2 | Contrast | 25.348 | 7.747 | 30.132 | -2.205 |
| 3 | Prior | 24.738 | 0.000 | 24.738 | 0.000 |
| 3 | Live | 26.645 | 6.393 | 26.645 | 6.393 |
| 3 | Standard | 26.799 | 3.350 | 25.572 | 3.559 |
| 3 | Batched | 26.996 | 3.778 | 26.593 | 2.105 |
| 3 | Twins | 24.705 | 6.095 | 27.392 | -0.141 |
| 3 | Contrast | 25.046 | 5.093 | 26.327 | 1.008 |
| 4 | Prior | 27.832 | 0.000 | 27.832 | 0.000 |
| 4 | Live | 30.166 | 4.688 | 30.166 | 4.688 |
| 4 | Standard | 28.859 | 4.012 | 31.239 | -0.932 |
| 4 | Batched | 29.227 | 3.363 | 31.002 | -0.835 |
| 4 | Twins | 27.747 | 5.629 | 31.598 | -1.711 |
| 4 | Contrast | 28.394 | 4.849 | 31.128 | -1.430 |
| 8 | Prior | 32.244 | 0.000 | 32.244 | 0.000 |
| 8 | Live | 30.042 | 13.488 | 30.042 | 13.488 |
| 8 | Standard | 29.695 | 11.418 | 30.899 | 9.117 |
| 8 | Batched | 29.166 | 12.296 | 30.492 | 9.316 |
| 8 | Twins | 30.039 | 12.483 | 30.125 | 8.316 |
| 8 | Contrast | 29.275 | 12.997 | 30.814 | 7.506 |
| 16 | Prior | 32.811 | 0.000 | 32.811 | 0.000 |
| 16 | Live | 27.798 | 17.018 | 27.798 | 17.018 |
| 16 | Standard | 27.936 | 14.078 | 28.953 | 13.821 |
| 16 | Batched | 28.706 | 14.597 | 28.278 | 12.966 |
| 16 | Twins | 28.437 | 15.410 | 28.143 | 14.692 |
| 16 | Contrast | 27.855 | 15.411 | 28.674 | 13.552 |
| 24 | Prior | 31.040 | 0.000 | 31.040 | 0.000 |
| 24 | Live | 24.631 | 16.457 | 24.631 | 16.457 |
| 24 | Standard | 24.002 | 16.630 | 25.208 | 15.809 |
| 24 | Batched | 24.433 | 16.839 | 24.975 | 15.866 |
| 24 | Twins | 24.732 | 15.843 | 24.331 | 15.167 |
| 24 | Contrast | 24.573 | 14.965 | 25.140 | 12.760 |

</details>

### Ordinary development costs

All original checkpoints are included, including those before the event. The visitor can drive the two episodes differently in this split. No extra history was exchanged here.

| Fit | Condition | Rows | Prior | Live | Standard | Batched | Twins | Contrast |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 986 | outlier | 1024 | 63.725 | 39.514 | 39.331 | 39.371 | 39.515 | 39.246 |
| 986 | reversal | 1024 | 60.152 | 48.555 | 47.141 | 46.960 | 47.006 | 47.291 |
| 986 | sensor-blip | 512 | 45.483 | 32.558 | 33.187 | 32.695 | 32.556 | 33.045 |
| 986 | sensor-shift | 512 | 49.248 | 35.190 | 35.794 | 35.084 | 34.899 | 35.610 |
| 986 | motor | 512 | 29.059 | 19.000 | 18.718 | 18.622 | 19.020 | 19.839 |
| 986 | gravity | 512 | 35.530 | 24.256 | 23.823 | 24.129 | 23.912 | 24.374 |
| 986 | noise | 512 | 39.954 | 29.866 | 29.631 | 29.718 | 29.689 | 29.328 |
| 986 | drift | 512 | 47.342 | 43.721 | 42.747 | 42.090 | 43.848 | 44.395 |
| 986 | center | 1536 | 21.523 | 17.545 | 17.204 | 17.331 | 17.337 | 17.320 |
| 986 | shifted | 1536 | 50.478 | 25.981 | 25.977 | 26.376 | 26.444 | 26.556 |
| 987 | outlier | 1024 | 50.678 | 31.970 | 32.422 | 31.980 | 33.092 | 33.684 |
| 987 | reversal | 1024 | 47.690 | 39.361 | 37.883 | 38.006 | 37.931 | 37.542 |
| 987 | sensor-blip | 512 | 38.032 | 31.495 | 31.523 | 31.658 | 31.637 | 31.771 |
| 987 | sensor-shift | 512 | 45.544 | 33.642 | 33.604 | 33.126 | 33.452 | 33.415 |
| 987 | motor | 512 | 26.221 | 18.393 | 18.221 | 18.312 | 18.428 | 18.594 |
| 987 | gravity | 512 | 33.419 | 23.601 | 22.930 | 23.168 | 23.412 | 23.834 |
| 987 | noise | 512 | 37.103 | 28.486 | 27.753 | 27.738 | 28.029 | 28.172 |
| 987 | drift | 512 | 44.889 | 39.027 | 38.122 | 38.091 | 38.350 | 37.869 |
| 987 | center | 1536 | 28.433 | 22.277 | 22.211 | 22.021 | 22.316 | 21.908 |
| 987 | shifted | 1536 | 56.057 | 30.395 | 30.592 | 30.916 | 30.722 | 31.791 |

### Training time

Seconds for each fit, including input preparation inside the trainer and transfer of learned weights back to the CPU. Generation and evaluation are excluded. The first treatment can pay library startup costs. These are elapsed times on a shared machine.

| Fit | Device | Standard | Batched | Twins | Contrast |
| --- | --- | ---: | ---: | ---: | ---: |
| 986 | cuda | 2.556 | 1.880 | 2.087 | 3.070 |
| 987 | cuda | 1.782 | 1.736 | 2.878 | 6.184 |

Evidence SHA-256 over compact JSON is `d4f04d31be9043b5359c970f40de45d9031fe97fa8f2e5fcebe7c1880c6acc30`.

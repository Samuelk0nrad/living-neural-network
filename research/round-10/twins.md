# Does feedback change an action in the right direction?

**Yes, under matched cable conditions.** Both groups first showed a clear benefit from assigning actions to the right worlds by the third report for both Live and the learned ranker. The ranker sometimes responded earlier. Its benefit after just two reports was uncertain in the second group. Keeping its extra history correctly paired reduced its absolute cost in both groups. The largest gain over a separately trained menu-only version came from the true reversals. The [results](#results) below separate these three comparisons.

## Protocol recorded before scoring

22 December 2026. A diagnostic following the [first study](confirmation.md) and [replication plan](replication-plan.md). The earlier cable visits allow each policy to drive. This paired test instead holds the physical path fixed across two different goals so that a better decision can be attributed to the feedback that distinguishes them. No weights are fitted here.

**Worlds.** Draw fresh cable simulations with the sequence `[fit, 10041, layout]`. Each layout starts from 2,048 simulated rows. Keep only the original matched outlier and reversal pairs. Randomly select 32 pairs without replacement per combination of delay (20 or 60 ms) and event parity. This gives 128 distinct pairs each for the 3-sensor, 4-motor and the 7-sensor, 3-motor layouts. Event commands range from 16 to 35 inclusive. At the event A receives a single false reward for the opposite target. B's true target reverses permanently. Both receive precisely the same reported value then. The next report can distinguish them. Keep and count any pairs where it does not.

**Shared actions.** Clone every matched pair twice. In one path Live from A determines the command sent to both twins at every step. In the other path Live from B determines it. All four copies start alike and use identical proposal draws throughout. Give the two paths equal weight, even before they diverge. Require identical physical states, commands and readings within each pair at all times. Before the first distinguishing report also require identical menus, histories, scores and decisions. The policy sees its own reported rewards, with no indication of the driver, timing, event, twin or hidden target.

**Decisions.** Inspect the next choice after 1, 2, 3, 4, 8, 16 and 24 completed reports from the event, counting the surprise as report 1. Collect each twin's usual sixteen completed records and both forecasts for every proposed command. Privately hold each offered action for two 80 ms intervals and compute the mean true endpoint reward in each twin. The held outcomes never enter the controller. Check the first held step of the driving command against the actual visitor step.

For chosen actions a in A and b in B, measure the benefit of directing them to the right worlds

\[
D=\tfrac12\left[(Y_A(a)-Y_A(b)) + (Y_B(b)-Y_B(a))\right].
\]

Positive D means assigning the pair of actions correctly earns more than exchanging them. The largest possible D is half the range of \(Y_A-Y_B\) across the available actions. D alone does not establish that either action is close to optimal. Also measure the absolute cost, the gap to the best offered action in each world, and the fraction of different choices. All ties stay in the denominator. D must be zero at one report and for the prior-only control throughout.

Repeat the choice with **only the additional sixteen records exchanged** across twins. Preserve each current menu, including its correction from the original reward memory. Record D and absolute cost again. Positive swapped cost minus matched cost favors matching those records. Live, Prior and the menu-only rules must give unchanged decisions. This comparison tests the additional records given the existing correction. A swapped record may be inconsistent with the menu.

**Analysis.** Report fits 1000–1011 separately from 1020–1031. The first group includes Live, Prior, switch-value, sequence-value, relative-regret, sequence-margin and relative-residual. The second includes Live, Prior, rank, menu, average, average-menu and noisy. For each curve average over pairs and both driver paths inside each fit. Report paired 95% percentile bootstrap intervals, resampling twelve whole fits 20,000 times with seed 10042. Also average the six checkpoints after report 1 equally. This summary weights checkpoints equally regardless of elapsed duration. Contrasts against Live and swapped history are paired within fit. Intervals are pointwise and exploratory. The two driving paths and repeated decisions supply no additional independent fits. This assay cannot qualify a controller or establish how it drives on its own.

## Results

Across 6,144 distinct pairs, the first report was identical and the second differed in every pair. No pairs were dropped. All methods chose identical commands within twins at report 1. Prior kept choosing the same command within each pair at every checkpoint, even though its motion predictions could evolve. No policy received the true goal or the unchosen rewards.

Each group has 12 fits × 256 base pairs × 2 driver paths, giving 6,144 paired decisions per checkpoint per method. There are 12,288 individual decisions when counting the two twins separately. The six-checkpoint summary covers 36,864 paired decisions per group per method. Only the 12 fit means enter each interval. Repeated paths can coincide, especially early. Each path contributes equal weight throughout.

All reward figures in the tables and discussion below are **thousandths of one reward unit**. For example, 1.280 means 0.001280 in the simulator. The archive uses raw units. Brackets give pointwise 95% intervals. “Different” counts pairs where the two commands differ, divided by all paired decisions including ties. “History gain” is the cost with the additional history exchanged minus the ordinary cost. Positive values favor the correct pairing. “Ceiling” is the largest possible D using that pair's menu. It is an opportunity bound requiring both true outcomes.

### Response over time

“Rank” denotes the same ranking recipe called `relative-regret` on fits 1000–1011 and `rank` on fits 1020–1031. Each report represents another 80 ms interval. The action after the second report can use just one piece of evidence that differs between the twins.

**Fits 1000–1011**

| Reports | Live D | Rank D | Ceiling | Rank different | Live cost | Rank cost | Rank history gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 70.644 | 0.00% | 37.675 | 36.866 | 0 |
| 2 | 0.879 [−0.091, 1.865] | 1.577 [0.127, 3.076] | 73.496 | 39.58% | 42.200 | 39.230 | −0.175 [−1.106, 0.697] |
| 3 | 4.093 [3.060, 5.123] | 4.424 [3.411, 5.509] | 74.476 | 45.88% | 39.721 | 37.739 | 1.373 [0.584, 2.061] |
| 4 | 7.159 [5.640, 8.821] | 7.023 [5.641, 8.449] | 75.783 | 50.15% | 37.901 | 36.668 | 2.321 [1.610, 3.062] |
| 8 | 9.916 [9.035, 10.884] | 9.726 [8.897, 10.503] | 74.617 | 56.33% | 34.302 | 33.412 | 1.480 [0.853, 2.067] |
| 16 | 18.136 [17.028, 19.141] | 16.771 [15.512, 17.955] | 76.424 | 54.38% | 30.227 | 30.442 | 0.577 [0.124, 1.057] |
| 24 | 20.610 [19.302, 22.023] | 20.379 [19.107, 21.744] | 71.526 | 58.68% | 25.917 | 25.550 | 0.800 [0.477, 1.121] |

**Fits 1020–1031**

| Reports | Live D | Rank D | Ceiling | Rank different | Live cost | Rank cost | Rank history gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 70.928 | 0.00% | 38.374 | 37.560 | 0 |
| 2 | 0.524 [−0.250, 1.234] | 0.753 [−0.033, 1.551] | 71.531 | 40.46% | 41.437 | 38.737 | 0.167 [−0.703, 1.012] |
| 3 | 3.148 [1.925, 4.319] | 3.272 [2.238, 4.290] | 73.246 | 46.79% | 39.900 | 37.773 | 1.138 [0.295, 2.129] |
| 4 | 6.130 [5.102, 7.072] | 5.918 [4.688, 7.014] | 74.151 | 51.32% | 37.662 | 35.960 | 1.912 [1.279, 2.509] |
| 8 | 9.958 [9.111, 10.888] | 9.618 [8.707, 10.580] | 72.415 | 58.28% | 33.337 | 32.664 | 0.791 [0.249, 1.354] |
| 16 | 17.163 [16.186, 18.252] | 16.540 [15.633, 17.506] | 76.019 | 53.68% | 30.923 | 30.651 | 0.750 [0.390, 1.127] |
| 24 | 19.817 [18.647, 21.084] | 19.420 [18.231, 20.612] | 72.257 | 58.59% | 26.433 | 26.225 | 0.449 [0.125, 0.787] |

At report 2, Rank in the second group chose different actions in 40.46% of pairs. That response carried little reliable benefit. By report 3, at 240 ms from the start of the event command, both Live and Rank had positive D intervals in both groups. By report 24, Rank's D was still about 19.4 against an attainable 72.3 in the second group. Distinguishing every hidden target from one scalar report remains a demanding problem.

### All methods after the first distinguishing report

These are equal means over the checkpoints at 2, 3, 4, 8, 16 and 24 reports. “Cost Δ” subtracts Live within fit, so negative numbers favor the method. “Swapped D” exchanges only the extra history and recomputes the two actions. It leaves the original reward correction inside each menu.

**Fits 1000–1011**

| Method | Cost | Cost Δ | D | Swapped D | History gain | Different |
|---|---:|---:|---:|---:|---:|---:|
| Live | 35.045 | 0 | 10.132 [9.697, 10.613] | 10.132 | 0 | 57.5% |
| Prior | 38.581 | 3.536 [3.087, 4.037] | 0 | 0 | 0 | 0.0% |
| switch-value | 34.117 | −0.928 [−1.153, −0.720] | 10.538 [10.149, 10.949] | 9.151 | 0.597 [0.344, 0.856] | 49.4% |
| sequence-value | 34.907 | −0.137 [−0.341, 0.001] | 10.247 [9.727, 10.885] | 9.949 | 0.125 [0.000, 0.367] | 57.3% |
| relative-regret | 33.840 | −1.205 [−1.419, −0.975] | 9.983 [9.444, 10.567] | 7.901 | 1.063 [0.630, 1.465] | 50.8% |
| sequence-margin | 33.907 | −1.138 [−1.366, −0.871] | 9.202 [8.824, 9.583] | 8.108 | 0.557 [0.350, 0.772] | 47.5% |
| relative-residual | 33.545 | −1.499 [−1.789, −1.211] | 10.659 [10.150, 11.190] | 8.154 | 1.413 [0.960, 1.857] | 55.0% |

**Fits 1020–1031**

| Method | Cost | Cost Δ | D | Swapped D | History gain | Different |
|---|---:|---:|---:|---:|---:|---:|
| Live | 34.948 | 0 | 9.457 [8.962, 9.939] | 9.457 | 0 | 57.8% |
| Prior | 37.804 | 2.855 [2.523, 3.186] | 0 | 0 | 0 | 0.0% |
| rank | 33.668 | −1.280 [−1.545, −1.022] | 9.254 [8.817, 9.692] | 7.494 | 0.868 [0.515, 1.272] | 51.5% |
| menu | 34.451 | −0.497 [−0.668, −0.347] | 9.695 [9.234, 10.153] | 9.695 | 0 | 57.1% |
| average | 33.695 | −1.254 [−1.487, −1.033] | 9.240 [8.737, 9.747] | 7.502 | 0.891 [0.521, 1.303] | 50.5% |
| average-menu | 34.577 | −0.372 [−0.498, −0.246] | 9.527 [9.048, 10.016] | 9.527 | 0 | 56.6% |
| noisy | 34.155 | −0.794 [−0.965, −0.617] | 7.831 [7.412, 8.233] | 5.678 | 1.114 [0.829, 1.420] | 47.6% |

### What the controls establish

1. **Keep the ranker fixed and swap records.** Matching the extra records lowered cost in 11 of 12 fits in each group. D increased by 2.082 [1.305, 2.770] in the first group and 1.760 [1.230, 2.349] in the second. The first report’s history gain was exactly zero. The menu-only controls, Live and Prior were invariant to every swap.
2. **Retrain without the extra records.** In the second group, Rank beat Menu on absolute cost in all twelve fits by 0.783 [0.591, 0.956] on average. The saving was 1.554 [1.178, 2.032] in the true reversals and 0.011 [−0.457, 0.447] after outliers. The latter interval leaves substantial uncertainty about avoiding false reactions. The advantage over Menu was clearest early, with no clear difference at 16 or 24 reports. The four-tick variant also beat its menu-only control by 0.882 [0.619, 1.123]. The comparison of ordinary Rank with four-tick Average was inconclusive.
3. **Compare the strength of the paired response.** Rank's D was actually *lower* than Menu's by 0.442 [0.226, 0.695]. A method can choose actions that work reasonably in either world while making smaller adjustments for the specific goal. As a follow-up check, average the cost of the two assignments of the chosen commands. That average equals ordinary cost plus D/2. Rank reduced this average relative to Menu by 1.003 [0.835, 1.140]. Within the same ranker, swapping history barely changed this average, with an estimated saving from matching of −0.012 [−0.172, 0.149]. The matching benefit within Rank therefore appears to come largely from directing actions to the appropriate goal.

The second group's **driver and delay splits** are exploratory. Each split halves the paired observations per checkpoint to 3,072 while retaining all twelve fits. Rank's gain from matching history was 0.861 [0.512, 1.204] when A drove and 0.875 [0.465, 1.392] when B drove. It was 1.664 [0.952, 2.455] at 20 ms delay and 0.072 [−0.023, 0.157] at 60 ms. At longer delays less of the new action reaches the body inside the fixed measurement window. These splits alone cannot determine whether longer delay reduces the information in the records or simply the opportunity to benefit within 160 ms.

This design deliberately generates many pairs with exactly one kind of ambiguity. It differs from shuffling across unrelated starts in ordinary visits. The two controls need not agree. The off-policy comparison also excludes the longer-term consequences of changing which states a controller visits. A useful next test would vary how long the incorrect feedback lasts, keep the same physical pair controls, and evaluate both immediate and longer replanned returns on fresh starts.

## Reproduce and inspect

The [implementation](../../lab/continual/trust/twins.py) writes a [compressed per-fit archive](data/twins.json.gz). The archive contains the method fingerprints, digests of the world draws and driver actions, input tapes, commanded indices and numerical summaries. Its `protocol` field identifies every axis and field. Each layout × delay × driver cell averages 64 base pairs. In addition to the reported fields, `swap_changes` counts changed choices after the history swap over all individual twin decisions. The archive stores aggregate values and digests. The much larger original histories, proposals and weights require regeneration or the local experiment cache.

From the repository root, recompute the curves and intervals with NumPy alone, or rerun the paired simulation with the previously fitted weights and training environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.trust.twins
lab/.cache/r7/env/bin/python -W error -m unittest -v lab.tests.test_trust_twins
lab/.cache/r7/env/bin/python -m lab.continual.trust.twins --device cuda --publish
```

Add `--resume` to reuse validated local simulation tapes. For all curve points, inspect `twins.summarize(twins.read())`. Each field stores the mean and lower and upper bounds in raw reward units or proportions, in checkpoint order followed by the six-checkpoint summary. `twins.checked(twins.read())` exposes the fit-level layout, delay and driver cells.

The [six tests](../../lab/tests/test_trust_twins.py) include a separate NumPy replay of the delayed reversal-driven path and all held alternatives at all seven checkpoints. The other tests cover physical mismatches hidden from the observed channels, a silent second report, timing and mask corruption, sign and scale of D, manipulation of the extra history alone, archive integrity and resampling. All 24 stored fit records were recomputed and matched exactly. For 1000, 1011, 1020 and 1031 the simulator tapes were regenerated from scratch in this second check. The other fits reused validated tapes. Archive SHA-256 is `93d4e94cfd694609fab3784ad98020dd478e9c6c4637f082318c07e10aa661f9`.

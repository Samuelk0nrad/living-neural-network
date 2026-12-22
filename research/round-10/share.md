# Round 10 follow-up · Should the more accurate forecast get more weight?

[Earlier research](../external/when-to-trust-feedback.md#the-next-experiment-i-recommend) · [Study protocol](protocol.md) · [Confirmation plan](confirmation.md) · [Implementation](../../lab/continual/trust/share.py) · [Tests](../../lab/tests/test_trust_share.py) · [Tuning costs and per-fit results](data/share.json.gz)

**The actual history did not improve the blend on the main group.** Across seven main bodies, Share reduced missed reward by 0.59% against Original. It beat Original and the tuned constant on 11 of 12 fits. Randomly reassigning histories within matched starts did even better on average. Share won on just 3 of 12 fits against that control, and on 6 of 12 transfer fits. The correct history also lost on average after removing the reaching arm. Keep this as an explanatory comparison only.

## Plan recorded before scoring this follow-up

This is an additional offline diagnostic suggested by the earlier research. The original 22 methods, three primary comparisons, training and live controller stay unchanged. These held-out starts are already in use for Round 10. Any claim that a new method improves performance would need independent fits, new starts and actual controller-driven visits.

Use two experts, the original one-step reward forecast before correction and the forecast corrected using previous experience. For every checkpoint start them at equal weights. Replay up to sixteen completed observations from oldest to newest. Skip missing rows entirely. For a valid row with a forecast `f` saved before the action and reported reward `r`, charge each expert the loss

```text
loss = ((clip(f, −1, 1) − clip(r, −1, 1)) / 2)²
```

This keeps the loss between zero and one and limits the influence of a single extreme forecast. Multiply each weight by `exp(−η × loss)` and normalize the pair to sum to one. Then move a fraction α of each expert’s weight to the other. The transfer keeps both predictors in play after a run of bad predictions. This is the two-expert update from [Herbster and Warmuth, *Tracking the Best Expert*, Figure 1](https://mwarmuth.bitbucket.io/pubs/J39.pdf#page=6).

The controller would apply the final weights to the original and corrected mean two-step scores of **every valid command** in the pending menu. Leave those scores unclipped. Pick the first highest score. A blended ranking can select a third action. The rule sees neither the pending reward nor the unchosen alternatives’ measured outcomes. Forecast loss and the quality of the command ranking can disagree.

Use the same twelve Original fits, 1000–1011. For each, evaluate fifteen configurations on its 16,384 separate generated tuning menus. Use learning rates η of 0.5, 2, 8, 32 and 128, each crossed with share fractions α of 1/64, 1/16 and 1/4. The rates span weak to strong reactions. The fractions span slow to rapid return toward equal weights. Minimize mean missed reward against the best measured valid command at 160 ms. Break exact ties by smaller η and then smaller α. Freeze all twelve choices before opening the held-out decisions. No body-specific settings, gradient updates or extra neural weights.

Original always takes the corrected forecast’s winner. Compare Share with Original, the constant blend selected on these same tuning sets, Recent and the uncorrected prior. Recent chooses an endpoint by centered error over its last eight completed observations. As in the main study, evaluate the exact expected cost after reassigning histories between the eight starts within fit, body, delay and checkpoint, leaving each pending menu unchanged. Averaging all eight cyclic shifts, including the original assignment, gives equal weight to every admissible pairing. This tests whether the specific past helps on top of the average tendency to trust a forecast. A substituted history can be inconsistent with the current menu.

Report all seven main bodies, those six remaining after excluding the reaching arm, and the four transfer bodies. Show both 0 and 40 ms motor delays and their equal average. Use the same 20,000 paired resamples of twelve fits with seed 10109 for descriptive 95% intervals. Preserve ties. Include each body and each fit. No cable data, tuning on held-out outcomes or changes to the earlier qualification rules.

## What this tells us

The key comparison uses the same forecasts, menus and distribution of weights. On the main group, Share cost 0.023753 per choice and the matched reassignment cost 0.023616. The difference was largest with ordinary timing. At 40 ms delay the direction reversed slightly. The uncorrected prior and the simple Recent rule each had lower cost than Share on both the main and transfer groups. One-step forecast accuracy can reward a correction that repairs a common offset across all commands while doing little for their ordering.

Share put 74.8% of its weight on corrected forecasts on the main bodies and 83.6% on transfer. Its blended ranking selected a command favored by neither endpoint on 166 of 10,752 main choices and 314 of 6,144 transfer choices. The rule changed decision boundaries, yet the specific assignment of past evidence to the next decision did not yield a consistent benefit.

Nine fits chose η = 32 and α = 1/64. Three chose η = 128, the upper boundary, and eleven chose the smallest share. This grid leaves slower sharing and stronger reactions unexplored. The choice to reset a short window, the clipping convention and the use of forecast loss all matter. The study cannot rule out other ways of weighting evidence. Future work would need fresh data to test changes to this rule.

The replay measures choices along the Original controller’s trajectories. A different controller would encounter different observations. There is no driving, adaptation-speed, long-run prediction or safety guarantee here.

## Reproduce

From the repository root, recompute the selected configurations from archived tuning costs and every held-out choice, matched shuffle and results table. This uses the portable [decisions](data/decisions.npz), [weights](data/weights.npz), [training records](data/training.json.gz) and [Share evidence](data/share.json.gz). No training cache or GPU is needed. The check verifies the inputs, fingerprints of selected commands and aggregate results. It cannot verify the synthetic cost measurements without those synthetic menus.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -W error -m unittest -v lab.tests.test_trust_share
nice -n 15 .venv/bin/python -W error -m lab.continual.trust.share --check
```

An independent check kept both experts’ weights explicitly and applied their two-by-two transfer matrix before normalizing. Enumerating all eight possible source histories per destination start reproduced every Share cost cell, including the matched expectation, within 10⁻¹⁴. Repeating the tuning computation reproduced all fifteen scores for each of the twelve fits.

With the original `lab/.cache/r10/{1000..1011}/tune.npz` files and matching metadata, recompute the 180 synthetic costs with `--check-tuning`. To regenerate the archive, run `--tune` and then `--publish`. The first step saves only the twelve tuning records to the local cache. The second checks their provenance and selected settings before loading the test histories. The rate varies by source fit, and the same setting serves every body and timing within that fit.

## Results on frozen histories

Lower cost means less missed reward. Each group uses the same Original-driven histories for all columns. The last column is Share’s mean weight on the corrected forecast. A weight is a fraction in the blend. It does not estimate the probability of choosing a better command.

| Group and delay | Original | Prior | Fixed | Recent | Recent shuffled | Share | Share shuffled | Correction weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main · both | 0.023895 | 0.022113 | 0.023886 | 0.022831 | 0.022790 | 0.023753 | 0.023616 | 74.8% |
| Main · 0 ms | 0.030555 | 0.029064 | 0.030538 | 0.029191 | 0.029192 | 0.030428 | 0.030117 | 75.5% |
| Main · 40 ms | 0.017234 | 0.015162 | 0.017234 | 0.016471 | 0.016388 | 0.017078 | 0.017115 | 74.1% |
| Main without arm · both | 0.015647 | 0.012873 | 0.015633 | 0.013962 | 0.014012 | 0.015501 | 0.015318 | 72.7% |
| Main without arm · 0 ms | 0.020964 | 0.016718 | 0.020944 | 0.018304 | 0.018287 | 0.020836 | 0.020471 | 73.5% |
| Main without arm · 40 ms | 0.010329 | 0.009028 | 0.010322 | 0.009620 | 0.009737 | 0.010167 | 0.010166 | 71.9% |
| Transfer · both | 0.005693 | 0.004427 | 0.005685 | 0.004832 | 0.004909 | 0.005659 | 0.005661 | 83.6% |
| Transfer · 0 ms | 0.007984 | 0.006196 | 0.007971 | 0.006700 | 0.006768 | 0.007930 | 0.007945 | 83.2% |
| Transfer · 40 ms | 0.003401 | 0.002657 | 0.003399 | 0.002964 | 0.003049 | 0.003387 | 0.003376 | 84.1% |

### Paired differences across training seeds

Subtract the named reference from Share on each fit. Negative favors Share. The last two columns count fits with lower and higher cost. Intervals use the paired fits, pooled over both delays. These exploratory comparisons have no multiplicity correction.

| Group | Compared with | Δ cost | 95% interval | Lower | Higher |
| --- | --- | ---: | ---: | ---: | ---: |
| Main | Original | -0.000142 | -0.000223 to -0.000054 | 11 | 1 |
| Main | Prior | +0.001640 | +0.000642 to +0.002579 | 1 | 11 |
| Main | Fixed | -0.000133 | -0.000217 to -0.000046 | 11 | 1 |
| Main | Recent | +0.000922 | +0.000155 to +0.001563 | 2 | 10 |
| Main | Share shuffled | +0.000137 | +0.000017 to +0.000273 | 3 | 9 |
| Main without arm | Original | -0.000145 | -0.000239 to -0.000046 | 11 | 1 |
| Main without arm | Prior | +0.002629 | +0.002130 to +0.003146 | 0 | 12 |
| Main without arm | Fixed | -0.000131 | -0.000227 to -0.000033 | 11 | 1 |
| Main without arm | Recent | +0.001540 | +0.001189 to +0.001891 | 0 | 12 |
| Main without arm | Share shuffled | +0.000183 | +0.000055 to +0.000331 | 3 | 9 |
| Transfer | Original | -0.000034 | -0.000063 to -0.000002 | 10 | 2 |
| Transfer | Prior | +0.001232 | +0.000906 to +0.001564 | 0 | 12 |
| Transfer | Fixed | -0.000027 | -0.000056 to +0.000004 | 9 | 3 |
| Transfer | Recent | +0.000827 | +0.000626 to +0.001033 | 0 | 12 |
| Transfer | Share shuffled | -0.000002 | -0.000027 to +0.000023 | 6 | 6 |

### Both delays by body

Each body contributes 1,536 decisions. The first seven are the main group. The remaining four test transfer. The 10,752 main choices and 6,144 transfer choices include every checkpoint.

| Body | Original | Prior | Fixed | Recent | Recent shuffled | Share | Share shuffled | Correction weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polar | 0.014853 | 0.012240 | 0.014849 | 0.013239 | 0.013382 | 0.014912 | 0.014762 | 91.0% |
| arm | 0.073383 | 0.077554 | 0.073406 | 0.076047 | 0.075458 | 0.073261 | 0.073401 | 87.4% |
| raw_drone | 0.008245 | 0.008037 | 0.008245 | 0.008382 | 0.008228 | 0.008284 | 0.008155 | 56.6% |
| cartpole | 0.019959 | 0.017971 | 0.019960 | 0.019970 | 0.018797 | 0.019497 | 0.018932 | 50.1% |
| tracker | 0.029544 | 0.023551 | 0.029544 | 0.025888 | 0.026142 | 0.029216 | 0.029059 | 89.4% |
| quad | 0.000514 | 0.000740 | 0.000514 | 0.000597 | 0.000637 | 0.000514 | 0.000545 | 56.5% |
| rover | 0.020766 | 0.014697 | 0.020686 | 0.015694 | 0.016884 | 0.020585 | 0.020459 | 92.4% |
| tray | 0.002285 | 0.002180 | 0.002282 | 0.002263 | 0.002263 | 0.002277 | 0.002267 | 89.1% |
| crane | 0.000601 | 0.000571 | 0.000600 | 0.000592 | 0.000593 | 0.000601 | 0.000599 | 88.7% |
| tanks | 0.011738 | 0.006866 | 0.011712 | 0.008325 | 0.008688 | 0.011677 | 0.011665 | 71.4% |
| wheel | 0.008146 | 0.008090 | 0.008147 | 0.008147 | 0.008091 | 0.008078 | 0.008112 | 85.3% |

### Synthetic settings and held-out costs by fit

Tune gives the lowest cost on the separate synthetic split. The following columns use the seven main bodies under both timings. The compressed data retain all fifteen tuning costs and every fit’s breakdown by body and delay.

| Fit | η | α | Tune | Original | Prior | Fixed | Recent | Recent shuffled | Share | Share shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 32 | 1/64 | 0.030715 | 0.023591 | 0.022532 | 0.023591 | 0.022956 | 0.022921 | 0.023572 | 0.023550 |
| 1001 | 32 | 1/64 | 0.028874 | 0.022969 | 0.019444 | 0.022969 | 0.020138 | 0.021348 | 0.022736 | 0.022769 |
| 1002 | 32 | 1/64 | 0.032068 | 0.021766 | 0.021108 | 0.021766 | 0.020408 | 0.021078 | 0.021698 | 0.021483 |
| 1003 | 128 | 1/16 | 0.029214 | 0.025652 | 0.021727 | 0.025652 | 0.023102 | 0.023395 | 0.025519 | 0.025400 |
| 1004 | 32 | 1/64 | 0.030002 | 0.027329 | 0.026806 | 0.027329 | 0.025879 | 0.026458 | 0.027547 | 0.026840 |
| 1005 | 32 | 1/64 | 0.031802 | 0.022395 | 0.021195 | 0.022395 | 0.022362 | 0.021573 | 0.021989 | 0.021964 |
| 1006 | 32 | 1/64 | 0.030835 | 0.030447 | 0.027059 | 0.030441 | 0.028969 | 0.028583 | 0.030114 | 0.029796 |
| 1007 | 32 | 1/64 | 0.029852 | 0.025172 | 0.020842 | 0.025129 | 0.023408 | 0.022775 | 0.025016 | 0.024733 |
| 1008 | 128 | 1/64 | 0.030592 | 0.022468 | 0.024678 | 0.022468 | 0.024634 | 0.023197 | 0.022362 | 0.022548 |
| 1009 | 32 | 1/64 | 0.030168 | 0.020784 | 0.018651 | 0.020731 | 0.019410 | 0.019721 | 0.020664 | 0.020802 |
| 1010 | 128 | 1/64 | 0.031020 | 0.022260 | 0.020449 | 0.022260 | 0.021415 | 0.021324 | 0.022058 | 0.021944 |
| 1011 | 32 | 1/64 | 0.030447 | 0.021902 | 0.020864 | 0.021902 | 0.021288 | 0.021106 | 0.021759 | 0.021564 |

Tuning record SHA-256 is `c182322695832e873ac611d422c34f649270abb2c02c3bfb390e33b5c4ccc676`.

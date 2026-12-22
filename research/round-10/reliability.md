# Does the network recognize a change in report quality?

[Round 10](README.md) · [Why try noisy training?](diversity.md) · [Independent fits](replication.md) · [Experiment](../../lab/continual/trust/reliability.py)

## Plan recorded before running this follow-up

22 December 2026. Noisy training reduced missed reward on all twelve of the new fits. Simply using the prior also did well. The original noisy comparison lacked a matched model trained without the extra record. This follow-up reuses those fits after looking at the choice and cable results. The test worlds, substitutions and starts are new. Treat all results here as exploratory.

**Question.** Does a model need its own recent reports to recognize that feedback has become unreliable, or can it do as well using just the current set of forecasts? Train one additional scorer per fit on the exact same 65,536 menus as Noisy, with all sixteen extra records blanked for training and evaluation. Use the same initialization, 2,048 updates, batch order and loss. Verify the training stream digest before fitting. Every menu retains the initial and the corrected predictions. The shared motion and reward predictor stays frozen.

**Intervention.** Repeat a single physical path with four reporting channels. Start with accurate or unreliable feedback. After either 24 or 25 commands, continue or switch. Unreliable means that every report independently has a 50% chance of being replaced by a uniform draw between −1 and 1. This differs from the training corruption, which added correlated Gaussian noise with a random scale. Use the same replacement draws whenever two channels are currently unreliable. No switch flag, time, target, report quality or unchosen outcome goes to the model.

Use cable mechanics with the two unseen port layouts, 20 and 60 ms delays and a balanced mix of center, shifted and reversing targets. The reversal occurs on the same command as the possible switch. For each of the 12 repeat fits, draw 32 distinct physical paths per layout, delay and target, half at each switch time. The prior chooses each physical action to keep motion independent of the feedback stream. Evaluate all four observers just before the switch and after 1, 2, 4, 8, 16 and 24 further reports. Hold each proposed command for 160 ms in private copies to measure the true cost. Include ties and all replacements even when the first reports happen to be accurate.

**Controls.** Compare Original, Prior, Rank, Menu, Noisy and Noisy without the extra record. Additionally exchange each method’s extra records with the observer who has the same pre-switch channel and the opposite post-switch channel. Leave the current forecasts in place. The exchange must have zero effect before the switch and for every scorer that ignores those records. It can create an inconsistent combination of reports and forecasts, so compare against the retrained control as well.

**Analysis.** Average cost over all six post-switch checkpoints and four equally weighted channels within each fit. Test Noisy against its matched model without the extra record, its own exchanged records, and Rank. Require a lower mean, at least ten paired wins, an upper 95% bound below zero and a one-sided sign test below 0.05 after Holm across these three tests. Use 20,000 paired resamples of the twelve fits with seed 10072. Simulator and corruption streams use 10071. Examine timing, goal and channel breakdowns descriptively. A better decision on a prescribed path cannot establish reliable independent driving. These results cannot qualify a new live default.

## Results on the new paths

The six policies faced **4,608 physical paths** and 129,024 observations per policy, counting repeated views of the same paths. Only the 12 training fits are independent units for the intervals. Every pre-switch check agreed. Exchanging records changed 18.59% of the Noisy choices after the intervention.

Each number below is missed true reward on a 160 ms decision. Smaller is better. The main difference is Noisy minus the named comparison. Each row needs ten wins, a favorable paired interval and an adjusted p below 0.05.

| Comparison | Difference | 95% interval | Wins | Adjusted p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy without extra record | -0.000856 | -0.001159 to -0.000522 | 10 | 0.038574 | Yes |
| Noisy with exchanged records | -0.002279 | -0.002565 to -0.001981 | 12 | 0.000732 | Yes |
| Rank | +0.000289 | +0.000017 to +0.000572 | 5 | 0.806152 | No |

### Did the right extra record help?

Benefit is the cost with the records exchanged minus the cost with the correct ones. Positive means the right record helped. Each row averages the same physical paths. The two menu-only controls still read the ordinary correction in the forecasts.

| Method | All | Clean → clean | Clean → unreliable | Unreliable → clean | Unreliable → unreliable | Exchanged | Benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.042241 | 0.034230 | 0.046175 | 0.039717 | 0.048844 | 0.042241 | 0.000000 |
| Prior | 0.045886 | 0.045886 | 0.045886 | 0.045886 | 0.045886 | 0.045886 | 0.000000 |
| Rank | 0.041287 | 0.034159 | 0.044934 | 0.039104 | 0.046950 | 0.043135 | +0.001849 |
| Menu | 0.042137 | 0.034113 | 0.046077 | 0.039582 | 0.048777 | 0.042137 | 0.000000 |
| Noisy | 0.041576 | 0.034631 | 0.044871 | 0.040024 | 0.046776 | 0.043855 | +0.002279 |
| Noisy without extra record | 0.042432 | 0.036309 | 0.045419 | 0.040435 | 0.047565 | 0.042432 | 0.000000 |

### When did a change in report quality matter?

The zero-report row is the pre-switch control. The four channel columns show cost for Noisy. The benefit columns compare its own and exchanged records separately by **current** reliability. An early benefit can reverse later. There is no cue at the switch.

| Reports | Clean → clean | Clean → unreliable | Unreliable → clean | Unreliable → unreliable | Clean benefit | Unreliable benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.040091 | 0.040091 | 0.045691 | 0.045691 | 0.000000 | 0.000000 |
| 1 | 0.039587 | 0.042776 | 0.047205 | 0.047274 | +0.000233 | -0.000090 |
| 2 | 0.038428 | 0.043520 | 0.046560 | 0.047556 | +0.000921 | +0.000232 |
| 4 | 0.037027 | 0.044458 | 0.045014 | 0.046818 | +0.001822 | +0.000258 |
| 8 | 0.032406 | 0.045134 | 0.040134 | 0.046197 | +0.003899 | +0.000040 |
| 16 | 0.030568 | 0.046740 | 0.031435 | 0.046352 | +0.008389 | +0.000823 |
| 24 | 0.029772 | 0.046598 | 0.029799 | 0.046461 | +0.009394 | +0.001427 |

### Did unreliable reports change which forecast won?

This diagnostic was added after the pooled scores were available. Keep each menu fixed. Use only menus where Original and Prior chose different commands. Score that menu twice, once with the records of the observer currently receiving clean reports and once with the records of its counterpart receiving unreliable reports. Each pair shares all reports before the switch. Either record can be inconsistent with the menu when exchanged.

Clean and unreliable show how often the scorer chose Original’s command. Change is unreliable minus clean in percentage points, with a descriptive paired interval. The last column gives the change in choosing Prior. The remaining choices go to third commands. Menus qualify individually. We score each qualifying menu with both records, then average the rates over fits.

| Scorer | Reports | Menus | Clean | Unreliable | Change | 95% interval | Prior change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | All after | 51167 | 73.40% | 49.17% | -24.23 | [-26.45, -22.07] | +13.20 |
| Rank | 0 | 8112 | 65.19% | 65.19% | +0.00 | [+0.00, +0.00] | +0.00 |
| Rank | 1 | 8249 | 61.64% | 55.31% | -6.33 | [-7.55, -5.09] | +3.28 |
| Rank | 2 | 8465 | 64.19% | 51.99% | -12.20 | [-13.65, -10.53] | +7.19 |
| Rank | 4 | 8728 | 66.76% | 50.72% | -16.04 | [-17.63, -14.51] | +9.44 |
| Rank | 8 | 8687 | 71.28% | 46.53% | -24.75 | [-27.25, -22.17] | +15.03 |
| Rank | 16 | 8478 | 86.54% | 45.94% | -40.60 | [-44.50, -36.66] | +21.81 |
| Rank | 24 | 8560 | 89.61% | 44.84% | -44.77 | [-50.06, -39.47] | +22.00 |
| Noisy | All after | 51167 | 57.02% | 33.66% | -23.36 | [-25.42, -21.26] | +16.11 |
| Noisy | 0 | 8112 | 49.62% | 49.62% | +0.00 | [+0.00, +0.00] | +0.00 |
| Noisy | 1 | 8249 | 47.29% | 43.22% | -4.07 | [-4.89, -3.23] | +2.04 |
| Noisy | 2 | 8465 | 47.38% | 39.67% | -7.71 | [-8.65, -6.89] | +4.42 |
| Noisy | 4 | 8728 | 49.01% | 36.25% | -12.76 | [-14.22, -11.23] | +8.39 |
| Noisy | 8 | 8687 | 50.19% | 29.45% | -20.74 | [-23.47, -17.83] | +15.29 |
| Noisy | 16 | 8478 | 68.75% | 27.24% | -41.51 | [-45.40, -37.53] | +31.15 |
| Noisy | 24 | 8560 | 79.39% | 26.43% | -52.96 | [-56.91, -48.97] | +35.05 |

For context, here are the same cost comparisons for the endpoint-trained Rank and Noisy. These use all post-switch menus, including agreements. The Rank comparisons are exploratory. The prespecified tests above remain unchanged.

| Scorer | Against | Cost change | 95% interval | Wins |
| --- | --- | ---: | ---: | ---: |
| Rank | menu | -0.000851 | -0.001117 to -0.000572 | 11 |
| Rank | own exchange | -0.001849 | -0.002117 to -0.001593 | 12 |
| Noisy | noisy-menu | -0.000856 | -0.001159 to -0.000522 | 10 |
| Noisy | own exchange | -0.002279 | -0.002565 to -0.001981 | 12 |

### What happens without exchanging any records?

On 8,552 of 55,296 post-switch pairs, the corrected forecast selected the same command in both channels and the initial forecast chose a different one. Within this subset the two competing commands, movements and true payoffs are identical. We kept both the records and the forecast scores native to each channel. These percentages show how often the controller picked the corrected command. Differences use percentage points. The subset is selected by agreement after the intervention and cannot estimate a population effect. Even the menu-only rules can respond because the magnitudes of their forecast scores still change.

| Scorer | Clean | Unreliable | Change | 95% interval | Fits with a drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| rank | 67.00% | 57.67% | -9.33 | [-10.70, -7.94] | 12 |
| menu | 80.53% | 77.48% | -3.06 | [-4.14, -2.00] | 11 |
| noisy | 50.71% | 43.81% | -6.90 | [-8.09, -5.57] | 12 |
| noisy-menu | 49.10% | 52.15% | +3.05 | [+2.09, +4.04] | 0 |

### Goals and delays

Each row uses all four reporting channels and excludes the initial control. The last column is the benefit of the correct extra record for Noisy.

| Group | Original | Prior | Rank | Menu | Noisy | Noisy without extra record | Benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| center | 0.037138 | 0.036837 | 0.035079 | 0.036977 | 0.034661 | 0.036156 | +0.002169 |
| shifted | 0.042012 | 0.051077 | 0.041704 | 0.041939 | 0.042546 | 0.043352 | +0.002867 |
| reversal | 0.047575 | 0.049745 | 0.047076 | 0.047497 | 0.047521 | 0.047789 | +0.001801 |
| 20 ms | 0.060378 | 0.067553 | 0.058864 | 0.060149 | 0.059580 | 0.060961 | +0.004070 |
| 60 ms | 0.024104 | 0.024220 | 0.023709 | 0.024126 | 0.023572 | 0.023903 | +0.000488 |

### Reproduce

The [archive](data/reliability.npz) contains measured rewards for every command, selected indices with and without exchange, input digests and all twelve additional sets of weights. The [offline check](reproduce.md) recalculates the tables from the saved choices. Regenerating the observations and choices uses the training environment. The sampler follows the initial reward estimate, which can visit different states from an autonomous controller. The switched histories can conflict with information already present in the menu. The methods never see the corruption schedule or the true scores of the commands before acting.

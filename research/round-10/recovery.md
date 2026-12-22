# Does feedback history improve independent driving?

[Round 10](README.md) · [Prescribed paths](reliability.md) · [Simulation and checks](../../lab/continual/trust/recovery.py)

## Plan recorded before scoring

22 December 2026. The [report-quality experiment](reliability.md) found that paired histories helped when Prior determined the physical trajectory. Here the controller takes over the body after the shared prefix. It can reach different states and observe the consequences of its own choices. This is an exploratory follow-up with fresh simulator paths and the same twelve frozen models, fits 1020–1031. There is no new training or selection for deployment.

**Matched starts.** Use cable mechanics, two port layouts, motor delays of 20 or 60 ms and three goals (center, shifted, reversing). Draw 32 paths per fit, layout, delay and goal, half with 24 prefix commands and half with 25. This gives 384 distinct physical paths per fit and 4,608 across fits. The switch is on the first command after that prefix. Reversing targets flip on this same command. Pre-generate all menus, substitution indicators and values from stream 10073 before running the controllers.

**Feedback.** Compare clean → clean, clean → unreliable, unreliable → clean and unreliable → unreliable. Clean reports equal the true endpoint reward. Every unreliable report independently has a 50% chance of replacement by a uniform value between −1 and 1. Share those substitution draws across actors and channels on the same path. If there is no replacement, each actor receives its own true outcome. No method receives a time, change flag, channel identity, hidden goal or unchosen payoff.

**Driving.** Run the prefix once under Prior, maintaining separate observer histories for the two possible initial channels. Fork the same physical state, queued command and corresponding observations into each visit. Original, Prior, Rank, Menu, Noisy and Noisy-menu then independently drive for 64 decisions of 80 ms (5.12 seconds). The menu-only methods retain the usual reward correction in their forecasts. Check identical starting states and decisions between channels with the same initial reports until distinguishing evidence arrives. Prior must remain identical across channels throughout.

**Shadow intervention.** Two additional actors, Rank-shadow and Noisy-shadow, also drive themselves. Each retains its own current menu, including its own inherited reward correction. Replace just its extra sixteen records with a second observer's records. This observer shares the actor's exact motion, actions and pre-switch reports. Thereafter it receives the opposite reporting quality on that same trajectory. Its current forecasts never replace the actor's. This diagnostic can deliberately pair inconsistent observations and forecasts. A difference from ordinary driving can therefore reflect the cost of inconsistency. The retrained menu-only comparisons are separate.

**Primary measure.** Average the actual endpoint reward across the 64 autonomous decisions, all four channels and all 384 starts within each fit. Higher is better. Retain every path and tie regardless of whether a replacement happened immediately. Test five directional contrasts in a single Holm family.

1. Rank over Menu
2. Noisy over Noisy-menu
3. Noisy over Rank
4. Rank over Rank-shadow
5. Noisy over Noisy-shadow

Require positive mean, positive lower bound of a paired 95% percentile bootstrap interval, at least ten paired wins and an adjusted one-sided sign test below 0.05. Exclude exact ties from the sign test only. Use 20,000 paired draws of the twelve whole fits with seed 10074. Paths, repeated channels and decisions are nested observations. Report the first eight and last sixteen decisions, changes between them, actual versus reported reward, channels, goals, layouts and delays descriptively. A change between early and late scores also reflects physical motion and evolving difficulty. This test cannot establish lifelong retention or real-world transfer.

## Results of independent driving

Each actor completed 18,432 visits on 4,608 distinct starts. This is 1,179,648 autonomous commands per actor and 9,437,184 across eight actors. The last eight shared prefix commands averaged 0.00650 true reward. On 2,286 starts the first report after takeover was replaced in the unreliable channels. All starts remain in the analysis. Only the twelve fits are resampled.

### Five tests on true reward

Positive differences favor the first actor. Each interval uses the same paired draws. Wins count fits with a strictly positive difference. The last column requires all four decision criteria above.

| Comparison | Reward difference [95% interval] | Wins | Sign p | Holm p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank − Menu | +0.04127 [+0.03581, +0.04654] | 12 | 0.000244 | 0.001221 | Yes |
| Noisy − Noisy-menu | +0.01975 [+0.01538, +0.02409] | 12 | 0.000244 | 0.001221 | Yes |
| Noisy − Rank | +0.01339 [+0.00815, +0.01874] | 11 | 0.003174 | 0.003174 | Yes |
| Rank − Rank-shadow | +0.06367 [+0.05342, +0.07299] | 12 | 0.000244 | 0.001221 | Yes |
| Noisy − Noisy-shadow | +0.09661 [+0.08807, +0.10441] | 12 | 0.000244 | 0.001221 | Yes |

### Early and late driving

Each score is a mean per command. The first eight commands cover 0 to 0.64 seconds. The final sixteen cover 3.84 to 5.12 seconds. Reported includes substitutions in the feedback seen by the actor. The other columns use the true objective. The shadow rows describe evaluation interventions.

| Actor | All 64 [95% interval] | First 8 | Final 16 | Final minus early [95% interval] | Reported |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | +0.05963 [+0.04608, +0.07353] | 0.00948 | 0.08561 | +0.07613 [+0.06480, +0.08673] | 0.08596 |
| Prior | +0.02195 [+0.00874, +0.03600] | 0.01564 | 0.02568 | +0.01005 [+0.00041, +0.01964] | 0.01708 |
| Rank | +0.11014 [+0.09713, +0.12436] | 0.02439 | 0.14513 | +0.12074 [+0.11095, +0.13051] | 0.11619 |
| Menu | +0.06887 [+0.05375, +0.08534] | 0.01213 | 0.09335 | +0.08123 [+0.06933, +0.09270] | 0.09288 |
| Noisy | +0.12353 [+0.10848, +0.13983] | 0.02793 | 0.16588 | +0.13795 [+0.12800, +0.14736] | 0.12240 |
| Noisy-menu | +0.10378 [+0.08937, +0.11972] | 0.02063 | 0.13896 | +0.11833 [+0.10728, +0.12942] | 0.11132 |
| Rank-shadow | +0.04647 [+0.03142, +0.06282] | 0.02119 | 0.05500 | +0.03382 [+0.01819, +0.05020] | 0.06506 |
| Noisy-shadow | +0.02692 [+0.01457, +0.04110] | 0.02436 | 0.02200 | -0.00237 [-0.01683, +0.01107] | 0.03824 |

### Matched channels and autonomous changes

In every channel pair the initial action matched and no decisions differed before the first differing report. Prior kept the same commands and true scores across all four channels. On the separately driven shadow trajectories, substituting the observer history changed 25.22% of Rank-shadow's and 29.43% of Noisy-shadow's commands relative to using their own histories at those same states. This immediate choice check uses the shadow actor's current menu. The five tests use independently driven returns.

Each channel row averages all 4,608 paths, each goal row 6,144 visits, and each delay or layout row 9,216 visits per actor. These groups overlap. Each entry is mean true reward over all 64 commands.

| Group | Original | Prior | Rank | Menu | Noisy | Noisy-menu | Rank-shadow | Noisy-shadow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean → clean | 0.24229 | 0.02195 | 0.25301 | 0.25069 | 0.25483 | 0.24981 | 0.17673 | 0.10179 |
| Clean → unreliable | -0.09060 | 0.02195 | -0.01723 | -0.08208 | 0.00954 | -0.01875 | -0.06925 | -0.04843 |
| Unreliable → clean | 0.20212 | 0.02195 | 0.22953 | 0.21118 | 0.22523 | 0.22074 | 0.15363 | 0.09075 |
| Unreliable → unreliable | -0.11529 | 0.02195 | -0.02475 | -0.10432 | 0.00451 | -0.03670 | -0.07523 | -0.03645 |
| center | 0.22752 | 0.29328 | 0.29806 | 0.23523 | 0.32029 | 0.29324 | 0.24279 | 0.25303 |
| shifted | -0.00653 | -0.12024 | 0.03062 | 0.00152 | 0.03578 | 0.02038 | -0.03997 | -0.07931 |
| reversal | -0.04210 | -0.10718 | 0.00173 | -0.03015 | 0.01451 | -0.00229 | -0.06341 | -0.09297 |
| 20 ms | 0.31622 | 0.22054 | 0.38728 | 0.33900 | 0.39513 | 0.37657 | 0.29150 | 0.25105 |
| 60 ms | -0.19697 | -0.17663 | -0.16701 | -0.20126 | -0.14807 | -0.16902 | -0.19856 | -0.19721 |
| 3 sensors, 4 motors | 0.10467 | 0.09266 | 0.15676 | 0.10803 | 0.17487 | 0.14964 | 0.09243 | 0.09272 |
| 7 sensors, 3 motors | 0.01459 | -0.04875 | 0.06352 | 0.02971 | 0.07219 | 0.05791 | 0.00051 | -0.03889 |

### Descriptive paired differences

These intervals are pointwise summaries. They do not confer additional passes. Final minus early compares the two actors' changes across windows, including the effects of traveling different paths.

| Group | Rank − Menu | Noisy − Noisy-menu | Noisy − Rank | Rank − Rank-shadow | Noisy − Noisy-shadow |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 8 | +0.01227 [+0.00973, +0.01478] | +0.00730 [+0.00416, +0.01041] | +0.00354 [+0.00141, +0.00559] | +0.00321 [+0.00210, +0.00426] | +0.00357 [+0.00278, +0.00436] |
| Final 16 | +0.05178 [+0.04166, +0.06125] | +0.02692 [+0.02071, +0.03352] | +0.02075 [+0.00916, +0.03222] | +0.09013 [+0.07343, +0.10450] | +0.14389 [+0.13063, +0.15622] |
| Final minus early | +0.03951 [+0.02994, +0.04939] | +0.01962 [+0.01353, +0.02681] | +0.01721 [+0.00605, +0.02875] | +0.08692 [+0.07047, +0.10134] | +0.14032 [+0.12720, +0.15256] |
| Clean → clean | +0.00232 [-0.00411, +0.00823] | +0.00502 [-0.00676, +0.02021] | +0.00182 [-0.00499, +0.00845] | +0.07628 [+0.06109, +0.09135] | +0.15304 [+0.13790, +0.16787] |
| Clean → unreliable | +0.06485 [+0.05331, +0.07593] | +0.02829 [+0.01998, +0.03583] | +0.02677 [+0.01818, +0.03652] | +0.05202 [+0.04105, +0.06353] | +0.05797 [+0.04846, +0.06728] |
| Unreliable → clean | +0.01834 [+0.01240, +0.02483] | +0.00449 [-0.00751, +0.01814] | -0.00430 [-0.01099, +0.00249] | +0.07590 [+0.06043, +0.08899] | +0.13447 [+0.12280, +0.14553] |
| Unreliable → unreliable | +0.07957 [+0.06608, +0.09313] | +0.04121 [+0.03002, +0.05347] | +0.02926 [+0.01833, +0.03904] | +0.05048 [+0.04042, +0.06061] | +0.04096 [+0.03525, +0.04592] |
| center | +0.06283 [+0.05564, +0.06981] | +0.02705 [+0.01757, +0.03570] | +0.02223 [+0.01360, +0.03097] | +0.05527 [+0.04396, +0.06604] | +0.06727 [+0.05638, +0.07657] |
| shifted | +0.02910 [+0.02316, +0.03541] | +0.01540 [+0.00817, +0.02468] | +0.00516 [-0.00094, +0.01116] | +0.07060 [+0.06125, +0.07904] | +0.11509 [+0.10683, +0.12455] |
| reversal | +0.03188 [+0.02504, +0.03816] | +0.01680 [+0.00957, +0.02415] | +0.01279 [+0.00558, +0.01974] | +0.06514 [+0.05235, +0.07745] | +0.10748 [+0.09624, +0.11788] |
| 20 ms | +0.04828 [+0.03862, +0.05726] | +0.01855 [+0.01008, +0.02881] | +0.00784 [+0.00270, +0.01290] | +0.09578 [+0.08054, +0.10968] | +0.14408 [+0.13107, +0.15656] |
| 60 ms | +0.03426 [+0.02894, +0.03969] | +0.02095 [+0.01503, +0.02679] | +0.01894 [+0.01228, +0.02608] | +0.03156 [+0.02526, +0.03751] | +0.04915 [+0.04303, +0.05492] |
| 3 sensors, 4 motors | +0.04873 [+0.04103, +0.05598] | +0.02523 [+0.02115, +0.02941] | +0.01811 [+0.00943, +0.02724] | +0.06433 [+0.05209, +0.07622] | +0.08215 [+0.07282, +0.09086] |
| 7 sensors, 3 motors | +0.03381 [+0.02727, +0.04014] | +0.01428 [+0.00663, +0.02234] | +0.00867 [+0.00563, +0.01183] | +0.06301 [+0.05161, +0.07330] | +0.11108 [+0.10225, +0.11956] |

### Do the earlier reports still matter near the end?

This descriptive breakdown was added after the pooled scores were available. Compare each switch with staying on the same incoming channel. Each paired start shares the physical state at takeover and the future substitution draws. A negative value means the actor that switched earned less than its counterpart. The later difference also includes consequences of steering down different paths. Prior had zero difference in every fit and window. The other five methods are shown with pointwise intervals.

| Switch minus steady | Actor | First 8 [95% interval] | Final 16 [95% interval] | Change [95% interval] |
| --- | --- | ---: | ---: | ---: |
| Unreliable → clean minus Clean → clean | Original | -0.07260 [-0.07752, -0.06742] | +0.00300 [-0.00455, +0.01115] | +0.07560 [+0.06797, +0.08324] |
| Unreliable → clean minus Clean → clean | Rank | -0.05615 [-0.06004, -0.05218] | -0.00020 [-0.01189, +0.01020] | +0.05595 [+0.04495, +0.06683] |
| Unreliable → clean minus Clean → clean | Menu | -0.07044 [-0.07562, -0.06484] | -0.00065 [-0.01346, +0.00910] | +0.06979 [+0.05379, +0.08221] |
| Unreliable → clean minus Clean → clean | Noisy | -0.04902 [-0.05341, -0.04497] | -0.00162 [-0.01017, +0.00645] | +0.04740 [+0.03990, +0.05532] |
| Unreliable → clean minus Clean → clean | Noisy-menu | -0.05334 [-0.05893, -0.04758] | -0.00370 [-0.01425, +0.00708] | +0.04964 [+0.03910, +0.06102] |
| Clean → unreliable minus Unreliable → unreliable | Original | +0.04643 [+0.04151, +0.05083] | +0.01186 [-0.00164, +0.02510] | -0.03458 [-0.05086, -0.01868] |
| Clean → unreliable minus Unreliable → unreliable | Rank | +0.03164 [+0.02774, +0.03577] | +0.00506 [-0.00508, +0.01595] | -0.02658 [-0.03773, -0.01489] |
| Clean → unreliable minus Unreliable → unreliable | Menu | +0.04295 [+0.03823, +0.04760] | +0.00973 [+0.00088, +0.01940] | -0.03322 [-0.04234, -0.02353] |
| Clean → unreliable minus Unreliable → unreliable | Noisy | +0.02517 [+0.02149, +0.02980] | +0.00137 [-0.00397, +0.00761] | -0.02380 [-0.03186, -0.01649] |
| Clean → unreliable minus Unreliable → unreliable | Noisy-menu | +0.03048 [+0.02391, +0.03664] | +0.00945 [-0.00844, +0.02628] | -0.02104 [-0.03935, -0.00465] |

### Reproduction

Run `python -m lab.continual.trust.recovery --check` from the repository root with NumPy. The check validates the frozen inputs, schedules, prefix and channel constraints stored in the [per-path archive](data/recovery.npz), then regenerates the tables. Run `python -m unittest -v lab.tests.test_trust_recovery` for the [tests](../../lab/tests/test_trust_recovery.py). To replay all trajectories with the original numerical backend, run `lab/.cache/r7/env/bin/python -m lab.continual.trust.recovery --compare --device cuda`. Use `--publish` instead of `--compare` to replace the measurements and tables. The simulation reloads previously fitted weights, including Noisy-menu from [the report-quality archive](data/reliability.npz). It performs no training.

The archive includes pathwise full, early and late mean rewards, unreliable-channel report means, the shared prefix mean, initial actions, first substitution opportunities, first action disagreements and counts of changes under the shadow intervention. The trace digests cover the shared prefix reward sequence and final sixteen records, followed by all autonomous commands, true rewards and actor reports. Checking those complete traces requires simulation. The numerical archive digest is `a9874076d73ad002250731a8ad715972c9521209e74aa3f9dc187eea237fb21e`.

## Interpretation

**Recent feedback helped the network steer.** Rank and Noisy each beat their own retrained menu-only control in all twelve fits. The controls retain the usual short-term correction. The advantage therefore concerns the extra record of reports and prediction errors. Replacing that record during evaluation also hurt both actors. That intervention can make the record conflict with the current forecasts, so its larger effect is a poor estimate of what the history alone is worth.

**The two tests favor different choices.** On [prescribed paths](reliability.md), Noisy trailed Rank slightly when a proposed action was held for 160 ms. Here the body takes one 80 ms step, receives feedback and chooses again. Noisy beat Rank in eleven fits. Its mean advantage grew from 0.00354 in the first eight steps to 0.02075 in the last sixteen. The test also changes the sampled paths and the states the controllers visit. It cannot tell us which change explains the difference.

**Noisy's advantage was concentrated in unreliable feedback.** It gained 0.02677 over Rank when reports became unreliable and 0.02926 when they stayed unreliable. Both intervals for incoming clean reports include zero. On the two unreliable channels, Prior still had the higher average reward. When clean reports returned, Noisy averaged 0.22523 compared with Prior's 0.02195. These are descriptive comparisons. Noisy trained with [correlated noise](diversity.md) and faced independent report substitutions here.

**Earlier errors had a smaller effect by the end.** After a switch from unreliable to clean reports, Noisy initially trailed its always-clean counterpart by 0.04902. In the last sixteen steps that gap was 0.00162, with an interval spanning zero. The menu-only controls showed a similar pattern. The ordinary correction also has a limited memory, so closing the initial gap cannot establish which mechanism helped. A small final difference also leaves room for harm on individual paths.

**Motor delay remains a problem.** Noisy averaged 0.39513 at 20 ms and −0.14807 at 60 ms. Every actor had a negative mean at the longer delay. The [score](../../lab/continual/goals.py) ranges from −1 to +1 and crosses zero at a distance of 0.6 from the target for a single endpoint. Mean reward gives no success rate. These short visits on two cable layouts support a claim about feedback use in this setting. They leave transfer to the main bodies and long-term learning open.

**Verification.** Repeating the entire CUDA simulation reproduced all 24 trajectory digests and the numerical archive digest exactly. The [optional PyTorch environment](reproduce.md) runs one additional test that replays a 60 ms reversal with separate single-body NumPy observers and checks the commands, true scores and received reports exactly. Tiny CPU batches can round otherwise identical computed forecasts differently. The CPU forecast comparison allows an absolute discrepancy up to 10⁻¹². Every CUDA comparison, every action and every simulator outcome requires exact agreement.

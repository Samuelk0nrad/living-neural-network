# Can the model learn which sensors matter to each other?

These ten models trained from seeds 960–971. Original drove the
10,752 paired decisions on starts 152000–152095. Lower cost means
less reward missed per decision. Each network also drove full
visits, where higher reward is better.

Self uses only its own reading. Uniform averages the other readings.
Select learns a separate weight for each other reading. All three
use 576 extra weights and the same projection. Prior changes only
the starting prediction. Fit changes only how the correction compares
sensor readings. Names without a prefix change both.

| Model | Cost | True endpoints | Best when different | Ordinary | 40 ms | Failures | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.023956 | 0.018045 | 24.23% | +0.07029 | +0.00317 | 1187 / 1017 / 987 | 8.11 |
| Self | 0.024304 | 0.019697 | 24.02% | +0.06492 | -0.01578 | 1206 / 902 / 979 | 9.85 |
| Uniform | 0.023315 | 0.017740 | 24.92% | +0.05640 | -0.01391 | 1230 / 1043 / 992 | 9.64 |
| Select | 0.023371 | 0.017455 | 24.61% | +0.04169 | -0.01279 | 1215 / 1099 / 1022 | 9.63 |
| Prior · Self | 0.024053 | 0.017717 | 24.52% | +0.06385 | +0.00460 | 1185 / 1036 / 977 | 9.85 |
| Prior · Uniform | 0.023614 | 0.018362 | 24.37% | +0.06133 | +0.00065 | 1202 / 1072 / 995 | 9.63 |
| Prior · Select | 0.023482 | 0.017601 | 24.79% | +0.05245 | -0.01346 | 1216 / 1055 / 1010 | 9.63 |
| Fit · Self | 0.025038 | 0.021189 | 22.84% | +0.05813 | -0.01618 | 1190 / 889 / 985 | 9.84 |
| Fit · Uniform | 0.023390 | 0.017341 | 24.97% | +0.07479 | +0.00170 | 1212 / 983 / 981 | 9.63 |
| Fit · Select | 0.022478 | 0.016537 | 25.03% | +0.08010 | +0.00880 | 1201 / 1060 / 994 | 9.63 |

## Did the learned weights matter at inference?

Freeze each Select network and force all other sensors to have
equal weight at prediction time. Keep every learned feature and
all motion forecasts. A negative change favors removing selection.
These diagnostic copies did not drive. Uniform in the main table
trained with equal weights from the beginning.

| Model | Cost | Forced equal | Difference [95% interval] | Better with equal weights |
| --- | ---: | ---: | ---: | ---: |
| Select | 0.023371 | 0.025278 | +0.001907 [+0.000934, +0.003066] | 1 |
| Prior · Select | 0.023482 | 0.025242 | +0.001761 [+0.000918, +0.002652] | 2 |
| Fit · Select | 0.022478 | 0.022814 | +0.000336 [-0.000125, +0.000835] | 4 |

[Time per decision on four layouts](selection-times.md)

Failures are ordinary planar crashes / cart falls / quad crashes.
Seconds give the median GPU time for 8,192 updates excluding setup.

## Three planned checks against Original

Negative changes save reward. The sign tests adjust for three
comparisons using Holm. A gain also needs to beat Self and Uniform
at the same size. The last column gives the largest
mean cost difference when leaving out one body at a time.

| Change | Cost difference [95% interval] | Wins | Holm p | Beat Original | Beat Self and Uniform | Worst omission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Select | -0.000585 [-0.001152, -0.000018] | 9/12 | 0.14600 | No | No | -0.000367 |
| Prior · Select | -0.000474 [-0.001284, +0.000454] | 8/12 | 0.19385 | No | No | +0.000002 |
| Fit · Select | -0.001478 [-0.002170, -0.000709] | 11/12 | 0.00952 | Yes | No | -0.000213 |

## All paired comparisons

Cost wins count fits that missed less reward. Visit wins count
fits that earned higher reward. Each check resamples twelve
paired fits 20,000 times and uses the stated reference.
Visit pass also requires no consistent protected loss or extra
ordinary failures. Diagnostics cannot qualify a new treatment.

| Contrast | Cost difference [95% interval] | Wins | Ordinary [95% interval] | Wins | 40 ms [95% interval] | Wins | Visit pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self vs Original | +0.000348 [-0.000550, +0.001210] | 5 | -0.00537 [-0.02035, +0.00821] | 6 | -0.01895 [-0.02567, -0.01162] | 2 | No |
| Uniform vs Original | -0.000641 [-0.001373, +0.000167] | 9 | -0.01389 [-0.02307, -0.00492] | 3 | -0.01708 [-0.02493, -0.00994] | 1 | No |
| Select vs Original | -0.000585 [-0.001152, -0.000018] | 9 | -0.02861 [-0.03833, -0.01829] | 1 | -0.01596 [-0.02603, -0.00574] | 2 | No |
| Prior · Self vs Original | +0.000097 [-0.000421, +0.000572] | 4 | -0.00644 [-0.01459, +0.00241] | 3 | +0.00143 [-0.00872, +0.01092] | 7 | No |
| Prior · Uniform vs Original | -0.000342 [-0.000851, +0.000161] | 9 | -0.00897 [-0.01909, +0.00252] | 2 | -0.00252 [-0.01203, +0.00457] | 8 | No |
| Prior · Select vs Original | -0.000474 [-0.001284, +0.000454] | 8 | -0.01784 [-0.02747, -0.00812] | 2 | -0.01663 [-0.02618, -0.00764] | 1 | No |
| Fit · Self vs Original | +0.001082 [+0.000182, +0.001999] | 4 | -0.01216 [-0.02038, -0.00416] | 2 | -0.01935 [-0.03126, -0.00728] | 3 | No |
| Fit · Uniform vs Original | -0.000566 [-0.001321, +0.000231] | 9 | +0.00449 [-0.00758, +0.01464] | 8 | -0.00147 [-0.01610, +0.01395] | 6 | No |
| Fit · Select vs Original | -0.001478 [-0.002170, -0.000709] | 11 | +0.00981 [-0.00532, +0.02452] | 7 | +0.00563 [-0.00573, +0.01616] | 8 | No |
| Select vs Self | -0.000933 [-0.002054, +0.000056] | 6 | -0.02323 [-0.03482, -0.00957] | 2 | +0.00300 [-0.00719, +0.01265] | 7 | No |
| Select vs Uniform | +0.000056 [-0.000886, +0.000859] | 5 | -0.01471 [-0.02224, -0.00665] | 2 | +0.00112 [-0.00925, +0.01185] | 5 | No |
| Uniform vs Self | -0.000989 [-0.002107, +0.000149] | 10 | -0.00852 [-0.01887, +0.00458] | 2 | +0.00187 [-0.00994, +0.01107] | 8 | No |
| Prior · Select vs Prior · Self | -0.000571 [-0.001465, +0.000372] | 9 | -0.01140 [-0.02300, -0.00019] | 5 | -0.01806 [-0.02565, -0.00806] | 1 | No |
| Prior · Select vs Prior · Uniform | -0.000132 [-0.000820, +0.000644] | 7 | -0.00888 [-0.01646, -0.00078] | 3 | -0.01411 [-0.02036, -0.00839] | 1 | No |
| Prior · Uniform vs Prior · Self | -0.000439 [-0.001133, +0.000287] | 8 | -0.00252 [-0.01458, +0.00951] | 5 | -0.00395 [-0.01199, +0.00505] | 5 | No |
| Fit · Select vs Fit · Self | -0.002560 [-0.003724, -0.001452] | 10 | +0.02197 [+0.00405, +0.03854] | 8 | +0.02498 [+0.00982, +0.04044] | 9 | No |
| Fit · Select vs Fit · Uniform | -0.000912 [-0.001538, -0.000278] | 9 | +0.00532 [-0.00274, +0.01306] | 7 | +0.00710 [-0.00427, +0.01837] | 7 | No |
| Fit · Uniform vs Fit · Self | -0.001648 [-0.002956, -0.000547] | 10 | +0.01665 [+0.00165, +0.02888] | 10 | +0.01788 [-0.00351, +0.03877] | 9 | No |

## What changed on each body?

Differences in missed reward against Original. Negative saves reward.

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self | +0.00113 | -0.00559 | +0.00044 | -0.00280 | +0.00426 | -0.00019 | +0.00519 |
| Uniform | -0.00124 | -0.00178 | +0.00050 | +0.00069 | -0.00145 | -0.00014 | -0.00107 |
| Select | -0.00178 | -0.00136 | +0.00067 | +0.00171 | -0.00149 | +0.00005 | -0.00189 |
| Prior · Self | +0.00091 | +0.00048 | +0.00056 | -0.00212 | +0.00111 | -0.00017 | -0.00009 |
| Prior · Uniform | -0.00176 | +0.00281 | +0.00095 | +0.00096 | -0.00182 | -0.00023 | -0.00330 |
| Prior · Select | -0.00129 | +0.00019 | +0.00087 | +0.00209 | -0.00172 | -0.00013 | -0.00333 |
| Fit · Self | +0.00287 | -0.00282 | +0.00000 | -0.00389 | +0.00738 | -0.00014 | +0.00418 |
| Fit · Uniform | -0.00085 | -0.00407 | +0.00039 | -0.00028 | +0.00016 | -0.00026 | +0.00095 |
| Fit · Select | -0.00044 | -0.00907 | -0.00059 | -0.00061 | +0.00047 | -0.00027 | +0.00017 |

## How much does a mistake cost on each body?

These descriptive checks help interpret the absolute differences.
Random is the expected cost of choosing uniformly from the same
menu. Tied is the fraction where every choice earned the same
reward. The last two columns compare mean cost with random choice.
A negative number means less reward missed than a random choice.
These are short choices on fixed histories. Random never drives.

| Body | Random | Tied | Original − random | Fit · Select − random |
| --- | ---: | ---: | ---: | ---: |
| Polar arm | 0.033560 | 0.00% | -0.015521 | -0.015965 |
| Arm | 0.104148 | 0.00% | -0.032063 | -0.041135 |
| Planar drone | 0.007288 | 58.07% | +0.000161 | -0.000434 |
| Cart | 0.021873 | 41.28% | -0.001867 | -0.002472 |
| Tracker | 0.063370 | 0.00% | -0.034808 | -0.034336 |
| Quad | 0.000698 | 37.96% | +0.000130 | -0.000141 |
| Rover | 0.033931 | 0.00% | -0.013208 | -0.013040 |

### How sensitive is the result to the reward scale?

We added this descriptive check after seeing the results. Divide
each model’s mean missed reward on a body by Random on that body,
then average the ratios with equal weight per body. A score of
1 matches random choice. Lower is better. Small denominators can
magnify small absolute changes. The last two columns leave out
one body at a time to show that sensitivity. The original
decision and driving tests still use the simulator’s reward units.

| Bodies | Model | Scaled cost | Change vs Original | Lowest change after omission | Highest change after omission |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main seven | Original | 0.773409 | — | — | — |
| Main seven | Self | 0.752635 | -0.020774 | -0.049740 | +0.022061 |
| Main seven | Uniform | 0.743709 | -0.029699 | -0.046085 | -0.001378 |
| Main seven | Select | 0.786697 | +0.013288 | +0.000105 | +0.024794 |
| Main seven | Prior · Self | 0.741496 | -0.031913 | -0.049945 | +0.004325 |
| Main seven | Prior · Uniform | 0.730210 | -0.043198 | -0.072090 | +0.003737 |
| Main seven | Prior · Select | 0.754547 | -0.018862 | -0.041990 | +0.008915 |
| Main seven | Fit · Self | 0.762687 | -0.010722 | -0.033032 | +0.020037 |
| Main seven | Fit · Uniform | 0.721041 | -0.052368 | -0.070007 | +0.001144 |
| Main seven | Fit · Select | 0.689899 | -0.083510 | -0.098670 | -0.032868 |

[Follow-up design](selection-protocol.md) · [Transfer and failures](selection-transfer.md) · [Recorded choices](data/selection-decisions.json) · [Recorded visits](data/selection.json)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

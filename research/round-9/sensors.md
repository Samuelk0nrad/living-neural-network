# In which part of the estimator do interactions help?

These eight recipes trained on seeds 940–951. Original drove the
10,752 paired decisions on starts 148000–148095. Lower cost means
less missed reward. For the complete visits each model drove
independently, and larger reward is better.

Prior changes the features that predict reward before correction.
Fit changes only the features used by the local regression.
Cross and Local alone change both. Local uses the same sensor.
Cross uses the other sensors. Pool transforms the shared summary
of all sensors. Every variant except Original adds 576 weights.
All eight have the same adaptation rule at deployment.

| Model | Cost | True endpoints | Best when different | Ordinary | 40 ms | Failures | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.022604 | 0.017577 | 24.01% | +0.07411 | -0.00323 | 1180 / 1004 / 988 | 8.10 |
| Local | 0.024915 | 0.019752 | 23.28% | +0.04490 | -0.03731 | 1220 / 891 / 987 | 8.31 |
| Cross | 0.024014 | 0.017976 | 24.55% | +0.03545 | -0.03955 | 1217 / 1088 / 998 | 8.34 |
| Prior local | 0.023540 | 0.017028 | 24.95% | +0.05022 | -0.03448 | 1195 / 1068 / 984 | 8.31 |
| Prior cross | 0.023219 | 0.017817 | 24.55% | +0.04009 | -0.02869 | 1218 / 1043 / 993 | 8.33 |
| Fit local | 0.025968 | 0.021422 | 21.76% | +0.04075 | -0.04262 | 1191 / 920 / 982 | 8.31 |
| Fit cross | 0.021542 | 0.016075 | 25.56% | +0.07439 | -0.00586 | 1207 / 1005 / 990 | 8.34 |
| Prior pool | 0.024188 | 0.018936 | 23.62% | +0.03002 | -0.04267 | 1218 / 1093 / 976 | 8.34 |

Failures are ordinary planar crashes / cart falls / quad crashes.
Seconds give the median GPU time for 8,192 updates excluding setup.

## Three planned checks against Original

Negative changes save reward. The sign tests adjust for three
comparisons using Holm. A gain also needs to beat Local
at the same size. The last column gives the largest
mean cost difference when leaving out one body at a time.

| Change | Cost difference [95% interval] | Wins | Holm p | Beat Original | Beat Local | Worst omission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior cross | +0.000615 [+0.000051, +0.001169] | 5/12 | 1.00000 | No | No | +0.001315 |
| Fit cross | -0.001062 [-0.001687, -0.000512] | 9/12 | 0.21899 | No | Yes | -0.000140 |
| Prior pool | +0.001583 [+0.000898, +0.002255] | 1/12 | 1.00000 | No | No | +0.002119 |

## All paired comparisons

Cost wins count fits that missed less reward. Visit wins count
fits that earned higher reward. Each check resamples twelve
paired fits 20,000 times and uses the stated reference.
Visit pass also requires no consistent protected loss or extra
ordinary failures. Diagnostics cannot qualify a new treatment.

| Contrast | Cost difference [95% interval] | Wins | Ordinary [95% interval] | Wins | 40 ms [95% interval] | Wins | Visit pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local vs Original | +0.002311 [+0.001335, +0.003329] | 0 | -0.02921 [-0.04611, -0.01217] | 2 | -0.03407 [-0.05164, -0.01695] | 1 | No |
| Cross vs Original | +0.001410 [+0.000710, +0.002284] | 1 | -0.03866 [-0.04947, -0.02836] | 0 | -0.03632 [-0.04964, -0.02379] | 0 | No |
| Prior local vs Original | +0.000936 [+0.000277, +0.001613] | 4 | -0.02388 [-0.03672, -0.01061] | 1 | -0.03125 [-0.04710, -0.01650] | 2 | No |
| Prior cross vs Original | +0.000615 [+0.000051, +0.001169] | 5 | -0.03402 [-0.04781, -0.01997] | 1 | -0.02546 [-0.03836, -0.01296] | 2 | No |
| Fit local vs Original | +0.003363 [+0.002268, +0.004504] | 0 | -0.03336 [-0.04691, -0.01835] | 2 | -0.03938 [-0.05250, -0.02689] | 0 | No |
| Fit cross vs Original | -0.001062 [-0.001687, -0.000512] | 9 | +0.00028 [-0.01034, +0.01120] | 6 | -0.00263 [-0.01405, +0.00798] | 7 | No |
| Prior pool vs Original | +0.001583 [+0.000898, +0.002255] | 1 | -0.04409 [-0.05669, -0.03220] | 0 | -0.03944 [-0.05318, -0.02577] | 0 | No |
| Cross vs Local | -0.000901 [-0.002089, +0.000205] | 7 | -0.00945 [-0.02487, +0.00598] | 5 | -0.00225 [-0.01337, +0.00852] | 6 | No |
| Prior cross vs Prior local | -0.000321 [-0.001016, +0.000342] | 8 | -0.01014 [-0.02501, +0.00547] | 3 | +0.00579 [-0.00432, +0.01642] | 6 | No |
| Fit cross vs Fit local | -0.004425 [-0.005599, -0.003271] | 12 | +0.03364 [+0.02305, +0.04406] | 12 | +0.03676 [+0.02648, +0.04925] | 12 | No |
| Prior pool vs Prior local | +0.000648 [-0.000039, +0.001372] | 4 | -0.02021 [-0.03203, -0.00905] | 1 | -0.00819 [-0.01970, +0.00324] | 5 | No |
| Prior cross vs Cross | -0.000795 [-0.001526, -0.000071] | 8 | +0.00464 [-0.00189, +0.01168] | 6 | +0.01087 [+0.00208, +0.01978] | 9 | No |
| Prior local vs Local | -0.001375 [-0.002582, -0.000157] | 8 | +0.00532 [-0.01081, +0.02040] | 7 | +0.00282 [-0.00618, +0.01132] | 7 | No |
| Fit cross vs Cross | -0.002472 [-0.003218, -0.001826] | 12 | +0.03894 [+0.03238, +0.04544] | 12 | +0.03370 [+0.02036, +0.04816] | 11 | No |
| Fit local vs Local | +0.001052 [+0.000182, +0.001777] | 2 | -0.00415 [-0.01583, +0.00922] | 3 | -0.00531 [-0.01657, +0.00559] | 6 | No |
| Prior pool vs Prior cross | +0.000969 [+0.000576, +0.001419] | 0 | -0.01007 [-0.01758, -0.00468] | 1 | -0.01398 [-0.02204, -0.00612] | 2 | No |
| Prior pool vs Cross | +0.000174 [-0.000539, +0.000848] | 5 | -0.00543 [-0.01073, +0.00037] | 4 | -0.00312 [-0.00672, +0.00065] | 4 | No |

## What changed on each body?

Differences in missed reward against Original. Negative saves reward.

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | +0.00316 | +0.00148 | -0.00035 | -0.00044 | +0.00472 | +0.00028 | +0.00733 |
| Cross | +0.00014 | +0.00760 | +0.00015 | +0.00247 | -0.00007 | +0.00031 | -0.00074 |
| Prior local | +0.00233 | +0.00196 | -0.00029 | +0.00204 | +0.00126 | -0.00009 | -0.00067 |
| Prior cross | -0.00168 | +0.00899 | +0.00086 | +0.00127 | -0.00178 | +0.00023 | -0.00358 |
| Fit local | +0.00484 | +0.00239 | +0.00022 | +0.00073 | +0.00984 | +0.00027 | +0.00526 |
| Fit cross | -0.00076 | -0.00659 | -0.00051 | +0.00127 | -0.00138 | +0.00013 | +0.00041 |
| Prior pool | +0.00028 | +0.00933 | +0.00001 | +0.00268 | +0.00042 | -0.00001 | -0.00163 |

## How much does a mistake cost on each body?

These descriptive checks help interpret the absolute differences.
Random is the expected cost of choosing uniformly from the same
menu. Tied is the fraction where every choice earned the same
reward. The last two columns compare mean cost with random choice.
A negative number means less reward missed than a random choice.
These are short choices on fixed histories. Random never drives.

| Body | Random | Tied | Original − random | Fit cross − random |
| --- | ---: | ---: | ---: | ---: |
| Polar arm | 0.034344 | 0.00% | -0.018568 | -0.019330 |
| Arm | 0.109652 | 0.00% | -0.039376 | -0.045969 |
| Planar drone | 0.007893 | 59.11% | +0.000364 | -0.000142 |
| Cart | 0.019905 | 42.77% | -0.004680 | -0.003409 |
| Tracker | 0.063336 | 0.00% | -0.034872 | -0.036248 |
| Quad | 0.000952 | 37.43% | -0.000417 | -0.000291 |
| Rover | 0.031699 | 0.00% | -0.012003 | -0.011597 |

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
| Main seven | Original | 0.649228 | — | — | — |
| Main seven | Local | 0.739948 | +0.090719 | +0.057527 | +0.113176 |
| Main seven | Cross | 0.723959 | +0.074731 | +0.032118 | +0.091060 |
| Main seven | Prior local | 0.657735 | +0.008507 | -0.007193 | +0.025079 |
| Main seven | Prior cross | 0.692525 | +0.043297 | +0.010717 | +0.069356 |
| Main seven | Fit local | 0.768186 | +0.118958 | +0.091366 | +0.135156 |
| Main seven | Fit cross | 0.655055 | +0.005826 | -0.015233 | +0.017471 |
| Main seven | Prior pool | 0.674350 | +0.025122 | +0.006836 | +0.037865 |

[Follow-up design](sensor-protocol.md) · [Transfer and failures](sensors-transfer.md) · [Recorded choices](data/sensors-decisions.json) · [Recorded visits](data/sensors.json)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

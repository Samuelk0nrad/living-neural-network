# What happened when we blocked a gradient?

These seven models trained independently of the first comparison.
They used seeds 920–931. Each faced the same 10,752 decisions on
starts 144000–144095, then drove its own visits. All seven have
4,073 parameters. Every one uses the complete adaptive rule live.

Stop slope and Stop matched hold the calibration fraction fixed
when computing derivatives. Stop both also holds the mixing weight
fixed. Their forward values at fixed parameters remain identical
to Slope or Matched. Anchored takes one update on the average of
the Original and Matched losses on the same examples.

## Choices and visits

Lower costs are better. The true-endpoint diagnostic supplies the
actual future observations after the model commits its choice.
Higher visit rewards are better. Failures count planar crashes /
cart falls / quad crashes at ordinary timing. Seconds are median
GPU train times excluding setup and world generation.

| Model | Cost | True endpoints | Best when different | Ordinary | 40 ms | Failures | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.023917 | 0.017205 | 23.86% | +0.07123 | +0.00390 | 1191 / 1030 / 987 | 8.10 |
| Slope | 0.032948 | 0.029464 | 20.86% | -0.20633 | -0.31751 | 1256 / 1126 / 1002 | 8.70 |
| Stop slope | 0.025015 | 0.019390 | 22.44% | +0.07815 | +0.00147 | 1180 / 940 / 980 | 8.47 |
| Matched | 0.036984 | 0.034872 | 19.83% | -0.31811 | -0.41920 | 1289 / 1221 / 1011 | 11.83 |
| Stop matched | 0.027916 | 0.022100 | 21.51% | +0.04128 | -0.03067 | 1187 / 963 / 997 | 11.36 |
| Stop both | 0.025447 | 0.019472 | 22.49% | +0.06540 | +0.00059 | 1191 / 983 / 970 | 10.87 |
| Anchored | 0.033468 | 0.029944 | 20.57% | -0.20815 | -0.31828 | 1265 / 1090 / 1011 | 13.59 |

## Does blocking the gradient or adding a second loss help?

Each row uses the training control specified in advance. Stop both is compared with Stop matched to isolate the mixing derivative.
Each change subtracts the reference. Negative saves reward.
We resampled whole training fits 20,000 times. Wins count lower cost by training fit.
Holm adjusts the sign tests within this table. The decision test needs
a negative interval, at least ten wins and adjusted p at most 0.05.

| Change | Cost difference [95% interval] | Wins | Holm p | Decision pass | Worst omission |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stop slope vs Slope | -0.007933 [-0.009900, -0.006013] | 12/12 | 0.00098 | Yes | -0.004803 |
| Stop matched vs Matched | -0.009068 [-0.011756, -0.006285] | 12/12 | 0.00098 | Yes | -0.004957 |
| Stop both vs Stop matched | -0.002468 [-0.004020, -0.001248] | 12/12 | 0.00098 | Yes | -0.001836 |
| Anchored vs Matched | -0.003516 [-0.006384, -0.000739] | 10/12 | 0.01929 | Yes | -0.002285 |

## Does it improve on Original?

A recovery can still leave the model worse than Original. We test replacement separately.
Each change subtracts the reference. Negative saves reward.
We resampled whole training fits 20,000 times. Wins count lower cost by training fit.
Holm adjusts the sign tests within this table. The decision test needs
a negative interval, at least ten wins and adjusted p at most 0.05.

| Change | Cost difference [95% interval] | Wins | Holm p | Decision pass | Worst omission |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stop slope vs Original | +0.001098 [+0.000385, +0.001826] | 3/12 | 1.00000 | No | +0.001512 |
| Stop matched vs Original | +0.003999 [+0.002874, +0.005248] | 0/12 | 1.00000 | No | +0.004692 |
| Stop both vs Original | +0.001531 [+0.000819, +0.002272] | 1/12 | 1.00000 | No | +0.002013 |
| Anchored vs Original | +0.009551 [+0.006502, +0.012541] | 1/12 | 1.00000 | No | +0.011162 |

## All contrasts and visit checks

Positive changes in either visit column earned more reward.
Parentheses give how many of the twelve fits earned more. Each
check compares with the stated reference under the full
[driving rules](protocol.md). Increased failures use ordinary timing.

| Contrast | Cost change | Ordinary [95% interval] (wins) | 40 ms [95% interval] (wins) | Protected losses | More failures | Visit pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slope vs Original | +0.009031 | -0.27757 [-0.34405, -0.20856] (0) | -0.32141 [-0.38871, -0.24795] (0) | Polar arm, Planar drone, Tracker, Rover, Tray, Moving goal, Moving feedback benefit, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Stop slope vs Original | +0.001098 | +0.00692 [-0.00499, +0.01675] (9) | -0.00244 [-0.00940, +0.00450] (7) | Polar arm, Arm, Motor reversal, last 10 s | — | No |
| Matched vs Original | +0.013067 | -0.38935 [-0.46891, -0.31180] (0) | -0.42310 [-0.47978, -0.36465] (0) | Polar arm, Arm, Planar drone, Cart, Tracker, Rover, Tray, Ring, Ring feedback benefit, After reversal, Moving goal, Moving feedback benefit, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Stop matched vs Original | +0.003999 | -0.02995 [-0.06341, -0.00417] (4) | -0.03458 [-0.07318, -0.00598] (3) | Polar arm, Arm, Ring, Ring feedback benefit, After reversal, Motor reversal, last 10 s | Quad | No |
| Stop both vs Original | +0.001531 | -0.00584 [-0.01882, +0.00613] (5) | -0.00331 [-0.01593, +0.00871] (4) | Arm, After reversal, Motor reversal, last 10 s | — | No |
| Anchored vs Original | +0.009551 | -0.27939 [-0.35193, -0.20850] (0) | -0.32219 [-0.38790, -0.25356] (0) | Polar arm, Planar drone, Cart, Tracker, Rover, Tray, Ring feedback benefit, Moving goal, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Stop slope vs Slope | -0.007933 | +0.28449 [+0.21180, +0.35379] (12) | +0.31898 [+0.24356, +0.38847] (12) | Crane | — | No |
| Stop matched vs Matched | -0.009068 | +0.35939 [+0.28207, +0.43361] (12) | +0.38853 [+0.32091, +0.45187] (12) | Crane, Wheel | — | No |
| Stop both vs Stop matched | -0.002468 | +0.02411 [+0.00466, +0.05122] (9) | +0.03127 [+0.00315, +0.06794] (8) | — | Planar drone, Cart | No |
| Anchored vs Matched | -0.003516 | +0.10996 [+0.02632, +0.18945] (10) | +0.10092 [+0.03007, +0.17278] (10) | — | — | Yes |
| Stop both vs Matched | -0.011536 | +0.38351 [+0.31160, +0.45567] (12) | +0.41980 [+0.36023, +0.47810] (12) | Crane, Wheel | — | No |

## What if we bypass calibration at inference?

Each diagnostic observer uses the exact same weights as its
partner. Both use the same history and forecast the same movements.
We bypassed only the slope adjustment, including in the regressions
used to weight the two histories. These extra observers never drove.
A negative change means skipping the adjustment reduced cost.

| Training | Live cost | Without slope | Change [95% interval] | Lower cost | True endpoints without slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.023917 | 0.028643 | +0.004727 [+0.003738, +0.005751] | 0 | 0.024048 |
| Slope | 0.032948 | 0.033708 | +0.000760 [-0.000683, +0.002720] | 7 | 0.030165 |
| Stop slope | 0.025015 | 0.031279 | +0.006264 [+0.005394, +0.007149] | 0 | 0.027080 |
| Matched | 0.036984 | 0.036971 | -0.000012 [-0.000659, +0.000553] | 4 | 0.033929 |
| Stop matched | 0.027916 | 0.034237 | +0.006321 [+0.004142, +0.008328] | 1 | 0.029675 |
| Stop both | 0.025447 | 0.032795 | +0.007347 [+0.006225, +0.008576] | 0 | 0.028732 |
| Anchored | 0.033468 | 0.034175 | +0.000707 [-0.000603, +0.002348] | 3 | 0.030696 |

[Follow-up design](calibration-protocol.md) · [When calibration switches off](saturation.md) · [Transfer and failures](calibration-transfer.md) · [Recorded choices](data/calibration-decisions.json) · [Recorded visits](data/calibration.json)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

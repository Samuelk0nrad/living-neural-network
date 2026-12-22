# What does live adaptation buy with the same weights?

These nine rules load the same twelve [Original files](replication.md).
They see new starts 160000–160095. Live drives the common choices.
All nine have identical movement error on those histories. Each then
steers independently in the complete visits. No weight updates occur.

High means a ridge penalty of 0.01 and low means 0.001. Slope
calibrates how strongly the correction varies with the command.
8/16 selects between histories with two completed outcomes. Live
uses 8/16, low and slope. As trained uses eight, high and no slope.
Prior alone drops both the varying correction and its intercept.

## Missed reward on identical decisions

Lower is better. On the seven main bodies there are 10,752 shared
choices. On the four additional mechanisms there are 6,144. The
two sets are kept separate. Intervals use 20,000 paired resamples
of twelve training seeds. Wins count lower cost than Live.
Only the two specified comparisons on the seven bodies receive
a Holm-adjusted sign test. These intervals are unadjusted.

| Rule | Seven | Change [95% interval] | Wins | Holm p | Pass | Four | Change [95% interval] | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live | 0.024564 | — | — | — | — | 0.005921 | — | — |
| As trained | 0.034577 | +0.010012 [+0.008587, +0.011228] | 0/12 | 1.00000 | No | 0.006026 | +0.000105 [-0.000113, +0.000348] | 5/12 |
| Prior alone | 0.022216 | -0.002349 [-0.003422, -0.001272] | 11/12 | 0.00635 | Yes | 0.004290 | -0.001630 [-0.001871, -0.001361] | 12/12 |
| 8 · low | 0.034503 | +0.009939 [+0.008867, +0.010830] | 0/12 | — | — | 0.007341 | +0.001420 [+0.001198, +0.001693] | 0/12 |
| 8/16 · high | 0.032427 | +0.007862 [+0.006348, +0.009034] | 0/12 | — | — | 0.006533 | +0.000613 [+0.000376, +0.000850] | 1/12 |
| 8/16 · low | 0.030542 | +0.005977 [+0.004776, +0.007044] | 0/12 | — | — | 0.007406 | +0.001485 [+0.001258, +0.001720] | 0/12 |
| 8 · high · slope | 0.027462 | +0.002897 [+0.001868, +0.003924] | 1/12 | — | — | 0.004821 | -0.001100 [-0.001231, -0.000956] | 12/12 |
| 8 · low · slope | 0.027192 | +0.002627 [+0.002146, +0.003124] | 0/12 | — | — | 0.006294 | +0.000374 [+0.000288, +0.000453] | 0/12 |
| 8/16 · high · slope | 0.025672 | +0.001108 [+0.000469, +0.001724] | 2/12 | — | — | 0.004701 | -0.001220 [-0.001373, -0.001063] | 12/12 |

## Effects of changing one setting on these frozen files

Average the change in cost over all four settings of the other
two switches. Prior alone is outside this calculation.
Negative means fewer missed rewards on the seven main bodies.

| Change | Mean [95% interval] | Lower cost | Higher cost |
| --- | ---: | ---: | ---: |
| Reduce the penalty | -0.000834 [-0.001680, +0.000047] | 8 | 4 |
| Use both histories | -0.002632 [-0.003116, -0.002192] | 12 | 0 |
| Apply slope | -0.006790 [-0.007605, -0.005854] | 12 | 0 |

## Cost change by body

Each cell subtracts Live. The last column is the highest seven-body
change when leaving out one of the seven bodies. The four additional
mechanisms never enter that calculation.

| Rule | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover | Tray | Crane | Tanks | Wheel | Worst omission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| As trained | +0.010989 | +0.032233 | -0.000525 | +0.000697 | +0.023170 | +0.000017 | +0.003506 | -0.000034 | +0.000001 | +0.000841 | -0.000387 | +0.011769 |
| Prior alone | -0.003225 | +0.001395 | -0.000846 | -0.002758 | -0.004928 | -0.000500 | -0.005579 | -0.000022 | -0.000029 | -0.005876 | -0.000595 | -0.001810 |
| 8 · low | +0.015647 | +0.011851 | -0.000128 | +0.000469 | +0.031551 | -0.000002 | +0.010185 | +0.000032 | +0.000024 | +0.005838 | -0.000214 | +0.011617 |
| 8/16 · high | +0.011983 | +0.014625 | -0.000575 | +0.000941 | +0.023264 | -0.000076 | +0.004873 | -0.000019 | +0.000003 | +0.002459 | +0.000007 | +0.009268 |
| 8/16 · low | +0.012464 | -0.006545 | +0.000116 | +0.000678 | +0.026236 | -0.000002 | +0.008894 | +0.000016 | +0.000016 | +0.005915 | -0.000005 | +0.008064 |
| 8 · high · slope | -0.002138 | +0.030801 | -0.000493 | +0.000507 | -0.003822 | +0.000021 | -0.004593 | -0.000026 | -0.000010 | -0.003990 | -0.000372 | +0.004146 |
| 8 · low · slope | +0.000897 | +0.013698 | -0.000249 | +0.000177 | +0.002186 | +0.000003 | +0.001678 | -0.000000 | +0.000004 | +0.001686 | -0.000195 | +0.003107 |
| 8/16 · high · slope | -0.002251 | +0.019096 | -0.000466 | +0.000478 | -0.004153 | -0.000074 | -0.004875 | -0.000020 | -0.000012 | -0.004762 | -0.000084 | +0.002105 |

## Whole visits and response to feedback

Higher reward is better. Ring and Moving give the benefit of
correct feedback over the same goal scored with different feedback.
Prior alone must have exactly zero benefit in every paired trial.
Failures count ordinary planar crashes, cart falls and quad crashes
on 96 starts each. A single visit can fail more than once.

| Rule | Ordinary | 40 ms | Ring benefit | Moving benefit | Reversal | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live | +0.07740 | +0.00694 | +0.95635 | +0.13030 | +0.38281 | 1178 / 996 / 984 |
| As trained | -0.09271 | -0.18317 | +0.80082 | +0.15338 | +0.26965 | 1238 / 1115 / 1015 |
| Prior alone | +0.03728 | +0.02420 | +0.00000 | +0.00000 | -0.11578 | 1215 / 1122 / 909 |
| 8 · low | -0.08940 | -0.17928 | +0.91541 | +0.16856 | +0.37962 | 1248 / 1131 / 1012 |
| 8/16 · high | -0.05517 | -0.13061 | +0.97143 | +0.15655 | +0.38024 | 1248 / 1143 / 1021 |
| 8/16 · low | -0.03737 | -0.11948 | +1.08118 | +0.12389 | +0.48392 | 1229 / 1113 / 1016 |
| 8 · high · slope | +0.07919 | +0.01460 | +0.72621 | +0.11325 | +0.19645 | 1189 / 1044 / 971 |
| 8 · low · slope | +0.06778 | -0.00282 | +0.78922 | +0.15370 | +0.28241 | 1190 / 990 / 953 |
| 8/16 · high · slope | +0.08079 | +0.01469 | +0.87952 | +0.11235 | +0.29388 | 1165 / 1041 / 991 |

## Driving changes from Live

A protected loss needs ten of twelve fits worse and a negative
average. Any increase in ordinary crashes or falls is listed.
The visit check also requires positive mean reward gains at both
timings with ten wins each. This diagnostic selects no files.

| Rule | Ordinary [95% interval] (wins) | 40 ms [95% interval] (wins) | Protected losses | More failures | Visit pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| As trained | -0.17011 [-0.17788, -0.16163] (0) | -0.19011 [-0.20180, -0.17920] (0) | Polar arm, Arm, Planar drone, Cart, Tracker, Quad, Rover, Ring, Ring feedback benefit, After reversal, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Prior alone | -0.04012 [-0.05458, -0.02475] (2) | +0.01726 [+0.00686, +0.02831] (9) | Arm, Cart, Ring, Ring feedback benefit, After reversal, Moving goal, Moving feedback benefit, Motor reversal, last 10 s | Planar drone, Cart | No |
| 8 · low | -0.16680 [-0.17390, -0.16091] (0) | -0.18622 [-0.19662, -0.17681] (0) | Polar arm, Planar drone, Cart, Tracker, Rover, Crane, Ring, Ring feedback benefit, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| 8/16 · high | -0.13256 [-0.13920, -0.12632] (0) | -0.13756 [-0.14816, -0.12827] (0) | Polar arm, Planar drone, Cart, Tracker, Rover, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| 8/16 · low | -0.11477 [-0.12025, -0.10946] (0) | -0.12643 [-0.13741, -0.11569] (0) | Polar arm, Planar drone, Cart, Tracker, Quad, Rover, Tray, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| 8 · high · slope | +0.00179 [-0.00699, +0.01019] (6) | +0.00766 [-0.00279, +0.01819] (6) | Arm, Cart, Ring, Ring feedback benefit, After reversal | Planar drone, Cart | No |
| 8 · low · slope | -0.00961 [-0.01939, +0.00089] (4) | -0.00976 [-0.01887, +0.00086] (2) | Polar arm, Arm, Ring, Ring feedback benefit, After reversal | Planar drone | No |
| 8/16 · high · slope | +0.00340 [-0.00498, +0.01090] (8) | +0.00774 [-0.00394, +0.01876] (8) | Ring, Ring feedback benefit, After reversal | Cart, Quad | No |

[Frozen comparison design](deployment-protocol.md) · [Bodies and goals](deployment-transfer.md)
· [All measured choices and visits](data/deployment.json) · [Function swaps](swaps.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

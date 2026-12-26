# Can the controller learn from the position after a fall?

[Training plan](recovery-design.md) · [Flight measurements](flight-design.md) · [Physical practice](coverage.md)

Both reference schedules use the [matched GPU runs](device-design.md). Each pair differs only in the gradient through the post-impact observation.

**0 of two registered comparisons passed.** The change lets a later action teach the network through the sensor readings available before relaunch. Both versions use the same simulator and neural calculation when they act. This test checks whether the derivative helps after 1,024 training updates.

The first two comparisons average 20 seconds of planar reward across 96 visits per delay. The intervals resample paired training blocks and the sign tests adjust across both comparisons. Each Lag run includes ordinary practice and each Focus run uses all its experience on the new mechanics.

| Training change | Reward difference [95% interval] | Improved runs | Adjusted p | Passed |
| --- | ---: | ---: | ---: | ---: |
| Attached − Lag | -0.00182 [-0.03611, 0.03189] | 7/12 | 0.774414 | No |
| Attached Focus − Focus | -0.00190 [-0.08028, 0.07255] | 6/12 | 0.774414 | No |

## Other effects of the same training change

| Comparison | Immediate flight | Delayed flight | Ten other bodies | Reversal |
| --- | ---: | ---: | ---: | ---: |
| Attached − Lag | -0.0155 [-0.0808, 0.0494] | 0.0118 [-0.0350, 0.0524] | 0.0146 [-0.0126, 0.0438] | -0.0268 [-0.1083, 0.0585] |
| Attached Focus − Focus | -0.0263 [-0.1624, 0.1080] | 0.0225 [-0.0446, 0.0902] | -0.0028 [-0.0345, 0.0282] | -0.0169 [-0.0698, 0.0360] |

| Controller | Seven main bodies | Immediate flight | Delayed flight | Ten other bodies | Quad | Hidden reversal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0377 | -0.8599 | -0.8612 | -0.0378 | -0.5111 | 0.5023 |
| Long Changing | 0.2598 | -0.8166 | -0.8317 | 0.2827 | -0.4659 | 0.6278 |
| Lag | 0.1921 | -0.5358 | -0.7248 | 0.1780 | -0.3874 | 0.3257 |
| Focus | -0.0194 | -0.1273 | -0.4781 | -0.0399 | -0.3808 | -0.2511 |
| Attached | 0.1860 | -0.5512 | -0.7130 | 0.1926 | -0.3887 | 0.2989 |
| Attached Focus | -0.0312 | -0.1536 | -0.4556 | -0.0427 | -0.4032 | -0.2681 |

## Did the earlier skills survive?

For each recipe we checked all ten other bodies against the same recipe with the derivative stopped. A lower endpoint of −0.05 or less misses the margin. The descriptive intervals do not adjust for multiple comparisons.

| Body | Attached − Lag | Attached Focus − Focus |
| --- | ---: | ---: |
| Polar | 0.0620 [-0.0688, 0.1885] | -0.0858 [-0.1836, 0.0146] |
| Arm | -0.0071 [-0.0581, 0.0510] | 0.0351 [-0.0129, 0.0815] |
| Cartpole | -0.0145 [-0.0640, 0.0277] | -0.0121 [-0.0744, 0.0493] |
| Tracker | 0.0022 [-0.0285, 0.0394] | -0.0087 [-0.0459, 0.0239] |
| Quad | -0.0013 [-0.0183, 0.0145] | -0.0225 [-0.0438, -0.0013] |
| Rover | -0.0820 [-0.1762, 0.0043] | 0.0135 [-0.0745, 0.0974] |
| Tray | 0.1418 [-0.0315, 0.3312] | -0.0167 [-0.1504, 0.0963] |
| Crane | 0.0489 [-0.0461, 0.1377] | 0.0604 [-0.0617, 0.1983] |
| Tanks | 0.0023 [-0.0294, 0.0336] | 0.0571 [-0.0383, 0.1569] |
| Wheel | -0.0064 [-0.0538, 0.0444] | -0.0482 [-0.1171, 0.0334] |

## What happened during flight?

Time to first crash includes clear visits capped at the end of the window. Rates use active minutes. Distance to the target is conditional on successful time airborne. Hover aims at the launch point with access to the true state. The expert also knows the goal. The 60-second visits include their first 20 seconds.

### 20 seconds with 0 ms motor delay

| Controller | Reward | Clear | Crashes | First crash, s | Crashes/min | Active s | Target miss, m | Scored s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | -0.8166 | 0/96 | 1022 | 0.73 | 66.21 | 926.16 | 1.028 | 905.72 |
| Lag | -0.5358 | 4/96 | 364 | 3.24 | 13.96 | 1564.10 | 0.965 | 1556.82 |
| Focus | -0.1273 | 21/96 | 211 | 8.81 | 7.37 | 1716.72 | 0.633 | 1712.50 |
| Attached | -0.5512 | 2/96 | 359 | 3.13 | 13.74 | 1568.08 | 0.984 | 1560.90 |
| Attached Focus | -0.1536 | 25/96 | 191 | 9.58 | 6.61 | 1732.46 | 0.662 | 1728.64 |
| Zero command | -0.8209 | 0/96 | 864 | 1.30 | 46.15 | 1123.20 | 1.108 | 1105.92 |
| Privileged expert | 0.7717 | 96/96 | 0 | 20.00 | 0.00 | 1920.00 | 0.118 | 1920.00 |
| Hover at launch | -0.6076 | 96/96 | 0 | 20.00 | 0.00 | 1920.00 | 0.943 | 1920.00 |

### 20 seconds with 40 ms motor delay

| Controller | Reward | Clear | Crashes | First crash, s | Crashes/min | Active s | Target miss, m | Scored s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | -0.8317 | 0/96 | 1083 | 0.66 | 75.43 | 861.44 | 1.009 | 839.78 |
| Lag | -0.7248 | 0/96 | 609 | 1.41 | 27.62 | 1323.04 | 1.107 | 1310.86 |
| Focus | -0.4781 | 0/96 | 456 | 2.98 | 18.57 | 1473.38 | 0.849 | 1464.26 |
| Attached | -0.7130 | 0/96 | 568 | 1.37 | 25.05 | 1360.56 | 1.084 | 1349.20 |
| Attached Focus | -0.4556 | 3/96 | 428 | 3.84 | 17.08 | 1503.82 | 0.822 | 1495.26 |
| Zero command | -0.8209 | 0/96 | 864 | 1.30 | 46.15 | 1123.20 | 1.108 | 1105.92 |
| Privileged expert | 0.7733 | 96/96 | 0 | 20.00 | 0.00 | 1920.00 | 0.118 | 1920.00 |
| Hover at launch | -0.6076 | 96/96 | 0 | 20.00 | 0.00 | 1920.00 | 0.943 | 1920.00 |

### 60 seconds with 0 ms motor delay

| Controller | Reward | Clear | Crashes | First crash, s | Crashes/min | Active s | Target miss, m | Scored s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | -0.8311 | 0/96 | 3044 | 0.73 | 66.70 | 2738.42 | 1.056 | 2677.54 |
| Lag | -0.5118 | 0/96 | 987 | 3.46 | 12.39 | 4781.04 | 0.961 | 4761.30 |
| Focus | -0.1022 | 3/96 | 697 | 13.07 | 8.24 | 5072.72 | 0.612 | 5058.78 |
| Attached | -0.5277 | 0/96 | 989 | 3.26 | 12.41 | 4779.88 | 0.970 | 4760.10 |
| Attached Focus | -0.1658 | 2/96 | 625 | 13.93 | 7.30 | 5140.50 | 0.681 | 5128.00 |
| Zero command | -0.8316 | 0/96 | 2496 | 1.30 | 45.88 | 3264.00 | 1.117 | 3214.08 |
| Privileged expert | 0.7851 | 96/96 | 0 | 60.00 | 0.00 | 5760.00 | 0.115 | 5760.00 |
| Hover at launch | -0.6170 | 96/96 | 0 | 60.00 | 0.00 | 5760.00 | 0.947 | 5760.00 |

### 60 seconds with 40 ms motor delay

| Controller | Reward | Clear | Crashes | First crash, s | Crashes/min | Active s | Target miss, m | Scored s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | -0.8443 | 0/96 | 3256 | 0.66 | 77.02 | 2536.38 | 1.036 | 2471.26 |
| Lag | -0.7076 | 0/96 | 1757 | 1.41 | 26.24 | 4017.34 | 1.073 | 3982.20 |
| Focus | -0.4482 | 0/96 | 1289 | 2.98 | 17.26 | 4480.94 | 0.827 | 4455.16 |
| Attached | -0.7118 | 0/96 | 1719 | 1.37 | 25.43 | 4056.40 | 1.085 | 4022.02 |
| Attached Focus | -0.4026 | 0/96 | 1183 | 4.40 | 15.48 | 4585.86 | 0.804 | 4562.20 |
| Zero command | -0.8316 | 0/96 | 2496 | 1.30 | 45.88 | 3264.00 | 1.117 | 3214.08 |
| Privileged expert | 0.7860 | 96/96 | 0 | 60.00 | 0.00 | 5760.00 | 0.115 | 5760.00 |
| Hover at launch | -0.6170 | 96/96 | 0 | 60.00 | 0.00 | 5760.00 | 0.947 | 5760.00 |

These controllers used fresh starts on familiar bodies. The independently sealed test used a separate list of weights.

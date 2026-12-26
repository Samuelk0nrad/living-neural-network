# Two independently designed bodies

[Registered criteria](blind-design.md) · [Frozen panel](blind/panel.json) · [Overview](README.md)

**Lag did not pass all four comparisons.** The two tasks were hidden when the panel was frozen. Only the original CPU Lag file from each fit has a preselected transfer claim here. Other policies provide context for future experiments. The six [GPU refinements](device-design.md) are exploratory.

## Did the selected model beat both its parent and zero input?

The endpoint is mean reward over both delays including downtime. Positive changes favor Lag. The 12 blocks each combine a different training seed and eight new starts. Intervals use 20,000 paired block resamples. The one-sided sign test excludes ties and is adjusted across four tests.

| Body | Reference | Change | 95% interval | Wins / losses | Adjusted p | Rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | Long Changing | +0.10094 | [+0.06968, +0.13612] | 12 / 0 | 0.000977 | Pass |
| 0 | Zero | +0.10884 | [+0.07521, +0.14561] | 12 / 0 | 0.000977 | Pass |
| 1 | Long Changing | +0.07235 | [-0.00655, +0.14913] | 8 / 4 | 0.193848 | Fail |
| 1 | Zero | +0.25388 | [+0.20606, +0.30415] | 12 / 0 | 0.000977 | Pass |

## Body 0

Each row covers 96 starts. Delay is in milliseconds. Late reward covers the last ten seconds. Clear counts visits without a recorded event. Active seconds exclude recovery. Rates and active reward use pooled active time. Power is the mean square of issued commands.

| Controller | Delay | Reward | Late | Events | Clear | Active seconds | Events/min | Active reward | Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero | 0 | -0.5677 | -0.5563 | 711 | 0 | 1359.54 | 31.38 | -0.3895 | 0.0000 |
| Zero | 40 | -0.5677 | -0.5563 | 711 | 0 | 1359.54 | 31.38 | -0.3895 | 0.0000 |
| Random | 0 | -0.5918 | -0.5783 | 811 | 0 | 1284.80 | 37.87 | -0.3900 | 0.3343 |
| Random | 40 | -0.5929 | -0.5806 | 806 | 0 | 1288.68 | 37.53 | -0.3934 | 0.3343 |
| Privileged expert | 0 | +0.6972 | +0.7092 | 0 | 96 | 1920.00 | 0.00 | +0.6972 | 0.0115 |
| Privileged expert | 40 | +0.6774 | +0.6895 | 0 | 96 | 1920.00 | 0.00 | +0.6774 | 0.0155 |
| Safety only | 0 | -0.2894 | -0.2590 | 0 | 96 | 1920.00 | 0.00 | -0.2894 | 0.0063 |
| Safety only | 40 | -0.2895 | -0.2590 | 0 | 96 | 1920.00 | 0.00 | -0.2895 | 0.0063 |
| Rank | 0 | -0.6155 | -0.6101 | 863 | 0 | 1244.88 | 41.59 | -0.4069 | 0.4235 |
| Rank | 40 | -0.6215 | -0.6162 | 929 | 0 | 1195.22 | 46.64 | -0.3920 | 0.4306 |
| Fit 460 | 0 | -0.6145 | -0.6126 | 861 | 0 | 1245.68 | 41.47 | -0.4058 | 0.4099 |
| Fit 460 | 40 | -0.6230 | -0.6154 | 917 | 0 | 1200.26 | 45.84 | -0.3969 | 0.4234 |
| Long Changing | 0 | -0.5394 | -0.5314 | 755 | 0 | 1325.40 | 34.18 | -0.3328 | 0.6598 |
| Long Changing | 40 | -0.5802 | -0.5714 | 841 | 0 | 1263.10 | 39.95 | -0.3619 | 0.6828 |
| Familiar | 0 | -0.5597 | -0.5563 | 791 | 0 | 1305.00 | 36.37 | -0.3523 | 0.6796 |
| Familiar | 40 | -0.5780 | -0.5759 | 841 | 0 | 1258.40 | 40.10 | -0.3561 | 0.6972 |
| Fresh | 0 | -0.5178 | -0.5160 | 663 | 0 | 1403.04 | 28.35 | -0.3401 | 0.6168 |
| Fresh | 40 | -0.5497 | -0.5516 | 749 | 0 | 1333.96 | 33.69 | -0.3519 | 0.6711 |
| Continuous | 0 | -0.4634 | -0.4383 | 511 | 0 | 1521.28 | 20.15 | -0.3228 | 0.5575 |
| Continuous | 40 | -0.5195 | -0.5033 | 631 | 0 | 1425.12 | 26.57 | -0.3527 | 0.6610 |
| Clear | 0 | -0.5216 | -0.5252 | 652 | 0 | 1410.72 | 27.73 | -0.3489 | 0.6210 |
| Clear | 40 | -0.5397 | -0.5475 | 727 | 0 | 1349.36 | 32.33 | -0.3450 | 0.6712 |
| Lag | 0 | -0.4628 | -0.4452 | 523 | 0 | 1511.92 | 20.76 | -0.3178 | 0.5456 |
| Lag | 40 | -0.4550 | -0.4313 | 561 | 0 | 1480.70 | 22.73 | -0.2933 | 0.5928 |
| Focus | 0 | -0.4200 | -0.3852 | 444 | 0 | 1568.96 | 16.98 | -0.2903 | 0.5016 |
| Focus | 40 | -0.4634 | -0.4429 | 547 | 0 | 1493.76 | 21.97 | -0.3103 | 0.5856 |
| Twin | 0 | -0.5306 | -0.5298 | 784 | 0 | 1309.12 | 35.93 | -0.3116 | 0.7175 |
| Twin | 40 | -0.5742 | -0.5761 | 858 | 0 | 1246.82 | 41.29 | -0.3443 | 0.7501 |
| Swing | 0 | -0.5365 | -0.5222 | 821 | 0 | 1281.36 | 38.44 | -0.3054 | 0.7190 |
| Swing | 40 | -0.5645 | -0.5530 | 882 | 0 | 1227.60 | 43.11 | -0.3189 | 0.7419 |
| Gentle | 0 | -0.4724 | -0.4473 | 550 | 0 | 1489.56 | 22.15 | -0.3199 | 0.5507 |
| Gentle | 40 | -0.5047 | -0.4654 | 624 | 0 | 1431.04 | 26.16 | -0.3354 | 0.6072 |
| Extended | 0 | -0.3917 | -0.3531 | 447 | 0 | 1569.38 | 17.09 | -0.2558 | 0.4933 |
| Extended | 40 | -0.3994 | -0.3476 | 470 | 0 | 1548.72 | 18.21 | -0.2555 | 0.5210 |
| Preserve | 0 | -0.4164 | -0.3698 | 452 | 0 | 1564.92 | 17.33 | -0.2839 | 0.4431 |
| Preserve | 40 | -0.4124 | -0.3688 | 484 | 0 | 1542.36 | 18.83 | -0.2685 | 0.4824 |
| Varied | 0 | -0.4068 | -0.3465 | 526 | 0 | 1506.36 | 20.95 | -0.2440 | 0.5199 |
| Varied | 40 | -0.4704 | -0.4242 | 633 | 0 | 1423.10 | 26.69 | -0.2854 | 0.5842 |

## Body 1

Each row covers 96 starts. Delay is in milliseconds. Late reward covers the last ten seconds. Clear counts visits without a recorded event. Active seconds exclude recovery. Rates and active reward use pooled active time. Power is the mean square of issued commands.

| Controller | Delay | Reward | Late | Events | Clear | Active seconds | Events/min | Active reward | Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero | 0 | -0.7171 | -0.8565 | 0 | 96 | 1920.00 | 0.00 | -0.7171 | 0.0000 |
| Zero | 40 | -0.7171 | -0.8565 | 0 | 96 | 1920.00 | 0.00 | -0.7171 | 0.0000 |
| Random | 0 | -0.7115 | -0.8547 | 0 | 96 | 1920.00 | 0.00 | -0.7115 | 0.3328 |
| Random | 40 | -0.7115 | -0.8547 | 0 | 96 | 1920.00 | 0.00 | -0.7115 | 0.3328 |
| Privileged expert | 0 | +0.6885 | +0.6795 | 0 | 96 | 1920.00 | 0.00 | +0.6885 | 0.2126 |
| Privileged expert | 40 | +0.6739 | +0.6654 | 0 | 96 | 1920.00 | 0.00 | +0.6739 | 0.2301 |
| Safety only | 0 | -0.1853 | -0.1697 | 0 | 96 | 1920.00 | 0.00 | -0.1853 | 0.0223 |
| Safety only | 40 | -0.1847 | -0.1683 | 0 | 96 | 1920.00 | 0.00 | -0.1847 | 0.0234 |
| Rank | 0 | -0.6204 | -0.8018 | 0 | 96 | 1920.00 | 0.00 | -0.6204 | 0.4185 |
| Rank | 40 | -0.6520 | -0.7895 | 0 | 96 | 1920.00 | 0.00 | -0.6520 | 0.4076 |
| Fit 460 | 0 | -0.6422 | -0.7908 | 0 | 96 | 1920.00 | 0.00 | -0.6422 | 0.4175 |
| Fit 460 | 40 | -0.6416 | -0.8150 | 0 | 96 | 1920.00 | 0.00 | -0.6416 | 0.4117 |
| Long Changing | 0 | -0.5589 | -0.7410 | 0 | 96 | 1920.00 | 0.00 | -0.5589 | 0.7134 |
| Long Changing | 40 | -0.5121 | -0.6929 | 0 | 96 | 1920.00 | 0.00 | -0.5121 | 0.6914 |
| Familiar | 0 | -0.5125 | -0.6861 | 0 | 96 | 1920.00 | 0.00 | -0.5125 | 0.7106 |
| Familiar | 40 | -0.5268 | -0.7296 | 0 | 96 | 1920.00 | 0.00 | -0.5268 | 0.7032 |
| Fresh | 0 | -0.5816 | -0.7367 | 0 | 96 | 1920.00 | 0.00 | -0.5816 | 0.6975 |
| Fresh | 40 | -0.5465 | -0.7071 | 0 | 96 | 1920.00 | 0.00 | -0.5465 | 0.6768 |
| Continuous | 0 | -0.5483 | -0.6576 | 0 | 96 | 1920.00 | 0.00 | -0.5483 | 0.6696 |
| Continuous | 40 | -0.4767 | -0.6097 | 0 | 96 | 1920.00 | 0.00 | -0.4767 | 0.6488 |
| Clear | 0 | -0.5780 | -0.7122 | 0 | 96 | 1920.00 | 0.00 | -0.5780 | 0.6840 |
| Clear | 40 | -0.5268 | -0.6933 | 0 | 96 | 1920.00 | 0.00 | -0.5268 | 0.6764 |
| Lag | 0 | -0.4999 | -0.6141 | 0 | 96 | 1920.00 | 0.00 | -0.4999 | 0.6800 |
| Lag | 40 | -0.4265 | -0.5378 | 0 | 96 | 1920.00 | 0.00 | -0.4265 | 0.6315 |
| Focus | 0 | -0.4980 | -0.6099 | 0 | 96 | 1920.00 | 0.00 | -0.4980 | 0.6412 |
| Focus | 40 | -0.4558 | -0.5722 | 0 | 96 | 1920.00 | 0.00 | -0.4558 | 0.6398 |
| Twin | 0 | -0.3811 | -0.5224 | 0 | 96 | 1920.00 | 0.00 | -0.3811 | 0.7226 |
| Twin | 40 | -0.3763 | -0.5220 | 0 | 96 | 1920.00 | 0.00 | -0.3763 | 0.7303 |
| Swing | 0 | -0.3682 | -0.5011 | 0 | 96 | 1920.00 | 0.00 | -0.3682 | 0.7192 |
| Swing | 40 | -0.4346 | -0.5611 | 0 | 96 | 1920.00 | 0.00 | -0.4346 | 0.7516 |
| Gentle | 0 | -0.5049 | -0.6162 | 0 | 96 | 1920.00 | 0.00 | -0.5049 | 0.6768 |
| Gentle | 40 | -0.4429 | -0.5512 | 0 | 96 | 1920.00 | 0.00 | -0.4429 | 0.6307 |
| Extended | 0 | -0.4532 | -0.5956 | 0 | 96 | 1920.00 | 0.00 | -0.4532 | 0.6576 |
| Extended | 40 | -0.3845 | -0.4979 | 0 | 96 | 1920.00 | 0.00 | -0.3845 | 0.6266 |
| Preserve | 0 | -0.4380 | -0.5689 | 0 | 96 | 1920.00 | 0.00 | -0.4380 | 0.6294 |
| Preserve | 40 | -0.4151 | -0.5271 | 0 | 96 | 1920.00 | 0.00 | -0.4151 | 0.5720 |
| Varied | 0 | -0.3385 | -0.4537 | 0 | 96 | 1920.00 | 0.00 | -0.3385 | 0.6331 |
| Varied | 40 | -0.3625 | -0.5067 | 0 | 96 | 1920.00 | 0.00 | -0.3625 | 0.6312 |

## What was frozen?

Panel SHA-256 `20bc311a9061406be1c7490b3a7564e0cdf0a9fdf2fce1766bb6b8d4eef2e1a2`. Source SHA-256 `dbfbea4b86778b87899df76f52839c8ca67ad9ba596667be77e17737a0004ca4`.

Each result links to the panel, source, starts, initial reading digests and complete issued command digests. The two scripted references have privileged information and receive the same motor delay. No script supplies policy inputs. Rank and Fit 460 hold each chosen vector for 80 ms. The other controllers can act every 40 ms.

The task designer knew the study questions. Two such bodies do not establish broad transfer. These tests are now public. Future policy changes need a new hidden evaluation.

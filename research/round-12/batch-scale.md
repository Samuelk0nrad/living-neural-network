# How many experiences should one update combine?

[Sampling plan and prior studies](device-design.md) · [Physical practice](coverage-design.md) · [Transfer](refinement-design.md)

## Three completed training budgets

The 16,384-update file changed mean flight reward by 0.7814 relative to Extended. It cleared the descriptive +0.10 threshold set before this longer run. This comparison uses one parent and 24 familiar starts.

| Full cosine | Updates | Flight 0 / 40 ms | Clear of 24 | Crashes | Other ten | Rover | Inverted | Steady | Goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gentle | 1024 | -0.5823 / -0.7519 | 0 / 0 | 106 / 149 | 0.1888 | 0.1668 | 0.6476 | 0.8919 | 0.3843 |
| Extended | 4096 | -0.3307 / -0.4986 | 4 / 1 | 84 / 103 | 0.1532 | -0.1518 | 0.2755 | 0.7463 | 0.3181 |
| 16,384 updates | 16384 | 0.4440 / 0.2895 | 9 / 5 | 28 / 36 | 0.3499 | 0.1453 | 0.3775 | 0.9272 | 0.4618 |

All three runs start at the same rate and end at the bottom of their own schedule. The interval below resamples the 24 start indices 20,000 times, with both delays kept together. It cannot measure variation across training runs.

| Comparison | Mean flight change | Low 2.5% | High 97.5% | Other ten | Goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extended − Gentle | 0.2524 | 0.1677 | 0.3470 | -0.0356 | -0.0663 |
| 16,384 updates − Extended | 0.7814 | 0.6730 | 0.8852 | 0.1967 | 0.1438 |
| 16,384 updates − Gentle | 1.0338 | 0.8933 | 1.1619 | 0.1611 | 0.0775 |
| Step 4,096 of 16,384 − Extended | 0.0946 | -0.0073 | 0.1997 | 0.0231 | 0.0114 |

## Five points on one longer run

The intermediate files still have a higher learning rate. The last row of the previous table isolates the schedule difference at 4,096 updates. We kept every listed point regardless of score.

| Within the long run | Mean flight change | Low 2.5% | High 97.5% | Other ten | Goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 8,192 of 16,384 − Step 4,096 of 16,384 | 0.4870 | 0.3523 | 0.6165 | 0.0679 | -0.3254 |
| 16,384 updates − Step 8,192 of 16,384 | 0.1997 | 0.0262 | 0.3863 | 0.1057 | 0.4577 |

| Checkpoint | Flight 0 / 40 ms | Clear of 24 | Crashes | Other ten | Rover | Inverted | Steady | Goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 1,024 of 16,384 | -0.6707 / -0.7448 | 0 / 0 | 149 / 162 | 0.1441 | -0.1580 | 0.3630 | 0.7597 | 0.4093 |
| Step 2,048 of 16,384 | -0.4953 / -0.6252 | 1 / 0 | 115 / 135 | 0.0856 | -0.1603 | -0.1258 | 0.3979 | 0.1771 |
| Step 4,096 of 16,384 | -0.2310 / -0.4090 | 2 / 2 | 86 / 117 | 0.1763 | -0.0715 | 0.2515 | 0.8425 | 0.3295 |
| Step 8,192 of 16,384 | 0.1835 / 0.1505 | 9 / 4 | 54 / 48 | 0.2442 | -0.0598 | 0.2024 | 0.9190 | 0.0041 |
| 16,384 updates | 0.4440 / 0.2895 | 9 / 5 | 28 / 36 | 0.3499 | 0.1453 | 0.3775 | 0.9272 | 0.4618 |

## Batch size and clipping

This exploratory check uses one parent, fit 1240, with 24 development starts. All training arms use a GPU and the same 101,640 parameters. Positive reward changes favor the first row in a comparison. The first four comparisons match total simulated ticks. The others hold optimizer steps fixed. The sealed test has its own fixed list of controllers.

| Paired change | Flight 0 ms | Flight 40 ms | Other ten | Tracker after switch | New goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 rows, equal ticks − Lag | -0.1462 | -0.0643 | 0.0915 | 0.2983 | 0.0987 |
| 1,024 rows, equal ticks and scaled rate − Lag | -0.0407 | 0.0041 | 0.0526 | 0.1318 | -0.0453 |
| 320 rows, lower rate − Extended | -0.1549 | -0.0979 | 0.0783 | 0.1618 | 0.2244 |
| 320 rows, scaled rate − Extended | -0.0444 | -0.0015 | 0.0753 | 0.1197 | -0.0385 |
| 1,024 rows, equal ticks and scaled rate − 1,024 rows, equal ticks | 0.1055 | 0.0684 | -0.0389 | -0.1665 | -0.1440 |
| 320 rows, scaled rate − 320 rows, lower rate | 0.1105 | 0.0964 | -0.0030 | -0.0420 | -0.2629 |
| 320 rows, lower rate − Gentle | 0.0966 | 0.1554 | 0.0427 | -0.2103 | 0.1582 |
| 1,024 rows, lower rate − Gentle | 0.2424 | 0.2585 | 0.0936 | -0.1700 | 0.0667 |
| 1,024 rows − 1,024 rows, lower rate | 0.4323 | 0.1770 | 0.0022 | -0.1464 | -0.0180 |
| 1,024 rows − Lag | 0.7025 | 0.4493 | 0.1100 | -0.1433 | 0.0315 |
| 1,024 rows, high rate − 1,024 rows | 0.0146 | 0.4992 | 0.0044 | -0.0849 | -0.3176 |
| 1,024 rows, scaled clip − 1,024 rows | -0.3106 | -0.0880 | 0.0172 | 0.1336 | 0.0302 |
| 80 rows, loose bound − Lag | -0.1732 | -0.0131 | -0.0334 | 0.2074 | -0.0503 |
| 1,024 rows, loose bound − 1,024 rows | -0.3208 | -0.1349 | -0.0745 | -0.0656 | -0.2008 |
| 320 rows, scaled clip − Lag | 0.2317 | 0.2306 | 0.0897 | 0.0137 | 0.0043 |

The scaled rates multiply the reference rate by the square root of the batch-size ratio. The 320-row scaled-clip comparison also changes the norm threshold. The 1,024-row high-rate arm is a stress test. The additional ticks are different simulated events. Group size also changes the optimizer trajectory.

## Actual visits

Flight columns give 0 / 40 ms. A clear visit lasts all 20 seconds without a crash. Every column uses 24 starts. The ten other bodies include the rover. Tracker reward covers the first two seconds after a motor inversion or the same time with stable motors. Goal reward uses ten seconds of truthful feedback after a hidden goal changes.

| Practice | Flight | Clear of 24 | Crashes | Other ten | Rover | Inverted | Steady | Goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | -0.8541 / -0.8554 | 0 / 0 | 259 / 270 | 0.3102 | 0.5948 | 0.7615 | 0.9092 | 0.6621 |
| Lag | -0.6101 / -0.7657 | 1 / 0 | 97 / 138 | 0.1746 | 0.1140 | 0.4745 | 0.7861 | 0.4016 |
| Gentle | -0.5823 / -0.7519 | 0 / 0 | 106 / 149 | 0.1888 | 0.1668 | 0.6476 | 0.8919 | 0.3843 |
| Extended | -0.3307 / -0.4986 | 4 / 1 | 84 / 103 | 0.1532 | -0.1518 | 0.2755 | 0.7463 | 0.3181 |
| 1,024 rows, equal ticks | -0.7563 / -0.8299 | 0 / 0 | 174 / 197 | 0.2661 | 0.4593 | 0.7727 | 0.8884 | 0.5002 |
| 1,024 rows, equal ticks and scaled rate | -0.6509 / -0.7616 | 1 / 0 | 118 / 167 | 0.2272 | 0.4027 | 0.6063 | 0.9031 | 0.3562 |
| 1,024 rows | 0.0924 / -0.3164 | 5 / 4 | 50 / 106 | 0.2846 | 0.0785 | 0.3312 | 0.9193 | 0.4330 |
| 1,024 rows, high rate | 0.1070 / 0.1828 | 4 / 5 | 58 / 39 | 0.2890 | -0.0340 | 0.2463 | 0.9185 | 0.1154 |
| 80 rows, loose bound | -0.7834 / -0.7788 | 0 / 0 | 161 / 183 | 0.1412 | 0.2161 | 0.6818 | 0.8526 | 0.3512 |
| 1,024 rows, loose bound | -0.2284 / -0.4513 | 7 / 2 | 57 / 102 | 0.2101 | -0.1768 | 0.2656 | 0.9211 | 0.2323 |
| 1,024 rows, scaled clip | -0.2182 / -0.4044 | 6 / 1 | 84 / 110 | 0.3018 | 0.0019 | 0.4648 | 0.9240 | 0.4632 |
| 320 rows, scaled clip | -0.3784 / -0.5351 | 3 / 0 | 93 / 123 | 0.2643 | -0.0223 | 0.4882 | 0.9190 | 0.4058 |
| 320 rows, lower rate | -0.4857 / -0.5965 | 1 / 1 | 104 / 112 | 0.2315 | 0.0725 | 0.4373 | 0.9164 | 0.5425 |
| 320 rows, scaled rate | -0.3752 / -0.5001 | 4 / 2 | 100 / 113 | 0.2285 | -0.1382 | 0.3953 | 0.8654 | 0.2796 |
| 1,024 rows, lower rate | -0.3399 / -0.4934 | 3 / 0 | 111 / 116 | 0.2824 | 0.0971 | 0.4776 | 0.9030 | 0.4511 |
| Step 1,024 of 16,384 | -0.6707 / -0.7448 | 0 / 0 | 149 / 162 | 0.1441 | -0.1580 | 0.3630 | 0.7597 | 0.4093 |
| Step 2,048 of 16,384 | -0.4953 / -0.6252 | 1 / 0 | 115 / 135 | 0.0856 | -0.1603 | -0.1258 | 0.3979 | 0.1771 |
| Step 4,096 of 16,384 | -0.2310 / -0.4090 | 2 / 2 | 86 / 117 | 0.1763 | -0.0715 | 0.2515 | 0.8425 | 0.3295 |
| Step 8,192 of 16,384 | 0.1835 / 0.1505 | 9 / 4 | 54 / 48 | 0.2442 | -0.0598 | 0.2024 | 0.9190 | 0.0041 |
| 16,384 updates | 0.4440 / 0.2895 | 9 / 5 | 28 / 36 | 0.3499 | 0.1453 | 0.3775 | 0.9272 | 0.4618 |

## How much did the extra starts change the answer?

The original eight starts are the first third of the 24. Both sets use identical controllers and the same scoring windows.

| Practice | Inverted 8 | Inverted 24 | Steady 8 | Steady 24 | Goal 8 | Goal 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0.8001 | 0.7615 | 0.9610 | 0.9092 | 0.6739 | 0.6621 |
| Lag | 0.4218 | 0.4745 | 0.6834 | 0.7861 | 0.4562 | 0.4016 |
| Gentle | 0.6707 | 0.6476 | 0.9288 | 0.8919 | 0.4449 | 0.3843 |
| Extended | 0.3974 | 0.2755 | 0.9575 | 0.7463 | 0.4452 | 0.3181 |
| 1,024 rows, equal ticks | 0.8192 | 0.7727 | 0.9234 | 0.8884 | 0.5470 | 0.5002 |
| 1,024 rows, equal ticks and scaled rate | 0.5561 | 0.6063 | 0.9490 | 0.9031 | 0.4428 | 0.3562 |
| 1,024 rows | 0.4099 | 0.3312 | 0.9657 | 0.9193 | 0.4468 | 0.4330 |
| 1,024 rows, high rate | 0.1877 | 0.2463 | 0.9577 | 0.9185 | 0.1280 | 0.1154 |
| 80 rows, loose bound | 0.6719 | 0.6818 | 0.8768 | 0.8526 | 0.4405 | 0.3512 |
| 1,024 rows, loose bound | 0.3635 | 0.2656 | 0.9619 | 0.9211 | 0.3830 | 0.2323 |
| 1,024 rows, scaled clip | 0.4898 | 0.4648 | 0.9661 | 0.9240 | 0.4517 | 0.4632 |
| 320 rows, scaled clip | 0.4856 | 0.4882 | 0.9521 | 0.9190 | 0.5283 | 0.4058 |
| 320 rows, lower rate | 0.3524 | 0.4373 | 0.9585 | 0.9164 | 0.6161 | 0.5425 |
| 320 rows, scaled rate | 0.3110 | 0.3953 | 0.9496 | 0.8654 | 0.3386 | 0.2796 |
| 1,024 rows, lower rate | 0.6252 | 0.4776 | 0.9658 | 0.9030 | 0.5960 | 0.4511 |
| Step 1,024 of 16,384 | 0.4667 | 0.3630 | 0.7633 | 0.7597 | 0.4760 | 0.4093 |
| Step 2,048 of 16,384 | -0.1411 | -0.1258 | 0.6579 | 0.3979 | 0.2546 | 0.1771 |
| Step 4,096 of 16,384 | 0.4276 | 0.2515 | 0.8793 | 0.8425 | 0.4075 | 0.3295 |
| Step 8,192 of 16,384 | 0.0229 | 0.2024 | 0.9474 | 0.9190 | 0.0901 | 0.0041 |
| 16,384 updates | 0.3387 | 0.3775 | 0.9592 | 0.9272 | 0.5571 | 0.4618 |

## Every other body

| Practice | Polar | Arm | Tray | Cartpole | Tracker | Quad | Rover | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0.8532 | 0.3286 | 0.6715 | 0.5932 | 0.8795 | -0.4444 | 0.5948 | -0.5941 | 0.8195 | -0.5995 |
| Lag | 0.7077 | 0.2381 | 0.1225 | 0.5816 | 0.7428 | -0.3791 | 0.1140 | -0.6271 | 0.6908 | -0.4449 |
| Gentle | 0.7203 | 0.2919 | -0.1897 | 0.6343 | 0.8333 | -0.4083 | 0.1668 | -0.4690 | 0.8085 | -0.5000 |
| Extended | 0.7467 | 0.2014 | 0.2145 | 0.5053 | 0.7214 | -0.4243 | -0.1518 | -0.2732 | 0.4713 | -0.4790 |
| 1,024 rows, equal ticks | 0.7952 | 0.2589 | 0.3138 | 0.6396 | 0.8577 | -0.3907 | 0.4593 | -0.5139 | 0.8059 | -0.5646 |
| 1,024 rows, equal ticks and scaled rate | 0.7453 | 0.3265 | 0.0328 | 0.5458 | 0.8634 | -0.3750 | 0.4027 | -0.5454 | 0.7807 | -0.5048 |
| 1,024 rows | 0.6994 | 0.2540 | 0.5015 | 0.6165 | 0.8738 | -0.4337 | 0.0785 | -0.1255 | 0.8068 | -0.4254 |
| 1,024 rows, high rate | 0.6644 | 0.1986 | 0.3868 | 0.6199 | 0.8236 | -0.4236 | -0.0340 | 0.1378 | 0.7406 | -0.2241 |
| 80 rows, loose bound | 0.6875 | 0.1423 | -0.3143 | 0.4881 | 0.8086 | -0.3755 | 0.2161 | -0.5663 | 0.7144 | -0.3885 |
| 1,024 rows, loose bound | 0.6727 | 0.2521 | 0.4446 | 0.6455 | 0.8383 | -0.3997 | -0.1768 | -0.3763 | 0.6988 | -0.4986 |
| 1,024 rows, scaled clip | 0.8306 | 0.2549 | 0.5135 | 0.6065 | 0.8243 | -0.4295 | 0.0019 | 0.0447 | 0.7918 | -0.4208 |
| 320 rows, scaled clip | 0.7819 | 0.2361 | 0.4409 | 0.6548 | 0.8753 | -0.4153 | -0.0223 | -0.2052 | 0.7897 | -0.4924 |
| 320 rows, lower rate | 0.7424 | 0.2438 | 0.4185 | 0.6237 | 0.7870 | -0.3960 | 0.0725 | -0.4541 | 0.8082 | -0.5305 |
| 320 rows, scaled rate | 0.7304 | 0.2742 | 0.4024 | 0.6303 | 0.6972 | -0.4018 | -0.1382 | -0.0990 | 0.7031 | -0.5134 |
| 1,024 rows, lower rate | 0.8201 | 0.2544 | 0.4757 | 0.6630 | 0.8431 | -0.4329 | 0.0971 | -0.2308 | 0.8032 | -0.4686 |
| Step 1,024 of 16,384 | 0.6894 | 0.1777 | 0.1983 | 0.5403 | 0.7691 | -0.4078 | -0.1580 | -0.5676 | 0.5715 | -0.3721 |
| Step 2,048 of 16,384 | 0.5562 | 0.0824 | 0.2184 | 0.5034 | 0.4620 | -0.3876 | -0.1603 | -0.2229 | 0.3096 | -0.5056 |
| Step 4,096 of 16,384 | 0.5875 | 0.1216 | 0.3089 | 0.6461 | 0.7989 | -0.4015 | -0.0715 | -0.4559 | 0.6722 | -0.4428 |
| Step 8,192 of 16,384 | 0.6158 | 0.0930 | 0.4463 | 0.6456 | 0.8462 | -0.4421 | -0.0598 | 0.0515 | 0.7096 | -0.4640 |
| 16,384 updates | 0.7564 | 0.2085 | 0.5485 | 0.6544 | 0.8784 | -0.4164 | 0.1453 | 0.2486 | 0.8367 | -0.3615 |

## What reached the optimizer?

Ticks include both types of practice. Local bounds apply to individual derivatives before the parameter gradients are assembled. Global clipping limits the norm of the complete gradient before the AdamW moment update.

| Practice | Rows | Updates | Ticks | Rate | Local bound | Global limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lag | 80 | 1024 | 5242880 | 0.0007000 | 4.0 | 0.50000 |
| Gentle | 80 | 1024 | 5242880 | 0.0004000 | 4.0 | 0.50000 |
| Extended | 80 | 4096 | 20971520 | 0.0004000 | 4.0 | 0.50000 |
| 1,024 rows, equal ticks | 1024 | 80 | 5242880 | 0.0007000 | 4.0 | 0.50000 |
| 1,024 rows, equal ticks and scaled rate | 1024 | 80 | 5242880 | 0.0025044 | 4.0 | 0.50000 |
| 1,024 rows | 1024 | 1024 | 67108864 | 0.0007000 | 4.0 | 0.50000 |
| 1,024 rows, high rate | 1024 | 1024 | 67108864 | 0.0021000 | 4.0 | 0.50000 |
| 80 rows, loose bound | 80 | 1024 | 5242880 | 0.0007000 | 16.0 | 0.50000 |
| 1,024 rows, loose bound | 1024 | 1024 | 67108864 | 0.0007000 | 16.0 | 0.50000 |
| 1,024 rows, scaled clip | 1024 | 1024 | 67108864 | 0.0007000 | 4.0 | 0.13975 |
| 320 rows, scaled clip | 320 | 1024 | 20971520 | 0.0007000 | 4.0 | 0.25000 |
| 320 rows, lower rate | 320 | 1024 | 20971520 | 0.0004000 | 4.0 | 0.50000 |
| 320 rows, scaled rate | 320 | 1024 | 20971520 | 0.0008000 | 4.0 | 0.50000 |
| 1,024 rows, lower rate | 1024 | 1024 | 67108864 | 0.0004000 | 4.0 | 0.50000 |
| Step 1,024 of 16,384 | 80 | 1024 | 5242880 | 0.0004000 | 4.0 | 0.50000 |
| Step 2,048 of 16,384 | 80 | 2048 | 10485760 | 0.0004000 | 4.0 | 0.50000 |
| Step 4,096 of 16,384 | 80 | 4096 | 20971520 | 0.0004000 | 4.0 | 0.50000 |
| Step 8,192 of 16,384 | 80 | 8192 | 41943040 | 0.0004000 | 4.0 | 0.50000 |
| 16,384 updates | 80 | 16384 | 83886080 | 0.0004000 | 4.0 | 0.50000 |

Each entry below is a mean over the indicated layout. We estimate the norm after global clipping by multiplying each recorded norm by its reconstructed multiplier before averaging. The longer run has one record for all 16,384 updates. Gentle predates per-layout records.

| Practice | Layout | Updates | Norm | Clipped share | Mean multiplier | After clipping |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lag | Rig | 512 | 0.88199 | 1.00000 | 0.58536 | 0.50000 |
| Lag | Ordinary 4×2 | 128 | 0.88874 | 1.00000 | 0.57152 | 0.50000 |
| Lag | Ordinary 2×2 | 128 | 0.82408 | 1.00000 | 0.61400 | 0.50000 |
| Lag | Ordinary 5×1 | 64 | 0.55093 | 0.70312 | 0.90240 | 0.48830 |
| Lag | Ordinary 6×3 | 64 | 1.07569 | 1.00000 | 0.47014 | 0.50000 |
| Lag | Ordinary 8×2 | 64 | 0.95515 | 1.00000 | 0.53214 | 0.50000 |
| Lag | Ordinary 3×3 | 64 | 1.02382 | 1.00000 | 0.49432 | 0.50000 |
| Extended | Rig | 2048 | 0.95602 | 0.99951 | 0.54562 | 0.50000 |
| Extended | Ordinary 4×2 | 512 | 0.89231 | 1.00000 | 0.56705 | 0.50000 |
| Extended | Ordinary 2×2 | 512 | 0.85179 | 1.00000 | 0.59499 | 0.50000 |
| Extended | Ordinary 5×1 | 256 | 0.56740 | 0.77344 | 0.88366 | 0.49237 |
| Extended | Ordinary 6×3 | 256 | 1.07691 | 1.00000 | 0.47065 | 0.50000 |
| Extended | Ordinary 8×2 | 256 | 0.94464 | 1.00000 | 0.53696 | 0.50000 |
| Extended | Ordinary 3×3 | 256 | 1.02661 | 1.00000 | 0.49411 | 0.50000 |
| 1,024 rows, equal ticks | Rig | 40 | 0.33687 | 0.07500 | 0.99522 | 0.33423 |
| 1,024 rows, equal ticks | Ordinary 4×2 | 10 | 0.32179 | 0.00000 | 1.00000 | 0.32179 |
| 1,024 rows, equal ticks | Ordinary 2×2 | 10 | 0.29512 | 0.00000 | 1.00000 | 0.29512 |
| 1,024 rows, equal ticks | Ordinary 5×1 | 5 | 0.27104 | 0.00000 | 1.00000 | 0.27104 |
| 1,024 rows, equal ticks | Ordinary 6×3 | 5 | 0.34413 | 0.00000 | 1.00000 | 0.34413 |
| 1,024 rows, equal ticks | Ordinary 8×2 | 5 | 0.32821 | 0.00000 | 1.00000 | 0.32821 |
| 1,024 rows, equal ticks | Ordinary 3×3 | 5 | 0.35607 | 0.00000 | 1.00000 | 0.35607 |
| 1,024 rows, equal ticks and scaled rate | Rig | 40 | 0.32167 | 0.05000 | 0.98737 | 0.30933 |
| 1,024 rows, equal ticks and scaled rate | Ordinary 4×2 | 10 | 0.36014 | 0.10000 | 0.98359 | 0.35033 |
| 1,024 rows, equal ticks and scaled rate | Ordinary 2×2 | 10 | 0.33085 | 0.10000 | 0.99969 | 0.33070 |
| 1,024 rows, equal ticks and scaled rate | Ordinary 5×1 | 5 | 0.25875 | 0.00000 | 1.00000 | 0.25875 |
| 1,024 rows, equal ticks and scaled rate | Ordinary 6×3 | 5 | 0.35089 | 0.00000 | 1.00000 | 0.35089 |
| 1,024 rows, equal ticks and scaled rate | Ordinary 8×2 | 5 | 0.37075 | 0.20000 | 0.96263 | 0.34777 |
| 1,024 rows, equal ticks and scaled rate | Ordinary 3×3 | 5 | 0.32284 | 0.00000 | 1.00000 | 0.32284 |
| 1,024 rows | Rig | 512 | 0.39555 | 0.14258 | 0.97736 | 0.38044 |
| 1,024 rows | Ordinary 4×2 | 128 | 0.29395 | 0.00781 | 0.99983 | 0.29386 |
| 1,024 rows | Ordinary 2×2 | 128 | 0.29116 | 0.00000 | 1.00000 | 0.29116 |
| 1,024 rows | Ordinary 5×1 | 64 | 0.23731 | 0.00000 | 1.00000 | 0.23731 |
| 1,024 rows | Ordinary 6×3 | 64 | 0.36216 | 0.03125 | 0.99875 | 0.36149 |
| 1,024 rows | Ordinary 8×2 | 64 | 0.32279 | 0.00000 | 1.00000 | 0.32279 |
| 1,024 rows | Ordinary 3×3 | 64 | 0.32898 | 0.00000 | 1.00000 | 0.32898 |
| 1,024 rows, high rate | Rig | 512 | 0.34465 | 0.05469 | 0.99289 | 0.34023 |
| 1,024 rows, high rate | Ordinary 4×2 | 128 | 0.28471 | 0.01562 | 0.99923 | 0.28428 |
| 1,024 rows, high rate | Ordinary 2×2 | 128 | 0.27616 | 0.00781 | 0.99844 | 0.27519 |
| 1,024 rows, high rate | Ordinary 5×1 | 64 | 0.23466 | 0.00000 | 1.00000 | 0.23466 |
| 1,024 rows, high rate | Ordinary 6×3 | 64 | 0.32141 | 0.00000 | 1.00000 | 0.32141 |
| 1,024 rows, high rate | Ordinary 8×2 | 64 | 0.31840 | 0.04688 | 0.99712 | 0.31685 |
| 1,024 rows, high rate | Ordinary 3×3 | 64 | 0.29383 | 0.00000 | 1.00000 | 0.29383 |
| 80 rows, loose bound | Rig | 512 | 1.88555 | 1.00000 | 0.27705 | 0.50000 |
| 80 rows, loose bound | Ordinary 4×2 | 128 | 2.23284 | 1.00000 | 0.22822 | 0.50000 |
| 80 rows, loose bound | Ordinary 2×2 | 128 | 2.04061 | 1.00000 | 0.24946 | 0.50000 |
| 80 rows, loose bound | Ordinary 5×1 | 64 | 1.19385 | 1.00000 | 0.43539 | 0.50000 |
| 80 rows, loose bound | Ordinary 6×3 | 64 | 2.69860 | 1.00000 | 0.18922 | 0.50000 |
| 80 rows, loose bound | Ordinary 8×2 | 64 | 2.29108 | 1.00000 | 0.22413 | 0.50000 |
| 80 rows, loose bound | Ordinary 3×3 | 64 | 2.68198 | 1.00000 | 0.18966 | 0.50000 |
| 1,024 rows, loose bound | Rig | 512 | 0.63506 | 0.92773 | 0.80556 | 0.49791 |
| 1,024 rows, loose bound | Ordinary 4×2 | 128 | 0.67663 | 1.00000 | 0.74927 | 0.50000 |
| 1,024 rows, loose bound | Ordinary 2×2 | 128 | 0.64040 | 1.00000 | 0.78794 | 0.50000 |
| 1,024 rows, loose bound | Ordinary 5×1 | 64 | 0.38072 | 0.01562 | 1.00000 | 0.38072 |
| 1,024 rows, loose bound | Ordinary 6×3 | 64 | 0.84481 | 1.00000 | 0.59890 | 0.50000 |
| 1,024 rows, loose bound | Ordinary 8×2 | 64 | 0.69962 | 1.00000 | 0.72285 | 0.50000 |
| 1,024 rows, loose bound | Ordinary 3×3 | 64 | 0.78604 | 1.00000 | 0.64035 | 0.50000 |
| 1,024 rows, scaled clip | Rig | 512 | 0.39844 | 1.00000 | 0.37555 | 0.13975 |
| 1,024 rows, scaled clip | Ordinary 4×2 | 128 | 0.29469 | 1.00000 | 0.48391 | 0.13975 |
| 1,024 rows, scaled clip | Ordinary 2×2 | 128 | 0.28398 | 1.00000 | 0.50225 | 0.13975 |
| 1,024 rows, scaled clip | Ordinary 5×1 | 64 | 0.22556 | 1.00000 | 0.62952 | 0.13975 |
| 1,024 rows, scaled clip | Ordinary 6×3 | 64 | 0.35027 | 1.00000 | 0.40470 | 0.13975 |
| 1,024 rows, scaled clip | Ordinary 8×2 | 64 | 0.32875 | 1.00000 | 0.43281 | 0.13975 |
| 1,024 rows, scaled clip | Ordinary 3×3 | 64 | 0.33559 | 1.00000 | 0.42318 | 0.13975 |
| 320 rows, scaled clip | Rig | 512 | 0.51321 | 1.00000 | 0.50341 | 0.25000 |
| 320 rows, scaled clip | Ordinary 4×2 | 128 | 0.47890 | 1.00000 | 0.52893 | 0.25000 |
| 320 rows, scaled clip | Ordinary 2×2 | 128 | 0.43802 | 1.00000 | 0.57662 | 0.25000 |
| 320 rows, scaled clip | Ordinary 5×1 | 64 | 0.32387 | 0.98438 | 0.78579 | 0.24998 |
| 320 rows, scaled clip | Ordinary 6×3 | 64 | 0.58268 | 1.00000 | 0.43420 | 0.25000 |
| 320 rows, scaled clip | Ordinary 8×2 | 64 | 0.50629 | 1.00000 | 0.49973 | 0.25000 |
| 320 rows, scaled clip | Ordinary 3×3 | 64 | 0.54041 | 1.00000 | 0.46596 | 0.25000 |
| 320 rows, lower rate | Rig | 512 | 0.52742 | 0.54492 | 0.92143 | 0.47629 |
| 320 rows, lower rate | Ordinary 4×2 | 128 | 0.46685 | 0.23438 | 0.98337 | 0.45718 |
| 320 rows, lower rate | Ordinary 2×2 | 128 | 0.44197 | 0.09375 | 0.99114 | 0.43695 |
| 320 rows, lower rate | Ordinary 5×1 | 64 | 0.32548 | 0.01562 | 0.99737 | 0.32390 |
| 320 rows, lower rate | Ordinary 6×3 | 64 | 0.55977 | 0.81250 | 0.89848 | 0.49661 |
| 320 rows, lower rate | Ordinary 8×2 | 64 | 0.50779 | 0.46875 | 0.95527 | 0.47975 |
| 320 rows, lower rate | Ordinary 3×3 | 64 | 0.52535 | 0.65625 | 0.94286 | 0.49250 |
| 320 rows, scaled rate | Rig | 512 | 0.50570 | 0.39062 | 0.94042 | 0.46455 |
| 320 rows, scaled rate | Ordinary 4×2 | 128 | 0.46653 | 0.21094 | 0.97936 | 0.45422 |
| 320 rows, scaled rate | Ordinary 2×2 | 128 | 0.43731 | 0.07031 | 0.99636 | 0.43536 |
| 320 rows, scaled rate | Ordinary 5×1 | 64 | 0.32104 | 0.03125 | 0.99777 | 0.31977 |
| 320 rows, scaled rate | Ordinary 6×3 | 64 | 0.54885 | 0.79688 | 0.91271 | 0.49604 |
| 320 rows, scaled rate | Ordinary 8×2 | 64 | 0.50088 | 0.48438 | 0.95841 | 0.47615 |
| 320 rows, scaled rate | Ordinary 3×3 | 64 | 0.51799 | 0.62500 | 0.95056 | 0.48896 |
| 1,024 rows, lower rate | Rig | 512 | 0.36517 | 0.08398 | 0.98697 | 0.35647 |
| 1,024 rows, lower rate | Ordinary 4×2 | 128 | 0.28621 | 0.00000 | 1.00000 | 0.28621 |
| 1,024 rows, lower rate | Ordinary 2×2 | 128 | 0.26876 | 0.00000 | 1.00000 | 0.26876 |
| 1,024 rows, lower rate | Ordinary 5×1 | 64 | 0.22623 | 0.00000 | 1.00000 | 0.22623 |
| 1,024 rows, lower rate | Ordinary 6×3 | 64 | 0.34267 | 0.00000 | 1.00000 | 0.34267 |
| 1,024 rows, lower rate | Ordinary 8×2 | 64 | 0.31940 | 0.00000 | 1.00000 | 0.31940 |
| 1,024 rows, lower rate | Ordinary 3×3 | 64 | 0.32143 | 0.00000 | 1.00000 | 0.32143 |
| 16,384 updates | Rig | 8192 | 1.06090 | 1.00000 | 0.49554 | 0.50000 |
| 16,384 updates | Ordinary 4×2 | 2048 | 0.92508 | 1.00000 | 0.54784 | 0.50000 |
| 16,384 updates | Ordinary 2×2 | 2048 | 0.88866 | 1.00000 | 0.57040 | 0.50000 |
| 16,384 updates | Ordinary 5×1 | 1024 | 0.58106 | 0.83301 | 0.86767 | 0.49493 |
| 16,384 updates | Ordinary 6×3 | 1024 | 1.10187 | 1.00000 | 0.45951 | 0.50000 |
| 16,384 updates | Ordinary 8×2 | 1024 | 0.95882 | 1.00000 | 0.52894 | 0.50000 |
| 16,384 updates | Ordinary 3×3 | 1024 | 1.07032 | 1.00000 | 0.47277 | 0.50000 |

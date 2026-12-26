# How should the network mix its practice?

[Registered comparisons](batching-design.md) · [Short branch test](practice-order.md) · [Practice design](coverage-design.md)

The Lag control here is a [fresh GPU continuation](device-design.md) with the same execution settings as the six alternatives.

**0 of eight order tests passed. 0 also met the flight margins.** Every continuation used the same starting weights within each block, initial worlds, external random draws, total optimizer steps and loss. The resulting commands, feedback, labels and trajectories can change.

Lag uses four flight updates followed by four ordinary ones. Reversed ends with flight. Both have one optimizer step between consecutive segments of a continuing flight. Alternating switches after every update. Blended combines half the rows of both types in each update. The two interleaved schedules take two optimizer steps between segments. Rates decay with optimizer position. Meeting a flight margin can still involve frequent crashes.

| Method | Ten previous bodies | Rover | After reversal | Planar 0 ms | Planar 40 ms | Main seven |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | -0.0435 | 0.4679 | 0.4941 | -0.8862 | -0.8864 | 0.0258 |
| Long Changing | 0.2646 | 0.5952 | 0.6157 | -0.8495 | -0.8609 | 0.2329 |
| Lag | 0.1532 | 0.0732 | 0.2744 | -0.5586 | -0.7308 | 0.1621 |
| Reversed | 0.1754 | 0.1784 | 0.3658 | -0.5695 | -0.7496 | 0.1767 |
| Alternating | 0.1843 | 0.1544 | 0.3487 | -0.5566 | -0.7602 | 0.1757 |
| Blended | 0.1918 | 0.1613 | 0.3639 | -0.5499 | -0.7611 | 0.1870 |
| Split | 0.1742 | 0.1600 | 0.3782 | -0.6047 | -0.7468 | 0.1769 |
| Ramped | 0.2028 | 0.1995 | 0.3243 | -0.5651 | -0.7363 | 0.2023 |
| Matched sum | 0.1831 | 0.0876 | 0.3262 | -0.5766 | -0.7447 | 0.1758 |

## Did the order matter?

The first endpoint averages both delays across the ten bodies other than planar flight. The second covers the ten seconds following a hidden goal change. Each comparison pairs twelve training runs. P values adjust across all eight tests. The last column also requires the lower limits for both planar flight differences to exceed −0.05.

| Contrast | Outcome | Change [95% interval] | Improved runs | Adjusted p | Passed | Passed with flight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reversed − Lag | Ten previous bodies | 0.0222 [-0.0173, 0.0611] | 8/12 | 0.775391 | No | No |
| Reversed − Lag | After reversal | 0.0914 [0.0113, 0.1598] | 9/12 | 0.437988 | No | No |
| Alternating − Lag | Ten previous bodies | 0.0311 [-0.0040, 0.0613] | 9/12 | 0.437988 | No | No |
| Alternating − Lag | After reversal | 0.0743 [0.0124, 0.1357] | 8/12 | 0.775391 | No | No |
| Blended − Alternating | Ten previous bodies | 0.0075 [-0.0268, 0.0422] | 6/12 | 1.000000 | No | No |
| Blended − Alternating | After reversal | 0.0152 [-0.0574, 0.0877] | 6/12 | 1.000000 | No | No |
| Blended − Lag | Ten previous bodies | 0.0386 [0.0119, 0.0678] | 10/12 | 0.154297 | No | No |
| Blended − Lag | After reversal | 0.0894 [0.0263, 0.1460] | 10/12 | 0.154297 | No | No |

| Contrast | Planar 0 ms [95% interval] | Planar 40 ms [95% interval] |
| --- | ---: | ---: |
| Reversed − Lag | -0.0109 [-0.0959, 0.0592] | -0.0188 [-0.0671, 0.0207] |
| Alternating − Lag | 0.0021 [-0.0659, 0.0663] | -0.0294 [-0.0794, 0.0223] |
| Blended − Alternating | 0.0067 [-0.0549, 0.0604] | -0.0009 [-0.0350, 0.0295] |
| Blended − Lag | 0.0087 [-0.0432, 0.0558] | -0.0303 [-0.0676, 0.0036] |
| Ramped − Lag | -0.0065 [-0.0920, 0.0674] | -0.0055 [-0.0707, 0.0504] |
| Ramped − Matched sum | 0.0115 [-0.0534, 0.0792] | 0.0083 [-0.0371, 0.0588] |

## Can floating-point differences affect the answer?

Split uses the same schedule as Alternating, operating on two halves of 40 rows each. The second contrast keeps these shapes fixed and changes how we combine the rows. Both comparisons are descriptive.

| Comparison | Ten previous bodies | After reversal | Planar 0 ms | Planar 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Split − Alternating | -0.0101 [-0.0368, 0.0174] | 0.0295 [-0.0351, 0.0980] | -0.0482 [-0.1077, 0.0179] | 0.0134 [-0.0373, 0.0598] |
| Blended − Split | 0.0176 [-0.0200, 0.0521] | -0.0143 [-0.0884, 0.0561] | 0.0548 [-0.0060, 0.1148] | -0.0143 [-0.0525, 0.0234] |

## Does the learning rate at restart matter?

The [separate restart test](restart-design.md) leaves Lag’s order unchanged. Ramped starts at one 128th of the original rate and catches up by update 128. Matched sum uses a constant multiplier chosen to give the same total nominal rate as Ramped. We adjusted across these six tests together. We require both comparisons on a skill before attributing an improvement to timing beyond a smaller total rate.

| Contrast | Outcome | Change [95% interval] | Improved runs | Adjusted p | Passed | Passed with flight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ramped − Lag | Ten previous bodies | 0.0496 [0.0221, 0.0773] | 10/12 | 0.115723 | No | No |
| Ramped − Lag | After reversal | 0.0498 [-0.0108, 0.1179] | 8/12 | 0.775391 | No | No |
| Ramped − Lag | Rover | 0.1263 [0.0109, 0.2635] | 7/12 | 0.775391 | No | No |
| Ramped − Matched sum | Ten previous bodies | 0.0197 [-0.0147, 0.0504] | 8/12 | 0.775391 | No | No |
| Ramped − Matched sum | After reversal | -0.0020 [-0.0708, 0.0628] | 6/12 | 0.775391 | No | No |
| Ramped − Matched sum | Rover | 0.1119 [0.0130, 0.2106] | 10/12 | 0.115723 | No | No |

| Outcome | Both comparisons passed | Both also met flight margins |
| --- | ---: | ---: |
| Ten previous bodies | No | No |
| After reversal | No | No |
| Rover | No | No |

## Which older skills are still at risk?

A lower limit of −0.05 or less on even one body misses the retention condition against Long Changing. These intervals are descriptive. The historical checks use Rank as their reference.

| Controller | Below the retention margin relative to Long Changing |
| --- | ---: |
| Lag | Polar, Arm, Rover, Tray, Crane, Tanks |
| Reversed | Polar, Rover, Tray, Tanks |
| Alternating | Polar, Rover, Tray, Tanks |
| Blended | Polar, Rover, Tray, Tanks |
| Split | Polar, Arm, Tracker, Rover, Tray, Tanks |
| Ramped | Polar, Rover, Tray, Tanks |
| Matched sum | Polar, Rover, Tray, Tanks |

| Body | Lag | Reversed | Alternating | Blended | Split | Ramped | Matched sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | -0.3034 [-0.3822, -0.2197] | -0.3337 [-0.4474, -0.2315] | -0.3292 [-0.4798, -0.1885] | -0.2871 [-0.3981, -0.1889] | -0.2631 [-0.3743, -0.1638] | -0.2410 [-0.3725, -0.1180] | -0.2857 [-0.3849, -0.1889] |
| Arm | -0.0257 [-0.0781, 0.0296] | 0.0003 [-0.0473, 0.0498] | 0.0276 [-0.0314, 0.0916] | 0.0258 [-0.0364, 0.0900] | -0.0424 [-0.0978, 0.0095] | 0.0261 [-0.0174, 0.0711] | 0.0140 [-0.0213, 0.0522] |
| Cartpole | 0.1004 [0.0471, 0.1520] | 0.1064 [0.0531, 0.1560] | 0.0925 [0.0548, 0.1333] | 0.1255 [0.0758, 0.1766] | 0.1325 [0.0990, 0.1701] | 0.1297 [0.0909, 0.1741] | 0.1266 [0.0834, 0.1718] |
| Tracker | -0.0261 [-0.0486, -0.0088] | -0.0230 [-0.0344, -0.0119] | -0.0187 [-0.0287, -0.0092] | -0.0289 [-0.0486, -0.0142] | -0.0353 [-0.0522, -0.0199] | -0.0116 [-0.0302, 0.0039] | -0.0137 [-0.0237, -0.0051] |
| Quad | 0.0704 [0.0580, 0.0832] | 0.0773 [0.0626, 0.0920] | 0.0716 [0.0532, 0.0905] | 0.0771 [0.0578, 0.0953] | 0.0721 [0.0561, 0.0879] | 0.0739 [0.0609, 0.0850] | 0.0717 [0.0576, 0.0846] |
| Rover | -0.5220 [-0.6601, -0.3867] | -0.4168 [-0.5304, -0.3132] | -0.4408 [-0.5254, -0.3599] | -0.4338 [-0.5461, -0.3262] | -0.4352 [-0.5475, -0.3141] | -0.3957 [-0.4848, -0.3097] | -0.5076 [-0.5848, -0.4265] |
| Tray | -0.5175 [-0.6258, -0.4084] | -0.4894 [-0.6826, -0.3098] | -0.4325 [-0.6263, -0.2729] | -0.4076 [-0.5464, -0.2645] | -0.5300 [-0.7280, -0.3717] | -0.4260 [-0.5078, -0.3387] | -0.4969 [-0.6982, -0.3118] |
| Crane | 0.0118 [-0.0902, 0.1048] | 0.1160 [-0.0237, 0.2593] | 0.1758 [0.0552, 0.3028] | 0.1105 [0.0234, 0.2057] | 0.1046 [-0.0006, 0.2144] | 0.1543 [0.0290, 0.2712] | 0.1576 [0.0600, 0.2465] |
| Tanks | -0.0453 [-0.0834, -0.0180] | -0.0639 [-0.1078, -0.0307] | -0.0389 [-0.0631, -0.0171] | -0.0524 [-0.0967, -0.0147] | -0.0451 [-0.0680, -0.0262] | -0.0330 [-0.0516, -0.0161] | -0.0351 [-0.0595, -0.0138] |
| Wheel | 0.1434 [0.0759, 0.2300] | 0.1351 [0.0583, 0.2245] | 0.0900 [0.0344, 0.1470] | 0.1431 [0.0743, 0.2132] | 0.1378 [0.0666, 0.2292] | 0.1051 [0.0353, 0.1941] | 0.1543 [0.0808, 0.2585] |

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Parent | yes | none | none |
| Lag | no | none | Rover, Reversal, Early, Late |
| Reversed | no | none | Rover, Late |
| Alternating | no | none | Rover, Late |
| Blended | no | none | Rover, Reversal, Late |
| Split | no | none | Rover |
| Ramped | no | none | Rover, Reversal |
| Matched sum | no | none | Rover, Reversal, Late |

## Flight across all starts

First crash time includes the full duration for clear visits. The rate uses total crashes divided by total active minutes. Target distance uses the time successfully airborne. The same 20 seconds begin the longer visit. The comparison rows subtract the second file's clear count and pooled crash rate from the first file's.

| Method | Delay, ms | Length, s | Reward | Clear | Crashes | First crash, s | Crashes/min | Target miss, m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0 | 20 | -0.8495 | 0/96 | 1051 | 0.67 | 70.38 | 1.090 |
| Lag | 0 | 20 | -0.5586 | 3/96 | 391 | 3.60 | 15.27 | 0.955 |
| Reversed | 0 | 20 | -0.5695 | 1/96 | 438 | 3.15 | 17.64 | 0.964 |
| Alternating | 0 | 20 | -0.5566 | 5/96 | 430 | 3.28 | 17.19 | 0.948 |
| Blended | 0 | 20 | -0.5499 | 3/96 | 406 | 2.86 | 16.03 | 0.944 |
| Split | 0 | 20 | -0.6047 | 3/96 | 430 | 3.34 | 17.18 | 1.005 |
| Ramped | 0 | 20 | -0.5651 | 2/96 | 376 | 3.40 | 14.52 | 1.012 |
| Matched sum | 0 | 20 | -0.5766 | 1/96 | 416 | 2.54 | 16.49 | 0.979 |
| Zero command | 0 | 20 | -0.8452 | 0/96 | 864 | 1.30 | 46.15 | 1.157 |
| Privileged expert | 0 | 20 | 0.7610 | 96/96 | 0 | 20.00 | 0.00 | 0.130 |
| Hover at launch | 0 | 20 | -0.6740 | 96/96 | 0 | 20.00 | 0.00 | 0.998 |
| Long Changing | 40 | 20 | -0.8609 | 0/96 | 1126 | 0.60 | 82.15 | 1.052 |
| Lag | 40 | 20 | -0.7308 | 0/96 | 614 | 1.57 | 27.87 | 1.084 |
| Reversed | 40 | 20 | -0.7496 | 0/96 | 664 | 1.50 | 31.32 | 1.093 |
| Alternating | 40 | 20 | -0.7602 | 0/96 | 690 | 1.21 | 33.19 | 1.106 |
| Blended | 40 | 20 | -0.7611 | 0/96 | 636 | 1.32 | 29.44 | 1.128 |
| Split | 40 | 20 | -0.7468 | 1/96 | 657 | 1.35 | 30.79 | 1.100 |
| Ramped | 40 | 20 | -0.7363 | 0/96 | 641 | 1.43 | 29.60 | 1.080 |
| Matched sum | 40 | 20 | -0.7447 | 0/96 | 637 | 1.11 | 29.38 | 1.107 |
| Zero command | 40 | 20 | -0.8452 | 0/96 | 864 | 1.30 | 46.15 | 1.157 |
| Privileged expert | 40 | 20 | 0.7620 | 96/96 | 0 | 20.00 | 0.00 | 0.130 |
| Hover at launch | 40 | 20 | -0.6740 | 96/96 | 0 | 20.00 | 0.00 | 0.998 |
| Long Changing | 0 | 60 | -0.8395 | 0/96 | 3101 | 0.67 | 69.20 | 1.073 |
| Lag | 0 | 60 | -0.5520 | 0/96 | 1049 | 4.19 | 13.34 | 0.989 |
| Reversed | 0 | 60 | -0.5493 | 0/96 | 1179 | 3.29 | 15.41 | 0.979 |
| Alternating | 0 | 60 | -0.5327 | 0/96 | 1128 | 3.67 | 14.58 | 0.954 |
| Blended | 0 | 60 | -0.5460 | 1/96 | 1118 | 3.61 | 14.43 | 0.975 |
| Split | 0 | 60 | -0.5718 | 0/96 | 1134 | 3.79 | 14.68 | 0.986 |
| Ramped | 0 | 60 | -0.5245 | 0/96 | 868 | 3.56 | 10.63 | 0.994 |
| Matched sum | 0 | 60 | -0.5483 | 0/96 | 1038 | 2.77 | 13.17 | 0.984 |
| Zero command | 0 | 60 | -0.8382 | 0/96 | 2496 | 1.30 | 45.88 | 1.140 |
| Privileged expert | 0 | 60 | 0.7729 | 96/96 | 0 | 60.00 | 0.00 | 0.127 |
| Hover at launch | 0 | 60 | -0.6413 | 96/96 | 0 | 60.00 | 0.00 | 0.969 |
| Long Changing | 40 | 60 | -0.8557 | 0/96 | 3328 | 0.60 | 81.24 | 1.048 |
| Lag | 40 | 60 | -0.7074 | 0/96 | 1719 | 1.57 | 25.44 | 1.078 |
| Reversed | 40 | 60 | -0.7276 | 0/96 | 1892 | 1.50 | 29.23 | 1.067 |
| Alternating | 40 | 60 | -0.7379 | 0/96 | 1896 | 1.21 | 29.33 | 1.099 |
| Blended | 40 | 60 | -0.7271 | 0/96 | 1770 | 1.32 | 26.52 | 1.113 |
| Split | 40 | 60 | -0.7281 | 0/96 | 1875 | 1.47 | 28.85 | 1.085 |
| Ramped | 40 | 60 | -0.7126 | 0/96 | 1751 | 1.43 | 26.10 | 1.071 |
| Matched sum | 40 | 60 | -0.7191 | 0/96 | 1834 | 1.11 | 27.93 | 1.078 |
| Zero command | 40 | 60 | -0.8382 | 0/96 | 2496 | 1.30 | 45.88 | 1.140 |
| Privileged expert | 40 | 60 | 0.7738 | 96/96 | 0 | 60.00 | 0.00 | 0.127 |
| Hover at launch | 40 | 60 | -0.6413 | 96/96 | 0 | 60.00 | 0.00 | 0.969 |

| Contrast | Delay, ms | Length, s | Change in clear visits | Change in crashes/min |
| --- | ---: | ---: | ---: | ---: |
| Reversed − Lag | 0 | 20 | -2 | 2.37 |
| Reversed − Lag | 0 | 60 | 0 | 2.07 |
| Reversed − Lag | 40 | 20 | 0 | 3.45 |
| Reversed − Lag | 40 | 60 | 0 | 3.78 |
| Alternating − Lag | 0 | 20 | 2 | 1.92 |
| Alternating − Lag | 0 | 60 | 0 | 1.25 |
| Alternating − Lag | 40 | 20 | 0 | 5.32 |
| Alternating − Lag | 40 | 60 | 0 | 3.89 |
| Blended − Alternating | 0 | 20 | -2 | -1.16 |
| Blended − Alternating | 0 | 60 | 1 | -0.15 |
| Blended − Alternating | 40 | 20 | 0 | -3.75 |
| Blended − Alternating | 40 | 60 | 0 | -2.81 |
| Blended − Lag | 0 | 20 | 0 | 0.76 |
| Blended − Lag | 0 | 60 | 1 | 1.10 |
| Blended − Lag | 40 | 20 | 0 | 1.57 |
| Blended − Lag | 40 | 60 | 0 | 1.07 |
| Split − Alternating | 0 | 20 | -2 | -0.01 |
| Split − Alternating | 0 | 60 | 0 | 0.10 |
| Split − Alternating | 40 | 20 | 1 | -2.40 |
| Split − Alternating | 40 | 60 | 0 | -0.49 |
| Blended − Split | 0 | 20 | 0 | -1.15 |
| Blended − Split | 0 | 60 | 1 | -0.25 |
| Blended − Split | 40 | 20 | -1 | -1.36 |
| Blended − Split | 40 | 60 | 0 | -2.33 |
| Ramped − Lag | 0 | 20 | -1 | -0.75 |
| Ramped − Lag | 0 | 60 | 0 | -2.71 |
| Ramped − Lag | 40 | 20 | 0 | 1.72 |
| Ramped − Lag | 40 | 60 | 0 | 0.66 |
| Ramped − Matched sum | 0 | 20 | 1 | -1.97 |
| Ramped − Matched sum | 0 | 60 | 0 | -2.54 |
| Ramped − Matched sum | 40 | 20 | 0 | 0.22 |
| Ramped − Matched sum | 40 | 60 | 0 | -1.83 |

These schedules were tested on new starts in familiar bodies. They never entered the sealed comparison and cannot establish generalization to an unseen mechanism.

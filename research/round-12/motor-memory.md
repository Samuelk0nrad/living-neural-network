# What happened when motor effects reversed?

[One registered prediction](motor-memory-design.md) · [Intervention on memory](wiring-reset-design.md) · [Flight practice](coverage-design.md)

The original prediction uses the CPU schedules. Follow-up panels have their own [matched GPU controls](device-design.md).

**The tracker prediction did not pass the six-run replication.** During seconds 10–12 the cost difference was positive in 5 of the six new blocks. Cost means reward on unchanged motors minus reward with both signs reversed. Larger positive values indicate more disruption. We measured the same starting states and no extra motor delay.

Continuous carries recurrent state between four successive practice windows. Clear zeros only that tensor at the three boundaries. Both keep the same physical world and train with truncated gradients. Every policy retains its neural state throughout this test.

| Fits | Steady difference | Reversed difference | Cost difference [95% interval] | Higher cost | One-sided p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1240–1245 | 0.0481 [0.0245, 0.0700] | -0.0584 [-0.1328, 0.0132] | 0.1066 [0.0436, 0.1754] | 6/6 | — |
| 1246–1251 | 0.0372 [-0.0043, 0.0838] | 0.0536 [-0.0713, 0.2662] | -0.0164 [-0.2250, 0.1060] | 5/6 | 0.109375 |
| 1240–1251 | 0.0427 [0.0179, 0.0689] | -0.0024 [-0.0854, 0.1169] | 0.0451 [-0.0712, 0.1252] | 11/12 | — |

Each difference subtracts Clear from Continuous. The sign test uses only the second six training blocks, discarding exact ties. The other intervals are descriptive. Resampling paired training blocks cannot compensate for having only six independent units. Each block contains eight starts.

| Fit | Steady difference | Reversed difference | Cost difference |
| --- | ---: | ---: | ---: |
| 1240 | 0.079412 | -0.151957 | 0.231369 |
| 1241 | 0.076211 | 0.016187 | 0.060024 |
| 1242 | 0.011723 | -0.080262 | 0.091985 |
| 1243 | 0.036739 | 0.001363 | 0.035376 |
| 1244 | 0.012555 | -0.193578 | 0.206133 |
| 1245 | 0.072231 | 0.057712 | 0.014519 |
| 1246 | 0.052034 | 0.567807 | -0.515773 |
| 1247 | 0.048488 | -0.041175 | 0.089663 |
| 1248 | -0.001167 | -0.098827 | 0.097661 |
| 1249 | -0.035499 | -0.045230 | 0.009732 |
| 1250 | 0.144679 | 0.012817 | 0.131862 |
| 1251 | 0.014660 | -0.073917 | 0.088577 |

## Where else do the scores change?

The tables use all twelve fits per panel. Seconds 10–20 include seconds 10–12. For hidden goals we compare reward before the reversal with the next two seconds and with the full next ten seconds. These stages can differ even without a reversal. For a new 60 ms delay we compare the second ten seconds with a matched undelayed drive on the seven main bodies. The tasks use different reward functions. A small cost can hide poor unchanged performance.

These checks reuse the same networks in multiple panels. Only the six-run prediction above uses a significance test. Scores on other bodies and both boundary checks are descriptive.

## Physical practice

### Seconds 10–12

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | -0.0218 | -0.1914 | 0.1695 | 0.6040 | 0.3249 | 0.2791 | 0.7668 | 0.6169 | 0.1499 |
| Long Changing | 0.4373 | 0.3748 | 0.0625 | 0.8635 | 0.7080 | 0.1555 | 0.8159 | 0.7752 | 0.0407 |
| Familiar | 0.3703 | 0.3091 | 0.0612 | 0.8519 | 0.6948 | 0.1572 | 0.7981 | 0.7825 | 0.0155 |
| Fresh | 0.2084 | 0.1238 | 0.0846 | 0.8223 | 0.5781 | 0.2442 | 0.5806 | 0.5198 | 0.0608 |
| Continuous | 0.3340 | 0.2130 | 0.1210 | 0.8532 | 0.5211 | 0.3320 | 0.2316 | 0.1487 | 0.0830 |
| Clear | 0.3160 | 0.2021 | 0.1139 | 0.8105 | 0.5236 | 0.2869 | 0.4495 | 0.3989 | 0.0506 |
| Lag | 0.3504 | 0.2006 | 0.1499 | 0.8327 | 0.4768 | 0.3559 | 0.1259 | 0.0563 | 0.0696 |
| Focus | 0.0897 | -0.2588 | 0.3485 | 0.8223 | -0.2892 | 1.1115 | -0.6515 | -0.6877 | 0.0362 |

### Seconds 10–20

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0296 | -0.0062 | 0.0358 | 0.7005 | 0.6259 | 0.0745 | 0.8125 | 0.7559 | 0.0567 |
| Long Changing | 0.3799 | 0.3608 | 0.0191 | 0.8933 | 0.8659 | 0.0274 | 0.8468 | 0.8066 | 0.0403 |
| Familiar | 0.3602 | 0.3764 | -0.0163 | 0.8761 | 0.8550 | 0.0211 | 0.8150 | 0.8044 | 0.0106 |
| Fresh | 0.1822 | 0.1637 | 0.0185 | 0.8404 | 0.7647 | 0.0758 | 0.5823 | 0.5665 | 0.0159 |
| Continuous | 0.2853 | 0.2111 | 0.0742 | 0.8738 | 0.8098 | 0.0640 | 0.0681 | 0.0340 | 0.0341 |
| Clear | 0.2703 | 0.2376 | 0.0327 | 0.8373 | 0.7885 | 0.0488 | 0.4789 | 0.4662 | 0.0127 |
| Lag | 0.2290 | 0.1633 | 0.0657 | 0.8620 | 0.7667 | 0.0952 | 0.0385 | 0.0111 | 0.0274 |
| Focus | 0.0403 | -0.1801 | 0.2204 | 0.8394 | 0.2494 | 0.5900 | -0.6797 | -0.6657 | -0.0140 |

### Hidden goal and additional delay

| Method | Goal before | Goal 10–12 s | Goal 10–20 s | Goal drop | No delay | New delay | Delay cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5532 | -0.1621 | 0.4704 | 0.0828 | 0.0973 | -0.0424 | 0.1397 |
| Long Changing | 0.6462 | 0.0315 | 0.5646 | 0.0816 | 0.2982 | 0.2310 | 0.0671 |
| Familiar | 0.6466 | 0.0753 | 0.5617 | 0.0849 | 0.2765 | 0.1972 | 0.0793 |
| Fresh | 0.5242 | -0.0049 | 0.4844 | 0.0398 | 0.2119 | 0.1370 | 0.0749 |
| Continuous | 0.4768 | -0.1238 | 0.2856 | 0.1912 | 0.2274 | 0.1576 | 0.0698 |
| Clear | 0.5634 | -0.0390 | 0.4611 | 0.1023 | 0.2202 | 0.1286 | 0.0916 |
| Lag | 0.5239 | -0.1402 | 0.3007 | 0.2232 | 0.2151 | 0.1571 | 0.0580 |
| Focus | -0.1074 | -0.3267 | -0.2923 | 0.1850 | 0.0410 | -0.0691 | 0.1101 |

## Refinements

### Seconds 10–12

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.1193 | -0.1419 | 0.2613 | 0.5875 | 0.3611 | 0.2265 | 0.7492 | 0.6293 | 0.1199 |
| Long Changing | 0.5002 | 0.4531 | 0.0471 | 0.8542 | 0.6981 | 0.1561 | 0.8579 | 0.8102 | 0.0477 |
| Lag | 0.4111 | 0.2558 | 0.1553 | 0.8318 | 0.4197 | 0.4121 | 0.1041 | -0.0053 | 0.1094 |
| Focus | -0.0375 | -0.3096 | 0.2721 | 0.7901 | -0.3782 | 1.1683 | -0.6941 | -0.7456 | 0.0515 |
| Twin | 0.6090 | 0.4184 | 0.1906 | 0.8452 | 0.6001 | 0.2452 | 0.5410 | 0.3822 | 0.1587 |
| Swing | 0.6505 | 0.4807 | 0.1698 | 0.8566 | 0.5571 | 0.2995 | 0.5182 | 0.3386 | 0.1796 |
| Gentle | 0.4356 | 0.3080 | 0.1276 | 0.8315 | 0.5262 | 0.3053 | 0.0784 | -0.0129 | 0.0913 |
| Extended | 0.4747 | 0.2926 | 0.1822 | 0.8250 | 0.2980 | 0.5270 | 0.0473 | 0.0210 | 0.0263 |
| Preserve | 0.3857 | 0.2159 | 0.1699 | 0.8211 | 0.3459 | 0.4752 | 0.2807 | 0.2426 | 0.0382 |
| Varied | 0.5580 | 0.4474 | 0.1106 | 0.8382 | 0.5296 | 0.3086 | 0.1146 | 0.1334 | -0.0187 |

### Seconds 10–20

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.1568 | 0.0828 | 0.0740 | 0.6620 | 0.6081 | 0.0539 | 0.7901 | 0.7569 | 0.0332 |
| Long Changing | 0.4116 | 0.4640 | -0.0523 | 0.8788 | 0.8562 | 0.0227 | 0.8651 | 0.8336 | 0.0315 |
| Lag | 0.3244 | 0.2837 | 0.0407 | 0.8541 | 0.7221 | 0.1320 | 0.0518 | -0.0535 | 0.1052 |
| Focus | -0.0593 | -0.2624 | 0.2031 | 0.8126 | 0.2472 | 0.5654 | -0.7089 | -0.6792 | -0.0297 |
| Twin | 0.4947 | 0.4050 | 0.0896 | 0.8850 | 0.8293 | 0.0557 | 0.4548 | 0.3624 | 0.0924 |
| Swing | 0.5345 | 0.4364 | 0.0981 | 0.8837 | 0.8167 | 0.0669 | 0.4266 | 0.3139 | 0.1127 |
| Gentle | 0.3792 | 0.2724 | 0.1069 | 0.8542 | 0.8075 | 0.0468 | 0.0731 | 0.0418 | 0.0313 |
| Extended | 0.3925 | 0.2804 | 0.1120 | 0.8343 | 0.6985 | 0.1357 | -0.0938 | -0.0659 | -0.0279 |
| Preserve | 0.3172 | 0.2519 | 0.0654 | 0.8356 | 0.7428 | 0.0928 | 0.1201 | 0.0598 | 0.0603 |
| Varied | 0.4598 | 0.4200 | 0.0398 | 0.8721 | 0.8242 | 0.0479 | 0.0300 | 0.1009 | -0.0709 |

### Hidden goal and additional delay

| Method | Goal before | Goal 10–12 s | Goal 10–20 s | Goal drop | No delay | New delay | Delay cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5426 | -0.1074 | 0.5096 | 0.0330 | 0.1061 | -0.0231 | 0.1292 |
| Long Changing | 0.6459 | 0.0705 | 0.6003 | 0.0456 | 0.3020 | 0.2342 | 0.0678 |
| Lag | 0.5012 | -0.1572 | 0.2826 | 0.2185 | 0.2208 | 0.1472 | 0.0736 |
| Focus | -0.1776 | -0.3040 | -0.2982 | 0.1206 | 0.0426 | -0.0574 | 0.0999 |
| Twin | 0.6098 | 0.0147 | 0.5618 | 0.0480 | 0.2687 | 0.2100 | 0.0587 |
| Swing | 0.6084 | 0.0201 | 0.5540 | 0.0544 | 0.2735 | 0.2116 | 0.0619 |
| Gentle | 0.5406 | -0.1225 | 0.3469 | 0.1936 | 0.2533 | 0.1794 | 0.0739 |
| Extended | 0.4904 | -0.0583 | 0.2745 | 0.2159 | 0.2539 | 0.1748 | 0.0791 |
| Preserve | 0.5106 | -0.1045 | 0.2792 | 0.2314 | 0.2734 | 0.2235 | 0.0499 |
| Varied | 0.5914 | -0.0507 | 0.4512 | 0.1402 | 0.2989 | 0.2021 | 0.0969 |

## Learning from falls

### Seconds 10–12

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0550 | -0.2074 | 0.2624 | 0.6381 | 0.4419 | 0.1962 | 0.7513 | 0.6659 | 0.0854 |
| Long Changing | 0.3851 | 0.3078 | 0.0773 | 0.8598 | 0.7250 | 0.1347 | 0.8633 | 0.8238 | 0.0395 |
| Lag | 0.3687 | 0.2185 | 0.1501 | 0.8286 | 0.3946 | 0.4340 | 0.0779 | 0.0689 | 0.0089 |
| Focus | -0.1259 | -0.5306 | 0.4047 | 0.8154 | -0.3379 | 1.1533 | -0.6294 | -0.6455 | 0.0161 |
| Attached | 0.3634 | 0.1756 | 0.1879 | 0.8284 | 0.4903 | 0.3380 | 0.0183 | -0.0153 | 0.0336 |
| Attached focus | 0.0322 | -0.3844 | 0.4166 | 0.7855 | -0.3175 | 1.1030 | -0.7193 | -0.7358 | 0.0165 |

### Seconds 10–20

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0841 | 0.0070 | 0.0771 | 0.6696 | 0.6250 | 0.0446 | 0.7919 | 0.7691 | 0.0229 |
| Long Changing | 0.3809 | 0.3509 | 0.0300 | 0.8780 | 0.8640 | 0.0140 | 0.8727 | 0.8673 | 0.0054 |
| Lag | 0.3086 | 0.2811 | 0.0275 | 0.8462 | 0.6807 | 0.1655 | 0.1019 | -0.0022 | 0.1041 |
| Focus | -0.1213 | -0.4362 | 0.3150 | 0.8218 | 0.2655 | 0.5563 | -0.6781 | -0.6543 | -0.0238 |
| Attached | 0.3196 | 0.2019 | 0.1177 | 0.8552 | 0.7778 | 0.0774 | -0.1154 | -0.0479 | -0.0675 |
| Attached focus | -0.0276 | -0.2784 | 0.2508 | 0.8146 | 0.2500 | 0.5646 | -0.7409 | -0.7036 | -0.0373 |

### Hidden goal and additional delay

| Method | Goal before | Goal 10–12 s | Goal 10–20 s | Goal drop | No delay | New delay | Delay cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5017 | -0.1084 | 0.5023 | -0.0006 | 0.0970 | -0.0397 | 0.1368 |
| Long Changing | 0.6204 | 0.0877 | 0.6278 | -0.0074 | 0.2968 | 0.2103 | 0.0866 |
| Lag | 0.4640 | -0.1238 | 0.3257 | 0.1383 | 0.2230 | 0.1545 | 0.0684 |
| Focus | -0.1650 | -0.2591 | -0.2511 | 0.0862 | 0.0535 | -0.0688 | 0.1224 |
| Attached | 0.4452 | -0.1297 | 0.2989 | 0.1463 | 0.1909 | 0.1378 | 0.0531 |
| Attached focus | -0.2155 | -0.2764 | -0.2681 | 0.0526 | -0.0015 | -0.0901 | 0.0886 |

## Order and restart

### Seconds 10–12

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | -0.1135 | -0.2687 | 0.1552 | 0.5550 | 0.3337 | 0.2214 | 0.7922 | 0.6945 | 0.0978 |
| Long Changing | 0.2865 | 0.2305 | 0.0560 | 0.8555 | 0.7211 | 0.1344 | 0.8007 | 0.7434 | 0.0574 |
| Lag | 0.2099 | 0.1404 | 0.0695 | 0.8235 | 0.4197 | 0.4038 | -0.1184 | -0.1537 | 0.0353 |
| Reversed | 0.3060 | 0.1966 | 0.1094 | 0.8323 | 0.5387 | 0.2936 | 0.1422 | 0.0869 | 0.0553 |
| Alternating | 0.3579 | 0.1920 | 0.1659 | 0.8416 | 0.5204 | 0.3212 | 0.1517 | 0.0805 | 0.0713 |
| Blended | 0.3540 | 0.1583 | 0.1957 | 0.8442 | 0.4101 | 0.4340 | 0.1240 | 0.0165 | 0.1075 |
| Split | 0.2235 | 0.1456 | 0.0779 | 0.8253 | 0.4931 | 0.3323 | 0.1732 | 0.1305 | 0.0428 |
| Ramped | 0.3145 | 0.1341 | 0.1805 | 0.8534 | 0.5020 | 0.3514 | 0.1430 | 0.0431 | 0.0998 |
| Matched sum | 0.3490 | 0.2072 | 0.1418 | 0.8457 | 0.5090 | 0.3367 | 0.0423 | -0.0384 | 0.0807 |

### Seconds 10–20

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | -0.0272 | -0.0335 | 0.0063 | 0.6569 | 0.6027 | 0.0543 | 0.8202 | 0.7849 | 0.0353 |
| Long Changing | 0.2796 | 0.2616 | 0.0180 | 0.8863 | 0.8643 | 0.0219 | 0.8231 | 0.8057 | 0.0174 |
| Lag | 0.2229 | 0.1919 | 0.0310 | 0.8551 | 0.7532 | 0.1020 | -0.2271 | -0.1733 | -0.0538 |
| Reversed | 0.3006 | 0.2641 | 0.0365 | 0.8582 | 0.8107 | 0.0475 | 0.0345 | 0.0355 | -0.0010 |
| Alternating | 0.3601 | 0.2626 | 0.0975 | 0.8679 | 0.7953 | 0.0726 | 0.0108 | 0.0221 | -0.0113 |
| Blended | 0.3067 | 0.2357 | 0.0710 | 0.8621 | 0.6978 | 0.1643 | 0.0557 | -0.0231 | 0.0787 |
| Split | 0.2342 | 0.2147 | 0.0195 | 0.8416 | 0.7510 | 0.0905 | 0.0491 | 0.0299 | 0.0192 |
| Ramped | 0.3440 | 0.2332 | 0.1108 | 0.8800 | 0.7762 | 0.1038 | 0.0966 | 0.0182 | 0.0785 |
| Matched sum | 0.3246 | 0.2173 | 0.1073 | 0.8707 | 0.7967 | 0.0740 | -0.0724 | -0.0569 | -0.0155 |

### Hidden goal and additional delay

| Method | Goal before | Goal 10–12 s | Goal 10–20 s | Goal drop | No delay | New delay | Delay cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5362 | -0.1178 | 0.4941 | 0.0421 | 0.0792 | -0.0622 | 0.1413 |
| Long Changing | 0.6376 | 0.0798 | 0.6157 | 0.0220 | 0.2769 | 0.2074 | 0.0695 |
| Lag | 0.4793 | -0.1730 | 0.2744 | 0.2049 | 0.1545 | 0.1114 | 0.0431 |
| Reversed | 0.4717 | -0.1220 | 0.3658 | 0.1059 | 0.2045 | 0.1401 | 0.0644 |
| Alternating | 0.4634 | -0.1251 | 0.3487 | 0.1147 | 0.1999 | 0.1548 | 0.0451 |
| Blended | 0.4786 | -0.1075 | 0.3639 | 0.1147 | 0.2118 | 0.1469 | 0.0649 |
| Split | 0.4862 | -0.1141 | 0.3782 | 0.1080 | 0.2027 | 0.1395 | 0.0633 |
| Ramped | 0.4818 | -0.1392 | 0.3243 | 0.1575 | 0.2395 | 0.1629 | 0.0766 |
| Matched sum | 0.5057 | -0.1379 | 0.3262 | 0.1794 | 0.2040 | 0.1526 | 0.0514 |

## Changing motor effects

### Seconds 10–12

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | -0.0250 | -0.2519 | 0.2269 | 0.5966 | 0.3680 | 0.2286 | 0.7507 | 0.5957 | 0.1550 |
| Long Changing | 0.2914 | 0.2543 | 0.0371 | 0.8590 | 0.7196 | 0.1394 | 0.8742 | 0.8227 | 0.0514 |
| Lag | 0.4485 | 0.2551 | 0.1934 | 0.8437 | 0.4195 | 0.4242 | 0.1156 | 0.0695 | 0.0461 |
| Rewire | 0.2434 | 0.1369 | 0.1065 | 0.8425 | 0.5656 | 0.2769 | 0.3370 | 0.1985 | 0.1384 |
| Flips | 0.3818 | 0.2871 | 0.0948 | 0.8271 | 0.6724 | 0.1548 | 0.4269 | 0.3778 | 0.0491 |
| Both changes | 0.3745 | 0.2735 | 0.1010 | 0.8252 | 0.6943 | 0.1308 | 0.4769 | 0.4125 | 0.0644 |
| Quiet | 0.3746 | 0.2233 | 0.1513 | 0.8255 | 0.4911 | 0.3344 | 0.0904 | 0.0479 | 0.0425 |
| Fixed offset | 0.3109 | 0.2195 | 0.0914 | 0.8401 | 0.4926 | 0.3475 | 0.2254 | 0.1411 | 0.0844 |
| New offset | 0.4179 | 0.1851 | 0.2328 | 0.8341 | 0.5414 | 0.2927 | 0.1369 | 0.0778 | 0.0591 |

### Seconds 10–20

| Method | Arm steady | Arm reversed | Arm cost | Tracker steady | Tracker reversed | Tracker cost | Rover steady | Rover reversed | Rover cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0745 | 0.0130 | 0.0615 | 0.6598 | 0.6138 | 0.0460 | 0.7951 | 0.7580 | 0.0371 |
| Long Changing | 0.2976 | 0.2770 | 0.0206 | 0.8865 | 0.8638 | 0.0227 | 0.8672 | 0.8533 | 0.0139 |
| Lag | 0.3623 | 0.2980 | 0.0643 | 0.8424 | 0.7314 | 0.1110 | 0.0051 | -0.0657 | 0.0708 |
| Rewire | 0.2305 | 0.1890 | 0.0415 | 0.8658 | 0.7912 | 0.0746 | 0.2527 | 0.1522 | 0.1005 |
| Flips | 0.3076 | 0.3056 | 0.0020 | 0.8644 | 0.8407 | 0.0237 | 0.4283 | 0.3882 | 0.0402 |
| Both changes | 0.3154 | 0.3231 | -0.0077 | 0.8568 | 0.8397 | 0.0171 | 0.5094 | 0.4419 | 0.0676 |
| Quiet | 0.3487 | 0.2438 | 0.1050 | 0.8493 | 0.7601 | 0.0892 | -0.0317 | -0.1181 | 0.0864 |
| Fixed offset | 0.3307 | 0.3055 | 0.0252 | 0.8697 | 0.7798 | 0.0899 | 0.0888 | 0.1434 | -0.0546 |
| New offset | 0.3651 | 0.2471 | 0.1179 | 0.8459 | 0.8037 | 0.0422 | 0.0555 | -0.0017 | 0.0572 |

### Hidden goal and additional delay

| Method | Goal before | Goal 10–12 s | Goal 10–20 s | Goal drop | No delay | New delay | Delay cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5422 | -0.1565 | 0.4817 | 0.0604 | 0.0965 | -0.0388 | 0.1354 |
| Long Changing | 0.6588 | 0.0525 | 0.5993 | 0.0595 | 0.2918 | 0.2212 | 0.0706 |
| Lag | 0.5155 | -0.1652 | 0.2740 | 0.2415 | 0.2206 | 0.1539 | 0.0668 |
| Rewire | 0.5112 | -0.1401 | 0.3718 | 0.1394 | 0.2391 | 0.1784 | 0.0607 |
| Flips | 0.4628 | -0.1505 | 0.2839 | 0.1789 | 0.2787 | 0.1848 | 0.0939 |
| Both changes | 0.5185 | -0.1651 | 0.3412 | 0.1773 | 0.2629 | 0.1669 | 0.0960 |
| Quiet | 0.5268 | -0.1308 | 0.3159 | 0.2109 | 0.2261 | 0.1630 | 0.0631 |
| Fixed offset | 0.5332 | -0.1272 | 0.3622 | 0.1710 | 0.2551 | 0.1856 | 0.0695 |
| New offset | 0.5065 | -0.1522 | 0.3273 | 0.1791 | 0.2470 | 0.1686 | 0.0784 |

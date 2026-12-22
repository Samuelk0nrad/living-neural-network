# Calibration study · visits by body, delay and goal

These tests use the same starting states for each model and let the
controller steer for itself every 80 ms. Each cell below gives
a mean reward across twelve fits with eight visits each. Larger is
better. At delay onset only the final ten seconds count.
The extra four mechanisms are excluded from the main average.

## Main seven bodies

### Ordinary

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.6441 | +0.1530 | -0.8527 | -0.1051 | +0.6752 | -0.5129 | +0.4970 |
| Slope | -0.1299 | +0.0026 | -0.8675 | -0.2052 | +0.0943 | -0.5225 | +0.1840 |
| Stop slope | +0.6249 | +0.0816 | -0.8489 | -0.0128 | +0.6672 | -0.5010 | +0.5361 |
| Matched | -0.3396 | -0.0569 | -0.8717 | -0.2884 | -0.2726 | -0.5283 | +0.1307 |
| Stop matched | +0.5539 | +0.0333 | -0.8531 | -0.0427 | +0.6202 | -0.5153 | +0.4926 |
| Stop both | +0.6304 | +0.0575 | -0.8525 | -0.0599 | +0.6748 | -0.5129 | +0.5203 |
| Anchored | -0.1243 | +0.0028 | -0.8673 | -0.1646 | +0.0421 | -0.5244 | +0.1786 |

### 40 ms

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.4331 | +0.1160 | -0.8537 | -0.2116 | +0.6136 | -0.5260 | +0.4559 |
| Slope | -0.3311 | -0.0454 | -0.8661 | -0.3095 | -0.2148 | -0.5208 | +0.0652 |
| Stop slope | +0.4421 | +0.0661 | -0.8481 | -0.1642 | +0.6042 | -0.5183 | +0.4284 |
| Matched | -0.5109 | -0.1432 | -0.8695 | -0.3699 | -0.5256 | -0.5237 | +0.0084 |
| Stop matched | +0.3416 | +0.0346 | -0.8500 | -0.1811 | +0.5437 | -0.5161 | +0.4126 |
| Stop both | +0.4305 | +0.0775 | -0.8509 | -0.1711 | +0.6041 | -0.5124 | +0.4265 |
| Anchored | -0.3428 | -0.0671 | -0.8664 | -0.3006 | -0.2399 | -0.5313 | +0.1200 |

### 60 ms

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | -0.1960 | +0.0522 | -0.8523 | -0.2465 | +0.5712 | -0.5263 | +0.4531 |
| Slope | -0.5748 | -0.1485 | -0.8642 | -0.3507 | -0.2167 | -0.5210 | +0.0884 |
| Stop slope | -0.1530 | -0.0013 | -0.8527 | -0.1966 | +0.5761 | -0.5155 | +0.4343 |
| Matched | -0.6783 | -0.2077 | -0.8695 | -0.3912 | -0.5279 | -0.5254 | +0.0640 |
| Stop matched | -0.1951 | -0.0322 | -0.8531 | -0.2184 | +0.5206 | -0.5138 | +0.3959 |
| Stop both | -0.1574 | +0.0121 | -0.8498 | -0.2050 | +0.5734 | -0.5157 | +0.4377 |
| Anchored | -0.5475 | -0.1044 | -0.8677 | -0.3354 | -0.2483 | -0.5265 | +0.0949 |

### 60 ms begins halfway

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.1082 | +0.0343 | -0.8571 | -0.3233 | +0.5761 | -0.5625 | +0.7771 |
| Slope | -0.4577 | -0.1681 | -0.8693 | -0.3991 | -0.2355 | -0.5575 | +0.4278 |
| Stop slope | +0.1665 | -0.0045 | -0.8538 | -0.2428 | +0.5876 | -0.5456 | +0.8038 |
| Matched | -0.5943 | -0.2088 | -0.8770 | -0.4741 | -0.5382 | -0.5567 | +0.3837 |
| Stop matched | +0.0610 | -0.0440 | -0.8573 | -0.2606 | +0.5267 | -0.5519 | +0.7644 |
| Stop both | +0.0932 | -0.0070 | -0.8572 | -0.2842 | +0.5829 | -0.5721 | +0.7950 |
| Anchored | -0.4502 | -0.1355 | -0.8749 | -0.4288 | -0.2304 | -0.5700 | +0.4450 |

## Additional transfer bodies

### Ordinary

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.6894 | -0.8422 | +0.6759 | -0.6020 |
| Slope | -0.8490 | -0.7140 | +0.4972 | -0.5871 |
| Stop slope | -0.6562 | -0.7885 | +0.6766 | -0.6127 |
| Matched | -0.8814 | -0.6802 | +0.4247 | -0.4856 |
| Stop matched | -0.6536 | -0.7916 | +0.6567 | -0.6272 |
| Stop both | -0.6386 | -0.8001 | +0.6798 | -0.6298 |
| Anchored | -0.8586 | -0.7684 | +0.4997 | -0.5404 |

### 40 ms

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8053 | -0.8517 | +0.6524 | -0.6121 |
| Slope | -0.8645 | -0.7249 | +0.4646 | -0.6012 |
| Stop slope | -0.7812 | -0.7804 | +0.6646 | -0.6116 |
| Matched | -0.8947 | -0.7386 | +0.3960 | -0.5471 |
| Stop matched | -0.7610 | -0.7843 | +0.6321 | -0.6396 |
| Stop both | -0.7705 | -0.7973 | +0.6611 | -0.6144 |
| Anchored | -0.8948 | -0.7698 | +0.4647 | -0.5605 |

### 60 ms

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8728 | -0.7773 | +0.6398 | -0.6603 |
| Slope | -0.8856 | -0.6908 | +0.4199 | -0.6502 |
| Stop slope | -0.8620 | -0.6944 | +0.6504 | -0.6302 |
| Matched | -0.9010 | -0.7447 | +0.3553 | -0.5999 |
| Stop matched | -0.8342 | -0.7382 | +0.6176 | -0.6490 |
| Stop both | -0.8395 | -0.7390 | +0.6471 | -0.6450 |
| Anchored | -0.8986 | -0.7856 | +0.4279 | -0.6237 |

### 60 ms begins halfway

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.7816 | -0.7965 | +0.5511 | -0.9387 |
| Slope | -0.8970 | -0.6718 | +0.3357 | -0.9114 |
| Stop slope | -0.7193 | -0.6927 | +0.5481 | -0.9427 |
| Matched | -0.9102 | -0.6458 | +0.2164 | -0.8402 |
| Stop matched | -0.7464 | -0.7638 | +0.5179 | -0.9538 |
| Stop both | -0.6966 | -0.7268 | +0.5609 | -0.9548 |
| Anchored | -0.8930 | -0.7417 | +0.3232 | -0.8816 |

## Changes in goals and motors

Feedback compares the same target under correct and mismatched
reward signals. Early and late are the first two and last ten
seconds after changing the motor wiring. Tanks after uses the
second half of the ordinary tank visit. These are separate tests.

| Training | Ring | Feedback | Reversed | Moving | Feedback on moving | Early | Late | Tanks after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.6073 | +1.0107 | +0.4152 | +0.3927 | +0.1261 | +0.2402 | +0.4889 | +0.5769 |
| Slope | +0.4651 | +0.7815 | +0.2918 | +0.2650 | +0.0612 | -0.1219 | +0.0953 | +0.3937 |
| Stop slope | +0.6231 | +1.0298 | +0.3894 | +0.3985 | +0.1251 | +0.2375 | +0.4493 | +0.5752 |
| Matched | +0.3106 | +0.5135 | +0.1619 | +0.1570 | +0.0125 | -0.2172 | -0.0248 | +0.3030 |
| Stop matched | +0.5472 | +0.9442 | +0.3077 | +0.3847 | +0.1123 | +0.2038 | +0.4196 | +0.5559 |
| Stop both | +0.6001 | +1.0073 | +0.3496 | +0.3931 | +0.1197 | +0.2368 | +0.4569 | +0.5787 |
| Anchored | +0.4368 | +0.7636 | +0.2667 | +0.2223 | +0.0321 | -0.0977 | +0.1029 | +0.3872 |

## Paired changes on each goal

Both runs start with the same generated body and the same sequence
of possible commands. On Ring the goal is a fixed distance from the
center. For Ring and Moving we score each goal twice. First give
the controller the correct feedback. Then give it feedback for
reaching the center. The first score minus the second tells us how
much the correct feedback helped. On Reversed the target changes
sign halfway through a visit. All five scores use the last ten seconds.

Each row subtracts the second score from the first within each
seed before averaging. A positive change is better. Brackets give
descriptive 95% intervals from
20,000 paired resamples of twelve training seeds. Parentheses
count fits with a higher score. These are secondary outcomes.

| Comparison | Ring | Ring feedback | Reversed | Moving | Moving feedback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slope vs Original | -0.14226 [-0.23686, -0.04470] (3) | -0.22918 [-0.37239, -0.08437] (3) | -0.12336 [-0.21837, -0.02516] (4) | -0.12774 [-0.20400, -0.05668] (2) | -0.06487 [-0.10613, -0.02628] (2) |
| Stop slope vs Original | +0.01578 [-0.00472, +0.03398] (10) | +0.01910 [-0.00022, +0.03700] (10) | -0.02582 [-0.04291, -0.00883] (4) | +0.00578 [-0.01717, +0.03207] (5) | -0.00100 [-0.02037, +0.02254] (5) |
| Matched vs Original | -0.29679 [-0.41291, -0.17953] (0) | -0.49721 [-0.68024, -0.31153] (0) | -0.25334 [-0.37691, -0.13422] (0) | -0.23574 [-0.36328, -0.11867] (0) | -0.11362 [-0.17924, -0.05488] (1) |
| Stop matched vs Original | -0.06012 [-0.08407, -0.03278] (1) | -0.06652 [-0.09017, -0.04124] (1) | -0.10753 [-0.12431, -0.08989] (0) | -0.00808 [-0.02988, +0.01774] (4) | -0.01377 [-0.03066, +0.00588] (4) |
| Stop both vs Original | -0.00726 [-0.02402, +0.01231] (4) | -0.00344 [-0.02222, +0.01630] (4) | -0.06565 [-0.08273, -0.04937] (0) | +0.00040 [-0.02421, +0.03015] (5) | -0.00642 [-0.02977, +0.01962] (4) |
| Anchored vs Original | -0.17059 [-0.27185, -0.07142] (3) | -0.24707 [-0.39709, -0.10825] (1) | -0.14854 [-0.25520, -0.04913] (3) | -0.17044 [-0.25167, -0.09082] (1) | -0.09402 [-0.15241, -0.03728] (3) |
| Stop slope vs Slope | +0.15804 [+0.05852, +0.25739] (9) | +0.24828 [+0.10662, +0.38871] (10) | +0.09754 [+0.00301, +0.18857] (8) | +0.13352 [+0.06151, +0.20801] (10) | +0.06388 [+0.02650, +0.10131] (10) |
| Stop matched vs Matched | +0.23667 [+0.11794, +0.35272] (10) | +0.43069 [+0.24544, +0.61300] (11) | +0.14581 [+0.02433, +0.26954] (7) | +0.22766 [+0.12068, +0.34116] (11) | +0.09985 [+0.04650, +0.15586] (10) |
| Stop both vs Stop matched | +0.05286 [+0.02318, +0.07841] (10) | +0.06308 [+0.03040, +0.09392] (9) | +0.04188 [+0.02050, +0.06601] (10) | +0.00848 [-0.01357, +0.03050] (7) | +0.00736 [-0.01219, +0.02694] (8) |
| Anchored vs Matched | +0.12620 [+0.00794, +0.24642] (10) | +0.25014 [+0.07312, +0.42881] (10) | +0.10480 [-0.02636, +0.23067] (10) | +0.06530 [-0.04469, +0.18643] (7) | +0.01960 [-0.03182, +0.07308] (6) |
| Stop both vs Matched | +0.28953 [+0.17289, +0.40511] (11) | +0.49377 [+0.31613, +0.66815] (12) | +0.18769 [+0.06066, +0.31863] (8) | +0.23614 [+0.12462, +0.35543] (11) | +0.10720 [+0.04593, +0.16919] (10) |

## Crashes and falls

Each cell counts planar drone crashes / cart falls / quad crashes across
96 starts for each body. A single visit can have several failures.
The last column counts both halves of the surprise-delay visit.

| Training | Ordinary | 40 ms | 60 ms | 60 ms begins halfway |
| --- | ---: | ---: | ---: | ---: |
| Original | 1191 / 1030 / 987 | 1180 / 1134 / 1009 | 1193 / 1166 / 1012 | 1191 / 1041 / 990 |
| Slope | 1256 / 1126 / 1002 | 1255 / 1231 / 1007 | 1261 / 1273 / 1010 | 1275 / 1149 / 997 |
| Stop slope | 1180 / 940 / 980 | 1179 / 1089 / 997 | 1205 / 1119 / 998 | 1191 / 985 / 982 |
| Matched | 1289 / 1221 / 1011 | 1293 / 1295 / 1024 | 1296 / 1315 / 1007 | 1299 / 1220 / 1011 |
| Stop matched | 1187 / 963 / 997 | 1193 / 1106 / 997 | 1210 / 1141 / 1005 | 1198 / 1010 / 1001 |
| Stop both | 1191 / 983 / 970 | 1192 / 1093 / 997 | 1205 / 1131 / 984 | 1195 / 1015 / 990 |
| Anchored | 1265 / 1090 / 1011 | 1264 / 1221 / 1017 | 1273 / 1261 / 1022 | 1274 / 1143 / 1014 |

[All visits](data/calibration.json) · [Follow-up results](calibration.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

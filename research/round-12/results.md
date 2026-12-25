# Paired results

[Overview](README.md) · [Study design](confirmation.md) · [Reproduction](reproduce.md)

The unit of replication is one trained network and its paired reference. We use 12 blocks, eight new starts per block, two motor delays and 20 seconds per visit. Higher mean simulator reward is better. Each of seven primary bodies has equal weight. The four additional bodies are reported separately. An empty call count means this field was outside that comparison.

We resample whole paired blocks 20,000 times for percentile intervals. Each planned family uses one-sided sign tests with Holm correction. A positive conclusion requires a positive mean and lower interval limit, ten or more positive blocks, and adjusted p below 0.05. Diagnostic intervals elsewhere have no multiplicity correction. A reward advantage alone cannot replace the installed controller.

## 1. Direct control and additional readings

[Protocol](confirmation.md). Stream requests an additional reading halfway through each 80 ms interval. Stream every packet uses the very same weights with a fixed 40 ms cadence. Single pass was trained separately. Once per cycle disables the second call on Stream.

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0376 | 0.0695 | 0.0057 | -0.0510 | 0.0745 | -0.3607 | — |
| Rank at 40 ms | -0.1316 | -0.0660 | -0.1972 | -0.1619 | -0.1133 | -0.4082 | — |
| Fit 460 | -0.0785 | -0.0109 | -0.1461 | -0.2074 | -0.0168 | -0.3763 | — |
| No commands | -0.5747 | -0.5747 | -0.5747 | -0.5543 | -0.5776 | -0.5917 | — |
| Single pass | 0.1594 | 0.1884 | 0.1303 | 0.0141 | 0.2065 | -0.0314 | — |
| Stream requests | 0.1774 | 0.2003 | 0.1545 | 0.0642 | 0.2168 | -0.0169 | 1.8514 |
| Stream every packet | 0.1899 | 0.2097 | 0.1702 | 0.0923 | 0.2245 | -0.0559 | 2.0000 |
| Once per cycle | 0.0946 | 0.1154 | 0.0739 | -0.0566 | 0.1535 | 0.0985 | 1.0000 |
| Shuffled | 0.1832 | 0.2041 | 0.1622 | 0.0827 | 0.2196 | -0.0144 | 1.8514 |
| Even | 0.1811 | 0.1963 | 0.1659 | 0.0783 | 0.2137 | -0.0300 | 1.8514 |
| Stale packet | 0.0426 | 0.0934 | -0.0081 | -0.0592 | 0.0791 | -0.1530 | 1.8514 |
| Repeat input | 0.0256 | 0.0831 | -0.0319 | -0.0754 | 0.0614 | -0.1594 | 1.8514 |
| Erase state | -0.7027 | -0.6946 | -0.7108 | -0.6408 | -0.7294 | -0.6454 | 1.8514 |

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Single pass − Rank | 0.1218 [0.0598, 0.1765] | 10/12 | 0.03857 | yes |
| Stream requests − Rank | 0.1398 [0.0790, 0.1900] | 10/12 | 0.03857 | yes |
| Stream every packet − Rank | 0.1524 [0.0936, 0.2015] | 11/12 | 0.00952 | yes |

### Does the timing of requests help?

The learned schedule must beat both controls using the same number of calls per life. Higher raw reward is better. The tests below form their own family.

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Requests − Shuffled | -0.0058 [-0.0104, -0.0008] | 3/12 | 1.00000 | no |
| Requests − Even | -0.0037 [-0.0127, 0.0042] | 6/12 | 1.00000 | no |

### By body

Rows after the first seven are the separate transfer set.

| Body | Rank | Rank at 40 ms | Fit 460 | No commands | Single pass | Stream requests | Stream every packet |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.5616 | -0.5294 | 0.1251 | -0.7361 | 0.6340 | 0.6341 | 0.6571 |
| Arm | 0.1305 | 0.1878 | -0.0068 | -0.7831 | 0.3083 | 0.3242 | 0.3415 |
| Raw drone | -0.8668 | -0.8469 | -0.8652 | -0.8214 | -0.8689 | -0.8519 | -0.8466 |
| Cartpole | -0.1195 | 0.1298 | -0.1535 | -0.1056 | 0.3473 | 0.2863 | 0.3131 |
| Tracker | 0.6367 | 0.5064 | 0.5519 | -0.4169 | 0.7478 | 0.7757 | 0.7899 |
| Quad | -0.5105 | -0.4816 | -0.5081 | -0.2690 | -0.5062 | -0.4798 | -0.4905 |
| Rover | 0.4310 | 0.1130 | 0.3070 | -0.8909 | 0.4532 | 0.5530 | 0.5652 |
| Tray | -0.7600 | -0.8124 | -0.8074 | -0.7638 | 0.2589 | 0.2932 | 0.1553 |
| Crane | -0.7751 | -0.7152 | -0.7856 | -0.7905 | -0.6114 | -0.6018 | -0.6387 |
| Tanks | 0.6759 | 0.5900 | 0.6347 | -0.1833 | 0.7798 | 0.7811 | 0.7895 |
| Wheel | -0.5837 | -0.6952 | -0.5468 | -0.6292 | -0.5529 | -0.5403 | -0.5297 |

### Failure events

Total simulator events across all starts. Multiple events within one life count separately. Each cell gives ordinary motors followed by delayed motors.

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Rank | 1003 / 1084 | 966 / 988 | 1196 / 1195 |
| Rank at 40 ms | 784 / 810 | 862 / 946 | 931 / 1059 |
| Fit 460 | 1032 / 1125 | 959 / 983 | 1196 / 1187 |
| No commands | 1033 / 1033 | 672 / 672 | 864 / 864 |
| Single pass | 552 / 612 | 963 / 971 | 1209 / 1253 |
| Stream requests | 602 / 674 | 909 / 942 | 1147 / 1201 |
| Stream every packet | 596 / 641 | 910 / 939 | 1132 / 1194 |

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Single pass | no | Raw drone | Reversal |
| Stream requests | no | none | Reversal |
| Stream every packet | no | none | Reversal |

### Changes in mechanics and goals

The motor switch changes how commands affect movement. The hidden goal switch changes the preferred position while leaving the sensors alone. Both occur ten seconds into a visit. Feedback benefits compare truthful against mismatched feedback on the same task and can exceed one.

| Intervention | Rank | Single pass | Stream requests | Stream every packet |
| --- | ---: | ---: | ---: | ---: |
| Motor reversal, first 2 s | 0.2653 | 0.3803 | 0.4949 | 0.5054 |
| Motor reversal, last 10 s | 0.4526 | 0.5759 | 0.6116 | 0.6125 |
| Unchanged motors, last 10 s | 0.5054 | 0.6275 | 0.6548 | 0.6481 |
| 60 ms delay | -0.1108 | 0.0549 | 0.1011 | 0.0934 |
| Delay added at 10 s, second half | -0.0295 | 0.1316 | 0.1681 | 0.1561 |
| Center | 0.8647 | 0.8417 | 0.8122 | 0.8175 |
| Ring | 0.6468 | 0.8193 | 0.7693 | 0.7687 |
| Benefit of ring feedback | 1.0473 | 1.2487 | 1.1827 | 1.1859 |
| Hidden goal reversal | 0.4698 | 0.3908 | 0.3022 | 0.3278 |
| Moving goal | 0.4364 | 0.4747 | 0.4701 | 0.4716 |
| Benefit of truthful moving feedback | 0.1656 | 0.2172 | 0.2437 | 0.2387 |

### Each training block

| Seed | Rank | Rank at 40 ms | Fit 460 | No commands | Single pass | Stream requests | Stream every packet |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1240 | -0.0169 | -0.1545 | -0.1205 | -0.6125 | 0.1270 | 0.1658 | 0.1918 |
| 1241 | 0.0269 | -0.1231 | -0.1270 | -0.5913 | -0.0458 | -0.0754 | -0.0484 |
| 1242 | 0.0197 | -0.2143 | -0.0913 | -0.5607 | 0.2537 | 0.2572 | 0.2686 |
| 1243 | -0.0032 | -0.1849 | -0.0842 | -0.6129 | 0.1693 | 0.1897 | 0.2000 |
| 1244 | 0.0563 | -0.1267 | -0.0462 | -0.5859 | 0.2144 | 0.2454 | 0.2647 |
| 1245 | 0.0851 | -0.0437 | -0.0377 | -0.5091 | 0.0080 | 0.0799 | 0.0975 |
| 1246 | 0.0527 | -0.1385 | -0.1155 | -0.5646 | 0.2118 | 0.2534 | 0.2460 |
| 1247 | 0.0620 | -0.1312 | -0.0553 | -0.5773 | 0.1929 | 0.2067 | 0.2214 |
| 1248 | 0.0156 | -0.1522 | -0.1183 | -0.6089 | 0.0199 | 0.0615 | 0.0626 |
| 1249 | 0.0457 | -0.1203 | -0.0406 | -0.5585 | 0.2301 | 0.2332 | 0.2487 |
| 1250 | 0.0314 | -0.1105 | -0.0625 | -0.5795 | 0.2230 | 0.2296 | 0.2486 |
| 1251 | 0.0753 | -0.0792 | -0.0431 | -0.5351 | 0.3080 | 0.2813 | 0.2778 |

## 2. Physics pretraining

[Protocol](pretraining-design.md). Direct has 6,144 goal updates. The two physics snapshots have 2,048 prediction updates followed by 4,096 and 6,144 goal updates respectively. Equal update count still allows different amounts of computation.

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.0376 | 0.0720 | 0.0031 | -0.1276 | 0.0985 | -0.0345 | — |
| Physics at equal total updates | 0.0997 | 0.1358 | 0.0637 | -0.0465 | 0.1510 | 0.0752 | — |
| Physics + equal goal practice | 0.1353 | 0.1612 | 0.1093 | -0.0176 | 0.1914 | 0.1088 | — |

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Physics at equal total updates − Direct | 0.0622 [0.0222, 0.1063] | 9/12 | 0.07300 | no |
| Physics + equal goal practice − Direct | 0.0977 [0.0558, 0.1444] | 12/12 | 0.00049 | yes |

### By body

Rows after the first seven are the separate transfer set.

| Body | Direct | Physics at equal total updates | Physics + equal goal practice |
| --- | ---: | ---: | ---: |
| Polar | 0.5550 | 0.7161 | 0.7575 |
| Arm | 0.1750 | 0.0653 | 0.1285 |
| Raw drone | -0.8706 | -0.8690 | -0.8671 |
| Cartpole | -0.1166 | 0.1186 | 0.1229 |
| Tracker | 0.7196 | 0.8151 | 0.8612 |
| Quad | -0.5133 | -0.5145 | -0.5132 |
| Rover | 0.3140 | 0.3667 | 0.4573 |
| Tray | 0.1310 | 0.5159 | 0.6556 |
| Crane | -0.4931 | -0.4985 | -0.5689 |
| Tanks | 0.7348 | 0.7783 | 0.8338 |
| Wheel | -0.5107 | -0.4948 | -0.4852 |

### Failure events

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Direct | 1004 / 1059 | 953 / 973 | 1189 / 1235 |
| Physics at equal total updates | 714 / 893 | 975 / 982 | 1196 / 1208 |
| Physics + equal goal practice | 778 / 825 | 970 / 986 | 1205 / 1203 |

### Each training block

| Seed | Direct | Physics at equal total updates | Physics + equal goal practice |
| --- | ---: | ---: | ---: |
| 1240 | 0.0221 | 0.0684 | 0.1253 |
| 1241 | -0.0642 | 0.1382 | 0.1821 |
| 1242 | 0.1380 | 0.1298 | 0.2089 |
| 1243 | -0.0072 | 0.1126 | 0.1348 |
| 1244 | 0.0648 | 0.1181 | 0.1440 |
| 1245 | -0.1060 | 0.0926 | 0.1481 |
| 1246 | 0.1312 | 0.0770 | 0.1511 |
| 1247 | 0.0638 | 0.0944 | 0.0791 |
| 1248 | 0.0166 | 0.0952 | 0.1526 |
| 1249 | 0.1082 | 0.0985 | 0.1283 |
| 1250 | 0.0578 | 0.1013 | 0.0900 |
| 1251 | 0.0256 | 0.0707 | 0.0791 |

## 3. Physics followed by online practice

[Protocol](online-design.md). Both networks receive 6,144 goal updates plus 3,072 online practice updates. Physics first also has 2,048 initial prediction updates. Direct and Physics first use every packet. Physics with requests uses the same weights as Physics first. The replay controls marked Physics use its request counts.

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0395 | 0.0755 | 0.0034 | -0.0529 | 0.0748 | -0.3636 | — |
| Direct | 0.1397 | 0.1664 | 0.1130 | 0.0200 | 0.1860 | -0.0928 | 2.0000 |
| Physics first | 0.2570 | 0.2691 | 0.2449 | 0.1695 | 0.2867 | 0.0194 | 2.0000 |
| Physics with requests | 0.2495 | 0.2687 | 0.2303 | 0.1509 | 0.2819 | 0.0327 | 1.9223 |
| Physics once | 0.1597 | 0.1839 | 0.1355 | -0.0042 | 0.2218 | 0.1245 | 1.0000 |
| Physics shuffled | 0.2556 | 0.2636 | 0.2475 | 0.1605 | 0.2869 | 0.0283 | 1.9223 |
| Physics even | 0.2438 | 0.2536 | 0.2340 | 0.1453 | 0.2789 | 0.0345 | 1.9223 |
| Physics stale | 0.1552 | 0.1883 | 0.1222 | 0.0337 | 0.1950 | -0.0655 | 1.9223 |
| Direct with requests | 0.1460 | 0.1724 | 0.1195 | 0.0125 | 0.1947 | -0.0606 | 1.8295 |
| Direct once | 0.0435 | 0.0607 | 0.0264 | -0.1184 | 0.1109 | 0.1008 | 1.0000 |
| Direct shuffled | 0.1363 | 0.1615 | 0.1110 | 0.0091 | 0.1848 | -0.0738 | 1.8295 |
| Direct even | 0.1405 | 0.1638 | 0.1173 | 0.0101 | 0.1894 | -0.0699 | 1.8295 |
| Direct stale | -0.0118 | 0.0514 | -0.0750 | -0.1200 | 0.0221 | -0.1828 | 1.8295 |

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Direct − Rank | 0.1002 [0.0309, 0.1603] | 9/12 | 0.07300 | no |
| Physics first − Rank | 0.2175 [0.2021, 0.2334] | 12/12 | 0.00098 | yes |
| Physics with requests − Rank | 0.2100 [0.1907, 0.2283] | 12/12 | 0.00098 | yes |
| Physics − Direct | 0.1173 [0.0522, 0.1939] | 12/12 | 0.00098 | yes |

### Does the timing of requests help?

The learned schedule must beat both controls using the same number of calls per life. Higher raw reward is better. The tests below form their own family.

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Requests − Shuffled | -0.0061 [-0.0150, 0.0024] | 3/12 | 0.98071 | no |
| Requests − Even | 0.0057 [-0.0070, 0.0187] | 8/12 | 0.38770 | no |

### By body

Rows after the first seven are the separate transfer set.

| Body | Rank | Direct | Physics first | Physics with requests |
| --- | ---: | ---: | ---: | ---: |
| Polar | 0.5468 | 0.6214 | 0.7473 | 0.7715 |
| Arm | 0.1414 | 0.3052 | 0.3368 | 0.3233 |
| Raw drone | -0.8637 | -0.8493 | -0.8257 | -0.8333 |
| Cartpole | -0.1062 | 0.2666 | 0.4999 | 0.4747 |
| Tracker | 0.6422 | 0.7573 | 0.8443 | 0.8459 |
| Quad | -0.5231 | -0.4807 | -0.4694 | -0.4635 |
| Rover | 0.4388 | 0.3574 | 0.6659 | 0.6278 |
| Tray | -0.7471 | 0.0155 | 0.4483 | 0.5225 |
| Crane | -0.8171 | -0.6262 | -0.6898 | -0.7080 |
| Tanks | 0.6755 | 0.7472 | 0.8060 | 0.7995 |
| Wheel | -0.5658 | -0.5077 | -0.4871 | -0.4831 |

### Failure events

Total simulator events across all starts. Multiple events within one life count separately. Each cell gives ordinary motors followed by delayed motors.

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Rank | 986 / 1064 | 973 / 1000 | 1171 / 1197 |
| Direct | 619 / 704 | 903 / 930 | 1097 / 1152 |
| Physics first | 424 / 447 | 867 / 889 | 1010 / 1071 |
| Physics with requests | 435 / 485 | 844 / 895 | 1041 / 1111 |

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Direct | no | none | Reversal |
| Physics first | no | none | Reversal |
| Physics with requests | no | none | Reversal |

### Changes in mechanics and goals

The motor switch changes how commands affect movement. The hidden goal switch changes the preferred position while leaving the sensors alone. Both occur ten seconds into a visit. Feedback benefits compare truthful against mismatched feedback on the same task and can exceed one.

| Intervention | Rank | Direct | Physics first | Physics with requests |
| --- | ---: | ---: | ---: | ---: |
| Motor reversal, first 2 s | 0.2902 | 0.3625 | 0.5640 | 0.5615 |
| Motor reversal, last 10 s | 0.4735 | 0.5254 | 0.6619 | 0.6791 |
| Unchanged motors, last 10 s | 0.5121 | 0.5753 | 0.6809 | 0.6986 |
| 60 ms delay | -0.1030 | 0.0393 | 0.1941 | 0.1787 |
| Delay added at 10 s, second half | -0.0262 | 0.1490 | 0.2386 | 0.2360 |
| Center | 0.8645 | 0.7796 | 0.8866 | 0.9087 |
| Ring | 0.6541 | 0.7521 | 0.7869 | 0.7815 |
| Benefit of ring feedback | 1.0557 | 1.1502 | 1.2585 | 1.2657 |
| Hidden goal reversal | 0.4884 | 0.3422 | 0.1949 | 0.1955 |
| Moving goal | 0.4373 | 0.4887 | 0.4707 | 0.4744 |
| Benefit of truthful moving feedback | 0.1652 | 0.2753 | 0.1957 | 0.2038 |

### Each training block

| Seed | Rank | Direct | Physics first | Physics with requests |
| --- | ---: | ---: | ---: | ---: |
| 1240 | 0.0105 | 0.1827 | 0.1937 | 0.2185 |
| 1241 | 0.0068 | -0.0818 | 0.2633 | 0.2127 |
| 1242 | 0.0428 | 0.2492 | 0.3016 | 0.3029 |
| 1243 | 0.0087 | 0.2009 | 0.2214 | 0.2365 |
| 1244 | 0.0791 | 0.2169 | 0.2635 | 0.2240 |
| 1245 | 0.0172 | -0.1196 | 0.2694 | 0.2702 |
| 1246 | 0.0526 | 0.1928 | 0.2681 | 0.2642 |
| 1247 | 0.0551 | 0.1848 | 0.2875 | 0.2738 |
| 1248 | 0.0563 | -0.0011 | 0.2379 | 0.2436 |
| 1249 | 0.0593 | 0.2552 | 0.2892 | 0.2583 |
| 1250 | 0.0443 | 0.2108 | 0.2307 | 0.2032 |
| 1251 | 0.0408 | 0.1857 | 0.2577 | 0.2861 |

## What varies across bodies?

The average gain against Rank after physics and online practice is reported again with each primary body omitted in turn. These descriptive differences help identify a result dominated by a single body.

| Body | Gain on body | Gain without this body |
| --- | ---: | ---: |
| Polar | 0.2005 [0.1673, 0.2341] | 0.2204 [0.2063, 0.2350] |
| Arm | 0.1953 [0.1361, 0.2487] | 0.2212 [0.2014, 0.2413] |
| Raw drone | 0.0379 [0.0231, 0.0531] | 0.2475 [0.2297, 0.2661] |
| Cartpole | 0.6061 [0.5433, 0.6693] | 0.1528 [0.1403, 0.1655] |
| Tracker | 0.2020 [0.1907, 0.2134] | 0.2201 [0.2028, 0.2378] |
| Quad | 0.0537 [0.0423, 0.0640] | 0.2448 [0.2271, 0.2634] |
| Rover | 0.2271 [0.1916, 0.2645] | 0.2159 [0.2010, 0.2306] |

## 4. Learning the value of the next reading

[Protocol](allocation-design.md). Sixteen new starts per block. AQ uses the same network and physics pretraining. It learns the value of requesting another reading from paired training outcomes. The earlier physics continuation supplies the three comparison rows marked Earlier. The imposed schedule has access to offline information unavailable during deployment.

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AQ requests | 0.2089 | 0.2217 | 0.1960 | 0.1187 | 0.2448 | 0.0399 | 1.5060 |
| Shuffled | 0.1937 | 0.2071 | 0.1802 | 0.0980 | 0.2295 | 0.0480 | 1.5060 |
| Even | 0.1969 | 0.2181 | 0.1757 | 0.0994 | 0.2327 | 0.0474 | 1.5060 |
| Once per cycle | 0.1508 | 0.1660 | 0.1357 | 0.0131 | 0.2040 | 0.0879 | 1.0000 |
| AQ every packet | 0.2022 | 0.2255 | 0.1788 | 0.1431 | 0.2221 | -0.0439 | 2.0000 |
| Stale packet | 0.1364 | 0.1696 | 0.1032 | 0.0133 | 0.1853 | -0.0224 | 1.5060 |
| Repeat input | 0.1329 | 0.1634 | 0.1025 | 0.0094 | 0.1808 | -0.0181 | 1.5060 |
| Erase state | -0.6349 | -0.6105 | -0.6592 | -0.6213 | -0.6341 | -0.5407 | 1.5060 |
| Earlier requests | 0.2441 | 0.2525 | 0.2357 | 0.1449 | 0.2812 | 0.0207 | 1.9219 |
| Earlier every packet | 0.2528 | 0.2644 | 0.2412 | 0.1657 | 0.2832 | -0.0056 | 2.0000 |
| Earlier weights on AQ schedule | 0.2265 | 0.2491 | 0.2039 | 0.1089 | 0.2717 | 0.0680 | 1.5060 |

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Requests − Shuffled | 0.0152 [0.0107, 0.0198] | 12/12 | 0.00049 | yes |
| Requests − Even | 0.0120 [0.0067, 0.0171] | 11/12 | 0.00317 | yes |

| Motor lag | Requests − shuffled | Requests − even |
| --- | ---: | ---: |
| 0 | 0.0146 [0.0063, 0.0236] | 0.0037 [-0.0041, 0.0115] |
| 40 | 0.0158 [0.0044, 0.0244] | 0.0204 [0.0127, 0.0276] |

| Body | AQ requests | Shuffled | Even | AQ every packet | Earlier requests | Earlier every packet | Earlier weights on AQ schedule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7032 | 0.7070 | 0.7159 | 0.6233 | 0.7392 | 0.7350 | 0.7641 |
| Arm | 0.3227 | 0.2955 | 0.2935 | 0.3059 | 0.3278 | 0.3279 | 0.3031 |
| Raw drone | -0.8273 | -0.8346 | -0.8339 | -0.8130 | -0.8167 | -0.8137 | -0.8330 |
| Cartpole | 0.3708 | 0.3244 | 0.3230 | 0.3808 | 0.4662 | 0.4906 | 0.3748 |
| Tracker | 0.8210 | 0.8089 | 0.8018 | 0.7900 | 0.8467 | 0.8493 | 0.8563 |
| Quad | -0.4829 | -0.4917 | -0.4826 | -0.4721 | -0.4703 | -0.4614 | -0.4803 |
| Rover | 0.5547 | 0.5460 | 0.5604 | 0.6003 | 0.6155 | 0.6417 | 0.6002 |
| Tray | 0.5135 | 0.5591 | 0.5587 | 0.1793 | 0.4549 | 0.3819 | 0.6575 |
| Crane | -0.6539 | -0.6542 | -0.6681 | -0.6175 | -0.6766 | -0.6979 | -0.7000 |
| Tanks | 0.7949 | 0.7891 | 0.7869 | 0.7641 | 0.8118 | 0.8057 | 0.8231 |
| Wheel | -0.4949 | -0.5019 | -0.4877 | -0.5016 | -0.5074 | -0.5121 | -0.5085 |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| AQ requests | 1055 / 1185 | 1780 / 1857 | 2122 / 2241 |
| Shuffled | 1143 / 1264 | 1815 / 1875 | 2161 / 2258 |
| Even | 1160 / 1272 | 1801 / 1876 | 2127 / 2219 |
| AQ every packet | 1091 / 1131 | 1718 / 1849 | 1915 / 2106 |
| Earlier requests | 918 / 949 | 1747 / 1820 | 2029 / 2187 |
| Earlier every packet | 883 / 908 | 1691 / 1797 | 1985 / 2155 |
| Earlier weights on AQ schedule | 1014 / 1213 | 1768 / 1861 | 2193 / 2296 |

| Seed | AQ requests | Shuffled | Even | AQ every packet | Earlier requests | Earlier every packet | Earlier weights on AQ schedule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1240 | 0.1727 | 0.1692 | 0.1629 | 0.1634 | 0.2376 | 0.2518 | 0.2284 |
| 1241 | 0.2257 | 0.2093 | 0.2061 | 0.2266 | 0.2575 | 0.2811 | 0.2286 |
| 1242 | 0.2348 | 0.2108 | 0.2254 | 0.2313 | 0.2785 | 0.2734 | 0.2514 |
| 1243 | 0.2137 | 0.1912 | 0.2012 | 0.2078 | 0.2426 | 0.2330 | 0.2405 |
| 1244 | 0.1901 | 0.1724 | 0.1747 | 0.1559 | 0.2214 | 0.2220 | 0.2243 |
| 1245 | 0.1875 | 0.1668 | 0.1812 | 0.1758 | 0.1922 | 0.2121 | 0.1823 |
| 1246 | 0.2523 | 0.2261 | 0.2378 | 0.2391 | 0.2923 | 0.3091 | 0.2599 |
| 1247 | 0.2406 | 0.2168 | 0.2165 | 0.2388 | 0.2553 | 0.2693 | 0.2444 |
| 1248 | 0.2108 | 0.2032 | 0.2075 | 0.2162 | 0.2539 | 0.2539 | 0.2304 |
| 1249 | 0.1906 | 0.1840 | 0.1815 | 0.1752 | 0.2364 | 0.2491 | 0.2099 |
| 1250 | 0.1834 | 0.1760 | 0.1550 | 0.1653 | 0.2122 | 0.2151 | 0.2046 |
| 1251 | 0.2044 | 0.1979 | 0.2126 | 0.2306 | 0.2492 | 0.2633 | 0.2127 |

### Preserving the population schedule

Could a preference for spending calls early explain a gain? In this additional diagnostic we keep both each life's total and the number of calls at each instant across the 16 matched starts. The three random tapes move 45.65% of decisions. Their average score is 0.2039. The original schedule minus the reassigned schedules is 0.0049 [-0.0011, 0.0101]. Differences can reflect clustering within a life as well as situational awareness.

| Cycles after reset | Fraction of optional calls used |
| --- | ---: |
| 1–4 | 0.6800 |
| 5–16 | 0.6352 |
| 17–64 | 0.5104 |
| 65–250 | 0.4928 |

### Is a request useful at this particular instant?

For each original decision history we compare a grant with a denial, with or without a fresh measurement. Only the current request changes. Later calls can get fresh measurements again. The [individual request test](request-design.md) uses 22 instants, oversampling early decisions. Scores here are sums over four 80 ms cycles, including a fee of 0.005 per optional call.

| Training | Granted call | Mean net value | Positive fraction | Weighted order | Within instant [95% interval] | Removing life and time averages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Estimate call benefit | Measurement | 0.009267 | 0.3369 | 0.5921 | 0.001165 [0.000989, 0.001369] | 0.001066 [0.000905, 0.001250] |
| Estimate call benefit | No measurement | -0.003229 | 0.2776 | 0.5318 | 0.000447 [0.000240, 0.000663] | 0.000429 [0.000239, 0.000628] |
| Train through trajectory | Measurement | 0.011844 | 0.3546 | 0.5327 | 0.000080 [0.000030, 0.000137] | 0.000046 [0.000004, 0.000096] |
| Train through trajectory | No measurement | 0.000056 | 0.2981 | 0.5110 | 0.000033 [0.000003, 0.000063] | 0.000023 [-0.000005, 0.000052] |

Within each block, body, delay and instant, compare the actual request probabilities with permuting those probabilities over lives. A positive advantage means allocating calls to these particular histories helps on average at that decision. The last column also removes each life’s average deviation. All intervals resample paired training blocks. These overlapping interventions cannot be added to predict a whole visit.

The same number of calls can be better placed but still cost more than they earn. Compare the expected benefit of sampling the network’s request with denying or granting that one call outright. Later decisions remain free in every case.

| Training | Granted call | Requests − deny [95% interval] | Requests − grant [95% interval] |
| --- | ---: | ---: | ---: |
| Estimate call benefit | Measurement | 0.007205 [0.006431, 0.008044] | -0.002062 [-0.002369, -0.001693] |
| Estimate call benefit | No measurement | -0.000953 [-0.001985, -0.000060] | 0.002276 [0.001871, 0.002763] |
| Train through trajectory | Measurement | 0.010553 [0.009406, 0.011760] | -0.001291 [-0.001461, -0.001129] |
| Train through trajectory | No measurement | 0.000334 [-0.000737, 0.001451] | 0.000278 [0.000045, 0.000521] |

| Training | Granted call | 0 ms advantage | 40 ms advantage |
| --- | ---: | ---: | ---: |
| Estimate call benefit | Measurement | 0.001191 [0.000944, 0.001463] | 0.001139 [0.000980, 0.001327] |
| Estimate call benefit | No measurement | 0.000487 [0.000247, 0.000741] | 0.000407 [0.000213, 0.000600] |
| Train through trajectory | Measurement | 0.000073 [0.000016, 0.000136] | 0.000087 [0.000037, 0.000143] |
| Train through trajectory | No measurement | 0.000026 [-0.000011, 0.000065] | 0.000040 [0.000004, 0.000074] |

Only the benefit objective predicts a gain in reward units. Its mean prediction was 0.004307. Compare absolute error with predicting zero or the fee alone. The 80% mixture changes the current grant only.

| First grant | Measured net gain | Bias | Absolute error | Always zero | Fee only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Measurement | 0.009267 | -0.004960 | 0.038618 | 0.036170 | 0.035132 |
| No measurement | -0.003229 | 0.007536 | 0.041876 | 0.038561 | 0.036866 |
| 80% fresh | 0.006768 | -0.002461 | 0.037552 | 0.034861 | 0.033676 |

Training used squared error. It gives more weight to occasional large consequences. A useful ordering of requests can still come with inaccurate estimates of their size.

| First grant | Mean squared error | Always zero | Fee only |
| --- | ---: | ---: | ---: |
| Measurement | 0.0091343 | 0.0094346 | 0.0095523 |
| No measurement | 0.0110769 | 0.0109243 | 0.0109170 |
| 80% fresh | 0.0083053 | 0.0085151 | 0.0086078 |

## 5. Learning from a hidden goal

[Protocol](utility-design.md). Twelve entirely new training blocks, seeds 201260–201271. Parent follows the physics-first online schedule. Four equal continuations change only the distribution of rewarded goals. Visible always has zero hidden displacement. Fixed and Changing give 60% of lives a hidden displacement. Changing replaces it once. Mixed uses the same replacement with 20% exposure. All five use every 40 ms packet. Rank uses 80 ms.

### Hidden reversal in four families

A new preference appears at ten seconds. Both arms are scored on it. Old feedback continues to describe how well the controller would have done with its previous goal.

| Policy | Before | Next 2 s | With old feedback | Final 10 s | With old feedback | Benefit over 10 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5308 | -0.0973 | -0.5425 | 0.4892 | -0.5348 | 1.0240 |
| Parent | 0.2914 | -0.2213 | -0.4353 | 0.1892 | -0.4410 | 0.6302 |
| Visible | 0.3715 | -0.2434 | -0.4754 | 0.2392 | -0.4744 | 0.7136 |
| Fixed | 0.7042 | -0.3543 | -0.6005 | 0.4685 | -0.5968 | 1.0653 |
| Changing | 0.6289 | 0.0359 | -0.5457 | 0.5900 | -0.5446 | 1.1346 |
| Mixed | 0.5378 | -0.1263 | -0.5203 | 0.4735 | -0.5247 | 0.9982 |

### Independent continuous redraw on cables

Each block uses 256 new cables with five sensors and three motors. The new preference is independent of the old one.

| Policy | Before | Next 2 s | With old feedback | Final 10 s | With old feedback | Benefit over 10 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.5224 | 0.2508 | 0.0559 | 0.5140 | 0.0459 | 0.4681 |
| Visible | 0.6012 | 0.2568 | 0.0391 | 0.5870 | 0.0311 | 0.5560 |
| Fixed | 0.8387 | 0.3197 | -0.0146 | 0.7900 | -0.0149 | 0.8048 |
| Changing | 0.7924 | 0.5139 | 0.0154 | 0.8279 | 0.0151 | 0.8128 |
| Mixed | 0.7314 | 0.3936 | 0.0198 | 0.7410 | 0.0187 | 0.7223 |

### Planned comparisons

All six use the final ten seconds. Advantage means the benefit of truthful over stale feedback in the reversal test. Each interval resamples training runs, preserving the physical starts and all worlds.

| Measure | Comparison | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reversal | Changing − Visible | 0.3508 [0.3165, 0.3886] | 12 | 0.001465 | yes |
| Reversal | Changing − Fixed | 0.1214 [0.0773, 0.1709] | 12 | 0.001465 | yes |
| Reversal | Changing − Rank | 0.1008 [0.0659, 0.1360] | 12 | 0.001465 | yes |
| Reversal | Mixed − Visible | 0.2344 [0.1977, 0.2782] | 12 | 0.001465 | yes |
| Advantage | Changing − Visible | 0.4210 [0.3692, 0.4730] | 12 | 0.001465 | yes |
| Cable | Changing − Visible | 0.2409 [0.2166, 0.2656] | 12 | 0.001465 | yes |

### Native control and failures

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0465 | 0.0800 | 0.0131 | -0.0333 | 0.0800 | -0.3797 | — |
| Parent | 0.2510 | 0.2675 | 0.2346 | 0.1713 | 0.2814 | -0.0117 | — |
| Visible | 0.2756 | 0.2951 | 0.2561 | 0.1855 | 0.3065 | 0.0271 | — |
| Fixed | 0.2254 | 0.2466 | 0.2042 | 0.1338 | 0.2585 | -0.0838 | — |
| Changing | 0.2276 | 0.2549 | 0.2004 | 0.1415 | 0.2583 | -0.0414 | — |
| Mixed | 0.2703 | 0.2949 | 0.2457 | 0.1796 | 0.3054 | 0.0152 | — |

Differences below are descriptive. All include the two motor lags and all seven primary bodies.

| Policy | Difference from Parent | Difference from Visible | Difference from Rank |
| --- | ---: | ---: | ---: |
| Visible | 0.0246 [0.0095, 0.0399] | — | 0.2291 [0.2186, 0.2405] |
| Fixed | -0.0257 [-0.0399, -0.0088] | -0.0503 [-0.0614, -0.0396] | 0.1788 [0.1632, 0.1930] |
| Changing | -0.0234 [-0.0371, -0.0079] | -0.0480 [-0.0618, -0.0337] | 0.1811 [0.1624, 0.1990] |
| Mixed | 0.0193 [0.0064, 0.0338] | -0.0053 [-0.0152, 0.0037] | 0.2238 [0.2120, 0.2348] |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Rank | 1016 / 1082 | 947 / 996 | 1187 / 1173 |
| Parent | 450 / 501 | 864 / 887 | 1023 / 1090 |
| Visible | 352 / 407 | 850 / 909 | 1025 / 1095 |
| Fixed | 506 / 533 | 839 / 909 | 1003 / 1082 |
| Changing | 448 / 527 | 829 / 907 | 1008 / 1075 |
| Mixed | 419 / 463 | 851 / 910 | 1034 / 1109 |

### Historical controller checks

As a retrospective check, compare ordinary control against Rank across all five learned policies, including the parent. Adjust these five comparisons together. The six planned comparisons above remain a separate family. A reward gain also has to survive the protected outcomes below and the [fixed-file comparison](installed.md).

| Difference | Gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Parent − Rank | 0.2045 [0.1846, 0.2234] | 12/12 | 0.00122 | yes |
| Visible − Rank | 0.2291 [0.2186, 0.2405] | 12/12 | 0.00122 | yes |
| Fixed − Rank | 0.1788 [0.1632, 0.1930] | 12/12 | 0.00122 | yes |
| Changing − Rank | 0.1811 [0.1624, 0.1990] | 12/12 | 0.00122 | yes |
| Mixed − Rank | 0.2238 [0.2120, 0.2348] | 12/12 | 0.00122 | yes |

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Parent | no | none | Reversal |
| Visible | no | none | Reversal |
| Fixed | yes | none | none |
| Changing | yes | none | none |
| Mixed | yes | none | none |

| Intervention | Rank | Parent | Visible | Fixed | Changing | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motor reversal, first 2 s | 0.2793 | 0.5759 | 0.6141 | 0.4675 | 0.5036 | 0.6187 |
| Motor reversal, last 10 s | 0.4873 | 0.6798 | 0.7006 | 0.6125 | 0.6624 | 0.7134 |
| Unchanged motors, last 10 s | 0.5245 | 0.7176 | 0.7307 | 0.6811 | 0.6924 | 0.7555 |
| 60 ms delay | -0.0971 | 0.1774 | 0.2037 | 0.1498 | 0.1438 | 0.1885 |
| Delay added at 10 s, second half | -0.0491 | 0.2331 | 0.2676 | 0.2267 | 0.2108 | 0.2522 |
| Center | 0.8471 | 0.8808 | 0.9177 | 0.9152 | 0.9040 | 0.9071 |
| Ring | 0.6501 | 0.7927 | 0.8314 | 0.9509 | 0.9203 | 0.8760 |
| Benefit of ring feedback | 1.0269 | 1.2561 | 1.3297 | 1.4440 | 1.4051 | 1.3651 |
| Hidden goal reversal | 0.4892 | 0.1892 | 0.2392 | 0.4685 | 0.5900 | 0.4735 |
| Moving goal | 0.4341 | 0.4616 | 0.4854 | 0.5949 | 0.7551 | 0.6549 |
| Benefit of truthful moving feedback | 0.1632 | 0.1876 | 0.2159 | 0.3237 | 0.4832 | 0.3839 |

| Body | Rank | Parent | Visible | Fixed | Changing | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.5447 | 0.7536 | 0.7820 | 0.7214 | 0.7273 | 0.7796 |
| Arm | 0.1391 | 0.3363 | 0.3546 | 0.3307 | 0.3426 | 0.4016 |
| Raw drone | -0.8583 | -0.8310 | -0.8272 | -0.8214 | -0.8283 | -0.8247 |
| Cartpole | -0.1227 | 0.4614 | 0.5602 | 0.4115 | 0.4504 | 0.4950 |
| Tracker | 0.6464 | 0.8633 | 0.8721 | 0.8446 | 0.8398 | 0.8685 |
| Quad | -0.5214 | -0.4681 | -0.4709 | -0.4761 | -0.4694 | -0.4699 |
| Rover | 0.4981 | 0.6417 | 0.6586 | 0.5667 | 0.5308 | 0.6420 |
| Tray | -0.7755 | 0.3576 | 0.4946 | 0.0989 | 0.2491 | 0.4502 |
| Crane | -0.8253 | -0.6930 | -0.6779 | -0.6586 | -0.6556 | -0.6581 |
| Tanks | 0.6706 | 0.7987 | 0.8142 | 0.7903 | 0.7889 | 0.8041 |
| Wheel | -0.5885 | -0.5100 | -0.5223 | -0.5657 | -0.5482 | -0.5352 |

| Seed | Rank | Parent | Visible | Fixed | Changing | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 201260 | 0.0439 | 0.2919 | 0.2625 | 0.2408 | 0.2656 | 0.2814 |
| 201261 | 0.0560 | 0.2379 | 0.2784 | 0.2305 | 0.2018 | 0.2360 |
| 201262 | 0.0627 | 0.3125 | 0.3128 | 0.2623 | 0.2819 | 0.3036 |
| 201263 | 0.0507 | 0.2925 | 0.3235 | 0.2553 | 0.2683 | 0.3039 |
| 201264 | 0.0521 | 0.2278 | 0.2943 | 0.2733 | 0.2678 | 0.2733 |
| 201265 | 0.0530 | 0.2738 | 0.2921 | 0.2363 | 0.2291 | 0.2865 |
| 201266 | 0.0175 | 0.2019 | 0.2258 | 0.1930 | 0.1834 | 0.2273 |
| 201267 | 0.0220 | 0.2381 | 0.2521 | 0.1731 | 0.1742 | 0.2717 |
| 201268 | 0.0549 | 0.1863 | 0.2604 | 0.1757 | 0.1742 | 0.2645 |
| 201269 | 0.0646 | 0.2695 | 0.2803 | 0.2445 | 0.2238 | 0.2823 |
| 201270 | 0.0493 | 0.2722 | 0.2878 | 0.2365 | 0.2460 | 0.2762 |
| 201271 | 0.0319 | 0.2079 | 0.2375 | 0.1830 | 0.2150 | 0.2369 |

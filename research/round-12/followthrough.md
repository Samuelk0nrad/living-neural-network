# What does extra computation buy with the same weights?

[Protocol](followthrough-design.md) · [Scaling](scaling.md) · [Action effects](consequences.md)

The first call always sends a motor command. The simulator advances for 40 ms. Once holds the command for another 40 ms. Private lets the same network update its state and motor output using only the information it already had. Fresh grants the same additional computation and also delivers the latest sensor readings and reward. The three policies experience the same physical time. The trajectory can change after the first command.

The first difference measures the extra update, including an opportunity to change the motor before another reading. The second isolates the value of a fresh packet at that update. A model trained with a packet on every call may handle withheld readings poorly. These measurements do not identify an internal planning algorithm.

Intervals are descriptive paired bootstrap intervals over training runs. Repeated parents and physical starts are shared between sections. Do not pool them as independent measurements.

## Training duration and model size

8 training runs per row. The same file is used for all three schedules within each row and run.

| Method | Once | Private | Fresh | Private − once [95% interval] | Improved runs | Fresh − private [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.1484 | 0.1359 | 0.2543 | -0.0125 [-0.0358, 0.0079] | 3 | 0.1184 [0.0988, 0.1409] |
| Longer · 4× training | 0.1807 | 0.1786 | 0.2862 | -0.0021 [-0.0343, 0.0267] | 5 | 0.1076 [0.0918, 0.1221] |
| Wider · 256 | 0.1550 | 0.0583 | 0.2360 | -0.0967 [-0.1598, -0.0371] | 2 | 0.1777 [0.1246, 0.2389] |
| Keep forecasting | 0.1448 | 0.1042 | 0.2254 | -0.0406 [-0.0832, -0.0022] | 3 | 0.1212 [0.0960, 0.1471] |
| Wider + longer | 0.2132 | 0.0616 | 0.2031 | -0.1516 [-0.2097, -0.1096] | 0 | 0.1416 [0.1107, 0.1762] |

### Timing and failures

Counts are total events at 0 and 40 ms motor delay respectively. A visit can contain several events. Power is the mean squared motor output.

| Method | Calls | 0 ms | 40 ms | Power | Cart and pole | Quad | Raw drone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Once per cycle | 0.1768 | 0.1200 | 0.3913 | 471 / 558 | 639 / 653 | 815 / 837 |
| Baseline | Private | 0.1724 | 0.0994 | 0.3769 | 362 / 445 | 620 / 657 | 738 / 777 |
| Baseline | Fresh | 0.2652 | 0.2434 | 0.3032 | 291 / 293 | 568 / 612 | 682 / 733 |
| Longer · 4× training | Once per cycle | 0.1824 | 0.1790 | 0.4106 | 572 / 506 | 612 / 633 | 792 / 808 |
| Longer · 4× training | Private | 0.2086 | 0.1486 | 0.4215 | 335 / 394 | 638 / 652 | 766 / 796 |
| Longer · 4× training | Fresh | 0.3073 | 0.2651 | 0.3282 | 238 / 245 | 583 / 596 | 687 / 719 |
| Wider · 256 | Once per cycle | 0.1780 | 0.1320 | 0.4033 | 480 / 575 | 672 / 678 | 813 / 827 |
| Wider · 256 | Private | 0.0940 | 0.0225 | 0.4417 | 410 / 471 | 658 / 671 | 727 / 796 |
| Wider · 256 | Fresh | 0.2600 | 0.2119 | 0.3706 | 311 / 340 | 603 / 626 | 665 / 731 |
| Keep forecasting | Once per cycle | 0.1679 | 0.1218 | 0.3919 | 479 / 535 | 641 / 666 | 814 / 836 |
| Keep forecasting | Private | 0.1424 | 0.0660 | 0.3943 | 396 / 441 | 626 / 653 | 715 / 747 |
| Keep forecasting | Fresh | 0.2413 | 0.2095 | 0.3236 | 322 / 359 | 582 / 624 | 680 / 737 |
| Wider + longer | Once per cycle | 0.2172 | 0.2091 | 0.3731 | 418 / 425 | 634 / 651 | 821 / 817 |
| Wider + longer | Private | 0.0855 | 0.0376 | 0.4645 | 401 / 470 | 643 / 666 | 821 / 838 |
| Wider + longer | Fresh | 0.2038 | 0.2025 | 0.3693 | 339 / 329 | 587 / 614 | 721 / 746 |

### Responding to an impulse

In the separate cable worlds the controller gets a brief target cue, then loses the target and reward for 640 ms. Its other motion sensors remain available. A physical impulse starts the interruption. Replay drives a disturbed copy with the commands of the undisturbed twin during the gap. It regains control once visibility returns. The response difference measures the value of reacting to the disturbance. Recovery covers the 960 ms after visibility returns.

| Method | Window | Free | Replay | Undisturbed | Power | Free − replay [95% interval] | Free − undisturbed [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Gap | 0.3342 | 0.3253 | 0.4585 | 0.1483 | 0.0089 [0.0056, 0.0127] | -0.1243 [-0.1336, -0.1147] |
| Baseline | Recovery | 0.6820 | 0.6870 | 0.7414 | 0.3303 | -0.0049 [-0.0135, 0.0040] | -0.0594 [-0.0761, -0.0444] |
| Longer · 4× training | Gap | 0.3105 | 0.3034 | 0.4402 | 0.1697 | 0.0071 [0.0031, 0.0119] | -0.1297 [-0.1464, -0.1116] |
| Longer · 4× training | Recovery | 0.6222 | 0.6230 | 0.6824 | 0.3928 | -0.0009 [-0.0113, 0.0119] | -0.0602 [-0.0779, -0.0426] |
| Wider · 256 | Gap | 0.3106 | 0.2964 | 0.4332 | 0.1631 | 0.0142 [0.0087, 0.0199] | -0.1226 [-0.1378, -0.1059] |
| Wider · 256 | Recovery | 0.6148 | 0.6248 | 0.6853 | 0.3785 | -0.0100 [-0.0207, -0.0013] | -0.0705 [-0.0814, -0.0625] |
| Keep forecasting | Gap | 0.3347 | 0.3226 | 0.4656 | 0.1289 | 0.0121 [0.0083, 0.0159] | -0.1308 [-0.1483, -0.1138] |
| Keep forecasting | Recovery | 0.7171 | 0.7167 | 0.7822 | 0.3145 | 0.0004 [-0.0045, 0.0055] | -0.0651 [-0.0698, -0.0594] |
| Wider + longer | Gap | 0.3393 | 0.3317 | 0.4813 | 0.1390 | 0.0076 [0.0036, 0.0112] | -0.1420 [-0.1558, -0.1279] |
| Wider + longer | Recovery | 0.7024 | 0.6986 | 0.7625 | 0.3666 | 0.0038 [-0.0083, 0.0132] | -0.0601 [-0.0729, -0.0462] |

## Action effects

12 training runs per row. The same file is used for all three schedules within each row and run.

| Method | Once | Private | Fresh | Private − once [95% interval] | Improved runs | Fresh − private [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.1504 | 0.1277 | 0.2530 | -0.0227 [-0.0433, -0.0036] | 3 | 0.1253 [0.1080, 0.1443] |
| Practice | 0.1544 | 0.0444 | 0.2733 | -0.1099 [-0.1472, -0.0761] | 0 | 0.2289 [0.1974, 0.2642] |
| Early | 0.1453 | 0.0523 | 0.2742 | -0.0930 [-0.1305, -0.0589] | 0 | 0.2219 [0.1902, 0.2567] |
| Outcome | 0.1403 | 0.0454 | 0.2792 | -0.0948 [-0.1337, -0.0624] | 0 | 0.2338 [0.2070, 0.2646] |
| Effect | 0.1489 | 0.0550 | 0.2747 | -0.0939 [-0.1329, -0.0555] | 1 | 0.2197 [0.1829, 0.2572] |
| Sensitive | 0.1507 | 0.0539 | 0.2771 | -0.0968 [-0.1334, -0.0623] | 0 | 0.2232 [0.1899, 0.2598] |
| Both | 0.1529 | 0.0496 | 0.2698 | -0.1033 [-0.1400, -0.0659] | 1 | 0.2202 [0.1854, 0.2538] |
| Exchanged | 0.1512 | 0.0534 | 0.2622 | -0.0978 [-0.1229, -0.0730] | 0 | 0.2088 [0.1847, 0.2331] |
| Amplified | 0.1570 | 0.0539 | 0.2748 | -0.1031 [-0.1410, -0.0635] | 2 | 0.2209 [0.1904, 0.2502] |

### Timing and failures

Counts are total events at 0 and 40 ms motor delay respectively. A visit can contain several events. Power is the mean squared motor output.

| Method | Calls | 0 ms | 40 ms | Power | Cart and pole | Quad | Raw drone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Once per cycle | 0.1722 | 0.1285 | 0.3952 | 718 / 820 | 956 / 976 | 1218 / 1243 |
| Parent | Private | 0.1684 | 0.0870 | 0.3804 | 541 / 661 | 928 / 981 | 1093 / 1148 |
| Parent | Fresh | 0.2666 | 0.2395 | 0.3088 | 453 / 456 | 847 / 908 | 994 / 1090 |
| Practice | Once per cycle | 0.1827 | 0.1261 | 0.4104 | 745 / 911 | 978 / 994 | 1232 / 1270 |
| Practice | Private | 0.1240 | -0.0352 | 0.4256 | 528 / 710 | 924 / 982 | 1100 / 1165 |
| Practice | Fresh | 0.3031 | 0.2436 | 0.3088 | 369 / 433 | 859 / 932 | 1015 / 1114 |
| Early | Once per cycle | 0.1663 | 0.1243 | 0.4207 | 807 / 905 | 994 / 1006 | 1247 / 1269 |
| Early | Private | 0.1395 | -0.0348 | 0.4310 | 575 / 754 | 942 / 989 | 1082 / 1172 |
| Early | Fresh | 0.2989 | 0.2495 | 0.3119 | 383 / 443 | 852 / 927 | 1015 / 1108 |
| Outcome | Once per cycle | 0.1668 | 0.1137 | 0.4237 | 806 / 938 | 993 / 1001 | 1235 / 1262 |
| Outcome | Private | 0.1259 | -0.0351 | 0.4299 | 543 / 707 | 932 / 981 | 1101 / 1161 |
| Outcome | Fresh | 0.3049 | 0.2535 | 0.3098 | 350 / 397 | 851 / 918 | 1018 / 1095 |
| Effect | Once per cycle | 0.1782 | 0.1196 | 0.4149 | 781 / 903 | 986 / 991 | 1249 / 1253 |
| Effect | Private | 0.1427 | -0.0327 | 0.4179 | 517 / 702 | 944 / 974 | 1083 / 1161 |
| Effect | Fresh | 0.3057 | 0.2436 | 0.3104 | 340 / 454 | 845 / 916 | 1001 / 1107 |
| Sensitive | Once per cycle | 0.1805 | 0.1208 | 0.4232 | 803 / 914 | 991 / 1009 | 1257 / 1271 |
| Sensitive | Private | 0.1422 | -0.0344 | 0.4301 | 577 / 735 | 939 / 993 | 1119 / 1169 |
| Sensitive | Fresh | 0.3072 | 0.2470 | 0.3156 | 364 / 459 | 866 / 924 | 1014 / 1117 |
| Both | Once per cycle | 0.1776 | 0.1281 | 0.4086 | 816 / 885 | 978 / 997 | 1241 / 1257 |
| Both | Private | 0.1282 | -0.0291 | 0.4218 | 531 / 723 | 926 / 979 | 1096 / 1177 |
| Both | Fresh | 0.2998 | 0.2398 | 0.3151 | 376 / 463 | 859 / 920 | 1025 / 1117 |
| Exchanged | Once per cycle | 0.1807 | 0.1217 | 0.4095 | 756 / 884 | 975 / 994 | 1241 / 1255 |
| Exchanged | Private | 0.1334 | -0.0266 | 0.4212 | 479 / 707 | 934 / 977 | 1086 / 1166 |
| Exchanged | Fresh | 0.2879 | 0.2365 | 0.3149 | 400 / 448 | 845 / 923 | 1019 / 1114 |
| Amplified | Once per cycle | 0.1865 | 0.1275 | 0.4075 | 740 / 926 | 960 / 996 | 1239 / 1251 |
| Amplified | Private | 0.1394 | -0.0316 | 0.4199 | 514 / 741 | 926 / 972 | 1095 / 1174 |
| Amplified | Fresh | 0.3034 | 0.2462 | 0.3087 | 403 / 423 | 835 / 892 | 1018 / 1106 |

### Responding to an impulse

In the separate cable worlds the controller gets a brief target cue, then loses the target and reward for 640 ms. Its other motion sensors remain available. A physical impulse starts the interruption. Replay drives a disturbed copy with the commands of the undisturbed twin during the gap. It regains control once visibility returns. The response difference measures the value of reacting to the disturbance. Recovery covers the 960 ms after visibility returns.

| Method | Window | Free | Replay | Undisturbed | Power | Free − replay [95% interval] | Free − undisturbed [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Gap | 0.3318 | 0.3239 | 0.4626 | 0.1562 | 0.0079 [0.0050, 0.0109] | -0.1308 [-0.1391, -0.1220] |
| Parent | Recovery | 0.6864 | 0.6925 | 0.7468 | 0.3331 | -0.0062 [-0.0136, 0.0014] | -0.0605 [-0.0719, -0.0498] |
| Practice | Gap | 0.3462 | 0.3389 | 0.4861 | 0.1825 | 0.0072 [0.0048, 0.0099] | -0.1399 [-0.1520, -0.1272] |
| Practice | Recovery | 0.6968 | 0.7020 | 0.7634 | 0.3668 | -0.0052 [-0.0110, 0.0006] | -0.0666 [-0.0746, -0.0585] |
| Early | Gap | 0.3409 | 0.3306 | 0.4761 | 0.2037 | 0.0103 [0.0077, 0.0127] | -0.1352 [-0.1474, -0.1231] |
| Early | Recovery | 0.6763 | 0.6766 | 0.7378 | 0.3752 | -0.0002 [-0.0053, 0.0050] | -0.0615 [-0.0753, -0.0476] |
| Outcome | Gap | 0.3462 | 0.3344 | 0.4806 | 0.1843 | 0.0118 [0.0086, 0.0150] | -0.1345 [-0.1446, -0.1248] |
| Outcome | Recovery | 0.7020 | 0.6969 | 0.7592 | 0.3627 | 0.0051 [-0.0000, 0.0113] | -0.0572 [-0.0693, -0.0458] |
| Effect | Gap | 0.3529 | 0.3450 | 0.4920 | 0.1991 | 0.0079 [0.0056, 0.0102] | -0.1391 [-0.1478, -0.1304] |
| Effect | Recovery | 0.6854 | 0.6936 | 0.7525 | 0.3715 | -0.0082 [-0.0138, -0.0027] | -0.0671 [-0.0753, -0.0597] |
| Sensitive | Gap | 0.3478 | 0.3407 | 0.4835 | 0.2004 | 0.0071 [0.0044, 0.0099] | -0.1357 [-0.1464, -0.1250] |
| Sensitive | Recovery | 0.6957 | 0.7037 | 0.7610 | 0.3684 | -0.0080 [-0.0148, -0.0015] | -0.0653 [-0.0732, -0.0575] |
| Both | Gap | 0.3534 | 0.3454 | 0.4952 | 0.1987 | 0.0080 [0.0054, 0.0106] | -0.1418 [-0.1517, -0.1304] |
| Both | Recovery | 0.6963 | 0.6981 | 0.7514 | 0.3656 | -0.0018 [-0.0092, 0.0058] | -0.0552 [-0.0656, -0.0445] |
| Exchanged | Gap | 0.3451 | 0.3395 | 0.4892 | 0.1912 | 0.0057 [0.0029, 0.0084] | -0.1441 [-0.1549, -0.1331] |
| Exchanged | Recovery | 0.6914 | 0.7038 | 0.7655 | 0.3651 | -0.0124 [-0.0178, -0.0076] | -0.0740 [-0.0869, -0.0616] |
| Amplified | Gap | 0.3517 | 0.3464 | 0.4968 | 0.1902 | 0.0053 [0.0029, 0.0077] | -0.1451 [-0.1582, -0.1336] |
| Amplified | Recovery | 0.6938 | 0.7062 | 0.7692 | 0.3643 | -0.0124 [-0.0216, -0.0037] | -0.0754 [-0.0900, -0.0612] |

## Combined training

12 training runs per row. The same file is used for all three schedules within each row and run.

| Method | Once | Private | Fresh | Private − once [95% interval] | Improved runs | Fresh − private [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.1504 | 0.1277 | 0.2530 | -0.0227 [-0.0433, -0.0036] | 3 | 0.1253 [0.1080, 0.1443] |
| Practice | 0.1458 | 0.0363 | 0.2693 | -0.1094 [-0.1390, -0.0795] | 0 | 0.2329 [0.2045, 0.2596] |
| Steering | 0.1554 | 0.0324 | 0.2633 | -0.1230 [-0.1630, -0.0904] | 0 | 0.2309 [0.1951, 0.2741] |
| Changes | 0.1057 | -0.0499 | 0.2138 | -0.1556 [-0.1867, -0.1250] | 0 | 0.2637 [0.2319, 0.2972] |
| Together | 0.0988 | -0.0810 | 0.1939 | -0.1798 [-0.2163, -0.1431] | 0 | 0.2749 [0.2508, 0.2981] |
| Reader | 0.1590 | 0.0517 | 0.2738 | -0.1073 [-0.1296, -0.0860] | 0 | 0.2222 [0.1971, 0.2495] |
| Paired | 0.1146 | -0.0642 | 0.2217 | -0.1788 [-0.2399, -0.1298] | 0 | 0.2859 [0.2420, 0.3416] |

### Timing and failures

Counts are total events at 0 and 40 ms motor delay respectively. A visit can contain several events. Power is the mean squared motor output.

| Method | Calls | 0 ms | 40 ms | Power | Cart and pole | Quad | Raw drone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Once per cycle | 0.1722 | 0.1285 | 0.3952 | 718 / 820 | 956 / 976 | 1218 / 1243 |
| Parent | Private | 0.1684 | 0.0870 | 0.3804 | 541 / 661 | 928 / 981 | 1093 / 1148 |
| Parent | Fresh | 0.2666 | 0.2395 | 0.3088 | 453 / 456 | 847 / 908 | 994 / 1090 |
| Practice | Once per cycle | 0.1682 | 0.1233 | 0.4103 | 825 / 941 | 971 / 997 | 1241 / 1271 |
| Practice | Private | 0.1228 | -0.0502 | 0.4282 | 583 / 737 | 933 / 992 | 1063 / 1165 |
| Practice | Fresh | 0.2951 | 0.2434 | 0.3128 | 397 / 444 | 844 / 915 | 1008 / 1105 |
| Steering | Once per cycle | 0.1853 | 0.1255 | 0.3574 | 776 / 927 | 958 / 969 | 1237 / 1254 |
| Steering | Private | 0.1225 | -0.0576 | 0.3814 | 525 / 749 | 931 / 973 | 1072 / 1154 |
| Steering | Fresh | 0.2869 | 0.2396 | 0.2681 | 379 / 423 | 829 / 909 | 1007 / 1099 |
| Changes | Once per cycle | 0.1382 | 0.0733 | 0.4896 | 866 / 968 | 978 / 1007 | 1259 / 1285 |
| Changes | Private | 0.0455 | -0.1452 | 0.5099 | 748 / 978 | 925 / 990 | 1125 / 1217 |
| Changes | Fresh | 0.2474 | 0.1802 | 0.4091 | 511 / 633 | 838 / 879 | 1033 / 1123 |
| Together | Once per cycle | 0.1246 | 0.0730 | 0.3883 | 895 / 949 | 987 / 1008 | 1221 / 1262 |
| Together | Private | 0.0159 | -0.1780 | 0.4210 | 742 / 981 | 920 / 977 | 1129 / 1215 |
| Together | Fresh | 0.2244 | 0.1633 | 0.3209 | 550 / 617 | 842 / 898 | 1015 / 1112 |
| Reader | Once per cycle | 0.1891 | 0.1289 | 0.4139 | 746 / 891 | 979 / 988 | 1233 / 1264 |
| Reader | Private | 0.1376 | -0.0343 | 0.4182 | 536 / 733 | 937 / 978 | 1105 / 1162 |
| Reader | Fresh | 0.2956 | 0.2521 | 0.3000 | 381 / 427 | 850 / 890 | 1021 / 1113 |
| Paired | Once per cycle | 0.1410 | 0.0883 | 0.4799 | 849 / 945 | 976 / 1008 | 1252 / 1277 |
| Paired | Private | 0.0306 | -0.1589 | 0.4947 | 757 / 954 | 944 / 995 | 1122 / 1200 |
| Paired | Fresh | 0.2609 | 0.1826 | 0.3869 | 495 / 597 | 836 / 918 | 1020 / 1098 |

### Responding to an impulse

In the separate cable worlds the controller gets a brief target cue, then loses the target and reward for 640 ms. Its other motion sensors remain available. A physical impulse starts the interruption. Replay drives a disturbed copy with the commands of the undisturbed twin during the gap. It regains control once visibility returns. The response difference measures the value of reacting to the disturbance. Recovery covers the 960 ms after visibility returns.

| Method | Window | Free | Replay | Undisturbed | Power | Free − replay [95% interval] | Free − undisturbed [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Gap | 0.3318 | 0.3239 | 0.4626 | 0.1562 | 0.0079 [0.0050, 0.0109] | -0.1308 [-0.1391, -0.1220] |
| Parent | Recovery | 0.6864 | 0.6925 | 0.7468 | 0.3331 | -0.0062 [-0.0136, 0.0014] | -0.0605 [-0.0719, -0.0498] |
| Practice | Gap | 0.3527 | 0.3466 | 0.4943 | 0.1812 | 0.0061 [0.0030, 0.0093] | -0.1417 [-0.1524, -0.1315] |
| Practice | Recovery | 0.7147 | 0.7225 | 0.7797 | 0.3560 | -0.0078 [-0.0125, -0.0026] | -0.0651 [-0.0743, -0.0551] |
| Steering | Gap | 0.3434 | 0.3358 | 0.4802 | 0.1556 | 0.0077 [0.0050, 0.0102] | -0.1368 [-0.1451, -0.1290] |
| Steering | Recovery | 0.7045 | 0.7061 | 0.7706 | 0.3369 | -0.0016 [-0.0062, 0.0037] | -0.0661 [-0.0762, -0.0546] |
| Changes | Gap | 0.3040 | 0.2972 | 0.4130 | 0.3141 | 0.0068 [0.0024, 0.0112] | -0.1090 [-0.1245, -0.0932] |
| Changes | Recovery | 0.5331 | 0.5366 | 0.5670 | 0.4343 | -0.0035 [-0.0153, 0.0072] | -0.0338 [-0.0526, -0.0157] |
| Together | Gap | 0.2683 | 0.2626 | 0.3648 | 0.2288 | 0.0057 [0.0012, 0.0105] | -0.0965 [-0.1108, -0.0818] |
| Together | Recovery | 0.5045 | 0.5178 | 0.5564 | 0.3493 | -0.0133 [-0.0277, 0.0020] | -0.0519 [-0.0662, -0.0382] |
| Reader | Gap | 0.3570 | 0.3516 | 0.4965 | 0.1865 | 0.0054 [0.0031, 0.0077] | -0.1395 [-0.1466, -0.1329] |
| Reader | Recovery | 0.6969 | 0.7054 | 0.7605 | 0.3677 | -0.0085 [-0.0140, -0.0025] | -0.0636 [-0.0716, -0.0545] |
| Paired | Gap | 0.3153 | 0.3082 | 0.4329 | 0.2801 | 0.0072 [0.0030, 0.0111] | -0.1176 [-0.1306, -0.1055] |
| Paired | Recovery | 0.5729 | 0.5873 | 0.6252 | 0.4079 | -0.0144 [-0.0224, -0.0060] | -0.0523 [-0.0658, -0.0373] |

## Longer practice

12 training runs per row. The same file is used for all three schedules within each row and run.

| Method | Once | Private | Fresh | Private − once [95% interval] | Improved runs | Fresh − private [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.1504 | 0.1277 | 0.2530 | -0.0227 [-0.0433, -0.0036] | 3 | 0.1253 [0.1080, 0.1443] |
| Changes | 0.1057 | -0.0499 | 0.2138 | -0.1556 [-0.1867, -0.1250] | 0 | 0.2637 [0.2319, 0.2972] |
| Together | 0.0988 | -0.0810 | 0.1939 | -0.1798 [-0.2163, -0.1431] | 0 | 0.2749 [0.2508, 0.2981] |
| Long changes | 0.1027 | -0.1581 | 0.2254 | -0.2608 [-0.3086, -0.2222] | 0 | 0.3835 [0.3429, 0.4342] |
| Long together | 0.0705 | -0.1927 | 0.1868 | -0.2632 [-0.3005, -0.2289] | 0 | 0.3795 [0.3436, 0.4201] |

### Timing and failures

Counts are total events at 0 and 40 ms motor delay respectively. A visit can contain several events. Power is the mean squared motor output.

| Method | Calls | 0 ms | 40 ms | Power | Cart and pole | Quad | Raw drone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Once per cycle | 0.1722 | 0.1285 | 0.3952 | 718 / 820 | 956 / 976 | 1218 / 1243 |
| Parent | Private | 0.1684 | 0.0870 | 0.3804 | 541 / 661 | 928 / 981 | 1093 / 1148 |
| Parent | Fresh | 0.2666 | 0.2395 | 0.3088 | 453 / 456 | 847 / 908 | 994 / 1090 |
| Changes | Once per cycle | 0.1382 | 0.0733 | 0.4896 | 866 / 968 | 978 / 1007 | 1259 / 1285 |
| Changes | Private | 0.0455 | -0.1452 | 0.5099 | 748 / 978 | 925 / 990 | 1125 / 1217 |
| Changes | Fresh | 0.2474 | 0.1802 | 0.4091 | 511 / 633 | 838 / 879 | 1033 / 1123 |
| Together | Once per cycle | 0.1246 | 0.0730 | 0.3883 | 895 / 949 | 987 / 1008 | 1221 / 1262 |
| Together | Private | 0.0159 | -0.1780 | 0.4210 | 742 / 981 | 920 / 977 | 1129 / 1215 |
| Together | Fresh | 0.2244 | 0.1633 | 0.3209 | 550 / 617 | 842 / 898 | 1015 / 1112 |
| Long changes | Once per cycle | 0.1344 | 0.0709 | 0.5307 | 900 / 972 | 983 / 1009 | 1268 / 1291 |
| Long changes | Private | -0.0437 | -0.2726 | 0.5558 | 799 / 1013 | 961 / 1011 | 1152 / 1235 |
| Long changes | Fresh | 0.2664 | 0.1844 | 0.4054 | 440 / 580 | 846 / 917 | 1035 / 1142 |
| Long together | Once per cycle | 0.0973 | 0.0437 | 0.3601 | 961 / 1038 | 982 / 1005 | 1241 / 1282 |
| Long together | Private | -0.0857 | -0.2997 | 0.3956 | 793 / 1042 | 943 / 995 | 1158 / 1245 |
| Long together | Fresh | 0.2218 | 0.1519 | 0.2921 | 497 / 617 | 846 / 923 | 1039 / 1151 |

### Responding to an impulse

In the separate cable worlds the controller gets a brief target cue, then loses the target and reward for 640 ms. Its other motion sensors remain available. A physical impulse starts the interruption. Replay drives a disturbed copy with the commands of the undisturbed twin during the gap. It regains control once visibility returns. The response difference measures the value of reacting to the disturbance. Recovery covers the 960 ms after visibility returns.

| Method | Window | Free | Replay | Undisturbed | Power | Free − replay [95% interval] | Free − undisturbed [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Gap | 0.3318 | 0.3239 | 0.4626 | 0.1562 | 0.0079 [0.0050, 0.0109] | -0.1308 [-0.1391, -0.1220] |
| Parent | Recovery | 0.6864 | 0.6925 | 0.7468 | 0.3331 | -0.0062 [-0.0136, 0.0014] | -0.0605 [-0.0719, -0.0498] |
| Changes | Gap | 0.3040 | 0.2972 | 0.4130 | 0.3141 | 0.0068 [0.0024, 0.0112] | -0.1090 [-0.1245, -0.0932] |
| Changes | Recovery | 0.5331 | 0.5366 | 0.5670 | 0.4343 | -0.0035 [-0.0153, 0.0072] | -0.0338 [-0.0526, -0.0157] |
| Together | Gap | 0.2683 | 0.2626 | 0.3648 | 0.2288 | 0.0057 [0.0012, 0.0105] | -0.0965 [-0.1108, -0.0818] |
| Together | Recovery | 0.5045 | 0.5178 | 0.5564 | 0.3493 | -0.0133 [-0.0277, 0.0020] | -0.0519 [-0.0662, -0.0382] |
| Long changes | Gap | 0.3261 | 0.3212 | 0.4587 | 0.3380 | 0.0049 [0.0016, 0.0086] | -0.1326 [-0.1480, -0.1178] |
| Long changes | Recovery | 0.6286 | 0.6299 | 0.6896 | 0.4258 | -0.0013 [-0.0060, 0.0043] | -0.0610 [-0.0714, -0.0501] |
| Long together | Gap | 0.2844 | 0.2826 | 0.3952 | 0.1969 | 0.0018 [-0.0010, 0.0047] | -0.1108 [-0.1243, -0.0983] |
| Long together | Recovery | 0.5644 | 0.5685 | 0.6313 | 0.2964 | -0.0041 [-0.0126, 0.0058] | -0.0669 [-0.0761, -0.0571] |

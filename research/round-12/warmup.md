# Does a motor warm-up improve later control?

[Training schedules](warmup-design.md) · [Measurement protocol](warm-measurements.md) · [Second simulator](warm-transfer.md)

**0 of 2 comparisons met the criteria for higher final reward.** Each test pairs twelve fits on seven bodies, eight starts and both motor delays. Only these two comparisons enter the Holm correction. All other differences are descriptive.

| Online comparison | Reward change [95% interval] | Improved fits | One-sided p | Holm p | Met criteria |
| --- | ---: | ---: | ---: | ---: | ---: |
| Motor warm-up − Immediate joint | 0.00433 [-0.01431, 0.02314] | 7/12 | 0.387207 | 0.774414 | no |
| Warm-up + rehearsal − Joint + rehearsal | -0.00316 [-0.02035, 0.01587] | 3/12 | 0.980713 | 0.980713 | no |

## When did the difference appear?

Warm and Goals issue commands every 80 ms. Online also receives a fresh packet halfway through each interval. The last column covers four additional bodies in the same simulator. Interaction is the second primary difference minus the first, paired within each fit.

| Comparison | Warm [95% interval] | Goals [95% interval] | Online [95% interval] | Online transfer [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Motor warm-up − Immediate joint | -0.5297 [-0.5707, -0.4891] | -0.0025 [-0.0269, 0.0208] | 0.0043 [-0.0143, 0.0231] | -0.0304 [-0.0655, 0.0015] |
| Warm-up + rehearsal − Joint + rehearsal | -0.5297 [-0.5707, -0.4891] | -0.0224 [-0.0467, 0.0038] | -0.0032 [-0.0204, 0.0159] | -0.0148 [-0.0426, 0.0140] |
| Gradual release − Immediate joint | -0.1419 [-0.1686, -0.1161] | 0.0032 [-0.0188, 0.0288] | -0.0004 [-0.0197, 0.0176] | -0.0170 [-0.0551, 0.0182] |
| Immediate joint − Sequential | 0.0185 [-0.0140, 0.0519] | -0.0066 [-0.0298, 0.0141] | -0.0115 [-0.0242, 0.0009] | -0.0387 [-0.0618, -0.0158] |
| Warm-up + rehearsal − Motor warm-up | 0.0000 [0.0000, 0.0000] | -0.0086 [-0.0317, 0.0128] | -0.0031 [-0.0194, 0.0122] | 0.0333 [0.0101, 0.0586] |
| Joint + rehearsal − Immediate joint | 0.0000 [0.0000, 0.0000] | 0.0113 [-0.0075, 0.0337] | 0.0044 [-0.0135, 0.0203] | 0.0177 [-0.0125, 0.0432] |
| Warm-up + rehearsal − Immediate joint | -0.5297 [-0.5707, -0.4891] | -0.0110 [-0.0413, 0.0190] | 0.0012 [-0.0139, 0.0172] | 0.0029 [-0.0144, 0.0206] |
| Interaction | 0.0000 [0.0000, 0.0000] | -0.0199 [-0.0428, 0.0034] | -0.0075 [-0.0312, 0.0205] | 0.0156 [-0.0248, 0.0646] |

## Reward and failures

Each failure column gives the number of events without delay and with 40 ms delay. A single visit can contain multiple failures.

### Warm

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | -0.1220 | -0.0681 | -0.1758 | -0.2218 | -0.0860 | -0.2358 | 1.0000 |
| Immediate joint | -0.1035 | -0.0532 | -0.1537 | -0.2406 | -0.0579 | -0.2120 | 1.0000 |
| Motor warm-up | -0.6331 | -0.6341 | -0.6322 | -0.5503 | -0.6765 | -0.5776 | 1.0000 |
| Gradual release | -0.2453 | -0.2077 | -0.2830 | -0.2989 | -0.2406 | -0.2671 | 1.0000 |
| Warm-up + rehearsal | -0.6331 | -0.6341 | -0.6322 | -0.5503 | -0.6765 | -0.5776 | 1.0000 |
| Joint + rehearsal | -0.1035 | -0.0532 | -0.1537 | -0.2406 | -0.0579 | -0.2120 | 1.0000 |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Sequential | 1016 / 1073 | 954 / 962 | 1193 / 1221 |
| Immediate joint | 1050 / 1079 | 956 / 961 | 1138 / 1219 |
| Motor warm-up | 1105 / 1095 | 827 / 833 | 946 / 943 |
| Gradual release | 1107 / 1141 | 956 / 962 | 1193 / 1226 |
| Warm-up + rehearsal | 1105 / 1095 | 827 / 833 | 946 / 943 |
| Joint + rehearsal | 1050 / 1079 | 956 / 961 | 1138 / 1219 |

### Goals

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0.1445 | 0.1682 | 0.1208 | -0.0072 | 0.2008 | 0.1115 | 1.0000 |
| Immediate joint | 0.1379 | 0.1691 | 0.1067 | -0.0103 | 0.1869 | 0.0691 | 1.0000 |
| Motor warm-up | 0.1354 | 0.1536 | 0.1173 | -0.0073 | 0.1852 | 0.0971 | 1.0000 |
| Gradual release | 0.1412 | 0.1732 | 0.1091 | -0.0150 | 0.1944 | 0.0740 | 1.0000 |
| Warm-up + rehearsal | 0.1269 | 0.1605 | 0.0933 | -0.0029 | 0.1655 | 0.0766 | 1.0000 |
| Joint + rehearsal | 0.1493 | 0.1790 | 0.1196 | -0.0104 | 0.2073 | 0.0780 | 1.0000 |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Sequential | 728 / 838 | 974 / 997 | 1197 / 1198 |
| Immediate joint | 720 / 854 | 963 / 987 | 1217 / 1216 |
| Motor warm-up | 724 / 814 | 951 / 968 | 1193 / 1208 |
| Gradual release | 693 / 826 | 927 / 960 | 1179 / 1208 |
| Warm-up + rehearsal | 767 / 862 | 944 / 955 | 1146 / 1191 |
| Joint + rehearsal | 709 / 837 | 941 / 968 | 1173 / 1161 |

### Online

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0.2424 | 0.2522 | 0.2325 | 0.1670 | 0.2696 | 0.0390 | 2.0000 |
| Immediate joint | 0.2308 | 0.2485 | 0.2132 | 0.1629 | 0.2479 | 0.0003 | 2.0000 |
| Motor warm-up | 0.2352 | 0.2468 | 0.2236 | 0.1679 | 0.2614 | -0.0301 | 2.0000 |
| Gradual release | 0.2304 | 0.2430 | 0.2179 | 0.1600 | 0.2511 | -0.0167 | 2.0000 |
| Warm-up + rehearsal | 0.2320 | 0.2436 | 0.2205 | 0.1684 | 0.2491 | 0.0032 | 2.0000 |
| Joint + rehearsal | 0.2352 | 0.2525 | 0.2179 | 0.1598 | 0.2609 | 0.0180 | 2.0000 |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Sequential | 472 / 505 | 857 / 906 | 1031 / 1105 |
| Immediate joint | 442 / 476 | 871 / 931 | 1064 / 1108 |
| Motor warm-up | 444 / 450 | 854 / 906 | 1005 / 1101 |
| Gradual release | 467 / 480 | 849 / 887 | 1024 / 1096 |
| Warm-up + rehearsal | 474 / 476 | 862 / 909 | 993 / 1086 |
| Joint + rehearsal | 471 / 492 | 871 / 909 | 1013 / 1080 |

### Final reward by body and fit

| Body | Sequential | Immediate joint | Motor warm-up | Gradual release | Warm-up + rehearsal | Joint + rehearsal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7655 | 0.7114 | 0.7319 | 0.7183 | 0.7408 | 0.7218 |
| Arm | 0.3256 | 0.3237 | 0.3243 | 0.3231 | 0.2862 | 0.3317 |
| Raw drone | -0.8517 | -0.8522 | -0.8431 | -0.8500 | -0.8454 | -0.8450 |
| Cartpole | 0.4449 | 0.4774 | 0.4850 | 0.4581 | 0.4640 | 0.4502 |
| Tracker | 0.8512 | 0.8315 | 0.8477 | 0.8382 | 0.8442 | 0.8266 |
| Quad | -0.4762 | -0.4840 | -0.4803 | -0.4616 | -0.4783 | -0.4749 |
| Rover | 0.6372 | 0.6080 | 0.5807 | 0.5869 | 0.6126 | 0.6359 |
| Tray | 0.4766 | 0.4355 | 0.3801 | 0.4329 | 0.4571 | 0.4142 |
| Crane | -0.6424 | -0.7048 | -0.7695 | -0.7753 | -0.7622 | -0.6510 |
| Tanks | 0.8028 | 0.8031 | 0.7890 | 0.8036 | 0.8041 | 0.7965 |
| Wheel | -0.4811 | -0.5328 | -0.5202 | -0.5282 | -0.4863 | -0.4878 |

| Seed | Sequential | Immediate joint | Motor warm-up | Gradual release | Warm-up + rehearsal | Joint + rehearsal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1240 | 0.2253 | 0.2082 | 0.2380 | 0.2143 | 0.2538 | 0.1935 |
| 1241 | 0.2727 | 0.2665 | 0.2503 | 0.2618 | 0.2631 | 0.2767 |
| 1242 | 0.2805 | 0.2539 | 0.3141 | 0.2684 | 0.3028 | 0.3052 |
| 1243 | 0.2789 | 0.2671 | 0.2721 | 0.2532 | 0.2352 | 0.2707 |
| 1244 | 0.2908 | 0.3126 | 0.3173 | 0.3344 | 0.3191 | 0.2942 |
| 1245 | 0.2061 | 0.2002 | 0.1982 | 0.1985 | 0.1916 | 0.2078 |
| 1246 | 0.1935 | 0.1697 | 0.1326 | 0.1944 | 0.1676 | 0.1923 |
| 1247 | 0.2600 | 0.2076 | 0.2584 | 0.2609 | 0.2084 | 0.2204 |
| 1248 | 0.2485 | 0.2605 | 0.2321 | 0.1899 | 0.2191 | 0.2677 |
| 1249 | 0.2127 | 0.2359 | 0.2531 | 0.2097 | 0.2125 | 0.2307 |
| 1250 | 0.1835 | 0.1398 | 0.1619 | 0.1759 | 0.1749 | 0.1847 |
| 1251 | 0.2558 | 0.2482 | 0.1940 | 0.2035 | 0.2364 | 0.1784 |

## What does the second call contribute?

State carries a private update forward while holding the current command. Private also allows a command revision. Fresh adds the halfway reading and changes feedback timing. All four schedules use the same final weights on the seven primary bodies.

| Policy | Once | State − Once [95% interval] | Private − Once [95% interval] | Private − State [95% interval] | Fresh − Private [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0.1438 | -0.0874 [-0.1093, -0.0614] | -0.0092 [-0.0348, 0.0164] | 0.0782 [0.0605, 0.0968] | 0.1077 [0.0886, 0.1278] |
| Immediate joint | 0.1448 | -0.1180 [-0.1446, -0.0939] | -0.0381 [-0.0659, -0.0105] | 0.0799 [0.0669, 0.0928] | 0.1242 [0.1008, 0.1476] |
| Motor warm-up | 0.1557 | -0.1160 [-0.1416, -0.0892] | -0.0399 [-0.0681, -0.0115] | 0.0761 [0.0571, 0.0941] | 0.1194 [0.0883, 0.1519] |
| Gradual release | 0.1406 | -0.1201 [-0.1437, -0.1019] | -0.0347 [-0.0556, -0.0166] | 0.0853 [0.0706, 0.1003] | 0.1245 [0.1064, 0.1443] |
| Warm-up + rehearsal | 0.1257 | -0.0973 [-0.1277, -0.0636] | -0.0156 [-0.0441, 0.0152] | 0.0817 [0.0685, 0.0962] | 0.1220 [0.1033, 0.1406] |
| Joint + rehearsal | 0.1550 | -0.1273 [-0.1534, -0.1013] | -0.0740 [-0.1036, -0.0469] | 0.0533 [0.0310, 0.0747] | 0.1542 [0.1358, 0.1741] |

## Forecasts on unfamiliar cables

Each entry is a mean absolute error. Both forecasts cover the next 80 ms. The three age columns separate the first observation from later observations on the same histories. All steps receive equal weight in the overall mean. The Online forecast was trained at 40 ms.

Predicting no movement gives 0.073851 error. Repeating the previous displacement gives 0.070899. Repeating feedback gives 0.050330.

| Reader | Movement | 1 | 2–8 | 9–48 | Feedback | 1 | 2–8 | 9–48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Physics | 0.033454 | 0.053380 | 0.042561 | 0.031363 | 0.026657 | 0.274003 | 0.030402 | 0.019818 |
| Sequential · warm | 0.235473 | 0.078668 | 0.207786 | 0.244238 | 0.124052 | 0.245468 | 0.117720 | 0.122124 |
| Immediate joint · warm | 0.075022 | 0.051896 | 0.074637 | 0.075667 | 0.044183 | 0.266575 | 0.051193 | 0.037397 |
| Motor warm-up · warm | 0.033454 | 0.053380 | 0.042561 | 0.031363 | 0.026657 | 0.274003 | 0.030402 | 0.019818 |
| Gradual release · warm | 0.073643 | 0.055484 | 0.071027 | 0.074554 | 0.040975 | 0.265427 | 0.048028 | 0.034129 |
| Warm-up + rehearsal · warm | 0.033454 | 0.053380 | 0.042561 | 0.031363 | 0.026657 | 0.274003 | 0.030402 | 0.019818 |
| Joint + rehearsal · warm | 0.075022 | 0.051896 | 0.074637 | 0.075667 | 0.044183 | 0.266575 | 0.051193 | 0.037397 |
| Sequential · goals | 0.259537 | 0.105982 | 0.233821 | 0.267876 | 0.106019 | 0.252676 | 0.106299 | 0.102304 |
| Immediate joint · goals | 0.066429 | 0.051765 | 0.071329 | 0.065939 | 0.047007 | 0.276386 | 0.053076 | 0.040210 |
| Motor warm-up · goals | 0.064960 | 0.052174 | 0.069786 | 0.064436 | 0.046498 | 0.275801 | 0.053220 | 0.039589 |
| Gradual release · goals | 0.062173 | 0.051780 | 0.070610 | 0.060957 | 0.046762 | 0.276592 | 0.053111 | 0.039905 |
| Warm-up + rehearsal · goals | 0.041673 | 0.052000 | 0.050185 | 0.039925 | 0.031671 | 0.277082 | 0.036131 | 0.024755 |
| Joint + rehearsal · goals | 0.042444 | 0.051592 | 0.050473 | 0.040810 | 0.031571 | 0.276537 | 0.035557 | 0.024750 |
| Sequential · online | 0.068051 | 0.050768 | 0.068695 | 0.068370 | 0.067473 | 0.319336 | 0.077424 | 0.059435 |
| Immediate joint · online | 0.061499 | 0.050444 | 0.066325 | 0.060930 | 0.064894 | 0.309291 | 0.082848 | 0.055643 |
| Motor warm-up · online | 0.060411 | 0.050991 | 0.064286 | 0.059969 | 0.064759 | 0.309218 | 0.079691 | 0.056035 |
| Gradual release · online | 0.060110 | 0.050872 | 0.065902 | 0.059328 | 0.068362 | 0.309945 | 0.083335 | 0.059702 |
| Warm-up + rehearsal · online | 0.053867 | 0.051359 | 0.057985 | 0.053209 | 0.063760 | 0.302922 | 0.074608 | 0.055882 |
| Joint + rehearsal · online | 0.053306 | 0.051033 | 0.059885 | 0.052211 | 0.061966 | 0.305445 | 0.079652 | 0.052784 |

The following paired changes use the same two training comparisons as the final control tests. Here negative means a smaller error. The intervals are descriptive. At Warm, the motor-only update must leave the Physics forecasts unchanged on forced histories.

| Comparison | Error | Warm [95% interval] | Goals [95% interval] | Online [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Motor warm-up − Immediate joint | Motion | -0.041567 [-0.044537, -0.038853] | -0.001469 [-0.003992, 0.001303] | -0.001087 [-0.002833, 0.000618] |
| Motor warm-up − Immediate joint | Feedback | -0.017526 [-0.018965, -0.016039] | -0.000509 [-0.002383, 0.001351] | -0.000135 [-0.003028, 0.003028] |
| Warm-up + rehearsal − Joint + rehearsal | Motion | -0.041567 [-0.044537, -0.038853] | -0.000771 [-0.001126, -0.000374] | 0.000561 [-0.000196, 0.001239] |
| Warm-up + rehearsal − Joint + rehearsal | Feedback | -0.017526 [-0.018965, -0.016039] | 0.000099 [-0.000497, 0.000696] | 0.001794 [-0.002794, 0.006381] |

## Can each reader rank the same actions?

The final Sequential controller supplied every history and every continuation. Order gives pair accuracy weighted by the physical reward gap. The Alternatives column excludes the sent command. Forecast gain compares the realized reward of the reader’s highest forecast with the sent command. The best realized gain uses hindsight across the same seven commands. No alternative controlled a live visit.

The 40 ms outcome with 40 ms delay is fixed before a new command arrives, so ordering is undefined. The 160 ms outcome includes subsequent reactions. Earlier readers also face a different input clock. These measurements alone cannot show whether forecasts guide the learned motor output.

### 40 ms outcome with 0 ms delay

Mean sent reward was 0.074193. The best realized gain was 0.003151.

| Reader | Order | Alternatives | Forecast gain | Best minus forecast |
| --- | ---: | ---: | ---: | ---: |
| Physics | 0.5039 | 0.5068 | -0.002841 | 0.005992 |
| Sequential · warm | 0.5309 | 0.5374 | -0.002394 | 0.005545 |
| Immediate joint · warm | 0.5416 | 0.5405 | -0.002408 | 0.005559 |
| Motor warm-up · warm | 0.5039 | 0.5068 | -0.002841 | 0.005992 |
| Gradual release · warm | 0.5183 | 0.5134 | -0.002668 | 0.005819 |
| Warm-up + rehearsal · warm | 0.5039 | 0.5068 | -0.002841 | 0.005992 |
| Joint + rehearsal · warm | 0.5416 | 0.5405 | -0.002408 | 0.005559 |
| Sequential · goals | 0.5402 | 0.5416 | -0.002640 | 0.005792 |
| Immediate joint · goals | 0.6989 | 0.6875 | -0.000401 | 0.003552 |
| Motor warm-up · goals | 0.6921 | 0.6779 | -0.000479 | 0.003630 |
| Gradual release · goals | 0.6756 | 0.6631 | -0.000617 | 0.003768 |
| Warm-up + rehearsal · goals | 0.6925 | 0.6773 | -0.000392 | 0.003543 |
| Joint + rehearsal · goals | 0.7061 | 0.6927 | -0.000325 | 0.003477 |
| Sequential · online | 0.5085 | 0.5113 | -0.002602 | 0.005753 |
| Immediate joint · online | 0.6200 | 0.6131 | -0.001355 | 0.004507 |
| Motor warm-up · online | 0.6174 | 0.6022 | -0.001290 | 0.004442 |
| Gradual release · online | 0.6363 | 0.6241 | -0.001184 | 0.004336 |
| Warm-up + rehearsal · online | 0.5960 | 0.5852 | -0.001647 | 0.004798 |
| Joint + rehearsal · online | 0.6117 | 0.6033 | -0.001415 | 0.004566 |

### 160 ms outcome with 0 ms delay

Mean sent reward was 0.083400. The best realized gain was 0.006476.

| Reader | Order | Alternatives | Forecast gain | Best minus forecast |
| --- | ---: | ---: | ---: | ---: |
| Physics | 0.5122 | 0.5136 | -0.005175 | 0.011651 |
| Sequential · warm | 0.5463 | 0.5475 | -0.004357 | 0.010833 |
| Immediate joint · warm | 0.5472 | 0.5428 | -0.004512 | 0.010988 |
| Motor warm-up · warm | 0.5122 | 0.5136 | -0.005175 | 0.011651 |
| Gradual release · warm | 0.5544 | 0.5499 | -0.004235 | 0.010710 |
| Warm-up + rehearsal · warm | 0.5122 | 0.5136 | -0.005175 | 0.011651 |
| Joint + rehearsal · warm | 0.5472 | 0.5428 | -0.004512 | 0.010988 |
| Sequential · goals | 0.5365 | 0.5372 | -0.004870 | 0.011346 |
| Immediate joint · goals | 0.6749 | 0.6724 | -0.001451 | 0.007927 |
| Motor warm-up · goals | 0.6757 | 0.6708 | -0.001392 | 0.007868 |
| Gradual release · goals | 0.6640 | 0.6616 | -0.001760 | 0.008236 |
| Warm-up + rehearsal · goals | 0.6788 | 0.6715 | -0.001199 | 0.007675 |
| Joint + rehearsal · goals | 0.6879 | 0.6833 | -0.001170 | 0.007646 |
| Sequential · online | 0.5032 | 0.5017 | -0.005267 | 0.011743 |
| Immediate joint · online | 0.5901 | 0.5864 | -0.003236 | 0.009711 |
| Motor warm-up · online | 0.5935 | 0.5850 | -0.003070 | 0.009545 |
| Gradual release · online | 0.6268 | 0.6221 | -0.002574 | 0.009050 |
| Warm-up + rehearsal · online | 0.5926 | 0.5865 | -0.003282 | 0.009758 |
| Joint + rehearsal · online | 0.5866 | 0.5787 | -0.003390 | 0.009866 |

### 160 ms outcome with 40 ms delay

Mean sent reward was 0.053479. The best realized gain was 0.004779.

| Reader | Order | Alternatives | Forecast gain | Best minus forecast |
| --- | ---: | ---: | ---: | ---: |
| Physics | 0.4797 | 0.4762 | -0.004794 | 0.009573 |
| Sequential · warm | 0.4999 | 0.5002 | -0.004478 | 0.009257 |
| Immediate joint · warm | 0.5526 | 0.5504 | -0.003493 | 0.008273 |
| Motor warm-up · warm | 0.4797 | 0.4762 | -0.004794 | 0.009573 |
| Gradual release · warm | 0.5297 | 0.5210 | -0.003958 | 0.008737 |
| Warm-up + rehearsal · warm | 0.4797 | 0.4762 | -0.004794 | 0.009573 |
| Joint + rehearsal · warm | 0.5526 | 0.5504 | -0.003493 | 0.008273 |
| Sequential · goals | 0.5304 | 0.5335 | -0.003958 | 0.008738 |
| Immediate joint · goals | 0.6590 | 0.6540 | -0.001436 | 0.006215 |
| Motor warm-up · goals | 0.6404 | 0.6324 | -0.001730 | 0.006509 |
| Gradual release · goals | 0.6514 | 0.6478 | -0.001517 | 0.006296 |
| Warm-up + rehearsal · goals | 0.6546 | 0.6448 | -0.001419 | 0.006198 |
| Joint + rehearsal · goals | 0.6655 | 0.6555 | -0.001301 | 0.006080 |
| Sequential · online | 0.4943 | 0.4951 | -0.004384 | 0.009163 |
| Immediate joint · online | 0.5917 | 0.5903 | -0.002642 | 0.007421 |
| Motor warm-up · online | 0.6050 | 0.5999 | -0.002420 | 0.007199 |
| Gradual release · online | 0.5928 | 0.5945 | -0.002833 | 0.007612 |
| Warm-up + rehearsal · online | 0.5873 | 0.5759 | -0.002810 | 0.007590 |
| Joint + rehearsal · online | 0.5757 | 0.5683 | -0.002907 | 0.007687 |

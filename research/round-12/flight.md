# Can the controller fly toward its goal?

[Added tests](flight-design.md) · [Coverage results](coverage.md) · [Physical references](anchors-design.md) · [Overview](README.md)

A model can avoid a crash by remaining near launch. The hover reference uses privileged state to hold the launch position while we score the same changing target as every other pilot. Neither script is a training signal.

## Time at risk

Over 20 seconds with ordinary motors, Fresh minus Continuous gave **16.627 [12.075, 20.782] crashes per minute airborne**, with fewer crashes per airborne minute under Continuous in 11 of 12 blocks. The one-sided sign test gives p = 0.003174. This was an additional test recorded before these visits. The original decision on the share of clear flights stands separately.

Including this new test in the correction gives the following sensitivity check.

| Measure | Adjusted p across five | Meets rule |
| --- | ---: | ---: |
| Family | 0.001221 | Yes |
| Duration | 0.062500 | No |
| Latency | 0.009521 | Yes |
| Retention | 0.001221 | Yes |
| Airborne | 0.009521 | Yes |

Each row uses 96 starts. The 20 s results are prefixes of the 60 s visits. Time to a first crash is capped at the horizon. Air time counts each 20 ms tick begun in flight. Distance averages the true target miss on the subset completed in flight. Scored time is the denominator of that conditional average. Native reward includes both crash and recovery penalties.

## 20 seconds · 0 ms delay

| Control | Reward | Clear | Crashes | Crashes / air min | First (s) | Air time (s) | Scored time (s) | Target miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command | -0.8268 | 0 | 864 | 46.15 | 1.30 | 1123.20 | 1105.92 | 1.102 |
| Hover at launch | -0.6142 | 96 | 0 | 0.00 | 20.00 | 1920.00 | 1920.00 | 0.938 |
| Privileged expert | 0.7720 | 96 | 0 | 0.00 | 20.00 | 1920.00 | 1920.00 | 0.119 |
| Long Changing | -0.8176 | 0 | 996 | 63.15 | 0.81 | 946.34 | 926.42 | 1.048 |
| Familiar | -0.8286 | 0 | 1010 | 64.94 | 0.77 | 933.24 | 913.04 | 1.060 |
| Fresh | -0.6760 | 0 | 665 | 31.30 | 3.57 | 1274.76 | 1261.46 | 0.979 |
| Continuous | -0.5469 | 4 | 380 | 14.76 | 3.59 | 1544.82 | 1537.22 | 0.946 |
| Clear | -0.7379 | 0 | 679 | 32.39 | 2.24 | 1257.94 | 1244.36 | 1.048 |
| Lag | -0.5925 | 3 | 430 | 17.20 | 2.36 | 1500.06 | 1491.46 | 0.981 |
| Focus | -0.2914 | 11 | 246 | 8.79 | 7.90 | 1678.96 | 1674.04 | 0.776 |

## 20 seconds · 40 ms delay

| Control | Reward | Clear | Crashes | Crashes / air min | First (s) | Air time (s) | Scored time (s) | Target miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command | -0.8268 | 0 | 864 | 46.15 | 1.30 | 1123.20 | 1105.92 | 1.102 |
| Hover at launch | -0.6143 | 96 | 0 | 0.00 | 20.00 | 1920.00 | 1920.00 | 0.938 |
| Privileged expert | 0.7732 | 96 | 0 | 0.00 | 20.00 | 1920.00 | 1920.00 | 0.119 |
| Long Changing | -0.8375 | 0 | 1099 | 77.39 | 0.69 | 852.00 | 830.02 | 1.010 |
| Familiar | -0.8460 | 0 | 1091 | 76.51 | 0.72 | 855.56 | 833.74 | 1.032 |
| Fresh | -0.8000 | 0 | 878 | 49.45 | 1.41 | 1065.32 | 1047.76 | 1.060 |
| Continuous | -0.7771 | 0 | 737 | 36.79 | 1.11 | 1201.82 | 1187.08 | 1.110 |
| Clear | -0.8124 | 0 | 879 | 49.91 | 1.09 | 1056.62 | 1039.04 | 1.090 |
| Lag | -0.7062 | 0 | 628 | 28.87 | 1.28 | 1305.32 | 1292.76 | 1.045 |
| Focus | -0.4978 | 2 | 438 | 17.64 | 3.22 | 1489.86 | 1481.10 | 0.890 |

## 60 seconds · 0 ms delay

| Control | Reward | Clear | Crashes | Crashes / air min | First (s) | Air time (s) | Scored time (s) | Target miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command | -0.8252 | 0 | 2496 | 45.88 | 1.30 | 3264.00 | 3214.08 | 1.096 |
| Hover at launch | -0.5887 | 96 | 0 | 0.00 | 60.00 | 5760.00 | 5760.00 | 0.916 |
| Privileged expert | 0.7809 | 96 | 0 | 0.00 | 60.00 | 5760.00 | 5760.00 | 0.119 |
| Long Changing | -0.8159 | 0 | 2987 | 64.01 | 0.81 | 2799.80 | 2740.06 | 1.037 |
| Familiar | -0.8243 | 0 | 3006 | 64.92 | 0.77 | 2778.38 | 2718.26 | 1.049 |
| Fresh | -0.7336 | 0 | 2224 | 37.52 | 3.57 | 3556.28 | 3511.80 | 1.028 |
| Continuous | -0.5186 | 0 | 1045 | 13.28 | 3.73 | 4721.74 | 4700.84 | 0.950 |
| Clear | -0.7402 | 0 | 2086 | 33.94 | 2.24 | 3687.60 | 3645.88 | 1.051 |
| Lag | -0.5241 | 0 | 1055 | 13.43 | 2.57 | 4713.90 | 4692.80 | 0.929 |
| Focus | -0.2392 | 2 | 773 | 9.29 | 9.72 | 4993.32 | 4977.86 | 0.722 |

## 60 seconds · 40 ms delay

| Control | Reward | Clear | Crashes | Crashes / air min | First (s) | Air time (s) | Scored time (s) | Target miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command | -0.8252 | 0 | 2496 | 45.88 | 1.30 | 3264.00 | 3214.08 | 1.096 |
| Hover at launch | -0.5887 | 96 | 0 | 0.00 | 60.00 | 5760.00 | 5760.00 | 0.916 |
| Privileged expert | 0.7817 | 96 | 0 | 0.00 | 60.00 | 5760.00 | 5760.00 | 0.118 |
| Long Changing | -0.8376 | 0 | 3274 | 78.01 | 0.69 | 2518.12 | 2452.64 | 1.012 |
| Familiar | -0.8413 | 0 | 3260 | 77.33 | 0.72 | 2529.34 | 2464.14 | 1.028 |
| Fresh | -0.8055 | 0 | 2703 | 52.64 | 1.41 | 3080.76 | 3026.70 | 1.069 |
| Continuous | -0.7716 | 0 | 2153 | 35.60 | 1.11 | 3629.08 | 3586.02 | 1.113 |
| Clear | -0.8087 | 0 | 2635 | 50.27 | 1.09 | 3145.20 | 3092.50 | 1.088 |
| Lag | -0.7060 | 0 | 1781 | 26.73 | 1.28 | 3997.14 | 3961.52 | 1.073 |
| Focus | -0.4501 | 0 | 1284 | 17.15 | 3.31 | 4493.00 | 4467.32 | 0.844 |

## Motor wiring

Clear 20 s flights at zero delay, grouped by the signs of the two actuator wires. These groups can have different numbers of starts and other physical differences. The policy never receives a group label.

| Control | Same signs | Opposite signs |
| --- | ---: | ---: |
| Zero command | 0 / 44 | 0 / 52 |
| Hover at launch | 44 / 44 | 52 / 52 |
| Privileged expert | 44 / 44 | 52 / 52 |
| Long Changing | 0 / 44 | 0 / 52 |
| Familiar | 0 / 44 | 0 / 52 |
| Fresh | 0 / 44 | 0 / 52 |
| Continuous | 3 / 44 | 1 / 52 |
| Clear | 0 / 44 | 0 / 52 |
| Lag | 3 / 44 | 0 / 52 |
| Focus | 7 / 44 | 4 / 52 |

## What transferred to four rotors?

A transfer claim requires the lower paired endpoint above zero against both the parent and zero input at both delays. Less harm than the parent alone is insufficient.

| Practice | vs parent · 0 ms | vs parent · 40 ms | vs zero · 0 ms | vs zero · 40 ms | Clears all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | -0.0127 [-0.0306, 0.0045] | -0.0065 [-0.0182, 0.0057] | -0.1964 [-0.2085, -0.1831] | -0.2250 [-0.2465, -0.2039] | No |
| Fresh | 0.0271 [0.0075, 0.0448] | 0.0242 [0.0117, 0.0363] | -0.1566 [-0.1720, -0.1419] | -0.1942 [-0.2169, -0.1709] | No |
| Continuous | 0.0685 [0.0462, 0.0885] | 0.0546 [0.0366, 0.0706] | -0.1152 [-0.1322, -0.0980] | -0.1638 [-0.1794, -0.1478] | No |
| Clear | 0.0458 [0.0251, 0.0689] | 0.0458 [0.0288, 0.0659] | -0.1380 [-0.1598, -0.1142] | -0.1726 [-0.1942, -0.1485] | No |
| Lag | 0.0733 [0.0539, 0.0921] | 0.0717 [0.0562, 0.0873] | -0.1104 [-0.1292, -0.0895] | -0.1468 [-0.1601, -0.1348] | No |
| Focus | 0.0576 [0.0263, 0.0901] | 0.0593 [0.0357, 0.0817] | -0.1262 [-0.1551, -0.0990] | -0.1592 [-0.1823, -0.1384] | No |

## Did the Lag continuation keep its other skills?

The prespecified descriptive check failed. Every lower endpoint must exceed −0.05. Each row averages both delays and all starts within each fit, then compares Lag with Long Changing.

| Other body | Change in reward [95% interval] | Runs up | Clears margin |
| --- | ---: | ---: | ---: |
| Polar | -0.1676 [-0.2247, -0.1104] | 0/12 | No |
| Arm | -0.0870 [-0.1448, -0.0295] | 3/12 | No |
| Cartpole | 0.1369 [0.1032, 0.1694] | 12/12 | Yes |
| Tracker | -0.0279 [-0.0391, -0.0171] | 1/12 | Yes |
| Quad | 0.0725 [0.0587, 0.0859] | 12/12 | Yes |
| Rover | -0.4698 [-0.5788, -0.3631] | 0/12 | No |
| Tray | -0.4562 [-0.6796, -0.2270] | 1/12 | No |
| Crane | 0.0729 [-0.0271, 0.1782] | 7/12 | Yes |
| Tanks | -0.0366 [-0.0547, -0.0238] | 0/12 | No |
| Wheel | 0.0995 [0.0462, 0.1514] | 9/12 | Yes |

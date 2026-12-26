# Can the shared controller gain a skill without losing its earlier ones?

[Training plan](refinement-design.md) · [Earlier experiment](coverage.md) · [Other simulator](refinement-transfer.md) · [Overview](README.md)

Lag and Focus were retrained alongside the six schedules with [the same GPU settings](device-design.md). The original CPU files remain in the earlier panel.

All six new schedules continue the same parents as Lag and Focus. Twin removes steering through tilt and the angle limit. Swing adds a suspended load. Gentle lowers the learning rate. Extended stretches Gentle to four times as many updates. Preserve adds a training penalty for changing old actions. Varied keeps this penalty while replacing half the tilt practice with Twin and Swing.

## Eight registered tests

Each comparison uses twelve paired training blocks. Intervals use block resampling. Adjusted p accounts for all eight comparisons. The flight endpoint is mean 20-second reward over both motor delays including recovery.

| Measure | Comparison | Change [95% interval] | Wins | Adjusted p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planar flight | Lag − Twin | 0.1700 [0.1420, 0.2017] | 12/12 | 0.001953 | Yes |
| Planar flight | Swing − Twin | 0.0029 [-0.0102, 0.0139] | 9/12 | 0.291992 | No |
| Crane and cartpole | Lag − Twin | 0.1545 [0.1009, 0.2085] | 12/12 | 0.001953 | Yes |
| Ten previous bodies | Gentle − Lag | 0.0277 [-0.0003, 0.0560] | 9/12 | 0.291992 | No |
| Planar flight | Extended − Gentle | 0.2477 [0.2048, 0.2870] | 12/12 | 0.001953 | Yes |
| Ten previous bodies | Preserve − Extended | 0.0086 [-0.0113, 0.0276] | 6/12 | 0.612793 | No |
| Ten previous bodies | Varied − Preserve | 0.0486 [0.0227, 0.0740] | 10/12 | 0.096436 | No |
| 14 outside tasks | Varied − Preserve | 0.0052 [-0.0007, 0.0106] | 9/12 | 0.291992 | No |

## What changed?

Main averages the usual seven bodies. Previous averages all ten native bodies other than planar flight. Coupled averages crane and cartpole. Hidden measures the last ten seconds after reversal. Outside averages the 14 standard tasks in the second simulator.

| Controller | Main | Planar | Previous | Coupled | Quad | Hidden | Outside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0466 | -0.8666 | -0.0311 | -0.4531 | -0.5147 | 0.5096 | — |
| Long Changing | 0.2596 | -0.8367 | 0.2809 | -0.1219 | -0.4598 | 0.6003 | 0.0832 |
| Lag | 0.2036 | -0.6556 | 0.1814 | 0.0007 | -0.3886 | 0.2826 | 0.0838 |
| Focus | 0.0061 | -0.2691 | -0.0149 | 0.0296 | -0.3841 | -0.2982 | 0.0735 |
| Twin | 0.2345 | -0.8255 | 0.2966 | -0.1538 | -0.4818 | 0.5618 | 0.1041 |
| Swing | 0.2380 | -0.8226 | 0.2984 | -0.1440 | -0.4870 | 0.5540 | 0.0956 |
| Gentle | 0.2260 | -0.6565 | 0.2091 | 0.0066 | -0.4029 | 0.3469 | 0.0867 |
| Extended | 0.2463 | -0.4088 | 0.2531 | 0.1040 | -0.3821 | 0.2745 | 0.0859 |
| Preserve | 0.2635 | -0.4352 | 0.2617 | 0.1081 | -0.3767 | 0.2792 | 0.0880 |
| Varied | 0.2737 | -0.5627 | 0.3104 | 0.0249 | -0.4054 | 0.4512 | 0.0932 |

## How much did older skills change?

Every previous body must have a lower endpoint above −0.05 against the parent. Passing the separate quad check requires all four lower endpoints above zero. The guard checks use Rank as their reference. None of these screens changes the viewer default.

| Controller | Retained | Below margin or uncertain | Quad check |
| --- | ---: | ---: | ---: |
| Lag | No | Polar, Arm, Rover, Tray, Tanks | No |
| Focus | No | Polar, Arm, Tracker, Rover, Tray, Tanks | No |
| Twin | No | Rover, Crane | No |
| Swing | No | Rover, Crane | No |
| Gentle | No | Polar, Arm, Rover, Tray | No |
| Extended | No | Polar, Tracker, Rover, Tray, Tanks | No |
| Preserve | No | Polar, Arm, Rover, Tray, Tanks | No |
| Varied | No | Rover | No |

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Parent | yes | none | none |
| Lag | no | none | Rover, Reversal |
| Focus | no | none | Polar, Arm, Rover, Ring, Feedback, Reversal, Moving, Moving benefit, Early, Late, Change |
| Twin | yes | none | none |
| Swing | yes | none | none |
| Gentle | no | none | Rover |
| Extended | no | none | Rover, Reversal, Late |
| Preserve | no | none | Rover, Reversal |
| Varied | no | none | Rover |

### Differences on the quad

| Controller | Parent, 0 ms | Parent, 40 ms | Zero, 0 ms | Zero, 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Lag | 0.0685 [0.0464, 0.0909] | 0.0739 [0.0471, 0.0982] | -0.1057 [-0.1237, -0.0855] | -0.1310 [-0.1485, -0.1137] |
| Focus | 0.0766 [0.0499, 0.1050] | 0.0747 [0.0543, 0.0951] | -0.0977 [-0.1241, -0.0686] | -0.1302 [-0.1543, -0.1051] |
| Twin | -0.0260 [-0.0487, -0.0027] | -0.0179 [-0.0346, -0.0005] | -0.2003 [-0.2203, -0.1824] | -0.2228 [-0.2350, -0.2110] |
| Swing | -0.0211 [-0.0387, -0.0026] | -0.0334 [-0.0474, -0.0186] | -0.1953 [-0.2100, -0.1804] | -0.2383 [-0.2566, -0.2205] |
| Gentle | 0.0506 [0.0286, 0.0744] | 0.0632 [0.0395, 0.0848] | -0.1236 [-0.1463, -0.1015] | -0.1417 [-0.1637, -0.1201] |
| Extended | 0.0672 [0.0430, 0.0943] | 0.0881 [0.0658, 0.1073] | -0.1070 [-0.1246, -0.0890] | -0.1168 [-0.1360, -0.0969] |
| Preserve | 0.0791 [0.0479, 0.1095] | 0.0871 [0.0582, 0.1149] | -0.0952 [-0.1215, -0.0685] | -0.1178 [-0.1406, -0.0927] |
| Varied | 0.0488 [0.0311, 0.0678] | 0.0599 [0.0424, 0.0781] | -0.1254 [-0.1438, -0.1085] | -0.1450 [-0.1568, -0.1314] |

### Differences from Long Changing on each previous body

| Controller | Body | Change [95% interval] | Wins |
| --- | ---: | ---: | ---: |
| Lag | Polar | -0.2183 [-0.3264, -0.1270] | 0 |
| Lag | Arm | -0.0579 [-0.0934, -0.0207] | 2 |
| Lag | Cartpole | 0.1425 [0.0928, 0.2013] | 12 |
| Lag | Tracker | -0.0287 [-0.0466, -0.0143] | 2 |
| Lag | Quad | 0.0712 [0.0496, 0.0910] | 11 |
| Lag | Rover | -0.4818 [-0.5763, -0.3814] | 0 |
| Lag | Tray | -0.5346 [-0.6363, -0.4349] | 0 |
| Lag | Crane | 0.1027 [0.0085, 0.2022] | 7 |
| Lag | Tanks | -0.0624 [-0.1006, -0.0288] | 2 |
| Lag | Wheel | 0.0727 [-0.0249, 0.1626] | 8 |
| Focus | Polar | -0.7344 [-0.8594, -0.6187] | 0 |
| Focus | Arm | -0.4450 [-0.5162, -0.3722] | 0 |
| Focus | Cartpole | 0.1307 [0.0774, 0.1802] | 11 |
| Focus | Tracker | -0.1079 [-0.1336, -0.0821] | 0 |
| Focus | Quad | 0.0756 [0.0538, 0.0977] | 12 |
| Focus | Rover | -1.2616 [-1.3200, -1.2049] | 0 |
| Focus | Tray | -0.7233 [-0.8264, -0.6027] | 0 |
| Focus | Crane | 0.1722 [0.0585, 0.2908] | 10 |
| Focus | Tanks | -0.2187 [-0.3088, -0.1410] | 0 |
| Focus | Wheel | 0.1542 [0.0455, 0.2570] | 8 |
| Twin | Polar | 0.0105 [-0.0130, 0.0338] | 6 |
| Twin | Arm | 0.0520 [0.0060, 0.0988] | 9 |
| Twin | Cartpole | 0.0099 [-0.0283, 0.0438] | 7 |
| Twin | Tracker | -0.0030 [-0.0180, 0.0101] | 6 |
| Twin | Quad | -0.0220 [-0.0392, -0.0047] | 4 |
| Twin | Rover | -0.2346 [-0.3105, -0.1569] | 0 |
| Twin | Tray | 0.2992 [0.1831, 0.4294] | 12 |
| Twin | Crane | -0.0737 [-0.1328, -0.0224] | 4 |
| Twin | Tanks | 0.0065 [-0.0106, 0.0237] | 7 |
| Twin | Wheel | 0.1122 [0.0267, 0.1885] | 10 |
| Swing | Polar | 0.0022 [-0.0151, 0.0204] | 5 |
| Swing | Arm | 0.0543 [0.0029, 0.0991] | 10 |
| Swing | Cartpole | 0.0408 [0.0119, 0.0672] | 10 |
| Swing | Tracker | -0.0025 [-0.0217, 0.0124] | 7 |
| Swing | Quad | -0.0272 [-0.0415, -0.0119] | 3 |
| Swing | Rover | -0.2329 [-0.2741, -0.1903] | 0 |
| Swing | Tray | 0.2257 [0.0879, 0.3748] | 10 |
| Swing | Crane | -0.0850 [-0.1348, -0.0333] | 2 |
| Swing | Tanks | -0.0007 [-0.0175, 0.0155] | 6 |
| Swing | Wheel | 0.2002 [0.1178, 0.2768] | 10 |
| Gentle | Polar | -0.1696 [-0.2349, -0.1007] | 1 |
| Gentle | Arm | -0.0355 [-0.0806, 0.0086] | 4 |
| Gentle | Cartpole | 0.1820 [0.1351, 0.2231] | 11 |
| Gentle | Tracker | -0.0213 [-0.0416, -0.0070] | 1 |
| Gentle | Quad | 0.0569 [0.0383, 0.0747] | 11 |
| Gentle | Rover | -0.4284 [-0.5288, -0.3215] | 0 |
| Gentle | Tray | -0.4511 [-0.6588, -0.2396] | 2 |
| Gentle | Crane | 0.0750 [0.0166, 0.1437] | 9 |
| Gentle | Tanks | -0.0301 [-0.0492, -0.0124] | 1 |
| Gentle | Wheel | 0.1044 [0.0260, 0.1997] | 11 |
| Extended | Polar | -0.2029 [-0.2794, -0.1290] | 0 |
| Extended | Arm | -0.0028 [-0.0427, 0.0350] | 6 |
| Extended | Cartpole | 0.1989 [0.1587, 0.2430] | 12 |
| Extended | Tracker | -0.0308 [-0.0563, -0.0106] | 2 |
| Extended | Quad | 0.0777 [0.0577, 0.0977] | 12 |
| Extended | Rover | -0.5614 [-0.6763, -0.4407] | 0 |
| Extended | Tray | -0.1337 [-0.2479, -0.0313] | 2 |
| Extended | Crane | 0.2529 [0.1551, 0.3629] | 12 |
| Extended | Tanks | -0.0493 [-0.0755, -0.0254] | 1 |
| Extended | Wheel | 0.1731 [0.0926, 0.2537] | 11 |
| Preserve | Polar | -0.1607 [-0.2370, -0.0955] | 1 |
| Preserve | Arm | -0.0180 [-0.0553, 0.0213] | 5 |
| Preserve | Cartpole | 0.1778 [0.1357, 0.2196] | 12 |
| Preserve | Tracker | -0.0208 [-0.0454, -0.0017] | 3 |
| Preserve | Quad | 0.0831 [0.0568, 0.1083] | 11 |
| Preserve | Rover | -0.4361 [-0.5081, -0.3686] | 0 |
| Preserve | Tray | -0.1600 [-0.2593, -0.0592] | 2 |
| Preserve | Crane | 0.2822 [0.1828, 0.3831] | 11 |
| Preserve | Tanks | -0.0467 [-0.0816, -0.0146] | 4 |
| Preserve | Wheel | 0.1072 [0.0253, 0.2022] | 10 |
| Varied | Polar | -0.0101 [-0.0435, 0.0213] | 6 |
| Varied | Arm | 0.0468 [-0.0099, 0.1002] | 9 |
| Varied | Cartpole | 0.1302 [0.0951, 0.1668] | 12 |
| Varied | Tracker | -0.0115 [-0.0253, 0.0016] | 3 |
| Varied | Quad | 0.0544 [0.0415, 0.0687] | 12 |
| Varied | Rover | -0.3852 [-0.4703, -0.3047] | 0 |
| Varied | Tray | 0.2094 [0.0951, 0.3217] | 11 |
| Varied | Crane | 0.1633 [0.0739, 0.2576] | 10 |
| Varied | Tanks | -0.0099 [-0.0352, 0.0134] | 5 |
| Varied | Wheel | 0.1070 [0.0007, 0.2161] | 10 |

## How well did it fly?

Each row covers 96 starts. The 20 seconds begin the corresponding 60-second visit. First is time to first crash, capped at the visit length. Rates pool time under control and exclude downtime. Scored seconds also exclude the crash ticks and give the denominator for mean target distance. The hover reference ignores the target.

| Controller | Lag ms | Window s | Reward | Clear | Crashes | First s | Crashes/min | Airborne s | Scored s | Distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0 | 20 | -0.8278 | 0 | 1017 | 0.67 | 65.86 | 926.54 | 906.20 | 1.054 |
| Long Changing | 0 | 60 | -0.8221 | 0 | 3020 | 0.67 | 65.49 | 2766.64 | 2706.24 | 1.039 |
| Long Changing | 40 | 20 | -0.8456 | 0 | 1098 | 0.67 | 77.45 | 850.64 | 828.68 | 1.043 |
| Long Changing | 40 | 60 | -0.8413 | 0 | 3282 | 0.67 | 78.58 | 2506.04 | 2440.40 | 1.027 |
| Lag | 0 | 20 | -0.5749 | 2 | 420 | 2.86 | 16.68 | 1510.42 | 1502.02 | 0.964 |
| Lag | 0 | 60 | -0.5370 | 0 | 1126 | 3.38 | 14.55 | 4642.10 | 4619.58 | 0.953 |
| Lag | 40 | 20 | -0.7362 | 0 | 625 | 1.34 | 28.58 | 1311.92 | 1299.42 | 1.110 |
| Lag | 40 | 60 | -0.7253 | 0 | 1792 | 1.34 | 27.00 | 3982.66 | 3946.82 | 1.102 |
| Focus | 0 | 20 | -0.1041 | 26 | 182 | 10.18 | 6.26 | 1743.14 | 1739.50 | 0.621 |
| Focus | 0 | 60 | -0.1047 | 5 | 626 | 15.79 | 7.31 | 5138.68 | 5126.16 | 0.623 |
| Focus | 40 | 20 | -0.4342 | 4 | 408 | 4.07 | 16.11 | 1519.80 | 1511.64 | 0.814 |
| Focus | 40 | 60 | -0.3861 | 0 | 1174 | 4.67 | 15.32 | 4597.34 | 4573.86 | 0.781 |
| Twin | 0 | 20 | -0.8210 | 0 | 1172 | 0.67 | 90.35 | 778.34 | 754.90 | 0.913 |
| Twin | 0 | 60 | -0.8093 | 0 | 3443 | 0.67 | 88.10 | 2344.84 | 2275.98 | 0.899 |
| Twin | 40 | 20 | -0.8301 | 0 | 1182 | 0.67 | 91.49 | 775.20 | 751.56 | 0.926 |
| Twin | 40 | 60 | -0.8327 | 0 | 3538 | 0.67 | 94.13 | 2255.24 | 2184.48 | 0.928 |
| Swing | 0 | 20 | -0.8063 | 0 | 1135 | 0.69 | 83.65 | 814.06 | 791.36 | 0.908 |
| Swing | 0 | 60 | -0.7953 | 0 | 3332 | 0.69 | 81.23 | 2461.14 | 2394.50 | 0.902 |
| Swing | 40 | 20 | -0.8389 | 0 | 1180 | 0.67 | 92.13 | 768.48 | 744.88 | 0.953 |
| Swing | 40 | 60 | -0.8311 | 0 | 3466 | 0.67 | 89.56 | 2322.06 | 2252.74 | 0.943 |
| Gentle | 0 | 20 | -0.5621 | 1 | 446 | 2.24 | 18.08 | 1480.02 | 1471.10 | 0.964 |
| Gentle | 0 | 60 | -0.5459 | 0 | 1246 | 2.25 | 16.52 | 4524.36 | 4499.44 | 0.949 |
| Gentle | 40 | 20 | -0.7509 | 0 | 684 | 1.37 | 32.73 | 1253.78 | 1240.10 | 1.095 |
| Gentle | 40 | 60 | -0.7304 | 0 | 1973 | 1.37 | 31.15 | 3799.86 | 3760.40 | 1.069 |
| Extended | 0 | 20 | -0.3053 | 13 | 247 | 6.34 | 8.84 | 1676.78 | 1671.84 | 0.772 |
| Extended | 0 | 60 | -0.3244 | 2 | 655 | 9.15 | 7.69 | 5111.80 | 5098.70 | 0.819 |
| Extended | 40 | 20 | -0.5123 | 3 | 446 | 2.78 | 18.02 | 1484.66 | 1475.74 | 0.889 |
| Extended | 40 | 60 | -0.4684 | 0 | 1231 | 3.10 | 16.27 | 4540.58 | 4515.96 | 0.857 |
| Preserve | 0 | 20 | -0.3467 | 16 | 272 | 6.15 | 9.86 | 1655.54 | 1650.10 | 0.806 |
| Preserve | 0 | 60 | -0.3240 | 4 | 687 | 9.71 | 8.12 | 5079.14 | 5065.40 | 0.817 |
| Preserve | 40 | 20 | -0.5236 | 0 | 451 | 2.22 | 18.32 | 1477.32 | 1468.30 | 0.889 |
| Preserve | 40 | 60 | -0.4639 | 0 | 1146 | 2.22 | 14.87 | 4624.14 | 4601.22 | 0.864 |
| Varied | 0 | 20 | -0.4651 | 0 | 515 | 1.00 | 21.84 | 1414.86 | 1404.56 | 0.827 |
| Varied | 0 | 60 | -0.3629 | 0 | 1220 | 1.00 | 16.08 | 4551.18 | 4526.78 | 0.793 |
| Varied | 40 | 20 | -0.6604 | 0 | 686 | 0.85 | 33.00 | 1247.42 | 1233.70 | 0.972 |
| Varied | 40 | 60 | -0.5849 | 0 | 1790 | 0.85 | 26.92 | 3989.48 | 3953.68 | 0.917 |
| Zero command | 0 | 20 | -0.8336 | 0 | 864 | 1.30 | 46.15 | 1123.20 | 1105.92 | 1.141 |
| Zero command | 0 | 60 | -0.8275 | 0 | 2496 | 1.30 | 45.88 | 3264.00 | 3214.08 | 1.113 |
| Zero command | 40 | 20 | -0.8336 | 0 | 864 | 1.30 | 46.15 | 1123.20 | 1105.92 | 1.141 |
| Zero command | 40 | 60 | -0.8275 | 0 | 2496 | 1.30 | 45.88 | 3264.00 | 3214.08 | 1.113 |
| Privileged expert | 0 | 20 | 0.7712 | 96 | 0 | 20.00 | 0.00 | 1920.00 | 1920.00 | 0.118 |
| Privileged expert | 0 | 60 | 0.7833 | 96 | 0 | 60.00 | 0.00 | 5760.00 | 5760.00 | 0.115 |
| Privileged expert | 40 | 20 | 0.7719 | 96 | 0 | 20.00 | 0.00 | 1920.00 | 1920.00 | 0.118 |
| Privileged expert | 40 | 60 | 0.7843 | 96 | 0 | 60.00 | 0.00 | 5760.00 | 5760.00 | 0.115 |
| Hover | 0 | 20 | -0.6077 | 96 | 0 | 20.00 | 0.00 | 1920.00 | 1920.00 | 0.930 |
| Hover | 0 | 60 | -0.5990 | 96 | 0 | 60.00 | 0.00 | 5760.00 | 5760.00 | 0.925 |
| Hover | 40 | 20 | -0.6077 | 96 | 0 | 20.00 | 0.00 | 1920.00 | 1920.00 | 0.930 |
| Hover | 40 | 60 | -0.5990 | 96 | 0 | 60.00 | 0.00 | 5760.00 | 5760.00 | 0.925 |

## Scores at the two delays

Pairs show 0 / 40 ms. Zero commands can generate lift. A scripted reference uses privileged information only during evaluation.

### Polar

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.7469 / -0.7469 | — |
| Rank | 0.6671 / 0.4643 | 1.4139 / 1.2112 |
| Long Changing | 0.8391 / 0.7660 | 1.5860 / 1.5128 |
| Lag | 0.6444 / 0.5241 | 1.3912 / 1.2710 |
| Focus | 0.0406 / 0.0957 | 0.7874 / 0.8426 |
| Twin | 0.8528 / 0.7734 | 1.5997 / 1.5202 |
| Swing | 0.8491 / 0.7604 | 1.5959 / 1.5072 |
| Gentle | 0.6793 / 0.5865 | 1.4262 / 1.3333 |
| Extended | 0.6354 / 0.5640 | 1.3823 / 1.3108 |
| Preserve | 0.6966 / 0.5871 | 1.4435 / 1.3340 |
| Varied | 0.8552 / 0.7297 | 1.6021 / 1.4766 |

### Arm

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.7708 / -0.7708 | — |
| Privileged expert | 0.6672 / 0.6392 | 1.4380 / 1.4100 |
| Rank | 0.1613 / 0.1021 | 0.9321 / 0.8729 |
| Long Changing | 0.3928 / 0.3322 | 1.1636 / 1.1030 |
| Lag | 0.3179 / 0.2912 | 1.0887 / 1.0620 |
| Focus | -0.1070 / -0.0579 | 0.6638 / 0.7129 |
| Twin | 0.4345 / 0.3945 | 1.2054 / 1.1653 |
| Swing | 0.4714 / 0.3620 | 1.2423 / 1.1329 |
| Gentle | 0.3659 / 0.2881 | 1.1367 / 1.0590 |
| Extended | 0.3695 / 0.3499 | 1.1403 / 1.1207 |
| Preserve | 0.3303 / 0.3587 | 1.1011 / 1.1295 |
| Varied | 0.4310 / 0.3876 | 1.2018 / 1.1585 |

### Raw drone

| Controller | Reward | Above zero | Events | Clear visits |
| --- | ---: | ---: | ---: | ---: |
| Zero command | -0.8336 / -0.8336 | — | 864 / 864 | 0 / 0 |
| Privileged expert | 0.7712 / 0.7719 | 1.6048 / 1.6055 | 0 / 0 | 96 / 96 |
| Rank | -0.8660 / -0.8673 | -0.0324 / -0.0337 | 1189 / 1202 | 0 / 0 |
| Long Changing | -0.8278 / -0.8456 | 0.0059 / -0.0120 | 1017 / 1098 | 0 / 0 |
| Lag | -0.5749 / -0.7362 | 0.2587 / 0.0974 | 420 / 625 | 2 / 0 |
| Focus | -0.1041 / -0.4342 | 0.7296 / 0.3994 | 182 / 408 | 26 / 4 |
| Twin | -0.8210 / -0.8301 | 0.0127 / 0.0035 | 1172 / 1182 | 0 / 0 |
| Swing | -0.8063 / -0.8389 | 0.0273 / -0.0053 | 1135 / 1180 | 0 / 0 |
| Gentle | -0.5621 / -0.7509 | 0.2715 / 0.0828 | 446 / 684 | 1 / 0 |
| Extended | -0.3053 / -0.5123 | 0.5284 / 0.3213 | 247 / 446 | 13 / 3 |
| Preserve | -0.3467 / -0.5236 | 0.4870 / 0.3100 | 272 / 451 | 16 / 0 |
| Varied | -0.4651 / -0.6604 | 0.3686 / 0.1732 | 515 / 686 | 0 / 0 |

### Cartpole

| Controller | Reward | Above zero | Events | Clear visits |
| --- | ---: | ---: | ---: | ---: |
| Zero command | -0.0977 / -0.0977 | — | 1022 / 1022 | 0 / 0 |
| Privileged expert | 0.9996 / 0.9995 | 1.0973 / 1.0973 | 0 / 0 | 96 / 96 |
| Rank | -0.0538 / -0.1532 | 0.0439 / -0.0555 | 980 / 1082 | 0 / 0 |
| Long Changing | 0.5061 / 0.3700 | 0.6039 / 0.4678 | 432 / 552 | 1 / 0 |
| Lag | 0.6069 / 0.5542 | 0.7046 / 0.6520 | 333 / 379 | 3 / 0 |
| Focus | 0.6112 / 0.5264 | 0.7089 / 0.6242 | 329 / 399 | 5 / 1 |
| Twin | 0.4814 / 0.4145 | 0.5792 / 0.5122 | 454 / 514 | 1 / 1 |
| Swing | 0.5105 / 0.4472 | 0.6083 / 0.5450 | 421 / 477 | 2 / 1 |
| Gentle | 0.6691 / 0.5711 | 0.7668 / 0.6688 | 272 / 361 | 2 / 3 |
| Extended | 0.6549 / 0.6192 | 0.7526 / 0.7170 | 285 / 313 | 4 / 3 |
| Preserve | 0.6357 / 0.5960 | 0.7335 / 0.6938 | 302 / 337 | 10 / 5 |
| Varied | 0.6384 / 0.4982 | 0.7362 / 0.5960 | 302 / 432 | 4 / 1 |

### Tracker

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.3915 / -0.3915 | — |
| Privileged expert | 0.7734 / 0.7685 | 1.1648 / 1.1600 |
| Rank | 0.6675 / 0.6066 | 1.0590 / 0.9981 |
| Long Changing | 0.8720 / 0.8625 | 1.2635 / 1.2540 |
| Lag | 0.8440 / 0.8331 | 1.2355 / 1.2246 |
| Focus | 0.7637 / 0.7550 | 1.1552 / 1.1465 |
| Twin | 0.8738 / 0.8548 | 1.2652 / 1.2463 |
| Swing | 0.8750 / 0.8546 | 1.2664 / 1.2461 |
| Gentle | 0.8512 / 0.8408 | 1.2426 / 1.2322 |
| Extended | 0.8391 / 0.8338 | 1.2306 / 1.2253 |
| Preserve | 0.8458 / 0.8471 | 1.2373 / 1.2386 |
| Varied | 0.8696 / 0.8420 | 1.2610 / 1.2335 |

### Quad

| Controller | Reward | Above zero | Events | Clear visits |
| --- | ---: | ---: | ---: | ---: |
| Zero command | -0.2702 / -0.2702 | — | 672 / 672 | 0 / 0 |
| Privileged expert | 0.2656 / 0.2540 | 0.5358 / 0.5242 | 0 / 9 | 96 / 87 |
| Rank | -0.5077 / -0.5216 | -0.2375 / -0.2514 | 959 / 995 | 0 / 0 |
| Long Changing | -0.4445 / -0.4751 | -0.1742 / -0.2049 | 838 / 889 | 0 / 0 |
| Lag | -0.3760 / -0.4012 | -0.1057 / -0.1310 | 704 / 738 | 0 / 0 |
| Focus | -0.3679 / -0.4004 | -0.0977 / -0.1302 | 689 / 757 | 0 / 0 |
| Twin | -0.4705 / -0.4930 | -0.2003 / -0.2228 | 896 / 946 | 0 / 0 |
| Swing | -0.4655 / -0.5085 | -0.1953 / -0.2383 | 891 / 967 | 0 / 0 |
| Gentle | -0.3938 / -0.4119 | -0.1236 / -0.1417 | 732 / 767 | 0 / 0 |
| Extended | -0.3772 / -0.3870 | -0.1070 / -0.1168 | 706 / 739 | 0 / 0 |
| Preserve | -0.3654 / -0.3880 | -0.0952 / -0.1178 | 689 / 743 | 0 / 0 |
| Varied | -0.3956 / -0.4152 | -0.1254 / -0.1450 | 750 / 776 | 0 / 0 |

### Rover

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.8965 / -0.8965 | — |
| Rank | 0.5053 / 0.4480 | 1.4018 / 1.3445 |
| Long Changing | 0.6927 / 0.5945 | 1.5892 / 1.4909 |
| Lag | 0.0383 / 0.2852 | 0.9348 / 1.1817 |
| Focus | -0.6706 / -0.5653 | 0.2259 / 0.3312 |
| Twin | 0.4031 / 0.4148 | 1.2996 / 1.3113 |
| Swing | 0.3822 / 0.4393 | 1.2787 / 1.3357 |
| Gentle | 0.0534 / 0.3770 | 0.9499 / 1.2735 |
| Extended | -0.0200 / 0.1845 | 0.8764 / 1.0810 |
| Preserve | 0.1763 / 0.2387 | 1.0728 / 1.1352 |
| Varied | 0.1343 / 0.3826 | 1.0307 / 1.2791 |

### Tray

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.7774 / -0.7774 | — |
| Rank | -0.7333 / -0.8294 | 0.0441 / -0.0520 |
| Long Changing | 0.6395 / 0.3133 | 1.4169 / 1.0907 |
| Lag | 0.1669 / -0.2832 | 0.9442 / 0.4941 |
| Focus | -0.3547 / -0.1392 | 0.4227 / 0.6382 |
| Twin | 0.8262 / 0.7251 | 1.6035 / 1.5025 |
| Swing | 0.7703 / 0.6338 | 1.5477 / 1.4112 |
| Gentle | 0.1747 / -0.1240 | 0.9521 / 0.6534 |
| Extended | 0.3842 / 0.3013 | 1.1616 / 1.0786 |
| Preserve | 0.3475 / 0.2853 | 1.1249 / 1.0627 |
| Varied | 0.7669 / 0.6047 | 1.5443 / 1.3821 |

### Crane

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.8093 / -0.8093 | — |
| Rank | -0.8127 / -0.7926 | -0.0035 / 0.0167 |
| Long Changing | -0.6577 / -0.7059 | 0.1515 / 0.1033 |
| Lag | -0.5819 / -0.5765 | 0.2274 / 0.2328 |
| Focus | -0.5429 / -0.4765 | 0.2664 / 0.3328 |
| Twin | -0.6667 / -0.8445 | 0.1426 / -0.0352 |
| Swing | -0.7353 / -0.7985 | 0.0740 / 0.0107 |
| Gentle | -0.5889 / -0.6249 | 0.2204 / 0.1844 |
| Extended | -0.4339 / -0.4240 | 0.3753 / 0.3852 |
| Preserve | -0.4330 / -0.3663 | 0.3763 / 0.4429 |
| Varied | -0.4989 / -0.5381 | 0.3103 / 0.2712 |

### Tanks

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.2205 / -0.2205 | — |
| Rank | 0.6593 / 0.6486 | 0.8798 / 0.8691 |
| Long Changing | 0.8252 / 0.8209 | 1.0457 / 1.0414 |
| Lag | 0.7694 / 0.7519 | 0.9899 / 0.9724 |
| Focus | 0.6324 / 0.5763 | 0.8529 / 0.7968 |
| Twin | 0.8319 / 0.8272 | 1.0524 / 1.0478 |
| Swing | 0.8290 / 0.8158 | 1.0495 / 1.0363 |
| Gentle | 0.7967 / 0.7891 | 1.0172 / 1.0096 |
| Extended | 0.7671 / 0.7804 | 0.9876 / 1.0010 |
| Preserve | 0.7792 / 0.7735 | 0.9998 / 0.9940 |
| Varied | 0.8181 / 0.8081 | 1.0386 / 1.0286 |

### Wheel

| Controller | Reward | Above zero |
| --- | ---: | ---: |
| Zero command | -0.5978 / -0.5978 | — |
| Rank | -0.5609 / -0.5861 | 0.0369 / 0.0117 |
| Long Changing | -0.4165 / -0.5089 | 0.1814 / 0.0889 |
| Lag | -0.3610 / -0.4190 | 0.2368 / 0.1789 |
| Focus | -0.3053 / -0.3116 | 0.2926 / 0.2862 |
| Twin | -0.2943 / -0.4066 | 0.3035 / 0.1912 |
| Swing | -0.1662 / -0.3587 | 0.4316 / 0.2391 |
| Gentle | -0.3373 / -0.3792 | 0.2605 / 0.2187 |
| Extended | -0.2752 / -0.3039 | 0.3226 / 0.2940 |
| Preserve | -0.3500 / -0.3610 | 0.2479 / 0.2368 |
| Varied | -0.2940 / -0.4174 | 0.3038 / 0.1804 |

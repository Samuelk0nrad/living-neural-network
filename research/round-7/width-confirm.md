# Does the improvement hold after retraining? · Wide model with smaller steps

**The new method did not pass all transfer checks.**
Only the [development nominee](width.md), `inverse-largest-signed`,
entered this [confirmation](learning-protocol.md). Each new model has
1,075,130 weights. Training seeds 740–751 and simulation
starts 102000–102095 were reserved for this test. Each fit controlled
the same eight starts per body as its references. The CPU references
share identical weights and differ only in reward history. Zero commands
give a separate performance check. We selected no live file here.

The matched GPU reference differs only in the size of the Adam steps.

## Primary comparison

Positive changes mean higher seven-body reward. Fits count the number
of trained pairs that improved. A model must improve the mean and
win at least ten pairs at both timings against all 3 references.
Check each failure count and consistent losses separately. The intervals
use paired resampling of the twelve fits with seed 7325.

| Reference | Ordinary | Fits | 40 ms | Fits | More failures | Consistent losses | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Matched GPU control | +0.0144 [-0.0008, +0.0288] | 9/12 | +0.0020 [-0.0148, +0.0179] | 6/12 | Quadcopter | Tanks after target swap | No |
| Fixed 8 | +0.0313 [+0.0177, +0.0457] | 11/12 | +0.1230 [+0.1038, +0.1427] | 12/12 | Cart and pole, Quadcopter | Quadcopter, Reaction wheel | No |
| Adaptive 8/16 | +0.0197 [+0.0077, +0.0301] | 10/12 | +0.1168 [+0.1015, +0.1313] | 12/12 | Cart and pole, Quadcopter | Cart and pole, Tanks after target swap, Reaction wheel | No |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — Tanks after target swap, Quadcopter, Reaction wheel, Cart and pole
- Increased ordinary failures — Quadcopter, Cart and pole
- Change the general training recipe — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Wide model with smaller steps | +0.0730 | -0.6207 | -0.7921 | +0.6557 | -0.6324 | 1176 | 1022 | 999 |
| Ordinary | Matched GPU control | +0.0586 | -0.6918 | -0.8089 | +0.6693 | -0.6338 | 1185 | 1066 | 993 |
| Ordinary | Fixed 8 | +0.0417 | -0.7914 | -0.8026 | +0.6627 | -0.5685 | 1201 | 989 | 955 |
| Ordinary | Adaptive 8/16 | +0.0533 | -0.7999 | -0.7913 | +0.6732 | -0.5933 | 1193 | 969 | 973 |
| Ordinary | Zero commands | -0.5653 | -0.7598 | -0.7853 | -0.1880 | -0.6204 | 864 | 1024 | 672 |
| 40 ms delay | Wide model with smaller steps | +0.0057 | -0.7892 | -0.8350 | +0.6564 | -0.6490 | 1182 | 1143 | 1025 |
| 40 ms delay | Matched GPU control | +0.0037 | -0.7983 | -0.8132 | +0.6612 | -0.6374 | 1194 | 1154 | 1012 |
| 40 ms delay | Fixed 8 | -0.1173 | -0.8810 | -0.7381 | +0.6285 | -0.5841 | 1173 | 1088 | 986 |
| 40 ms delay | Adaptive 8/16 | -0.1111 | -0.8838 | -0.7182 | +0.6417 | -0.6009 | 1173 | 1106 | 1010 |
| 60 ms delay | Wide model with smaller steps | -0.0831 | -0.8520 | -0.8231 | +0.6356 | -0.6800 | 1211 | 1152 | 1021 |
| 60 ms delay | Matched GPU control | -0.0881 | -0.8860 | -0.7824 | +0.6399 | -0.6729 | 1191 | 1197 | 1014 |
| 60 ms delay | Fixed 8 | -0.2221 | -0.9227 | -0.5830 | +0.5931 | -0.6260 | 1187 | 1141 | 997 |
| 60 ms delay | Adaptive 8/16 | -0.2174 | -0.9226 | -0.5495 | +0.6016 | -0.6693 | 1184 | 1165 | 1005 |
| 60 ms begins halfway | Wide model with smaller steps | -0.0071 | -0.6819 | -0.8128 | +0.5170 | -0.9661 | 1194 | 1047 | 996 |
| 60 ms begins halfway | Matched GPU control | -0.0211 | -0.7972 | -0.7953 | +0.5415 | -0.9694 | 1190 | 1098 | 998 |
| 60 ms begins halfway | Fixed 8 | -0.1375 | -0.8950 | -0.6297 | +0.5009 | -0.8948 | 1197 | 1000 | 969 |
| 60 ms begins halfway | Adaptive 8/16 | -0.1322 | -0.9025 | -0.6393 | +0.4904 | -0.9423 | 1195 | 1006 | 990 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Wide model with smaller steps against matched gpu control

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0730 | +0.0586 | +0.0144 | [-0.0008, +0.0288] | 372/672 | 9/12 |
| Telescoping arm | +0.6845 | +0.6508 | +0.0336 | [+0.0032, +0.0667] | 69/96 | 10/12 |
| Reaching arm | +0.1412 | +0.1564 | -0.0152 | [-0.0530, +0.0211] | 43/96 | 4/12 |
| Planar drone | -0.8525 | -0.8520 | -0.0005 | [-0.0055, +0.0044] | 44/96 | 6/12 |
| Cart and pole | -0.0980 | -0.1430 | +0.0450 | [+0.0079, +0.0887] | 58/96 | 10/12 |
| Tracker | +0.6733 | +0.6501 | +0.0232 | [+0.0086, +0.0408] | 59/96 | 10/12 |
| Quadcopter | -0.5331 | -0.5312 | -0.0019 | [-0.0120, +0.0078] | 48/96 | 6/12 |
| Rover | +0.4955 | +0.4788 | +0.0166 | [-0.0732, +0.1001] | 51/96 | 8/12 |
| Tilting tray | -0.6207 | -0.6918 | +0.0711 | [+0.0332, +0.1076] | 62/96 | 10/12 |
| Overhead crane | -0.7921 | -0.8089 | +0.0168 | [-0.0194, +0.0589] | 54/96 | 4/12 |
| Connected tanks | +0.6557 | +0.6693 | -0.0136 | [-0.0387, +0.0083] | 41/96 | 6/12 |
| Reaction wheel | -0.6324 | -0.6338 | +0.0014 | [-0.0329, +0.0373] | 56/96 | 5/12 |
| Center | +0.8715 | +0.8599 | +0.0116 | [-0.0013, +0.0239] | 229/384 | 10/12 |
| Ring | +0.5978 | +0.5741 | +0.0236 | [+0.0075, +0.0384] | 219/384 | 10/12 |
| After reversal | +0.4216 | +0.4039 | +0.0177 | [-0.0098, +0.0453] | 210/384 | 7/12 |
| Ring feedback benefit | +1.0070 | +0.9601 | +0.0469 | [+0.0296, +0.0648] | 230/384 | 12/12 |
| Moving goal | +0.4289 | +0.4202 | +0.0087 | [-0.0146, +0.0308] | 52/96 | 8/12 |
| Moving feedback benefit | +0.1525 | +0.1477 | +0.0047 | [-0.0211, +0.0290] | 56/96 | 7/12 |
| Motor reversal, first 2 s | +0.2639 | +0.2820 | -0.0181 | [-0.0593, +0.0207] | 136/288 | 5/12 |
| Motor reversal, last 10 s | +0.4733 | +0.4627 | +0.0106 | [-0.0219, +0.0378] | 152/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4871 | +0.4806 | +0.0065 | [-0.0329, +0.0388] | 153/288 | 7/12 |
| Unchanged motors, same 10 s | +0.5312 | +0.5228 | +0.0084 | [-0.0184, +0.0336] | 147/288 | 8/12 |
| Effect of motor reversal, first 2 s | -0.2232 | -0.1986 | -0.0246 | [-0.0538, +0.0053] | 138/288 | 3/12 |
| Effect of motor reversal, last 10 s | -0.0579 | -0.0601 | +0.0022 | [-0.0192, +0.0215] | 143/288 | 7/12 |
| Telescoping arm, 40 ms delay | +0.5062 | +0.4928 | +0.0133 | [-0.0338, +0.0518] | 62/96 | 8/12 |
| Reaching arm, 40 ms delay | +0.1094 | +0.1198 | -0.0105 | [-0.0365, +0.0128] | 46/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8498 | -0.8492 | -0.0006 | [-0.0044, +0.0040] | 48/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.2208 | -0.2280 | +0.0072 | [-0.0298, +0.0463] | 48/96 | 6/12 |
| Tracker, 40 ms delay | +0.6308 | +0.6227 | +0.0081 | [-0.0036, +0.0201] | 55/96 | 8/12 |
| Quadcopter, 40 ms delay | -0.5382 | -0.5353 | -0.0029 | [-0.0166, +0.0109] | 48/96 | 4/12 |
| Rover, 40 ms delay | +0.4023 | +0.4027 | -0.0004 | [-0.0624, +0.0626] | 51/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.7892 | -0.7983 | +0.0090 | [-0.0253, +0.0418] | 53/96 | 8/12 |
| Overhead crane, 40 ms delay | -0.8350 | -0.8132 | -0.0218 | [-0.0639, +0.0180] | 46/96 | 6/12 |
| Connected tanks, 40 ms delay | +0.6564 | +0.6612 | -0.0048 | [-0.0185, +0.0082] | 55/96 | 4/12 |
| Reaction wheel, 40 ms delay | -0.6490 | -0.6374 | -0.0117 | [-0.0270, +0.0082] | 44/96 | 3/12 |
| Seven bodies with 40 ms delay | +0.0057 | +0.0037 | +0.0020 | [-0.0148, +0.0179] | 358/672 | 6/12 |
| Telescoping arm, 60 ms delay | +0.0151 | -0.0010 | +0.0161 | [-0.1009, +0.1256] | 54/96 | 7/12 |
| Reaching arm, 60 ms delay | +0.0148 | +0.0449 | -0.0301 | [-0.0559, -0.0033] | 40/96 | 3/12 |
| Planar drone, 60 ms delay | -0.8516 | -0.8478 | -0.0038 | [-0.0092, +0.0019] | 36/96 | 3/12 |
| Cart and pole, 60 ms delay | -0.2255 | -0.2783 | +0.0528 | [+0.0266, +0.0770] | 60/96 | 10/12 |
| Tracker, 60 ms delay | +0.6068 | +0.5838 | +0.0230 | [+0.0076, +0.0369] | 62/96 | 9/12 |
| Quadcopter, 60 ms delay | -0.5415 | -0.5318 | -0.0098 | [-0.0198, +0.0008] | 41/96 | 4/12 |
| Rover, 60 ms delay | +0.4004 | +0.4132 | -0.0128 | [-0.0838, +0.0499] | 59/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8520 | -0.8860 | +0.0340 | [+0.0101, +0.0581] | 65/96 | 10/12 |
| Overhead crane, 60 ms delay | -0.8231 | -0.7824 | -0.0408 | [-0.0788, -0.0060] | 52/96 | 4/12 |
| Connected tanks, 60 ms delay | +0.6356 | +0.6399 | -0.0043 | [-0.0202, +0.0097] | 49/96 | 7/12 |
| Reaction wheel, 60 ms delay | -0.6800 | -0.6729 | -0.0070 | [-0.0312, +0.0174] | 47/96 | 5/12 |
| Seven bodies with 60 ms delay | -0.0831 | -0.0881 | +0.0051 | [-0.0161, +0.0249] | 352/672 | 6/12 |
| Telescoping arm, 60 ms begins halfway | +0.3229 | +0.2424 | +0.0805 | [+0.0015, +0.1703] | 60/96 | 9/12 |
| Reaching arm, 60 ms begins halfway | +0.0334 | +0.0310 | +0.0024 | [-0.0598, +0.0652] | 46/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8575 | -0.8587 | +0.0012 | [-0.0085, +0.0113] | 49/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3308 | -0.3514 | +0.0206 | [-0.0101, +0.0509] | 55/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.6098 | +0.6112 | -0.0014 | [-0.0143, +0.0128] | 48/96 | 5/12 |
| Quadcopter, 60 ms begins halfway | -0.5761 | -0.5868 | +0.0106 | [-0.0042, +0.0251] | 53/96 | 10/12 |
| Rover, 60 ms begins halfway | +0.7488 | +0.7648 | -0.0160 | [-0.0669, +0.0241] | 41/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.6819 | -0.7972 | +0.1153 | [+0.0590, +0.1655] | 63/96 | 10/12 |
| Overhead crane, 60 ms begins halfway | -0.8128 | -0.7953 | -0.0175 | [-0.0559, +0.0202] | 50/96 | 5/12 |
| Connected tanks, 60 ms begins halfway | +0.5170 | +0.5415 | -0.0245 | [-0.0502, +0.0021] | 40/96 | 3/12 |
| Reaction wheel, 60 ms begins halfway | -0.9661 | -0.9694 | +0.0033 | [-0.0155, +0.0220] | 51/96 | 6/12 |
| New 60 ms delay, final 10 s | -0.0071 | -0.0211 | +0.0140 | [-0.0046, +0.0324] | 352/672 | 8/12 |
| Equal average, ordinary and 40 ms | +0.0393 | +0.0311 | +0.0082 | [-0.0066, +0.0219] | 372/672 | 8/12 |
| Effect of new delay, final 10 s | -0.1063 | -0.1060 | -0.0003 | [-0.0124, +0.0133] | 347/672 | 6/12 |
| Tanks after target swap | +0.5388 | +0.5695 | -0.0307 | [-0.0524, -0.0070] | 37/96 | 2/12 |

## Wide model with smaller steps against fixed 8

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0730 | +0.0417 | +0.0313 | [+0.0177, +0.0457] | 409/672 | 11/12 |
| Telescoping arm | +0.6845 | +0.5059 | +0.1786 | [+0.1533, +0.2049] | 93/96 | 12/12 |
| Reaching arm | +0.1412 | +0.1123 | +0.0290 | [-0.0024, +0.0604] | 64/96 | 7/12 |
| Planar drone | -0.8525 | -0.8556 | +0.0032 | [-0.0003, +0.0078] | 53/96 | 9/12 |
| Cart and pole | -0.0980 | -0.0621 | -0.0359 | [-0.0797, +0.0105] | 46/96 | 3/12 |
| Tracker | +0.6733 | +0.6435 | +0.0298 | [+0.0173, +0.0437] | 68/96 | 11/12 |
| Quadcopter | -0.5331 | -0.5137 | -0.0194 | [-0.0311, -0.0077] | 37/96 | 2/12 |
| Rover | +0.4955 | +0.4617 | +0.0338 | [-0.0482, +0.1305] | 48/96 | 7/12 |
| Tilting tray | -0.6207 | -0.7914 | +0.1708 | [+0.1406, +0.2020] | 82/96 | 12/12 |
| Overhead crane | -0.7921 | -0.8026 | +0.0105 | [-0.0449, +0.0661] | 47/96 | 6/12 |
| Connected tanks | +0.6557 | +0.6627 | -0.0070 | [-0.0270, +0.0100] | 40/96 | 7/12 |
| Reaction wheel | -0.6324 | -0.5685 | -0.0639 | [-0.1060, -0.0217] | 40/96 | 2/12 |
| Center | +0.8715 | +0.7719 | +0.0996 | [+0.0793, +0.1193] | 346/384 | 12/12 |
| Ring | +0.5978 | +0.3974 | +0.2003 | [+0.1799, +0.2238] | 339/384 | 12/12 |
| After reversal | +0.4216 | +0.2335 | +0.1881 | [+0.1698, +0.2058] | 326/384 | 12/12 |
| Ring feedback benefit | +1.0070 | +0.6757 | +0.3313 | [+0.3070, +0.3593] | 366/384 | 12/12 |
| Moving goal | +0.4289 | +0.3673 | +0.0616 | [+0.0366, +0.0902] | 60/96 | 12/12 |
| Moving feedback benefit | +0.1525 | +0.1243 | +0.0282 | [+0.0062, +0.0564] | 59/96 | 8/12 |
| Motor reversal, first 2 s | +0.2639 | +0.2586 | +0.0053 | [-0.0383, +0.0509] | 157/288 | 7/12 |
| Motor reversal, last 10 s | +0.4733 | +0.4500 | +0.0234 | [-0.0101, +0.0588] | 172/288 | 10/12 |
| Unchanged motors, same 2 s | +0.4871 | +0.4623 | +0.0248 | [-0.0119, +0.0678] | 173/288 | 7/12 |
| Unchanged motors, same 10 s | +0.5312 | +0.4981 | +0.0332 | [+0.0079, +0.0603] | 184/288 | 10/12 |
| Effect of motor reversal, first 2 s | -0.2232 | -0.2037 | -0.0195 | [-0.0405, +0.0032] | 143/288 | 3/12 |
| Effect of motor reversal, last 10 s | -0.0579 | -0.0481 | -0.0098 | [-0.0279, +0.0066] | 133/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.5062 | -0.2134 | +0.7196 | [+0.6317, +0.8082] | 95/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.1094 | +0.0383 | +0.0710 | [+0.0410, +0.1009] | 70/96 | 11/12 |
| Planar drone, 40 ms delay | -0.8498 | -0.8478 | -0.0020 | [-0.0069, +0.0026] | 42/96 | 4/12 |
| Cart and pole, 40 ms delay | -0.2208 | -0.1678 | -0.0530 | [-0.1016, -0.0089] | 40/96 | 4/12 |
| Tracker, 40 ms delay | +0.6308 | +0.5147 | +0.1161 | [+0.1047, +0.1273] | 94/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5382 | -0.5234 | -0.0148 | [-0.0260, -0.0037] | 36/96 | 2/12 |
| Rover, 40 ms delay | +0.4023 | +0.3785 | +0.0239 | [-0.0419, +0.0877] | 53/96 | 8/12 |
| Tilting tray, 40 ms delay | -0.7892 | -0.8810 | +0.0918 | [+0.0675, +0.1186] | 79/96 | 12/12 |
| Overhead crane, 40 ms delay | -0.8350 | -0.7381 | -0.0969 | [-0.1583, -0.0335] | 44/96 | 3/12 |
| Connected tanks, 40 ms delay | +0.6564 | +0.6285 | +0.0279 | [+0.0100, +0.0468] | 68/96 | 11/12 |
| Reaction wheel, 40 ms delay | -0.6490 | -0.5841 | -0.0649 | [-0.1061, -0.0252] | 29/96 | 2/12 |
| Seven bodies with 40 ms delay | +0.0057 | -0.1173 | +0.1230 | [+0.1038, +0.1427] | 430/672 | 12/12 |
| Telescoping arm, 60 ms delay | +0.0151 | -0.7133 | +0.7284 | [+0.6460, +0.8097] | 93/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0148 | -0.0227 | +0.0375 | [+0.0009, +0.0753] | 59/96 | 8/12 |
| Planar drone, 60 ms delay | -0.8516 | -0.8510 | -0.0007 | [-0.0046, +0.0028] | 46/96 | 7/12 |
| Cart and pole, 60 ms delay | -0.2255 | -0.2254 | -0.0000 | [-0.0248, +0.0227] | 41/96 | 7/12 |
| Tracker, 60 ms delay | +0.6068 | +0.4304 | +0.1765 | [+0.1532, +0.2016] | 95/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5415 | -0.5271 | -0.0144 | [-0.0286, +0.0004] | 44/96 | 3/12 |
| Rover, 60 ms delay | +0.4004 | +0.3548 | +0.0456 | [-0.0374, +0.1230] | 58/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8520 | -0.9227 | +0.0707 | [+0.0485, +0.0925] | 79/96 | 12/12 |
| Overhead crane, 60 ms delay | -0.8231 | -0.5830 | -0.2402 | [-0.3026, -0.1852] | 18/96 | 0/12 |
| Connected tanks, 60 ms delay | +0.6356 | +0.5931 | +0.0425 | [+0.0227, +0.0622] | 73/96 | 10/12 |
| Reaction wheel, 60 ms delay | -0.6800 | -0.6260 | -0.0540 | [-0.0796, -0.0254] | 23/96 | 2/12 |
| Seven bodies with 60 ms delay | -0.0831 | -0.2221 | +0.1390 | [+0.1264, +0.1503] | 436/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.3229 | -0.4160 | +0.7389 | [+0.6635, +0.8132] | 96/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0334 | -0.0252 | +0.0586 | [+0.0081, +0.1073] | 63/96 | 9/12 |
| Planar drone, 60 ms begins halfway | -0.8575 | -0.8543 | -0.0032 | [-0.0115, +0.0050] | 47/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3308 | -0.2691 | -0.0618 | [-0.0846, -0.0334] | 31/96 | 1/12 |
| Tracker, 60 ms begins halfway | +0.6098 | +0.4536 | +0.1562 | [+0.1329, +0.1836] | 87/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5761 | -0.5613 | -0.0148 | [-0.0254, -0.0035] | 40/96 | 3/12 |
| Rover, 60 ms begins halfway | +0.7488 | +0.7101 | +0.0387 | [-0.0211, +0.1176] | 68/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.6819 | -0.8950 | +0.2132 | [+0.1762, +0.2540] | 84/96 | 12/12 |
| Overhead crane, 60 ms begins halfway | -0.8128 | -0.6297 | -0.1831 | [-0.2684, -0.1078] | 32/96 | 1/12 |
| Connected tanks, 60 ms begins halfway | +0.5170 | +0.5009 | +0.0161 | [-0.0125, +0.0431] | 48/96 | 6/12 |
| Reaction wheel, 60 ms begins halfway | -0.9661 | -0.8948 | -0.0713 | [-0.0920, -0.0533] | 21/96 | 0/12 |
| New 60 ms delay, final 10 s | -0.0071 | -0.1375 | +0.1304 | [+0.1160, +0.1464] | 432/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0393 | -0.0378 | +0.0771 | [+0.0638, +0.0913] | 419/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1063 | -0.2094 | +0.1030 | [+0.0905, +0.1164] | 414/672 | 12/12 |
| Tanks after target swap | +0.5388 | +0.5613 | -0.0225 | [-0.0483, +0.0004] | 39/96 | 4/12 |

## Wide model with smaller steps against adaptive 8/16

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0730 | +0.0533 | +0.0197 | [+0.0077, +0.0301] | 384/672 | 10/12 |
| Telescoping arm | +0.6845 | +0.5252 | +0.1593 | [+0.1290, +0.1882] | 91/96 | 12/12 |
| Reaching arm | +0.1412 | +0.1403 | +0.0009 | [-0.0316, +0.0311] | 55/96 | 8/12 |
| Planar drone | -0.8525 | -0.8534 | +0.0009 | [-0.0040, +0.0064] | 50/96 | 6/12 |
| Cart and pole | -0.0980 | -0.0396 | -0.0584 | [-0.0976, -0.0170] | 43/96 | 2/12 |
| Tracker | +0.6733 | +0.6551 | +0.0183 | [+0.0057, +0.0319] | 57/96 | 9/12 |
| Quadcopter | -0.5331 | -0.5260 | -0.0071 | [-0.0191, +0.0043] | 41/96 | 5/12 |
| Rover | +0.4955 | +0.4714 | +0.0241 | [-0.0547, +0.1096] | 47/96 | 6/12 |
| Tilting tray | -0.6207 | -0.7999 | +0.1792 | [+0.1463, +0.2125] | 82/96 | 12/12 |
| Overhead crane | -0.7921 | -0.7913 | -0.0007 | [-0.0519, +0.0526] | 42/96 | 6/12 |
| Connected tanks | +0.6557 | +0.6732 | -0.0175 | [-0.0389, -0.0004] | 39/96 | 6/12 |
| Reaction wheel | -0.6324 | -0.5933 | -0.0391 | [-0.0695, -0.0071] | 41/96 | 2/12 |
| Center | +0.8715 | +0.8059 | +0.0656 | [+0.0505, +0.0818] | 317/384 | 12/12 |
| Ring | +0.5978 | +0.5272 | +0.0706 | [+0.0533, +0.0878] | 254/384 | 12/12 |
| After reversal | +0.4216 | +0.3196 | +0.1020 | [+0.0704, +0.1380] | 279/384 | 12/12 |
| Ring feedback benefit | +1.0070 | +0.8493 | +0.1576 | [+0.1282, +0.1880] | 288/384 | 12/12 |
| Moving goal | +0.4289 | +0.3831 | +0.0458 | [+0.0150, +0.0744] | 62/96 | 9/12 |
| Moving feedback benefit | +0.1525 | +0.1352 | +0.0173 | [-0.0150, +0.0465] | 51/96 | 8/12 |
| Motor reversal, first 2 s | +0.2639 | +0.2828 | -0.0189 | [-0.0865, +0.0503] | 139/288 | 4/12 |
| Motor reversal, last 10 s | +0.4733 | +0.4682 | +0.0051 | [-0.0317, +0.0352] | 142/288 | 6/12 |
| Unchanged motors, same 2 s | +0.4871 | +0.4768 | +0.0103 | [-0.0183, +0.0403] | 161/288 | 7/12 |
| Unchanged motors, same 10 s | +0.5312 | +0.5233 | +0.0079 | [-0.0126, +0.0262] | 150/288 | 7/12 |
| Effect of motor reversal, first 2 s | -0.2232 | -0.1940 | -0.0292 | [-0.0746, +0.0170] | 135/288 | 3/12 |
| Effect of motor reversal, last 10 s | -0.0579 | -0.0551 | -0.0028 | [-0.0243, +0.0177] | 141/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.5062 | -0.1876 | +0.6937 | [+0.5981, +0.7776] | 95/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.1094 | +0.0573 | +0.0521 | [+0.0240, +0.0856] | 62/96 | 11/12 |
| Planar drone, 40 ms delay | -0.8498 | -0.8472 | -0.0025 | [-0.0064, +0.0015] | 44/96 | 4/12 |
| Cart and pole, 40 ms delay | -0.2208 | -0.1762 | -0.0446 | [-0.0711, -0.0198] | 48/96 | 3/12 |
| Tracker, 40 ms delay | +0.6308 | +0.5140 | +0.1169 | [+0.1054, +0.1282] | 92/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5382 | -0.5320 | -0.0062 | [-0.0171, +0.0052] | 42/96 | 5/12 |
| Rover, 40 ms delay | +0.4023 | +0.3938 | +0.0085 | [-0.0546, +0.0732] | 50/96 | 7/12 |
| Tilting tray, 40 ms delay | -0.7892 | -0.8838 | +0.0946 | [+0.0725, +0.1192] | 75/96 | 12/12 |
| Overhead crane, 40 ms delay | -0.8350 | -0.7182 | -0.1168 | [-0.1820, -0.0482] | 44/96 | 2/12 |
| Connected tanks, 40 ms delay | +0.6564 | +0.6417 | +0.0147 | [-0.0043, +0.0327] | 62/96 | 10/12 |
| Reaction wheel, 40 ms delay | -0.6490 | -0.6009 | -0.0482 | [-0.0849, -0.0125] | 39/96 | 3/12 |
| Seven bodies with 40 ms delay | +0.0057 | -0.1111 | +0.1168 | [+0.1015, +0.1313] | 433/672 | 12/12 |
| Telescoping arm, 60 ms delay | +0.0151 | -0.6996 | +0.7147 | [+0.6460, +0.7822] | 94/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0148 | +0.0024 | +0.0124 | [-0.0130, +0.0388] | 52/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8516 | -0.8500 | -0.0017 | [-0.0073, +0.0034] | 46/96 | 7/12 |
| Cart and pole, 60 ms delay | -0.2255 | -0.2443 | +0.0189 | [-0.0120, +0.0472] | 53/96 | 8/12 |
| Tracker, 60 ms delay | +0.6068 | +0.4329 | +0.1740 | [+0.1510, +0.1987] | 93/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5415 | -0.5264 | -0.0151 | [-0.0301, -0.0003] | 39/96 | 5/12 |
| Rover, 60 ms delay | +0.4004 | +0.3632 | +0.0372 | [-0.0474, +0.1172] | 53/96 | 9/12 |
| Tilting tray, 60 ms delay | -0.8520 | -0.9226 | +0.0707 | [+0.0511, +0.0903] | 83/96 | 12/12 |
| Overhead crane, 60 ms delay | -0.8231 | -0.5495 | -0.2736 | [-0.3189, -0.2258] | 21/96 | 0/12 |
| Connected tanks, 60 ms delay | +0.6356 | +0.6016 | +0.0339 | [+0.0146, +0.0511] | 61/96 | 10/12 |
| Reaction wheel, 60 ms delay | -0.6800 | -0.6693 | -0.0106 | [-0.0392, +0.0254] | 37/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.0831 | -0.2174 | +0.1343 | [+0.1197, +0.1492] | 430/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.3229 | -0.3948 | +0.7177 | [+0.6518, +0.7861] | 94/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0334 | -0.0214 | +0.0548 | [-0.0110, +0.1159] | 57/96 | 7/12 |
| Planar drone, 60 ms begins halfway | -0.8575 | -0.8546 | -0.0030 | [-0.0128, +0.0077] | 44/96 | 4/12 |
| Cart and pole, 60 ms begins halfway | -0.3308 | -0.2883 | -0.0426 | [-0.0718, -0.0100] | 32/96 | 2/12 |
| Tracker, 60 ms begins halfway | +0.6098 | +0.4606 | +0.1492 | [+0.1331, +0.1648] | 86/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5761 | -0.5703 | -0.0059 | [-0.0202, +0.0092] | 44/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7488 | +0.7432 | +0.0056 | [-0.0547, +0.0697] | 59/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.6819 | -0.9025 | +0.2207 | [+0.1777, +0.2659] | 81/96 | 12/12 |
| Overhead crane, 60 ms begins halfway | -0.8128 | -0.6393 | -0.1735 | [-0.2559, -0.1002] | 28/96 | 1/12 |
| Connected tanks, 60 ms begins halfway | +0.5170 | +0.4904 | +0.0266 | [-0.0092, +0.0665] | 56/96 | 7/12 |
| Reaction wheel, 60 ms begins halfway | -0.9661 | -0.9423 | -0.0238 | [-0.0363, -0.0095] | 34/96 | 1/12 |
| New 60 ms delay, final 10 s | -0.0071 | -0.1322 | +0.1251 | [+0.1084, +0.1407] | 416/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0393 | -0.0289 | +0.0683 | [+0.0583, +0.0783] | 428/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1063 | -0.2224 | +0.1161 | [+0.1002, +0.1311] | 448/672 | 12/12 |
| Tanks after target swap | +0.5388 | +0.5702 | -0.0314 | [-0.0511, -0.0141] | 42/96 | 1/12 |

## Wide model with smaller steps against zero commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0730 | -0.5653 | +0.6382 | [+0.6259, +0.6521] | 443/672 | 12/12 |
| Telescoping arm | +0.6845 | -0.7366 | +1.4211 | [+1.3896, +1.4521] | 96/96 | 12/12 |
| Reaching arm | +0.1412 | -0.7607 | +0.9020 | [+0.8273, +0.9768] | 96/96 | 12/12 |
| Planar drone | -0.8525 | -0.8038 | -0.0487 | [-0.0616, -0.0373] | 18/96 | 0/12 |
| Cart and pole | -0.0980 | -0.0983 | +0.0003 | [-0.0205, +0.0235] | 41/96 | 5/12 |
| Tracker | +0.6733 | -0.3903 | +1.0636 | [+1.0281, +1.1017] | 96/96 | 12/12 |
| Quadcopter | -0.5331 | -0.2746 | -0.2585 | [-0.2706, -0.2470] | 0/96 | 0/12 |
| Rover | +0.4955 | -0.8925 | +1.3880 | [+1.3400, +1.4320] | 96/96 | 12/12 |
| Tilting tray | -0.6207 | -0.7598 | +0.1391 | [+0.1086, +0.1693] | 79/96 | 12/12 |
| Overhead crane | -0.7921 | -0.7853 | -0.0068 | [-0.0482, +0.0334] | 32/96 | 7/12 |
| Connected tanks | +0.6557 | -0.1880 | +0.8437 | [+0.8206, +0.8614] | 96/96 | 12/12 |
| Reaction wheel | -0.6324 | -0.6204 | -0.0120 | [-0.0346, +0.0154] | 38/96 | 4/12 |
| Tanks after target swap | +0.5388 | -0.2000 | +0.7388 | [+0.7235, +0.7544] | 96/96 | 12/12 |

[All visits](data/width-confirm.json) · [Evaluation](../../lab/continual/attention/transfer_confirm.py) ·
[Analysis](../../lab/continual/attention/confirm_results.py) · [Reproduction](reproduce.md)

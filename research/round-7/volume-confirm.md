# Does the improvement hold after retraining? · Large attention with extra practice

**The new method did not pass all transfer checks.**
Only the [development nominee](volume.md), `repeat-large-attention`,
entered this [confirmation](volume-protocol.md). Each new model has
276,602 weights. Training seeds 700–711 and simulation
starts 98000–98095 were reserved for this test. Each fit controlled
the same eight starts per body as its references. The CPU references
share identical weights and differ only in reward history. Zero commands
give a separate performance check. We selected no live file here.

The matched GPU reference uses the same model with batches of 256
and eight passes through the first 32,768 generated lives.

## Primary comparison

Positive changes mean higher seven-body reward. Fits count the number
of trained pairs that improved. A model must improve the mean and
win at least ten pairs at both timings against all 3 references.
Check each failure count and consistent losses separately. The intervals
use paired resampling of the twelve fits with seed 7319.

| Reference | Ordinary | Fits | 40 ms | Fits | More failures | Consistent losses | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Matched GPU control | +0.0171 [+0.0043, +0.0295] | 9/12 | +0.0014 [-0.0117, +0.0141] | 8/12 | None | None | No |
| Fixed 8 | +0.0324 [+0.0143, +0.0476] | 11/12 | +0.1149 [+0.0972, +0.1311] | 12/12 | Cart and pole, Quadcopter | None | No |
| Adaptive 8/16 | +0.0267 [+0.0090, +0.0437] | 9/12 | +0.1071 [+0.0860, +0.1282] | 12/12 | Planar drone, Cart and pole, Quadcopter | None | No |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — none
- Increased ordinary failures — Cart and pole, Quadcopter, Planar drone
- Change the general training recipe — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Large attention with extra practice | +0.0717 | -0.6984 | -0.8188 | +0.6622 | -0.5685 | 1174 | 1016 | 995 |
| Ordinary | Matched GPU control | +0.0546 | -0.7096 | -0.8134 | +0.6688 | -0.6036 | 1187 | 1056 | 997 |
| Ordinary | Fixed 8 | +0.0393 | -0.7988 | -0.8064 | +0.6492 | -0.5759 | 1179 | 973 | 962 |
| Ordinary | Adaptive 8/16 | +0.0450 | -0.8044 | -0.8167 | +0.6614 | -0.5631 | 1173 | 996 | 979 |
| Ordinary | Zero commands | -0.5771 | -0.7541 | -0.7829 | -0.1787 | -0.6103 | 864 | 1029 | 672 |
| 40 ms delay | Large attention with extra practice | -0.0011 | -0.8063 | -0.8312 | +0.6465 | -0.6018 | 1192 | 1135 | 1007 |
| 40 ms delay | Matched GPU control | -0.0025 | -0.7980 | -0.7388 | +0.6548 | -0.6109 | 1184 | 1158 | 1011 |
| 40 ms delay | Fixed 8 | -0.1161 | -0.8710 | -0.6982 | +0.6258 | -0.5688 | 1175 | 1081 | 986 |
| 40 ms delay | Adaptive 8/16 | -0.1082 | -0.8784 | -0.6890 | +0.6336 | -0.5977 | 1185 | 1117 | 1006 |
| 60 ms delay | Large attention with extra practice | -0.0842 | -0.8795 | -0.7762 | +0.6235 | -0.6648 | 1194 | 1156 | 1027 |
| 60 ms delay | Matched GPU control | -0.1078 | -0.8958 | -0.6852 | +0.6380 | -0.6492 | 1213 | 1166 | 1014 |
| 60 ms delay | Fixed 8 | -0.2265 | -0.9153 | -0.5577 | +0.5821 | -0.6303 | 1185 | 1140 | 992 |
| 60 ms delay | Adaptive 8/16 | -0.2108 | -0.9152 | -0.5476 | +0.5931 | -0.6449 | 1185 | 1136 | 1010 |
| 60 ms begins halfway | Large attention with extra practice | -0.0196 | -0.8015 | -0.8046 | +0.5282 | -0.9258 | 1178 | 1037 | 988 |
| 60 ms begins halfway | Matched GPU control | -0.0333 | -0.8127 | -0.6945 | +0.5363 | -0.9393 | 1209 | 1059 | 991 |
| 60 ms begins halfway | Fixed 8 | -0.1394 | -0.8926 | -0.6092 | +0.4926 | -0.9048 | 1182 | 982 | 957 |
| 60 ms begins halfway | Adaptive 8/16 | -0.1387 | -0.8988 | -0.5632 | +0.5023 | -0.9196 | 1182 | 997 | 988 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Large attention with extra practice against matched gpu control

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0717 | +0.0546 | +0.0171 | [+0.0043, +0.0295] | 377/672 | 9/12 |
| Telescoping arm | +0.6593 | +0.6500 | +0.0093 | [-0.0101, +0.0262] | 59/96 | 9/12 |
| Reaching arm | +0.1855 | +0.1674 | +0.0181 | [-0.0049, +0.0382] | 54/96 | 9/12 |
| Planar drone | -0.8641 | -0.8667 | +0.0026 | [-0.0026, +0.0082] | 50/96 | 6/12 |
| Cart and pole | -0.0956 | -0.1328 | +0.0371 | [+0.0080, +0.0643] | 57/96 | 10/12 |
| Tracker | +0.6612 | +0.6505 | +0.0107 | [-0.0040, +0.0280] | 55/96 | 5/12 |
| Quadcopter | -0.5199 | -0.5289 | +0.0090 | [-0.0027, +0.0208] | 51/96 | 8/12 |
| Rover | +0.4756 | +0.4430 | +0.0326 | [-0.0204, +0.0938] | 51/96 | 7/12 |
| Tilting tray | -0.6984 | -0.7096 | +0.0112 | [-0.0233, +0.0446] | 52/96 | 6/12 |
| Overhead crane | -0.8188 | -0.8134 | -0.0055 | [-0.0568, +0.0466] | 52/96 | 6/12 |
| Connected tanks | +0.6622 | +0.6688 | -0.0066 | [-0.0241, +0.0096] | 42/96 | 4/12 |
| Reaction wheel | -0.5685 | -0.6036 | +0.0351 | [-0.0162, +0.0829] | 52/96 | 7/12 |
| Center | +0.8591 | +0.8651 | -0.0060 | [-0.0353, +0.0126] | 217/384 | 8/12 |
| Ring | +0.6320 | +0.5964 | +0.0356 | [+0.0132, +0.0570] | 233/384 | 9/12 |
| After reversal | +0.4044 | +0.3968 | +0.0076 | [-0.0189, +0.0294] | 195/384 | 10/12 |
| Ring feedback benefit | +1.0346 | +0.9920 | +0.0426 | [+0.0148, +0.0704] | 234/384 | 8/12 |
| Moving goal | +0.4255 | +0.4351 | -0.0096 | [-0.0321, +0.0117] | 47/96 | 6/12 |
| Moving feedback benefit | +0.1652 | +0.1610 | +0.0042 | [-0.0282, +0.0369] | 49/96 | 7/12 |
| Motor reversal, first 2 s | +0.2694 | +0.2556 | +0.0138 | [-0.0499, +0.0775] | 144/288 | 7/12 |
| Motor reversal, last 10 s | +0.4818 | +0.4717 | +0.0101 | [-0.0169, +0.0387] | 156/288 | 7/12 |
| Unchanged motors, same 2 s | +0.4596 | +0.4641 | -0.0045 | [-0.0432, +0.0355] | 151/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5404 | +0.5256 | +0.0147 | [-0.0048, +0.0356] | 172/288 | 8/12 |
| Effect of motor reversal, first 2 s | -0.1902 | -0.2085 | +0.0183 | [-0.0324, +0.0645] | 146/288 | 8/12 |
| Effect of motor reversal, last 10 s | -0.0586 | -0.0540 | -0.0046 | [-0.0174, +0.0090] | 141/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4758 | +0.4548 | +0.0210 | [-0.0130, +0.0576] | 57/96 | 6/12 |
| Reaching arm, 40 ms delay | +0.1387 | +0.1170 | +0.0217 | [-0.0139, +0.0527] | 52/96 | 7/12 |
| Planar drone, 40 ms delay | -0.8635 | -0.8636 | +0.0001 | [-0.0030, +0.0028] | 53/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.2109 | -0.2320 | +0.0212 | [-0.0161, +0.0603] | 53/96 | 7/12 |
| Tracker, 40 ms delay | +0.6241 | +0.6226 | +0.0015 | [-0.0079, +0.0119] | 49/96 | 6/12 |
| Quadcopter, 40 ms delay | -0.5345 | -0.5309 | -0.0036 | [-0.0159, +0.0087] | 48/96 | 6/12 |
| Rover, 40 ms delay | +0.3623 | +0.4148 | -0.0525 | [-0.1139, +0.0087] | 46/96 | 4/12 |
| Tilting tray, 40 ms delay | -0.8063 | -0.7980 | -0.0083 | [-0.0520, +0.0286] | 51/96 | 6/12 |
| Overhead crane, 40 ms delay | -0.8312 | -0.7388 | -0.0924 | [-0.1808, -0.0040] | 48/96 | 3/12 |
| Connected tanks, 40 ms delay | +0.6465 | +0.6548 | -0.0083 | [-0.0222, +0.0054] | 47/96 | 4/12 |
| Reaction wheel, 40 ms delay | -0.6018 | -0.6109 | +0.0091 | [-0.0235, +0.0442] | 50/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0011 | -0.0025 | +0.0014 | [-0.0117, +0.0141] | 358/672 | 8/12 |
| Telescoping arm, 60 ms delay | -0.0005 | -0.1400 | +0.1395 | [+0.0607, +0.2181] | 69/96 | 11/12 |
| Reaching arm, 60 ms delay | +0.0559 | +0.0458 | +0.0101 | [-0.0341, +0.0603] | 53/96 | 8/12 |
| Planar drone, 60 ms delay | -0.8652 | -0.8674 | +0.0022 | [-0.0004, +0.0051] | 54/96 | 9/12 |
| Cart and pole, 60 ms delay | -0.2361 | -0.2472 | +0.0112 | [-0.0055, +0.0281] | 53/96 | 7/12 |
| Tracker, 60 ms delay | +0.5865 | +0.5843 | +0.0022 | [-0.0131, +0.0176] | 51/96 | 7/12 |
| Quadcopter, 60 ms delay | -0.5335 | -0.5340 | +0.0005 | [-0.0175, +0.0173] | 48/96 | 7/12 |
| Rover, 60 ms delay | +0.4037 | +0.4042 | -0.0005 | [-0.0825, +0.0782] | 48/96 | 6/12 |
| Tilting tray, 60 ms delay | -0.8795 | -0.8958 | +0.0164 | [-0.0081, +0.0406] | 48/96 | 8/12 |
| Overhead crane, 60 ms delay | -0.7762 | -0.6852 | -0.0910 | [-0.1692, -0.0098] | 41/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6235 | +0.6380 | -0.0145 | [-0.0343, +0.0027] | 38/96 | 5/12 |
| Reaction wheel, 60 ms delay | -0.6648 | -0.6492 | -0.0155 | [-0.0429, +0.0141] | 49/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.0842 | -0.1078 | +0.0236 | [+0.0031, +0.0455] | 376/672 | 8/12 |
| Telescoping arm, 60 ms begins halfway | +0.1874 | +0.1156 | +0.0718 | [-0.0020, +0.1452] | 56/96 | 8/12 |
| Reaching arm, 60 ms begins halfway | +0.0577 | +0.0763 | -0.0186 | [-0.0517, +0.0112] | 45/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8540 | -0.8601 | +0.0061 | [+0.0007, +0.0111] | 56/96 | 9/12 |
| Cart and pole, 60 ms begins halfway | -0.3133 | -0.3319 | +0.0186 | [-0.0048, +0.0462] | 54/96 | 8/12 |
| Tracker, 60 ms begins halfway | +0.5888 | +0.5783 | +0.0105 | [-0.0083, +0.0297] | 52/96 | 8/12 |
| Quadcopter, 60 ms begins halfway | -0.5648 | -0.5663 | +0.0015 | [-0.0188, +0.0234] | 45/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7609 | +0.7550 | +0.0058 | [-0.0344, +0.0537] | 51/96 | 5/12 |
| Tilting tray, 60 ms begins halfway | -0.8015 | -0.8127 | +0.0112 | [-0.0285, +0.0488] | 48/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.8046 | -0.6945 | -0.1101 | [-0.2099, -0.0170] | 43/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5282 | +0.5363 | -0.0080 | [-0.0429, +0.0177] | 50/96 | 5/12 |
| Reaction wheel, 60 ms begins halfway | -0.9258 | -0.9393 | +0.0135 | [-0.0121, +0.0394] | 55/96 | 7/12 |
| New 60 ms delay, final 10 s | -0.0196 | -0.0333 | +0.0137 | [-0.0014, +0.0277] | 359/672 | 9/12 |
| Equal average, ordinary and 40 ms | +0.0353 | +0.0261 | +0.0092 | [-0.0010, +0.0194] | 363/672 | 10/12 |
| Effect of new delay, final 10 s | -0.1231 | -0.1190 | -0.0041 | [-0.0189, +0.0104] | 301/672 | 5/12 |
| Tanks after target swap | +0.5620 | +0.5660 | -0.0040 | [-0.0346, +0.0228] | 49/96 | 5/12 |

## Large attention with extra practice against fixed 8

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0717 | +0.0393 | +0.0324 | [+0.0143, +0.0476] | 416/672 | 11/12 |
| Telescoping arm | +0.6593 | +0.4914 | +0.1679 | [+0.1322, +0.2029] | 90/96 | 12/12 |
| Reaching arm | +0.1855 | +0.1074 | +0.0781 | [+0.0464, +0.1125] | 74/96 | 11/12 |
| Planar drone | -0.8641 | -0.8640 | -0.0001 | [-0.0048, +0.0041] | 47/96 | 7/12 |
| Cart and pole | -0.0956 | -0.0446 | -0.0510 | [-0.0935, -0.0100] | 46/96 | 4/12 |
| Tracker | +0.6612 | +0.6339 | +0.0273 | [+0.0083, +0.0470] | 67/96 | 9/12 |
| Quadcopter | -0.5199 | -0.5077 | -0.0122 | [-0.0291, +0.0055] | 43/96 | 5/12 |
| Rover | +0.4756 | +0.4590 | +0.0167 | [-0.0546, +0.0862] | 49/96 | 6/12 |
| Tilting tray | -0.6984 | -0.7988 | +0.1004 | [+0.0619, +0.1366] | 76/96 | 10/12 |
| Overhead crane | -0.8188 | -0.8064 | -0.0125 | [-0.0557, +0.0287] | 62/96 | 7/12 |
| Connected tanks | +0.6622 | +0.6492 | +0.0130 | [-0.0088, +0.0339] | 57/96 | 10/12 |
| Reaction wheel | -0.5685 | -0.5759 | +0.0074 | [-0.0455, +0.0742] | 43/96 | 4/12 |
| Center | +0.8591 | +0.7858 | +0.0732 | [+0.0237, +0.1230] | 317/384 | 11/12 |
| Ring | +0.6320 | +0.3905 | +0.2415 | [+0.2153, +0.2725] | 346/384 | 12/12 |
| After reversal | +0.4044 | +0.2387 | +0.1657 | [+0.1398, +0.1902] | 309/384 | 12/12 |
| Ring feedback benefit | +1.0346 | +0.6928 | +0.3417 | [+0.3032, +0.3826] | 356/384 | 12/12 |
| Moving goal | +0.4255 | +0.3791 | +0.0465 | [+0.0092, +0.0811] | 57/96 | 9/12 |
| Moving feedback benefit | +0.1652 | +0.1363 | +0.0289 | [-0.0300, +0.0872] | 50/96 | 8/12 |
| Motor reversal, first 2 s | +0.2694 | +0.2447 | +0.0248 | [-0.0299, +0.0777] | 160/288 | 7/12 |
| Motor reversal, last 10 s | +0.4818 | +0.4454 | +0.0363 | [+0.0098, +0.0588] | 185/288 | 10/12 |
| Unchanged motors, same 2 s | +0.4596 | +0.4461 | +0.0136 | [-0.0263, +0.0504] | 160/288 | 8/12 |
| Unchanged motors, same 10 s | +0.5404 | +0.4968 | +0.0435 | [+0.0165, +0.0665] | 191/288 | 11/12 |
| Effect of motor reversal, first 2 s | -0.1902 | -0.2014 | +0.0112 | [-0.0425, +0.0526] | 155/288 | 10/12 |
| Effect of motor reversal, last 10 s | -0.0586 | -0.0514 | -0.0072 | [-0.0283, +0.0126] | 142/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4758 | -0.1747 | +0.6506 | [+0.5679, +0.7366] | 95/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.1387 | +0.0363 | +0.1025 | [+0.0693, +0.1337] | 73/96 | 11/12 |
| Planar drone, 40 ms delay | -0.8635 | -0.8608 | -0.0027 | [-0.0070, +0.0015] | 42/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.2109 | -0.1583 | -0.0525 | [-0.0868, -0.0107] | 34/96 | 1/12 |
| Tracker, 40 ms delay | +0.6241 | +0.4922 | +0.1319 | [+0.1140, +0.1502] | 93/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5345 | -0.5215 | -0.0130 | [-0.0213, -0.0047] | 38/96 | 2/12 |
| Rover, 40 ms delay | +0.3623 | +0.3744 | -0.0121 | [-0.0548, +0.0260] | 46/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8063 | -0.8710 | +0.0647 | [+0.0351, +0.0901] | 75/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.8312 | -0.6982 | -0.1330 | [-0.1949, -0.0665] | 43/96 | 2/12 |
| Connected tanks, 40 ms delay | +0.6465 | +0.6258 | +0.0207 | [-0.0033, +0.0449] | 56/96 | 8/12 |
| Reaction wheel, 40 ms delay | -0.6018 | -0.5688 | -0.0330 | [-0.0710, +0.0064] | 36/96 | 3/12 |
| Seven bodies with 40 ms delay | -0.0011 | -0.1161 | +0.1149 | [+0.0972, +0.1311] | 421/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.0005 | -0.6807 | +0.6803 | [+0.6243, +0.7492] | 96/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0559 | -0.0345 | +0.0904 | [+0.0472, +0.1291] | 76/96 | 11/12 |
| Planar drone, 60 ms delay | -0.8652 | -0.8653 | +0.0001 | [-0.0034, +0.0037] | 56/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2361 | -0.2170 | -0.0191 | [-0.0406, +0.0031] | 39/96 | 4/12 |
| Tracker, 60 ms delay | +0.5865 | +0.3905 | +0.1960 | [+0.1756, +0.2158] | 95/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5335 | -0.5258 | -0.0077 | [-0.0234, +0.0086] | 40/96 | 4/12 |
| Rover, 60 ms delay | +0.4037 | +0.3472 | +0.0565 | [-0.0140, +0.1273] | 58/96 | 6/12 |
| Tilting tray, 60 ms delay | -0.8795 | -0.9153 | +0.0358 | [+0.0129, +0.0589] | 61/96 | 10/12 |
| Overhead crane, 60 ms delay | -0.7762 | -0.5577 | -0.2186 | [-0.2906, -0.1417] | 21/96 | 1/12 |
| Connected tanks, 60 ms delay | +0.6235 | +0.5821 | +0.0414 | [+0.0197, +0.0610] | 67/96 | 10/12 |
| Reaction wheel, 60 ms delay | -0.6648 | -0.6303 | -0.0345 | [-0.0624, -0.0079] | 38/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.0842 | -0.2265 | +0.1424 | [+0.1267, +0.1598] | 460/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.1874 | -0.4597 | +0.6472 | [+0.5902, +0.7103] | 93/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0577 | -0.0046 | +0.0623 | [+0.0162, +0.1065] | 71/96 | 8/12 |
| Planar drone, 60 ms begins halfway | -0.8540 | -0.8451 | -0.0089 | [-0.0148, -0.0040] | 39/96 | 1/12 |
| Cart and pole, 60 ms begins halfway | -0.3133 | -0.2525 | -0.0607 | [-0.0955, -0.0228] | 35/96 | 2/12 |
| Tracker, 60 ms begins halfway | +0.5888 | +0.4300 | +0.1588 | [+0.1359, +0.1796] | 86/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5648 | -0.5569 | -0.0080 | [-0.0307, +0.0143] | 46/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7609 | +0.7130 | +0.0479 | [+0.0016, +0.0979] | 71/96 | 10/12 |
| Tilting tray, 60 ms begins halfway | -0.8015 | -0.8926 | +0.0911 | [+0.0513, +0.1271] | 72/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.8046 | -0.6092 | -0.1955 | [-0.2701, -0.1121] | 27/96 | 1/12 |
| Connected tanks, 60 ms begins halfway | +0.5282 | +0.4926 | +0.0356 | [-0.0114, +0.0701] | 57/96 | 11/12 |
| Reaction wheel, 60 ms begins halfway | -0.9258 | -0.9048 | -0.0210 | [-0.0727, +0.0262] | 40/96 | 5/12 |
| New 60 ms delay, final 10 s | -0.0196 | -0.1394 | +0.1198 | [+0.1027, +0.1352] | 441/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0353 | -0.0384 | +0.0737 | [+0.0580, +0.0871] | 421/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1231 | -0.2092 | +0.0862 | [+0.0725, +0.1018] | 398/672 | 12/12 |
| Tanks after target swap | +0.5620 | +0.5638 | -0.0018 | [-0.0376, +0.0224] | 52/96 | 9/12 |

## Large attention with extra practice against adaptive 8/16

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0717 | +0.0450 | +0.0267 | [+0.0090, +0.0437] | 411/672 | 9/12 |
| Telescoping arm | +0.6593 | +0.5249 | +0.1344 | [+0.1017, +0.1678] | 87/96 | 12/12 |
| Reaching arm | +0.1855 | +0.1465 | +0.0389 | [+0.0197, +0.0587] | 61/96 | 10/12 |
| Planar drone | -0.8641 | -0.8658 | +0.0017 | [-0.0034, +0.0073] | 56/96 | 6/12 |
| Cart and pole | -0.0956 | -0.0687 | -0.0270 | [-0.0701, +0.0101] | 46/96 | 6/12 |
| Tracker | +0.6612 | +0.6466 | +0.0145 | [-0.0044, +0.0341] | 59/96 | 7/12 |
| Quadcopter | -0.5199 | -0.5228 | +0.0029 | [-0.0099, +0.0156] | 49/96 | 7/12 |
| Rover | +0.4756 | +0.4544 | +0.0212 | [-0.0581, +0.0978] | 53/96 | 7/12 |
| Tilting tray | -0.6984 | -0.8044 | +0.1060 | [+0.0656, +0.1440] | 75/96 | 10/12 |
| Overhead crane | -0.8188 | -0.8167 | -0.0022 | [-0.0411, +0.0321] | 60/96 | 7/12 |
| Connected tanks | +0.6622 | +0.6614 | +0.0008 | [-0.0187, +0.0195] | 48/96 | 8/12 |
| Reaction wheel | -0.5685 | -0.5631 | -0.0054 | [-0.0543, +0.0580] | 45/96 | 3/12 |
| Center | +0.8591 | +0.8090 | +0.0501 | [+0.0016, +0.0994] | 297/384 | 11/12 |
| Ring | +0.6320 | +0.5386 | +0.0935 | [+0.0653, +0.1245] | 294/384 | 12/12 |
| After reversal | +0.4044 | +0.3534 | +0.0510 | [+0.0265, +0.0746] | 245/384 | 10/12 |
| Ring feedback benefit | +1.0346 | +0.8775 | +0.1571 | [+0.1230, +0.1934] | 319/384 | 12/12 |
| Moving goal | +0.4255 | +0.3805 | +0.0450 | [+0.0097, +0.0776] | 61/96 | 9/12 |
| Moving feedback benefit | +0.1652 | +0.1322 | +0.0330 | [-0.0223, +0.0818] | 57/96 | 9/12 |
| Motor reversal, first 2 s | +0.2694 | +0.2621 | +0.0074 | [-0.0304, +0.0425] | 152/288 | 8/12 |
| Motor reversal, last 10 s | +0.4818 | +0.4660 | +0.0158 | [-0.0022, +0.0337] | 160/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4596 | +0.4539 | +0.0057 | [-0.0327, +0.0421] | 162/288 | 8/12 |
| Unchanged motors, same 10 s | +0.5404 | +0.5163 | +0.0240 | [+0.0017, +0.0450] | 170/288 | 10/12 |
| Effect of motor reversal, first 2 s | -0.1902 | -0.1919 | +0.0017 | [-0.0413, +0.0371] | 133/288 | 7/12 |
| Effect of motor reversal, last 10 s | -0.0586 | -0.0504 | -0.0082 | [-0.0216, +0.0051] | 139/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.4758 | -0.1151 | +0.5910 | [+0.5137, +0.6682] | 95/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.1387 | +0.0658 | +0.0729 | [+0.0379, +0.1174] | 63/96 | 12/12 |
| Planar drone, 40 ms delay | -0.8635 | -0.8642 | +0.0007 | [-0.0027, +0.0041] | 50/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.2109 | -0.1944 | -0.0164 | [-0.0586, +0.0300] | 41/96 | 3/12 |
| Tracker, 40 ms delay | +0.6241 | +0.5096 | +0.1145 | [+0.1004, +0.1273] | 92/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5345 | -0.5262 | -0.0083 | [-0.0201, +0.0032] | 45/96 | 4/12 |
| Rover, 40 ms delay | +0.3623 | +0.3672 | -0.0049 | [-0.0615, +0.0528] | 49/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8063 | -0.8784 | +0.0721 | [+0.0464, +0.0915] | 74/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.8312 | -0.6890 | -0.1421 | [-0.1903, -0.0966] | 35/96 | 0/12 |
| Connected tanks, 40 ms delay | +0.6465 | +0.6336 | +0.0129 | [-0.0093, +0.0349] | 58/96 | 8/12 |
| Reaction wheel, 40 ms delay | -0.6018 | -0.5977 | -0.0041 | [-0.0417, +0.0314] | 41/96 | 6/12 |
| Seven bodies with 40 ms delay | -0.0011 | -0.1082 | +0.1071 | [+0.0860, +0.1282] | 435/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.0005 | -0.6735 | +0.6730 | [+0.6134, +0.7456] | 94/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0559 | +0.0021 | +0.0538 | [+0.0161, +0.0871] | 63/96 | 11/12 |
| Planar drone, 60 ms delay | -0.8652 | -0.8649 | -0.0003 | [-0.0051, +0.0045] | 50/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2361 | -0.2162 | -0.0198 | [-0.0431, +0.0022] | 39/96 | 4/12 |
| Tracker, 60 ms delay | +0.5865 | +0.4452 | +0.1413 | [+0.1201, +0.1594] | 91/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5335 | -0.5309 | -0.0026 | [-0.0198, +0.0157] | 47/96 | 5/12 |
| Rover, 60 ms delay | +0.4037 | +0.3629 | +0.0408 | [-0.0217, +0.1078] | 55/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8795 | -0.9152 | +0.0357 | [+0.0145, +0.0559] | 60/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.7762 | -0.5476 | -0.2286 | [-0.2945, -0.1676] | 21/96 | 0/12 |
| Connected tanks, 60 ms delay | +0.6235 | +0.5931 | +0.0304 | [+0.0122, +0.0485] | 55/96 | 10/12 |
| Reaction wheel, 60 ms delay | -0.6648 | -0.6449 | -0.0198 | [-0.0476, +0.0086] | 45/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.0842 | -0.2108 | +0.1266 | [+0.1123, +0.1426] | 439/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.1874 | -0.4353 | +0.6227 | [+0.5714, +0.6726] | 94/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0577 | +0.0180 | +0.0397 | [-0.0014, +0.0756] | 60/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8540 | -0.8525 | -0.0014 | [-0.0087, +0.0052] | 40/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3133 | -0.2784 | -0.0348 | [-0.0632, -0.0086] | 40/96 | 4/12 |
| Tracker, 60 ms begins halfway | +0.5888 | +0.4257 | +0.1631 | [+0.1400, +0.1855] | 87/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5648 | -0.5720 | +0.0072 | [-0.0052, +0.0228] | 53/96 | 7/12 |
| Rover, 60 ms begins halfway | +0.7609 | +0.7239 | +0.0370 | [+0.0052, +0.0709] | 64/96 | 10/12 |
| Tilting tray, 60 ms begins halfway | -0.8015 | -0.8988 | +0.0974 | [+0.0669, +0.1272] | 73/96 | 12/12 |
| Overhead crane, 60 ms begins halfway | -0.8046 | -0.5632 | -0.2415 | [-0.3004, -0.1844] | 29/96 | 0/12 |
| Connected tanks, 60 ms begins halfway | +0.5282 | +0.5023 | +0.0259 | [-0.0230, +0.0682] | 54/96 | 9/12 |
| Reaction wheel, 60 ms begins halfway | -0.9258 | -0.9196 | -0.0062 | [-0.0369, +0.0298] | 39/96 | 5/12 |
| New 60 ms delay, final 10 s | -0.0196 | -0.1387 | +0.1191 | [+0.1049, +0.1333] | 438/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0353 | -0.0316 | +0.0669 | [+0.0510, +0.0824] | 432/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1231 | -0.2173 | +0.0942 | [+0.0795, +0.1092] | 424/672 | 12/12 |
| Tanks after target swap | +0.5620 | +0.5788 | -0.0168 | [-0.0565, +0.0114] | 49/96 | 5/12 |

## Large attention with extra practice against zero commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0717 | -0.5771 | +0.6488 | [+0.6254, +0.6670] | 453/672 | 12/12 |
| Telescoping arm | +0.6593 | -0.7451 | +1.4044 | [+1.3376, +1.4642] | 96/96 | 12/12 |
| Reaching arm | +0.1855 | -0.7817 | +0.9671 | [+0.9161, +1.0178] | 96/96 | 12/12 |
| Planar drone | -0.8641 | -0.8267 | -0.0374 | [-0.0512, -0.0247] | 23/96 | 0/12 |
| Cart and pole | -0.0956 | -0.1024 | +0.0068 | [-0.0235, +0.0397] | 46/96 | 5/12 |
| Tracker | +0.6612 | -0.4147 | +1.0758 | [+1.0492, +1.1034] | 96/96 | 12/12 |
| Quadcopter | -0.5199 | -0.2772 | -0.2427 | [-0.2567, -0.2275] | 0/96 | 0/12 |
| Rover | +0.4756 | -0.8920 | +1.3677 | [+1.3235, +1.4055] | 96/96 | 12/12 |
| Tilting tray | -0.6984 | -0.7541 | +0.0557 | [+0.0275, +0.0841] | 60/96 | 10/12 |
| Overhead crane | -0.8188 | -0.7829 | -0.0360 | [-0.0677, -0.0009] | 30/96 | 3/12 |
| Connected tanks | +0.6622 | -0.1787 | +0.8409 | [+0.8161, +0.8645] | 96/96 | 12/12 |
| Reaction wheel | -0.5685 | -0.6103 | +0.0418 | [+0.0070, +0.0864] | 44/96 | 8/12 |
| Tanks after target swap | +0.5620 | -0.1842 | +0.7462 | [+0.7195, +0.7693] | 96/96 | 12/12 |

[All visits](data/volume-confirm.json) · [Evaluation](../../lab/continual/attention/transfer_confirm.py) ·
[Analysis](../../lab/continual/attention/confirm_results.py) · [Reproduction](reproduce.md)

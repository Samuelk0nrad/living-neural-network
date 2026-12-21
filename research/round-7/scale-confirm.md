# Can Small signed · adaptive transfer after training from scratch?

**The new method did not pass all transfer checks.**
Only the [development nominee](scale.md), `small-signed/adaptive`,
entered this [confirmation](scale-protocol.md). Each new model has
4,073 weights. Training seeds 660–671 and simulation
starts 92000–92095 were reserved for this test. Each fit controlled
the same eight starts per body as its references. The CPU references
share identical weights and differ only in reward history. Zero commands
give a separate performance check. We selected no live file here.

## Primary comparison

Positive changes mean higher seven-body reward. Fits count the number
of trained pairs that improved. A model must improve the mean and
win at least ten pairs at both timings against all 2 references.
Check each failure count and consistent losses separately. The intervals
use paired resampling of the twelve fits with seed 7312.

| Reference | Ordinary | Fits | 40 ms | Fits | More failures | Consistent losses | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Fixed 8 | +0.0257 [+0.0181, +0.0343] | 12/12 | +0.1137 [+0.0941, +0.1352] | 12/12 | Cart and pole, Quadcopter | Quadcopter, Reaction wheel | No |
| Adaptive 8/16 | +0.0091 [-0.0004, +0.0204] | 9/12 | +0.1073 [+0.0863, +0.1288] | 12/12 | Planar drone, Cart and pole, Quadcopter | Reaction wheel | No |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — true
- Consistent losses among decision checks — Quadcopter, Reaction wheel
- Increased ordinary failures — Cart and pole, Quadcopter, Planar drone
- Change the general training recipe — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Small signed · adaptive | +0.0702 | -0.6691 | -0.8126 | +0.6744 | -0.6436 | 1186 | 1021 | 988 |
| Ordinary | Fixed 8 | +0.0445 | -0.8254 | -0.7680 | +0.6554 | -0.5863 | 1197 | 982 | 947 |
| Ordinary | Adaptive 8/16 | +0.0610 | -0.8266 | -0.7640 | +0.6684 | -0.5948 | 1182 | 959 | 982 |
| Ordinary | Zero commands | -0.5677 | -0.7548 | -0.7832 | -0.1851 | -0.6195 | 864 | 1035 | 672 |
| 40 ms delay | Small signed · adaptive | +0.0014 | -0.8028 | -0.7639 | +0.6678 | -0.6366 | 1173 | 1135 | 1017 |
| 40 ms delay | Fixed 8 | -0.1123 | -0.8697 | -0.6620 | +0.6300 | -0.5859 | 1171 | 1079 | 993 |
| 40 ms delay | Adaptive 8/16 | -0.1059 | -0.8749 | -0.6572 | +0.6290 | -0.6089 | 1177 | 1082 | 1012 |
| 60 ms delay | Small signed · adaptive | -0.1017 | -0.8713 | -0.6687 | +0.6569 | -0.6840 | 1189 | 1165 | 1022 |
| 60 ms delay | Fixed 8 | -0.2155 | -0.9168 | -0.5777 | +0.5823 | -0.6315 | 1181 | 1132 | 997 |
| 60 ms delay | Adaptive 8/16 | -0.2177 | -0.9184 | -0.5716 | +0.5738 | -0.6538 | 1182 | 1145 | 1027 |
| 60 ms begins halfway | Small signed · adaptive | -0.0291 | -0.7691 | -0.7249 | +0.5590 | -0.9651 | 1200 | 1037 | 989 |
| 60 ms begins halfway | Fixed 8 | -0.1473 | -0.9146 | -0.6382 | +0.4716 | -0.9218 | 1186 | 987 | 960 |
| 60 ms begins halfway | Adaptive 8/16 | -0.1362 | -0.9204 | -0.5725 | +0.4820 | -0.9436 | 1190 | 971 | 984 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Small signed · adaptive against fixed 8

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0702 | +0.0445 | +0.0257 | [+0.0181, +0.0343] | 385/672 | 12/12 |
| Telescoping arm | +0.6576 | +0.5073 | +0.1502 | [+0.1216, +0.1819] | 91/96 | 12/12 |
| Reaching arm | +0.1476 | +0.1149 | +0.0327 | [+0.0192, +0.0459] | 57/96 | 10/12 |
| Planar drone | -0.8561 | -0.8571 | +0.0010 | [-0.0038, +0.0058] | 49/96 | 6/12 |
| Cart and pole | -0.0903 | -0.0536 | -0.0367 | [-0.0869, +0.0108] | 40/96 | 5/12 |
| Tracker | +0.6721 | +0.6615 | +0.0106 | [-0.0049, +0.0252] | 59/96 | 8/12 |
| Quadcopter | -0.5242 | -0.5107 | -0.0134 | [-0.0287, +0.0067] | 38/96 | 2/12 |
| Rover | +0.4843 | +0.4490 | +0.0354 | [-0.0158, +0.0947] | 51/96 | 6/12 |
| Tilting tray | -0.6691 | -0.8254 | +0.1563 | [+0.1219, +0.1881] | 84/96 | 12/12 |
| Overhead crane | -0.8126 | -0.7680 | -0.0446 | [-0.1014, +0.0189] | 50/96 | 3/12 |
| Connected tanks | +0.6744 | +0.6554 | +0.0190 | [+0.0050, +0.0326] | 58/96 | 9/12 |
| Reaction wheel | -0.6436 | -0.5863 | -0.0573 | [-0.0904, -0.0212] | 35/96 | 2/12 |
| Center | +0.8524 | +0.7467 | +0.1057 | [+0.0755, +0.1390] | 335/384 | 12/12 |
| Ring | +0.5992 | +0.4013 | +0.1979 | [+0.1817, +0.2154] | 335/384 | 12/12 |
| After reversal | +0.4037 | +0.2227 | +0.1809 | [+0.1588, +0.2080] | 332/384 | 12/12 |
| Ring feedback benefit | +0.9838 | +0.6539 | +0.3299 | [+0.2906, +0.3689] | 349/384 | 12/12 |
| Moving goal | +0.4017 | +0.3554 | +0.0463 | [+0.0080, +0.0805] | 59/96 | 10/12 |
| Moving feedback benefit | +0.1312 | +0.1017 | +0.0295 | [-0.0064, +0.0630] | 56/96 | 9/12 |
| Motor reversal, first 2 s | +0.2710 | +0.2508 | +0.0202 | [-0.0323, +0.0690] | 145/288 | 8/12 |
| Motor reversal, last 10 s | +0.4787 | +0.4583 | +0.0204 | [-0.0000, +0.0400] | 162/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4488 | +0.4349 | +0.0138 | [-0.0427, +0.0649] | 164/288 | 7/12 |
| Unchanged motors, same 10 s | +0.5275 | +0.5005 | +0.0270 | [+0.0022, +0.0485] | 183/288 | 10/12 |
| Effect of motor reversal, first 2 s | -0.1777 | -0.1841 | +0.0064 | [-0.0364, +0.0501] | 150/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0488 | -0.0422 | -0.0066 | [-0.0282, +0.0126] | 150/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4550 | -0.1944 | +0.6494 | [+0.5842, +0.7177] | 96/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.1121 | +0.0396 | +0.0725 | [+0.0465, +0.0999] | 73/96 | 12/12 |
| Planar drone, 40 ms delay | -0.8498 | -0.8487 | -0.0011 | [-0.0067, +0.0039] | 43/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.2063 | -0.1571 | -0.0492 | [-0.0767, -0.0225] | 37/96 | 1/12 |
| Tracker, 40 ms delay | +0.6344 | +0.5252 | +0.1092 | [+0.0856, +0.1366] | 94/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5377 | -0.5280 | -0.0097 | [-0.0254, +0.0045] | 45/96 | 5/12 |
| Rover, 40 ms delay | +0.4022 | +0.3773 | +0.0250 | [-0.0583, +0.1221] | 46/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8028 | -0.8697 | +0.0669 | [+0.0336, +0.1012] | 73/96 | 10/12 |
| Overhead crane, 40 ms delay | -0.7639 | -0.6620 | -0.1019 | [-0.1748, -0.0279] | 43/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6678 | +0.6300 | +0.0378 | [+0.0262, +0.0529] | 70/96 | 12/12 |
| Reaction wheel, 40 ms delay | -0.6366 | -0.5859 | -0.0507 | [-0.1104, +0.0002] | 30/96 | 3/12 |
| Seven bodies with 40 ms delay | +0.0014 | -0.1123 | +0.1137 | [+0.0941, +0.1352] | 434/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.1657 | -0.6744 | +0.5087 | [+0.4149, +0.5986] | 88/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0682 | -0.0346 | +0.1028 | [+0.0661, +0.1422] | 74/96 | 11/12 |
| Planar drone, 60 ms delay | -0.8554 | -0.8538 | -0.0016 | [-0.0059, +0.0028] | 45/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2439 | -0.2073 | -0.0366 | [-0.0591, -0.0106] | 36/96 | 3/12 |
| Tracker, 60 ms delay | +0.6067 | +0.4411 | +0.1656 | [+0.1455, +0.1873] | 94/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5275 | -0.5219 | -0.0056 | [-0.0199, +0.0084] | 43/96 | 6/12 |
| Rover, 60 ms delay | +0.4053 | +0.3421 | +0.0632 | [+0.0007, +0.1400] | 58/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8713 | -0.9168 | +0.0455 | [+0.0253, +0.0664] | 74/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.6687 | -0.5777 | -0.0911 | [-0.1827, +0.0038] | 39/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6569 | +0.5823 | +0.0746 | [+0.0634, +0.0857] | 85/96 | 12/12 |
| Reaction wheel, 60 ms delay | -0.6840 | -0.6315 | -0.0525 | [-0.0840, -0.0227] | 29/96 | 2/12 |
| Seven bodies with 60 ms delay | -0.1017 | -0.2155 | +0.1138 | [+0.0921, +0.1340] | 438/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.1373 | -0.4438 | +0.5811 | [+0.4995, +0.6579] | 94/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0322 | -0.0454 | +0.0777 | [+0.0381, +0.1180] | 77/96 | 11/12 |
| Planar drone, 60 ms begins halfway | -0.8613 | -0.8634 | +0.0021 | [-0.0063, +0.0107] | 53/96 | 8/12 |
| Cart and pole, 60 ms begins halfway | -0.3252 | -0.2715 | -0.0537 | [-0.0957, -0.0144] | 40/96 | 3/12 |
| Tracker, 60 ms begins halfway | +0.5996 | +0.4267 | +0.1729 | [+0.1452, +0.2029] | 91/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5689 | -0.5586 | -0.0103 | [-0.0317, +0.0170] | 47/96 | 3/12 |
| Rover, 60 ms begins halfway | +0.7828 | +0.7249 | +0.0579 | [+0.0168, +0.0956] | 69/96 | 10/12 |
| Tilting tray, 60 ms begins halfway | -0.7691 | -0.9146 | +0.1455 | [+0.1082, +0.1776] | 84/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7249 | -0.6382 | -0.0866 | [-0.1749, +0.0012] | 40/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5590 | +0.4716 | +0.0874 | [+0.0638, +0.1105] | 74/96 | 12/12 |
| Reaction wheel, 60 ms begins halfway | -0.9651 | -0.9218 | -0.0433 | [-0.0632, -0.0272] | 28/96 | 0/12 |
| New 60 ms delay, final 10 s | -0.0291 | -0.1473 | +0.1182 | [+0.1010, +0.1338] | 471/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0358 | -0.0339 | +0.0697 | [+0.0569, +0.0834] | 422/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1244 | -0.2180 | +0.0936 | [+0.0784, +0.1073] | 426/672 | 12/12 |
| Tanks after target swap | +0.5756 | +0.5506 | +0.0250 | [+0.0017, +0.0473] | 58/96 | 9/12 |

## Small signed · adaptive against adaptive 8/16

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0702 | +0.0610 | +0.0091 | [-0.0004, +0.0204] | 373/672 | 9/12 |
| Telescoping arm | +0.6576 | +0.5270 | +0.1305 | [+0.0977, +0.1664] | 87/96 | 12/12 |
| Reaching arm | +0.1476 | +0.1443 | +0.0033 | [-0.0150, +0.0234] | 50/96 | 7/12 |
| Planar drone | -0.8561 | -0.8536 | -0.0024 | [-0.0079, +0.0023] | 45/96 | 5/12 |
| Cart and pole | -0.0903 | -0.0226 | -0.0677 | [-0.1211, -0.0166] | 35/96 | 4/12 |
| Tracker | +0.6721 | +0.6665 | +0.0056 | [-0.0042, +0.0152] | 52/96 | 8/12 |
| Quadcopter | -0.5242 | -0.5319 | +0.0078 | [-0.0065, +0.0219] | 55/96 | 8/12 |
| Rover | +0.4843 | +0.4975 | -0.0131 | [-0.0487, +0.0272] | 49/96 | 3/12 |
| Tilting tray | -0.6691 | -0.8266 | +0.1575 | [+0.1249, +0.1893] | 85/96 | 12/12 |
| Overhead crane | -0.8126 | -0.7640 | -0.0485 | [-0.1095, +0.0165] | 43/96 | 3/12 |
| Connected tanks | +0.6744 | +0.6684 | +0.0059 | [-0.0117, +0.0238] | 55/96 | 5/12 |
| Reaction wheel | -0.6436 | -0.5948 | -0.0488 | [-0.0787, -0.0178] | 36/96 | 1/12 |
| Center | +0.8524 | +0.7835 | +0.0690 | [+0.0496, +0.0934] | 307/384 | 12/12 |
| Ring | +0.5992 | +0.5186 | +0.0805 | [+0.0624, +0.0995] | 261/384 | 12/12 |
| After reversal | +0.4037 | +0.3223 | +0.0814 | [+0.0607, +0.1040] | 267/384 | 12/12 |
| Ring feedback benefit | +0.9838 | +0.8234 | +0.1604 | [+0.1340, +0.1863] | 291/384 | 12/12 |
| Moving goal | +0.4017 | +0.3365 | +0.0652 | [+0.0277, +0.1022] | 68/96 | 10/12 |
| Moving feedback benefit | +0.1312 | +0.0908 | +0.0404 | [-0.0014, +0.0833] | 60/96 | 10/12 |
| Motor reversal, first 2 s | +0.2710 | +0.2636 | +0.0074 | [-0.0259, +0.0358] | 143/288 | 7/12 |
| Motor reversal, last 10 s | +0.4787 | +0.4668 | +0.0119 | [-0.0097, +0.0312] | 141/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4488 | +0.4646 | -0.0159 | [-0.0550, +0.0188] | 132/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5275 | +0.5257 | +0.0018 | [-0.0132, +0.0163] | 156/288 | 8/12 |
| Effect of motor reversal, first 2 s | -0.1777 | -0.2010 | +0.0233 | [-0.0038, +0.0528] | 147/288 | 7/12 |
| Effect of motor reversal, last 10 s | -0.0488 | -0.0589 | +0.0101 | [-0.0085, +0.0282] | 143/288 | 8/12 |
| Telescoping arm, 40 ms delay | +0.4550 | -0.1754 | +0.6304 | [+0.5660, +0.6963] | 96/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.1121 | +0.0720 | +0.0401 | [+0.0166, +0.0664] | 65/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8498 | -0.8530 | +0.0033 | [-0.0023, +0.0085] | 48/96 | 9/12 |
| Cart and pole, 40 ms delay | -0.2063 | -0.1600 | -0.0464 | [-0.0766, -0.0147] | 40/96 | 2/12 |
| Tracker, 40 ms delay | +0.6344 | +0.5335 | +0.1009 | [+0.0822, +0.1226] | 91/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5377 | -0.5363 | -0.0015 | [-0.0137, +0.0112] | 47/96 | 7/12 |
| Rover, 40 ms delay | +0.4022 | +0.3776 | +0.0246 | [-0.0536, +0.1136] | 44/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8028 | -0.8749 | +0.0721 | [+0.0449, +0.1028] | 77/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.7639 | -0.6572 | -0.1067 | [-0.1708, -0.0365] | 44/96 | 2/12 |
| Connected tanks, 40 ms delay | +0.6678 | +0.6290 | +0.0388 | [+0.0234, +0.0579] | 71/96 | 11/12 |
| Reaction wheel, 40 ms delay | -0.6366 | -0.6089 | -0.0276 | [-0.0831, +0.0183] | 44/96 | 5/12 |
| Seven bodies with 40 ms delay | +0.0014 | -0.1059 | +0.1073 | [+0.0863, +0.1288] | 431/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.1657 | -0.7030 | +0.5373 | [+0.4508, +0.6160] | 91/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0682 | -0.0106 | +0.0788 | [+0.0513, +0.1070] | 70/96 | 12/12 |
| Planar drone, 60 ms delay | -0.8554 | -0.8515 | -0.0039 | [-0.0085, +0.0011] | 41/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2439 | -0.2272 | -0.0168 | [-0.0510, +0.0163] | 40/96 | 4/12 |
| Tracker, 60 ms delay | +0.6067 | +0.4572 | +0.1496 | [+0.1247, +0.1752] | 94/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5275 | -0.5400 | +0.0125 | [-0.0061, +0.0320] | 54/96 | 6/12 |
| Rover, 60 ms delay | +0.4053 | +0.3511 | +0.0542 | [-0.0448, +0.1795] | 58/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8713 | -0.9184 | +0.0472 | [+0.0280, +0.0666] | 74/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.6687 | -0.5716 | -0.0972 | [-0.1669, -0.0242] | 37/96 | 4/12 |
| Connected tanks, 60 ms delay | +0.6569 | +0.5738 | +0.0831 | [+0.0678, +0.0998] | 77/96 | 12/12 |
| Reaction wheel, 60 ms delay | -0.6840 | -0.6538 | -0.0302 | [-0.0627, -0.0052] | 40/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1017 | -0.2177 | +0.1160 | [+0.0943, +0.1386] | 448/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.1373 | -0.4418 | +0.5791 | [+0.4796, +0.6705] | 93/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0322 | -0.0203 | +0.0525 | [+0.0232, +0.0794] | 63/96 | 11/12 |
| Planar drone, 60 ms begins halfway | -0.8613 | -0.8600 | -0.0013 | [-0.0068, +0.0038] | 46/96 | 7/12 |
| Cart and pole, 60 ms begins halfway | -0.3252 | -0.2770 | -0.0482 | [-0.0956, -0.0037] | 38/96 | 4/12 |
| Tracker, 60 ms begins halfway | +0.5996 | +0.4674 | +0.1322 | [+0.1121, +0.1543] | 86/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5689 | -0.5786 | +0.0097 | [-0.0169, +0.0382] | 56/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7828 | +0.7567 | +0.0262 | [-0.0110, +0.0587] | 60/96 | 9/12 |
| Tilting tray, 60 ms begins halfway | -0.7691 | -0.9204 | +0.1513 | [+0.1079, +0.1869] | 81/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7249 | -0.5725 | -0.1523 | [-0.2326, -0.0719] | 31/96 | 3/12 |
| Connected tanks, 60 ms begins halfway | +0.5590 | +0.4820 | +0.0770 | [+0.0369, +0.1233] | 68/96 | 11/12 |
| Reaction wheel, 60 ms begins halfway | -0.9651 | -0.9436 | -0.0216 | [-0.0375, -0.0053] | 39/96 | 3/12 |
| New 60 ms delay, final 10 s | -0.0291 | -0.1362 | +0.1072 | [+0.0871, +0.1252] | 442/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0358 | -0.0225 | +0.0582 | [+0.0445, +0.0725] | 415/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1244 | -0.2221 | +0.0977 | [+0.0778, +0.1163] | 440/672 | 12/12 |
| Tanks after target swap | +0.5756 | +0.5646 | +0.0109 | [-0.0146, +0.0358] | 54/96 | 7/12 |

## Small signed · adaptive against zero commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0702 | -0.5677 | +0.6379 | [+0.6234, +0.6531] | 441/672 | 12/12 |
| Telescoping arm | +0.6576 | -0.7315 | +1.3890 | [+1.3382, +1.4467] | 96/96 | 12/12 |
| Reaching arm | +0.1476 | -0.7700 | +0.9176 | [+0.8566, +0.9762] | 96/96 | 12/12 |
| Planar drone | -0.8561 | -0.8071 | -0.0490 | [-0.0630, -0.0358] | 12/96 | 0/12 |
| Cart and pole | -0.0903 | -0.1047 | +0.0144 | [-0.0170, +0.0427] | 45/96 | 8/12 |
| Tracker | +0.6721 | -0.3892 | +1.0613 | [+1.0317, +1.0933] | 96/96 | 12/12 |
| Quadcopter | -0.5242 | -0.2811 | -0.2431 | [-0.2557, -0.2312] | 0/96 | 0/12 |
| Rover | +0.4843 | -0.8906 | +1.3749 | [+1.3558, +1.3932] | 96/96 | 12/12 |
| Tilting tray | -0.6691 | -0.7548 | +0.0857 | [+0.0383, +0.1323] | 65/96 | 9/12 |
| Overhead crane | -0.8126 | -0.7832 | -0.0293 | [-0.0770, +0.0164] | 39/96 | 5/12 |
| Connected tanks | +0.6744 | -0.1851 | +0.8595 | [+0.8392, +0.8806] | 96/96 | 12/12 |
| Reaction wheel | -0.6436 | -0.6195 | -0.0241 | [-0.0463, +0.0037] | 33/96 | 2/12 |
| Tanks after target swap | +0.5756 | -0.1879 | +0.7635 | [+0.7406, +0.7864] | 96/96 | 12/12 |

[All visits](data/scale-confirm.json) · [Evaluation](../../lab/continual/attention/transfer_confirm.py) ·
[Analysis](../../lab/continual/attention/confirm_results.py) · [Reproduction](reproduce.md)

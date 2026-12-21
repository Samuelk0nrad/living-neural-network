# Does the improvement hold after retraining? · Attention with changing motors

**The new method did not pass all transfer checks.**
Only the [development nominee](physics.md), `direction-attention`,
entered this [confirmation](physics-protocol.md). Each new model has
4,073 weights. Training seeds 680–691 and simulation
starts 96000–96095 were reserved for this test. Each fit controlled
the same eight starts per body as its references. The CPU references
share identical weights and differ only in reward history. Zero commands
give a separate performance check. We selected no live file here.

The matched GPU reference differs only in the simulated training data.

## Primary comparison

Positive changes mean higher seven-body reward. Fits count the number
of trained pairs that improved. A model must improve the mean and
win at least ten pairs at both timings against all 3 references.
Check each failure count and consistent losses separately. The intervals
use paired resampling of the twelve fits with seed 7316.

| Reference | Ordinary | Fits | 40 ms | Fits | More failures | Consistent losses | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Matched GPU control | +0.0006 [-0.0113, +0.0123] | 6/12 | -0.0064 [-0.0189, +0.0084] | 3/12 | Cart and pole | Seven bodies with 60 ms delay, New 60 ms delay, final 10 s | No |
| Fixed 8 | +0.0375 [+0.0291, +0.0458] | 12/12 | +0.0999 [+0.0882, +0.1123] | 12/12 | Cart and pole, Quadcopter | Quadcopter | No |
| Adaptive 8/16 | +0.0261 [+0.0139, +0.0376] | 11/12 | +0.0937 [+0.0774, +0.1115] | 12/12 | Cart and pole, Quadcopter | None | No |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Quadcopter
- Increased ordinary failures — Cart and pole, Quadcopter
- Change the general training recipe — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Attention with changing motors | +0.0682 | -0.7058 | -0.7968 | +0.6844 | -0.6016 | 1179 | 1019 | 982 |
| Ordinary | Matched GPU control | +0.0676 | -0.7101 | -0.7884 | +0.6846 | -0.6033 | 1181 | 1014 | 991 |
| Ordinary | Fixed 8 | +0.0307 | -0.8001 | -0.8228 | +0.6696 | -0.5662 | 1204 | 990 | 941 |
| Ordinary | Adaptive 8/16 | +0.0421 | -0.7913 | -0.8108 | +0.6672 | -0.5671 | 1189 | 994 | 975 |
| Ordinary | Zero commands | -0.5820 | -0.7645 | -0.7513 | -0.1845 | -0.6256 | 864 | 1022 | 672 |
| 40 ms delay | Attention with changing motors | -0.0135 | -0.8234 | -0.8169 | +0.6597 | -0.6283 | 1179 | 1114 | 1003 |
| 40 ms delay | Matched GPU control | -0.0071 | -0.8333 | -0.8150 | +0.6648 | -0.6121 | 1177 | 1119 | 1001 |
| 40 ms delay | Fixed 8 | -0.1133 | -0.8839 | -0.6945 | +0.6333 | -0.5799 | 1191 | 1069 | 981 |
| 40 ms delay | Adaptive 8/16 | -0.1072 | -0.8765 | -0.6920 | +0.6317 | -0.5895 | 1182 | 1099 | 986 |
| 60 ms delay | Attention with changing motors | -0.1314 | -0.8897 | -0.7183 | +0.6487 | -0.6697 | 1194 | 1151 | 1007 |
| 60 ms delay | Matched GPU control | -0.1182 | -0.9001 | -0.7208 | +0.6518 | -0.6732 | 1207 | 1150 | 1016 |
| 60 ms delay | Fixed 8 | -0.2269 | -0.9282 | -0.5727 | +0.5890 | -0.6402 | 1187 | 1142 | 978 |
| 60 ms delay | Adaptive 8/16 | -0.2217 | -0.9291 | -0.5247 | +0.5952 | -0.6580 | 1186 | 1152 | 999 |
| 60 ms begins halfway | Attention with changing motors | -0.0610 | -0.7875 | -0.7531 | +0.5470 | -0.9547 | 1192 | 1044 | 978 |
| 60 ms begins halfway | Matched GPU control | -0.0454 | -0.7952 | -0.7529 | +0.5512 | -0.9459 | 1189 | 1032 | 993 |
| 60 ms begins halfway | Fixed 8 | -0.1513 | -0.8979 | -0.6099 | +0.4968 | -0.8990 | 1195 | 1000 | 951 |
| 60 ms begins halfway | Adaptive 8/16 | -0.1474 | -0.8937 | -0.6030 | +0.4905 | -0.9340 | 1186 | 1011 | 971 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Attention with changing motors against matched gpu control

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0682 | +0.0676 | +0.0006 | [-0.0113, +0.0123] | 341/672 | 6/12 |
| Telescoping arm | +0.6610 | +0.6621 | -0.0011 | [-0.0135, +0.0119] | 48/96 | 5/12 |
| Reaching arm | +0.1160 | +0.1310 | -0.0150 | [-0.0434, +0.0139] | 49/96 | 5/12 |
| Planar drone | -0.8775 | -0.8748 | -0.0027 | [-0.0070, +0.0019] | 49/96 | 5/12 |
| Cart and pole | -0.0887 | -0.0891 | +0.0004 | [-0.0594, +0.0538] | 48/96 | 9/12 |
| Tracker | +0.6652 | +0.6638 | +0.0014 | [-0.0081, +0.0109] | 48/96 | 5/12 |
| Quadcopter | -0.5269 | -0.5306 | +0.0037 | [-0.0096, +0.0167] | 48/96 | 7/12 |
| Rover | +0.5284 | +0.5109 | +0.0175 | [-0.0309, +0.0616] | 51/96 | 8/12 |
| Tilting tray | -0.7058 | -0.7101 | +0.0042 | [-0.0146, +0.0220] | 47/96 | 7/12 |
| Overhead crane | -0.7968 | -0.7884 | -0.0084 | [-0.0340, +0.0174] | 51/96 | 5/12 |
| Connected tanks | +0.6844 | +0.6846 | -0.0001 | [-0.0141, +0.0142] | 49/96 | 7/12 |
| Reaction wheel | -0.6016 | -0.6033 | +0.0017 | [-0.0277, +0.0312] | 53/96 | 4/12 |
| Center | +0.8752 | +0.8813 | -0.0060 | [-0.0142, +0.0018] | 155/384 | 4/12 |
| Ring | +0.6100 | +0.6097 | +0.0003 | [-0.0167, +0.0175] | 200/384 | 6/12 |
| After reversal | +0.4367 | +0.4315 | +0.0051 | [-0.0102, +0.0198] | 186/384 | 8/12 |
| Ring feedback benefit | +1.0090 | +1.0149 | -0.0059 | [-0.0269, +0.0140] | 189/384 | 5/12 |
| Moving goal | +0.3946 | +0.4079 | -0.0133 | [-0.0324, +0.0055] | 38/96 | 4/12 |
| Moving feedback benefit | +0.1238 | +0.1333 | -0.0095 | [-0.0295, +0.0092] | 43/96 | 6/12 |
| Motor reversal, first 2 s | +0.3159 | +0.3059 | +0.0100 | [-0.0409, +0.0628] | 147/288 | 6/12 |
| Motor reversal, last 10 s | +0.4809 | +0.4910 | -0.0101 | [-0.0334, +0.0130] | 143/288 | 5/12 |
| Unchanged motors, same 2 s | +0.5105 | +0.5147 | -0.0042 | [-0.0361, +0.0286] | 160/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5347 | +0.5341 | +0.0005 | [-0.0112, +0.0138] | 153/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.1946 | -0.2088 | +0.0142 | [-0.0299, +0.0565] | 155/288 | 6/12 |
| Effect of motor reversal, last 10 s | -0.0537 | -0.0432 | -0.0106 | [-0.0298, +0.0082] | 142/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.3871 | +0.4171 | -0.0300 | [-0.0768, +0.0163] | 39/96 | 4/12 |
| Reaching arm, 40 ms delay | +0.0683 | +0.0744 | -0.0061 | [-0.0373, +0.0180] | 46/96 | 7/12 |
| Planar drone, 40 ms delay | -0.8718 | -0.8722 | +0.0004 | [-0.0041, +0.0050] | 48/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1860 | -0.1949 | +0.0089 | [-0.0190, +0.0372] | 52/96 | 6/12 |
| Tracker, 40 ms delay | +0.6064 | +0.6153 | -0.0088 | [-0.0179, -0.0001] | 45/96 | 4/12 |
| Quadcopter, 40 ms delay | -0.5307 | -0.5379 | +0.0072 | [-0.0042, +0.0183] | 57/96 | 8/12 |
| Rover, 40 ms delay | +0.4324 | +0.4483 | -0.0159 | [-0.0751, +0.0527] | 43/96 | 3/12 |
| Tilting tray, 40 ms delay | -0.8234 | -0.8333 | +0.0100 | [-0.0066, +0.0262] | 52/96 | 8/12 |
| Overhead crane, 40 ms delay | -0.8169 | -0.8150 | -0.0019 | [-0.0384, +0.0328] | 50/96 | 6/12 |
| Connected tanks, 40 ms delay | +0.6597 | +0.6648 | -0.0051 | [-0.0152, +0.0059] | 45/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.6283 | -0.6121 | -0.0162 | [-0.0407, +0.0082] | 37/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0135 | -0.0071 | -0.0064 | [-0.0189, +0.0084] | 330/672 | 3/12 |
| Telescoping arm, 60 ms delay | -0.2633 | -0.2388 | -0.0245 | [-0.0796, +0.0306] | 42/96 | 5/12 |
| Reaching arm, 60 ms delay | -0.0273 | +0.0111 | -0.0385 | [-0.0705, -0.0110] | 43/96 | 3/12 |
| Planar drone, 60 ms delay | -0.8765 | -0.8772 | +0.0008 | [-0.0036, +0.0057] | 54/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2325 | -0.2278 | -0.0047 | [-0.0240, +0.0170] | 48/96 | 4/12 |
| Tracker, 60 ms delay | +0.5746 | +0.5742 | +0.0003 | [-0.0132, +0.0130] | 45/96 | 7/12 |
| Quadcopter, 60 ms delay | -0.5353 | -0.5368 | +0.0015 | [-0.0103, +0.0134] | 47/96 | 5/12 |
| Rover, 60 ms delay | +0.4406 | +0.4676 | -0.0271 | [-0.0676, +0.0131] | 41/96 | 4/12 |
| Tilting tray, 60 ms delay | -0.8897 | -0.9001 | +0.0104 | [-0.0012, +0.0239] | 46/96 | 8/12 |
| Overhead crane, 60 ms delay | -0.7183 | -0.7208 | +0.0025 | [-0.0574, +0.0621] | 48/96 | 6/12 |
| Connected tanks, 60 ms delay | +0.6487 | +0.6518 | -0.0031 | [-0.0160, +0.0102] | 45/96 | 6/12 |
| Reaction wheel, 60 ms delay | -0.6697 | -0.6732 | +0.0035 | [-0.0184, +0.0250] | 43/96 | 6/12 |
| Seven bodies with 60 ms delay | -0.1314 | -0.1182 | -0.0132 | [-0.0230, -0.0029] | 320/672 | 2/12 |
| Telescoping arm, 60 ms begins halfway | +0.0057 | +0.0202 | -0.0145 | [-0.0521, +0.0214] | 43/96 | 6/12 |
| Reaching arm, 60 ms begins halfway | -0.0380 | +0.0502 | -0.0881 | [-0.1546, -0.0343] | 33/96 | 2/12 |
| Planar drone, 60 ms begins halfway | -0.8704 | -0.8772 | +0.0068 | [+0.0005, +0.0135] | 53/96 | 8/12 |
| Cart and pole, 60 ms begins halfway | -0.3444 | -0.3040 | -0.0404 | [-0.0697, -0.0124] | 44/96 | 4/12 |
| Tracker, 60 ms begins halfway | +0.5855 | +0.5808 | +0.0047 | [-0.0125, +0.0217] | 48/96 | 7/12 |
| Quadcopter, 60 ms begins halfway | -0.5703 | -0.5779 | +0.0077 | [-0.0082, +0.0225] | 52/96 | 8/12 |
| Rover, 60 ms begins halfway | +0.8045 | +0.7903 | +0.0142 | [-0.0043, +0.0326] | 50/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.7875 | -0.7952 | +0.0077 | [-0.0248, +0.0414] | 42/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.7531 | -0.7529 | -0.0002 | [-0.0417, +0.0418] | 46/96 | 6/12 |
| Connected tanks, 60 ms begins halfway | +0.5470 | +0.5512 | -0.0041 | [-0.0276, +0.0193] | 49/96 | 8/12 |
| Reaction wheel, 60 ms begins halfway | -0.9547 | -0.9459 | -0.0088 | [-0.0236, +0.0044] | 54/96 | 4/12 |
| New 60 ms delay, final 10 s | -0.0610 | -0.0454 | -0.0157 | [-0.0218, -0.0096] | 323/672 | 1/12 |
| Equal average, ordinary and 40 ms | +0.0274 | +0.0302 | -0.0029 | [-0.0120, +0.0074] | 335/672 | 5/12 |
| Effect of new delay, final 10 s | -0.1564 | -0.1434 | -0.0131 | [-0.0253, +0.0009] | 324/672 | 3/12 |
| Tanks after target swap | +0.5772 | +0.5742 | +0.0031 | [-0.0265, +0.0315] | 51/96 | 7/12 |

## Attention with changing motors against fixed 8

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0682 | +0.0307 | +0.0375 | [+0.0291, +0.0458] | 408/672 | 12/12 |
| Telescoping arm | +0.6610 | +0.4838 | +0.1772 | [+0.1495, +0.2063] | 91/96 | 12/12 |
| Reaching arm | +0.1160 | +0.0674 | +0.0485 | [+0.0243, +0.0737] | 68/96 | 11/12 |
| Planar drone | -0.8775 | -0.8778 | +0.0003 | [-0.0030, +0.0035] | 50/96 | 7/12 |
| Cart and pole | -0.0887 | -0.0643 | -0.0244 | [-0.0721, +0.0210] | 44/96 | 6/12 |
| Tracker | +0.6652 | +0.6206 | +0.0447 | [+0.0256, +0.0667] | 70/96 | 10/12 |
| Quadcopter | -0.5269 | -0.5000 | -0.0269 | [-0.0413, -0.0116] | 36/96 | 2/12 |
| Rover | +0.5284 | +0.4852 | +0.0432 | [+0.0091, +0.0749] | 49/96 | 9/12 |
| Tilting tray | -0.7058 | -0.8001 | +0.0942 | [+0.0592, +0.1283] | 74/96 | 10/12 |
| Overhead crane | -0.7968 | -0.8228 | +0.0260 | [-0.0221, +0.0764] | 63/96 | 7/12 |
| Connected tanks | +0.6844 | +0.6696 | +0.0149 | [+0.0026, +0.0291] | 55/96 | 10/12 |
| Reaction wheel | -0.6016 | -0.5662 | -0.0354 | [-0.0825, +0.0117] | 43/96 | 4/12 |
| Center | +0.8752 | +0.8213 | +0.0540 | [+0.0386, +0.0693] | 309/384 | 12/12 |
| Ring | +0.6100 | +0.4215 | +0.1885 | [+0.1700, +0.2074] | 327/384 | 12/12 |
| After reversal | +0.4367 | +0.2566 | +0.1801 | [+0.1594, +0.2008] | 328/384 | 12/12 |
| Ring feedback benefit | +1.0090 | +0.7415 | +0.2675 | [+0.2392, +0.2933] | 346/384 | 12/12 |
| Moving goal | +0.3946 | +0.3685 | +0.0260 | [-0.0057, +0.0627] | 55/96 | 6/12 |
| Moving feedback benefit | +0.1238 | +0.1047 | +0.0191 | [-0.0190, +0.0604] | 50/96 | 6/12 |
| Motor reversal, first 2 s | +0.3159 | +0.2584 | +0.0575 | [+0.0317, +0.0820] | 163/288 | 11/12 |
| Motor reversal, last 10 s | +0.4809 | +0.4472 | +0.0337 | [+0.0150, +0.0541] | 187/288 | 10/12 |
| Unchanged motors, same 2 s | +0.5105 | +0.4617 | +0.0488 | [+0.0258, +0.0739] | 182/288 | 10/12 |
| Unchanged motors, same 10 s | +0.5347 | +0.4812 | +0.0535 | [+0.0310, +0.0785] | 203/288 | 10/12 |
| Effect of motor reversal, first 2 s | -0.1946 | -0.2033 | +0.0087 | [-0.0242, +0.0410] | 149/288 | 7/12 |
| Effect of motor reversal, last 10 s | -0.0537 | -0.0340 | -0.0198 | [-0.0388, -0.0017] | 127/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.3871 | -0.1991 | +0.5862 | [+0.5036, +0.6724] | 95/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0683 | -0.0027 | +0.0710 | [+0.0475, +0.0931] | 70/96 | 11/12 |
| Planar drone, 40 ms delay | -0.8718 | -0.8737 | +0.0019 | [-0.0035, +0.0074] | 51/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.1860 | -0.1496 | -0.0364 | [-0.0807, +0.0038] | 38/96 | 5/12 |
| Tracker, 40 ms delay | +0.6064 | +0.4960 | +0.1105 | [+0.0939, +0.1271] | 94/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5307 | -0.5178 | -0.0129 | [-0.0296, +0.0027] | 45/96 | 6/12 |
| Rover, 40 ms delay | +0.4324 | +0.4536 | -0.0212 | [-0.0676, +0.0260] | 40/96 | 4/12 |
| Tilting tray, 40 ms delay | -0.8234 | -0.8839 | +0.0605 | [+0.0354, +0.0868] | 72/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.8169 | -0.6945 | -0.1224 | [-0.2151, -0.0362] | 44/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6597 | +0.6333 | +0.0265 | [+0.0146, +0.0374] | 66/96 | 11/12 |
| Reaction wheel, 40 ms delay | -0.6283 | -0.5799 | -0.0485 | [-0.0981, -0.0072] | 35/96 | 3/12 |
| Seven bodies with 40 ms delay | -0.0135 | -0.1133 | +0.0999 | [+0.0882, +0.1123] | 433/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2633 | -0.6900 | +0.4267 | [+0.3258, +0.5247] | 90/96 | 12/12 |
| Reaching arm, 60 ms delay | -0.0273 | -0.0573 | +0.0300 | [-0.0060, +0.0647] | 62/96 | 8/12 |
| Planar drone, 60 ms delay | -0.8765 | -0.8739 | -0.0026 | [-0.0070, +0.0022] | 46/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2325 | -0.2240 | -0.0085 | [-0.0270, +0.0124] | 43/96 | 4/12 |
| Tracker, 60 ms delay | +0.5746 | +0.4042 | +0.1703 | [+0.1442, +0.1946] | 95/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5353 | -0.5209 | -0.0145 | [-0.0239, -0.0042] | 41/96 | 4/12 |
| Rover, 60 ms delay | +0.4406 | +0.3737 | +0.0669 | [+0.0300, +0.1030] | 57/96 | 10/12 |
| Tilting tray, 60 ms delay | -0.8897 | -0.9282 | +0.0385 | [+0.0227, +0.0573] | 67/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.7183 | -0.5727 | -0.1457 | [-0.2410, -0.0562] | 34/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6487 | +0.5890 | +0.0596 | [+0.0417, +0.0792] | 73/96 | 12/12 |
| Reaction wheel, 60 ms delay | -0.6697 | -0.6402 | -0.0294 | [-0.0534, -0.0059] | 35/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.1314 | -0.2269 | +0.0955 | [+0.0836, +0.1073] | 434/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.0057 | -0.4305 | +0.4362 | [+0.3726, +0.4944] | 91/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | -0.0380 | -0.0613 | +0.0233 | [-0.0238, +0.0735] | 50/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8704 | -0.8719 | +0.0015 | [-0.0056, +0.0079] | 45/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3444 | -0.2922 | -0.0522 | [-0.0802, -0.0229] | 38/96 | 1/12 |
| Tracker, 60 ms begins halfway | +0.5855 | +0.4322 | +0.1533 | [+0.1265, +0.1793] | 81/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5703 | -0.5644 | -0.0058 | [-0.0227, +0.0122] | 46/96 | 4/12 |
| Rover, 60 ms begins halfway | +0.8045 | +0.7288 | +0.0758 | [+0.0461, +0.1092] | 76/96 | 12/12 |
| Tilting tray, 60 ms begins halfway | -0.7875 | -0.8979 | +0.1104 | [+0.0690, +0.1524] | 78/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7531 | -0.6099 | -0.1432 | [-0.2277, -0.0667] | 35/96 | 2/12 |
| Connected tanks, 60 ms begins halfway | +0.5470 | +0.4968 | +0.0503 | [+0.0371, +0.0644] | 61/96 | 12/12 |
| Reaction wheel, 60 ms begins halfway | -0.9547 | -0.8990 | -0.0557 | [-0.0930, -0.0208] | 26/96 | 3/12 |
| New 60 ms delay, final 10 s | -0.0610 | -0.1513 | +0.0903 | [+0.0754, +0.1044] | 427/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0274 | -0.0413 | +0.0687 | [+0.0601, +0.0775] | 427/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1564 | -0.2064 | +0.0499 | [+0.0323, +0.0666] | 412/672 | 10/12 |
| Tanks after target swap | +0.5772 | +0.5717 | +0.0055 | [-0.0110, +0.0248] | 45/96 | 5/12 |

## Attention with changing motors against adaptive 8/16

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0682 | +0.0421 | +0.0261 | [+0.0139, +0.0376] | 385/672 | 11/12 |
| Telescoping arm | +0.6610 | +0.5160 | +0.1450 | [+0.1120, +0.1776] | 87/96 | 12/12 |
| Reaching arm | +0.1160 | +0.1079 | +0.0081 | [-0.0215, +0.0367] | 48/96 | 8/12 |
| Planar drone | -0.8775 | -0.8731 | -0.0044 | [-0.0082, -0.0002] | 49/96 | 3/12 |
| Cart and pole | -0.0887 | -0.0657 | -0.0230 | [-0.0679, +0.0183] | 45/96 | 5/12 |
| Tracker | +0.6652 | +0.6359 | +0.0294 | [+0.0098, +0.0501] | 61/96 | 9/12 |
| Quadcopter | -0.5269 | -0.5186 | -0.0083 | [-0.0233, +0.0068] | 40/96 | 6/12 |
| Rover | +0.5284 | +0.4926 | +0.0358 | [-0.0011, +0.0678] | 55/96 | 10/12 |
| Tilting tray | -0.7058 | -0.7913 | +0.0854 | [+0.0483, +0.1230] | 73/96 | 10/12 |
| Overhead crane | -0.7968 | -0.8108 | +0.0140 | [-0.0401, +0.0692] | 62/96 | 6/12 |
| Connected tanks | +0.6844 | +0.6672 | +0.0173 | [+0.0028, +0.0323] | 56/96 | 10/12 |
| Reaction wheel | -0.6016 | -0.5671 | -0.0345 | [-0.0894, +0.0270] | 44/96 | 3/12 |
| Center | +0.8752 | +0.8417 | +0.0336 | [+0.0211, +0.0455] | 287/384 | 11/12 |
| Ring | +0.6100 | +0.5572 | +0.0528 | [+0.0329, +0.0726] | 259/384 | 11/12 |
| After reversal | +0.4367 | +0.3720 | +0.0647 | [+0.0399, +0.0895] | 243/384 | 11/12 |
| Ring feedback benefit | +1.0090 | +0.9101 | +0.0989 | [+0.0644, +0.1322] | 270/384 | 12/12 |
| Moving goal | +0.3946 | +0.3546 | +0.0400 | [+0.0066, +0.0781] | 53/96 | 8/12 |
| Moving feedback benefit | +0.1238 | +0.0907 | +0.0331 | [+0.0010, +0.0698] | 53/96 | 7/12 |
| Motor reversal, first 2 s | +0.3159 | +0.2987 | +0.0172 | [-0.0167, +0.0507] | 154/288 | 7/12 |
| Motor reversal, last 10 s | +0.4809 | +0.4658 | +0.0151 | [-0.0035, +0.0339] | 153/288 | 9/12 |
| Unchanged motors, same 2 s | +0.5105 | +0.4798 | +0.0307 | [+0.0104, +0.0482] | 165/288 | 10/12 |
| Unchanged motors, same 10 s | +0.5347 | +0.5111 | +0.0236 | [-0.0036, +0.0468] | 171/288 | 9/12 |
| Effect of motor reversal, first 2 s | -0.1946 | -0.1811 | -0.0135 | [-0.0518, +0.0230] | 142/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0537 | -0.0452 | -0.0085 | [-0.0374, +0.0243] | 134/288 | 4/12 |
| Telescoping arm, 40 ms delay | +0.3871 | -0.1873 | +0.5744 | [+0.4766, +0.6763] | 94/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0683 | +0.0403 | +0.0280 | [+0.0020, +0.0584] | 60/96 | 8/12 |
| Planar drone, 40 ms delay | -0.8718 | -0.8736 | +0.0018 | [-0.0029, +0.0064] | 57/96 | 8/12 |
| Cart and pole, 40 ms delay | -0.1860 | -0.1736 | -0.0124 | [-0.0526, +0.0239] | 49/96 | 6/12 |
| Tracker, 40 ms delay | +0.6064 | +0.5081 | +0.0983 | [+0.0867, +0.1100] | 90/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5307 | -0.5233 | -0.0074 | [-0.0223, +0.0065] | 48/96 | 6/12 |
| Rover, 40 ms delay | +0.4324 | +0.4594 | -0.0270 | [-0.0706, +0.0202] | 40/96 | 4/12 |
| Tilting tray, 40 ms delay | -0.8234 | -0.8765 | +0.0531 | [+0.0305, +0.0772] | 70/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.8169 | -0.6920 | -0.1249 | [-0.2085, -0.0460] | 45/96 | 2/12 |
| Connected tanks, 40 ms delay | +0.6597 | +0.6317 | +0.0281 | [+0.0184, +0.0382] | 67/96 | 12/12 |
| Reaction wheel, 40 ms delay | -0.6283 | -0.5895 | -0.0388 | [-0.0864, +0.0001] | 42/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0135 | -0.1072 | +0.0937 | [+0.0774, +0.1115] | 438/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2633 | -0.6911 | +0.4278 | [+0.3358, +0.5198] | 92/96 | 12/12 |
| Reaching arm, 60 ms delay | -0.0273 | -0.0386 | +0.0113 | [-0.0227, +0.0423] | 55/96 | 10/12 |
| Planar drone, 60 ms delay | -0.8765 | -0.8755 | -0.0010 | [-0.0045, +0.0030] | 42/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2325 | -0.2300 | -0.0026 | [-0.0193, +0.0153] | 43/96 | 5/12 |
| Tracker, 60 ms delay | +0.5746 | +0.4257 | +0.1489 | [+0.1198, +0.1783] | 90/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5353 | -0.5298 | -0.0055 | [-0.0124, +0.0022] | 50/96 | 4/12 |
| Rover, 60 ms delay | +0.4406 | +0.3875 | +0.0531 | [+0.0207, +0.0839] | 54/96 | 10/12 |
| Tilting tray, 60 ms delay | -0.8897 | -0.9291 | +0.0394 | [+0.0244, +0.0565] | 61/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.7183 | -0.5247 | -0.1936 | [-0.2750, -0.1143] | 34/96 | 1/12 |
| Connected tanks, 60 ms delay | +0.6487 | +0.5952 | +0.0534 | [+0.0371, +0.0683] | 72/96 | 11/12 |
| Reaction wheel, 60 ms delay | -0.6697 | -0.6580 | -0.0117 | [-0.0354, +0.0148] | 39/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1314 | -0.2217 | +0.0903 | [+0.0761, +0.1046] | 426/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.0057 | -0.4844 | +0.4901 | [+0.4232, +0.5548] | 88/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | -0.0380 | -0.0241 | -0.0139 | [-0.0521, +0.0245] | 45/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8704 | -0.8688 | -0.0016 | [-0.0068, +0.0043] | 45/96 | 3/12 |
| Cart and pole, 60 ms begins halfway | -0.3444 | -0.3035 | -0.0409 | [-0.0763, -0.0072] | 34/96 | 3/12 |
| Tracker, 60 ms begins halfway | +0.5855 | +0.4575 | +0.1280 | [+0.0898, +0.1632] | 75/96 | 11/12 |
| Quadcopter, 60 ms begins halfway | -0.5703 | -0.5610 | -0.0092 | [-0.0295, +0.0109] | 44/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.8045 | +0.7522 | +0.0523 | [+0.0354, +0.0672] | 75/96 | 11/12 |
| Tilting tray, 60 ms begins halfway | -0.7875 | -0.8937 | +0.1062 | [+0.0672, +0.1444] | 76/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7531 | -0.6030 | -0.1501 | [-0.2297, -0.0787] | 36/96 | 1/12 |
| Connected tanks, 60 ms begins halfway | +0.5470 | +0.4905 | +0.0565 | [+0.0274, +0.0869] | 69/96 | 10/12 |
| Reaction wheel, 60 ms begins halfway | -0.9547 | -0.9340 | -0.0207 | [-0.0525, +0.0125] | 37/96 | 2/12 |
| New 60 ms delay, final 10 s | -0.0610 | -0.1474 | +0.0864 | [+0.0738, +0.0979] | 406/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0274 | -0.0325 | +0.0599 | [+0.0476, +0.0716] | 422/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1564 | -0.2183 | +0.0619 | [+0.0438, +0.0817] | 400/672 | 12/12 |
| Tanks after target swap | +0.5772 | +0.5549 | +0.0223 | [+0.0017, +0.0429] | 57/96 | 8/12 |

## Attention with changing motors against zero commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0682 | -0.5820 | +0.6502 | [+0.6326, +0.6671] | 441/672 | 12/12 |
| Telescoping arm | +0.6610 | -0.7648 | +1.4258 | [+1.3694, +1.4781] | 96/96 | 12/12 |
| Reaching arm | +0.1160 | -0.8040 | +0.9200 | [+0.8855, +0.9552] | 96/96 | 12/12 |
| Planar drone | -0.8775 | -0.8360 | -0.0415 | [-0.0515, -0.0329] | 15/96 | 0/12 |
| Cart and pole | -0.0887 | -0.0967 | +0.0080 | [-0.0203, +0.0408] | 42/96 | 7/12 |
| Tracker | +0.6652 | -0.4190 | +1.0842 | [+1.0359, +1.1310] | 96/96 | 12/12 |
| Quadcopter | -0.5269 | -0.2844 | -0.2425 | [-0.2581, -0.2273] | 0/96 | 0/12 |
| Rover | +0.5284 | -0.8693 | +1.3977 | [+1.3689, +1.4274] | 96/96 | 12/12 |
| Tilting tray | -0.7058 | -0.7645 | +0.0586 | [+0.0235, +0.0945] | 66/96 | 9/12 |
| Overhead crane | -0.7968 | -0.7513 | -0.0455 | [-0.0910, +0.0026] | 35/96 | 3/12 |
| Connected tanks | +0.6844 | -0.1845 | +0.8690 | [+0.8570, +0.8800] | 96/96 | 12/12 |
| Reaction wheel | -0.6016 | -0.6256 | +0.0240 | [-0.0068, +0.0556] | 47/96 | 9/12 |
| Tanks after target swap | +0.5772 | -0.1925 | +0.7697 | [+0.7528, +0.7849] | 96/96 | 12/12 |

[All visits](data/physics-confirm.json) · [Evaluation](../../lab/continual/attention/transfer_confirm.py) ·
[Analysis](../../lab/continual/attention/confirm_results.py) · [Reproduction](reproduce.md)

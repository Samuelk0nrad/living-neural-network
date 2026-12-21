# Fresh training · All pairs · small attention

**Keep the existing training recommendation.**
This test is exploratory because no method passed the full development screen.
Only the [development choice](development.md), `pairs-small-attention`,
entered this [test](protocol.md). Each GPU model has 4,073 weights.

All pairs and the menu control saw identical labels and
batches. Original training used the same predictor and resource
budgets with the old two-command data. The two CPU controls use
different memory windows on the same 4,058 trained weights.
No drive is a separate diagnostic and never proposes an action.

Seeds 800–811 each faced eight new starts per body (110000–110095).
Each score weights the seven primary bodies equally. The other four
are measured separately. No saved controller was selected on these starts.

## Which comparisons held?

Fits ahead counts the twelve independent training pairs at each
timing. Both means must improve with at least ten paired wins each.
Report the three ordinary failure differences separately. Positive
counts mean more crashes or falls. Repeated failures count.

| Against | Ordinary | Fits ahead | 40 ms | Fits ahead | Extra planar crashes | Extra cart falls | Extra quad crashes | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Original training | -0.00304 | 6 | -0.01232 | 4 | 27 | -3 | -11 | No |
| Same menus vs zero | +0.00044 | 5 | +0.00108 | 6 | -7 | -11 | 12 | No |
| Fixed 8 (CPU) | +0.02748 | 11 | +0.08187 | 12 | -12 | 6 | 17 | No |
| Adaptive 8/16 (CPU) | +0.01596 | 8 | +0.08043 | 12 | 16 | 17 | 8 | No |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — Ring feedback benefit, After reversal, Motor reversal, last 10 s
- Increased ordinary failures — Planar drone, Quadcopter, Cart and pole
- Change the general training method — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | All pairs, small attention | +0.0731 | -0.7405 | -0.8304 | +0.6714 | -0.5984 | 1190 | 992 | 981 |
| Ordinary | Original training | +0.0762 | -0.7243 | -0.8323 | +0.6777 | -0.6190 | 1163 | 995 | 992 |
| Ordinary | Same menus vs zero | +0.0727 | -0.7586 | -0.8432 | +0.6751 | -0.5702 | 1197 | 1003 | 969 |
| Ordinary | Fixed 8 (CPU) | +0.0457 | -0.8285 | -0.7915 | +0.6672 | -0.5556 | 1202 | 986 | 964 |
| Ordinary | Adaptive 8/16 (CPU) | +0.0572 | -0.8304 | -0.7904 | +0.6750 | -0.5670 | 1174 | 975 | 973 |
| Ordinary | No drive | -0.5574 | -0.7706 | -0.7909 | -0.1905 | -0.6166 | 864 | 1024 | 672 |
| 40 ms delay | All pairs, small attention | -0.0149 | -0.8385 | -0.8131 | +0.6567 | -0.5923 | 1175 | 1122 | 994 |
| 40 ms delay | Original training | -0.0026 | -0.8369 | -0.8308 | +0.6722 | -0.5962 | 1192 | 1127 | 1015 |
| 40 ms delay | Same menus vs zero | -0.0160 | -0.8299 | -0.8060 | +0.6633 | -0.5788 | 1191 | 1126 | 1003 |
| 40 ms delay | Fixed 8 (CPU) | -0.0967 | -0.8872 | -0.6879 | +0.6314 | -0.5842 | 1183 | 1081 | 1000 |
| 40 ms delay | Adaptive 8/16 (CPU) | -0.0953 | -0.8847 | -0.6766 | +0.6355 | -0.6067 | 1176 | 1102 | 1009 |
| 60 ms delay | All pairs, small attention | -0.1301 | -0.8969 | -0.7269 | +0.6396 | -0.6494 | 1195 | 1168 | 1010 |
| 60 ms delay | Original training | -0.1244 | -0.9062 | -0.7584 | +0.6491 | -0.6589 | 1189 | 1159 | 1027 |
| 60 ms delay | Same menus vs zero | -0.1376 | -0.9033 | -0.7257 | +0.6288 | -0.6651 | 1208 | 1173 | 1003 |
| 60 ms delay | Fixed 8 (CPU) | -0.2207 | -0.9289 | -0.5703 | +0.5989 | -0.6186 | 1187 | 1143 | 1003 |
| 60 ms delay | Adaptive 8/16 (CPU) | -0.2092 | -0.9355 | -0.5803 | +0.5991 | -0.6424 | 1179 | 1145 | 1027 |
| 60 ms begins halfway | All pairs, small attention | -0.0475 | -0.8333 | -0.7519 | +0.5212 | -0.9502 | 1195 | 1024 | 987 |
| 60 ms begins halfway | Original training | -0.0355 | -0.8145 | -0.7499 | +0.5373 | -0.9547 | 1175 | 1020 | 995 |
| 60 ms begins halfway | Same menus vs zero | -0.0503 | -0.8432 | -0.7428 | +0.5358 | -0.9300 | 1201 | 1009 | 967 |
| 60 ms begins halfway | Fixed 8 (CPU) | -0.1345 | -0.9186 | -0.5929 | +0.5090 | -0.8943 | 1190 | 1010 | 985 |
| 60 ms begins halfway | Adaptive 8/16 (CPU) | -0.1367 | -0.9186 | -0.6104 | +0.5102 | -0.9190 | 1184 | 1017 | 970 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## All pairs, small attention against original training

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0731 | +0.0762 | -0.0030 | [-0.0154, +0.0086] | 310/672 | 6/12 |
| Telescoping arm | +0.6317 | +0.6502 | -0.0185 | [-0.0428, +0.0060] | 38/96 | 4/12 |
| Reaching arm | +0.1547 | +0.1412 | +0.0135 | [-0.0164, +0.0511] | 47/96 | 5/12 |
| Planar drone | -0.8560 | -0.8538 | -0.0022 | [-0.0072, +0.0029] | 42/96 | 6/12 |
| Cart and pole | -0.0701 | -0.0640 | -0.0062 | [-0.0595, +0.0474] | 46/96 | 6/12 |
| Tracker | +0.6619 | +0.6682 | -0.0063 | [-0.0185, +0.0047] | 44/96 | 5/12 |
| Quadcopter | -0.5224 | -0.5201 | -0.0023 | [-0.0188, +0.0129] | 49/96 | 6/12 |
| Rover | +0.5123 | +0.5115 | +0.0007 | [-0.0478, +0.0516] | 44/96 | 5/12 |
| Tilting tray | -0.7405 | -0.7243 | -0.0162 | [-0.0375, +0.0039] | 43/96 | 4/12 |
| Overhead crane | -0.8304 | -0.8323 | +0.0019 | [-0.0193, +0.0235] | 49/96 | 6/12 |
| Connected tanks | +0.6714 | +0.6777 | -0.0063 | [-0.0155, +0.0040] | 43/96 | 3/12 |
| Reaction wheel | -0.5984 | -0.6190 | +0.0207 | [-0.0109, +0.0532] | 51/96 | 7/12 |
| Center | +0.8416 | +0.8495 | -0.0080 | [-0.0173, +0.0004] | 164/384 | 4/12 |
| Ring | +0.5565 | +0.6006 | -0.0441 | [-0.0672, -0.0194] | 153/384 | 3/12 |
| After reversal | +0.3315 | +0.3746 | -0.0431 | [-0.0633, -0.0227] | 137/384 | 1/12 |
| Ring feedback benefit | +0.9180 | +0.9749 | -0.0569 | [-0.0804, -0.0329] | 164/384 | 2/12 |
| Moving goal | +0.4114 | +0.4229 | -0.0115 | [-0.0353, +0.0149] | 48/96 | 4/12 |
| Moving feedback benefit | +0.1461 | +0.1502 | -0.0040 | [-0.0271, +0.0218] | 47/96 | 4/12 |
| Motor reversal, first 2 s | +0.2768 | +0.2864 | -0.0095 | [-0.0543, +0.0295] | 138/288 | 8/12 |
| Motor reversal, last 10 s | +0.4830 | +0.4881 | -0.0051 | [-0.0295, +0.0256] | 140/288 | 2/12 |
| Unchanged motors, same 2 s | +0.4796 | +0.4805 | -0.0009 | [-0.0313, +0.0291] | 126/288 | 6/12 |
| Unchanged motors, same 10 s | +0.5325 | +0.5423 | -0.0098 | [-0.0238, +0.0051] | 131/288 | 3/12 |
| Effect of motor reversal, first 2 s | -0.2028 | -0.1941 | -0.0087 | [-0.0439, +0.0278] | 145/288 | 4/12 |
| Effect of motor reversal, last 10 s | -0.0495 | -0.0542 | +0.0047 | [-0.0157, +0.0277] | 152/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4066 | +0.4289 | -0.0223 | [-0.0563, +0.0150] | 45/96 | 3/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.1258 | -0.0485 | [-0.0953, -0.0007] | 37/96 | 3/12 |
| Planar drone, 40 ms delay | -0.8518 | -0.8559 | +0.0041 | [-0.0003, +0.0084] | 51/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.1947 | -0.1995 | +0.0048 | [-0.0307, +0.0370] | 52/96 | 9/12 |
| Tracker, 40 ms delay | +0.5889 | +0.6088 | -0.0199 | [-0.0347, -0.0055] | 34/96 | 3/12 |
| Quadcopter, 40 ms delay | -0.5203 | -0.5348 | +0.0145 | [+0.0029, +0.0271] | 64/96 | 9/12 |
| Rover, 40 ms delay | +0.3898 | +0.4087 | -0.0189 | [-0.0861, +0.0436] | 39/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8385 | -0.8369 | -0.0016 | [-0.0197, +0.0152] | 45/96 | 6/12 |
| Overhead crane, 40 ms delay | -0.8131 | -0.8308 | +0.0177 | [-0.0178, +0.0488] | 48/96 | 10/12 |
| Connected tanks, 40 ms delay | +0.6567 | +0.6722 | -0.0155 | [-0.0276, -0.0037] | 35/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.5923 | -0.5962 | +0.0039 | [-0.0378, +0.0479] | 44/96 | 6/12 |
| Seven bodies with 40 ms delay | -0.0149 | -0.0026 | -0.0123 | [-0.0287, +0.0027] | 322/672 | 4/12 |
| Telescoping arm, 60 ms delay | -0.2390 | -0.2326 | -0.0063 | [-0.0930, +0.0929] | 48/96 | 5/12 |
| Reaching arm, 60 ms delay | -0.0291 | +0.0164 | -0.0455 | [-0.0890, -0.0087] | 39/96 | 3/12 |
| Planar drone, 60 ms delay | -0.8513 | -0.8533 | +0.0019 | [-0.0016, +0.0058] | 56/96 | 8/12 |
| Cart and pole, 60 ms delay | -0.2506 | -0.2373 | -0.0133 | [-0.0302, +0.0048] | 50/96 | 4/12 |
| Tracker, 60 ms delay | +0.5415 | +0.5698 | -0.0282 | [-0.0480, -0.0102] | 34/96 | 4/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5350 | +0.0104 | [+0.0002, +0.0215] | 47/96 | 7/12 |
| Rover, 60 ms delay | +0.4423 | +0.4012 | +0.0412 | [-0.0107, +0.0956] | 55/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8969 | -0.9062 | +0.0092 | [-0.0059, +0.0244] | 50/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.7269 | -0.7584 | +0.0315 | [-0.0237, +0.0847] | 52/96 | 8/12 |
| Connected tanks, 60 ms delay | +0.6396 | +0.6491 | -0.0095 | [-0.0243, +0.0043] | 45/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6494 | -0.6589 | +0.0095 | [-0.0159, +0.0353] | 58/96 | 7/12 |
| Seven bodies with 60 ms delay | -0.1301 | -0.1244 | -0.0057 | [-0.0234, +0.0150] | 329/672 | 3/12 |
| Telescoping arm, 60 ms begins halfway | +0.0118 | +0.0913 | -0.0794 | [-0.1601, +0.0048] | 37/96 | 4/12 |
| Reaching arm, 60 ms begins halfway | +0.0397 | +0.0342 | +0.0055 | [-0.0352, +0.0513] | 49/96 | 4/12 |
| Planar drone, 60 ms begins halfway | -0.8368 | -0.8348 | -0.0019 | [-0.0065, +0.0025] | 47/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3224 | -0.3229 | +0.0005 | [-0.0486, +0.0464] | 51/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.5615 | +0.5769 | -0.0154 | [-0.0401, +0.0103] | 39/96 | 6/12 |
| Quadcopter, 60 ms begins halfway | -0.5768 | -0.5658 | -0.0110 | [-0.0307, +0.0080] | 41/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7901 | +0.7723 | +0.0177 | [-0.0115, +0.0524] | 51/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.8333 | -0.8145 | -0.0188 | [-0.0512, +0.0100] | 45/96 | 5/12 |
| Overhead crane, 60 ms begins halfway | -0.7519 | -0.7499 | -0.0020 | [-0.0287, +0.0255] | 49/96 | 6/12 |
| Connected tanks, 60 ms begins halfway | +0.5212 | +0.5373 | -0.0161 | [-0.0391, +0.0088] | 43/96 | 4/12 |
| Reaction wheel, 60 ms begins halfway | -0.9502 | -0.9547 | +0.0045 | [-0.0123, +0.0209] | 60/96 | 8/12 |
| New 60 ms delay, final 10 s | -0.0475 | -0.0355 | -0.0120 | [-0.0317, +0.0047] | 315/672 | 5/12 |
| Equal average, ordinary and 40 ms | +0.0291 | +0.0368 | -0.0077 | [-0.0192, +0.0036] | 308/672 | 5/12 |
| Effect of new delay, final 10 s | -0.1467 | -0.1438 | -0.0030 | [-0.0166, +0.0112] | 328/672 | 4/12 |
| Tanks after target swap | +0.5586 | +0.5657 | -0.0071 | [-0.0208, +0.0086] | 47/96 | 3/12 |

## All pairs, small attention against same menus vs zero

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0731 | +0.0727 | +0.0004 | [-0.0070, +0.0086] | 327/672 | 5/12 |
| Telescoping arm | +0.6317 | +0.6442 | -0.0125 | [-0.0316, +0.0082] | 42/96 | 4/12 |
| Reaching arm | +0.1547 | +0.1348 | +0.0199 | [-0.0070, +0.0453] | 51/96 | 7/12 |
| Planar drone | -0.8560 | -0.8520 | -0.0040 | [-0.0099, +0.0017] | 46/96 | 4/12 |
| Cart and pole | -0.0701 | -0.0760 | +0.0058 | [-0.0364, +0.0552] | 47/96 | 7/12 |
| Tracker | +0.6619 | +0.6644 | -0.0026 | [-0.0169, +0.0097] | 48/96 | 8/12 |
| Quadcopter | -0.5224 | -0.5078 | -0.0145 | [-0.0282, -0.0007] | 39/96 | 3/12 |
| Rover | +0.5123 | +0.5013 | +0.0109 | [-0.0254, +0.0469] | 54/96 | 6/12 |
| Tilting tray | -0.7405 | -0.7586 | +0.0181 | [+0.0058, +0.0311] | 52/96 | 8/12 |
| Overhead crane | -0.8304 | -0.8432 | +0.0128 | [-0.0059, +0.0346] | 50/96 | 5/12 |
| Connected tanks | +0.6714 | +0.6751 | -0.0037 | [-0.0138, +0.0059] | 41/96 | 6/12 |
| Reaction wheel | -0.5984 | -0.5702 | -0.0281 | [-0.0555, -0.0002] | 42/96 | 3/12 |
| Center | +0.8416 | +0.8380 | +0.0035 | [-0.0071, +0.0139] | 191/384 | 7/12 |
| Ring | +0.5565 | +0.5715 | -0.0150 | [-0.0327, +0.0069] | 174/384 | 3/12 |
| After reversal | +0.3315 | +0.3259 | +0.0056 | [-0.0148, +0.0267] | 189/384 | 5/12 |
| Ring feedback benefit | +0.9180 | +0.9298 | -0.0118 | [-0.0309, +0.0094] | 175/384 | 4/12 |
| Moving goal | +0.4114 | +0.4068 | +0.0045 | [-0.0111, +0.0202] | 46/96 | 7/12 |
| Moving feedback benefit | +0.1461 | +0.1384 | +0.0077 | [-0.0122, +0.0269] | 47/96 | 8/12 |
| Motor reversal, first 2 s | +0.2768 | +0.2888 | -0.0120 | [-0.0468, +0.0241] | 132/288 | 4/12 |
| Motor reversal, last 10 s | +0.4830 | +0.4895 | -0.0065 | [-0.0279, +0.0166] | 130/288 | 5/12 |
| Unchanged motors, same 2 s | +0.4796 | +0.4705 | +0.0091 | [-0.0181, +0.0379] | 132/288 | 6/12 |
| Unchanged motors, same 10 s | +0.5325 | +0.5377 | -0.0051 | [-0.0178, +0.0071] | 131/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.2028 | -0.1817 | -0.0211 | [-0.0519, +0.0101] | 138/288 | 6/12 |
| Effect of motor reversal, last 10 s | -0.0495 | -0.0482 | -0.0014 | [-0.0153, +0.0152] | 138/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4066 | +0.3604 | +0.0462 | [+0.0066, +0.0853] | 63/96 | 9/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.0952 | -0.0179 | [-0.0472, +0.0086] | 45/96 | 4/12 |
| Planar drone, 40 ms delay | -0.8518 | -0.8499 | -0.0019 | [-0.0065, +0.0022] | 45/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1947 | -0.2024 | +0.0078 | [-0.0176, +0.0308] | 46/96 | 8/12 |
| Tracker, 40 ms delay | +0.5889 | +0.5943 | -0.0054 | [-0.0165, +0.0059] | 45/96 | 4/12 |
| Quadcopter, 40 ms delay | -0.5203 | -0.5249 | +0.0046 | [-0.0094, +0.0178] | 44/96 | 8/12 |
| Rover, 40 ms delay | +0.3898 | +0.4156 | -0.0258 | [-0.0830, +0.0341] | 43/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8385 | -0.8299 | -0.0085 | [-0.0270, +0.0093] | 47/96 | 5/12 |
| Overhead crane, 40 ms delay | -0.8131 | -0.8060 | -0.0071 | [-0.0413, +0.0235] | 55/96 | 7/12 |
| Connected tanks, 40 ms delay | +0.6567 | +0.6633 | -0.0066 | [-0.0186, +0.0052] | 39/96 | 6/12 |
| Reaction wheel, 40 ms delay | -0.5923 | -0.5788 | -0.0135 | [-0.0445, +0.0188] | 44/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0149 | -0.0160 | +0.0011 | [-0.0104, +0.0134] | 331/672 | 6/12 |
| Telescoping arm, 60 ms delay | -0.2390 | -0.3148 | +0.0758 | [+0.0114, +0.1394] | 56/96 | 10/12 |
| Reaching arm, 60 ms delay | -0.0291 | +0.0228 | -0.0519 | [-0.0907, -0.0133] | 38/96 | 2/12 |
| Planar drone, 60 ms delay | -0.8513 | -0.8552 | +0.0038 | [-0.0008, +0.0091] | 54/96 | 10/12 |
| Cart and pole, 60 ms delay | -0.2506 | -0.2451 | -0.0054 | [-0.0306, +0.0194] | 44/96 | 5/12 |
| Tracker, 60 ms delay | +0.5415 | +0.5522 | -0.0107 | [-0.0258, +0.0052] | 40/96 | 4/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5285 | +0.0038 | [-0.0083, +0.0154] | 50/96 | 8/12 |
| Rover, 60 ms delay | +0.4423 | +0.4054 | +0.0369 | [+0.0067, +0.0689] | 54/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8969 | -0.9033 | +0.0064 | [-0.0059, +0.0198] | 44/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.7269 | -0.7257 | -0.0012 | [-0.0271, +0.0254] | 45/96 | 7/12 |
| Connected tanks, 60 ms delay | +0.6396 | +0.6288 | +0.0108 | [+0.0045, +0.0179] | 57/96 | 10/12 |
| Reaction wheel, 60 ms delay | -0.6494 | -0.6651 | +0.0157 | [-0.0064, +0.0367] | 54/96 | 8/12 |
| Seven bodies with 60 ms delay | -0.1301 | -0.1376 | +0.0075 | [+0.0000, +0.0171] | 336/672 | 9/12 |
| Telescoping arm, 60 ms begins halfway | +0.0118 | -0.0497 | +0.0616 | [+0.0101, +0.1131] | 56/96 | 9/12 |
| Reaching arm, 60 ms begins halfway | +0.0397 | +0.0374 | +0.0023 | [-0.0473, +0.0529] | 44/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8368 | -0.8364 | -0.0004 | [-0.0061, +0.0059] | 47/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3224 | -0.2960 | -0.0264 | [-0.0700, +0.0226] | 44/96 | 5/12 |
| Tracker, 60 ms begins halfway | +0.5615 | +0.5584 | +0.0031 | [-0.0140, +0.0200] | 51/96 | 8/12 |
| Quadcopter, 60 ms begins halfway | -0.5768 | -0.5552 | -0.0216 | [-0.0386, -0.0078] | 40/96 | 3/12 |
| Rover, 60 ms begins halfway | +0.7901 | +0.7890 | +0.0010 | [-0.0167, +0.0211] | 46/96 | 6/12 |
| Tilting tray, 60 ms begins halfway | -0.8333 | -0.8432 | +0.0098 | [-0.0026, +0.0232] | 52/96 | 9/12 |
| Overhead crane, 60 ms begins halfway | -0.7519 | -0.7428 | -0.0090 | [-0.0709, +0.0444] | 45/96 | 7/12 |
| Connected tanks, 60 ms begins halfway | +0.5212 | +0.5358 | -0.0146 | [-0.0396, +0.0098] | 44/96 | 6/12 |
| Reaction wheel, 60 ms begins halfway | -0.9502 | -0.9300 | -0.0202 | [-0.0350, -0.0080] | 41/96 | 2/12 |
| New 60 ms delay, final 10 s | -0.0475 | -0.0503 | +0.0028 | [-0.0064, +0.0126] | 328/672 | 7/12 |
| Equal average, ordinary and 40 ms | +0.0291 | +0.0284 | +0.0008 | [-0.0074, +0.0088] | 332/672 | 7/12 |
| Effect of new delay, final 10 s | -0.1467 | -0.1529 | +0.0062 | [-0.0046, +0.0178] | 359/672 | 6/12 |
| Tanks after target swap | +0.5586 | +0.5644 | -0.0058 | [-0.0241, +0.0111] | 42/96 | 6/12 |

## All pairs, small attention against fixed 8 (cpu)

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0731 | +0.0457 | +0.0275 | [+0.0152, +0.0405] | 398/672 | 11/12 |
| Telescoping arm | +0.6317 | +0.5270 | +0.1047 | [+0.0787, +0.1356] | 83/96 | 12/12 |
| Reaching arm | +0.1547 | +0.1051 | +0.0496 | [+0.0273, +0.0718] | 64/96 | 10/12 |
| Planar drone | -0.8560 | -0.8563 | +0.0003 | [-0.0064, +0.0065] | 49/96 | 7/12 |
| Cart and pole | -0.0701 | -0.0570 | -0.0132 | [-0.0562, +0.0337] | 43/96 | 5/12 |
| Tracker | +0.6619 | +0.6303 | +0.0316 | [+0.0247, +0.0387] | 62/96 | 12/12 |
| Quadcopter | -0.5224 | -0.5185 | -0.0038 | [-0.0221, +0.0131] | 43/96 | 6/12 |
| Rover | +0.5123 | +0.4891 | +0.0232 | [-0.0180, +0.0649] | 54/96 | 6/12 |
| Tilting tray | -0.7405 | -0.8285 | +0.0880 | [+0.0530, +0.1170] | 75/96 | 11/12 |
| Overhead crane | -0.8304 | -0.7915 | -0.0389 | [-0.0920, +0.0139] | 47/96 | 6/12 |
| Connected tanks | +0.6714 | +0.6672 | +0.0042 | [-0.0103, +0.0202] | 54/96 | 5/12 |
| Reaction wheel | -0.5984 | -0.5556 | -0.0428 | [-0.1021, +0.0220] | 41/96 | 4/12 |
| Center | +0.8416 | +0.7352 | +0.1064 | [+0.0868, +0.1279] | 324/384 | 12/12 |
| Ring | +0.5565 | +0.4109 | +0.1456 | [+0.1224, +0.1702] | 310/384 | 12/12 |
| After reversal | +0.3315 | +0.1860 | +0.1455 | [+0.1276, +0.1640] | 310/384 | 12/12 |
| Ring feedback benefit | +0.9180 | +0.6548 | +0.2632 | [+0.2348, +0.2941] | 336/384 | 12/12 |
| Moving goal | +0.4114 | +0.3570 | +0.0544 | [+0.0303, +0.0808] | 59/96 | 10/12 |
| Moving feedback benefit | +0.1461 | +0.1272 | +0.0189 | [-0.0152, +0.0536] | 53/96 | 7/12 |
| Motor reversal, first 2 s | +0.2768 | +0.2546 | +0.0223 | [-0.0134, +0.0562] | 161/288 | 9/12 |
| Motor reversal, last 10 s | +0.4830 | +0.4647 | +0.0183 | [-0.0005, +0.0366] | 165/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4796 | +0.4316 | +0.0480 | [+0.0215, +0.0741] | 180/288 | 11/12 |
| Unchanged motors, same 10 s | +0.5325 | +0.5051 | +0.0275 | [+0.0096, +0.0458] | 184/288 | 9/12 |
| Effect of motor reversal, first 2 s | -0.2028 | -0.1771 | -0.0257 | [-0.0505, -0.0020] | 144/288 | 3/12 |
| Effect of motor reversal, last 10 s | -0.0495 | -0.0403 | -0.0092 | [-0.0260, +0.0059] | 133/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4066 | -0.0956 | +0.5022 | [+0.4412, +0.5621] | 94/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.0482 | +0.0291 | [-0.0097, +0.0664] | 66/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8518 | -0.8534 | +0.0017 | [-0.0041, +0.0068] | 52/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.1947 | -0.1584 | -0.0363 | [-0.0792, +0.0026] | 43/96 | 4/12 |
| Tracker, 40 ms delay | +0.5889 | +0.4914 | +0.0975 | [+0.0817, +0.1181] | 91/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5203 | -0.5251 | +0.0048 | [-0.0064, +0.0154] | 48/96 | 7/12 |
| Rover, 40 ms delay | +0.3898 | +0.4158 | -0.0260 | [-0.0580, +0.0083] | 50/96 | 4/12 |
| Tilting tray, 40 ms delay | -0.8385 | -0.8872 | +0.0487 | [+0.0215, +0.0790] | 69/96 | 10/12 |
| Overhead crane, 40 ms delay | -0.8131 | -0.6879 | -0.1252 | [-0.1889, -0.0568] | 39/96 | 3/12 |
| Connected tanks, 40 ms delay | +0.6567 | +0.6314 | +0.0253 | [+0.0181, +0.0325] | 67/96 | 12/12 |
| Reaction wheel, 40 ms delay | -0.5923 | -0.5842 | -0.0082 | [-0.0357, +0.0198] | 40/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0149 | -0.0967 | +0.0819 | [+0.0703, +0.0946] | 444/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2390 | -0.7114 | +0.4724 | [+0.4150, +0.5314] | 91/96 | 12/12 |
| Reaching arm, 60 ms delay | -0.0291 | -0.0337 | +0.0046 | [-0.0352, +0.0463] | 54/96 | 6/12 |
| Planar drone, 60 ms delay | -0.8513 | -0.8539 | +0.0026 | [-0.0012, +0.0070] | 49/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2506 | -0.2100 | -0.0406 | [-0.0598, -0.0236] | 33/96 | 2/12 |
| Tracker, 60 ms delay | +0.5415 | +0.4268 | +0.1147 | [+0.0877, +0.1361] | 87/96 | 11/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5270 | +0.0024 | [-0.0119, +0.0167] | 44/96 | 6/12 |
| Rover, 60 ms delay | +0.4423 | +0.3644 | +0.0779 | [+0.0392, +0.1181] | 56/96 | 10/12 |
| Tilting tray, 60 ms delay | -0.8969 | -0.9289 | +0.0319 | [+0.0136, +0.0500] | 74/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.7269 | -0.5703 | -0.1566 | [-0.2155, -0.0963] | 30/96 | 2/12 |
| Connected tanks, 60 ms delay | +0.6396 | +0.5989 | +0.0407 | [+0.0272, +0.0551] | 69/96 | 12/12 |
| Reaction wheel, 60 ms delay | -0.6494 | -0.6186 | -0.0308 | [-0.0626, -0.0023] | 40/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.1301 | -0.2207 | +0.0906 | [+0.0781, +0.1035] | 414/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.0118 | -0.4290 | +0.4408 | [+0.3899, +0.4886] | 89/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0397 | -0.0241 | +0.0638 | [+0.0174, +0.1175] | 66/96 | 9/12 |
| Planar drone, 60 ms begins halfway | -0.8368 | -0.8336 | -0.0032 | [-0.0121, +0.0051] | 44/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3224 | -0.2822 | -0.0402 | [-0.0790, -0.0052] | 34/96 | 5/12 |
| Tracker, 60 ms begins halfway | +0.5615 | +0.4613 | +0.1003 | [+0.0817, +0.1195] | 80/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5768 | -0.5818 | +0.0050 | [-0.0100, +0.0198] | 52/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7901 | +0.7480 | +0.0420 | [+0.0187, +0.0651] | 67/96 | 9/12 |
| Tilting tray, 60 ms begins halfway | -0.8333 | -0.9186 | +0.0853 | [+0.0591, +0.1082] | 73/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7519 | -0.5929 | -0.1590 | [-0.2210, -0.0924] | 30/96 | 2/12 |
| Connected tanks, 60 ms begins halfway | +0.5212 | +0.5090 | +0.0122 | [-0.0178, +0.0451] | 50/96 | 6/12 |
| Reaction wheel, 60 ms begins halfway | -0.9502 | -0.8943 | -0.0560 | [-0.0882, -0.0211] | 33/96 | 2/12 |
| New 60 ms delay, final 10 s | -0.0475 | -0.1345 | +0.0869 | [+0.0760, +0.0973] | 432/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0291 | -0.0255 | +0.0547 | [+0.0444, +0.0659] | 446/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1467 | -0.2134 | +0.0666 | [+0.0501, +0.0828] | 419/672 | 12/12 |
| Tanks after target swap | +0.5586 | +0.5673 | -0.0087 | [-0.0285, +0.0135] | 41/96 | 5/12 |

## All pairs, small attention against adaptive 8/16 (cpu)

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0731 | +0.0572 | +0.0160 | [+0.0043, +0.0284] | 368/672 | 8/12 |
| Telescoping arm | +0.6317 | +0.5565 | +0.0751 | [+0.0394, +0.1136] | 74/96 | 10/12 |
| Reaching arm | +0.1547 | +0.1187 | +0.0360 | [+0.0018, +0.0746] | 52/96 | 8/12 |
| Planar drone | -0.8560 | -0.8490 | -0.0070 | [-0.0127, -0.0016] | 45/96 | 4/12 |
| Cart and pole | -0.0701 | -0.0534 | -0.0167 | [-0.0674, +0.0347] | 47/96 | 7/12 |
| Tracker | +0.6619 | +0.6437 | +0.0181 | [+0.0074, +0.0300] | 60/96 | 9/12 |
| Quadcopter | -0.5224 | -0.5144 | -0.0079 | [-0.0183, +0.0017] | 43/96 | 4/12 |
| Rover | +0.5123 | +0.4982 | +0.0141 | [-0.0290, +0.0613] | 47/96 | 6/12 |
| Tilting tray | -0.7405 | -0.8304 | +0.0899 | [+0.0665, +0.1126] | 75/96 | 12/12 |
| Overhead crane | -0.8304 | -0.7904 | -0.0400 | [-0.0920, +0.0115] | 47/96 | 5/12 |
| Connected tanks | +0.6714 | +0.6750 | -0.0036 | [-0.0156, +0.0085] | 47/96 | 5/12 |
| Reaction wheel | -0.5984 | -0.5670 | -0.0313 | [-0.0831, +0.0247] | 40/96 | 4/12 |
| Center | +0.8416 | +0.7863 | +0.0553 | [+0.0453, +0.0657] | 295/384 | 12/12 |
| Ring | +0.5565 | +0.5168 | +0.0397 | [+0.0115, +0.0739] | 243/384 | 10/12 |
| After reversal | +0.3315 | +0.2742 | +0.0574 | [+0.0391, +0.0762] | 250/384 | 12/12 |
| Ring feedback benefit | +0.9180 | +0.8179 | +0.1001 | [+0.0702, +0.1340] | 268/384 | 12/12 |
| Moving goal | +0.4114 | +0.3306 | +0.0808 | [+0.0467, +0.1152] | 62/96 | 10/12 |
| Moving feedback benefit | +0.1461 | +0.0837 | +0.0624 | [+0.0257, +0.0960] | 63/96 | 10/12 |
| Motor reversal, first 2 s | +0.2768 | +0.2538 | +0.0230 | [-0.0137, +0.0680] | 161/288 | 7/12 |
| Motor reversal, last 10 s | +0.4830 | +0.4681 | +0.0149 | [-0.0068, +0.0386] | 155/288 | 7/12 |
| Unchanged motors, same 2 s | +0.4796 | +0.4504 | +0.0292 | [+0.0038, +0.0593] | 147/288 | 8/12 |
| Unchanged motors, same 10 s | +0.5325 | +0.5139 | +0.0186 | [-0.0025, +0.0400] | 155/288 | 8/12 |
| Effect of motor reversal, first 2 s | -0.2028 | -0.1966 | -0.0062 | [-0.0370, +0.0256] | 150/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0495 | -0.0459 | -0.0037 | [-0.0202, +0.0126] | 140/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.4066 | -0.1017 | +0.5083 | [+0.4395, +0.5743] | 94/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.0606 | +0.0167 | [-0.0185, +0.0504] | 58/96 | 8/12 |
| Planar drone, 40 ms delay | -0.8518 | -0.8518 | -0.0000 | [-0.0043, +0.0044] | 45/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1947 | -0.1786 | -0.0161 | [-0.0582, +0.0218] | 49/96 | 6/12 |
| Tracker, 40 ms delay | +0.5889 | +0.5081 | +0.0808 | [+0.0693, +0.0925] | 91/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5203 | -0.5350 | +0.0147 | [+0.0028, +0.0269] | 59/96 | 8/12 |
| Rover, 40 ms delay | +0.3898 | +0.4312 | -0.0414 | [-0.0858, +0.0044] | 47/96 | 3/12 |
| Tilting tray, 40 ms delay | -0.8385 | -0.8847 | +0.0462 | [+0.0160, +0.0772] | 71/96 | 10/12 |
| Overhead crane, 40 ms delay | -0.8131 | -0.6766 | -0.1365 | [-0.2033, -0.0660] | 35/96 | 1/12 |
| Connected tanks, 40 ms delay | +0.6567 | +0.6355 | +0.0212 | [+0.0121, +0.0319] | 64/96 | 11/12 |
| Reaction wheel, 40 ms delay | -0.5923 | -0.6067 | +0.0144 | [-0.0134, +0.0416] | 56/96 | 7/12 |
| Seven bodies with 40 ms delay | -0.0149 | -0.0953 | +0.0804 | [+0.0623, +0.0978] | 443/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2390 | -0.6625 | +0.4235 | [+0.3578, +0.4900] | 89/96 | 12/12 |
| Reaching arm, 60 ms delay | -0.0291 | +0.0059 | -0.0350 | [-0.0807, +0.0125] | 45/96 | 4/12 |
| Planar drone, 60 ms delay | -0.8513 | -0.8518 | +0.0005 | [-0.0052, +0.0067] | 48/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2506 | -0.2238 | -0.0268 | [-0.0502, -0.0069] | 38/96 | 4/12 |
| Tracker, 60 ms delay | +0.5415 | +0.4391 | +0.1024 | [+0.0804, +0.1224] | 80/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5435 | +0.0188 | [+0.0046, +0.0322] | 60/96 | 11/12 |
| Rover, 60 ms delay | +0.4423 | +0.3722 | +0.0701 | [+0.0213, +0.1300] | 55/96 | 9/12 |
| Tilting tray, 60 ms delay | -0.8969 | -0.9355 | +0.0385 | [+0.0229, +0.0545] | 71/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.7269 | -0.5803 | -0.1466 | [-0.2073, -0.0904] | 28/96 | 1/12 |
| Connected tanks, 60 ms delay | +0.6396 | +0.5991 | +0.0405 | [+0.0243, +0.0549] | 65/96 | 10/12 |
| Reaction wheel, 60 ms delay | -0.6494 | -0.6424 | -0.0070 | [-0.0351, +0.0187] | 46/96 | 7/12 |
| Seven bodies with 60 ms delay | -0.1301 | -0.2092 | +0.0791 | [+0.0635, +0.0951] | 415/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.0118 | -0.4377 | +0.4495 | [+0.3978, +0.4995] | 87/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0397 | -0.0131 | +0.0528 | [+0.0217, +0.0855] | 60/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8368 | -0.8348 | -0.0020 | [-0.0079, +0.0036] | 49/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3224 | -0.3147 | -0.0077 | [-0.0428, +0.0260] | 48/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5615 | +0.4481 | +0.1135 | [+0.0947, +0.1338] | 79/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5768 | -0.5680 | -0.0087 | [-0.0244, +0.0059] | 40/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7901 | +0.7630 | +0.0271 | [+0.0029, +0.0564] | 58/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.8333 | -0.9186 | +0.0853 | [+0.0673, +0.1030] | 72/96 | 12/12 |
| Overhead crane, 60 ms begins halfway | -0.7519 | -0.6104 | -0.1415 | [-0.1958, -0.0890] | 33/96 | 1/12 |
| Connected tanks, 60 ms begins halfway | +0.5212 | +0.5102 | +0.0110 | [-0.0171, +0.0419] | 52/96 | 6/12 |
| Reaction wheel, 60 ms begins halfway | -0.9502 | -0.9190 | -0.0312 | [-0.0489, -0.0137] | 39/96 | 3/12 |
| New 60 ms delay, final 10 s | -0.0475 | -0.1367 | +0.0892 | [+0.0782, +0.1004] | 421/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0291 | -0.0191 | +0.0482 | [+0.0363, +0.0614] | 419/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1467 | -0.2260 | +0.0792 | [+0.0580, +0.1015] | 415/672 | 12/12 |
| Tanks after target swap | +0.5586 | +0.5718 | -0.0132 | [-0.0283, +0.0025] | 42/96 | 3/12 |

## All pairs, small attention against no drive

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0731 | -0.5574 | +0.6305 | [+0.6120, +0.6491] | 447/672 | 12/12 |
| Telescoping arm | +0.6317 | -0.6512 | +1.2828 | [+1.1834, +1.3813] | 96/96 | 12/12 |
| Reaching arm | +0.1547 | -0.7722 | +0.9269 | [+0.8786, +0.9734] | 96/96 | 12/12 |
| Planar drone | -0.8560 | -0.8133 | -0.0427 | [-0.0519, -0.0344] | 16/96 | 0/12 |
| Cart and pole | -0.0701 | -0.0982 | +0.0280 | [-0.0071, +0.0663] | 47/96 | 6/12 |
| Tracker | +0.6619 | -0.3974 | +1.0593 | [+1.0296, +1.0858] | 96/96 | 12/12 |
| Quadcopter | -0.5224 | -0.2741 | -0.2483 | [-0.2662, -0.2318] | 0/96 | 0/12 |
| Rover | +0.5123 | -0.8955 | +1.4078 | [+1.3713, +1.4465] | 96/96 | 12/12 |
| Tilting tray | -0.7405 | -0.7706 | +0.0301 | [+0.0059, +0.0536] | 57/96 | 9/12 |
| Overhead crane | -0.8304 | -0.7909 | -0.0395 | [-0.0726, -0.0064] | 33/96 | 3/12 |
| Connected tanks | +0.6714 | -0.1905 | +0.8619 | [+0.8424, +0.8811] | 96/96 | 12/12 |
| Reaction wheel | -0.5984 | -0.6166 | +0.0183 | [-0.0161, +0.0554] | 47/96 | 7/12 |
| Tanks after target swap | +0.5586 | -0.1989 | +0.7575 | [+0.7390, +0.7753] | 96/96 | 12/12 |

[Decision costs](fresh-decisions.md) · [Full results](data/fresh.json) · [Reproduction](reproduce.md)

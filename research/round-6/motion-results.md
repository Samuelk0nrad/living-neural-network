# Measuring movement caused by a command

Use the small16 objective from [selection](motion-choice.md).
Both trained controllers act every 80 ms with the same training data,
calibration, proposal distribution and number of updates. Each change
subtracts the comparison from the model with the extra motion loss.
[Protocol](motion-protocol.md) · [Raw trials](./data/motion-check.json)

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — true
- Consistent losses among decision checks — Reaching arm, Motor reversal, last 10 s
- Increased ordinary failures — Planar drone, Cart and pole, Quadcopter
- Adopt the new objective — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Motion difference | +0.0393 | -0.7423 | -0.8150 | +0.6592 | -0.5436 | 1205 | 964 | 965 |
| Ordinary | Previous 80 ms | +0.0501 | -0.8146 | -0.8021 | +0.6762 | -0.5724 | 1183 | 950 | 961 |
| Ordinary | Zero commands | -0.5689 | -0.7601 | -0.7900 | -0.1748 | -0.6176 | 864 | 1026 | 672 |
| 40 ms delay | Motion difference | -0.0337 | -0.7737 | -0.8763 | +0.6392 | -0.5608 | 1210 | 1106 | 996 |
| 40 ms delay | Previous 80 ms | -0.0922 | -0.8779 | -0.6946 | +0.6419 | -0.5753 | 1168 | 1082 | 982 |
| 60 ms delay | Motion difference | -0.1406 | -0.8641 | -0.8613 | +0.6152 | -0.5995 | 1192 | 1146 | 1002 |
| 60 ms delay | Previous 80 ms | -0.2107 | -0.9235 | -0.5580 | +0.6081 | -0.6065 | 1188 | 1136 | 991 |
| 60 ms begins halfway | Motion difference | -0.0499 | -0.7905 | -0.8790 | +0.5290 | -0.8799 | 1194 | 979 | 970 |
| 60 ms begins halfway | Previous 80 ms | -0.1374 | -0.9115 | -0.5990 | +0.5129 | -0.9018 | 1182 | 1004 | 960 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Motion difference against previous 80 ms

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0393 | +0.0501 | -0.0108 | [-0.0235, +0.0012] | 302/672 | 6/12 |
| Telescoping arm | +0.5565 | +0.5188 | +0.0377 | [+0.0149, +0.0609] | 56/96 | 9/12 |
| Reaching arm | +0.0632 | +0.1069 | -0.0437 | [-0.0757, -0.0164] | 33/96 | 2/12 |
| Planar drone | -0.8760 | -0.8723 | -0.0037 | [-0.0084, +0.0007] | 40/96 | 3/12 |
| Cart and pole | -0.0399 | -0.0271 | -0.0128 | [-0.0692, +0.0437] | 42/96 | 6/12 |
| Tracker | +0.6406 | +0.6498 | -0.0091 | [-0.0231, +0.0044] | 41/96 | 5/12 |
| Quadcopter | -0.5008 | -0.4956 | -0.0052 | [-0.0189, +0.0099] | 48/96 | 5/12 |
| Rover | +0.4318 | +0.4707 | -0.0389 | [-0.0813, +0.0034] | 42/96 | 3/12 |
| Tilting tray | -0.7423 | -0.8146 | +0.0724 | [+0.0520, +0.0930] | 71/96 | 12/12 |
| Overhead crane | -0.8150 | -0.8021 | -0.0128 | [-0.0847, +0.0461] | 46/96 | 6/12 |
| Connected tanks | +0.6592 | +0.6762 | -0.0170 | [-0.0260, -0.0081] | 35/96 | 3/12 |
| Reaction wheel | -0.5436 | -0.5724 | +0.0288 | [-0.0193, +0.0804] | 55/96 | 7/12 |
| Center | +0.8008 | +0.7954 | +0.0053 | [-0.0013, +0.0121] | 168/384 | 7/12 |
| Ring | +0.4288 | +0.4213 | +0.0075 | [-0.0031, +0.0170] | 201/384 | 9/12 |
| After reversal | +0.2492 | +0.2463 | +0.0029 | [-0.0178, +0.0236] | 193/384 | 7/12 |
| Ring feedback benefit | +0.7438 | +0.7304 | +0.0134 | [-0.0039, +0.0290] | 208/384 | 9/12 |
| Moving goal | +0.4052 | +0.4097 | -0.0045 | [-0.0313, +0.0257] | 47/96 | 4/12 |
| Moving feedback benefit | +0.1518 | +0.1544 | -0.0026 | [-0.0300, +0.0279] | 49/96 | 4/12 |
| Motor reversal, first 2 s | +0.1836 | +0.2160 | -0.0324 | [-0.0870, +0.0194] | 132/288 | 4/12 |
| Motor reversal, last 10 s | +0.4191 | +0.4556 | -0.0365 | [-0.0557, -0.0172] | 127/288 | 2/12 |
| Unchanged motors, same 2 s | +0.4011 | +0.4180 | -0.0169 | [-0.0624, +0.0295] | 130/288 | 5/12 |
| Unchanged motors, same 10 s | +0.4755 | +0.5009 | -0.0254 | [-0.0483, -0.0048] | 110/288 | 3/12 |
| Effect of motor reversal, first 2 s | -0.2174 | -0.2019 | -0.0155 | [-0.0473, +0.0203] | 140/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0564 | -0.0453 | -0.0110 | [-0.0276, +0.0049] | 142/288 | 4/12 |
| Telescoping arm, 40 ms delay | +0.3059 | -0.1346 | +0.4405 | [+0.3643, +0.5244] | 89/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0523 | +0.0650 | -0.0127 | [-0.0405, +0.0115] | 44/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8759 | -0.8707 | -0.0052 | [-0.0099, -0.0010] | 39/96 | 2/12 |
| Cart and pole, 40 ms delay | -0.1783 | -0.1600 | -0.0183 | [-0.0596, +0.0217] | 43/96 | 5/12 |
| Tracker, 40 ms delay | +0.5698 | +0.5147 | +0.0551 | [+0.0419, +0.0670] | 81/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5175 | -0.5135 | -0.0040 | [-0.0201, +0.0108] | 41/96 | 6/12 |
| Rover, 40 ms delay | +0.4080 | +0.4537 | -0.0457 | [-0.1173, +0.0100] | 47/96 | 4/12 |
| Tilting tray, 40 ms delay | -0.7737 | -0.8779 | +0.1042 | [+0.0590, +0.1484] | 75/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.8763 | -0.6946 | -0.1817 | [-0.2442, -0.1189] | 32/96 | 1/12 |
| Connected tanks, 40 ms delay | +0.6392 | +0.6419 | -0.0027 | [-0.0099, +0.0049] | 49/96 | 4/12 |
| Reaction wheel, 40 ms delay | -0.5608 | -0.5753 | +0.0145 | [-0.0191, +0.0461] | 45/96 | 6/12 |
| Seven bodies with 40 ms delay | -0.0337 | -0.0922 | +0.0585 | [+0.0421, +0.0772] | 384/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2028 | -0.6344 | +0.4316 | [+0.3530, +0.5115] | 92/96 | 12/12 |
| Reaching arm, 60 ms delay | -0.0395 | -0.0350 | -0.0045 | [-0.0391, +0.0260] | 50/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8703 | -0.8720 | +0.0017 | [-0.0020, +0.0054] | 53/96 | 9/12 |
| Cart and pole, 60 ms delay | -0.2254 | -0.2150 | -0.0104 | [-0.0293, +0.0079] | 39/96 | 5/12 |
| Tracker, 60 ms delay | +0.5017 | +0.4194 | +0.0823 | [+0.0614, +0.1026] | 84/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5272 | -0.5203 | -0.0069 | [-0.0190, +0.0058] | 41/96 | 4/12 |
| Rover, 60 ms delay | +0.3789 | +0.3824 | -0.0034 | [-0.0475, +0.0420] | 50/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8641 | -0.9235 | +0.0594 | [+0.0279, +0.0939] | 68/96 | 11/12 |
| Overhead crane, 60 ms delay | -0.8613 | -0.5580 | -0.3033 | [-0.3555, -0.2504] | 15/96 | 0/12 |
| Connected tanks, 60 ms delay | +0.6152 | +0.6081 | +0.0072 | [-0.0128, +0.0244] | 59/96 | 7/12 |
| Reaction wheel, 60 ms delay | -0.5995 | -0.6065 | +0.0070 | [-0.0246, +0.0417] | 50/96 | 7/12 |
| Seven bodies with 60 ms delay | -0.1406 | -0.2107 | +0.0701 | [+0.0527, +0.0870] | 409/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | +0.1471 | -0.4081 | +0.5552 | [+0.5137, +0.6010] | 94/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | -0.0385 | -0.0246 | -0.0138 | [-0.0651, +0.0406] | 47/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8652 | -0.8621 | -0.0031 | [-0.0124, +0.0061] | 44/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.2735 | -0.2823 | +0.0088 | [-0.0134, +0.0313] | 50/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5103 | +0.4335 | +0.0768 | [+0.0466, +0.1026] | 59/96 | 11/12 |
| Quadcopter, 60 ms begins halfway | -0.5547 | -0.5507 | -0.0040 | [-0.0224, +0.0130] | 45/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7253 | +0.7328 | -0.0075 | [-0.0412, +0.0266] | 59/96 | 6/12 |
| Tilting tray, 60 ms begins halfway | -0.7905 | -0.9115 | +0.1210 | [+0.0865, +0.1563] | 73/96 | 12/12 |
| Overhead crane, 60 ms begins halfway | -0.8790 | -0.5990 | -0.2800 | [-0.3274, -0.2277] | 18/96 | 0/12 |
| Connected tanks, 60 ms begins halfway | +0.5290 | +0.5129 | +0.0160 | [-0.0048, +0.0392] | 50/96 | 7/12 |
| Reaction wheel, 60 ms begins halfway | -0.8799 | -0.9018 | +0.0219 | [-0.0025, +0.0464] | 59/96 | 7/12 |
| New 60 ms delay, final 10 s | -0.0499 | -0.1374 | +0.0875 | [+0.0742, +0.1015] | 398/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0028 | -0.0210 | +0.0239 | [+0.0132, +0.0348] | 350/672 | 10/12 |
| Effect of new delay, final 10 s | -0.1166 | -0.2209 | +0.1043 | [+0.0904, +0.1183] | 430/672 | 12/12 |
| Tanks after target swap | +0.5557 | +0.5748 | -0.0191 | [-0.0334, -0.0062] | 40/96 | 4/12 |

## Motion difference against zero commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0393 | -0.5689 | +0.6082 | [+0.5895, +0.6282] | 449/672 | 12/12 |
| Telescoping arm | +0.5565 | -0.7121 | +1.2686 | [+1.2034, +1.3279] | 94/96 | 12/12 |
| Reaching arm | +0.0632 | -0.7804 | +0.8437 | [+0.7895, +0.8961] | 96/96 | 12/12 |
| Planar drone | -0.8760 | -0.8419 | -0.0342 | [-0.0407, -0.0277] | 15/96 | 0/12 |
| Cart and pole | -0.0399 | -0.0918 | +0.0518 | [+0.0082, +0.0984] | 52/96 | 8/12 |
| Tracker | +0.6406 | -0.4147 | +1.0554 | [+1.0121, +1.1029] | 96/96 | 12/12 |
| Quadcopter | -0.5008 | -0.2659 | -0.2349 | [-0.2495, -0.2189] | 0/96 | 0/12 |
| Rover | +0.4318 | -0.8754 | +1.3072 | [+1.2481, +1.3597] | 96/96 | 12/12 |
| Tilting tray | -0.7423 | -0.7601 | +0.0178 | [-0.0113, +0.0478] | 50/96 | 7/12 |
| Overhead crane | -0.8150 | -0.7900 | -0.0249 | [-0.0653, +0.0177] | 32/96 | 4/12 |
| Connected tanks | +0.6592 | -0.1748 | +0.8340 | [+0.8181, +0.8485] | 96/96 | 12/12 |
| Reaction wheel | -0.5436 | -0.6176 | +0.0740 | [+0.0415, +0.1062] | 66/96 | 10/12 |
| Tanks after target swap | +0.5557 | -0.1818 | +0.7375 | [+0.7223, +0.7543] | 96/96 | 12/12 |

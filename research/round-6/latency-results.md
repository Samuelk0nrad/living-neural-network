# Motor delay measurements

These tables use [every visit](./data/latency-check.json) in the
[locked experiment](latency-protocol.md). Each change subtracts
the named comparison from variable-delay training. Intervals use
20,000 resamples of 12 whole training runs. Ties are not wins.

## Decision

- Consistent ordinary gain over original — true
- Consistent gain at 40 ms over original — true
- Equal-condition gain over fixed 20 ms consistent — false
- Consistent losses — none
- Increased ordinary failures — Planar drone
- Adopt variable delay — false

## Scores and failures

The seven-body mean excludes both tray and crane. A visit lasts
20 seconds. In the last condition the delay begins after ten seconds
and scores cover the final ten seconds. Failure counts always include
all 20 seconds of all 96 visits to a body. Zero motor commands have
the same effect with any static delay and are measured once.

| Condition | Controller | Seven | Tray | Crane | Planar crashes | Cart falls | Quad crashes |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary | Variable delay | +0.0474 | -0.8417 | -0.8012 | 1206 | 962 | 974 |
| Ordinary | Original 100 ms | -0.0059 | -0.8621 | -0.6951 | 1203 | 1113 | 979 |
| Ordinary | Clean 80 ms | +0.0104 | -0.8464 | -0.7237 | 1217 | 1034 | 1001 |
| Ordinary | Fixed 20 ms training delay | +0.0399 | -0.8453 | -0.8122 | 1220 | 957 | 960 |
| Ordinary | Fixed 40 ms, 100 ms steps | -0.0738 | -0.7880 | -0.8359 | 1222 | 1126 | 985 |
| Ordinary | Zero commands | -0.5817 | -0.7871 | -0.7681 | 864 | 1028 | 672 |
| 40 ms delay | Variable delay | -0.1178 | -0.9080 | -0.6593 | 1181 | 1081 | 1002 |
| 40 ms delay | Original 100 ms | -0.2290 | -0.9259 | -0.5786 | 1200 | 1191 | 1004 |
| 40 ms delay | Clean 80 ms | -0.2647 | -0.9029 | -0.5241 | 1199 | 1237 | 1009 |
| 40 ms delay | Fixed 20 ms training delay | -0.1074 | -0.8905 | -0.6854 | 1192 | 1048 | 996 |
| 40 ms delay | Fixed 40 ms, 100 ms steps | -0.0648 | -0.8474 | -0.8024 | 1224 | 1116 | 983 |
| 60 ms delay | Variable delay | -0.2410 | -0.9306 | -0.5488 | 1200 | 1162 | 1003 |
| 60 ms delay | Original 100 ms | -0.3191 | -0.9066 | -0.5184 | 1196 | 1193 | 1006 |
| 60 ms delay | Clean 80 ms | -0.4306 | -0.9118 | -0.5001 | 1210 | 1250 | 1008 |
| 60 ms delay | Fixed 20 ms training delay | -0.2191 | -0.9377 | -0.6158 | 1220 | 1132 | 994 |
| 60 ms begins halfway | Variable delay | -0.1631 | -0.9200 | -0.5985 | 1196 | 976 | 986 |
| 60 ms begins halfway | Original 100 ms | -0.2210 | -0.9204 | -0.5812 | 1204 | 1072 | 990 |
| 60 ms begins halfway | Clean 80 ms | -0.3246 | -0.9121 | -0.4801 | 1226 | 1036 | 1010 |
| 60 ms begins halfway | Fixed 20 ms training delay | -0.1507 | -0.9284 | -0.6609 | 1216 | 976 | 973 |

The equal average gives half the weight to ordinary and half
to 40 ms. We average those two outcomes per matched start.
The effect of the new delay subtracts each controller's ordinary
late score from its own score after the unexpected change.
Motor reversal and new goal checks use ordinary motor timing.

## Variable against original 100 ms

| Measure | Variable | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0474 | -0.0059 | +0.0533 | [+0.0320, +0.0747] | 445/672 | 11/12 |
| Telescoping arm | +0.5020 | +0.3903 | +0.1118 | [+0.0486, +0.1786] | 70/96 | 9/12 |
| Reaching arm | +0.0682 | +0.0284 | +0.0398 | [+0.0062, +0.0700] | 74/96 | 9/12 |
| Planar drone | -0.8712 | -0.8710 | -0.0001 | [-0.0041, +0.0039] | 54/96 | 4/12 |
| Cart and pole | -0.0282 | -0.1807 | +0.1525 | [+0.1062, +0.2062] | 76/96 | 12/12 |
| Tracker | +0.6595 | +0.6224 | +0.0371 | [+0.0049, +0.0645] | 63/96 | 10/12 |
| Quadcopter | -0.5173 | -0.5169 | -0.0004 | [-0.0202, +0.0216] | 49/96 | 6/12 |
| Rover | +0.5185 | +0.4862 | +0.0323 | [-0.0047, +0.0672] | 59/96 | 9/12 |
| Tilting tray | -0.8417 | -0.8621 | +0.0204 | [-0.0035, +0.0469] | 59/96 | 8/12 |
| Overhead crane | -0.8012 | -0.6951 | -0.1061 | [-0.1768, -0.0393] | 48/96 | 3/12 |
| Center | +0.8099 | +0.7516 | +0.0583 | [+0.0415, +0.0811] | 314/384 | 12/12 |
| Ring | +0.4134 | +0.3796 | +0.0338 | [+0.0150, +0.0545] | 225/384 | 11/12 |
| After reversal | +0.2320 | +0.1931 | +0.0389 | [+0.0145, +0.0659] | 233/384 | 9/12 |
| Ring feedback benefit | +0.7234 | +0.6108 | +0.1126 | [+0.0818, +0.1459] | 277/384 | 12/12 |
| Moving goal | +0.3753 | +0.3446 | +0.0308 | [+0.0022, +0.0627] | 54/96 | 8/12 |
| Moving feedback benefit | +0.1175 | +0.1031 | +0.0144 | [-0.0173, +0.0468] | 46/96 | 8/12 |
| Motor reversal, first 2 s | +0.2325 | +0.1320 | +0.1005 | [+0.0547, +0.1463] | 168/288 | 9/12 |
| Motor reversal, last 10 s | +0.4553 | +0.4099 | +0.0454 | [+0.0153, +0.0757] | 190/288 | 9/12 |
| Unchanged motors, same 2 s | +0.4424 | +0.3855 | +0.0568 | [+0.0121, +0.1047] | 180/288 | 9/12 |
| Unchanged motors, same 10 s | +0.5053 | +0.4653 | +0.0399 | [+0.0079, +0.0710] | 193/288 | 9/12 |
| Effect of motor reversal, first 2 s | -0.2099 | -0.2535 | +0.0437 | [+0.0014, +0.0956] | 162/288 | 8/12 |
| Effect of motor reversal, last 10 s | -0.0500 | -0.0554 | +0.0055 | [-0.0204, +0.0332] | 155/288 | 6/12 |
| Telescoping arm, 40 ms delay | -0.2376 | -0.4188 | +0.1812 | [+0.1287, +0.2331] | 69/96 | 12/12 |
| Reaching arm, 40 ms delay | -0.0068 | -0.0585 | +0.0517 | [+0.0150, +0.0863] | 72/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8645 | -0.8676 | +0.0031 | [-0.0030, +0.0094] | 53/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1579 | -0.2733 | +0.1153 | [+0.0804, +0.1538] | 69/96 | 12/12 |
| Tracker, 40 ms delay | +0.5251 | +0.2165 | +0.3086 | [+0.2627, +0.3546] | 96/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5201 | -0.5255 | +0.0054 | [-0.0114, +0.0230] | 52/96 | 6/12 |
| Rover, 40 ms delay | +0.4370 | +0.3245 | +0.1125 | [+0.0566, +0.1778] | 62/96 | 11/12 |
| Tilting tray, 40 ms delay | -0.9080 | -0.9259 | +0.0179 | [+0.0022, +0.0336] | 66/96 | 8/12 |
| Overhead crane, 40 ms delay | -0.6593 | -0.5786 | -0.0808 | [-0.1177, -0.0432] | 38/96 | 2/12 |
| Seven bodies with 40 ms delay | -0.1178 | -0.2290 | +0.1111 | [+0.0936, +0.1292] | 473/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.7213 | -0.6827 | -0.0385 | [-0.0799, -0.0026] | 41/96 | 3/12 |
| Reaching arm, 60 ms delay | -0.0890 | -0.2182 | +0.1292 | [+0.0973, +0.1636] | 79/96 | 12/12 |
| Planar drone, 60 ms delay | -0.8730 | -0.8703 | -0.0027 | [-0.0050, -0.0004] | 51/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2355 | -0.2688 | +0.0334 | [+0.0169, +0.0525] | 60/96 | 11/12 |
| Tracker, 60 ms delay | +0.4251 | +0.1846 | +0.2406 | [+0.2002, +0.2867] | 93/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5240 | -0.5296 | +0.0056 | [-0.0079, +0.0196] | 51/96 | 7/12 |
| Rover, 60 ms delay | +0.3303 | +0.1516 | +0.1787 | [+0.1079, +0.2532] | 63/96 | 10/12 |
| Tilting tray, 60 ms delay | -0.9306 | -0.9066 | -0.0240 | [-0.0501, +0.0041] | 37/96 | 3/12 |
| Overhead crane, 60 ms delay | -0.5488 | -0.5184 | -0.0304 | [-0.0873, +0.0320] | 40/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.2410 | -0.3191 | +0.0780 | [+0.0657, +0.0896] | 438/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | -0.5178 | -0.4649 | -0.0529 | [-0.1041, -0.0016] | 40/96 | 5/12 |
| Reaching arm, 60 ms begins halfway | -0.0786 | -0.2056 | +0.1270 | [+0.0592, +0.1884] | 68/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8725 | -0.8688 | -0.0037 | [-0.0115, +0.0038] | 44/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.2843 | -0.2755 | -0.0088 | [-0.0354, +0.0216] | 40/96 | 4/12 |
| Tracker, 60 ms begins halfway | +0.4230 | +0.2381 | +0.1848 | [+0.1400, +0.2260] | 81/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5619 | -0.5581 | -0.0038 | [-0.0208, +0.0164] | 42/96 | 4/12 |
| Rover, 60 ms begins halfway | +0.7500 | +0.5880 | +0.1621 | [+0.1322, +0.1893] | 85/96 | 12/12 |
| Tilting tray, 60 ms begins halfway | -0.9200 | -0.9204 | +0.0004 | [-0.0162, +0.0195] | 44/96 | 5/12 |
| Overhead crane, 60 ms begins halfway | -0.5985 | -0.5812 | -0.0173 | [-0.0731, +0.0343] | 53/96 | 7/12 |
| New 60 ms delay, final 10 s | -0.1631 | -0.2210 | +0.0578 | [+0.0417, +0.0757] | 400/672 | 12/12 |
| Equal average, ordinary and 40 ms | -0.0352 | -0.1174 | +0.0822 | [+0.0650, +0.0989] | 489/672 | 12/12 |
| Effect of new delay, final 10 s | -0.2362 | -0.2510 | +0.0149 | [-0.0116, +0.0400] | 369/672 | 6/12 |

## Variable against clean 80 ms

| Measure | Variable | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0474 | +0.0104 | +0.0370 | [+0.0168, +0.0577] | 391/672 | 9/12 |
| Telescoping arm | +0.5020 | +0.3455 | +0.1566 | [+0.1081, +0.2038] | 75/96 | 11/12 |
| Reaching arm | +0.0682 | +0.0907 | -0.0225 | [-0.0447, +0.0007] | 47/96 | 4/12 |
| Planar drone | -0.8712 | -0.8734 | +0.0022 | [-0.0010, +0.0054] | 50/96 | 7/12 |
| Cart and pole | -0.0282 | -0.1006 | +0.0724 | [+0.0108, +0.1338] | 60/96 | 9/12 |
| Tracker | +0.6595 | +0.6494 | +0.0101 | [-0.0248, +0.0445] | 55/96 | 6/12 |
| Quadcopter | -0.5173 | -0.5325 | +0.0152 | [-0.0043, +0.0349] | 56/96 | 9/12 |
| Rover | +0.5185 | +0.4938 | +0.0247 | [-0.0100, +0.0599] | 48/96 | 7/12 |
| Tilting tray | -0.8417 | -0.8464 | +0.0048 | [-0.0186, +0.0282] | 61/96 | 6/12 |
| Overhead crane | -0.8012 | -0.7237 | -0.0775 | [-0.1471, -0.0175] | 52/96 | 4/12 |
| Telescoping arm, 40 ms delay | -0.2376 | -0.6085 | +0.3709 | [+0.3029, +0.4469] | 83/96 | 12/12 |
| Reaching arm, 40 ms delay | -0.0068 | -0.0614 | +0.0546 | [+0.0173, +0.0951] | 71/96 | 10/12 |
| Planar drone, 40 ms delay | -0.8645 | -0.8690 | +0.0046 | [+0.0006, +0.0080] | 51/96 | 11/12 |
| Cart and pole, 40 ms delay | -0.1579 | -0.3179 | +0.1600 | [+0.1268, +0.1948] | 84/96 | 12/12 |
| Tracker, 40 ms delay | +0.5251 | +0.2704 | +0.2547 | [+0.2324, +0.2775] | 96/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5201 | -0.5328 | +0.0127 | [+0.0061, +0.0190] | 54/96 | 10/12 |
| Rover, 40 ms delay | +0.4370 | +0.2663 | +0.1707 | [+0.1082, +0.2408] | 75/96 | 12/12 |
| Tilting tray, 40 ms delay | -0.9080 | -0.9029 | -0.0051 | [-0.0237, +0.0150] | 51/96 | 6/12 |
| Overhead crane, 40 ms delay | -0.6593 | -0.5241 | -0.1352 | [-0.1872, -0.0822] | 33/96 | 1/12 |
| Seven bodies with 40 ms delay | -0.1178 | -0.2647 | +0.1469 | [+0.1281, +0.1667] | 514/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.7213 | -0.8037 | +0.0824 | [+0.0450, +0.1166] | 60/96 | 10/12 |
| Reaching arm, 60 ms delay | -0.0890 | -0.2867 | +0.1977 | [+0.1542, +0.2400] | 81/96 | 12/12 |
| Planar drone, 60 ms delay | -0.8730 | -0.8724 | -0.0006 | [-0.0038, +0.0031] | 46/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2355 | -0.3261 | +0.0906 | [+0.0746, +0.1081] | 82/96 | 12/12 |
| Tracker, 60 ms delay | +0.4251 | -0.1971 | +0.6223 | [+0.5839, +0.6598] | 96/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5240 | -0.5312 | +0.0072 | [-0.0054, +0.0199] | 49/96 | 6/12 |
| Rover, 60 ms delay | +0.3303 | +0.0033 | +0.3269 | [+0.2714, +0.3865] | 78/96 | 12/12 |
| Tilting tray, 60 ms delay | -0.9306 | -0.9118 | -0.0187 | [-0.0344, -0.0025] | 38/96 | 2/12 |
| Overhead crane, 60 ms delay | -0.5488 | -0.5001 | -0.0487 | [-0.1123, +0.0063] | 38/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.2410 | -0.4306 | +0.1895 | [+0.1797, +0.2003] | 492/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | -0.5178 | -0.6274 | +0.1096 | [+0.0607, +0.1586] | 66/96 | 11/12 |
| Reaching arm, 60 ms begins halfway | -0.0786 | -0.2330 | +0.1544 | [+0.0997, +0.2080] | 73/96 | 11/12 |
| Planar drone, 60 ms begins halfway | -0.8725 | -0.8764 | +0.0038 | [-0.0058, +0.0138] | 52/96 | 7/12 |
| Cart and pole, 60 ms begins halfway | -0.2843 | -0.3330 | +0.0487 | [+0.0179, +0.0792] | 48/96 | 9/12 |
| Tracker, 60 ms begins halfway | +0.4230 | -0.1183 | +0.5413 | [+0.5015, +0.5803] | 93/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5619 | -0.5679 | +0.0061 | [-0.0132, +0.0271] | 53/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7500 | +0.4836 | +0.2664 | [+0.2076, +0.3301] | 90/96 | 12/12 |
| Tilting tray, 60 ms begins halfway | -0.9200 | -0.9121 | -0.0079 | [-0.0241, +0.0114] | 41/96 | 4/12 |
| Overhead crane, 60 ms begins halfway | -0.5985 | -0.4801 | -0.1184 | [-0.1736, -0.0633] | 34/96 | 2/12 |
| New 60 ms delay, final 10 s | -0.1631 | -0.3246 | +0.1615 | [+0.1419, +0.1814] | 475/672 | 12/12 |
| Equal average, ordinary and 40 ms | -0.0352 | -0.1272 | +0.0919 | [+0.0756, +0.1079] | 491/672 | 12/12 |
| Effect of new delay, final 10 s | -0.2362 | -0.3635 | +0.1274 | [+0.0936, +0.1600] | 440/672 | 12/12 |

## Variable against fixed 20 ms training delay

| Measure | Variable | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0474 | +0.0399 | +0.0075 | [-0.0078, +0.0230] | 371/672 | 7/12 |
| Telescoping arm | +0.5020 | +0.4922 | +0.0098 | [-0.0222, +0.0404] | 54/96 | 6/12 |
| Reaching arm | +0.0682 | +0.0736 | -0.0053 | [-0.0271, +0.0140] | 50/96 | 5/12 |
| Planar drone | -0.8712 | -0.8761 | +0.0049 | [+0.0018, +0.0082] | 53/96 | 9/12 |
| Cart and pole | -0.0282 | -0.0270 | -0.0012 | [-0.0586, +0.0635] | 51/96 | 4/12 |
| Tracker | +0.6595 | +0.6196 | +0.0399 | [+0.0136, +0.0664] | 70/96 | 9/12 |
| Quadcopter | -0.5173 | -0.5116 | -0.0056 | [-0.0211, +0.0088] | 45/96 | 6/12 |
| Rover | +0.5185 | +0.5085 | +0.0100 | [-0.0229, +0.0422] | 48/96 | 6/12 |
| Tilting tray | -0.8417 | -0.8453 | +0.0036 | [-0.0256, +0.0304] | 51/96 | 6/12 |
| Overhead crane | -0.8012 | -0.8122 | +0.0109 | [-0.0227, +0.0422] | 56/96 | 7/12 |
| Telescoping arm, 40 ms delay | -0.2376 | -0.2285 | -0.0091 | [-0.0537, +0.0419] | 47/96 | 4/12 |
| Reaching arm, 40 ms delay | -0.0068 | +0.0232 | -0.0300 | [-0.0656, +0.0043] | 46/96 | 4/12 |
| Planar drone, 40 ms delay | -0.8645 | -0.8695 | +0.0050 | [+0.0002, +0.0092] | 54/96 | 10/12 |
| Cart and pole, 40 ms delay | -0.1579 | -0.1245 | -0.0334 | [-0.0661, -0.0021] | 45/96 | 4/12 |
| Tracker, 40 ms delay | +0.5251 | +0.5332 | -0.0080 | [-0.0230, +0.0071] | 43/96 | 4/12 |
| Quadcopter, 40 ms delay | -0.5201 | -0.5150 | -0.0051 | [-0.0140, +0.0043] | 37/96 | 5/12 |
| Rover, 40 ms delay | +0.4370 | +0.4297 | +0.0073 | [-0.0528, +0.0694] | 44/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.9080 | -0.8905 | -0.0176 | [-0.0313, -0.0039] | 40/96 | 4/12 |
| Overhead crane, 40 ms delay | -0.6593 | -0.6854 | +0.0260 | [-0.0197, +0.0729] | 51/96 | 9/12 |
| Seven bodies with 40 ms delay | -0.1178 | -0.1074 | -0.0105 | [-0.0235, +0.0047] | 316/672 | 4/12 |
| Telescoping arm, 60 ms delay | -0.7213 | -0.6869 | -0.0344 | [-0.0702, +0.0002] | 44/96 | 4/12 |
| Reaching arm, 60 ms delay | -0.0890 | -0.0575 | -0.0316 | [-0.0620, -0.0022] | 40/96 | 3/12 |
| Planar drone, 60 ms delay | -0.8730 | -0.8753 | +0.0023 | [-0.0017, +0.0059] | 54/96 | 8/12 |
| Cart and pole, 60 ms delay | -0.2355 | -0.2113 | -0.0242 | [-0.0409, -0.0079] | 39/96 | 4/12 |
| Tracker, 60 ms delay | +0.4251 | +0.4499 | -0.0248 | [-0.0482, -0.0013] | 41/96 | 4/12 |
| Quadcopter, 60 ms delay | -0.5240 | -0.5176 | -0.0064 | [-0.0177, +0.0049] | 44/96 | 5/12 |
| Rover, 60 ms delay | +0.3303 | +0.3649 | -0.0347 | [-0.0818, +0.0078] | 45/96 | 5/12 |
| Tilting tray, 60 ms delay | -0.9306 | -0.9377 | +0.0072 | [-0.0032, +0.0186] | 48/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.5488 | -0.6158 | +0.0670 | [+0.0243, +0.1115] | 61/96 | 10/12 |
| Seven bodies with 60 ms delay | -0.2410 | -0.2191 | -0.0220 | [-0.0326, -0.0111] | 307/672 | 2/12 |
| Telescoping arm, 60 ms begins halfway | -0.5178 | -0.4709 | -0.0469 | [-0.0969, +0.0019] | 42/96 | 4/12 |
| Reaching arm, 60 ms begins halfway | -0.0786 | -0.0499 | -0.0287 | [-0.0663, +0.0097] | 50/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8725 | -0.8696 | -0.0029 | [-0.0098, +0.0054] | 44/96 | 4/12 |
| Cart and pole, 60 ms begins halfway | -0.2843 | -0.2754 | -0.0089 | [-0.0445, +0.0242] | 46/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.4230 | +0.4503 | -0.0273 | [-0.0636, +0.0086] | 40/96 | 4/12 |
| Quadcopter, 60 ms begins halfway | -0.5619 | -0.5668 | +0.0050 | [-0.0106, +0.0220] | 51/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7500 | +0.7271 | +0.0230 | [-0.0020, +0.0464] | 45/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.9200 | -0.9284 | +0.0084 | [-0.0207, +0.0392] | 52/96 | 7/12 |
| Overhead crane, 60 ms begins halfway | -0.5985 | -0.6609 | +0.0624 | [-0.0117, +0.1273] | 53/96 | 8/12 |
| New 60 ms delay, final 10 s | -0.1631 | -0.1507 | -0.0124 | [-0.0216, -0.0024] | 318/672 | 3/12 |
| Equal average, ordinary and 40 ms | -0.0352 | -0.0337 | -0.0015 | [-0.0129, +0.0094] | 337/672 | 6/12 |
| Effect of new delay, final 10 s | -0.2362 | -0.2148 | -0.0213 | [-0.0443, +0.0024] | 318/672 | 3/12 |

## Variable against fixed 40 ms, 100 ms steps

| Measure | Variable | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0474 | -0.0738 | +0.1212 | [+0.0918, +0.1620] | 478/672 | 12/12 |
| Telescoping arm | +0.5020 | +0.4261 | +0.0759 | [-0.0111, +0.1999] | 64/96 | 9/12 |
| Reaching arm | +0.0682 | -0.1838 | +0.2521 | [+0.2156, +0.2929] | 84/96 | 12/12 |
| Planar drone | -0.8712 | -0.8774 | +0.0062 | [+0.0029, +0.0095] | 49/96 | 10/12 |
| Cart and pole | -0.0282 | -0.2020 | +0.1738 | [+0.1006, +0.2476] | 73/96 | 10/12 |
| Tracker | +0.6595 | +0.5138 | +0.1457 | [+0.1109, +0.1820] | 89/96 | 12/12 |
| Quadcopter | -0.5173 | -0.5304 | +0.0131 | [-0.0105, +0.0320] | 51/96 | 9/12 |
| Rover | +0.5185 | +0.3369 | +0.1816 | [+0.1037, +0.2925] | 68/96 | 12/12 |
| Tilting tray | -0.8417 | -0.7880 | -0.0537 | [-0.0852, -0.0167] | 35/96 | 2/12 |
| Overhead crane | -0.8012 | -0.8359 | +0.0347 | [-0.0032, +0.0730] | 52/96 | 8/12 |
| Telescoping arm, 40 ms delay | -0.2376 | +0.2274 | -0.4650 | [-0.5605, -0.3677] | 5/96 | 0/12 |
| Reaching arm, 40 ms delay | -0.0068 | +0.0060 | -0.0128 | [-0.0581, +0.0294] | 50/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8645 | -0.8745 | +0.0100 | [+0.0060, +0.0141] | 61/96 | 11/12 |
| Cart and pole, 40 ms delay | -0.1579 | -0.1968 | +0.0389 | [+0.0064, +0.0731] | 53/96 | 9/12 |
| Tracker, 40 ms delay | +0.5251 | +0.5392 | -0.0140 | [-0.0386, +0.0129] | 39/96 | 3/12 |
| Quadcopter, 40 ms delay | -0.5201 | -0.5134 | -0.0067 | [-0.0198, +0.0070] | 47/96 | 5/12 |
| Rover, 40 ms delay | +0.4370 | +0.3588 | +0.0782 | [-0.0305, +0.2273] | 55/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.9080 | -0.8474 | -0.0606 | [-0.0837, -0.0360] | 24/96 | 1/12 |
| Overhead crane, 40 ms delay | -0.6593 | -0.8024 | +0.1430 | [+0.0828, +0.2132] | 56/96 | 12/12 |
| Seven bodies with 40 ms delay | -0.1178 | -0.0648 | -0.0531 | [-0.0841, -0.0173] | 310/672 | 1/12 |
| Equal average, ordinary and 40 ms | -0.0352 | -0.0693 | +0.0341 | [+0.0067, +0.0709] | 414/672 | 10/12 |

## Variable against zero commands

| Measure | Variable | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0474 | -0.5817 | +0.6291 | [+0.6121, +0.6465] | 457/672 | 12/12 |
| Telescoping arm | +0.5020 | -0.7272 | +1.2292 | [+1.1730, +1.2792] | 95/96 | 12/12 |
| Reaching arm | +0.0682 | -0.8029 | +0.8711 | [+0.8174, +0.9279] | 96/96 | 12/12 |
| Planar drone | -0.8712 | -0.8360 | -0.0351 | [-0.0435, -0.0265] | 21/96 | 0/12 |
| Cart and pole | -0.0282 | -0.1040 | +0.0759 | [+0.0190, +0.1340] | 53/96 | 9/12 |
| Tracker | +0.6595 | -0.4237 | +1.0831 | [+1.0414, +1.1209] | 96/96 | 12/12 |
| Quadcopter | -0.5173 | -0.2766 | -0.2407 | [-0.2575, -0.2243] | 0/96 | 0/12 |
| Rover | +0.5185 | -0.9017 | +1.4202 | [+1.3956, +1.4395] | 96/96 | 12/12 |
| Tilting tray | -0.8417 | -0.7871 | -0.0545 | [-0.0818, -0.0269] | 20/96 | 1/12 |
| Overhead crane | -0.8012 | -0.7681 | -0.0331 | [-0.0987, +0.0302] | 33/96 | 5/12 |

# Candidate command distribution measurements

These tables use [every measured visit](./data/control-check.json)
in the [locked comparison](control-protocol.md). Each change subtracts
the named comparison from the selected 80 ms controller. The parent
uses the identical weights and uniform command proposals. Intervals
resample 12 whole training runs 20,000 times. Ties are not wins.

## Decision

- Ordinary gain over original consistent — true
- 40 ms gain over original consistent — true
- Equal-condition gain over uniform consistent — false
- Tank gain over original consistent — false
- Tank gain after target swap over original consistent — false
- Consistent losses — none
- Increased ordinary failures — none
- Adopt scaled proposals — true

## Scores and failures

The seven-body mean excludes the tray, crane and tanks. Each visit
lasts 20 seconds. The final condition scores only the last ten seconds
after the delay begins. Failures cover all 20 seconds, across 96 visits
per body. Zero motor commands have the same effect under any added delay.

| Condition | Controller | Seven | Tray | Crane | Tanks | Planar crashes | Cart falls | Quad crashes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | Scaled proposals | +0.0262 | -0.8032 | -0.7786 | +0.6559 | 1190 | 992 | 967 |
| Ordinary | Original 100 ms | -0.0574 | -0.8280 | -0.7689 | +0.6585 | 1214 | 1097 | 995 |
| Ordinary | Variable delay, uniform | +0.0098 | -0.7994 | -0.7724 | +0.6688 | 1204 | 1008 | 973 |
| Ordinary | Zero commands | -0.5723 | -0.7676 | -0.7698 | -0.1902 | 864 | 1021 | 672 |
| 40 ms delay | Scaled proposals | -0.1207 | -0.8706 | -0.7072 | +0.6229 | 1165 | 1094 | 982 |
| 40 ms delay | Original 100 ms | -0.2296 | -0.8781 | -0.6558 | +0.6094 | 1183 | 1175 | 1002 |
| 40 ms delay | Variable delay, uniform | -0.1240 | -0.8612 | -0.7142 | +0.6267 | 1192 | 1097 | 996 |
| 60 ms delay | Scaled proposals | -0.2227 | -0.9155 | -0.5975 | +0.5934 | 1183 | 1128 | 997 |
| 60 ms delay | Original 100 ms | -0.3285 | -0.8755 | -0.5504 | +0.5485 | 1199 | 1188 | 1003 |
| 60 ms begins halfway | Scaled proposals | -0.1506 | -0.8962 | -0.6125 | +0.4915 | 1185 | 1004 | 973 |
| 60 ms begins halfway | Original 100 ms | -0.2411 | -0.8911 | -0.6532 | +0.4615 | 1211 | 1082 | 999 |

Equal average pairs each ordinary trial with its 40 ms counterpart.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap at ten seconds in every condition. Tanks after target
swap uses ordinary timing. Other goal and motor tests use ordinary timing.

## Scaled proposals against original 100 ms

| Measure | Scaled | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0262 | -0.0574 | +0.0835 | [+0.0407, +0.1352] | 416/672 | 11/12 |
| Telescoping arm | +0.4662 | +0.2389 | +0.2274 | [+0.0733, +0.4201] | 67/96 | 10/12 |
| Reaching arm | +0.1213 | +0.0010 | +0.1203 | [+0.0633, +0.1791] | 69/96 | 11/12 |
| Planar drone | -0.8630 | -0.8660 | +0.0030 | [-0.0021, +0.0083] | 54/96 | 7/12 |
| Cart and pole | -0.0682 | -0.1673 | +0.0992 | [+0.0622, +0.1332] | 65/96 | 11/12 |
| Tracker | +0.6196 | +0.6066 | +0.0130 | [-0.0088, +0.0333] | 51/96 | 9/12 |
| Quadcopter | -0.5082 | -0.5220 | +0.0138 | [-0.0005, +0.0282] | 57/96 | 8/12 |
| Rover | +0.4152 | +0.3073 | +0.1080 | [-0.0129, +0.2418] | 53/96 | 7/12 |
| Tilting tray | -0.8032 | -0.8280 | +0.0247 | [-0.0097, +0.0604] | 61/96 | 8/12 |
| Overhead crane | -0.7786 | -0.7689 | -0.0097 | [-0.0651, +0.0486] | 42/96 | 4/12 |
| Connected tanks | +0.6559 | +0.6585 | -0.0026 | [-0.0183, +0.0166] | 41/96 | 6/12 |
| Center | +0.7820 | +0.7310 | +0.0510 | [+0.0359, +0.0658] | 298/384 | 12/12 |
| Ring | +0.4120 | +0.3883 | +0.0237 | [+0.0011, +0.0452] | 231/384 | 9/12 |
| After reversal | +0.2707 | +0.2301 | +0.0406 | [+0.0060, +0.0767] | 237/384 | 8/12 |
| Ring feedback benefit | +0.6896 | +0.5994 | +0.0901 | [+0.0545, +0.1244] | 256/384 | 11/12 |
| Moving goal | +0.3594 | +0.3179 | +0.0414 | [+0.0055, +0.0775] | 59/96 | 9/12 |
| Moving feedback benefit | +0.1106 | +0.0938 | +0.0168 | [-0.0084, +0.0435] | 54/96 | 8/12 |
| Motor reversal, first 2 s | +0.2238 | +0.0943 | +0.1295 | [+0.0712, +0.1920] | 184/288 | 11/12 |
| Motor reversal, last 10 s | +0.4181 | +0.3455 | +0.0727 | [+0.0281, +0.1207] | 183/288 | 9/12 |
| Unchanged motors, same 2 s | +0.4074 | +0.3402 | +0.0672 | [+0.0048, +0.1317] | 154/288 | 8/12 |
| Unchanged motors, same 10 s | +0.4632 | +0.3937 | +0.0695 | [+0.0269, +0.1138] | 185/288 | 11/12 |
| Effect of motor reversal, first 2 s | -0.1836 | -0.2459 | +0.0623 | [+0.0363, +0.0893] | 165/288 | 10/12 |
| Effect of motor reversal, last 10 s | -0.0451 | -0.0482 | +0.0031 | [-0.0206, +0.0232] | 151/288 | 8/12 |
| Telescoping arm, 40 ms delay | -0.1376 | -0.3564 | +0.2188 | [+0.1611, +0.2816] | 75/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0341 | -0.0672 | +0.1012 | [+0.0352, +0.1731] | 72/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8592 | -0.8603 | +0.0010 | [-0.0023, +0.0047] | 46/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1782 | -0.2554 | +0.0772 | [+0.0513, +0.1072] | 64/96 | 12/12 |
| Tracker, 40 ms delay | +0.4722 | +0.2515 | +0.2207 | [+0.1850, +0.2529] | 94/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5235 | -0.5310 | +0.0075 | [-0.0077, +0.0235] | 54/96 | 8/12 |
| Rover, 40 ms delay | +0.3474 | +0.2116 | +0.1358 | [+0.0052, +0.2949] | 56/96 | 7/12 |
| Tilting tray, 40 ms delay | -0.8706 | -0.8781 | +0.0075 | [-0.0265, +0.0415] | 50/96 | 7/12 |
| Overhead crane, 40 ms delay | -0.7072 | -0.6558 | -0.0514 | [-0.1137, +0.0085] | 42/96 | 5/12 |
| Connected tanks, 40 ms delay | +0.6229 | +0.6094 | +0.0136 | [-0.0077, +0.0385] | 49/96 | 7/12 |
| Seven bodies with 40 ms delay | -0.1207 | -0.2296 | +0.1089 | [+0.0773, +0.1463] | 461/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.6469 | -0.6101 | -0.0368 | [-0.0663, -0.0110] | 42/96 | 3/12 |
| Reaching arm, 60 ms delay | -0.0397 | -0.2311 | +0.1914 | [+0.1297, +0.2587] | 80/96 | 11/12 |
| Planar drone, 60 ms delay | -0.8633 | -0.8604 | -0.0029 | [-0.0070, +0.0016] | 44/96 | 3/12 |
| Cart and pole, 60 ms delay | -0.2061 | -0.2686 | +0.0625 | [+0.0390, +0.0840] | 67/96 | 11/12 |
| Tracker, 60 ms delay | +0.3981 | +0.1920 | +0.2061 | [+0.1614, +0.2499] | 90/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5154 | -0.5262 | +0.0109 | [-0.0026, +0.0238] | 58/96 | 9/12 |
| Rover, 60 ms delay | +0.3143 | +0.0050 | +0.3093 | [+0.1979, +0.4289] | 75/96 | 11/12 |
| Tilting tray, 60 ms delay | -0.9155 | -0.8755 | -0.0400 | [-0.0608, -0.0165] | 38/96 | 2/12 |
| Overhead crane, 60 ms delay | -0.5975 | -0.5504 | -0.0471 | [-0.1341, +0.0403] | 41/96 | 6/12 |
| Connected tanks, 60 ms delay | +0.5934 | +0.5485 | +0.0449 | [+0.0177, +0.0714] | 65/96 | 9/12 |
| Seven bodies with 60 ms delay | -0.2227 | -0.3285 | +0.1058 | [+0.0912, +0.1245] | 456/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | -0.4090 | -0.4136 | +0.0045 | [-0.0578, +0.0705] | 44/96 | 5/12 |
| Reaching arm, 60 ms begins halfway | -0.0174 | -0.1577 | +0.1402 | [+0.0720, +0.2076] | 77/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8635 | -0.8649 | +0.0014 | [-0.0055, +0.0085] | 52/96 | 7/12 |
| Cart and pole, 60 ms begins halfway | -0.2783 | -0.2787 | +0.0004 | [-0.0259, +0.0268] | 49/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.4087 | +0.2072 | +0.2015 | [+0.1611, +0.2443] | 86/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5531 | -0.5678 | +0.0146 | [+0.0004, +0.0286] | 53/96 | 8/12 |
| Rover, 60 ms begins halfway | +0.6586 | +0.3879 | +0.2707 | [+0.1108, +0.4572] | 80/96 | 10/12 |
| Tilting tray, 60 ms begins halfway | -0.8962 | -0.8911 | -0.0051 | [-0.0446, +0.0357] | 53/96 | 7/12 |
| Overhead crane, 60 ms begins halfway | -0.6125 | -0.6532 | +0.0407 | [-0.0277, +0.1083] | 51/96 | 8/12 |
| Connected tanks, 60 ms begins halfway | +0.4915 | +0.4615 | +0.0300 | [-0.0110, +0.0709] | 51/96 | 9/12 |
| New 60 ms delay, final 10 s | -0.1506 | -0.2411 | +0.0905 | [+0.0572, +0.1263] | 441/672 | 11/12 |
| Equal average, ordinary and 40 ms | -0.0473 | -0.1435 | +0.0962 | [+0.0602, +0.1402] | 488/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1983 | -0.2199 | +0.0216 | [-0.0004, +0.0428] | 392/672 | 10/12 |
| Tanks after target swap | +0.5646 | +0.5585 | +0.0061 | [-0.0176, +0.0271] | 52/96 | 7/12 |

## Scaled proposals against variable delay, uniform

| Measure | Scaled | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0262 | +0.0098 | +0.0163 | [-0.0061, +0.0442] | 344/672 | 7/12 |
| Telescoping arm | +0.4662 | +0.4241 | +0.0422 | [+0.0001, +0.0943] | 46/96 | 7/12 |
| Reaching arm | +0.1213 | +0.0765 | +0.0448 | [+0.0090, +0.0818] | 46/96 | 9/12 |
| Planar drone | -0.8630 | -0.8643 | +0.0013 | [-0.0028, +0.0062] | 47/96 | 6/12 |
| Cart and pole | -0.0682 | -0.0770 | +0.0088 | [-0.0363, +0.0548] | 52/96 | 6/12 |
| Tracker | +0.6196 | +0.6259 | -0.0063 | [-0.0252, +0.0104] | 48/96 | 5/12 |
| Quadcopter | -0.5082 | -0.5155 | +0.0074 | [-0.0041, +0.0184] | 52/96 | 7/12 |
| Rover | +0.4152 | +0.3990 | +0.0162 | [-0.0592, +0.1000] | 53/96 | 6/12 |
| Tilting tray | -0.8032 | -0.7994 | -0.0039 | [-0.0166, +0.0091] | 51/96 | 6/12 |
| Overhead crane | -0.7786 | -0.7724 | -0.0062 | [-0.0179, +0.0060] | 41/96 | 4/12 |
| Connected tanks | +0.6559 | +0.6688 | -0.0129 | [-0.0242, -0.0028] | 40/96 | 3/12 |
| Center | +0.7820 | +0.8022 | -0.0203 | [-0.0298, -0.0110] | 166/384 | 1/12 |
| Ring | +0.4120 | +0.4128 | -0.0008 | [-0.0256, +0.0251] | 216/384 | 6/12 |
| After reversal | +0.2707 | +0.2777 | -0.0070 | [-0.0267, +0.0109] | 196/384 | 6/12 |
| Ring feedback benefit | +0.6896 | +0.7204 | -0.0309 | [-0.0584, -0.0028] | 190/384 | 3/12 |
| Moving goal | +0.3594 | +0.3726 | -0.0132 | [-0.0460, +0.0275] | 45/96 | 3/12 |
| Moving feedback benefit | +0.1106 | +0.1252 | -0.0146 | [-0.0450, +0.0216] | 47/96 | 4/12 |
| Motor reversal, first 2 s | +0.2238 | +0.1955 | +0.0283 | [-0.0165, +0.0744] | 145/288 | 7/12 |
| Motor reversal, last 10 s | +0.4181 | +0.3955 | +0.0226 | [-0.0082, +0.0539] | 138/288 | 6/12 |
| Unchanged motors, same 2 s | +0.4074 | +0.3876 | +0.0198 | [-0.0250, +0.0651] | 137/288 | 8/12 |
| Unchanged motors, same 10 s | +0.4632 | +0.4410 | +0.0221 | [-0.0125, +0.0594] | 155/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.1836 | -0.1921 | +0.0085 | [-0.0069, +0.0258] | 152/288 | 8/12 |
| Effect of motor reversal, last 10 s | -0.0451 | -0.0455 | +0.0004 | [-0.0172, +0.0213] | 146/288 | 7/12 |
| Telescoping arm, 40 ms delay | -0.1376 | -0.1770 | +0.0394 | [-0.0193, +0.0906] | 48/96 | 9/12 |
| Reaching arm, 40 ms delay | +0.0341 | +0.0191 | +0.0149 | [-0.0296, +0.0763] | 48/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8592 | -0.8606 | +0.0014 | [-0.0021, +0.0053] | 51/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1782 | -0.1758 | -0.0025 | [-0.0206, +0.0146] | 50/96 | 6/12 |
| Tracker, 40 ms delay | +0.4722 | +0.5012 | -0.0290 | [-0.0436, -0.0141] | 29/96 | 3/12 |
| Quadcopter, 40 ms delay | -0.5235 | -0.5197 | -0.0038 | [-0.0196, +0.0102] | 51/96 | 7/12 |
| Rover, 40 ms delay | +0.3474 | +0.3446 | +0.0028 | [-0.0683, +0.0913] | 43/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8706 | -0.8612 | -0.0095 | [-0.0259, +0.0065] | 44/96 | 5/12 |
| Overhead crane, 40 ms delay | -0.7072 | -0.7142 | +0.0070 | [-0.0291, +0.0419] | 45/96 | 7/12 |
| Connected tanks, 40 ms delay | +0.6229 | +0.6267 | -0.0038 | [-0.0142, +0.0067] | 47/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.1207 | -0.1240 | +0.0033 | [-0.0162, +0.0276] | 320/672 | 6/12 |
| Equal average, ordinary and 40 ms | -0.0473 | -0.0571 | +0.0098 | [-0.0083, +0.0346] | 328/672 | 4/12 |
| Tanks after target swap | +0.5646 | +0.5745 | -0.0099 | [-0.0325, +0.0104] | 50/96 | 7/12 |

## Scaled proposals against zero commands

| Measure | Scaled | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0262 | -0.5723 | +0.5984 | [+0.5754, +0.6191] | 455/672 | 12/12 |
| Telescoping arm | +0.4662 | -0.7546 | +1.2209 | [+1.1352, +1.2990] | 95/96 | 12/12 |
| Reaching arm | +0.1213 | -0.7573 | +0.8786 | [+0.8187, +0.9373] | 96/96 | 12/12 |
| Planar drone | -0.8630 | -0.8307 | -0.0323 | [-0.0417, -0.0233] | 26/96 | 0/12 |
| Cart and pole | -0.0682 | -0.0954 | +0.0272 | [-0.0097, +0.0649] | 48/96 | 7/12 |
| Tracker | +0.6196 | -0.4141 | +1.0336 | [+0.9947, +1.0674] | 96/96 | 12/12 |
| Quadcopter | -0.5082 | -0.2750 | -0.2332 | [-0.2487, -0.2157] | 0/96 | 0/12 |
| Rover | +0.4152 | -0.8790 | +1.2942 | [+1.1844, +1.3798] | 94/96 | 12/12 |
| Tilting tray | -0.8032 | -0.7676 | -0.0356 | [-0.0652, -0.0071] | 34/96 | 3/12 |
| Overhead crane | -0.7786 | -0.7698 | -0.0088 | [-0.0561, +0.0338] | 34/96 | 7/12 |
| Connected tanks | +0.6559 | -0.1902 | +0.8461 | [+0.8276, +0.8644] | 96/96 | 12/12 |
| Tanks after target swap | +0.5646 | -0.2016 | +0.7663 | [+0.7468, +0.7851] | 96/96 | 12/12 |

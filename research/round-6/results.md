# Confirmation results

Computed from [every paired observation](./data/confirmation.json) by
[transfer_results.py](../../lab/continual/transfer_results.py). See the
[protocol](protocol.md) and [model choice](choice.md) made before this test.

## Decision

- Main criterion passed — true
- Separate improvement on the new mechanism — true
- Consistent losses — none
- Increased failures — none
- Replace the general default — true

## General control and changes of goal

The first row gives each of the seven familiar mechanisms equal weight.
The tray was reserved for confirmation and is separate. All rewards are
means over 20 seconds except the goal tests, which use the last 10 seconds.
Ring feedback benefit subtracts the ring score of a controller receiving
center feedback from its score under correct ring feedback. Positive values
mean that the feedback helped. Wins count strictly positive paired results.
Intervals resample the 12 fitted pairs, each with its own eight trial seeds,
20,000 times. They describe this set of mechanisms and exclude model search.

| Measure | Transfer | Centered, retrained | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.2832 | +0.2184 | [+0.2020, +0.2379] | 555/672 | 12/12 |
| Telescoping arm | +0.3294 | -0.2850 | +0.6144 | [+0.5694, +0.6584] | 95/96 | 12/12 |
| Reaching arm | -0.0324 | -0.1242 | +0.0918 | [+0.0550, +0.1266] | 67/96 | 10/12 |
| Planar drone | -0.8685 | -0.8818 | +0.0132 | [+0.0069, +0.0196] | 60/96 | 11/12 |
| Cart and pole | -0.3038 | -0.4317 | +0.1279 | [+0.0988, +0.1553] | 84/96 | 12/12 |
| Tracker | +0.5291 | +0.1546 | +0.3745 | [+0.3357, +0.4140] | 96/96 | 12/12 |
| Quadcopter | -0.5230 | -0.5463 | +0.0234 | [+0.0138, +0.0330] | 66/96 | 11/12 |
| Rover | +0.4160 | +0.1322 | +0.2839 | [+0.2440, +0.3287] | 87/96 | 12/12 |
| Tilting tray | -0.8376 | -0.8849 | +0.0473 | [+0.0285, +0.0676] | 70/96 | 11/12 |
| Center | +0.5987 | +0.5088 | +0.0899 | [+0.0633, +0.1218] | 254/384 | 12/12 |
| Ring | +0.3586 | +0.2827 | +0.0759 | [+0.0475, +0.1047] | 244/384 | 11/12 |
| Ring feedback benefit | +0.4485 | +0.3509 | +0.0976 | [+0.0534, +0.1462] | 223/384 | 11/12 |
| After reversal | +0.1244 | +0.1237 | +0.0007 | [-0.0209, +0.0255] | 173/384 | 6/12 |

## What changed when we removed parts of the method?

All training variants share the same 4,058 parameters and 8,192 training
updates. The branch variants use 75% more simulator steps during training.
The old live model has fixed weights from training run 200. It is reused
on all 96 trials. The controls have no weights. Failure columns give totals
over 96 visits per body. A single visit can include several resets.

| Controller | Seven | Tray | Ring | Feedback benefit | Reversal | Planar crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Transfer model | -0.0647 | -0.8376 | +0.3586 | +0.4485 | +0.1244 | 1225 | 1221 | 994 |
| Centered, retrained | -0.2832 | -0.8849 | +0.2827 | +0.3509 | +0.1237 | 1276 | 1354 | 1057 |
| Previous live model | -0.2921 | -0.8579 | +0.2888 | +0.3666 | +0.1220 | 1270 | 1363 | 1060 |
| Two-step training | -0.2774 | -0.8713 | +0.3051 | +0.4196 | +0.1708 | 1255 | 1329 | 1059 |
| Zero commands | -0.5628 | -0.7531 | -0.5020 | +0.0000 | -0.6037 | 864 | 1027 | 672 |
| Random commands | -0.7131 | -0.8293 | -0.4242 | +0.0000 | -0.5688 | 1222 | 1233 | 990 |
| New training only | -0.2178 | -0.8008 | +0.2966 | +0.4725 | +0.1051 | 1254 | 1321 | 1057 |
| New calibration only | -0.1242 | -0.8953 | +0.3409 | +0.3446 | +0.0974 | 1237 | 1285 | 1021 |
| Two-step, calibrated | -0.0973 | -0.8781 | +0.3682 | +0.4106 | +0.1579 | 1220 | 1261 | 1009 |
| Branches, original goals | -0.1125 | -0.8738 | +0.3918 | +0.4348 | +0.1871 | 1217 | 1290 | 990 |
| Reached goals, consecutive actions | -0.0697 | -0.8326 | +0.3286 | +0.4336 | +0.0997 | 1226 | 1205 | 1013 |
| Transfer, penalty 0.01 | -0.0433 | -0.7746 | +0.3295 | +0.4000 | +0.0721 | 1207 | 1210 | 1000 |

## Transfer model against previous live model

| Measure | Transfer | Previous live model | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.2921 | +0.2273 | [+0.2163, +0.2386] | 581/672 | 12/12 |
| Telescoping arm | +0.3294 | -0.2688 | +0.5983 | [+0.5594, +0.6361] | 95/96 | 12/12 |
| Reaching arm | -0.0324 | -0.1521 | +0.1197 | [+0.0908, +0.1474] | 82/96 | 12/12 |
| Planar drone | -0.8685 | -0.8790 | +0.0105 | [+0.0041, +0.0177] | 61/96 | 11/12 |
| Cart and pole | -0.3038 | -0.4411 | +0.1373 | [+0.1107, +0.1619] | 88/96 | 12/12 |
| Tracker | +0.5291 | +0.1274 | +0.4018 | [+0.3866, +0.4172] | 96/96 | 12/12 |
| Quadcopter | -0.5230 | -0.5488 | +0.0259 | [+0.0174, +0.0346] | 70/96 | 12/12 |
| Rover | +0.4160 | +0.1180 | +0.2981 | [+0.2657, +0.3288] | 89/96 | 12/12 |
| Tilting tray | -0.8376 | -0.8579 | +0.0203 | [+0.0023, +0.0386] | 60/96 | 10/12 |
| Center | +0.5987 | +0.5091 | +0.0896 | [+0.0701, +0.1174] | 242/384 | 12/12 |
| Ring | +0.3586 | +0.2888 | +0.0698 | [+0.0505, +0.0886] | 226/384 | 12/12 |
| Ring feedback benefit | +0.4485 | +0.3666 | +0.0818 | [+0.0506, +0.1106] | 212/384 | 11/12 |
| After reversal | +0.1244 | +0.1220 | +0.0024 | [-0.0249, +0.0286] | 189/384 | 6/12 |

## Transfer model against zero commands

| Measure | Transfer | Zero commands | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.5628 | +0.4981 | [+0.4884, +0.5069] | 401/672 | 12/12 |
| Telescoping arm | +0.3294 | -0.7180 | +1.0474 | [+1.0064, +1.0936] | 94/96 | 12/12 |
| Reaching arm | -0.0324 | -0.7484 | +0.7160 | [+0.6862, +0.7449] | 95/96 | 12/12 |
| Planar drone | -0.8685 | -0.8281 | -0.0404 | [-0.0512, -0.0318] | 14/96 | 0/12 |
| Cart and pole | -0.3038 | -0.1036 | -0.2002 | [-0.2213, -0.1796] | 6/96 | 0/12 |
| Tracker | +0.5291 | -0.3684 | +0.8976 | [+0.8669, +0.9271] | 96/96 | 12/12 |
| Quadcopter | -0.5230 | -0.2707 | -0.2523 | [-0.2600, -0.2449] | 0/96 | 0/12 |
| Rover | +0.4160 | -0.9025 | +1.3185 | [+1.2875, +1.3496] | 96/96 | 12/12 |
| Tilting tray | -0.8376 | -0.7531 | -0.0845 | [-0.1159, -0.0503] | 23/96 | 2/12 |
| Center | +0.5987 | -0.6016 | +1.2003 | [+1.1603, +1.2418] | 384/384 | 12/12 |
| Ring | +0.3586 | -0.5020 | +0.8606 | [+0.7976, +0.9193] | 342/384 | 12/12 |
| Ring feedback benefit | +0.4485 | +0.0000 | +0.4485 | [+0.3904, +0.5050] | 317/384 | 12/12 |
| After reversal | +0.1244 | -0.6037 | +0.7281 | [+0.6820, +0.7751] | 370/384 | 12/12 |

## Transfer model against random commands

| Measure | Transfer | Random commands | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.7131 | +0.6484 | [+0.6377, +0.6590] | 529/672 | 12/12 |
| Telescoping arm | +0.3294 | -0.7863 | +1.1157 | [+1.0700, +1.1599] | 95/96 | 12/12 |
| Reaching arm | -0.0324 | -0.8023 | +0.7699 | [+0.7304, +0.8096] | 96/96 | 12/12 |
| Planar drone | -0.8685 | -0.8692 | +0.0006 | [-0.0050, +0.0063] | 48/96 | 6/12 |
| Cart and pole | -0.3038 | -0.3153 | +0.0115 | [-0.0134, +0.0367] | 52/96 | 7/12 |
| Tracker | +0.5291 | -0.8344 | +1.3636 | [+1.3369, +1.3882] | 96/96 | 12/12 |
| Quadcopter | -0.5230 | -0.5178 | -0.0051 | [-0.0175, +0.0073] | 46/96 | 5/12 |
| Rover | +0.4160 | -0.8665 | +1.2825 | [+1.2545, +1.3089] | 96/96 | 12/12 |
| Tilting tray | -0.8376 | -0.8293 | -0.0083 | [-0.0400, +0.0228] | 44/96 | 5/12 |
| Center | +0.5987 | -0.5243 | +1.1230 | [+1.0761, +1.1708] | 384/384 | 12/12 |
| Ring | +0.3586 | -0.4242 | +0.7828 | [+0.7273, +0.8434] | 371/384 | 12/12 |
| Ring feedback benefit | +0.4485 | +0.0000 | +0.4485 | [+0.3904, +0.5050] | 317/384 | 12/12 |
| After reversal | +0.1244 | -0.5688 | +0.6932 | [+0.6549, +0.7334] | 379/384 | 12/12 |

## Transfer model against two-step training

| Measure | Transfer | Two-step training | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.2774 | +0.2126 | [+0.2019, +0.2247] | 558/672 | 12/12 |
| Tilting tray | -0.8376 | -0.8713 | +0.0337 | [+0.0182, +0.0473] | 61/96 | 11/12 |
| Ring | +0.3586 | +0.3051 | +0.0536 | [+0.0306, +0.0764] | 227/384 | 11/12 |
| Ring feedback benefit | +0.4485 | +0.4196 | +0.0289 | [-0.0102, +0.0630] | 200/384 | 8/12 |
| After reversal | +0.1244 | +0.1708 | -0.0464 | [-0.0753, -0.0189] | 150/384 | 4/12 |

## Transfer model against new calibration only

| Measure | Transfer | New calibration only | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.1242 | +0.0595 | [+0.0449, +0.0769] | 441/672 | 12/12 |
| Tilting tray | -0.8376 | -0.8953 | +0.0577 | [+0.0418, +0.0750] | 80/96 | 12/12 |
| Ring | +0.3586 | +0.3409 | +0.0177 | [-0.0072, +0.0457] | 194/384 | 8/12 |
| Ring feedback benefit | +0.4485 | +0.3446 | +0.1039 | [+0.0598, +0.1418] | 231/384 | 11/12 |
| After reversal | +0.1244 | +0.0974 | +0.0270 | [+0.0121, +0.0436] | 205/384 | 10/12 |

## Transfer model against two-step, calibrated

| Measure | Transfer | Two-step, calibrated | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.0973 | +0.0326 | [+0.0194, +0.0467] | 416/672 | 11/12 |
| Tilting tray | -0.8376 | -0.8781 | +0.0405 | [+0.0274, +0.0552] | 63/96 | 12/12 |
| Ring | +0.3586 | +0.3682 | -0.0096 | [-0.0350, +0.0158] | 178/384 | 4/12 |
| Ring feedback benefit | +0.4485 | +0.4106 | +0.0379 | [+0.0046, +0.0672] | 202/384 | 9/12 |
| After reversal | +0.1244 | +0.1579 | -0.0335 | [-0.0538, -0.0116] | 161/384 | 2/12 |

## Transfer model against reached goals, consecutive actions

| Measure | Transfer | Reached goals, consecutive actions | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.0697 | +0.0049 | [-0.0069, +0.0190] | 335/672 | 5/12 |
| Tilting tray | -0.8376 | -0.8326 | -0.0050 | [-0.0380, +0.0258] | 53/96 | 6/12 |
| Ring | +0.3586 | +0.3286 | +0.0300 | [+0.0109, +0.0505] | 200/384 | 9/12 |
| Ring feedback benefit | +0.4485 | +0.4336 | +0.0149 | [-0.0099, +0.0395] | 187/384 | 7/12 |
| After reversal | +0.1244 | +0.0997 | +0.0247 | [+0.0093, +0.0382] | 213/384 | 10/12 |

## Transfer model against branches, original goals

| Measure | Transfer | Branches, original goals | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.1125 | +0.0478 | [+0.0343, +0.0609] | 446/672 | 12/12 |
| Tilting tray | -0.8376 | -0.8738 | +0.0362 | [+0.0224, +0.0501] | 61/96 | 11/12 |
| Ring | +0.3586 | +0.3918 | -0.0332 | [-0.0511, -0.0118] | 159/384 | 2/12 |
| Ring feedback benefit | +0.4485 | +0.4348 | +0.0137 | [-0.0189, +0.0467] | 199/384 | 8/12 |
| After reversal | +0.1244 | +0.1871 | -0.0627 | [-0.0858, -0.0414] | 135/384 | 0/12 |

## Transfer model against new training only

| Measure | Transfer | New training only | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.2178 | +0.1530 | [+0.1407, +0.1647] | 553/672 | 12/12 |
| Tilting tray | -0.8376 | -0.8008 | -0.0368 | [-0.0540, -0.0188] | 30/96 | 2/12 |
| Ring | +0.3586 | +0.2966 | +0.0620 | [+0.0433, +0.0803] | 247/384 | 12/12 |
| Ring feedback benefit | +0.4485 | +0.4725 | -0.0240 | [-0.0527, +0.0035] | 179/384 | 4/12 |
| After reversal | +0.1244 | +0.1051 | +0.0193 | [-0.0025, +0.0383] | 207/384 | 10/12 |

## Transfer model against transfer, penalty 0.01

| Measure | Transfer | Transfer, penalty 0.01 | Difference | 95% interval | Wins | Positive fits |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0647 | -0.0433 | -0.0214 | [-0.0274, -0.0148] | 270/672 | 1/12 |
| Tilting tray | -0.8376 | -0.7746 | -0.0630 | [-0.0935, -0.0366] | 20/96 | 0/12 |
| Ring | +0.3586 | +0.3295 | +0.0291 | [+0.0063, +0.0502] | 223/384 | 10/12 |
| Ring feedback benefit | +0.4485 | +0.4000 | +0.0485 | [+0.0267, +0.0713] | 222/384 | 10/12 |
| After reversal | +0.1244 | +0.0721 | +0.0523 | [+0.0316, +0.0753] | 222/384 | 12/12 |

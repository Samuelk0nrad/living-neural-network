# Control interval measurements

These tables use [every visit](./data/timing-check.json) in the
[locked experiment](timing-protocol.md). Each change subtracts the
comparison from the 80 ms candidate. Intervals use 20,000 resamples
of 12 whole training runs. Ties count as zero wins.

## Decision

- Consistent gain over 100 ms — true
- Consistent losses — Seven bodies with motor delay
- Increased failures — none
- Adopt 80 ms — false

## Scores

| Controller | Seven | Tray | Crane | Planar crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|
| 80 ms | +0.0420 | -0.8474 | -0.7438 | 1196 | 1037 | 984 |
| 100 ms | +0.0108 | -0.8391 | -0.7738 | 1218 | 1108 | 988 |
| Train 80, act 100 ms | +0.0130 | -0.8613 | -0.7675 | 1223 | 1112 | 1005 |
| Train 100, act 80 ms | -0.0069 | -0.8340 | -0.7361 | 1177 | 1055 | 956 |
| 80 ms, 25 choices | +0.0455 | -0.8447 | -0.7357 | 1206 | 1012 | 989 |
| Zero commands | -0.5679 | -0.7628 | -0.7875 | 864 | 1017 | 672 |
| 80 ms with delay | -0.2232 | -0.8984 | -0.5532 | 1180 | 1222 | 1001 |
| 100 ms with delay | -0.1863 | -0.9106 | -0.6070 | 1190 | 1183 | 999 |

All visits last 1,000 ticks or 20 seconds. The two main controllers
consider 5,000 proposals each. Each failure column counts resets
across 96 visits to that body. The delay adds 40 ms on every motor.
The tray and crane stay outside the seven-body average.

Generated tasks score the last 500 ticks, including the time between
commands. The agent receives one reading and one reward per command.
A motor reversal effect subtracts unchanged from switched performance.

## 80 ms against 100 ms

| Measure | 80 ms | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0420 | +0.0108 | +0.0312 | [+0.0210, +0.0419] | 403/672 | 12/12 |
| Telescoping arm | +0.4611 | +0.4619 | -0.0009 | [-0.0379, +0.0366] | 53/96 | 5/12 |
| Reaching arm | +0.1278 | +0.0368 | +0.0910 | [+0.0633, +0.1200] | 76/96 | 12/12 |
| Planar drone | -0.8571 | -0.8581 | +0.0010 | [-0.0047, +0.0061] | 51/96 | 8/12 |
| Cart and pole | -0.1089 | -0.1836 | +0.0748 | [+0.0388, +0.1158] | 61/96 | 11/12 |
| Tracker | +0.6746 | +0.6383 | +0.0363 | [+0.0206, +0.0506] | 70/96 | 11/12 |
| Quadcopter | -0.5204 | -0.5175 | -0.0029 | [-0.0144, +0.0090] | 44/96 | 5/12 |
| Rover | +0.5166 | +0.4978 | +0.0188 | [-0.0303, +0.0759] | 48/96 | 6/12 |
| Tilting tray | -0.8474 | -0.8391 | -0.0083 | [-0.0260, +0.0105] | 54/96 | 5/12 |
| Overhead crane | -0.7438 | -0.7738 | +0.0300 | [-0.0173, +0.0765] | 42/96 | 9/12 |
| Center | +0.7213 | +0.7195 | +0.0019 | [-0.0155, +0.0198] | 231/384 | 7/12 |
| Ring | +0.3825 | +0.3761 | +0.0063 | [-0.0138, +0.0274] | 207/384 | 6/12 |
| After reversal | +0.1845 | +0.1917 | -0.0072 | [-0.0306, +0.0139] | 186/384 | 6/12 |
| Ring feedback benefit | +0.6273 | +0.6080 | +0.0193 | [-0.0029, +0.0400] | 217/384 | 9/12 |
| Moving goal | +0.2975 | +0.3171 | -0.0196 | [-0.0808, +0.0320] | 51/96 | 7/12 |
| Moving feedback benefit | +0.0641 | +0.0823 | -0.0182 | [-0.0847, +0.0351] | 53/96 | 7/12 |
| Motor reversal, first 2 s | +0.3195 | +0.2041 | +0.1154 | [+0.0747, +0.1567] | 186/288 | 11/12 |
| Motor reversal, last 10 s | +0.4951 | +0.4216 | +0.0734 | [+0.0526, +0.0932] | 191/288 | 11/12 |
| Unchanged motors, same 2 s | +0.4978 | +0.4385 | +0.0593 | [+0.0364, +0.0863] | 161/288 | 12/12 |
| Unchanged motors, same 10 s | +0.5319 | +0.4775 | +0.0544 | [+0.0320, +0.0857] | 189/288 | 12/12 |
| Effect of motor reversal, first 2 s | -0.1783 | -0.2345 | +0.0561 | [+0.0233, +0.0921] | 165/288 | 11/12 |
| Effect of motor reversal, last 10 s | -0.0368 | -0.0558 | +0.0190 | [-0.0072, +0.0439] | 147/288 | 7/12 |
| Seven bodies with motor delay | -0.2232 | -0.1863 | -0.0369 | [-0.0509, -0.0218] | 305/672 | 1/12 |
| Telescoping arm with delay | -0.5042 | -0.2703 | -0.2339 | [-0.2927, -0.1646] | 19/96 | 1/12 |
| Reaching arm with delay | -0.0258 | -0.0652 | +0.0394 | [+0.0097, +0.0685] | 53/96 | 9/12 |
| Planar drone with delay | -0.8540 | -0.8555 | +0.0015 | [-0.0040, +0.0069] | 53/96 | 7/12 |
| Cart and pole with delay | -0.3006 | -0.2629 | -0.0377 | [-0.0570, -0.0164] | 31/96 | 3/12 |
| Tracker with delay | +0.3507 | +0.2681 | +0.0826 | [+0.0560, +0.1048] | 68/96 | 11/12 |
| Quadcopter with delay | -0.5262 | -0.5207 | -0.0055 | [-0.0186, +0.0073] | 46/96 | 5/12 |
| Rover with delay | +0.2979 | +0.4028 | -0.1049 | [-0.1588, -0.0520] | 35/96 | 2/12 |
| Tilting tray with delay | -0.8984 | -0.9106 | +0.0122 | [-0.0086, +0.0333] | 54/96 | 8/12 |
| Overhead crane with delay | -0.5532 | -0.6070 | +0.0537 | [-0.0117, +0.1203] | 55/96 | 7/12 |

## 80 ms against Train 80, act 100 ms

| Measure | 80 ms | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0420 | +0.0130 | +0.0289 | [+0.0173, +0.0420] | 407/672 | 11/12 |
| Telescoping arm | +0.4611 | +0.5057 | -0.0446 | [-0.0766, -0.0152] | 43/96 | 3/12 |
| Reaching arm | +0.1278 | +0.0512 | +0.0766 | [+0.0480, +0.1201] | 67/96 | 12/12 |
| Planar drone | -0.8571 | -0.8631 | +0.0060 | [+0.0019, +0.0099] | 56/96 | 8/12 |
| Cart and pole | -0.1089 | -0.1895 | +0.0806 | [+0.0391, +0.1212] | 69/96 | 9/12 |
| Tracker | +0.6746 | +0.6494 | +0.0251 | [+0.0136, +0.0369] | 62/96 | 11/12 |
| Quadcopter | -0.5204 | -0.5364 | +0.0160 | [+0.0087, +0.0234] | 58/96 | 11/12 |
| Rover | +0.5166 | +0.4738 | +0.0428 | [+0.0067, +0.0868] | 52/96 | 9/12 |
| Tilting tray | -0.8474 | -0.8613 | +0.0139 | [+0.0016, +0.0268] | 55/96 | 9/12 |
| Overhead crane | -0.7438 | -0.7675 | +0.0237 | [+0.0016, +0.0491] | 49/96 | 8/12 |

## 80 ms against Train 100, act 80 ms

| Measure | 80 ms | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0420 | -0.0069 | +0.0489 | [+0.0358, +0.0613] | 402/672 | 12/12 |
| Telescoping arm | +0.4611 | +0.2463 | +0.2148 | [+0.1755, +0.2527] | 78/96 | 12/12 |
| Reaching arm | +0.1278 | +0.0897 | +0.0381 | [+0.0025, +0.0789] | 63/96 | 8/12 |
| Planar drone | -0.8571 | -0.8535 | -0.0036 | [-0.0068, +0.0001] | 45/96 | 2/12 |
| Cart and pole | -0.1089 | -0.1307 | +0.0219 | [-0.0205, +0.0615] | 53/96 | 8/12 |
| Tracker | +0.6746 | +0.6256 | +0.0490 | [+0.0300, +0.0666] | 76/96 | 11/12 |
| Quadcopter | -0.5204 | -0.5002 | -0.0202 | [-0.0374, -0.0026] | 32/96 | 4/12 |
| Rover | +0.5166 | +0.4744 | +0.0422 | [-0.0034, +0.0980] | 55/96 | 7/12 |
| Tilting tray | -0.8474 | -0.8340 | -0.0134 | [-0.0314, +0.0065] | 40/96 | 3/12 |
| Overhead crane | -0.7438 | -0.7361 | -0.0077 | [-0.0474, +0.0320] | 43/96 | 6/12 |

## 80 ms against 80 ms, 25 choices

| Measure | 80 ms | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0420 | +0.0455 | -0.0035 | [-0.0163, +0.0083] | 335/672 | 7/12 |
| Telescoping arm | +0.4611 | +0.4644 | -0.0033 | [-0.0287, +0.0258] | 41/96 | 5/12 |
| Reaching arm | +0.1278 | +0.1193 | +0.0085 | [-0.0229, +0.0400] | 50/96 | 6/12 |
| Planar drone | -0.8571 | -0.8608 | +0.0037 | [-0.0014, +0.0080] | 48/96 | 9/12 |
| Cart and pole | -0.1089 | -0.0843 | -0.0245 | [-0.0734, +0.0214] | 43/96 | 6/12 |
| Tracker | +0.6746 | +0.6727 | +0.0018 | [-0.0119, +0.0187] | 50/96 | 5/12 |
| Quadcopter | -0.5204 | -0.5262 | +0.0057 | [-0.0048, +0.0175] | 54/96 | 8/12 |
| Rover | +0.5166 | +0.5331 | -0.0165 | [-0.0500, +0.0151] | 49/96 | 5/12 |
| Tilting tray | -0.8474 | -0.8447 | -0.0027 | [-0.0125, +0.0048] | 44/96 | 7/12 |
| Overhead crane | -0.7438 | -0.7357 | -0.0081 | [-0.0282, +0.0119] | 42/96 | 4/12 |

## 80 ms against Zero commands

| Measure | 80 ms | Reference | Change | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | +0.0420 | -0.5679 | +0.6098 | [+0.5930, +0.6241] | 440/672 | 12/12 |
| Telescoping arm | +0.4611 | -0.7268 | +1.1879 | [+1.0958, +1.2732] | 95/96 | 12/12 |
| Reaching arm | +0.1278 | -0.7700 | +0.8978 | [+0.8583, +0.9293] | 96/96 | 12/12 |
| Planar drone | -0.8571 | -0.8196 | -0.0375 | [-0.0482, -0.0278] | 18/96 | 0/12 |
| Cart and pole | -0.1089 | -0.0920 | -0.0169 | [-0.0363, +0.0010] | 39/96 | 3/12 |
| Tracker | +0.6746 | -0.4093 | +1.0838 | [+1.0612, +1.1071] | 96/96 | 12/12 |
| Quadcopter | -0.5204 | -0.2739 | -0.2465 | [-0.2619, -0.2313] | 0/96 | 0/12 |
| Rover | +0.5166 | -0.8834 | +1.4000 | [+1.3668, +1.4329] | 96/96 | 12/12 |
| Tilting tray | -0.8474 | -0.7628 | -0.0846 | [-0.1004, -0.0689] | 12/96 | 0/12 |
| Overhead crane | -0.7438 | -0.7875 | +0.0437 | [-0.0202, +0.1111] | 37/96 | 7/12 |

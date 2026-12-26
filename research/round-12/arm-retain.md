# Matched arm reaches

Each checkpoint ran 53 public targets on both arms (106 visits). A touch requires one sample within 0.10 arm lengths. A hold requires all 50 samples of the final second inside. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples in eight seconds.

| Checkpoint | Touch | Hold | Mean reward | Hold change, pp [95%] | Reward change [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 65 | 57 | -0.1141 | – | – |
| return-many-a-plain | 65 | 40 | -0.1163 | -16.0 [-25.5, -6.6] | -0.002 [-0.078, +0.076] |
| return-many-a-rehearse | 61 | 25 | -0.1453 | -30.2 [-41.5, -18.9] | -0.031 [-0.104, +0.040] |
| return-many-a-smooth | 59 | 32 | -0.1620 | -23.6 [-33.0, -14.2] | -0.048 [-0.114, +0.017] |
| return-many-a-short | 64 | 28 | -0.1443 | -27.4 [-36.8, -17.9] | -0.030 [-0.094, +0.033] |
| longer-flight-a-plain | 32 | 5 | -0.5702 | -49.1 [-60.4, -37.7] | -0.456 [-0.560, -0.354] |
| longer-flight-a-rattle | 9 | 1 | -0.8189 | -52.8 [-64.2, -41.5] | -0.705 [-0.846, -0.563] |

Changes subtract parent. Pointwise percentile intervals resample 53 targets 8,192 times (seed 6016100), keeping both layouts and checkpoints together. They exclude training variation.

| Joints | Controller | Touch | Hold | Final-second distance | Mean reward | Rotated touch / hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | parent | 31 | 28 | 0.332 | -0.1154 | 3 / 0 |
| 3 | return-many-a-plain | 31 | 20 | 0.471 | -0.1086 | 3 / 0 |
| 3 | return-many-a-rehearse | 30 | 13 | 0.510 | -0.1482 | 2 / 0 |
| 3 | return-many-a-smooth | 30 | 19 | 0.581 | -0.1582 | 3 / 0 |
| 3 | return-many-a-short | 34 | 17 | 0.503 | -0.1183 | 4 / 0 |
| 3 | longer-flight-a-plain | 11 | 3 | 0.907 | -0.6157 | 1 / 0 |
| 3 | longer-flight-a-rattle | 5 | 1 | 0.997 | -0.7839 | 3 / 0 |
| 3 | zero commands | 0 | 0 | 1.143 | -0.8339 | – |
| 3 | random commands | 1 | 0 | 1.070 | -0.8571 | – |
| 5 | parent | 34 | 29 | 0.337 | -0.1129 | 4 / 0 |
| 5 | return-many-a-plain | 34 | 20 | 0.452 | -0.1239 | 2 / 0 |
| 5 | return-many-a-rehearse | 31 | 12 | 0.478 | -0.1424 | 2 / 0 |
| 5 | return-many-a-smooth | 29 | 13 | 0.525 | -0.1658 | 5 / 0 |
| 5 | return-many-a-short | 30 | 11 | 0.429 | -0.1703 | 2 / 0 |
| 5 | longer-flight-a-plain | 21 | 2 | 0.651 | -0.5247 | 4 / 0 |
| 5 | longer-flight-a-rattle | 4 | 0 | 1.104 | -0.8539 | 3 / 0 |
| 5 | zero commands | 0 | 0 | 1.136 | -0.8684 | – |
| 5 | random commands | 3 | 0 | 1.027 | -0.8743 | – |

Rotated controls replay the same commands with cyclically shifted motors. The original controller received fresh observations and reward every 40 ms. A first touch after 7.02 s is too late for a hold. Leaving and returning count visits with at least one such event.

| Checkpoint | Too late | Touched in time, missed hold | Left | Returned | Finished outside after touch |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 0 | 8 | 28 | 28 | 0 |
| return-many-a-plain | 0 | 25 | 51 | 51 | 7 |
| return-many-a-rehearse | 1 | 35 | 55 | 55 | 10 |
| return-many-a-smooth | 0 | 27 | 48 | 47 | 7 |
| return-many-a-short | 2 | 34 | 57 | 56 | 9 |
| longer-flight-a-plain | 1 | 26 | 32 | 30 | 15 |
| longer-flight-a-rattle | 2 | 6 | 9 | 6 | 7 |

| Checkpoint | SHA-256 |
| --- | ---: |
| parent | d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012 |
| return-many-a-plain | e59fcbde7008507dabdab1d4316b404a9ff500a0ce0c42a5499037e26ad583c6 |
| return-many-a-rehearse | ea56f31513578e37c48286b680615cf73de830fc25d1a81f3628ecceb130c47d |
| return-many-a-smooth | 5aeb23d9e3367194b92fc06f1603a04bd7930e02304944d6ffef3ce636785001 |
| return-many-a-short | fa2feff8f1901bafc258c8596b741a9de0fb496d818109bd1fa53f70c07d0330 |
| longer-flight-a-plain | 24a797bed72b27d47c9a902e453a44af675243999cb5f1b07455732db548c15e |
| longer-flight-a-rattle | 194c70b92eb2eaba3b78660cdd0699a0cd5f66a561bbd0f3a4118fd3ad4f0fa4 |

Public panel SHA-256 `78d9a1e19df686ed6a86f118fbb6d6d9df3a33e25d05ca8d15a0276a11c47865`. Arm records SHA-256 `c3c6576a4e064b0c8825989e4e1608762c0650a297f30d6464ee99271f7aa244`.

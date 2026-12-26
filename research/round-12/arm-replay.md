# Matched arm reaches

Each checkpoint ran 53 public targets on both arms (106 visits). A touch requires one sample within 0.10 arm lengths. A hold requires all 50 samples of the final second inside. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples in eight seconds.

| Checkpoint | Touch | Hold | Mean reward | Hold change, pp [95%] | Reward change [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 65 | 57 | -0.1141 | – | – |
| replay-main-a-plain | 63 | 25 | -0.1612 | -30.2 [-42.5, -18.9] | -0.047 [-0.122, +0.034] |
| replay-main-a-older | 65 | 32 | -0.1521 | -23.6 [-34.0, -13.2] | -0.038 [-0.104, +0.034] |
| replay-main-a-either | 53 | 23 | -0.2835 | -32.1 [-43.4, -20.8] | -0.169 [-0.283, -0.059] |
| replay-main-a-better | 62 | 38 | -0.1853 | -17.9 [-29.2, -6.6] | -0.071 [-0.143, +0.006] |

Changes subtract parent. Pointwise percentile intervals resample 53 targets 8,192 times (seed 6016100), keeping both layouts and checkpoints together. They exclude training variation.

| Joints | Controller | Touch | Hold | Final-second distance | Mean reward | Rotated touch / hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | parent | 31 | 28 | 0.332 | -0.1154 | 3 / 0 |
| 3 | replay-main-a-plain | 31 | 13 | 0.531 | -0.1767 | 1 / 0 |
| 3 | replay-main-a-older | 32 | 18 | 0.489 | -0.1893 | 3 / 0 |
| 3 | replay-main-a-either | 26 | 13 | 0.608 | -0.2836 | 2 / 0 |
| 3 | replay-main-a-better | 30 | 20 | 0.550 | -0.1824 | 2 / 0 |
| 3 | zero commands | 0 | 0 | 1.143 | -0.8339 | – |
| 3 | random commands | 1 | 0 | 1.070 | -0.8571 | – |
| 5 | parent | 34 | 29 | 0.337 | -0.1129 | 4 / 0 |
| 5 | replay-main-a-plain | 32 | 12 | 0.460 | -0.1456 | 4 / 0 |
| 5 | replay-main-a-older | 33 | 14 | 0.523 | -0.1150 | 3 / 0 |
| 5 | replay-main-a-either | 27 | 10 | 0.467 | -0.2835 | 6 / 0 |
| 5 | replay-main-a-better | 32 | 18 | 0.538 | -0.1882 | 3 / 0 |
| 5 | zero commands | 0 | 0 | 1.136 | -0.8684 | – |
| 5 | random commands | 3 | 0 | 1.027 | -0.8743 | – |

Rotated controls replay the same commands with cyclically shifted motors. The original controller received fresh observations and reward every 40 ms. A first touch after 7.02 s is too late for a hold. Leaving and returning count visits with at least one such event.

| Checkpoint | Too late | Touched in time, missed hold | Left | Returned | Finished outside after touch |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 0 | 8 | 28 | 28 | 0 |
| replay-main-a-plain | 3 | 35 | 54 | 53 | 14 |
| replay-main-a-older | 2 | 31 | 50 | 48 | 15 |
| replay-main-a-either | 1 | 29 | 45 | 43 | 15 |
| replay-main-a-better | 2 | 22 | 50 | 50 | 7 |

| Checkpoint | SHA-256 |
| --- | ---: |
| parent | d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012 |
| replay-main-a-plain | 146e24c6b38047a95299f7bcdeb86395092fa71ac0f4f203a02d3c451f328f09 |
| replay-main-a-older | b84060301cd8d50df0d2ef0e43a36f4f9a249308a55d702db28b4da3433f7001 |
| replay-main-a-either | 507c9846c399c44d508c82c85314e0b71d500d42e15f3ae0fe1f3b0634b041d2 |
| replay-main-a-better | 441fdc06ac537f039d84181bf27d7f274eb2cca71d516d358516e376b1ecc884 |

Public panel SHA-256 `78d9a1e19df686ed6a86f118fbb6d6d9df3a33e25d05ca8d15a0276a11c47865`. Arm records SHA-256 `35a88aff1214e25caf31e649011768464384479b7f41ff724363025f28ea6978`.

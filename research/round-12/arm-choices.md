# Matched arm reaches

Each checkpoint ran 53 public targets on both arms (106 visits). A touch requires one sample within 0.10 arm lengths. A hold requires all 50 samples of the final second inside. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples in eight seconds.

| Checkpoint | Touch | Hold | Mean reward | Hold change, pp [95%] | Reward change [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 65 | 57 | -0.1141 | – | – |
| replay-visits-a-plain | 63 | 25 | -0.1612 | -30.2 [-42.5, -18.9] | -0.047 [-0.122, +0.034] |
| replay-visits-a-shifted | 55 | 30 | -0.2259 | -25.5 [-35.8, -15.1] | -0.112 [-0.190, -0.034] |
| replay-visits-a-pooled | 55 | 23 | -0.2094 | -32.1 [-43.4, -20.8] | -0.095 [-0.167, -0.023] |
| replay-visits-a-better | 62 | 38 | -0.1853 | -17.9 [-29.2, -6.6] | -0.071 [-0.143, +0.006] |
| replay-visits2-a-plain | 56 | 9 | -0.2432 | -45.3 [-55.7, -34.9] | -0.129 [-0.210, -0.052] |
| replay-visits2-a-shifted | 50 | 17 | -0.2832 | -37.7 [-49.1, -26.4] | -0.169 [-0.255, -0.089] |
| replay-visits2-a-pooled | 57 | 30 | -0.2070 | -25.5 [-34.9, -16.0] | -0.093 [-0.163, -0.024] |
| replay-visits2-a-better | 60 | 33 | -0.1905 | -22.6 [-32.1, -13.2] | -0.076 [-0.138, -0.017] |
| replay-visits3-a-plain | 52 | 6 | -0.3260 | -48.1 [-59.4, -36.8] | -0.212 [-0.312, -0.114] |
| replay-visits3-a-shifted | 54 | 23 | -0.2729 | -32.1 [-42.5, -21.7] | -0.159 [-0.249, -0.072] |
| replay-visits3-a-pooled | 60 | 33 | -0.2046 | -22.6 [-33.0, -12.3] | -0.090 [-0.176, -0.004] |
| replay-visits3-a-better | 60 | 29 | -0.2142 | -26.4 [-35.8, -17.0] | -0.100 [-0.181, -0.018] |

Changes subtract parent. Pointwise percentile intervals resample 53 targets 8,192 times (seed 6016100), keeping both layouts and checkpoints together. They exclude training variation.

| Joints | Controller | Touch | Hold | Final-second distance | Mean reward | Rotated touch / hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | parent | 31 | 28 | 0.332 | -0.1154 | 3 / 0 |
| 3 | replay-visits-a-plain | 31 | 13 | 0.531 | -0.1767 | 1 / 0 |
| 3 | replay-visits-a-shifted | 25 | 13 | 0.559 | -0.2706 | 3 / 0 |
| 3 | replay-visits-a-pooled | 25 | 13 | 0.493 | -0.2319 | 1 / 0 |
| 3 | replay-visits-a-better | 30 | 20 | 0.550 | -0.1824 | 2 / 0 |
| 3 | replay-visits2-a-plain | 28 | 5 | 0.560 | -0.2177 | 3 / 0 |
| 3 | replay-visits2-a-shifted | 23 | 9 | 0.611 | -0.3227 | 3 / 0 |
| 3 | replay-visits2-a-pooled | 29 | 19 | 0.490 | -0.1872 | 3 / 0 |
| 3 | replay-visits2-a-better | 28 | 17 | 0.527 | -0.2088 | 6 / 0 |
| 3 | replay-visits3-a-plain | 22 | 3 | 0.733 | -0.3938 | 4 / 0 |
| 3 | replay-visits3-a-shifted | 26 | 13 | 0.585 | -0.2633 | 5 / 0 |
| 3 | replay-visits3-a-pooled | 26 | 17 | 0.550 | -0.2513 | 3 / 0 |
| 3 | replay-visits3-a-better | 27 | 16 | 0.520 | -0.2348 | 3 / 0 |
| 3 | zero commands | 0 | 0 | 1.143 | -0.8339 | – |
| 3 | random commands | 1 | 0 | 1.070 | -0.8571 | – |
| 5 | parent | 34 | 29 | 0.337 | -0.1129 | 4 / 0 |
| 5 | replay-visits-a-plain | 32 | 12 | 0.460 | -0.1456 | 4 / 0 |
| 5 | replay-visits-a-shifted | 30 | 17 | 0.413 | -0.1812 | 6 / 0 |
| 5 | replay-visits-a-pooled | 30 | 10 | 0.474 | -0.1869 | 4 / 0 |
| 5 | replay-visits-a-better | 32 | 18 | 0.538 | -0.1882 | 3 / 0 |
| 5 | replay-visits2-a-plain | 28 | 4 | 0.519 | -0.2687 | 6 / 0 |
| 5 | replay-visits2-a-shifted | 27 | 8 | 0.477 | -0.2437 | 5 / 0 |
| 5 | replay-visits2-a-pooled | 28 | 11 | 0.555 | -0.2267 | 4 / 0 |
| 5 | replay-visits2-a-better | 32 | 16 | 0.466 | -0.1721 | 9 / 0 |
| 5 | replay-visits3-a-plain | 30 | 3 | 0.594 | -0.2582 | 4 / 0 |
| 5 | replay-visits3-a-shifted | 28 | 10 | 0.527 | -0.2826 | 2 / 0 |
| 5 | replay-visits3-a-pooled | 34 | 16 | 0.467 | -0.1580 | 3 / 0 |
| 5 | replay-visits3-a-better | 33 | 13 | 0.444 | -0.1936 | 8 / 0 |
| 5 | zero commands | 0 | 0 | 1.136 | -0.8684 | – |
| 5 | random commands | 3 | 0 | 1.027 | -0.8743 | – |

Rotated controls replay the same commands with cyclically shifted motors. The original controller received fresh observations and reward every 40 ms. A first touch after 7.02 s is too late for a hold. Leaving and returning count visits with at least one such event.

| Checkpoint | Too late | Touched in time, missed hold | Left | Returned | Finished outside after touch |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 0 | 8 | 28 | 28 | 0 |
| replay-visits-a-plain | 3 | 35 | 54 | 53 | 14 |
| replay-visits-a-shifted | 4 | 21 | 44 | 43 | 9 |
| replay-visits-a-pooled | 1 | 31 | 45 | 44 | 16 |
| replay-visits-a-better | 2 | 22 | 50 | 50 | 7 |
| replay-visits2-a-plain | 1 | 46 | 54 | 53 | 12 |
| replay-visits2-a-shifted | 3 | 30 | 43 | 39 | 16 |
| replay-visits2-a-pooled | 1 | 26 | 44 | 44 | 9 |
| replay-visits2-a-better | 3 | 24 | 46 | 46 | 11 |
| replay-visits3-a-plain | 3 | 43 | 50 | 50 | 17 |
| replay-visits3-a-shifted | 2 | 29 | 45 | 43 | 16 |
| replay-visits3-a-pooled | 2 | 25 | 49 | 49 | 9 |
| replay-visits3-a-better | 4 | 27 | 48 | 47 | 14 |

| Checkpoint | SHA-256 |
| --- | ---: |
| parent | d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012 |
| replay-visits-a-plain | 146e24c6b38047a95299f7bcdeb86395092fa71ac0f4f203a02d3c451f328f09 |
| replay-visits-a-shifted | 399041efaf5063b248940a62dcace29096770fea052209de6f467bf881f12161 |
| replay-visits-a-pooled | 12ebaaeeb6274c26b56bf77a5a07f7d08985a83fc9e952d1a0bcf4d62849c477 |
| replay-visits-a-better | 441fdc06ac537f039d84181bf27d7f274eb2cca71d516d358516e376b1ecc884 |
| replay-visits2-a-plain | c05be1f4a673144ee029fe078d7d285bfd87e0e6ccff9e494adbd4d786329794 |
| replay-visits2-a-shifted | 221f761636b840e7951225a13b4bd4a5f218024f4fad48d75fe5d20a7cfcf41f |
| replay-visits2-a-pooled | 5432edfc83b6f35bfb81ec925f97ad99ee6770b014bfc5ccf5458d34ac26993a |
| replay-visits2-a-better | 3d94d3e231bc8b01effd804f6e21a70a060d58a251c842bacdc1e047fb5feabd |
| replay-visits3-a-plain | 9dd13f5826111e47dc2c067dc0f67b65f76276b112a58d48ebc71b4ba6dab537 |
| replay-visits3-a-shifted | 590e10cc08bc3b42efdb5e879fb3a9c78783c5940c880b9ec68471b41ec3a69a |
| replay-visits3-a-pooled | 5a68fcc5d029bab3201f2941df2cffa4a024cf611bbd67615ed71a3974f573b8 |
| replay-visits3-a-better | fc418351fb477e4cc9191572c3642386a0be43633210e9722f274b7525eca7dc |

Public panel SHA-256 `78d9a1e19df686ed6a86f118fbb6d6d9df3a33e25d05ca8d15a0276a11c47865`. Arm records SHA-256 `456f4d8f0a38975858ce37f27c6f49129e658e469078a8bd6206c1a0550f84bd`.

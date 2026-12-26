# Matched arm reaches

Each checkpoint ran 53 public targets on both arms (106 visits). A touch requires one sample within 0.10 arm lengths. A hold requires all 50 samples of the final second inside. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples in eight seconds.

| Checkpoint | Touch | Hold | Mean reward | Hold change, pp [95%] | Reward change [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 65 | 57 | -0.1141 | – | – |
| follow-mixed-a-plain | 16 | 1 | -0.7554 | -52.8 [-64.2, -41.5] | -0.641 [-0.769, -0.514] |
| follow-mixed-a-label | 7 | 0 | -0.8362 | -53.8 [-65.1, -42.5] | -0.722 [-0.857, -0.586] |
| follow-mixed-a-fade | 15 | 2 | -0.7471 | -51.9 [-63.2, -40.6] | -0.633 [-0.761, -0.506] |
| follow-mixed-a-practice | 13 | 1 | -0.7784 | -52.8 [-64.2, -41.5] | -0.664 [-0.791, -0.535] |
| event-steady-a-plain | 22 | 4 | -0.6483 | -50.0 [-61.3, -38.7] | -0.534 [-0.651, -0.417] |

Changes subtract parent. Pointwise percentile intervals resample 53 targets 8,192 times (seed 6016100), keeping both layouts and checkpoints together. They exclude training variation.

| Joints | Controller | Touch | Hold | Final-second distance | Mean reward | Rotated touch / hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | parent | 31 | 28 | 0.332 | -0.1154 | 3 / 0 |
| 3 | follow-mixed-a-plain | 9 | 0 | 1.035 | -0.7351 | 1 / 0 |
| 3 | follow-mixed-a-label | 3 | 0 | 1.074 | -0.8368 | 1 / 0 |
| 3 | follow-mixed-a-fade | 7 | 2 | 0.952 | -0.7282 | 2 / 0 |
| 3 | follow-mixed-a-practice | 7 | 1 | 1.030 | -0.7505 | 2 / 0 |
| 3 | event-steady-a-plain | 12 | 3 | 0.854 | -0.6418 | 5 / 0 |
| 3 | zero commands | 0 | 0 | 1.143 | -0.8339 | – |
| 3 | random commands | 1 | 0 | 1.070 | -0.8571 | – |
| 5 | parent | 34 | 29 | 0.337 | -0.1129 | 4 / 0 |
| 5 | follow-mixed-a-plain | 7 | 1 | 1.011 | -0.7757 | 2 / 0 |
| 5 | follow-mixed-a-label | 4 | 0 | 1.007 | -0.8356 | 3 / 0 |
| 5 | follow-mixed-a-fade | 8 | 0 | 0.951 | -0.7661 | 2 / 0 |
| 5 | follow-mixed-a-practice | 6 | 0 | 1.043 | -0.8063 | 1 / 0 |
| 5 | event-steady-a-plain | 10 | 1 | 0.895 | -0.6548 | 4 / 0 |
| 5 | zero commands | 0 | 0 | 1.136 | -0.8684 | – |
| 5 | random commands | 3 | 0 | 1.027 | -0.8743 | – |

Rotated controls replay the same commands with cyclically shifted motors. The original controller received fresh observations and reward every 40 ms. A first touch after 7.02 s is too late for a hold. Leaving and returning count visits with at least one such event.

| Checkpoint | Too late | Touched in time, missed hold | Left | Returned | Finished outside after touch |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 0 | 8 | 28 | 28 | 0 |
| follow-mixed-a-plain | 0 | 15 | 15 | 11 | 13 |
| follow-mixed-a-label | 0 | 7 | 7 | 2 | 7 |
| follow-mixed-a-fade | 2 | 11 | 13 | 9 | 10 |
| follow-mixed-a-practice | 2 | 10 | 13 | 8 | 9 |
| event-steady-a-plain | 2 | 16 | 21 | 17 | 14 |

| Checkpoint | SHA-256 |
| --- | ---: |
| parent | d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012 |
| follow-mixed-a-plain | 572b72a0d5ba8b61842067b5d340acab8b9e71f1b8ddee35e7c56687e6e9e34d |
| follow-mixed-a-label | 521752bf57ec998058fe6b11c7c429a91081bcec4410f331a24a806ed4eaed21 |
| follow-mixed-a-fade | 22cd4e2682437a79dd744bc14655d7f2a2b2bf5b1520314b5c4e2d149cb5d500 |
| follow-mixed-a-practice | dc7fa5f7b1058656e67a7ae01a4a013307cee5970c52d5825878371b81162651 |
| event-steady-a-plain | af7fb0b53e2b9d63bc030d467688f826b0570c9a4b1219762bfb1273541613d6 |

Public panel SHA-256 `78d9a1e19df686ed6a86f118fbb6d6d9df3a33e25d05ca8d15a0276a11c47865`. Arm records SHA-256 `7450c79a8936d3cef1e2157a209f6ee9e1cd2ee4c4eadd9a1f3c9c9cf8cfa8ad`.

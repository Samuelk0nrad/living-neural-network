# Matched arm reaches

Each checkpoint ran 53 public targets on both arms (106 visits). A touch requires one sample within 0.10 arm lengths. A hold requires all 50 samples of the final second inside. Reward averages 1 − 2 tanh(distance / 0.4) over 400 samples in eight seconds.

| Checkpoint | Touch | Hold | Mean reward | Hold change, pp [95%] | Reward change [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 65 | 57 | -0.1141 | – | – |
| course-flight-a-rattle | 20 | 2 | -0.7204 | -51.9 [-62.3, -40.6] | -0.606 [-0.728, -0.483] |
| course-twin-a-rattle | 13 | 2 | -0.7492 | -51.9 [-64.2, -39.6] | -0.635 [-0.763, -0.508] |
| course-hard-a-rattle | 65 | 37 | -0.0619 | -18.9 [-27.4, -10.4] | +0.052 [-0.005, +0.116] |
| course-broad-a-rattle | 65 | 49 | -0.0694 | -7.5 [-15.1, +0.0] | +0.045 [-0.026, +0.117] |
| follow-slim-a-practice | 14 | 3 | -0.7616 | -50.9 [-62.3, -39.6] | -0.647 [-0.781, -0.515] |
| follow-slim-a-fade | 18 | 1 | -0.7120 | -52.8 [-64.2, -41.5] | -0.598 [-0.721, -0.477] |
| event-reverse-a-plain | 18 | 1 | -0.6931 | -52.8 [-64.2, -41.5] | -0.579 [-0.712, -0.446] |

Changes subtract parent. Pointwise percentile intervals resample 53 targets 8,192 times (seed 6016100), keeping both layouts and checkpoints together. They exclude training variation.

| Joints | Controller | Touch | Hold | Final-second distance | Mean reward | Rotated touch / hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | parent | 31 | 28 | 0.332 | -0.1154 | 3 / 0 |
| 3 | course-flight-a-rattle | 10 | 2 | 0.899 | -0.6801 | 7 / 0 |
| 3 | course-twin-a-rattle | 6 | 1 | 0.936 | -0.7387 | 1 / 0 |
| 3 | course-hard-a-rattle | 34 | 21 | 0.332 | -0.0336 | 5 / 0 |
| 3 | course-broad-a-rattle | 33 | 25 | 0.441 | -0.0630 | 1 / 0 |
| 3 | follow-slim-a-practice | 8 | 2 | 0.991 | -0.7300 | 1 / 0 |
| 3 | follow-slim-a-fade | 6 | 1 | 0.920 | -0.7280 | 3 / 0 |
| 3 | event-reverse-a-plain | 11 | 0 | 0.877 | -0.6482 | 5 / 0 |
| 3 | zero commands | 0 | 0 | 1.143 | -0.8339 | – |
| 3 | random commands | 1 | 0 | 1.070 | -0.8571 | – |
| 5 | parent | 34 | 29 | 0.337 | -0.1129 | 4 / 0 |
| 5 | course-flight-a-rattle | 10 | 0 | 0.971 | -0.7608 | 1 / 0 |
| 5 | course-twin-a-rattle | 7 | 1 | 0.944 | -0.7597 | 3 / 0 |
| 5 | course-hard-a-rattle | 31 | 16 | 0.331 | -0.0903 | 2 / 0 |
| 5 | course-broad-a-rattle | 32 | 24 | 0.480 | -0.0758 | 1 / 0 |
| 5 | follow-slim-a-practice | 6 | 1 | 1.040 | -0.7933 | 3 / 0 |
| 5 | follow-slim-a-fade | 12 | 0 | 0.962 | -0.6960 | 2 / 0 |
| 5 | event-reverse-a-plain | 7 | 1 | 0.944 | -0.7380 | 3 / 0 |
| 5 | zero commands | 0 | 0 | 1.136 | -0.8684 | – |
| 5 | random commands | 3 | 0 | 1.027 | -0.8743 | – |

Rotated controls replay the same commands with cyclically shifted motors. The original controller received fresh observations and reward every 40 ms. A first touch after 7.02 s is too late for a hold. Leaving and returning count visits with at least one such event.

| Checkpoint | Too late | Touched in time, missed hold | Left | Returned | Finished outside after touch |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 0 | 8 | 28 | 28 | 0 |
| course-flight-a-rattle | 1 | 17 | 20 | 13 | 16 |
| course-twin-a-rattle | 2 | 9 | 12 | 9 | 8 |
| course-hard-a-rattle | 2 | 26 | 45 | 44 | 8 |
| course-broad-a-rattle | 3 | 13 | 34 | 33 | 5 |
| follow-slim-a-practice | 1 | 10 | 13 | 8 | 9 |
| follow-slim-a-fade | 1 | 16 | 18 | 13 | 14 |
| event-reverse-a-plain | 3 | 14 | 17 | 13 | 14 |

| Checkpoint | SHA-256 |
| --- | ---: |
| parent | d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012 |
| course-flight-a-rattle | b591511f515cf5ede0c60e67a890971f9637b922f39663c2bc50b17ef1c9f94c |
| course-twin-a-rattle | cc63f9a3e0ba96b3a55d98b838ae839edcb5efd52884b1be6433ddd3ff0e93f6 |
| course-hard-a-rattle | 2e2435a79a6277de717d76a624cd798dadb8ade2ae0e67afb30d592c7cff1c88 |
| course-broad-a-rattle | 90eadfe9ad8ce20e21636744e09072329d37e82ef97484078ce3027d0259a3e6 |
| follow-slim-a-practice | d4ede2f7fcbc10f0706e453c6795ce86b35347930caf7ffe857bb854be021562 |
| follow-slim-a-fade | 54cb43100fe3b5ad4dce847c24c9ed55c83b5b804ec11f247e9f6dc88cbeb44f |
| event-reverse-a-plain | 0fbd9a682e711ae7138d73b72ed81b35bbc76787fd520b4b239d892fd4ae461d |

Public panel SHA-256 `78d9a1e19df686ed6a86f118fbb6d6d9df3a33e25d05ca8d15a0276a11c47865`. Arm records SHA-256 `960efd82d63408da9caf22aff1163c938dece1e0dd1f3db53b336e76fa6ad4df`.

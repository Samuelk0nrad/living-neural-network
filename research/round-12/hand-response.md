# Single-motor hand forecasts and arm control

Each frozen controller attempted 32 common targets on both public arms. A touch requires one sample within 0.10 arm lengths. A hold requires all 50 samples of the final second inside. Reward averages 1 − 2 tanh(distance / 0.4) over eight seconds. Only the direct policy controls the arm.

| Checkpoint | Touch | 3-joint hold | 5-joint hold | Hold | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| parent | 43 | 20 | 16 | 36 | -0.0016 |
| extended | 47 | 23 | 16 | 39 | +0.0556 |
| long_run | 46 | 19 | 14 | 33 | +0.0038 |
| course-flight-a-rattle | 12 | 1 | 1 | 2 | -0.6980 |
| course-twin-a-rattle | 9 | 0 | 2 | 2 | -0.7433 |
| follow-slim-a-fade | 9 | 1 | 1 | 2 | -0.7394 |
| event-reverse-a-plain | 12 | 1 | 0 | 1 | -0.6738 |
| course-broad-a-rattle | 46 | 21 | 19 | 40 | +0.0993 |
| follow-mixed-a-practice | 6 | 0 | 0 | 0 | -0.8321 |

Pointwise 95% percentile intervals use 8,192 resamples of the 32 targets (seed 6016999), keeping both arms and all checkpoints together. They exclude training variation. Differences subtract the second checkpoint. These public probes cannot establish a causal role for the forecast readout.

| Checkpoint | Subtract | Hold pp [95%] | Reward [95%] |
| --- | ---: | ---: | ---: |
| course-flight-a-rattle | long_run | -48.4 [-62.5, -34.4] | -0.702 [-0.874, -0.525] |
| course-twin-a-rattle | long_run | -48.4 [-64.1, -32.8] | -0.747 [-0.919, -0.568] |
| follow-slim-a-fade | long_run | -48.4 [-62.5, -34.4] | -0.743 [-0.911, -0.565] |
| event-reverse-a-plain | long_run | -50.0 [-64.1, -35.9] | -0.678 [-0.863, -0.476] |
| course-broad-a-rattle | long_run | +10.9 [-3.1, +25.0] | +0.096 [+0.007, +0.186] |
| follow-mixed-a-practice | long_run | -51.6 [-65.6, -37.5] | -0.836 [-0.998, -0.662] |
| extended | parent | +4.7 [-7.8, +17.2] | +0.057 [-0.031, +0.155] |
| long_run | parent | -4.7 [-17.2, +6.2] | +0.005 [-0.098, +0.114] |
| follow-slim-a-fade | course-flight-a-rattle | +0.0 [-4.7, +4.7] | -0.041 [-0.097, +0.015] |
| event-reverse-a-plain | course-flight-a-rattle | -1.6 [-4.7, +0.0] | +0.024 [-0.058, +0.115] |
| follow-mixed-a-practice | course-flight-a-rattle | -3.1 [-7.8, +0.0] | -0.134 [-0.217, -0.057] |
| long_run | extended | -9.4 [-21.9, +3.1] | -0.052 [-0.128, +0.022] |
| course-broad-a-rattle | course-flight-a-rattle | +59.4 [+45.3, +73.4] | +0.797 [+0.618, +0.969] |

## Which sensors dominate each score?

Each reader received the same 16 random commands or the same first 16 or 64 commands from long_run. From each state, branches applied +0.7 and −0.7 to one motor for 40 ms with all others zero. The table gives shares of the absolute and squared differences between the two resulting sensor packets. Absolute differences weight direction. Squared differences set the scale of skill and magnitude error. Angles include sine and cosine. Hand coordinates measure target minus fingertip.

| History | Angle abs % | Angle sq % | Speed abs % | Speed sq % | Hand abs % | Hand sq % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random 16 | 8.094 | 0.600 | 87.324 | 99.207 | 4.583 | 0.193 |
| long_run 16 | 8.246 | 0.600 | 87.335 | 99.217 | 4.419 | 0.183 |
| long_run 64 | 8.491 | 0.601 | 87.208 | 99.226 | 4.302 | 0.172 |

Direction weights sign agreement by absolute true change and gives forecast ties half credit. Skill is one minus squared error divided by squared true effect. Gain is forecast RMS divided by true RMS. Magnitude error is the RMS difference of absolute coordinate effects divided by true RMS. Perfect predictions score 100% direction, unit skill and gain, and zero magnitude error. The ratios pool coordinates and motors over both arms.

## random 16 commands

| Checkpoint | Packet direction % | Skill | Gain | Hand direction % | Hand skill | Hand gain | Hand magnitude error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parent | 83.39 | +0.0711 | 0.120 | 70.75 | +0.0479 | 0.771 | 0.727 |
| extended | 85.83 | +0.0625 | 0.102 | 69.76 | +0.1602 | 0.623 | 0.717 |
| long_run | 81.96 | +0.0635 | 0.107 | 70.98 | +0.1037 | 0.671 | 0.684 |
| course-flight-a-rattle | 78.51 | +0.0444 | 0.081 | 64.17 | +0.0375 | 0.531 | 0.727 |
| course-twin-a-rattle | 77.04 | +0.0390 | 0.076 | 62.16 | +0.0062 | 0.457 | 0.743 |
| follow-slim-a-fade | 79.18 | +0.0464 | 0.078 | 62.60 | +0.0598 | 0.505 | 0.724 |
| event-reverse-a-plain | 81.45 | +0.0520 | 0.088 | 64.34 | +0.0658 | 0.552 | 0.711 |
| course-broad-a-rattle | 89.52 | +0.0672 | 0.111 | 71.70 | +0.0304 | 0.891 | 0.702 |
| follow-mixed-a-practice | 79.62 | +0.0461 | 0.075 | 60.84 | +0.0373 | 0.429 | 0.768 |

| Checkpoint | Subtract | Packet pp [95%] | Hand pp [95%] | Hand magnitude error [95%] |
| --- | ---: | ---: | ---: | ---: |
| course-flight-a-rattle | long_run | -3.4 [-8.3, +1.3] | -6.8 [-11.8, -1.8] | +0.043 [+0.002, +0.085] |
| course-twin-a-rattle | long_run | -4.9 [-8.8, -0.9] | -8.8 [-13.0, -4.7] | +0.059 [+0.026, +0.093] |
| follow-slim-a-fade | long_run | -2.8 [-7.2, +1.4] | -8.4 [-13.2, -3.5] | +0.040 [-0.001, +0.083] |
| event-reverse-a-plain | long_run | -0.5 [-4.5, +3.7] | -6.6 [-11.7, -1.6] | +0.027 [-0.013, +0.069] |
| course-broad-a-rattle | long_run | +7.6 [+4.0, +11.2] | +0.7 [-2.0, +3.4] | +0.017 [-0.026, +0.060] |
| follow-mixed-a-practice | long_run | -2.3 [-6.5, +1.8] | -10.1 [-15.1, -5.3] | +0.084 [+0.048, +0.121] |
| extended | parent | +2.4 [-1.4, +6.2] | -1.0 [-5.3, +3.8] | -0.010 [-0.044, +0.025] |
| long_run | parent | -1.4 [-5.9, +3.1] | +0.2 [-3.7, +4.6] | -0.042 [-0.086, +0.002] |
| follow-slim-a-fade | course-flight-a-rattle | +0.7 [-1.5, +2.6] | -1.6 [-4.2, +1.1] | -0.003 [-0.017, +0.011] |
| event-reverse-a-plain | course-flight-a-rattle | +2.9 [+0.1, +5.9] | +0.2 [-2.2, +2.5] | -0.016 [-0.034, +0.001] |
| follow-mixed-a-practice | course-flight-a-rattle | +1.1 [-1.5, +3.6] | -3.3 [-7.6, +0.7] | +0.041 [+0.019, +0.062] |
| long_run | extended | -3.9 [-8.0, +0.2] | +1.2 [-3.0, +5.5] | -0.033 [-0.063, -0.001] |
| course-broad-a-rattle | course-flight-a-rattle | +11.0 [+6.8, +15.3] | +7.5 [+2.6, +12.4] | -0.026 [-0.077, +0.023] |

## long_run 16 commands

| Checkpoint | Packet direction % | Skill | Gain | Hand direction % | Hand skill | Hand gain | Hand magnitude error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parent | 96.58 | +0.1200 | 0.147 | 75.16 | +0.1088 | 0.822 | 0.711 |
| extended | 97.07 | +0.1203 | 0.137 | 74.48 | +0.2388 | 0.715 | 0.676 |
| long_run | 97.83 | +0.1234 | 0.141 | 76.70 | +0.2258 | 0.787 | 0.674 |
| course-flight-a-rattle | 97.44 | +0.0999 | 0.115 | 69.92 | +0.1282 | 0.618 | 0.708 |
| course-twin-a-rattle | 97.34 | +0.0961 | 0.112 | 67.88 | +0.0989 | 0.605 | 0.724 |
| follow-slim-a-fade | 97.03 | +0.0936 | 0.108 | 68.43 | +0.1261 | 0.569 | 0.720 |
| event-reverse-a-plain | 96.80 | +0.1013 | 0.123 | 67.51 | +0.0962 | 0.675 | 0.714 |
| course-broad-a-rattle | 96.61 | +0.1038 | 0.141 | 75.33 | +0.0400 | 0.989 | 0.766 |
| follow-mixed-a-practice | 96.80 | +0.0915 | 0.106 | 62.36 | +0.0695 | 0.566 | 0.732 |

| Checkpoint | Subtract | Packet pp [95%] | Hand pp [95%] | Hand magnitude error [95%] |
| --- | ---: | ---: | ---: | ---: |
| course-flight-a-rattle | long_run | -0.4 [-1.6, +1.3] | -6.8 [-11.3, -2.2] | +0.033 [-0.003, +0.068] |
| course-twin-a-rattle | long_run | -0.5 [-1.4, +0.9] | -8.8 [-14.5, -3.3] | +0.050 [+0.013, +0.086] |
| follow-slim-a-fade | long_run | -0.8 [-2.1, +0.9] | -8.3 [-13.4, -3.4] | +0.046 [+0.013, +0.080] |
| event-reverse-a-plain | long_run | -1.0 [-2.5, +0.7] | -9.2 [-12.8, -5.5] | +0.040 [+0.000, +0.078] |
| course-broad-a-rattle | long_run | -1.2 [-3.5, +1.0] | -1.4 [-4.9, +2.2] | +0.092 [+0.048, +0.136] |
| follow-mixed-a-practice | long_run | -1.0 [-2.3, +0.7] | -14.3 [-19.5, -9.4] | +0.058 [+0.024, +0.092] |
| extended | parent | +0.5 [-1.1, +2.4] | -0.7 [-4.8, +3.1] | -0.035 [-0.073, +0.003] |
| long_run | parent | +1.3 [-0.3, +3.2] | +1.5 [-2.2, +5.3] | -0.037 [-0.088, +0.012] |
| follow-slim-a-fade | course-flight-a-rattle | -0.4 [-1.4, +0.6] | -1.5 [-4.1, +1.0] | +0.012 [-0.006, +0.032] |
| event-reverse-a-plain | course-flight-a-rattle | -0.6 [-1.5, -0.1] | -2.4 [-5.5, +0.5] | +0.006 [-0.017, +0.031] |
| follow-mixed-a-practice | course-flight-a-rattle | -0.6 [-1.6, +0.4] | -7.6 [-11.5, -3.9] | +0.024 [+0.002, +0.048] |
| long_run | extended | +0.8 [-0.1, +1.9] | +2.2 [-0.8, +5.8] | -0.002 [-0.031, +0.025] |
| course-broad-a-rattle | course-flight-a-rattle | -0.8 [-2.8, +0.9] | +5.4 [+0.1, +10.5] | +0.059 [+0.008, +0.109] |

## long_run 64 commands

| Checkpoint | Packet direction % | Skill | Gain | Hand direction % | Hand skill | Hand gain | Hand magnitude error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parent | 90.55 | +0.0961 | 0.138 | 74.26 | +0.0957 | 0.847 | 0.718 |
| extended | 93.54 | +0.0906 | 0.123 | 75.22 | +0.1609 | 0.741 | 0.704 |
| long_run | 97.13 | +0.1055 | 0.124 | 73.72 | +0.1177 | 0.733 | 0.710 |
| course-flight-a-rattle | 94.12 | +0.0850 | 0.099 | 61.34 | +0.0157 | 0.546 | 0.723 |
| course-twin-a-rattle | 93.45 | +0.0755 | 0.095 | 60.76 | -0.0020 | 0.537 | 0.733 |
| follow-slim-a-fade | 91.92 | +0.0797 | 0.092 | 63.14 | +0.0180 | 0.517 | 0.736 |
| event-reverse-a-plain | 94.50 | +0.0899 | 0.106 | 65.73 | +0.0325 | 0.626 | 0.692 |
| course-broad-a-rattle | 93.31 | +0.0958 | 0.136 | 78.10 | +0.1072 | 0.953 | 0.731 |
| follow-mixed-a-practice | 94.01 | +0.0814 | 0.092 | 60.19 | -0.0044 | 0.515 | 0.752 |

| Checkpoint | Subtract | Packet pp [95%] | Hand pp [95%] | Hand magnitude error [95%] |
| --- | ---: | ---: | ---: | ---: |
| course-flight-a-rattle | long_run | -3.0 [-5.2, -1.1] | -12.4 [-17.3, -7.4] | +0.013 [-0.028, +0.056] |
| course-twin-a-rattle | long_run | -3.7 [-5.4, -2.0] | -13.0 [-18.7, -7.3] | +0.023 [-0.019, +0.067] |
| follow-slim-a-fade | long_run | -5.2 [-7.3, -3.1] | -10.6 [-15.6, -5.9] | +0.026 [-0.012, +0.065] |
| event-reverse-a-plain | long_run | -2.6 [-4.6, -0.8] | -8.0 [-13.2, -2.7] | -0.018 [-0.056, +0.024] |
| course-broad-a-rattle | long_run | -3.8 [-6.9, -1.0] | +4.4 [-0.7, +9.3] | +0.021 [-0.036, +0.089] |
| follow-mixed-a-practice | long_run | -3.1 [-5.0, -1.2] | -13.5 [-18.9, -8.2] | +0.042 [+0.002, +0.083] |
| extended | parent | +3.0 [-0.1, +6.3] | +1.0 [-4.1, +5.9] | -0.015 [-0.055, +0.023] |
| long_run | parent | +6.6 [+3.3, +10.2] | -0.5 [-5.3, +4.4] | -0.009 [-0.060, +0.038] |
| follow-slim-a-fade | course-flight-a-rattle | -2.2 [-4.0, -0.4] | +1.8 [-1.6, +5.2] | +0.012 [-0.016, +0.040] |
| event-reverse-a-plain | course-flight-a-rattle | +0.4 [-1.0, +1.8] | +4.4 [+0.9, +7.9] | -0.031 [-0.065, +0.004] |
| follow-mixed-a-practice | course-flight-a-rattle | -0.1 [-1.8, +1.6] | -1.1 [-6.4, +3.9] | +0.028 [-0.004, +0.062] |
| long_run | extended | +3.6 [+1.3, +6.3] | -1.5 [-6.3, +3.7] | +0.006 [-0.030, +0.040] |
| course-broad-a-rattle | course-flight-a-rattle | -0.8 [-3.6, +1.8] | +16.8 [+11.4, +22.4] | +0.008 [-0.051, +0.074] |

## Checkpoints

Parent means long_changing-1241. Extended and long_run are separate continuations from that parent. The sensor readout comparison checks the weights and bias against long_run. A shared readout can receive different recurrent states. Extra checkpoints report their recorded source when available.

| Checkpoint | Training parent | Same sensor readout | SHA-256 |
| --- | ---: | ---: | ---: |
| parent | 5fd844488af353196c89246b30265d6aa203daf9f892fe113d95f87483e9b788 | no | 3e2a0978d286735acc7f251b209a43405ca508381b7a565a2937eaf7bc2d64d2 |
| extended | parent | no | 6c5140404c538731a01b68612859c1f9d76528b50e1ada9e47e3b6c957257c75 |
| long_run | parent | yes | d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012 |
| course-flight-a-rattle | long_run | yes | b591511f515cf5ede0c60e67a890971f9637b922f39663c2bc50b17ef1c9f94c |
| course-twin-a-rattle | long_run | yes | cc63f9a3e0ba96b3a55d98b838ae839edcb5efd52884b1be6433ddd3ff0e93f6 |
| follow-slim-a-fade | course-flight-a-rattle | yes | 54cb43100fe3b5ad4dce847c24c9ed55c83b5b804ec11f247e9f6dc88cbeb44f |
| event-reverse-a-plain | course-flight-a-rattle | yes | 0fbd9a682e711ae7138d73b72ed81b35bbc76787fd520b4b239d892fd4ae461d |
| course-broad-a-rattle | long_run | yes | 90eadfe9ad8ce20e21636744e09072329d37e82ef97484078ce3027d0259a3e6 |
| follow-mixed-a-practice | course-flight-a-rattle | yes | dc7fa5f7b1058656e67a7ae01a4a013307cee5970c52d5825878371b81162651 |

Target SHA-256 `1b802af4625aefaea3f5a475093bdec71a239bd924c1d6f8d2cea9b95347783a`. Record SHA-256 `a572cc77fce23fc96bb6e253f2af4922972cecca69705eb3f8596672d1241703`.

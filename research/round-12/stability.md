# Does more training change how often the controller fails?

[Design and limits](stability-design.md) · [Overview](README.md)

This post hoc check counts crashes and falls during each 20-second visit. Lower event counts and higher reward are desirable. A failure costs reward during recovery, so these measures are related. The archives cannot tell us the time to first failure or the longest uninterrupted flight.

Duration and Frequency each pair twelve training runs on eight starts per run. They reuse some networks on different starts. Each file comparison instead pairs twelve groups of eight starts for fixed weights from training seed 1240. We keep the four sets separate.

## Paired changes

We compare events per visit and reward for the raw drone, cartpole and quad at both delays. Primary reward covers all seven main bodies. The last column counts blocks with higher reward and more events, then lower reward and fewer events, on the three bodies. The descriptive 95% intervals resample whole paired blocks without adjustment for multiple comparisons.

| Study | Difference | Events per visit | Reward on three bodies | Primary reward | Both up / both down |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Duration](duration.md) | Long − Short | -0.307 [-0.573, -0.080] | 0.0238 [0.0060, 0.0442] | 0.0392 [0.0278, 0.0508] | 1 / 0 |
| [Duration](duration.md) | Long Mixed − Long | 0.201 [0.054, 0.345] | -0.0058 [-0.0206, 0.0089] | 0.0074 [-0.0041, 0.0206] | 2 / 0 |
| [Duration](duration.md) | Long Mixed − Short | -0.106 [-0.384, 0.153] | 0.0180 [-0.0020, 0.0385] | 0.0466 [0.0322, 0.0618] | 1 / 0 |
| [Duration](duration.md) | Long Visible − Long | -0.227 [-0.448, -0.003] | 0.0251 [0.0074, 0.0421] | 0.0256 [0.0185, 0.0329] | 1 / 0 |
| [Duration](duration.md) | Long Mixed − Long Visible | 0.429 [0.248, 0.635] | -0.0309 [-0.0504, -0.0126] | -0.0182 [-0.0289, -0.0069] | 2 / 0 |
| [Frequency](frequency.md) | Long − Short | -0.056 [-0.297, 0.182] | 0.0231 [-0.0004, 0.0472] | 0.0331 [0.0124, 0.0539] | 2 / 0 |
| [Frequency](frequency.md) | Long Mixed − Long | 0.090 [-0.073, 0.243] | -0.0043 [-0.0154, 0.0073] | 0.0031 [-0.0086, 0.0159] | 1 / 2 |
| [Frequency](frequency.md) | Long Mixed − Short | 0.035 [-0.189, 0.252] | 0.0188 [-0.0003, 0.0374] | 0.0362 [0.0175, 0.0543] | 2 / 0 |
| [Frequency](frequency.md) | Long Changing − Long Mixed | 0.108 [-0.016, 0.233] | -0.0214 [-0.0343, -0.0082] | -0.0260 [-0.0379, -0.0130] | 0 / 3 |
| [Duration files](duration-fixed.md) | Long Mixed − Long | 0.092 [-0.075, 0.260] | -0.0012 [-0.0159, 0.0142] | -0.0032 [-0.0133, 0.0071] | 1 / 2 |
| [Frequency files](frequency-fixed.md) | Long Changing − Long Mixed | -0.085 [-0.201, 0.024] | -0.0059 [-0.0163, 0.0043] | -0.0142 [-0.0229, -0.0052] | 0 / 4 |

## Observed events

Each body shows event totals at 0 / 40 ms across 96 starts. The last column counts visits with zero events out of 192 per body, in the same body order.

| Study | Controller | Raw drone | Cartpole | Quad | Total events | Event-free visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Duration](duration.md) | Short | 1010 / 1085 | 461 / 473 | 857 / 909 | 4795 | 0 / 5 / 0 |
| [Duration](duration.md) | Long | 1006 / 1091 | 387 / 387 | 846 / 901 | 4618 | 0 / 7 / 0 |
| [Duration](duration.md) | Long Mixed | 1039 / 1107 | 361 / 423 | 873 / 931 | 4734 | 0 / 4 / 0 |
| [Duration](duration.md) | Long Visible | 1003 / 1094 | 298 / 339 | 856 / 897 | 4487 | 0 / 16 / 0 |
| [Frequency](frequency.md) | Short | 969 / 1065 | 444 / 462 | 843 / 901 | 4684 | 0 / 3 / 0 |
| [Frequency](frequency.md) | Long | 1021 / 1093 | 359 / 397 | 872 / 910 | 4652 | 0 / 4 / 0 |
| [Frequency](frequency.md) | Long Mixed | 1049 / 1105 | 335 / 417 | 876 / 922 | 4704 | 0 / 7 / 0 |
| [Frequency](frequency.md) | Long Changing | 1019 / 1094 | 380 / 523 | 849 / 901 | 4766 | 0 / 4 / 0 |
| [Duration files](duration-fixed.md) | Long | 1008 / 1059 | 335 / 303 | 854 / 947 | 4506 | 0 / 17 / 0 |
| [Duration files](duration-fixed.md) | Long Mixed | 1048 / 1095 | 321 / 351 | 855 / 889 | 4559 | 0 / 6 / 0 |
| [Frequency files](frequency-fixed.md) | Long Mixed | 1064 / 1090 | 325 / 389 | 850 / 896 | 4614 | 0 / 7 / 0 |
| [Frequency files](frequency-fixed.md) | Long Changing | 1029 / 1078 | 318 / 429 | 843 / 868 | 4565 | 0 / 3 / 0 |

## Changes within each body

Across 576 matched visits per viewer file, **Long Mixed** recorded 4,559 events against 4,506 for **Long**. Combining both delays, the changes per visit were 0.396 [0.172, 0.609] for Raw drone, 0.177 [-0.240, 0.547] for Cartpole, -0.297 [-0.479, -0.120] for Quad.

Across 576 matched visits per viewer file, **Long Changing** recorded 4,565 events against 4,614 for **Long Mixed**. Combining both delays, the changes per visit were -0.245 [-0.375, -0.125] for Raw drone, 0.172 [-0.052, 0.411] for Cartpole, -0.182 [-0.307, -0.068] for Quad.

The same subtraction applies to events per visit and reward at each motor delay. Each row uses only the named body.

| Study | Difference | Body | Events at 0 ms | Reward at 0 ms | Events at 40 ms | Reward at 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Duration](duration.md) | Long − Short | Raw drone | -0.042 [-0.562, 0.552] | 0.0017 [-0.0209, 0.0223] | 0.062 [-0.333, 0.531] | -0.0040 [-0.0118, 0.0026] |
| [Duration](duration.md) | Long − Short | Cartpole | -0.771 [-1.854, 0.240] | 0.0678 [-0.0308, 0.1723] | -0.896 [-1.375, -0.396] | 0.0846 [0.0376, 0.1305] |
| [Duration](duration.md) | Long − Short | Quad | -0.115 [-0.281, 0.073] | 0.0022 [-0.0154, 0.0172] | -0.083 [-0.396, 0.219] | -0.0094 [-0.0267, 0.0102] |
| [Duration](duration.md) | Long Mixed − Long | Raw drone | 0.344 [-0.010, 0.698] | -0.0066 [-0.0222, 0.0092] | 0.167 [-0.062, 0.396] | 0.0030 [-0.0048, 0.0108] |
| [Duration](duration.md) | Long Mixed − Long | Cartpole | -0.271 [-0.812, 0.229] | 0.0230 [-0.0289, 0.0779] | 0.375 [-0.156, 0.938] | -0.0402 [-0.0955, 0.0134] |
| [Duration](duration.md) | Long Mixed − Long | Quad | 0.281 [0.083, 0.479] | -0.0057 [-0.0218, 0.0097] | 0.312 [0.062, 0.542] | -0.0083 [-0.0183, 0.0021] |
| [Duration](duration.md) | Long Mixed − Short | Raw drone | 0.302 [-0.188, 0.750] | -0.0049 [-0.0237, 0.0155] | 0.229 [-0.198, 0.677] | -0.0010 [-0.0079, 0.0066] |
| [Duration](duration.md) | Long Mixed − Short | Cartpole | -1.042 [-2.219, 0.031] | 0.0909 [-0.0157, 0.2064] | -0.521 [-0.917, -0.135] | 0.0444 [0.0042, 0.0854] |
| [Duration](duration.md) | Long Mixed − Short | Quad | 0.167 [-0.083, 0.469] | -0.0035 [-0.0210, 0.0130] | 0.229 [-0.104, 0.573] | -0.0177 [-0.0329, 0.0005] |
| [Duration](duration.md) | Long Visible − Long | Raw drone | -0.031 [-0.552, 0.479] | -0.0017 [-0.0233, 0.0199] | 0.031 [-0.229, 0.260] | 0.0011 [-0.0083, 0.0108] |
| [Duration](duration.md) | Long Visible − Long | Cartpole | -0.927 [-1.385, -0.510] | 0.0915 [0.0447, 0.1423] | -0.500 [-0.958, 0.052] | 0.0551 [-0.0001, 0.1001] |
| [Duration](duration.md) | Long Visible − Long | Quad | 0.104 [-0.167, 0.354] | -0.0019 [-0.0197, 0.0190] | -0.042 [-0.271, 0.208] | 0.0065 [-0.0070, 0.0184] |
| [Duration](duration.md) | Long Mixed − Long Visible | Raw drone | 0.375 [0.073, 0.688] | -0.0050 [-0.0172, 0.0067] | 0.135 [-0.094, 0.385] | 0.0020 [-0.0083, 0.0123] |
| [Duration](duration.md) | Long Mixed − Long Visible | Cartpole | 0.656 [0.021, 1.312] | -0.0685 [-0.1371, -0.0024] | 0.875 [0.385, 1.406] | -0.0953 [-0.1502, -0.0444] |
| [Duration](duration.md) | Long Mixed − Long Visible | Quad | 0.177 [-0.042, 0.417] | -0.0038 [-0.0186, 0.0108] | 0.354 [0.125, 0.583] | -0.0148 [-0.0306, 0.0006] |
| [Frequency](frequency.md) | Long − Short | Raw drone | 0.542 [-0.052, 1.229] | -0.0074 [-0.0262, 0.0081] | 0.292 [-0.229, 0.906] | -0.0024 [-0.0182, 0.0105] |
| [Frequency](frequency.md) | Long − Short | Cartpole | -0.885 [-1.948, 0.240] | 0.0800 [-0.0265, 0.1791] | -0.677 [-1.573, 0.198] | 0.0733 [-0.0083, 0.1564] |
| [Frequency](frequency.md) | Long − Short | Quad | 0.302 [0.021, 0.562] | -0.0042 [-0.0200, 0.0099] | 0.094 [-0.261, 0.479] | -0.0006 [-0.0205, 0.0210] |
| [Frequency](frequency.md) | Long Mixed − Long | Raw drone | 0.292 [-0.177, 0.750] | -0.0120 [-0.0298, 0.0049] | 0.125 [-0.260, 0.490] | -0.0042 [-0.0123, 0.0041] |
| [Frequency](frequency.md) | Long Mixed − Long | Cartpole | -0.250 [-0.708, 0.250] | 0.0260 [-0.0217, 0.0712] | 0.208 [-0.250, 0.677] | -0.0274 [-0.0723, 0.0141] |
| [Frequency](frequency.md) | Long Mixed − Long | Quad | 0.042 [-0.240, 0.312] | -0.0034 [-0.0182, 0.0097] | 0.125 [-0.229, 0.438] | -0.0048 [-0.0253, 0.0161] |
| [Frequency](frequency.md) | Long Mixed − Short | Raw drone | 0.833 [0.281, 1.333] | -0.0194 [-0.0379, -0.0019] | 0.417 [-0.115, 0.917] | -0.0066 [-0.0186, 0.0046] |
| [Frequency](frequency.md) | Long Mixed − Short | Cartpole | -1.135 [-1.979, -0.250] | 0.1060 [0.0208, 0.1880] | -0.469 [-1.125, 0.219] | 0.0458 [-0.0213, 0.1116] |
| [Frequency](frequency.md) | Long Mixed − Short | Quad | 0.344 [0.104, 0.573] | -0.0075 [-0.0283, 0.0120] | 0.219 [-0.115, 0.531] | -0.0054 [-0.0307, 0.0199] |
| [Frequency](frequency.md) | Long Changing − Long Mixed | Raw drone | -0.312 [-0.562, -0.073] | 0.0123 [-0.0005, 0.0260] | -0.115 [-0.365, 0.146] | 0.0030 [-0.0079, 0.0143] |
| [Frequency](frequency.md) | Long Changing − Long Mixed | Cartpole | 0.469 [-0.042, 0.958] | -0.0492 [-0.1002, 0.0033] | 1.104 [0.438, 1.781] | -0.1032 [-0.1718, -0.0364] |
| [Frequency](frequency.md) | Long Changing − Long Mixed | Quad | -0.281 [-0.479, -0.083] | 0.0041 [-0.0091, 0.0170] | -0.219 [-0.448, -0.010] | 0.0042 [-0.0061, 0.0146] |
| [Duration files](duration-fixed.md) | Long Mixed − Long | Raw drone | 0.417 [-0.031, 0.823] | 0.0007 [-0.0137, 0.0161] | 0.375 [0.062, 0.677] | -0.0019 [-0.0121, 0.0079] |
| [Duration files](duration-fixed.md) | Long Mixed − Long | Cartpole | -0.146 [-0.573, 0.260] | 0.0082 [-0.0341, 0.0518] | 0.500 [-0.031, 1.000] | -0.0544 [-0.1070, 0.0010] |
| [Duration files](duration-fixed.md) | Long Mixed − Long | Quad | 0.010 [-0.208, 0.229] | 0.0020 [-0.0155, 0.0215] | -0.604 [-0.823, -0.365] | 0.0379 [0.0229, 0.0547] |
| [Frequency files](frequency-fixed.md) | Long Changing − Long Mixed | Raw drone | -0.365 [-0.552, -0.156] | 0.0016 [-0.0082, 0.0121] | -0.125 [-0.323, 0.052] | -0.0055 [-0.0163, 0.0048] |
| [Frequency files](frequency-fixed.md) | Long Changing − Long Mixed | Cartpole | -0.073 [-0.292, 0.156] | 0.0084 [-0.0150, 0.0291] | 0.417 [0.042, 0.802] | -0.0448 [-0.0883, -0.0029] |
| [Frequency files](frequency-fixed.md) | Long Changing − Long Mixed | Quad | -0.073 [-0.302, 0.167] | -0.0013 [-0.0170, 0.0146] | -0.292 [-0.458, -0.115] | 0.0064 [-0.0060, 0.0205] |

## Checking the first eight starts

The first Duration block is already included above. Short at seed 1240 is `r12-joint` in the viewer. Counts here combine both delays. The three rows compare specific files on the same starts and cannot establish a training trend or a cause such as forgetting.

| Controller | Raw drone | Cartpole | Quad | Total events | Primary reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 167 | 70 | 142 | 379 | 0.2679 |
| Long | 166 | 57 | 148 | 371 | 0.3125 |
| Long Mixed | 182 | 61 | 147 | 390 | 0.3024 |

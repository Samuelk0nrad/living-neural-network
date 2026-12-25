# Can memory help when a goal changes again?

[Overview](README.md) · [Study design](volatility-design.md) · [Earlier goal study](utility-design.md)

The Single and Hazard curricula have the same expected number of hidden goal changes and the same marginal probability at each moment. Single guarantees one change in eligible lives. Hazard allows none or several. Neither controller sees a change flag. Each has the same twelve parent networks. Fixed, Changing and the original Parent are context.

## Planned contrasts

Hazard minus Single on the same starts. Reward covers four seconds from the assessment boundary with memory intact. Repeated changes the goal at 5 and 10 seconds. Stable holds it fixed. A failed superiority test cannot establish preservation.

| Scenario | Difference [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Repeated | -0.0223 [-0.0390, -0.0038] | 4/12 | 0.92700 | no |
| Stable | 0.0075 [-0.0073, 0.0225] | 7/12 | 0.77441 | no |

## Hidden goals

Early reverses the goal after 1.6 seconds. Other assessments start at 10 seconds. Redraw and Repeated end with the same change to the same new goal. Repeated has a prior change at 5 seconds and can reach a different state. Settled also changes at 5 seconds, then stays fixed.

| Practice | Early | Stable | Reversal | Redraw | Settled | Repeated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.0713 | 0.4182 | -0.0224 | 0.2624 | 0.3901 | 0.2719 |
| Fixed | 0.2440 | 0.8261 | 0.1182 | 0.4397 | 0.8172 | 0.4577 |
| Changing | 0.4284 | 0.7545 | 0.3738 | 0.5566 | 0.7486 | 0.5486 |
| Single | 0.4060 | 0.7994 | 0.3335 | 0.5383 | 0.7875 | 0.5511 |
| Hazard | 0.3782 | 0.8068 | 0.3035 | 0.5377 | 0.7993 | 0.5288 |

## Is it useful to remember?

Erase only the recurrent tensor immediately before the first post-event feedback. The previous packet, issued command, body and random stream remain the same. Positive differences favor normal memory. Erasing can remove information about mechanics as well as an obsolete goal. There is no such reset during ordinary use.

| Practice | Scenario | First 2 s | Next 2 s | Whole 4 s | Erased | Intact − erased [95% interval] | 0 ms difference | 40 ms difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | Early | -0.0879 | 0.2305 | 0.0713 | 0.1136 | -0.0423 [-0.0639, -0.0203] | -0.0486 | -0.0359 |
| Parent | Stable | 0.4216 | 0.4147 | 0.4182 | 0.3481 | 0.0701 [0.0551, 0.0863] | 0.0810 | 0.0592 |
| Parent | Reversal | -0.2098 | 0.1650 | -0.0224 | 0.0345 | -0.0569 [-0.0875, -0.0257] | -0.0605 | -0.0533 |
| Parent | Redraw | 0.1309 | 0.3939 | 0.2624 | 0.2474 | 0.0150 [-0.0153, 0.0450] | 0.0291 | 0.0009 |
| Parent | Settled | 0.3826 | 0.3976 | 0.3901 | 0.3184 | 0.0717 [0.0448, 0.0982] | 0.0639 | 0.0795 |
| Parent | Repeated | 0.1369 | 0.4070 | 0.2719 | 0.2498 | 0.0221 [-0.0003, 0.0452] | 0.0125 | 0.0317 |
| Fixed | Early | -0.1436 | 0.6316 | 0.2440 | 0.3270 | -0.0829 [-0.1170, -0.0483] | -0.1138 | -0.0521 |
| Fixed | Stable | 0.8264 | 0.8259 | 0.8261 | 0.7548 | 0.0713 [0.0590, 0.0836] | 0.0603 | 0.0823 |
| Fixed | Reversal | -0.2842 | 0.5206 | 0.1182 | 0.3056 | -0.1874 [-0.2262, -0.1425] | -0.2375 | -0.1374 |
| Fixed | Redraw | 0.1795 | 0.6999 | 0.4397 | 0.4849 | -0.0452 [-0.0770, -0.0103] | -0.0639 | -0.0264 |
| Fixed | Settled | 0.8155 | 0.8188 | 0.8172 | 0.7456 | 0.0716 [0.0549, 0.0870] | 0.0632 | 0.0799 |
| Fixed | Repeated | 0.1940 | 0.7213 | 0.4577 | 0.4876 | -0.0299 [-0.0680, 0.0071] | -0.0535 | -0.0064 |
| Changing | Early | 0.1400 | 0.7169 | 0.4284 | 0.2988 | 0.1296 [0.1015, 0.1555] | 0.1370 | 0.1222 |
| Changing | Stable | 0.7565 | 0.7524 | 0.7545 | 0.6545 | 0.0999 [0.0837, 0.1166] | 0.0902 | 0.1096 |
| Changing | Reversal | 0.0627 | 0.6849 | 0.3738 | 0.2759 | 0.0980 [0.0657, 0.1275] | 0.0895 | 0.1064 |
| Changing | Redraw | 0.3615 | 0.7518 | 0.5566 | 0.4617 | 0.0950 [0.0719, 0.1170] | 0.0876 | 0.1023 |
| Changing | Settled | 0.7477 | 0.7495 | 0.7486 | 0.6523 | 0.0963 [0.0790, 0.1154] | 0.1028 | 0.0898 |
| Changing | Repeated | 0.3527 | 0.7444 | 0.5486 | 0.4620 | 0.0866 [0.0622, 0.1083] | 0.0984 | 0.0748 |
| Single | Early | 0.0805 | 0.7316 | 0.4060 | 0.3195 | 0.0865 [0.0666, 0.1062] | 0.0793 | 0.0938 |
| Single | Stable | 0.7979 | 0.8008 | 0.7994 | 0.7078 | 0.0916 [0.0807, 0.1023] | 0.0877 | 0.0954 |
| Single | Reversal | -0.0285 | 0.6956 | 0.3335 | 0.3004 | 0.0332 [0.0096, 0.0543] | 0.0161 | 0.0502 |
| Single | Redraw | 0.3189 | 0.7576 | 0.5383 | 0.4731 | 0.0652 [0.0449, 0.0857] | 0.0575 | 0.0729 |
| Single | Settled | 0.7905 | 0.7845 | 0.7875 | 0.7076 | 0.0799 [0.0680, 0.0925] | 0.0675 | 0.0924 |
| Single | Repeated | 0.3326 | 0.7697 | 0.5511 | 0.4763 | 0.0749 [0.0541, 0.0984] | 0.0569 | 0.0928 |
| Hazard | Early | 0.0289 | 0.7275 | 0.3782 | 0.3224 | 0.0558 [0.0295, 0.0838] | 0.0454 | 0.0662 |
| Hazard | Stable | 0.8077 | 0.8059 | 0.8068 | 0.7250 | 0.0818 [0.0703, 0.0933] | 0.0684 | 0.0953 |
| Hazard | Reversal | -0.0756 | 0.6826 | 0.3035 | 0.2887 | 0.0148 [-0.0217, 0.0492] | -0.0023 | 0.0319 |
| Hazard | Redraw | 0.3022 | 0.7733 | 0.5377 | 0.4711 | 0.0666 [0.0477, 0.0844] | 0.0512 | 0.0820 |
| Hazard | Settled | 0.7991 | 0.7995 | 0.7993 | 0.7233 | 0.0760 [0.0583, 0.0939] | 0.0721 | 0.0799 |
| Hazard | Repeated | 0.2999 | 0.7577 | 0.5288 | 0.4829 | 0.0459 [0.0254, 0.0667] | 0.0423 | 0.0496 |

## How sensitive are the differences to the physical family?

Four-second reward with normal memory, Hazard minus Single. The final column is the held-out family.

| Scenario | Paired mean [95% interval] | Slide | Lattice | Rotors | Contact | Cable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | -0.0278 [-0.0409, -0.0121] | -0.0214 | -0.0377 | -0.0079 | -0.0419 | -0.0303 |
| Stable | 0.0075 [-0.0073, 0.0225] | 0.0119 | 0.0047 | 0.0110 | 0.0129 | -0.0033 |
| Reversal | -0.0300 [-0.0567, -0.0020] | 0.0040 | -0.0388 | -0.0274 | -0.0262 | -0.0615 |
| Redraw | -0.0005 [-0.0247, 0.0205] | -0.0028 | 0.0137 | 0.0101 | -0.0133 | -0.0103 |
| Settled | 0.0118 [0.0007, 0.0220] | 0.0153 | 0.0033 | 0.0204 | -0.0012 | 0.0210 |
| Repeated | -0.0223 [-0.0390, -0.0038] | -0.0359 | 0.0007 | -0.0495 | -0.0306 | 0.0036 |

## Native control

Each controller receives a fresh reading every 40 ms on every body. The last column lists ordinary and delayed failures separately. Native control is descriptive.

| Practice | Reward | 0 ms | 40 ms | Additional bodies | Failures, 0 / 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.2490 | 0.2713 | 0.2267 | -0.0014 | Raw drone 1012 / 1104, Cartpole 440 / 471, Quad 854 / 917 |
| Fixed | 0.2149 | 0.2357 | 0.1940 | -0.0713 | Raw drone 1009 / 1082, Cartpole 510 / 554, Quad 847 / 906 |
| Changing | 0.2276 | 0.2562 | 0.1989 | -0.0229 | Raw drone 1004 / 1074, Cartpole 435 / 526, Quad 810 / 902 |
| Single | 0.2041 | 0.2293 | 0.1788 | -0.0173 | Raw drone 1004 / 1091, Cartpole 485 / 582, Quad 824 / 905 |
| Hazard | 0.2131 | 0.2326 | 0.1937 | -0.0032 | Raw drone 999 / 1100, Cartpole 476 / 560, Quad 845 / 896 |

The paired native difference was 0.0091 [-0.0006, 0.0200]. Intervals outside the two planned tests are descriptive.

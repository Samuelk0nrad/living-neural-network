# Does the network need fresh random inputs to control different motors?

[Protocol](motor-noise-design.md) · [One shared controller](architecture.md) · [Overview](README.md)

Each wire normally receives a fresh independent random value every 80 ms. The same network gets a real reading and acts every 40 ms in every condition. Each row changes only the random input, with fixed weights throughout. The values describe whole 20-second visits at 0 and 40 ms motor lag.

Changes compare the same trained file with its usual 80 ms draws. Intervals resample the twelve paired training blocks. Wins count blocks with higher mean reward on the seven main bodies. The four additional bodies have a separate score. These comparisons are exploratory.

## Direct

| Input | Main | 0 ms | 40 ms | Main change [95% interval] | Wins | Other four | Other change [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 0.1334 | 0.1528 | 0.1140 | 0.0000 [0.0000, 0.0000] | 0 | -0.0856 | 0.0000 [0.0000, 0.0000] |
| 40 ms | 0.1294 | 0.1514 | 0.1073 | -0.0040 [-0.0155, 0.0075] | 5 | -0.0944 | -0.0088 [-0.0290, 0.0103] |
| 160 ms | 0.1279 | 0.1440 | 0.1117 | -0.0055 [-0.0183, 0.0062] | 7 | -0.0865 | -0.0009 [-0.0191, 0.0134] |
| Fixed by wire | 0.1271 | 0.1533 | 0.1010 | -0.0062 [-0.0194, 0.0078] | 4 | -0.0917 | -0.0061 [-0.0205, 0.0081] |
| Zero | -0.3189 | -0.3033 | -0.3344 | -0.4522 [-0.4979, -0.4000] | 0 | -0.3846 | -0.2991 [-0.3381, -0.2561] |
| Shared at 80 ms | -0.3149 | -0.3025 | -0.3272 | -0.4482 [-0.4926, -0.3942] | 0 | -0.3703 | -0.2848 [-0.3220, -0.2445] |

### Does it still drive the motors differently?

Here all eleven bodies are grouped by motor count. Spread measures the largest minus the smallest output at the same instant, averaged across time and visits on multi-motor bodies. Peak is the largest such gap observed anywhere on them. Shared must reproduce the usual schedule on single-motor bodies.

| Input | One motor | Change [95% interval] | Multiple motors | Change [95% interval] | Spread | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | -0.2970 | 0.0000 [0.0000, 0.0000] | 0.1853 | 0.0000 [0.0000, 0.0000] | 0.725101 | 1.999981 |
| 40 ms | -0.3218 | -0.0248 [-0.0454, -0.0058] | 0.1867 | 0.0014 [-0.0096, 0.0127] | 0.725486 | 1.999981 |
| 160 ms | -0.3050 | -0.0080 [-0.0195, 0.0023] | 0.1830 | -0.0023 [-0.0152, 0.0089] | 0.722732 | 1.999990 |
| Fixed by wire | -0.3057 | -0.0087 [-0.0228, 0.0046] | 0.1800 | -0.0053 [-0.0180, 0.0085] | 0.719754 | 1.999967 |
| Zero | -0.3089 | -0.0119 [-0.0293, 0.0063] | -0.3555 | -0.5408 [-0.5895, -0.4821] | 0.091852 | 1.999835 |
| Shared at 80 ms | -0.2970 | 0.0000 [0.0000, 0.0000] | -0.3493 | -0.5346 [-0.5856, -0.4733] | 0.090888 | 1.999726 |

### Activity on the seven main bodies

Early estimates the first five seconds from 80 ms averages. Late covers the last ten. Failures are events per visit. Power is the mean squared motor command. Revision measures the average absolute change from the first command to the second within an 80 ms cycle.

| Input | Early | Late | Failures | Power | Revision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 0.0298 | 0.1695 | 4.0573 | 0.3630 | 0.3307 |
| 40 ms | 0.0280 | 0.1662 | 4.0900 | 0.3665 | 0.3329 |
| 160 ms | 0.0189 | 0.1684 | 4.0885 | 0.3638 | 0.3278 |
| Fixed by wire | 0.0185 | 0.1670 | 4.0915 | 0.3630 | 0.3273 |
| Zero | -0.2845 | -0.3365 | 3.3341 | 0.3784 | 0.3076 |
| Shared at 80 ms | -0.2838 | -0.3305 | 3.3058 | 0.3851 | 0.3130 |

| Body | 80 ms | 40 ms | 160 ms | Fixed by wire | Zero | Shared at 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.5557 | 0.5397 | 0.5367 | 0.5507 | -0.2162 | -0.2123 |
| Arm | 0.2973 | 0.2735 | 0.2890 | 0.2970 | -0.3667 | -0.3674 |
| Raw drone | -0.8457 | -0.8478 | -0.8454 | -0.8466 | -0.7351 | -0.7313 |
| Cartpole | 0.2546 | 0.2264 | 0.2474 | 0.2298 | 0.2473 | 0.2546 |
| Tracker | 0.7742 | 0.7830 | 0.7728 | 0.7748 | -0.0708 | -0.0721 |
| Quad | -0.4725 | -0.4697 | -0.4829 | -0.4771 | -0.4012 | -0.4021 |
| Rover | 0.3701 | 0.4005 | 0.3774 | 0.3614 | -0.6893 | -0.6734 |
| Tray | 0.0496 | 0.0606 | 0.0652 | 0.0404 | -0.5838 | -0.5697 |
| Crane | -0.6647 | -0.7017 | -0.6658 | -0.6619 | -0.6823 | -0.6647 |
| Tanks | 0.7535 | 0.7538 | 0.7510 | 0.7395 | 0.2192 | 0.2339 |
| Wheel | -0.4807 | -0.4901 | -0.4965 | -0.4849 | -0.4917 | -0.4807 |

## Physics first

| Input | Main | 0 ms | 40 ms | Main change [95% interval] | Wins | Other four | Other change [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 0.2527 | 0.2647 | 0.2408 | 0.0000 [0.0000, 0.0000] | 0 | 0.0426 | 0.0000 [0.0000, 0.0000] |
| 40 ms | 0.2478 | 0.2604 | 0.2352 | -0.0050 [-0.0148, 0.0062] | 5 | 0.0397 | -0.0029 [-0.0150, 0.0103] |
| 160 ms | 0.2510 | 0.2734 | 0.2287 | -0.0017 [-0.0120, 0.0081] | 7 | 0.0427 | 0.0001 [-0.0100, 0.0116] |
| Fixed by wire | 0.2471 | 0.2673 | 0.2268 | -0.0057 [-0.0178, 0.0062] | 6 | 0.0325 | -0.0101 [-0.0235, 0.0018] |
| Zero | -0.2369 | -0.2228 | -0.2511 | -0.4897 [-0.5163, -0.4634] | 0 | -0.3567 | -0.3992 [-0.4280, -0.3701] |
| Shared at 80 ms | -0.2363 | -0.2228 | -0.2499 | -0.4891 [-0.5157, -0.4633] | 0 | -0.3521 | -0.3947 [-0.4240, -0.3672] |

### Does it still drive the motors differently?

Here all eleven bodies are grouped by motor count. Spread measures the largest minus the smallest output at the same instant, averaged across time and visits on multi-motor bodies. Peak is the largest such gap observed anywhere on them. Shared must reproduce the usual schedule on single-motor bodies.

| Input | One motor | Change [95% interval] | Multiple motors | Change [95% interval] | Spread | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | -0.2163 | 0.0000 [0.0000, 0.0000] | 0.3236 | 0.0000 [0.0000, 0.0000] | 0.602608 | 1.999998 |
| 40 ms | -0.2189 | -0.0025 [-0.0196, 0.0153] | 0.3187 | -0.0048 [-0.0117, 0.0025] | 0.604839 | 1.999995 |
| 160 ms | -0.2180 | -0.0017 [-0.0137, 0.0117] | 0.3228 | -0.0008 [-0.0117, 0.0082] | 0.601450 | 1.999999 |
| Fixed by wire | -0.2231 | -0.0067 [-0.0256, 0.0083] | 0.3161 | -0.0075 [-0.0189, 0.0034] | 0.592788 | 1.999998 |
| Zero | -0.2209 | -0.0045 [-0.0213, 0.0141] | -0.3028 | -0.6264 [-0.6433, -0.6107] | 0.072984 | 1.999509 |
| Shared at 80 ms | -0.2163 | 0.0000 [0.0000, 0.0000] | -0.3017 | -0.6253 [-0.6397, -0.6118] | 0.070788 | 1.999387 |

### Activity on the seven main bodies

Early estimates the first five seconds from 80 ms averages. Late covers the last ten. Failures are events per visit. Power is the mean squared motor command. Revision measures the average absolute change from the first command to the second within an 80 ms cycle.

| Input | Early | Late | Failures | Power | Revision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 0.1540 | 0.2930 | 3.5536 | 0.3127 | 0.2474 |
| 40 ms | 0.1564 | 0.2842 | 3.5089 | 0.3161 | 0.2523 |
| 160 ms | 0.1587 | 0.2859 | 3.5260 | 0.3129 | 0.2440 |
| Fixed by wire | 0.1550 | 0.2820 | 3.5424 | 0.3131 | 0.2362 |
| Zero | -0.1993 | -0.2601 | 2.6719 | 0.3803 | 0.2946 |
| Shared at 80 ms | -0.1989 | -0.2551 | 2.6466 | 0.3828 | 0.3002 |

| Body | 80 ms | 40 ms | 160 ms | Fixed by wire | Zero | Shared at 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7236 | 0.7408 | 0.7398 | 0.7067 | -0.0104 | -0.0157 |
| Arm | 0.3967 | 0.3449 | 0.3675 | 0.3810 | -0.3662 | -0.3678 |
| Raw drone | -0.8240 | -0.8186 | -0.8205 | -0.8203 | -0.6786 | -0.6775 |
| Cartpole | 0.4767 | 0.4785 | 0.4809 | 0.4622 | 0.4750 | 0.4767 |
| Tracker | 0.8484 | 0.8505 | 0.8484 | 0.8378 | -0.0401 | -0.0391 |
| Quad | -0.4668 | -0.4679 | -0.4711 | -0.4607 | -0.3761 | -0.3693 |
| Rover | 0.6146 | 0.6063 | 0.6123 | 0.6227 | -0.6621 | -0.6617 |
| Tray | 0.4935 | 0.4936 | 0.5059 | 0.4675 | -0.5416 | -0.5383 |
| Crane | -0.6216 | -0.6294 | -0.6346 | -0.6172 | -0.6327 | -0.6216 |
| Tanks | 0.8025 | 0.8001 | 0.7998 | 0.7941 | 0.2525 | 0.2554 |
| Wheel | -0.5041 | -0.5057 | -0.5004 | -0.5143 | -0.5049 | -0.5041 |

## Mixed

| Input | Main | 0 ms | 40 ms | Main change [95% interval] | Wins | Other four | Other change [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 0.2616 | 0.2848 | 0.2383 | 0.0000 [0.0000, 0.0000] | 0 | 0.0367 | 0.0000 [0.0000, 0.0000] |
| 40 ms | 0.2670 | 0.2892 | 0.2447 | 0.0054 [-0.0034, 0.0133] | 9 | 0.0320 | -0.0048 [-0.0213, 0.0126] |
| 160 ms | 0.2681 | 0.2910 | 0.2453 | 0.0066 [-0.0010, 0.0149] | 7 | 0.0323 | -0.0044 [-0.0153, 0.0064] |
| Fixed by wire | 0.2541 | 0.2729 | 0.2353 | -0.0075 [-0.0174, 0.0015] | 5 | 0.0281 | -0.0086 [-0.0204, 0.0029] |
| Zero | -0.2316 | -0.2150 | -0.2482 | -0.4932 [-0.5197, -0.4667] | 0 | -0.3627 | -0.3994 [-0.4311, -0.3691] |
| Shared at 80 ms | -0.2270 | -0.2052 | -0.2488 | -0.4886 [-0.5160, -0.4606] | 0 | -0.3624 | -0.3991 [-0.4291, -0.3725] |

### Does it still drive the motors differently?

Here all eleven bodies are grouped by motor count. Spread measures the largest minus the smallest output at the same instant, averaged across time and visits on multi-motor bodies. Peak is the largest such gap observed anywhere on them. Shared must reproduce the usual schedule on single-motor bodies.

| Input | One motor | Change [95% interval] | Multiple motors | Change [95% interval] | Spread | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 ms | -0.2318 | 0.0000 [0.0000, 0.0000] | 0.3342 | 0.0000 [0.0000, 0.0000] | 0.588886 | 1.999995 |
| 40 ms | -0.2210 | 0.0108 [-0.0076, 0.0310] | 0.3325 | -0.0017 [-0.0097, 0.0063] | 0.594167 | 1.999993 |
| 160 ms | -0.2226 | 0.0092 [-0.0058, 0.0260] | 0.3343 | 0.0001 [-0.0085, 0.0083] | 0.583351 | 1.999994 |
| Fixed by wire | -0.2323 | -0.0005 [-0.0175, 0.0159] | 0.3235 | -0.0107 [-0.0218, -0.0010] | 0.576799 | 1.999999 |
| Zero | -0.2292 | 0.0026 [-0.0159, 0.0197] | -0.2980 | -0.6322 [-0.6491, -0.6125] | 0.082337 | 1.999793 |
| Shared at 80 ms | -0.2318 | 0.0000 [0.0000, 0.0000] | -0.2929 | -0.6271 [-0.6469, -0.6055] | 0.082653 | 1.999377 |

### Activity on the seven main bodies

Early estimates the first five seconds from 80 ms averages. Late covers the last ten. Failures are events per visit. Power is the mean squared motor command. Revision measures the average absolute change from the first command to the second within an 80 ms cycle.

| Input | Early | Late | Failures | Power | Revision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms | 0.1709 | 0.2914 | 3.5841 | 0.3126 | 0.2406 |
| 40 ms | 0.1649 | 0.3027 | 3.5454 | 0.3110 | 0.2480 |
| 160 ms | 0.1743 | 0.3025 | 3.5417 | 0.3093 | 0.2335 |
| Fixed by wire | 0.1691 | 0.2841 | 3.5871 | 0.3136 | 0.2265 |
| Zero | -0.1846 | -0.2549 | 2.6882 | 0.4250 | 0.2875 |
| Shared at 80 ms | -0.1803 | -0.2520 | 2.6912 | 0.4270 | 0.2952 |

| Body | 80 ms | 40 ms | 160 ms | Fixed by wire | Zero | Shared at 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7514 | 0.7472 | 0.7523 | 0.7412 | -0.0393 | -0.0090 |
| Arm | 0.3921 | 0.4228 | 0.4070 | 0.3926 | -0.3419 | -0.3310 |
| Raw drone | -0.8231 | -0.8291 | -0.8248 | -0.8286 | -0.6614 | -0.6533 |
| Cartpole | 0.4793 | 0.5103 | 0.5156 | 0.4754 | 0.5068 | 0.4793 |
| Tracker | 0.8596 | 0.8622 | 0.8600 | 0.8493 | -0.0396 | -0.0381 |
| Quad | -0.4669 | -0.4671 | -0.4701 | -0.4651 | -0.3839 | -0.3755 |
| Rover | 0.6386 | 0.6225 | 0.6370 | 0.6138 | -0.6619 | -0.6615 |
| Tray | 0.5083 | 0.4888 | 0.5030 | 0.4872 | -0.5176 | -0.5387 |
| Crane | -0.6698 | -0.6740 | -0.6855 | -0.6622 | -0.6960 | -0.6698 |
| Tanks | 0.8134 | 0.8125 | 0.8098 | 0.7976 | 0.2615 | 0.2638 |
| Wheel | -0.5050 | -0.4994 | -0.4980 | -0.5102 | -0.4986 | -0.5050 |

# What does changing physical practice teach the network?

[Training plan](coverage-design.md) · [Zero and expert controls](anchors-design.md) · [Independent simulator](coverage-transfer.md) · [Overview](README.md)

The same 101,640 parameters drive every body. Each continuation gets 5,242,880 ticks per fit. Long Changing is the untouched parent. Familiar repeats prior practice. Fresh replaces half of it with coupled force and torque. Continuous carries state and physics over four windows. Clear removes only recurrent state at those boundaries. Lag includes motor latency in the longer experience. Focus spends all the practice on these rigs with latency.

## Registered comparisons

Eight held-out starts in each of twelve paired training blocks. Intervals use block resampling. Adjusted p uses Holm correction across these four tests. The planar drone shares its physical family and kinds of readings with training. The four-rotor drone tests substantially different mechanics and sensors.

| Measure | Comparison | Gain [95% interval] | Wins | Adjusted p | Passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planar reward at both delays | Fresh − Familiar | 0.0993 [0.0808, 0.1232] | 12/12 | 0.000977 | Yes |
| Fraction of clear planar visits at 0 ms | Continuous − Fresh | 0.0417 [0.0104, 0.0729] | 4/12 | 0.062500 | No |
| Planar reward at 40 ms | Lag − Continuous | 0.0708 [0.0426, 0.1016] | 11/12 | 0.006348 | Yes |
| Mean reward on six other bodies | Lag − Focus | 0.3044 [0.2694, 0.3367] | 12/12 | 0.000977 | Yes |

## Are older skills intact?

Main gives equal weight to all seven main bodies. Other six excludes the planar drone. Additional covers four further bodies. Hidden goal measures the ten seconds after reversal. Stale scores the same goal with the previous feedback signal.

| File family | Main | Planar | Other six | Quad | Additional | Hidden goal | Stale |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0426 | -0.8659 | 0.1940 | -0.5090 | -0.3774 | 0.4704 | -0.5448 |
| Long Changing | 0.2605 | -0.8275 | 0.4419 | -0.4649 | 0.0320 | 0.5646 | -0.5607 |
| Familiar | 0.2378 | -0.8373 | 0.4169 | -0.4745 | -0.0018 | 0.5617 | -0.5596 |
| Fresh | 0.1845 | -0.7380 | 0.3382 | -0.4392 | -0.0992 | 0.4844 | -0.5338 |
| Continuous | 0.2097 | -0.6620 | 0.3550 | -0.4033 | -0.0764 | 0.2856 | -0.4999 |
| Clear | 0.1998 | -0.7752 | 0.3623 | -0.4191 | -0.1213 | 0.4611 | -0.5468 |
| Lag | 0.2084 | -0.6493 | 0.3514 | -0.3924 | -0.0481 | 0.3007 | -0.5046 |
| Focus | -0.0161 | -0.3946 | 0.0470 | -0.4064 | -0.1704 | -0.2923 | -0.3690 |

The separate protected checks compare with Rank. They do not measure forgetting relative to Long Changing. The table after them compares directly to the parent.

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Parent | yes | none | none |
| Familiar | yes | none | none |
| Fresh | yes | none | none |
| Continuous | no | none | Rover, Reversal, Late |
| Clear | no | none | Rover |
| Lag | no | none | Rover, Reversal, Late |
| Focus | no | none | Polar, Rover, Ring, Feedback, Reversal, Moving, Moving benefit, Early, Late |

| Difference | Planar | Other six | Quad | Hidden goal | Additional |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar − parent | -0.0098 [-0.0211, -0.0000] | -0.0249 [-0.0398, -0.0105] | -0.0096 [-0.0184, -0.0006] | -0.0028 [-0.0316, 0.0256] | -0.0338 [-0.0691, -0.0014] |
| Fresh − parent | 0.0895 [0.0757, 0.1047] | -0.1036 [-0.1278, -0.0805] | 0.0257 [0.0129, 0.0367] | -0.0802 [-0.1202, -0.0367] | -0.1312 [-0.1960, -0.0706] |
| Continuous − parent | 0.1655 [0.1410, 0.1917] | -0.0868 [-0.1058, -0.0635] | 0.0616 [0.0436, 0.0764] | -0.2789 [-0.3754, -0.1960] | -0.1084 [-0.1757, -0.0417] |
| Clear − parent | 0.0524 [0.0371, 0.0682] | -0.0795 [-0.0947, -0.0639] | 0.0458 [0.0304, 0.0621] | -0.1035 [-0.1457, -0.0646] | -0.1533 [-0.2007, -0.1005] |
| Lag − parent | 0.1782 [0.1453, 0.2118] | -0.0905 [-0.1153, -0.0657] | 0.0725 [0.0587, 0.0859] | -0.2638 [-0.3630, -0.1695] | -0.0801 [-0.1370, -0.0255] |
| Focus − parent | 0.4329 [0.3350, 0.5240] | -0.3949 [-0.4261, -0.3615] | 0.0584 [0.0326, 0.0836] | -0.8569 [-0.9093, -0.8085] | -0.2024 [-0.2614, -0.1405] |

## Did carrying the recurrent state matter?

Continuous minus Clear starts with identical physical draws. Clearing the state can change the next command and every later physical observation. The contrast is descriptive.

| Measure | Difference [95% interval] | Wins |
| --- | ---: | ---: |
| Planar | 0.1132 [0.0861, 0.1392] | 12/12 |
| Now | 0.1910 [0.1382, 0.2407] | 12/12 |
| Late | 0.0353 [0.0195, 0.0513] | 10/12 |
| Clear0 | 0.0417 [0.0104, 0.0729] | 4/12 |
| Clear40 | 0.0000 [0.0000, 0.0000] | 0/12 |
| Other | -0.0073 [-0.0244, 0.0108] | 5/12 |
| Quad | 0.0158 [-0.0009, 0.0300] | 9/12 |
| Reversal | -0.1755 [-0.2684, -0.0951] | 1/12 |
| Main | 0.0099 [-0.0050, 0.0246] | 7/12 |
| Additional | 0.0449 [-0.0075, 0.0954] | 8/12 |

## Individual bodies and motor delays

Each pair below shows **0 / 40 ms**. There are 96 visits per delay and method on each body. Clear visits last the entire 20 s without a recorded fall or crash. Only three bodies have these counters. The physical references have the same starting conditions and motor delays. Zero input still generates thrust on both aircraft. Experts have access to privileged information. None of their commands enter training.

### Polar

| Controller | Reward | Above zero command |
| --- | ---: | ---: |
| Zero command | -0.6881 / -0.6881 | — |
| Rank | 0.6529 / 0.4620 | 1.3410 / 1.1501 |
| Long Changing | 0.8404 / 0.7804 | 1.5285 / 1.4685 |
| Familiar | 0.8006 / 0.7342 | 1.4887 / 1.4223 |
| Fresh | 0.5699 / 0.4591 | 1.2580 / 1.1472 |
| Continuous | 0.6275 / 0.5573 | 1.3156 / 1.2454 |
| Clear | 0.6484 / 0.5875 | 1.3365 / 1.2756 |
| Lag | 0.6654 / 0.6202 | 1.3535 / 1.3083 |
| Focus | 0.1065 / 0.0880 | 0.7946 / 0.7761 |

### Arm

| Controller | Reward | Above zero command |
| --- | ---: | ---: |
| Zero command | -0.7475 / -0.7475 | — |
| Privileged expert | 0.6007 / 0.5729 | 1.3482 / 1.3204 |
| Rank | 0.1089 / 0.0766 | 0.8564 / 0.8241 |
| Long Changing | 0.3846 / 0.3057 | 1.1321 / 1.0532 |
| Familiar | 0.3788 / 0.2823 | 1.1263 / 1.0298 |
| Fresh | 0.2595 / 0.2109 | 1.0070 / 0.9584 |
| Continuous | 0.3182 / 0.2631 | 1.0657 / 1.0106 |
| Clear | 0.3122 / 0.2122 | 1.0597 / 0.9597 |
| Lag | 0.2688 / 0.2474 | 1.0163 / 0.9949 |
| Focus | -0.0221 / -0.0635 | 0.7254 / 0.6840 |

### Raw drone

| Controller | Reward | Above zero command | Events | Clear visits |
| --- | ---: | ---: | ---: | ---: |
| Zero command | -0.8268 / -0.8268 | — | 864 / 864 | 0 / 0 |
| Privileged expert | 0.7720 / 0.7732 | 1.5988 / 1.6000 | 0 / 0 | 96 / 96 |
| Rank | -0.8698 / -0.8621 | -0.0430 / -0.0353 | 1187 / 1182 | 0 / 0 |
| Long Changing | -0.8176 / -0.8375 | 0.0092 / -0.0107 | 996 / 1099 | 0 / 0 |
| Familiar | -0.8286 / -0.8460 | -0.0019 / -0.0192 | 1010 / 1091 | 0 / 0 |
| Fresh | -0.6760 / -0.8000 | 0.1508 / 0.0268 | 665 / 878 | 0 / 0 |
| Continuous | -0.5469 / -0.7771 | 0.2799 / 0.0497 | 380 / 737 | 4 / 0 |
| Clear | -0.7379 / -0.8124 | 0.0889 / 0.0144 | 679 / 879 | 0 / 0 |
| Lag | -0.5925 / -0.7062 | 0.2343 / 0.1206 | 430 / 628 | 3 / 0 |
| Focus | -0.2914 / -0.4978 | 0.5354 / 0.3290 | 246 / 438 | 11 / 2 |

### Cartpole

| Controller | Reward | Above zero command | Events | Clear visits |
| --- | ---: | ---: | ---: | ---: |
| Zero command | -0.0995 / -0.0995 | — | 1025 / 1025 | 0 / 0 |
| Privileged expert | 0.9995 / 0.9995 | 1.0990 / 1.0990 | 0 / 0 | 96 / 96 |
| Rank | -0.0447 / -0.1394 | 0.0548 / -0.0399 | 972 / 1073 | 0 / 0 |
| Long Changing | 0.5276 / 0.4241 | 0.6271 / 0.5236 | 405 / 507 | 0 / 0 |
| Familiar | 0.4669 / 0.3615 | 0.5664 / 0.4609 | 468 / 566 | 0 / 0 |
| Fresh | 0.5382 / 0.4055 | 0.6377 / 0.5049 | 397 / 523 | 1 / 0 |
| Continuous | 0.6402 / 0.5275 | 0.7397 / 0.6270 | 298 / 404 | 4 / 3 |
| Clear | 0.5305 / 0.4214 | 0.6299 / 0.5209 | 410 / 506 | 0 / 0 |
| Lag | 0.6446 / 0.5808 | 0.7440 / 0.6803 | 292 / 349 | 2 / 3 |
| Focus | 0.5630 / 0.4568 | 0.6625 / 0.5562 | 372 / 465 | 4 / 0 |

### Tracker

| Controller | Reward | Above zero command |
| --- | ---: | ---: |
| Zero command | -0.3702 / -0.3702 | — |
| Privileged expert | 0.7786 / 0.7741 | 1.1487 / 1.1442 |
| Rank | 0.6902 / 0.6230 | 1.0604 / 0.9932 |
| Long Changing | 0.8781 / 0.8670 | 1.2483 / 1.2371 |
| Familiar | 0.8655 / 0.8559 | 1.2357 / 1.2261 |
| Fresh | 0.8327 / 0.8162 | 1.2029 / 1.1864 |
| Continuous | 0.8594 / 0.8498 | 1.2296 / 1.2199 |
| Clear | 0.8330 / 0.8179 | 1.2031 / 1.1881 |
| Lag | 0.8495 / 0.8398 | 1.2196 / 1.2100 |
| Focus | 0.7837 / 0.7582 | 1.1538 / 1.1284 |

### Quad

| Controller | Reward | Above zero command | Events | Clear visits |
| --- | ---: | ---: | ---: | ---: |
| Zero command | -0.2638 / -0.2638 | — | 672 / 672 | 0 / 0 |
| Privileged expert | 0.2749 / 0.2614 | 0.5387 / 0.5252 | 0 / 11 | 96 / 85 |
| Rank | -0.5049 / -0.5132 | -0.2411 / -0.2494 | 951 / 994 | 0 / 0 |
| Long Changing | -0.4475 / -0.4822 | -0.1837 / -0.2184 | 854 / 903 | 0 / 0 |
| Familiar | -0.4602 / -0.4888 | -0.1964 / -0.2250 | 857 / 918 | 0 / 0 |
| Fresh | -0.4204 / -0.4580 | -0.1566 / -0.1942 | 785 / 847 | 0 / 0 |
| Continuous | -0.3790 / -0.4276 | -0.1152 / -0.1638 | 711 / 780 | 0 / 0 |
| Clear | -0.4017 / -0.4364 | -0.1380 / -0.1726 | 751 / 813 | 0 / 0 |
| Lag | -0.3742 / -0.4106 | -0.1104 / -0.1468 | 688 / 759 | 0 / 0 |
| Focus | -0.3899 / -0.4229 | -0.1262 / -0.1592 | 735 / 786 | 0 / 0 |

### Rover

| Controller | Reward | Above zero command |
| --- | ---: | ---: |
| Zero command | -0.8858 / -0.8858 | — |
| Rank | 0.4945 / 0.4217 | 1.3803 / 1.3074 |
| Long Changing | 0.6331 / 0.5909 | 1.5188 / 1.4767 |
| Familiar | 0.6120 / 0.5943 | 1.4977 / 1.4801 |
| Fresh | 0.3965 / 0.4486 | 1.2822 / 1.3343 |
| Continuous | 0.1164 / 0.3076 | 1.0021 / 1.1933 |
| Clear | 0.3073 / 0.5157 | 1.1930 / 1.4015 |
| Lag | 0.0778 / 0.2067 | 0.9636 / 1.0924 |
| Focus | -0.6681 / -0.6258 | 0.2176 / 0.2600 |

### Tray

| Controller | Reward |
| --- | ---: |
| Rank | -0.7145 / -0.8174 |
| Long Changing | 0.6216 / 0.3703 |
| Familiar | 0.5299 / 0.2689 |
| Fresh | -0.0223 / -0.1425 |
| Continuous | 0.0535 / -0.1453 |
| Clear | 0.0719 / -0.1981 |
| Lag | 0.0686 / 0.0109 |
| Focus | -0.4315 / -0.2690 |

### Crane

| Controller | Reward |
| --- | ---: |
| Rank | -0.8175 / -0.8129 |
| Long Changing | -0.6313 / -0.6646 |
| Familiar | -0.6038 / -0.7076 |
| Fresh | -0.5631 / -0.6191 |
| Continuous | -0.5334 / -0.6256 |
| Clear | -0.6683 / -0.6639 |
| Lag | -0.5544 / -0.5957 |
| Focus | -0.5793 / -0.5618 |

### Tanks

| Controller | Reward |
| --- | ---: |
| Rank | 0.6798 / 0.6635 |
| Long Changing | 0.8261 / 0.8220 |
| Familiar | 0.8090 / 0.8062 |
| Fresh | 0.7818 / 0.7603 |
| Continuous | 0.7724 / 0.7817 |
| Clear | 0.7900 / 0.7903 |
| Lag | 0.7886 / 0.7863 |
| Focus | 0.5936 / 0.5605 |

### Wheel

| Controller | Reward |
| --- | ---: |
| Rank | -0.5963 / -0.6034 |
| Long Changing | -0.5181 / -0.5703 |
| Familiar | -0.5517 / -0.5652 |
| Fresh | -0.5063 / -0.4822 |
| Continuous | -0.4842 / -0.4304 |
| Clear | -0.5655 / -0.5267 |
| Lag | -0.4568 / -0.4325 |
| Focus | -0.3395 / -0.3362 |

# Development measurements

[Overview](README.md) · [Experiment decisions](development.md) · [Independent results](results.md) · [Reproduction](reproduce.md)

These are development comparisons. We inspected many designs and intermediate snapshots. Except for the separate width curves these models have one training seed, 1200. Differences across simulation starts cannot establish reliability across training seeds. All signed scores use the native reward, higher is better. A dash means the condition was outside that test.

## Development controls and direct policies

Each row covers the same 32 starts beginning at 300100 on the seven main bodies, both delays. The digits in each pilot name identify the saved optimizer step including any prediction stage in that run. Predecessors have their own counters.

| Checkpoint | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| RANK | 0.0506 | 0.0882 | 0.0129 | -0.0442 | 0.0908 |
| FIT460 | -0.0717 | 0.0021 | -0.1454 | -0.2045 | -0.0010 |
| IDLE | -0.5602 | -0.5602 | -0.5602 | -0.5531 | -0.5555 |
| A3072 | -0.3134 | -0.2830 | -0.3439 | -0.4029 | -0.2669 |
| B3072 | -0.6105 | -0.5586 | -0.6624 | -0.5665 | -0.6317 |
| C3840 | -0.6046 | -0.5810 | -0.6281 | -0.5903 | -0.6117 |
| D4096 | -0.1174 | -0.0245 | -0.2102 | -0.2733 | -0.0503 |
| E6912 | -0.2109 | -0.1817 | -0.2401 | -0.1866 | -0.2372 |
| F6912 | -0.1253 | -0.0502 | -0.2004 | -0.2524 | -0.0780 |
| G3072 | -0.2119 | -0.1223 | -0.3016 | -0.3239 | -0.1558 |
| H6144 | -0.0247 | 0.0117 | -0.0612 | -0.1925 | 0.0489 |
| I6144 | 0.0208 | 0.0662 | -0.0247 | -0.1665 | 0.1028 |
| J6144 | 0.0138 | 0.0692 | -0.0416 | -0.1765 | 0.1026 |
| K12288 | 0.0141 | 0.0784 | -0.0501 | -0.1754 | 0.0869 |
| M8192 | -0.0343 | 0.0218 | -0.0904 | -0.2080 | 0.0422 |
| O4096 | 0.0785 | 0.1098 | 0.0471 | -0.0795 | 0.1359 |
| O6144 | 0.0965 | 0.1362 | 0.0568 | -0.0452 | 0.1530 |
| P6144 | 0.0035 | 0.0403 | -0.0333 | -0.1728 | 0.0784 |
| Q4096 | 0.0869 | 0.1372 | 0.0366 | -0.0697 | 0.1518 |
| S2304 | -0.1112 | -0.0832 | -0.1393 | -0.1671 | -0.0896 |
| S4096 | -0.1056 | -0.0788 | -0.1323 | -0.1418 | -0.1023 |
| J2048 | -0.1182 | -0.0631 | -0.1732 | -0.2839 | -0.0400 |
| T4096 | 0.1089 | 0.1417 | 0.0762 | -0.0710 | 0.1838 |
| J4096 | -0.0207 | 0.0356 | -0.0770 | -0.1942 | 0.0500 |
| T6144 | 0.1143 | 0.1357 | 0.0928 | -0.0495 | 0.1782 |
| T8192 | 0.1547 | 0.1888 | 0.1207 | -0.0057 | 0.2148 |
| U2304 | 0.1088 | 0.1409 | 0.0767 | -0.0327 | 0.1567 |
| U4096 | 0.1596 | 0.1996 | 0.1195 | -0.0040 | 0.2262 |
| AA6144 | 0.1342 | 0.1634 | 0.1050 | -0.0200 | 0.2010 |
| AA8192 | 0.1178 | 0.1356 | 0.1001 | -0.0130 | 0.1607 |
| AB8192 | 0.0583 | 0.0846 | 0.0321 | -0.0623 | 0.1120 |
| AB12288 | 0.1486 | 0.1853 | 0.1120 | 0.0023 | 0.2096 |
| AB16384 | 0.1360 | 0.1861 | 0.0860 | -0.0075 | 0.2006 |
| BH8192 | 0.0705 | 0.0895 | 0.0515 | -0.0472 | 0.0944 |
| BH12288 | 0.1460 | 0.1661 | 0.1259 | 0.0008 | 0.2062 |
| BH16384 | 0.1533 | 0.1808 | 0.1258 | 0.0355 | 0.2018 |
| AC2048 | 0.0531 | 0.0899 | 0.0163 | -0.0812 | 0.1065 |
| AC4096 | 0.0922 | 0.1259 | 0.0585 | -0.0307 | 0.1257 |
| AC6144 | 0.0832 | 0.1239 | 0.0426 | -0.0275 | 0.1239 |

## Model size and diversity

Three training seeds per row. The same 16 starts per block. Repeat uses the medium network and cycles through 128 generated batches. Different actions can still produce different trajectories. The other rows draw fresh worlds.

| Run | Width | 1,024 updates | 2,048 updates | 4,096 updates |
| --- | ---: | ---: | ---: | ---: |
| Small | 32 | -0.2514 | -0.1695 | -0.1383 |
| Medium | 64 | -0.2616 | -0.1333 | -0.0819 |
| Large | 128 | -0.3031 | -0.1675 | -0.0464 |
| Repeat input | 64 | -0.2662 | -0.1558 | -0.0768 |

## Training world diagnosis

Each row holds the policy fixed and changes one aspect of the simulated input or physics. This test uses 512 generated lives per setting. It does not change the main evaluation bodies.

| Checkpoint | Reference | Show velocity | Fixed heading | Instant score | Full actuation |
| --- | ---: | ---: | ---: | ---: | ---: |
| D4096 | -0.4393 | -0.4340 | -0.4345 | -0.4017 | -0.3754 |
| E6912 | -0.3547 | -0.2601 | -0.3117 | -0.3505 | -0.2475 |
| G3072 | -0.4845 | -0.4889 | -0.4837 | -0.4264 | -0.4342 |
| F3840 | -0.4964 | -0.4967 | -0.4838 | -0.4811 | -0.4473 |

## Forecast rehearsal

Random commands on a held-out cable, measured after the first eight steps. Lower absolute error is better.

| Checkpoint | Motion | No motion | Repeat change | Feedback | No feedback change |
| --- | ---: | ---: | ---: | ---: | ---: |
| T2048 | 0.0328 | 0.0759 | 0.0733 | 0.0215 | 0.0413 |
| T4096 | 0.3152 | 0.0759 | 0.0733 | 0.0631 | 0.0413 |
| T6144 | 0.3083 | 0.0759 | 0.0733 | 0.0611 | 0.0413 |
| T8192 | 0.2921 | 0.0759 | 0.0733 | 0.0607 | 0.0413 |
| AA2048 | 0.0279 | 0.0759 | 0.0733 | 0.0162 | 0.0413 |
| AA6144 | 0.2058 | 0.0759 | 0.0733 | 0.0929 | 0.0413 |
| AA8192 | 0.2180 | 0.0759 | 0.0733 | 0.0972 | 0.0413 |
| AB4096 | 0.0283 | 0.0759 | 0.0733 | 0.0168 | 0.0413 |
| AB8192 | 0.2350 | 0.0759 | 0.0733 | 0.0788 | 0.0413 |
| AB12288 | 0.2643 | 0.0759 | 0.0733 | 0.0801 | 0.0413 |
| AB16384 | 0.2701 | 0.0759 | 0.0733 | 0.0832 | 0.0413 |
| AC2048 | 0.0655 | 0.0759 | 0.0733 | 0.0387 | 0.0413 |
| AC4096 | 0.0655 | 0.0759 | 0.0733 | 0.0392 | 0.0413 |
| AC6144 | 0.0659 | 0.0759 | 0.0733 | 0.0401 | 0.0413 |

## Memory of a brief goal

Correct minus swapped state under identical motor history for 1, 2, 4, 8 and 16 blank intervals. The last three columns use separate episodes where the policy steers through an eight-interval gap.

| Checkpoint | 1 | 2 | 4 | 8 | 16 | Free | Opposite cue | Replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O6144 | -0.0335 | -0.0214 | 0.0114 | -0.0006 | -0.0039 | 0.1191 | 0.0553 | 0.1090 |
| Q4096 | -0.0111 | 0.0019 | 0.0153 | 0.0065 | -0.0014 | 0.1262 | 0.0272 | 0.1190 |
| R3072 | -0.0036 | -0.0145 | -0.0052 | 0.0023 | 0.0093 | 0.1693 | -0.0248 | 0.1695 |
| S2304 | 0.1887 | 0.1905 | 0.2163 | 0.1566 | 0.0344 | 0.3816 | -0.0812 | 0.3380 |
| S4096 | 0.2432 | 0.2314 | 0.2578 | 0.2057 | 0.0610 | 0.4124 | -0.1251 | 0.3617 |
| T8192 | 0.2106 | 0.1988 | 0.2144 | 0.1344 | 0.0351 | 0.3851 | -0.2118 | 0.3635 |
| U4096 | 0.0915 | 0.0742 | 0.0798 | 0.0305 | 0.0106 | 0.2664 | -0.0288 | 0.2500 |
| V3072 | 0.0442 | 0.0422 | 0.0538 | 0.0373 | 0.0140 | 0.3690 | -0.1704 | 0.3638 |
| W3072 | 0.1251 | 0.1501 | 0.1149 | 0.0596 | 0.0124 | 0.4004 | -0.1553 | 0.3925 |

## Learning when to update

The same weights use different clock schedules. Once acts at 80 ms. Every acts at 40 ms. A stale packet consumes a requested slot with the previous reading. The last column includes the mandatory call.

| Run | Requested | Shuffled | Even | Once | Every | Stale | Repeat | Erase | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 0.1794 | 0.1861 | 0.1686 | 0.0737 | 0.1777 | -0.0050 | -0.0544 | -0.6992 | 1.8738 |
| V | 0.2064 | 0.2021 | 0.2118 | 0.0671 | 0.2077 | 0.0495 | 0.0312 | -0.7121 | 1.9266 |
| W | 0.2454 | 0.2533 | 0.2504 | 0.1400 | 0.2602 | 0.1149 | 0.1002 | -0.7158 | 1.9445 |
| AE | 0.2207 | 0.1963 | 0.1971 | 0.1653 | 0.2124 | 0.1706 | 0.1751 | -0.5885 | 1.4924 |
| AI | 0.2450 | 0.2602 | 0.2397 | 0.1410 | 0.2634 | 0.1852 | 0.1855 | -0.6892 | 1.9183 |
| AJ | 0.2488 | 0.2508 | 0.2537 | 0.1482 | 0.2562 | 0.1210 | 0.1102 | -0.7189 | 1.9580 |
| AK | 0.1883 | 0.2055 | 0.1945 | 0.1121 | 0.2072 | 0.0365 | 0.0375 | -0.6758 | 1.9475 |
| AL | 0.2078 | 0.2178 | 0.2035 | 0.1319 | 0.2115 | 0.0702 | 0.0420 | -0.6971 | 1.9487 |
| AQ | 0.2251 | 0.2096 | 0.2108 | 0.1796 | 0.2241 | 0.1712 | 0.1634 | -0.5714 | 1.5033 |
| AR | 0.2358 | 0.2362 | 0.2216 | 0.1810 | 0.2354 | 0.1854 | 0.1885 | -0.5375 | 1.4483 |
| AW | 0.2449 | 0.2529 | 0.2518 | 0.1714 | 0.2522 | 0.1378 | 0.1201 | -0.6886 | 1.8631 |
| AX | 0.2612 | 0.2608 | 0.2659 | 0.1881 | 0.2677 | 0.1375 | 0.1135 | -0.6569 | 1.9339 |
| BC | 0.2696 | 0.2783 | 0.2711 | 0.1555 | 0.2831 | 0.2092 | 0.1953 | -0.7167 | 1.9535 |
| BD | 0.2023 | 0.2097 | 0.2192 | 0.1035 | 0.2156 | 0.1119 | 0.1059 | -0.7129 | 1.9188 |
| BE | 0.2312 | 0.2373 | 0.2366 | 0.1209 | 0.2452 | 0.1137 | 0.1212 | -0.7168 | 1.8908 |
| BF | 0.2302 | 0.2216 | 0.2053 | 0.1681 | 0.2196 | 0.1775 | 0.1792 | -0.5662 | 1.4778 |
| BG | 0.2089 | 0.2036 | 0.2035 | 0.1581 | 0.2132 | 0.1203 | 0.1436 | -0.6145 | 1.5189 |
| BI | 0.2456 | 0.2395 | 0.2473 | 0.2053 | 0.2400 | 0.1589 | 0.1432 | -0.6625 | 1.8901 |
| BJ | 0.2320 | 0.2224 | 0.2147 | 0.1536 | 0.2257 | 0.1433 | 0.1809 | -0.5905 | 1.4797 |
| BK | 0.2079 | 0.2027 | 0.2034 | 0.1542 | 0.2111 | 0.1363 | 0.1423 | -0.6275 | 1.5164 |
| BL | 0.2399 | 0.2313 | 0.2142 | 0.1718 | 0.2588 | 0.0801 | 0.0683 | -0.6193 | 1.5061 |

### Separating cost sensitivity from movement

On fixed histories we change the price for one call and read the request probability. In separate closed-loop visits we measure the policy again at each price. Low and high split the paired outcomes by the initial request probability. They report the measured future benefit of a call including cost. The policy scores in this table exclude cost.

| Run | Price | Fixed probability | Used | Low benefit | High benefit | Requested | Shuffled | Even | Every |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W | 0.0 | 0.909971 | 0.946643 | 0.017398 | 0.020840 | 0.2582 | 0.2600 | 0.2506 | 0.2615 |
| W | 0.25 | 0.909662 | 0.945750 | 0.013044 | 0.014250 | 0.2464 | 0.2633 | 0.2679 | 0.2644 |
| W | 1.0 | 0.908714 | 0.947732 | -0.001523 | -0.000490 | 0.2648 | 0.2588 | 0.2714 | 0.2513 |
| V | 0.0 | 0.893334 | 0.928714 | 0.018952 | 0.034022 | 0.1850 | 0.1683 | 0.1605 | 0.1776 |
| V | 0.25 | 0.892724 | 0.928714 | 0.014205 | 0.032894 | 0.1882 | 0.1786 | 0.1636 | 0.1798 |
| V | 1.0 | 0.890851 | 0.925321 | -0.000282 | 0.019631 | 0.1734 | 0.1828 | 0.1689 | 0.1843 |
| AE | 0.0 | 0.523909 | 0.496411 | 0.004059 | 0.017503 | 0.2387 | 0.2077 | 0.2166 | 0.2258 |
| AE | 0.25 | 0.523972 | 0.494464 | -0.001066 | 0.015896 | 0.2215 | 0.2297 | 0.2159 | 0.2276 |
| AE | 1.0 | 0.524230 | 0.493714 | -0.014461 | 0.005635 | 0.2243 | 0.2286 | 0.2135 | 0.2365 |
| AQ | 0.0 | 0.531977 | 0.504768 | 0.005039 | 0.019917 | 0.2387 | 0.2119 | 0.2457 | 0.2274 |
| AQ | 0.25 | 0.531603 | 0.506554 | 0.001552 | 0.015167 | 0.2434 | 0.2169 | 0.2206 | 0.2432 |
| AQ | 1.0 | 0.530570 | 0.509000 | -0.013142 | 0.006994 | 0.2328 | 0.2218 | 0.2238 | 0.2351 |
| AR | 0.0 | 0.474011 | 0.448929 | 0.004858 | 0.023611 | 0.2494 | 0.2243 | 0.2301 | 0.2325 |
| AR | 0.25 | 0.474046 | 0.455411 | -0.002676 | 0.015903 | 0.2236 | 0.2237 | 0.2153 | 0.2338 |
| AR | 1.0 | 0.474212 | 0.456554 | -0.015943 | 0.002340 | 0.2251 | 0.2244 | 0.2188 | 0.2341 |
| BF | 0.0 | 0.513682 | 0.481482 | 0.004623 | 0.020574 | 0.2226 | 0.2269 | 0.2382 | 0.2544 |
| BF | 0.25 | 0.513811 | 0.482643 | -0.001534 | 0.017593 | 0.2391 | 0.2056 | 0.2172 | 0.2547 |
| BF | 1.0 | 0.514268 | 0.486571 | -0.015286 | 0.001447 | 0.2472 | 0.2188 | 0.2195 | 0.2530 |
| BG | 0.0 | 0.584768 | 0.557286 | 0.006048 | 0.020701 | 0.2352 | 0.2179 | 0.2208 | 0.2201 |
| BG | 0.25 | 0.547432 | 0.521339 | 0.000849 | 0.013488 | 0.2161 | 0.1936 | 0.2203 | 0.2170 |
| BG | 1.0 | 0.435974 | 0.416357 | -0.014716 | 0.003225 | 0.2083 | 0.1964 | 0.1918 | 0.2049 |
| BJ | 0.0 | 0.506542 | 0.482661 | 0.003728 | 0.018320 | 0.2372 | 0.2419 | 0.2361 | 0.2407 |
| BJ | 0.25 | 0.505608 | 0.480786 | -0.001088 | 0.014126 | 0.2335 | 0.2384 | 0.2306 | 0.2397 |
| BJ | 1.0 | 0.502850 | 0.472768 | -0.017487 | -0.000361 | 0.2517 | 0.2444 | 0.2202 | 0.2400 |
| BK | 0.0 | 0.586527 | 0.561018 | 0.005786 | 0.020760 | 0.2237 | 0.2201 | 0.2243 | 0.2140 |
| BK | 0.25 | 0.546348 | 0.518929 | 0.002088 | 0.015888 | 0.2407 | 0.1929 | 0.2056 | 0.2284 |
| BK | 1.0 | 0.426980 | 0.397482 | -0.013798 | 0.002691 | 0.2257 | 0.1587 | 0.1929 | 0.1946 |
| BL | 0.0 | 0.547852 | 0.511375 | 0.002484 | 0.027174 | 0.2479 | 0.2110 | 0.2258 | 0.2243 |
| BL | 0.25 | 0.547059 | 0.510232 | 0.000494 | 0.020405 | 0.2487 | 0.2272 | 0.2325 | 0.2340 |
| BL | 1.0 | 0.544733 | 0.509786 | -0.013076 | 0.007842 | 0.2518 | 0.2238 | 0.2247 | 0.2343 |

Subtracting 0.02 times price per optional update gives these cost-adjusted per-cycle scores.

| Run | Price | Requested | Shuffled | Even | Once | Every |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W | 0.0 | 0.25816 | 0.25997 | 0.25061 | 0.16082 | 0.26145 |
| W | 0.25 | 0.24166 | 0.25855 | 0.26318 | 0.16540 | 0.25943 |
| W | 1.0 | 0.24582 | 0.23989 | 0.25246 | 0.14332 | 0.23127 |
| V | 0.0 | 0.18498 | 0.16833 | 0.16050 | 0.05317 | 0.17764 |
| V | 0.25 | 0.18352 | 0.17393 | 0.15900 | 0.06105 | 0.17481 |
| V | 1.0 | 0.15491 | 0.16430 | 0.15042 | 0.05471 | 0.16433 |
| AE | 0.0 | 0.23870 | 0.20768 | 0.21663 | 0.18511 | 0.22580 |
| AE | 0.25 | 0.21901 | 0.22724 | 0.21346 | 0.16710 | 0.22262 |
| AE | 1.0 | 0.21443 | 0.21871 | 0.20366 | 0.16333 | 0.21651 |
| AQ | 0.0 | 0.23867 | 0.21195 | 0.24567 | 0.17969 | 0.22740 |
| AQ | 0.25 | 0.24083 | 0.21441 | 0.21811 | 0.18494 | 0.23818 |
| AQ | 1.0 | 0.22263 | 0.21166 | 0.21363 | 0.15694 | 0.21513 |
| AR | 0.0 | 0.24938 | 0.22434 | 0.23010 | 0.18160 | 0.23251 |
| AR | 0.25 | 0.22136 | 0.22145 | 0.21304 | 0.16780 | 0.22883 |
| AR | 1.0 | 0.21593 | 0.21528 | 0.20965 | 0.16068 | 0.21406 |
| BF | 0.0 | 0.22259 | 0.22685 | 0.23820 | 0.17457 | 0.25444 |
| BF | 0.25 | 0.23666 | 0.20317 | 0.21476 | 0.18253 | 0.24967 |
| BF | 1.0 | 0.23751 | 0.20912 | 0.20977 | 0.19103 | 0.23303 |
| BG | 0.0 | 0.23516 | 0.21786 | 0.22075 | 0.16628 | 0.22009 |
| BG | 0.25 | 0.21354 | 0.19098 | 0.21772 | 0.18758 | 0.21202 |
| BG | 1.0 | 0.19997 | 0.18804 | 0.18349 | 0.15814 | 0.18486 |
| BJ | 0.0 | 0.23720 | 0.24189 | 0.23607 | 0.20067 | 0.24075 |
| BJ | 0.25 | 0.23110 | 0.23598 | 0.22819 | 0.19779 | 0.23470 |
| BJ | 1.0 | 0.24222 | 0.23490 | 0.21079 | 0.17213 | 0.21998 |
| BK | 0.0 | 0.22373 | 0.22008 | 0.22430 | 0.15420 | 0.21398 |
| BK | 0.25 | 0.23807 | 0.19035 | 0.20302 | 0.16891 | 0.22342 |
| BK | 1.0 | 0.21775 | 0.15074 | 0.18493 | 0.17199 | 0.17465 |
| BL | 0.0 | 0.24789 | 0.21098 | 0.22583 | 0.16926 | 0.22430 |
| BL | 0.25 | 0.24613 | 0.22466 | 0.22999 | 0.17556 | 0.22905 |
| BL | 1.0 | 0.24158 | 0.21360 | 0.21453 | 0.16691 | 0.21433 |

At price 0.25, compare value estimates with measured benefit at checks during the first 32 cycles and later. This time we split by request probability within each body, lag and exact check time. Only absolute benefit regression has a predicted value in reward units.

| Run | Time | Predicted | Measured | Low half | High half |
| --- | ---: | ---: | ---: | ---: | ---: |
| W | early | — | 0.021379 | 0.014354 | 0.028405 |
| W | late | — | 0.010039 | 0.006752 | 0.013326 |
| V | early | — | 0.016144 | 0.013918 | 0.018370 |
| V | late | — | 0.027005 | 0.019750 | 0.034261 |
| AE | early | 0.013155 | 0.012718 | 0.005822 | 0.019614 |
| AE | late | -0.001813 | 0.004940 | -0.001745 | 0.011624 |
| AQ | early | 0.013353 | 0.013496 | 0.004557 | 0.022434 |
| AQ | late | -0.000714 | 0.005963 | 0.001359 | 0.010567 |
| AR | early | — | 0.013083 | 0.009338 | 0.016829 |
| AR | late | — | 0.003594 | -0.002737 | 0.009924 |
| BF | early | 0.013624 | 0.014938 | 0.005169 | 0.024708 |
| BF | late | -0.003683 | 0.004806 | -0.001445 | 0.011057 |
| BG | early | 0.016710 | 0.012605 | 0.002010 | 0.023200 |
| BG | late | 0.000500 | 0.004632 | 0.000796 | 0.008467 |
| BJ | early | 0.010297 | 0.015021 | 0.008571 | 0.021470 |
| BJ | late | -0.003290 | 0.002551 | -0.001061 | 0.006163 |
| BK | early | 0.016052 | 0.014286 | 0.007248 | 0.021323 |
| BK | late | 0.000795 | 0.006516 | 0.001788 | 0.011244 |
| BL | early | 0.020570 | 0.016894 | 0.003383 | 0.030404 |
| BL | late | -0.000905 | 0.007442 | 0.002973 | 0.011912 |

### Extra time before the command

Static gives additional internal calls without a time penalty. Wait holds the previous command during those calls. Both use a single recurrent state. The confidence test separately compares the model with uniform alternatives.

| Run | Requested | Shuffled | Even | One | Two | Mean calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| l-static | -0.0615 | -0.0464 | -0.0717 | -0.1424 | -0.0565 | 1.8509 |
| n-static | -0.0046 | 0.0001 | 0.0113 | 0.0131 | -0.2261 | 1.0381 |
| n-wait | 0.0262 | 0.0281 | 0.0377 | 0.0421 | -0.2165 | 1.0374 |

| Run | Predicted chance | Observed wins | Brier | Reward error | Previous reward error |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 0.6763 | 0.5658 | 0.2194 | 0.1286 | 0.1358 |
| N | 0.6254 | 0.5841 | 0.2025 | 0.1436 | 0.1440 |

## Several paths sharing one set of weights

X and Y use a path's own proposal as input for another pass. A charge means that each extra round keeps the previous command in effect for 20 ms. The second charged test uses fresh starts.

| Run | Learned | Shuffled | Even | One path × one call | Three × one | Three × three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| x-final | 0.1158 | 0.1092 | 0.1048 | 0.0899 | 0.1050 | -0.2430 |
| y-final | 0.0909 | 0.1090 | 0.0877 | 0.1619 | 0.1425 | -0.1734 |
| x-charge | 0.1357 | 0.0930 | 0.1191 | — | 0.1161 | -0.3506 |
| x-charge-fresh | 0.0976 | 0.1125 | 0.1229 | — | 0.1247 | — |

## Predicted private observations

Read the [forecast experiment designs](prediction-design.md) before comparing different rows. The first group and the depth group use different starts. Within each row, Flat supplies the last real input during a private step. Zero skips the private steps. Exact replaces predicted values with privileged measurements for diagnosis only. A blind run withholds the next real packet during the correction.

| Run | Learned | Shuffled | Rotated budgets | Flat | Zero | Exact | Concentrated | Distributed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| af-depth | 0.1748 | 0.1699 | 0.1722 | 0.1785 | 0.1980 | 0.1770 | 0.1870 | 0.1474 |
| ag-depth | 0.1435 | 0.1577 | 0.1669 | 0.1483 | 0.1788 | 0.1853 | 0.1665 | 0.1659 |
| am-depth | 0.1675 | 0.1591 | 0.1552 | 0.1561 | 0.1770 | 0.1460 | 0.1580 | 0.1463 |
| an-depth | 0.1535 | 0.1694 | 0.1715 | 0.1903 | 0.2076 | 0.1816 | 0.2068 | 0.1736 |
| ao-depth | 0.1945 | 0.2027 | 0.1918 | 0.1965 | 0.2062 | 0.1896 | 0.2193 | 0.1672 |
| ap-depth | 0.1657 | 0.1684 | 0.1703 | 0.1742 | 0.1972 | 0.1719 | 0.1964 | 0.1740 |
| as-depth | 0.1617 | 0.1516 | 0.1562 | 0.1456 | 0.1759 | — | — | — |
| at-depth | 0.1692 | 0.1660 | 0.1527 | 0.1666 | 0.1938 | — | — | — |
| au-depth | 0.1993 | 0.2073 | 0.1750 | 0.1992 | 0.1938 | — | — | — |
| av-depth | 0.2055 | 0.1810 | 0.1901 | 0.1791 | 0.1956 | — | — | — |
| av-fresh | 0.2117 | 0.2257 | 0.2210 | 0.2183 | 0.2272 | — | — | — |
| z-isolated | 0.2055 | 0.1911 | 0.2086 | 0.2036 | 0.2053 | — | — | — |
| z-isolated-blind | 0.1463 | 0.1282 | 0.1252 | 0.1313 | 0.1247 | — | — | — |
| z-truth | 0.2055 | — | — | 0.2036 | — | 0.2107 | — | — |
| ad-isolated | 0.1511 | 0.1646 | 0.1516 | 0.1731 | 0.2082 | — | — | — |
| ad-isolated-blind | 0.1126 | 0.1360 | 0.1276 | 0.1331 | 0.1434 | — | — | — |
| ad-truth | 0.1511 | — | — | 0.1731 | — | 0.1768 | — | — |
| af-isolated | 0.1761 | 0.1923 | 0.1768 | 0.1758 | 0.2235 | — | — | — |
| af-isolated-blind | 0.1507 | 0.1513 | 0.1584 | 0.1331 | 0.1326 | — | — | — |
| af-truth | 0.1761 | — | — | 0.1758 | — | 0.1915 | — | — |
| ah-isolated | 0.1387 | 0.1356 | 0.1543 | 0.1476 | 0.1647 | — | — | — |
| ah-isolated-blind | 0.1301 | 0.1290 | 0.1383 | 0.1236 | 0.1233 | — | — | — |
| ah-truth | 0.1387 | — | — | 0.1476 | — | 0.1623 | — | — |
| ag-isolated | 0.1615 | 0.1801 | 0.1843 | 0.1912 | 0.2075 | — | — | — |
| ag-isolated-blind | 0.1423 | 0.1354 | 0.1494 | 0.1510 | 0.1313 | — | — | — |
| ag-truth | 0.1615 | — | — | 0.1912 | — | 0.1854 | — | — |

### Does the network reach an informative future?

At least two paths must advance until distinct commands can affect their outcomes. The share of windows reaching that point is measured from the natural schedule. Accuracy uses an independent full-depth audit, weighted by the absolute difference in true reward. Depth counts projected 40 ms transitions. A common first command makes the earliest informative transition the second, or the third with motor delay.

| Run | Lag | Depth | Reached / windows | Share | Mean true spread | Mean predicted spread | Weighted accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| af-depth | 0 | 2 | 876 / 28000 | 0.03129 | 0.003604 | 0.029965 | 0.4914 |
| af-depth | 40 | 3 | 0 / 28000 | 0.00000 | 0.003260 | 0.036317 | 0.5446 |
| ag-depth | 0 | 2 | 1620 / 56000 | 0.02893 | 0.004360 | 0.050428 | 0.5090 |
| ag-depth | 40 | 3 | 0 / 56000 | 0.00000 | 0.004128 | 0.068838 | 0.4796 |
| am-depth | 0 | 2 | 860 / 28000 | 0.03071 | 0.003678 | 0.022513 | 0.4377 |
| am-depth | 40 | 3 | 0 / 28000 | 0.00000 | 0.003235 | 0.035179 | 0.5148 |
| an-depth | 0 | 2 | 265 / 28000 | 0.00946 | 0.003120 | 0.022945 | 0.4793 |
| an-depth | 40 | 3 | 50 / 28000 | 0.00179 | 0.003150 | 0.033667 | 0.4885 |
| ao-depth | 0 | 2 | 2556 / 28000 | 0.09129 | 0.003533 | 0.026155 | 0.4645 |
| ao-depth | 40 | 3 | 638 / 28000 | 0.02279 | 0.003327 | 0.036339 | 0.4959 |
| ap-depth | 0 | 2 | 1396 / 28000 | 0.04986 | 0.002614 | 0.012306 | 0.5067 |
| ap-depth | 40 | 3 | 318 / 28000 | 0.01136 | 0.002869 | 0.017085 | 0.4978 |

### Is the direction of a forecast useful?

At an ordinary motor timing we perturb the second predicted feedback, leaving earlier evidence and compute allocations unchanged. Truth and crossed are evaluated against the real simulator. These are private diagnostics. The final column includes ties and cases where the intervention does nothing.

| Run | Budget | At least two paths | Different winners | Total | Truth − crossed |
| --- | ---: | ---: | ---: | ---: | ---: |
| af3072-later | requested | 28 | 25 | 896 | -0.000000233 |
| af3072-later | forced | 896 | 775 | 896 | -0.000007395 |
| ag3072-later | requested | 34 | 28 | 896 | -0.000000110 |
| ag3072-later | forced | 896 | 770 | 896 | -0.000004880 |

### One changed command over a longer horizon

Hold all subsequent commands identical. AF starts its evaluation at the first possible effect. The later studies start at command issue. Weighted accuracy compares ordering by the model with the real ordering. No value is defined if all pairs tie.

| Run | Motor delay | Intervals | Mean true range | Pairs with different outcomes | Weighted accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| AF3072 | 0 | 1 | 0.003718 | 2370 | 0.5141 |
| AF3072 | 0 | 2 | 0.007149 | 2371 | 0.5154 |
| AF3072 | 0 | 4 | 0.012951 | 2372 | 0.4965 |
| AF3072 | 0 | 8 | 0.023513 | 2371 | 0.4839 |
| AF3072 | 40 | 1 | 0.003754 | 2366 | 0.4639 |
| AF3072 | 40 | 2 | 0.008039 | 2366 | 0.5013 |
| AF3072 | 40 | 4 | 0.014821 | 2364 | 0.4991 |
| AF3072 | 40 | 8 | 0.026051 | 2364 | 0.4982 |
| AS3072 | 0 | 1 | 0.003328 | 2359 | 0.4907 |
| AS3072 | 0 | 2 | 0.006606 | 2363 | 0.4995 |
| AS3072 | 0 | 4 | 0.012520 | 2363 | 0.5034 |
| AS3072 | 0 | 8 | 0.022105 | 2363 | 0.4963 |
| AS3072 | 40 | 1 | 0.000000 | 0 | — |
| AS3072 | 40 | 2 | 0.001976 | 2316 | 0.4480 |
| AS3072 | 40 | 4 | 0.007090 | 2323 | 0.5340 |
| AS3072 | 40 | 8 | 0.016185 | 2323 | 0.5547 |
| AT3072 | 0 | 1 | 0.003081 | 2378 | 0.4770 |
| AT3072 | 0 | 2 | 0.006375 | 2381 | 0.4830 |
| AT3072 | 0 | 4 | 0.011486 | 2381 | 0.4893 |
| AT3072 | 0 | 8 | 0.021231 | 2380 | 0.5010 |
| AT3072 | 40 | 1 | 0.000000 | 0 | — |
| AT3072 | 40 | 2 | 0.001771 | 2316 | 0.5268 |
| AT3072 | 40 | 4 | 0.007262 | 2323 | 0.4815 |
| AT3072 | 40 | 8 | 0.016858 | 2324 | 0.5119 |
| AU3072 | 0 | 1 | 0.002893 | 2370 | 0.4467 |
| AU3072 | 0 | 2 | 0.005867 | 2374 | 0.4309 |
| AU3072 | 0 | 4 | 0.010891 | 2373 | 0.4347 |
| AU3072 | 0 | 8 | 0.019740 | 2373 | 0.4419 |
| AU3072 | 40 | 1 | 0.000000 | 0 | — |
| AU3072 | 40 | 2 | 0.001400 | 2333 | 0.5216 |
| AU3072 | 40 | 4 | 0.007167 | 2342 | 0.5457 |
| AU3072 | 40 | 8 | 0.015443 | 2343 | 0.4996 |
| AV3072 | 0 | 1 | 0.002945 | 2399 | 0.5464 |
| AV3072 | 0 | 2 | 0.005939 | 2403 | 0.5363 |
| AV3072 | 0 | 4 | 0.010571 | 2403 | 0.5300 |
| AV3072 | 0 | 8 | 0.019790 | 2403 | 0.5109 |
| AV3072 | 40 | 1 | 0.000000 | 0 | — |
| AV3072 | 40 | 2 | 0.001416 | 2336 | 0.4900 |
| AV3072 | 40 | 4 | 0.006124 | 2343 | 0.4981 |
| AV3072 | 40 | 8 | 0.014941 | 2341 | 0.5045 |

### Returning to a goal while the body keeps moving

The hidden-state swap has a controlled command history. Free and replay involve new physical feedback. Projections are private steps before or after a fresh correction.

| Run | Gap | Cue advantage | Free | Free − replay | Recovery | Before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w | 4 | -0.0004 | 0.4305 | 0.0089 | 0.8421 | 0.0000 | 0.0000 |
| w | 8 | -0.0010 | 0.4049 | 0.0066 | 0.7783 | 0.0000 | 0.0000 |
| ae | 4 | -0.0039 | 0.4532 | 0.0080 | 0.8408 | 0.0000 | 0.0000 |
| ae | 8 | -0.0018 | 0.4246 | 0.0095 | 0.7897 | 0.0000 | 0.0000 |
| af | 4 | 0.0032 | 0.4015 | 0.0068 | 0.8150 | 1.3863 | 0.0000 |
| af | 8 | 0.0023 | 0.3677 | 0.0097 | 0.7280 | 1.3271 | 0.0000 |
| ag | 4 | 0.0061 | 0.3782 | 0.0057 | 0.7804 | 1.4656 | 1.4348 |
| ag | 8 | 0.0025 | 0.3409 | 0.0040 | 0.7368 | 1.3730 | 1.3794 |
| ag0 | 4 | 0.0021 | 0.4063 | 0.0101 | 0.8249 | 0.0000 | 0.0000 |
| ag0 | 8 | -0.0017 | 0.3644 | 0.0116 | 0.7587 | 0.0000 | 0.0000 |

For AG with projections enabled minus disabled, conditional on one checkpoint, the intervals resample paired batches of simulated lives.

| Measure | Change | 95% interval | Positive batches |
| --- | ---: | ---: | ---: |
| Cue | 0.00408 | 0.00220 to 0.00563 | 7 |
| Kick | 0.00171 | 0.00020 to 0.00337 | 6 |
| No commands | 0.00714 | 0.00585 to 0.00837 | 8 |
| Free | -0.02578 | -0.04372 to -0.00872 | 1 |
| Recovery | -0.03318 | -0.05206 to -0.01308 | 2 |

## New readings arriving at irregular times

The irregular clock varies the time between packets from 20 to 80 ms. The regular clock uses 40 ms. Each visit spans 20 seconds. Within each row Shuffled reassigns the same private work among equal gaps. Stale and Cleared interfere with evidence and memory respectively.

| Run | Clock | Requested | Shuffled | None | All | Flat | Stale | Cleared | Private steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AY | irregular | 0.0842 | 0.0909 | 0.1166 | 0.0360 | 0.1016 | 0.0576 | -0.3304 | 216.9940 |
| AY | regular | 0.0817 | 0.0778 | 0.1490 | -0.0371 | 0.0892 | -0.1523 | -0.7027 | 248.7321 |
| AZ | irregular | 0.0815 | 0.1006 | 0.1237 | 0.0270 | 0.0815 | -0.0439 | -0.5567 | 386.8571 |
| AZ | regular | 0.0656 | 0.0645 | 0.1426 | 0.0290 | 0.0656 | -0.4996 | -0.7321 | 369.9405 |
| BA | irregular | 0.1266 | 0.1230 | 0.1213 | 0.0382 | 0.1106 | -0.0260 | -0.5428 | 542.5238 |
| BA | regular | 0.1025 | 0.1060 | 0.1395 | 0.0006 | 0.1077 | -0.5573 | -0.7489 | 637.1250 |
| BB | irregular | 0.1241 | 0.0984 | 0.1339 | 0.0624 | 0.1241 | -0.1650 | -0.7022 | 1043.5179 |
| BB | regular | 0.1004 | 0.1109 | 0.1350 | 0.0945 | 0.1004 | -0.7635 | -0.7493 | 1021.9405 |

### New arrival sequences and fresh starts

Four new groups of twelve starts. Each group uses a different irregular tape. The regular clock stays fixed. Wins count groups where requested steps outscored the indicated intervention. These groups reuse one set of weights per model.

| Run | Clock | Requested | Shuffled | No steps | Flat | All | Stale | Cleared | Wins vs shuffled | Wins vs none |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BA | irregular | 0.1295 | 0.1452 | 0.1532 | 0.1363 | 0.0687 | 0.0131 | -0.5215 | 0 | 0 |
| BA | regular | 0.1484 | 0.1400 | 0.1868 | 0.1479 | 0.0386 | -0.5611 | -0.7333 | 3 | 1 |
| BB | irregular | 0.1645 | 0.1362 | 0.1718 | 0.1645 | 0.0972 | -0.1041 | -0.6478 | 4 | 1 |
| BB | regular | 0.1445 | 0.1456 | 0.2060 | 0.1445 | 0.0925 | -0.7601 | -0.7370 | 2 | 0 |

| Run | Clock | Lag | Requested | Shuffled | No steps | Flat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BA | irregular | 0 ms | 0.1455 | 0.1529 | 0.1572 | 0.1412 |
| BA | irregular | 40 ms | 0.1135 | 0.1376 | 0.1492 | 0.1314 |
| BA | regular | 0 ms | 0.1728 | 0.1715 | 0.1752 | 0.1709 |
| BA | regular | 40 ms | 0.1240 | 0.1084 | 0.1983 | 0.1249 |
| BB | irregular | 0 ms | 0.1712 | 0.1543 | 0.1746 | 0.1712 |
| BB | irregular | 40 ms | 0.1578 | 0.1180 | 0.1689 | 0.1578 |
| BB | regular | 0 ms | 0.1647 | 0.1714 | 0.2144 | 0.1647 |
| BB | regular | 40 ms | 0.1243 | 0.1198 | 0.1976 | 0.1243 |

## Hidden preferences

[Design and matched controls](preference-design.md). The first test changes the goal by sign reversal. The cable test redraws the preferred position independently. Both interventions occur after the first ten seconds.

| Run | Center | Ring | Center scored on ring | Reversal |
| --- | ---: | ---: | ---: | ---: |
| RANK | 0.8747 | 0.6834 | -0.3912 | 0.4289 |
| W3072 | 0.9044 | 0.7855 | -0.4591 | 0.0368 |
| BC3072 | 0.9525 | 0.8902 | -0.5229 | 0.1263 |
| BD3072 | 0.9637 | 0.9772 | -0.5125 | 0.4069 |
| BE3072 | 0.9811 | 0.9406 | -0.5476 | 0.4952 |

On the original four families, use the old preference for reporting feedback after reversal and always score the new one.

| Run | Before | Next 2 s | With old feedback | Final 10 s | With old feedback | Benefit over 10 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RANK | 0.6771 | -0.2167 | -0.6060 | 0.4289 | -0.6064 | 1.0353 |
| W3072 | 0.3497 | -0.2002 | -0.4197 | 0.0368 | -0.4387 | 0.4755 |
| BC3072 | 0.4115 | -0.2163 | -0.4707 | 0.1263 | -0.4702 | 0.5965 |
| BD3072 | 0.7935 | -0.3741 | -0.6112 | 0.4069 | -0.6137 | 1.0206 |
| BE3072 | 0.7524 | -0.0728 | -0.5964 | 0.4952 | -0.5923 | 1.0874 |

On the held-out cable, replace the target with an independent continuous draw.

| Run | Before | Next 2 s | With old feedback | Final 10 s | With old feedback | Benefit over 10 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0.4772 | 0.2419 | 0.0431 | 0.4710 | 0.0516 | 0.4193 |
| BC3072 | 0.5617 | 0.2700 | 0.0451 | 0.5602 | 0.0427 | 0.5176 |
| BD3072 | 0.8486 | 0.3305 | -0.0206 | 0.7990 | -0.0285 | 0.8275 |
| BE3072 | 0.7939 | 0.4863 | -0.0024 | 0.8211 | -0.0058 | 0.8269 |

## What the chosen action changes

[Study design](effect-design.md). Sixteen new starts on seven bodies, two motor lags, eight checks per life and six independent alternative commands per check. After the first action each branch acts on its own observations. All use fresh packets. Each model produces its own histories.

| Run | Training target | Reference | Reward | 0 ms | 40 ms | Failures by body, 0 / 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 40 ms | Previous feedback | 0.2777 | 0.2805 | 0.2749 | Raw drone 177 / 188, Cartpole 89 / 62, Quad 143 / 148 |
| BM3072 | 40 ms | Previous feedback | 0.2929 | 0.3125 | 0.2733 | Raw drone 185 / 194, Cartpole 78 / 64, Quad 139 / 148 |
| BN3072 | 160 ms | Previous feedback | 0.2782 | 0.2997 | 0.2568 | Raw drone 191 / 196, Cartpole 58 / 66, Quad 145 / 156 |
| BO3072 | 160 ms | Alternatives | 0.2689 | 0.3002 | 0.2376 | Raw drone 175 / 194, Cartpole 72 / 90, Quad 143 / 154 |
| BP3072 | 40 ms | Alternatives | 0.2909 | 0.3288 | 0.2529 | Raw drone 171 / 189, Cartpole 64 / 78, Quad 142 / 158 |
| BU3072 | 160 ms | Previous feedback | 0.2861 | 0.3227 | 0.2495 | Raw drone 182 / 187, Cartpole 55 / 74, Quad 139 / 144 |
| BV3072 | 160 ms | Alternatives | 0.2734 | 0.3098 | 0.2371 | Raw drone 168 / 189, Cartpole 60 / 76, Quad 140 / 156 |
| BW3072 | 160 ms | Alternatives | 0.2860 | 0.3162 | 0.2558 | Raw drone 171 / 193, Cartpole 74 / 73, Quad 142 / 151 |

The horizon is elapsed physical time from issuing the command. A row outside the training horizon is a transfer test. The body baseline uses the other starts with the same body and lag. Lower Brier is better. Positive shuffle cost means the particular estimate helps compared with reassigning estimates between starts of the same age and body. A delayed command always ties at 40 ms.

### What happens if a forecast replaces one measurement?

Keep feedback at its previous value for one packet. Deliver predicted, unchanged or actual sensor readings. Score the next 160 ms from the command that prompted the forecast. In the matched comparison W acts throughout and only the forecast source differs. Gains are relative to unchanged readings. Error is mean absolute error per reading.

| Run | Lag | Error | No motion error | Predicted | Unchanged | Actual | Gain | Matched error | Matched gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.036014 | 0.028337 | 0.074398 | 0.076820 | 0.076161 | -0.002422 | 0.036014 | -0.002422 |
| W3072 | 40 | 0.032901 | 0.026466 | 0.046595 | 0.048650 | 0.048418 | -0.002055 | 0.032901 | -0.002055 |
| BM3072 | 0 | 0.036913 | 0.030302 | 0.099119 | 0.101055 | 0.101416 | -0.001936 | 0.035646 | -0.002101 |
| BM3072 | 40 | 0.033323 | 0.026192 | 0.042453 | 0.044258 | 0.044440 | -0.001805 | 0.032425 | -0.002028 |
| BN3072 | 0 | 0.037194 | 0.030893 | 0.077703 | 0.079940 | 0.080274 | -0.002237 | 0.035255 | -0.002215 |
| BN3072 | 40 | 0.033923 | 0.026809 | 0.016321 | 0.017815 | 0.018035 | -0.001494 | 0.032590 | -0.001880 |
| BO3072 | 0 | 0.036721 | 0.031277 | 0.096863 | 0.098624 | 0.099399 | -0.001760 | 0.035159 | -0.002017 |
| BO3072 | 40 | 0.034474 | 0.026851 | 0.027574 | 0.029110 | 0.029461 | -0.001536 | 0.032314 | -0.002102 |
| BP3072 | 0 | 0.035578 | 0.028544 | 0.111774 | 0.113343 | 0.113833 | -0.001569 | 0.034907 | -0.002572 |
| BP3072 | 40 | 0.033192 | 0.026628 | 0.040155 | 0.041853 | 0.042004 | -0.001698 | 0.032004 | -0.002053 |
| BU3072 | 0 | 0.036478 | 0.032812 | 0.100499 | 0.102603 | 0.103056 | -0.002104 | 0.033158 | -0.001760 |
| BU3072 | 40 | 0.029813 | 0.025562 | 0.026686 | 0.028005 | 0.028077 | -0.001319 | 0.029710 | -0.001540 |
| BV3072 | 0 | 0.032984 | 0.030488 | 0.093038 | 0.094770 | 0.095010 | -0.001732 | 0.031883 | -0.001758 |
| BV3072 | 40 | 0.028735 | 0.025550 | 0.016404 | 0.017493 | 0.017678 | -0.001089 | 0.029047 | -0.001819 |
| BW3072 | 0 | 0.034876 | 0.031059 | 0.108212 | 0.110481 | 0.110687 | -0.002269 | 0.032908 | -0.001981 |
| BW3072 | 40 | 0.032709 | 0.028271 | 0.036989 | 0.038521 | 0.038810 | -0.001532 | 0.030299 | -0.001884 |

BU and BV weight sensory errors by the sensitivity of subsequent rewards. BW receives another body's weights. They have the same direct control architecture as BN and BO. These isolated substitutions are diagnostic interventions. The direct controller itself has no mechanism to insert a sensor forecast during ordinary steering.

### Score over 40 ms

| Run | Lag | Predicted win | Actual | Ties | Brier | Body baseline | Shuffle cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.587427 | 0.634301 | 0.119048 | 0.199110 | 0.197424 | 0.001276 |
| BM3072 | 0 | 0.605172 | 0.639974 | 0.111793 | 0.199789 | 0.197465 | 0.001391 |
| BN3072 | 0 | 0.673426 | 0.649740 | 0.120536 | 0.194813 | 0.192303 | 0.001467 |
| BO3072 | 0 | 0.674099 | 0.652623 | 0.102865 | 0.198560 | 0.195221 | 0.001682 |
| BP3072 | 0 | 0.606859 | 0.639695 | 0.111979 | 0.200059 | 0.196665 | 0.001498 |
| BU3072 | 0 | 0.682223 | 0.648438 | 0.107143 | 0.200745 | 0.197207 | 0.000892 |
| BV3072 | 0 | 0.674419 | 0.626395 | 0.106213 | 0.208054 | 0.198974 | 0.000949 |
| BW3072 | 0 | 0.674490 | 0.648065 | 0.116815 | 0.196610 | 0.192989 | 0.001408 |
| W3072 | 40 | 0.566727 | 0.500000 | 1.000000 | 0.007472 | 0.000000 | 0.000000 |
| BM3072 | 40 | 0.576111 | 0.500000 | 1.000000 | 0.009279 | 0.000000 | 0.000000 |
| BN3072 | 40 | 0.666950 | 0.500000 | 1.000000 | 0.034093 | 0.000000 | 0.000000 |
| BO3072 | 40 | 0.663749 | 0.500000 | 1.000000 | 0.033411 | 0.000000 | 0.000000 |
| BP3072 | 40 | 0.576568 | 0.500000 | 1.000000 | 0.009325 | 0.000000 | 0.000000 |
| BU3072 | 40 | 0.675714 | 0.500000 | 1.000000 | 0.037476 | 0.000000 | 0.000000 |
| BV3072 | 40 | 0.667255 | 0.500000 | 1.000000 | 0.033992 | 0.000000 | 0.000000 |
| BW3072 | 40 | 0.665803 | 0.500000 | 1.000000 | 0.033948 | 0.000000 | 0.000000 |

Order counts all unequal outcome pairs across seven actions. Alternatives excludes the controller's own action. A predicted tie earns half credit. Small counts unequal pairs with gaps below 0.00001. Weighted uses the absolute reward gap. Effect compares the chosen return with the mean of the six alternatives. The last column gives the error of predicting no effect.

| Run | Lag | Pairs | Small | Order | Weighted | Alternatives | Effect | Estimate | MAE | Zero MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 16583 | 1734 | 0.4658 | 0.3666 | 0.4702 | 0.002636 | -0.000410 | 0.008646 | 0.004467 |
| BM3072 | 0 | 16715 | 1767 | 0.4585 | 0.4266 | 0.4639 | 0.002243 | -0.000846 | 0.009535 | 0.005231 |
| BN3072 | 0 | 16561 | 1766 | 0.4906 | 0.4507 | 0.4973 | 0.003251 | 0.001394 | 0.009117 | 0.004246 |
| BO3072 | 0 | 16888 | 1826 | 0.4970 | 0.4565 | 0.4953 | 0.004296 | 0.002108 | 0.009195 | 0.005258 |
| BP3072 | 0 | 16713 | 1780 | 0.4537 | 0.4105 | 0.4548 | 0.003129 | -0.000498 | 0.007382 | 0.004197 |
| BU3072 | 0 | 16800 | 1780 | 0.4968 | 0.4351 | 0.4966 | 0.003270 | 0.000913 | 0.009029 | 0.004231 |
| BV3072 | 0 | 16820 | 1753 | 0.4969 | 0.4220 | 0.4946 | 0.003186 | 0.001928 | 0.008211 | 0.003974 |
| BW3072 | 0 | 16625 | 1761 | 0.5029 | 0.4810 | 0.5002 | 0.002891 | 0.001796 | 0.008984 | 0.004695 |
| W3072 | 40 | 0 | 0 | — | — | — | 0.000000 | -0.000201 | 0.005386 | 0.000000 |
| BM3072 | 40 | 0 | 0 | — | — | — | 0.000000 | -0.000965 | 0.005072 | 0.000000 |
| BN3072 | 40 | 0 | 0 | — | — | — | 0.000000 | 0.001473 | 0.006151 | 0.000000 |
| BO3072 | 40 | 0 | 0 | — | — | — | 0.000000 | 0.002543 | 0.005690 | 0.000000 |
| BP3072 | 40 | 0 | 0 | — | — | — | 0.000000 | -0.000124 | 0.004179 | 0.000000 |
| BU3072 | 40 | 0 | 0 | — | — | — | 0.000000 | 0.001116 | 0.006421 | 0.000000 |
| BV3072 | 40 | 0 | 0 | — | — | — | 0.000000 | 0.002729 | 0.005969 | 0.000000 |
| BW3072 | 40 | 0 | 0 | — | — | — | 0.000000 | 0.002090 | 0.005577 | 0.000000 |

Matched comparison on W's histories. Only W acts and continues after each intervention. All readers see the same packets, commands, reward and alternatives. This changes the continuation policy for every other reader.

| Run | Lag | Order | Weighted | Alternatives | Effect MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.4658 | 0.3666 | 0.4702 | 0.008646 |
| BM3072 | 0 | 0.4467 | 0.3400 | 0.4508 | 0.008610 |
| BN3072 | 0 | 0.4810 | 0.3862 | 0.4869 | 0.009267 |
| BO3072 | 0 | 0.4996 | 0.3882 | 0.5015 | 0.008422 |
| BP3072 | 0 | 0.4570 | 0.4582 | 0.4570 | 0.007478 |
| BU3072 | 0 | 0.4843 | 0.3962 | 0.4912 | 0.008992 |
| BV3072 | 0 | 0.4958 | 0.4324 | 0.4967 | 0.008744 |
| BW3072 | 0 | 0.5046 | 0.4250 | 0.5052 | 0.008627 |
| W3072 | 40 | — | — | — | 0.005386 |
| BM3072 | 40 | — | — | — | 0.005189 |
| BN3072 | 40 | — | — | — | 0.006020 |
| BO3072 | 40 | — | — | — | 0.005503 |
| BP3072 | 40 | — | — | — | 0.004004 |
| BU3072 | 40 | — | — | — | 0.005926 |
| BV3072 | 40 | — | — | — | 0.005743 |
| BW3072 | 40 | — | — | — | 0.005626 |

On each policy's own visits, compare its estimated absolute error with its actual error when queried on the chosen command. Each model uses its own training reference. The centered models use three independent random comparisons. The direct readout predicts the same target without the query.

| Run | Lag | Estimated error | Query MAE | Direct MAE |
| --- | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.092018 | 0.115473 | 0.136322 |
| BM3072 | 0 | 0.088409 | 0.107234 | 0.129922 |
| BN3072 | 0 | 0.106255 | 0.114866 | 0.140059 |
| BO3072 | 0 | 0.019567 | 0.018783 | 0.012137 |
| BP3072 | 0 | 0.017083 | 0.017806 | 0.010341 |
| BU3072 | 0 | 0.108164 | 0.118643 | 0.142713 |
| BV3072 | 0 | 0.019353 | 0.018345 | 0.010887 |
| BW3072 | 0 | 0.019036 | 0.018655 | 0.010999 |
| W3072 | 40 | 0.093954 | 0.110805 | 0.129943 |
| BM3072 | 40 | 0.090838 | 0.106316 | 0.130467 |
| BN3072 | 40 | 0.109785 | 0.122123 | 0.146194 |
| BO3072 | 40 | 0.021223 | 0.017198 | 0.009631 |
| BP3072 | 40 | 0.018559 | 0.017472 | 0.008310 |
| BU3072 | 40 | 0.112257 | 0.123682 | 0.149267 |
| BV3072 | 40 | 0.020913 | 0.017086 | 0.009711 |
| BW3072 | 40 | 0.021057 | 0.018110 | 0.009561 |

### Score over 80 ms

| Run | Lag | Predicted win | Actual | Ties | Brier | Body baseline | Shuffle cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.587427 | 0.649926 | 0.115699 | 0.196781 | 0.191485 | 0.001272 |
| BM3072 | 0 | 0.605172 | 0.657273 | 0.109561 | 0.196509 | 0.191026 | 0.001422 |
| BN3072 | 0 | 0.673426 | 0.662481 | 0.115885 | 0.190181 | 0.187865 | 0.001943 |
| BO3072 | 0 | 0.674099 | 0.669271 | 0.097098 | 0.193196 | 0.189460 | 0.002175 |
| BP3072 | 0 | 0.606859 | 0.660714 | 0.109747 | 0.196042 | 0.188096 | 0.001516 |
| BU3072 | 0 | 0.682223 | 0.666295 | 0.102679 | 0.193840 | 0.191849 | 0.001312 |
| BV3072 | 0 | 0.674419 | 0.649647 | 0.103981 | 0.200165 | 0.190467 | 0.000586 |
| BW3072 | 0 | 0.674490 | 0.666481 | 0.111235 | 0.190897 | 0.186225 | 0.001301 |
| W3072 | 40 | 0.566727 | 0.628162 | 0.116071 | 0.206746 | 0.199984 | -0.000257 |
| BM3072 | 40 | 0.576111 | 0.627325 | 0.127418 | 0.201008 | 0.196729 | 0.000803 |
| BN3072 | 40 | 0.666950 | 0.631603 | 0.133371 | 0.199313 | 0.195818 | 0.000412 |
| BO3072 | 40 | 0.663749 | 0.633557 | 0.132068 | 0.198932 | 0.193447 | 0.000502 |
| BP3072 | 40 | 0.576568 | 0.627697 | 0.131882 | 0.202111 | 0.195585 | -0.000650 |
| BU3072 | 40 | 0.675714 | 0.621373 | 0.125186 | 0.206056 | 0.199047 | 0.001389 |
| BV3072 | 40 | 0.667255 | 0.630766 | 0.129464 | 0.200270 | 0.193394 | 0.001296 |
| BW3072 | 40 | 0.665803 | 0.617374 | 0.123884 | 0.207127 | 0.198057 | 0.000905 |

Order counts all unequal outcome pairs across seven actions. Alternatives excludes the controller's own action. A predicted tie earns half credit. Small counts unequal pairs with gaps below 0.00001. Weighted uses the absolute reward gap. Effect compares the chosen return with the mean of the six alternatives. The last column gives the error of predicting no effect.

| Run | Lag | Pairs | Small | Order | Weighted | Alternatives | Effect | Estimate | MAE | Zero MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 16646 | 993 | 0.4578 | 0.3886 | 0.4606 | 0.004786 | -0.000410 | 0.010796 | 0.007073 |
| BM3072 | 0 | 16757 | 1001 | 0.4486 | 0.4276 | 0.4562 | 0.004645 | -0.000846 | 0.011798 | 0.007859 |
| BN3072 | 0 | 16647 | 1003 | 0.4800 | 0.4460 | 0.4842 | 0.006044 | 0.001394 | 0.012215 | 0.008011 |
| BO3072 | 0 | 16994 | 1091 | 0.4851 | 0.4461 | 0.4827 | 0.006771 | 0.002108 | 0.011554 | 0.008239 |
| BP3072 | 0 | 16755 | 955 | 0.4431 | 0.4085 | 0.4475 | 0.005452 | -0.000498 | 0.010228 | 0.007304 |
| BU3072 | 0 | 16884 | 1000 | 0.4861 | 0.4307 | 0.4863 | 0.005676 | 0.000913 | 0.011751 | 0.007524 |
| BV3072 | 0 | 16862 | 972 | 0.4824 | 0.4340 | 0.4825 | 0.005824 | 0.001928 | 0.010639 | 0.007045 |
| BW3072 | 0 | 16730 | 991 | 0.4878 | 0.4574 | 0.4856 | 0.005737 | 0.001796 | 0.011165 | 0.007640 |
| W3072 | 40 | 16629 | 2320 | 0.4850 | 0.4502 | 0.4865 | 0.001607 | -0.000201 | 0.006822 | 0.002136 |
| BM3072 | 40 | 16421 | 2234 | 0.4924 | 0.4526 | 0.4970 | 0.001504 | -0.000965 | 0.006345 | 0.002017 |
| BN3072 | 40 | 16313 | 2361 | 0.5287 | 0.5106 | 0.5292 | 0.001673 | 0.001473 | 0.007290 | 0.002141 |
| BO3072 | 40 | 16335 | 2161 | 0.5180 | 0.4727 | 0.5205 | 0.001460 | 0.002543 | 0.006817 | 0.002085 |
| BP3072 | 40 | 16331 | 2202 | 0.4745 | 0.4080 | 0.4750 | 0.001383 | -0.000124 | 0.005436 | 0.001969 |
| BU3072 | 40 | 16463 | 2115 | 0.5249 | 0.5233 | 0.5277 | 0.001967 | 0.001116 | 0.007851 | 0.002588 |
| BV3072 | 40 | 16380 | 2254 | 0.5191 | 0.4600 | 0.5203 | 0.001466 | 0.002729 | 0.006889 | 0.001937 |
| BW3072 | 40 | 16485 | 2327 | 0.5081 | 0.5184 | 0.5089 | 0.001709 | 0.002090 | 0.006858 | 0.002322 |

Matched comparison on W's histories. Only W acts and continues after each intervention. All readers see the same packets, commands, reward and alternatives. This changes the continuation policy for every other reader.

| Run | Lag | Order | Weighted | Alternatives | Effect MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.4578 | 0.3886 | 0.4606 | 0.010796 |
| BM3072 | 0 | 0.4367 | 0.3718 | 0.4413 | 0.010731 |
| BN3072 | 0 | 0.4693 | 0.4181 | 0.4749 | 0.011160 |
| BO3072 | 0 | 0.4874 | 0.4207 | 0.4900 | 0.010399 |
| BP3072 | 0 | 0.4483 | 0.4236 | 0.4495 | 0.009668 |
| BU3072 | 0 | 0.4717 | 0.4209 | 0.4791 | 0.010947 |
| BV3072 | 0 | 0.4815 | 0.4486 | 0.4826 | 0.010654 |
| BW3072 | 0 | 0.4919 | 0.4443 | 0.4924 | 0.010541 |
| W3072 | 40 | 0.4850 | 0.4502 | 0.4865 | 0.006822 |
| BM3072 | 40 | 0.4859 | 0.4372 | 0.4912 | 0.006703 |
| BN3072 | 40 | 0.5035 | 0.4493 | 0.5072 | 0.007307 |
| BO3072 | 40 | 0.5336 | 0.5105 | 0.5367 | 0.006670 |
| BP3072 | 40 | 0.4839 | 0.4623 | 0.4870 | 0.005497 |
| BU3072 | 40 | 0.4982 | 0.4442 | 0.5006 | 0.007270 |
| BV3072 | 40 | 0.5205 | 0.4731 | 0.5196 | 0.006880 |
| BW3072 | 40 | 0.5254 | 0.4589 | 0.5244 | 0.006722 |

On each policy's own visits, compare its estimated absolute error with its actual error when queried on the chosen command. Each model uses its own training reference. The centered models use three independent random comparisons. The direct readout predicts the same target without the query.

| Run | Lag | Estimated error | Query MAE | Direct MAE |
| --- | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.092018 | 0.121817 | 0.142752 |
| BM3072 | 0 | 0.088409 | 0.112727 | 0.134851 |
| BN3072 | 0 | 0.106255 | 0.116752 | 0.141731 |
| BO3072 | 0 | 0.019567 | 0.020425 | 0.013828 |
| BP3072 | 0 | 0.017083 | 0.019581 | 0.012512 |
| BU3072 | 0 | 0.108164 | 0.120237 | 0.143734 |
| BV3072 | 0 | 0.019353 | 0.019916 | 0.012512 |
| BW3072 | 0 | 0.019036 | 0.020311 | 0.012466 |
| W3072 | 40 | 0.093954 | 0.115846 | 0.135244 |
| BM3072 | 40 | 0.090838 | 0.112159 | 0.136213 |
| BN3072 | 40 | 0.109785 | 0.122408 | 0.146592 |
| BO3072 | 40 | 0.021223 | 0.017287 | 0.009964 |
| BP3072 | 40 | 0.018559 | 0.018033 | 0.008997 |
| BU3072 | 40 | 0.112257 | 0.123374 | 0.149182 |
| BV3072 | 40 | 0.020913 | 0.017483 | 0.009824 |
| BW3072 | 40 | 0.021057 | 0.018791 | 0.010018 |

### Score over 120 ms

| Run | Lag | Predicted win | Actual | Ties | Brier | Body baseline | Shuffle cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.587427 | 0.650298 | 0.115699 | 0.196911 | 0.190837 | 0.001349 |
| BM3072 | 0 | 0.605172 | 0.655785 | 0.103981 | 0.198393 | 0.191854 | 0.001490 |
| BN3072 | 0 | 0.673426 | 0.666667 | 0.111235 | 0.189447 | 0.187131 | 0.002062 |
| BO3072 | 0 | 0.674099 | 0.672061 | 0.094866 | 0.192980 | 0.187976 | 0.001799 |
| BP3072 | 0 | 0.606859 | 0.663318 | 0.104167 | 0.196919 | 0.187829 | 0.001638 |
| BU3072 | 0 | 0.682223 | 0.670759 | 0.101562 | 0.192334 | 0.189547 | 0.001279 |
| BV3072 | 0 | 0.674419 | 0.652251 | 0.096168 | 0.201335 | 0.190467 | 0.000679 |
| BW3072 | 0 | 0.674490 | 0.669085 | 0.109003 | 0.190706 | 0.185844 | 0.001204 |
| W3072 | 40 | 0.566727 | 0.638951 | 0.111607 | 0.206607 | 0.196016 | -0.000313 |
| BM3072 | 40 | 0.576111 | 0.638114 | 0.122954 | 0.201461 | 0.193856 | 0.000694 |
| BN3072 | 40 | 0.666950 | 0.649182 | 0.126488 | 0.194150 | 0.190962 | 0.000302 |
| BO3072 | 40 | 0.663749 | 0.648438 | 0.129836 | 0.194272 | 0.189012 | 0.000742 |
| BP3072 | 40 | 0.576568 | 0.635417 | 0.122768 | 0.204100 | 0.194350 | -0.000447 |
| BU3072 | 40 | 0.675714 | 0.635138 | 0.120722 | 0.201705 | 0.195330 | 0.001445 |
| BV3072 | 40 | 0.667255 | 0.639695 | 0.122768 | 0.199163 | 0.189968 | 0.001327 |
| BW3072 | 40 | 0.665803 | 0.635045 | 0.118304 | 0.202356 | 0.193876 | 0.000955 |

Order counts all unequal outcome pairs across seven actions. Alternatives excludes the controller's own action. A predicted tie earns half credit. Small counts unequal pairs with gaps below 0.00001. Weighted uses the absolute reward gap. Effect compares the chosen return with the mean of the six alternatives. The last column gives the error of predicting no effect.

| Run | Lag | Pairs | Small | Order | Weighted | Alternatives | Effect | Estimate | MAE | Zero MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 16646 | 601 | 0.4626 | 0.4016 | 0.4660 | 0.005419 | -0.000410 | 0.011706 | 0.008224 |
| BM3072 | 0 | 16862 | 659 | 0.4457 | 0.4371 | 0.4533 | 0.005713 | -0.000846 | 0.012786 | 0.009060 |
| BN3072 | 0 | 16732 | 673 | 0.4813 | 0.4654 | 0.4851 | 0.006803 | 0.001394 | 0.012978 | 0.009059 |
| BO3072 | 0 | 17036 | 688 | 0.4819 | 0.4769 | 0.4797 | 0.007206 | 0.002108 | 0.012497 | 0.009479 |
| BP3072 | 0 | 16860 | 647 | 0.4399 | 0.4108 | 0.4472 | 0.006416 | -0.000498 | 0.011318 | 0.008598 |
| BU3072 | 0 | 16905 | 658 | 0.4844 | 0.4553 | 0.4855 | 0.006296 | 0.000913 | 0.012845 | 0.008910 |
| BV3072 | 0 | 17009 | 719 | 0.4758 | 0.4594 | 0.4756 | 0.006866 | 0.001928 | 0.011622 | 0.008410 |
| BW3072 | 0 | 16772 | 658 | 0.4844 | 0.4711 | 0.4811 | 0.006948 | 0.001796 | 0.012125 | 0.008913 |
| W3072 | 40 | 16713 | 1233 | 0.4724 | 0.4396 | 0.4754 | 0.003885 | -0.000201 | 0.009400 | 0.005225 |
| BM3072 | 40 | 16505 | 1131 | 0.4810 | 0.4383 | 0.4848 | 0.003436 | -0.000965 | 0.008566 | 0.004809 |
| BN3072 | 40 | 16440 | 1289 | 0.5141 | 0.5322 | 0.5146 | 0.003688 | 0.001473 | 0.009637 | 0.005418 |
| BO3072 | 40 | 16377 | 1125 | 0.5032 | 0.4682 | 0.5064 | 0.003613 | 0.002543 | 0.009069 | 0.005083 |
| BP3072 | 40 | 16500 | 1238 | 0.4671 | 0.4132 | 0.4679 | 0.003328 | -0.000124 | 0.007686 | 0.004716 |
| BU3072 | 40 | 16547 | 1109 | 0.5075 | 0.5323 | 0.5113 | 0.004011 | 0.001116 | 0.009812 | 0.005440 |
| BV3072 | 40 | 16506 | 1193 | 0.5008 | 0.4588 | 0.5034 | 0.003416 | 0.002729 | 0.009203 | 0.005088 |
| BW3072 | 40 | 16590 | 1277 | 0.4928 | 0.4949 | 0.4946 | 0.003618 | 0.002090 | 0.008829 | 0.005067 |

Matched comparison on W's histories. Only W acts and continues after each intervention. All readers see the same packets, commands, reward and alternatives. This changes the continuation policy for every other reader.

| Run | Lag | Order | Weighted | Alternatives | Effect MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.4626 | 0.4016 | 0.4660 | 0.011706 |
| BM3072 | 0 | 0.4390 | 0.3851 | 0.4433 | 0.011651 |
| BN3072 | 0 | 0.4680 | 0.4399 | 0.4741 | 0.011912 |
| BO3072 | 0 | 0.4884 | 0.4587 | 0.4921 | 0.011195 |
| BP3072 | 0 | 0.4475 | 0.4189 | 0.4492 | 0.010572 |
| BU3072 | 0 | 0.4685 | 0.4375 | 0.4764 | 0.011720 |
| BV3072 | 0 | 0.4809 | 0.4548 | 0.4829 | 0.011380 |
| BW3072 | 0 | 0.4898 | 0.4681 | 0.4912 | 0.011311 |
| W3072 | 40 | 0.4724 | 0.4396 | 0.4754 | 0.009400 |
| BM3072 | 40 | 0.4707 | 0.4298 | 0.4780 | 0.009283 |
| BN3072 | 40 | 0.4853 | 0.4459 | 0.4907 | 0.009672 |
| BO3072 | 40 | 0.5172 | 0.5085 | 0.5229 | 0.009088 |
| BP3072 | 40 | 0.4748 | 0.4586 | 0.4792 | 0.008169 |
| BU3072 | 40 | 0.4815 | 0.4406 | 0.4866 | 0.009682 |
| BV3072 | 40 | 0.5050 | 0.4797 | 0.5063 | 0.009263 |
| BW3072 | 40 | 0.5103 | 0.4731 | 0.5097 | 0.009091 |

On each policy's own visits, compare its estimated absolute error with its actual error when queried on the chosen command. Each model uses its own training reference. The centered models use three independent random comparisons. The direct readout predicts the same target without the query.

| Run | Lag | Estimated error | Query MAE | Direct MAE |
| --- | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.092018 | 0.128519 | 0.149250 |
| BM3072 | 0 | 0.088409 | 0.119214 | 0.140931 |
| BN3072 | 0 | 0.106255 | 0.120009 | 0.144826 |
| BO3072 | 0 | 0.019567 | 0.020984 | 0.014368 |
| BP3072 | 0 | 0.017083 | 0.020207 | 0.013380 |
| BU3072 | 0 | 0.108164 | 0.122276 | 0.145728 |
| BV3072 | 0 | 0.019353 | 0.020386 | 0.013330 |
| BW3072 | 0 | 0.019036 | 0.021038 | 0.013056 |
| W3072 | 40 | 0.093954 | 0.122721 | 0.142032 |
| BM3072 | 40 | 0.090838 | 0.119120 | 0.142852 |
| BN3072 | 40 | 0.109785 | 0.125461 | 0.149830 |
| BO3072 | 40 | 0.021223 | 0.018392 | 0.011602 |
| BP3072 | 40 | 0.018559 | 0.019205 | 0.010713 |
| BU3072 | 40 | 0.112257 | 0.127749 | 0.152974 |
| BV3072 | 40 | 0.020913 | 0.018736 | 0.011422 |
| BW3072 | 40 | 0.021057 | 0.019646 | 0.011184 |

### Score over 160 ms

| Run | Lag | Predicted win | Actual | Ties | Brier | Body baseline | Shuffle cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.587427 | 0.647786 | 0.109933 | 0.199197 | 0.193376 | 0.001348 |
| BM3072 | 0 | 0.605172 | 0.654576 | 0.092634 | 0.202006 | 0.194061 | 0.001011 |
| BN3072 | 0 | 0.673426 | 0.662946 | 0.105655 | 0.192128 | 0.189449 | 0.002284 |
| BO3072 | 0 | 0.674099 | 0.666667 | 0.089286 | 0.196914 | 0.191020 | 0.001641 |
| BP3072 | 0 | 0.606859 | 0.664435 | 0.099330 | 0.197704 | 0.187042 | 0.001491 |
| BU3072 | 0 | 0.682223 | 0.671317 | 0.099330 | 0.192691 | 0.189646 | 0.001447 |
| BV3072 | 0 | 0.674419 | 0.654483 | 0.090588 | 0.201915 | 0.191061 | 0.000654 |
| BW3072 | 0 | 0.674490 | 0.671317 | 0.101190 | 0.191969 | 0.187216 | 0.000870 |
| W3072 | 40 | 0.566727 | 0.638951 | 0.106027 | 0.208254 | 0.197070 | -0.000199 |
| BM3072 | 40 | 0.576111 | 0.635510 | 0.115141 | 0.204537 | 0.195986 | 0.000413 |
| BN3072 | 40 | 0.666950 | 0.642113 | 0.122024 | 0.198214 | 0.193231 | 0.000481 |
| BO3072 | 40 | 0.663749 | 0.640997 | 0.125000 | 0.198562 | 0.192545 | 0.001012 |
| BP3072 | 40 | 0.576568 | 0.636347 | 0.121652 | 0.205029 | 0.194254 | -0.000675 |
| BU3072 | 40 | 0.675714 | 0.636068 | 0.116257 | 0.202676 | 0.195854 | 0.001580 |
| BV3072 | 40 | 0.667255 | 0.636905 | 0.119420 | 0.201877 | 0.191549 | 0.001000 |
| BW3072 | 40 | 0.665803 | 0.635603 | 0.114955 | 0.203278 | 0.194969 | 0.000877 |

Order counts all unequal outcome pairs across seven actions. Alternatives excludes the controller's own action. A predicted tie earns half credit. Small counts unequal pairs with gaps below 0.00001. Weighted uses the absolute reward gap. Effect compares the chosen return with the mean of the six alternatives. The last column gives the error of predicting no effect.

| Run | Lag | Pairs | Small | Order | Weighted | Alternatives | Effect | Estimate | MAE | Zero MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 16752 | 507 | 0.4649 | 0.4185 | 0.4675 | 0.005829 | -0.000410 | 0.012159 | 0.008785 |
| BM3072 | 0 | 17073 | 622 | 0.4436 | 0.4397 | 0.4515 | 0.006007 | -0.000846 | 0.013319 | 0.009696 |
| BN3072 | 0 | 16837 | 615 | 0.4774 | 0.4837 | 0.4815 | 0.006850 | 0.001394 | 0.013287 | 0.009529 |
| BO3072 | 0 | 17141 | 599 | 0.4785 | 0.4975 | 0.4776 | 0.007242 | 0.002108 | 0.013386 | 0.010498 |
| BP3072 | 0 | 16947 | 531 | 0.4396 | 0.4116 | 0.4475 | 0.007173 | -0.000498 | 0.011975 | 0.009358 |
| BU3072 | 0 | 16947 | 497 | 0.4826 | 0.4775 | 0.4846 | 0.006727 | 0.000913 | 0.013418 | 0.009703 |
| BV3072 | 0 | 17114 | 616 | 0.4765 | 0.4755 | 0.4769 | 0.007186 | 0.001928 | 0.012517 | 0.009417 |
| BW3072 | 0 | 16919 | 558 | 0.4839 | 0.4845 | 0.4824 | 0.007218 | 0.001796 | 0.012334 | 0.009223 |
| W3072 | 40 | 16818 | 781 | 0.4684 | 0.4299 | 0.4724 | 0.004951 | -0.000201 | 0.010976 | 0.007149 |
| BM3072 | 40 | 16652 | 800 | 0.4808 | 0.4721 | 0.4861 | 0.004625 | -0.000965 | 0.009991 | 0.006569 |
| BN3072 | 40 | 16524 | 795 | 0.5104 | 0.5347 | 0.5138 | 0.004588 | 0.001473 | 0.011247 | 0.007460 |
| BO3072 | 40 | 16464 | 698 | 0.4964 | 0.4829 | 0.5004 | 0.004652 | 0.002543 | 0.010697 | 0.007106 |
| BP3072 | 40 | 16521 | 715 | 0.4607 | 0.4278 | 0.4611 | 0.004436 | -0.000124 | 0.009331 | 0.006599 |
| BU3072 | 40 | 16631 | 719 | 0.5026 | 0.5279 | 0.5066 | 0.005065 | 0.001116 | 0.011400 | 0.007436 |
| BV3072 | 40 | 16569 | 695 | 0.4943 | 0.4699 | 0.4971 | 0.004804 | 0.002729 | 0.010776 | 0.007059 |
| BW3072 | 40 | 16653 | 859 | 0.4869 | 0.4971 | 0.4892 | 0.004736 | 0.002090 | 0.010059 | 0.006662 |

Matched comparison on W's histories. Only W acts and continues after each intervention. All readers see the same packets, commands, reward and alternatives. This changes the continuation policy for every other reader.

| Run | Lag | Order | Weighted | Alternatives | Effect MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.4649 | 0.4185 | 0.4675 | 0.012159 |
| BM3072 | 0 | 0.4422 | 0.3978 | 0.4469 | 0.012077 |
| BN3072 | 0 | 0.4665 | 0.4598 | 0.4718 | 0.012325 |
| BO3072 | 0 | 0.4871 | 0.4687 | 0.4913 | 0.011547 |
| BP3072 | 0 | 0.4488 | 0.4121 | 0.4503 | 0.010989 |
| BU3072 | 0 | 0.4695 | 0.4546 | 0.4764 | 0.012099 |
| BV3072 | 0 | 0.4801 | 0.4637 | 0.4835 | 0.011680 |
| BW3072 | 0 | 0.4899 | 0.4765 | 0.4923 | 0.011652 |
| W3072 | 40 | 0.4684 | 0.4299 | 0.4724 | 0.010976 |
| BM3072 | 40 | 0.4671 | 0.4251 | 0.4748 | 0.010919 |
| BN3072 | 40 | 0.4785 | 0.4420 | 0.4839 | 0.011202 |
| BO3072 | 40 | 0.5104 | 0.5307 | 0.5164 | 0.010608 |
| BP3072 | 40 | 0.4733 | 0.4862 | 0.4771 | 0.009769 |
| BU3072 | 40 | 0.4739 | 0.4381 | 0.4786 | 0.011167 |
| BV3072 | 40 | 0.4991 | 0.5131 | 0.5006 | 0.010757 |
| BW3072 | 40 | 0.5013 | 0.4980 | 0.5011 | 0.010639 |

On each policy's own visits, compare its estimated absolute error with its actual error when queried on the chosen command. Each model uses its own training reference. The centered models use three independent random comparisons. The direct readout predicts the same target without the query.

| Run | Lag | Estimated error | Query MAE | Direct MAE |
| --- | ---: | ---: | ---: | ---: |
| W3072 | 0 | 0.092018 | 0.135300 | 0.155881 |
| BM3072 | 0 | 0.088409 | 0.126100 | 0.147780 |
| BN3072 | 0 | 0.106255 | 0.124985 | 0.148816 |
| BO3072 | 0 | 0.019567 | 0.021596 | 0.015108 |
| BP3072 | 0 | 0.017083 | 0.020641 | 0.013955 |
| BU3072 | 0 | 0.108164 | 0.125516 | 0.148763 |
| BV3072 | 0 | 0.019353 | 0.021189 | 0.014113 |
| BW3072 | 0 | 0.019036 | 0.021210 | 0.013081 |
| W3072 | 40 | 0.093954 | 0.130593 | 0.149804 |
| BM3072 | 40 | 0.090838 | 0.126630 | 0.149738 |
| BN3072 | 40 | 0.109785 | 0.130433 | 0.154957 |
| BO3072 | 40 | 0.021223 | 0.019309 | 0.013042 |
| BP3072 | 40 | 0.018559 | 0.020214 | 0.012095 |
| BU3072 | 40 | 0.112257 | 0.134183 | 0.159138 |
| BV3072 | 40 | 0.020913 | 0.019497 | 0.012581 |
| BW3072 | 40 | 0.021057 | 0.020206 | 0.012098 |

## Thinking without a new reading

All seven [training schedules](private-design.md) use the same parent. In these tests the second call has no new evidence. Scores below subtract 0.005 per extra call, averaged over cycles. Read each model against its own controls. The percentage is the probability of receiving a reading in training.

| Run | Training | Calls | Requested | Shuffled | Even | Exchanged | No extra | Every time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W | 80% | 1.940 | 0.09209 | 0.09020 | 0.11960 | 0.09348 | 0.16916 | 0.05598 |
| BT | 0% | 1.273 | 0.13751 | 0.16997 | 0.15491 | 0.15142 | 0.15904 | 0.04582 |
| BL | 100% | 1.568 | -0.01049 | -0.01832 | -0.00724 | -0.04862 | 0.14949 | -0.28596 |
| AQ | 80% | 1.529 | 0.15698 | 0.13319 | 0.14052 | 0.13176 | 0.17036 | -0.02066 |
| BR | 20% | 1.464 | 0.16875 | 0.16966 | 0.17078 | 0.16706 | 0.14112 | 0.15217 |
| BQ | 0% | 1.441 | 0.16987 | 0.18591 | 0.18709 | 0.17650 | 0.15654 | 0.15252 |
| BS | 0% | 1.562 | 0.16436 | 0.16990 | 0.16420 | 0.17120 | 0.12691 | 0.16418 |

Raw reward split by motor lag. At the requested times, retain both effects of the call, retain only the recurrent update, send only the new command or remove both effects. The last must give the same physical trajectory as skipping all extra work. Fresh admits a real midpoint reading on the same schedule.

| Run | Lag | Both | State only | Command only | Neither | Fresh | Stale | Shuffled | Exchanged | Every time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W | 0 | 0.14346 | 0.08166 | 0.01600 | 0.19046 | 0.24425 | 0.17173 | 0.15505 | 0.15497 | 0.13061 |
| W | 40 | 0.05012 | -0.04910 | -0.04015 | 0.14785 | 0.23238 | 0.04854 | 0.03474 | 0.04139 | -0.00866 |
| BT | 0 | 0.13492 | 0.13366 | 0.14987 | 0.16971 | 0.16905 | 0.14444 | 0.16416 | 0.15980 | 0.09630 |
| BT | 40 | 0.14283 | 0.13257 | 0.11290 | 0.14837 | 0.15896 | 0.13948 | 0.17850 | 0.14577 | 0.00533 |
| BL | 0 | 0.08033 | -0.01691 | 0.12045 | 0.16111 | 0.24204 | 0.07785 | 0.03850 | 0.02557 | -0.19358 |
| BL | 40 | -0.09564 | -0.15360 | 0.03399 | 0.13788 | 0.18046 | -0.08231 | -0.06945 | -0.11714 | -0.36833 |
| AQ | 0 | 0.20823 | 0.14506 | 0.12390 | 0.16311 | 0.22252 | 0.18834 | 0.17654 | 0.17068 | 0.05938 |
| AQ | 40 | 0.11101 | 0.02761 | 0.08386 | 0.17761 | 0.19288 | 0.09166 | 0.09512 | 0.09813 | -0.09070 |
| BR | 0 | 0.19456 | 0.16947 | 0.12392 | 0.13337 | 0.16909 | 0.18544 | 0.19858 | 0.19011 | 0.16402 |
| BR | 40 | 0.14758 | 0.13367 | 0.09775 | 0.14888 | 0.19119 | 0.15773 | 0.14539 | 0.14866 | 0.15032 |
| BQ | 0 | 0.17511 | 0.18642 | 0.16506 | 0.15610 | 0.17002 | 0.13407 | 0.20060 | 0.19083 | 0.18177 |
| BQ | 40 | 0.16905 | 0.14855 | 0.15473 | 0.15699 | 0.20926 | 0.17218 | 0.17563 | 0.16658 | 0.13326 |
| BS | 0 | 0.18813 | 0.16390 | 0.05589 | 0.10880 | 0.18882 | 0.16847 | 0.19140 | 0.18067 | 0.19550 |
| BS | 40 | 0.14621 | 0.11971 | 0.06658 | 0.14502 | 0.20871 | 0.15050 | 0.15403 | 0.16735 | 0.14286 |

### Is the value estimate useful even if the schedule is weak?

From one identical history, grant and deny the update, then follow each continuation for four cycles. High and low refer to equal halves of the request probabilities within body, motor lag and decision time. Order compares starts in those same groups. Weighted order gives more importance to larger outcome differences. No delayed action can change the first cycle's physical return.

| Run | Lag | Checks | Request | First cycle | Net | Low | High | Order | Weighted | Estimate | Training target | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W | 0 | 2464 | 0.909238 | 0.000893 | 0.005567 | 0.006408 | 0.004726 | 0.523085 | 0.501766 | — | — | — |
| W | 40 | 2464 | 0.906300 | 0.000000 | 0.008310 | 0.008721 | 0.007898 | 0.509036 | 0.502060 | — | — | — |
| BT | 0 | 2464 | 0.327249 | 0.000163 | -0.002008 | -0.001138 | -0.002879 | 0.506244 | 0.500482 | — | — | — |
| BT | 40 | 2464 | 0.322491 | 0.000000 | -0.003309 | -0.002512 | -0.004106 | 0.488875 | 0.501429 | — | — | — |
| BL | 0 | 2464 | 0.589934 | 0.000527 | -0.004847 | -0.007979 | -0.001716 | 0.534823 | 0.536694 | 0.010675 | -0.004847 | 0.062303 |
| BL | 40 | 2464 | 0.617987 | 0.000000 | -0.006691 | -0.007946 | -0.005435 | 0.510663 | 0.509868 | 0.013719 | -0.006691 | 0.059762 |
| AQ | 0 | 2464 | 0.544942 | 0.000203 | 0.000791 | -0.002903 | 0.004484 | 0.517583 | 0.534734 | 0.005480 | 0.000791 | 0.051065 |
| AQ | 40 | 2464 | 0.571244 | 0.000000 | 0.003362 | -0.000681 | 0.007406 | 0.518035 | 0.539995 | 0.008241 | 0.003362 | 0.054716 |
| BR | 0 | 2464 | 0.479026 | 0.000274 | 0.003798 | -0.003865 | 0.011461 | 0.530267 | 0.580726 | -0.001899 | 0.003798 | 0.041983 |
| BR | 40 | 2464 | 0.481204 | 0.000000 | 0.000963 | -0.003013 | 0.004939 | 0.532824 | 0.545712 | -0.001748 | 0.000963 | 0.038542 |
| BQ | 0 | 2464 | 0.461224 | 0.000168 | 0.000547 | -0.001259 | 0.002353 | 0.514532 | 0.521074 | -0.003973 | 0.000547 | 0.033694 |
| BQ | 40 | 2464 | 0.444199 | 0.000000 | -0.001043 | -0.001465 | -0.000621 | 0.511645 | 0.491964 | -0.005789 | -0.001043 | 0.035286 |
| BS | 0 | 2464 | 0.567457 | 0.000063 | 0.007466 | 0.000509 | 0.014424 | 0.522852 | 0.563761 | 0.007933 | 0.012196 | 0.041782 |
| BS | 40 | 2464 | 0.582682 | 0.000000 | 0.002590 | -0.005417 | 0.010598 | 0.543356 | 0.580513 | 0.009463 | 0.007278 | 0.043777 |

The estimate converts the logit to reward units only when trained to regress gain. BS was trained without a fee. The descriptive net column charges all schedules equally. Stale and Fresh in the preceding table have matching clock and feedback windows. Repeating without a reading changes these windows too.

Diagnostic change to the request probability of BQ only. Sharpen the logit fivefold and separately match that run's new budget. All forced one- and two-call controls must reproduce identical physical results.

| Run | Calls | Net | Shuffled | Even | Exchanged | No extra | Every time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ | 1.4412 | 0.169871 | 0.185912 | 0.187090 | 0.176496 | 0.156543 | 0.152517 |
| BQ ×5 | 1.2964 | 0.176518 | 0.188135 | 0.173901 | 0.187629 | 0.156543 | 0.152517 |

## How each checkpoint was trained

A checkpoint label gives the pilot and saved step. Goal updates is the planned optimizer schedule even for an intermediate checkpoint. The stream controls world draws. The source checkpoint supplies initial weights, never a live teacher. Exact schedules and identities are in the development index.

| Checkpoint | Source | Parameters | Clock | Data variant | Batch × steps | Prediction updates | Goal updates | Stream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A3072 | — | 6,984 | fixed | 0 | 256 × 40 | 0 | 3072 | 0 |
| B3072 | — | 6,984 | fixed | 1 | 256 × 40 | 0 | 3072 | 0 |
| C3840 | — | 26,248 | fixed | 1 | 256 × 40 | 768 | 3072 | 0 |
| D4096 | — | 6,984 | fixed | 1 | 256 × 56 | 0 | 4096 | 0 |
| E6912 | — | 26,248 | fixed | 1 | 256 × 56 | 768 | 6144 | 0 |
| F3840 | — | 26,248 | fixed | 2 | 256 × 56 | 768 | 6144 | 0 |
| F6912 | — | 26,248 | fixed | 2 | 256 × 56 | 768 | 6144 | 0 |
| G3072 | — | 6,984 | fixed | 1 | 256 × 40 | 0 | 3072 | 0 |
| H6144 | — | 26,248 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| I6144 | — | 26,248 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| J2048 | — | 101,640 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| J4096 | — | 101,640 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| J6144 | — | 101,640 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| K12288 | — | 57,800 | fixed | 2 | 256 × 56 | 0 | 12288 | 1200 |
| L4608 | — | 15,080 | learned | 2 | 192 × 40 | 512 | 4096 | 1200 |
| M8192 | — | 26,248 | fixed | 3 | 192 × 48 | 0 | 8192 | 1200 |
| N2048 | I6144 | 26,248 | forked | 2 | 128 × 40 | 0 | 2048 | 1300 |
| O4096 | J6144 | 101,640 | fixed | 4 | 192 × 64 | 0 | 6144 | 1300 |
| O6144 | J6144 | 101,640 | fixed | 4 | 192 × 64 | 0 | 6144 | 1300 |
| P6144 | I6144 | 26,248 | fixed | 5 | 256 × 56 | 0 | 6144 | 1300 |
| Q4096 | J6144 | 101,640 | fixed | 4 | 144 × 48 | 0 | 4096 | 1300 |
| R3072 | O4096 | 101,640 | online | 4 | 96 × 64 | 0 | 3072 | 1400 |
| S2304 | O6144 | 101,640 | fixed | 6 | 144 × 48 | 0 | 4096 | 1430 |
| S4096 | O6144 | 101,640 | fixed | 6 | 144 × 48 | 0 | 4096 | 1430 |
| T2048 | — | 101,640 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| T4096 | — | 101,640 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| T6144 | — | 101,640 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| T8192 | — | 101,640 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| U2304 | O6144 | 101,640 | fixed | 7 | 144 × 48 | 0 | 4096 | 1450 |
| U4096 | O6144 | 101,640 | fixed | 7 | 144 × 48 | 0 | 4096 | 1450 |
| V3072 | R3072 | 101,640 | online | 7 | 64 × 64 | 0 | 3072 | 1450 |
| W2048 | T8192 | 101,640 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| W3072 | T8192 | 101,640 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| X3072 | T8192 | 101,640 | paths | 4 | 36 × 32 | 0 | 3072 | 1460 |
| Y3072 | T8192 | 101,640 | detached | 4 | 36 × 32 | 0 | 3072 | 1460 |
| Z3072 | W2048 | 101,640 | future | 4 | 36 × 40 | 0 | 3072 | 1480 |
| AA2048 | — | 399,880 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| AA6144 | — | 399,880 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| AA8192 | — | 399,880 | fixed | 2 | 256 × 48 | 2048 | 6144 | 1200 |
| AB4096 | — | 101,640 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| AB8192 | — | 101,640 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| AB12288 | — | 101,640 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| AB16384 | — | 101,640 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| AC2048 | T2048 | 101,640 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| AC4096 | T2048 | 101,640 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| AC6144 | T2048 | 101,640 | fixed | 2 | 256 × 48 | 0 | 6144 | 1200 |
| AD3072 | W2048 | 101,896 | anchored | 4 | 36 × 40 | 0 | 3072 | 1480 |
| AE3072 | T8192 | 101,640 | paired | 4 | 80 × 64 | 0 | 3072 | 1400 |
| AF3072 | W2048 | 101,896 | prefix | 4 | 36 × 40 | 0 | 3072 | 1480 |
| AG3072 | W2048 | 101,896 | continuous | 4 | 36 × 40 | 0 | 3072 | 1480 |
| AH3072 | W2048 | 101,896 | isolated | 4 | 36 × 40 | 0 | 3072 | 1480 |
| AI3072 | AC6144 | 101,640 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| AJ3072 | W3072 | 101,640 | online | 4 | 32 × 48 | 0 | 3072 | 1560 |
| AK3072 | W3072 | 101,640 | online | 8 | 32 × 48 | 0 | 3072 | 1560 |
| AL3072 | W3072 | 101,640 | online | 9 | 32 × 48 | 0 | 3072 | 1560 |
| AM3072 | W2048 | 101,896 | horizon | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AN3072 | W2048 | 101,896 | horizon | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AO3072 | W2048 | 101,896 | coverage | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AP3072 | W2048 | 101,896 | relative | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AQ3072 | T8192 | 101,640 | local_value | 4 | 80 × 64 | 0 | 3072 | 1400 |
| AR3072 | T8192 | 101,640 | weighted_value | 4 | 80 × 64 | 0 | 3072 | 1400 |
| AS3072 | W2048 | 101,896 | brief | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AT3072 | W2048 | 101,896 | distant | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AU3072 | W2048 | 101,896 | conditioned | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AV3072 | W2048 | 101,896 | conditional_return | 4 | 36 × 40 | 0 | 3072 | 1580 |
| AW3072 | AA8192 | 399,880 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| AX3072 | AB16384 | 101,640 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| AY3072 | W2048 | 101,896 | packets | 4 | 36 × 28 | 0 | 3072 | 1600 |
| AZ3072 | W2048 | 101,896 | packets_latent | 4 | 36 × 28 | 0 | 3072 | 1600 |
| BA3072 | W2048 | 101,896 | packets | 4 | 36 × 28 | 0 | 3072 | 1600 |
| BB3072 | W2048 | 101,896 | packets_latent | 4 | 36 × 28 | 0 | 3072 | 1600 |
| BC3072 | W3072 | 101,640 | online | 10 | 64 × 80 | 0 | 3072 | 1710 |
| BD3072 | W3072 | 101,640 | online | 11 | 64 × 80 | 0 | 3072 | 1710 |
| BE3072 | W3072 | 101,640 | online | 12 | 64 × 80 | 0 | 3072 | 1710 |
| BF3072 | T8192 | 101,640 | paired_prices | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BG3072 | T8192 | 101,640 | price_difference | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BH8192 | — | 399,880 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| BH12288 | — | 399,880 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| BH16384 | — | 399,880 | fixed | 2 | 256 × 48 | 4096 | 12288 | 1200 |
| BI3072 | BH16384 | 399,880 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BJ3072 | T8192 | 101,640 | local_value | 4 | 40 × 128 | 0 | 3072 | 1400 |
| BK3072 | T8192 | 101,640 | changing_price | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BL3072 | T8192 | 101,640 | local_value | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BM3072 | W3072 | 101,640 | outcome | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BN3072 | W3072 | 101,640 | later_outcome | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BO3072 | W3072 | 101,640 | later_effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BP3072 | W3072 | 101,640 | effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BQ3072 | T8192 | 101,640 | local_value | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BR3072 | T8192 | 101,640 | local_value | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BS3072 | T8192 | 101,640 | local_value | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BT3072 | T8192 | 101,640 | online | 4 | 80 × 64 | 0 | 3072 | 1400 |
| BU3072 | W3072 | 101,640 | sensitive_outcome | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BV3072 | W3072 | 101,640 | sensitive_effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BW3072 | W3072 | 101,640 | exchanged_effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BX3072 | W3072 | 101,640 | amplify | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BY3072 | W3072 | 101,640 | slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| BZ3072 | W3072 | 101,640 | own_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CA3072 | W3072 | 101,640 | real_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CB3072 | W3072 | 101,640 | crossed_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CD3072 | W3072 | 101,640 | prepare_amplify | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CE3072 | W3072 | 101,640 | joint_amplify | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CF3072 | W3072 | 101,640 | prepare_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CG3072 | W3072 | 101,640 | joint_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CH3072 | W3072 | 101,640 | prepare_own_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CI3072 | W3072 | 101,640 | joint_own_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CJ3072 | W3072 | 101,640 | local_amplify | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CK3072 | W3072 | 101,640 | local_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CL3072 | W3072 | 101,640 | local_own_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CM3072 | W3072 | 101,640 | motor_only | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CN3072 | W3072 | 101,640 | history_effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CO3072 | W3072 | 101,640 | joint_effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CP3072 | W3072 | 101,640 | history_joint_effect | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CQ3072 | W3072 | 101,640 | history_joint_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CR3072 | W3072 | 101,640 | history_joint_own_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CS3072 | W3072 | 101,640 | history_joint_crossed_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CT3072 | W3072 | 101,640 | joint_crossed_slope | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CU3072 | W3072 | 101,640 | history_amplify | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CV3072 | W3072 | 101,640 | history_joint_amplify | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CW3072 | W3072 | 101,640 | joint_order | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CX3072 | W3072 | 101,640 | history_joint_order | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CY3072 | W3072 | 101,640 | joint_strong | 4 | 48 × 64 | 0 | 3072 | 1720 |
| CZ3072 | W3072 | 101,640 | history_joint_strong | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DA3072 | W3072 | 101,640 | history_joint_focus | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DB3072 | W3072 | 101,640 | history_joint_exchange | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DC3072 | W3072 | 101,640 | order | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DD3072 | W3072 | 101,640 | strong | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DE3072 | W3072 | 101,640 | broad_base | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DF3072 | W3072 | 101,640 | broad_real | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DG3072 | W3072 | 101,640 | broad_self | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DH3072 | W3072 | 101,640 | broad_crossed | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DI3072 | W3072 | 101,640 | near_base | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DJ3072 | W3072 | 101,640 | near_real | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DK3072 | W3072 | 101,640 | near_self | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DL3072 | W3072 | 101,640 | near_crossed | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DM3072 | W3072 | 101,640 | rescaled_base | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DN3072 | W3072 | 101,640 | rescaled_real | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DO3072 | W3072 | 101,640 | rescaled_self | 4 | 48 × 64 | 0 | 3072 | 1720 |
| DP3072 | W3072 | 101,640 | rescaled_crossed | 4 | 48 × 64 | 0 | 3072 | 1720 |

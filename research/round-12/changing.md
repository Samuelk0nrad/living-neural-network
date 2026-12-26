# Can different practice teach the same controller to adapt?

[Registered design](changing-design.md) · [Earlier motor reversals](motor-memory.md) · [Physical practice](coverage.md)

The Lag reference uses the [same GPU settings](device-design.md) as the six new treatments.

**3 of eight comparisons passed. 0 also kept flight against the named comparison. 0 met all the criteria for useful transfer.** All six methods and Lag started from the same twelve Long Changing checkpoints. These familiar tasks cannot establish performance on unseen mechanisms.

Training adds motor reversals on the flight rigs (Rewire), in ordinary practice (Flips) or in both settings (Both changes). Quiet turns off the prediction loss during flight practice. Fixed offset shifts the rewarded target privately. New offset also moves that hidden target once during affected flights.

## Eight registered tests

The amendment before training added 24 starts to the original eight per fit for tracker and hidden-goal comparisons. These measures use 32 starts per fit (384 total) for all learned controllers. Rank and every other outcome, including historical checks, use eight per fit (96 total). Twelve training fits remain the independent units.

Tracker reward covers the first two seconds after both motors reverse. A lower steady score cannot by itself improve this endpoint. Hidden goal reward covers the next ten seconds across four families with truthful feedback. The ten previous bodies exclude planar flight and include both motor delays.

Each sign represents one fit from 1240 to 1251 in order. Exact ties (=) drop out of the one-sided sign test. Passing requires a positive mean, at least ten positive fits, a paired 95% resampling interval above zero and a Holm-adjusted p below 0.05 across all eight tests.

| Comparison | Endpoint | Starts per fit | Change [95% interval] | Improved | Fit signs | Adjusted p | Passed | Passed with flight | Useful transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rewire − Lag | Tracker after reversal | 32 | 0.1071 [0.0286, 0.1855] | 11/12 | +++++++−++++ | 0.019043 | Yes | No | No |
| Flips − Lag | Tracker after reversal | 32 | 0.2275 [0.1721, 0.2883] | 12/12 | ++++++++++++ | 0.001953 | Yes | No | No |
| Both changes − Lag | Tracker after reversal | 32 | 0.2631 [0.1949, 0.3299] | 12/12 | ++++++++++++ | 0.001953 | Yes | No | No |
| Both changes − Lag | After hidden goal change | 32 | 0.0173 [-0.0392, 0.0766] | 6/12 | ++−−++−++−−− | 1.000000 | No | No | No |
| New offset − Fixed offset | After hidden goal change | 32 | -0.0046 [-0.0689, 0.0713] | 4/12 | −−−−−++−−+−+ | 1.000000 | No | No | No |
| New offset − Fixed offset | Tracker after reversal | 32 | 0.0717 [0.0014, 0.1344] | 8/12 | −−++++−+−+++ | 0.775391 | No | No | No |
| Quiet − Lag | Ten previous bodies | 8 | 0.0011 [-0.0222, 0.0231] | 6/12 | −++−+−++−−+− | 1.000000 | No | No | No |
| Quiet − Lag | After hidden goal change | 32 | 0.0214 [-0.0357, 0.0710] | 9/12 | +++−+++++−−+ | 0.364990 | No | No | No |

### Sensitivity to the number of starts

The first eight starts are included in the 32. Each pair of means follows the order of the comparison. The ten-body average stayed at eight starts. This table adds no significance tests.

| Comparison | Endpoint | Means at 8 | Change at 8 | Improved at 8 | Means at 32 | Change at 32 | Improved at 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rewire − Lag | Tracker after reversal | 0.5656 / 0.4195 | 0.1461 | 8/12 | 0.5602 / 0.4530 | 0.1071 | 11/12 |
| Flips − Lag | Tracker after reversal | 0.6724 / 0.4195 | 0.2528 | 12/12 | 0.6805 / 0.4530 | 0.2275 | 12/12 |
| Both changes − Lag | Tracker after reversal | 0.6943 / 0.4195 | 0.2748 | 11/12 | 0.7161 / 0.4530 | 0.2631 | 12/12 |
| Both changes − Lag | After hidden goal change | 0.3412 / 0.2740 | 0.0672 | 7/12 | 0.3242 / 0.3069 | 0.0173 | 6/12 |
| New offset − Fixed offset | After hidden goal change | 0.3273 / 0.3622 | -0.0348 | 5/12 | 0.3383 / 0.3429 | -0.0046 | 4/12 |
| New offset − Fixed offset | Tracker after reversal | 0.5414 / 0.4926 | 0.0488 | 8/12 | 0.5508 / 0.4791 | 0.0717 | 8/12 |
| Quiet − Lag | Ten previous bodies | 0.1799 / 0.1788 | 0.0011 | 6/12 | — | — | — |
| Quiet − Lag | After hidden goal change | 0.3159 / 0.2740 | 0.0419 | 7/12 | 0.3283 / 0.3069 | 0.0214 | 9/12 |

## What did the controllers achieve?

The tracker columns compare identical starts with unchanged and reversed motors. Cost is steady reward minus switched reward. For hidden goals, drop compares the time before the change with the next ten seconds. These are different periods of the same visit.

| Controller | Tracker steady | Tracker switched | Tracker cost | Goal before | Goal next 2 s | Goal next 10 s | Goal drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank (8 starts) | 0.5966 | 0.3680 | 0.2286 | 0.5422 | -0.1565 | 0.4817 | 0.0604 |
| Long Changing (32 starts) | 0.8776 | 0.7441 | 0.1335 | 0.6666 | 0.0644 | 0.6087 | 0.0578 |
| Lag (32 starts) | 0.8512 | 0.4530 | 0.3982 | 0.5148 | -0.1469 | 0.3069 | 0.2080 |
| Rewire (32 starts) | 0.8561 | 0.5602 | 0.2959 | 0.5341 | -0.1444 | 0.3728 | 0.1613 |
| Flips (32 starts) | 0.8521 | 0.6805 | 0.1715 | 0.4940 | -0.1596 | 0.2921 | 0.2019 |
| Both changes (32 starts) | 0.8518 | 0.7161 | 0.1357 | 0.5134 | -0.1717 | 0.3242 | 0.1892 |
| Quiet (32 starts) | 0.8557 | 0.4811 | 0.3746 | 0.5229 | -0.1241 | 0.3283 | 0.1946 |
| Fixed offset (32 starts) | 0.8599 | 0.4791 | 0.3808 | 0.5504 | -0.1409 | 0.3429 | 0.2075 |
| New offset (32 starts) | 0.8486 | 0.5508 | 0.2979 | 0.5228 | -0.1457 | 0.3383 | 0.1845 |

The delay cost subtracts reward with a new 60 ms delay from undelayed reward over the second ten seconds on the main seven bodies. Rover and the ten-body average include both original motor delays. Each flight score covers 20 seconds.

| Controller | No delay | New delay | Delay cost | Rover | Ten previous bodies | Flight 0 ms | Flight 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0965 | -0.0388 | 0.1354 | 0.4693 | -0.0365 | -0.8643 | -0.8629 |
| Long Changing | 0.2918 | 0.2212 | 0.0706 | 0.6308 | 0.2579 | -0.8303 | -0.8409 |
| Lag | 0.2206 | 0.1539 | 0.0668 | 0.2021 | 0.1788 | -0.5391 | -0.7160 |
| Rewire | 0.2391 | 0.1784 | 0.0607 | 0.3090 | 0.1994 | -0.5983 | -0.7595 |
| Flips | 0.2787 | 0.1848 | 0.0939 | 0.3852 | 0.1763 | -0.5781 | -0.7783 |
| Both changes | 0.2629 | 0.1669 | 0.0960 | 0.4326 | 0.1818 | -0.6614 | -0.7844 |
| Quiet | 0.2261 | 0.1630 | 0.0631 | 0.1430 | 0.1799 | -0.5315 | -0.7294 |
| Fixed offset | 0.2551 | 0.1856 | 0.0695 | 0.1888 | 0.2051 | -0.5653 | -0.7302 |
| New offset | 0.2470 | 0.1686 | 0.0784 | 0.1923 | 0.1911 | -0.5345 | -0.7334 |

## Which skills did the gains preserve?

Keeping flight requires both lower limits for 20-second flight reward to exceed −0.05 against the named comparison. Useful transfer also requires both flight margins, steady tracker reward and the ten-body average to clear that same threshold against Lag. For New offset the two references differ. Decisions use unrounded limits.

| Comparison | Flight 0 ms | Flight 40 ms | Tracker steady | Ten previous bodies |
| --- | ---: | ---: | ---: | ---: |
| Rewire − Lag | -0.0592 [-0.1423, 0.0149] | -0.0435 [-0.0810, -0.0105] | 0.0049 [-0.0196, 0.0322] | 0.0206 [-0.0017, 0.0435] |
| Flips − Lag | -0.0390 [-0.1282, 0.0353] | -0.0624 [-0.0942, -0.0337] | 0.0009 [-0.0251, 0.0304] | -0.0026 [-0.0249, 0.0171] |
| Both changes − Lag | -0.1224 [-0.1836, -0.0679] | -0.0684 [-0.0946, -0.0434] | 0.0006 [-0.0315, 0.0361] | 0.0030 [-0.0222, 0.0282] |
| Quiet − Lag | 0.0075 [-0.0895, 0.0939] | -0.0134 [-0.0511, 0.0236] | 0.0045 [-0.0204, 0.0354] | 0.0011 [-0.0222, 0.0231] |
| Fixed offset − Lag | -0.0262 [-0.1145, 0.0541] | -0.0142 [-0.0504, 0.0190] | 0.0087 [-0.0146, 0.0373] | 0.0262 [0.0057, 0.0471] |
| New offset − Lag | 0.0046 [-0.0737, 0.0795] | -0.0174 [-0.0567, 0.0246] | -0.0025 [-0.0391, 0.0307] | 0.0123 [-0.0094, 0.0350] |
| New offset − Fixed offset | 0.0308 [-0.0437, 0.1022] | -0.0032 [-0.0423, 0.0412] | -0.0113 [-0.0475, 0.0120] | -0.0140 [-0.0350, 0.0071] |
| Motor interaction | -0.0241 [-0.1262, 0.0903] | 0.0374 [-0.0045, 0.0850] | -0.0051 [-0.0380, 0.0311] | -0.0150 [-0.0499, 0.0208] |

## How did the motor changes combine?

The motor interaction in these tables is (Both changes − Rewire) − (Flips − Lag), computed within each fit. Positive reward interactions mean a larger benefit from Flips when Rewire is present. Positive cost interactions mean a larger penalty. These differences and paired 95% intervals are descriptive outside the eight registered tests.

| Comparison | Tracker switched | Tracker cost | Rover | Delay cost |
| --- | ---: | ---: | ---: | ---: |
| Rewire − Lag | 0.1071 [0.0286, 0.1855] | -0.1023 [-0.1676, -0.0372] | 0.1070 [-0.0123, 0.2194] | -0.0061 [-0.0351, 0.0181] |
| Flips − Lag | 0.2275 [0.1721, 0.2883] | -0.2266 [-0.2816, -0.1738] | 0.1831 [0.0616, 0.2912] | 0.0272 [0.0060, 0.0443] |
| Both changes − Lag | 0.2631 [0.1949, 0.3299] | -0.2625 [-0.3250, -0.2007] | 0.2305 [0.1071, 0.3540] | 0.0292 [0.0006, 0.0567] |
| Quiet − Lag | 0.0281 [-0.0520, 0.1037] | -0.0236 [-0.0857, 0.0442] | -0.0591 [-0.1487, 0.0207] | -0.0037 [-0.0322, 0.0237] |
| Fixed offset − Lag | 0.0261 [-0.0258, 0.0788] | -0.0174 [-0.0592, 0.0233] | -0.0132 [-0.1390, 0.0991] | 0.0027 [-0.0250, 0.0278] |
| New offset − Lag | 0.0978 [0.0094, 0.1866] | -0.1003 [-0.1812, -0.0257] | -0.0097 [-0.0947, 0.0742] | 0.0116 [-0.0147, 0.0372] |
| New offset − Fixed offset | 0.0717 [0.0014, 0.1344] | -0.0830 [-0.1337, -0.0317] | 0.0035 [-0.0623, 0.0725] | 0.0089 [-0.0178, 0.0403] |
| Motor interaction | -0.0715 [-0.1590, 0.0197] | 0.0664 [0.0044, 0.1294] | -0.0596 [-0.2708, 0.1868] | 0.0082 [-0.0289, 0.0527] |

| Comparison | Goal before | Goal next 2 s | Goal next 10 s | Goal drop |
| --- | ---: | ---: | ---: | ---: |
| Rewire − Lag | 0.0193 [-0.0108, 0.0544] | 0.0024 [-0.0419, 0.0389] | 0.0660 [0.0149, 0.1197] | -0.0467 [-0.0904, -0.0076] |
| Flips − Lag | -0.0208 [-0.0527, 0.0144] | -0.0128 [-0.0504, 0.0235] | -0.0148 [-0.0736, 0.0410] | -0.0061 [-0.0496, 0.0434] |
| Both changes − Lag | -0.0015 [-0.0237, 0.0214] | -0.0249 [-0.0587, 0.0132] | 0.0173 [-0.0392, 0.0766] | -0.0188 [-0.0670, 0.0262] |
| Quiet − Lag | 0.0080 [-0.0246, 0.0421] | 0.0228 [-0.0037, 0.0500] | 0.0214 [-0.0357, 0.0710] | -0.0134 [-0.0596, 0.0312] |
| Fixed offset − Lag | 0.0356 [0.0013, 0.0721] | 0.0060 [-0.0334, 0.0460] | 0.0360 [-0.0140, 0.0903] | -0.0004 [-0.0382, 0.0378] |
| New offset − Lag | 0.0079 [-0.0182, 0.0365] | 0.0012 [-0.0338, 0.0380] | 0.0314 [-0.0206, 0.0902] | -0.0235 [-0.0705, 0.0133] |
| New offset − Fixed offset | -0.0277 [-0.0640, 0.0062] | -0.0048 [-0.0536, 0.0473] | -0.0046 [-0.0689, 0.0713] | -0.0230 [-0.0851, 0.0326] |
| Motor interaction | 0.0000 [-0.0597, 0.0564] | -0.0145 [-0.0750, 0.0537] | -0.0339 [-0.1318, 0.0618] | 0.0339 [-0.0260, 0.1090] |

## Does the benefit extend to a different wiring change?

Each intervention reverses one external tracker motor while leaving the other unchanged. The two-second window is part of the ten-second window. Both use the same 32 starts per fit. The average weights the two interventions equally within fit. Differences from Lag include paired 95% intervals.

| Controller | Seconds | Motor 0 | Motor 1 | Average | Motor 0 vs Lag | Motor 1 vs Lag | Average vs Lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 10–12 | 0.7902 | 0.7824 | 0.7863 | 0.2062 [0.1340, 0.2903] | 0.2068 [0.1499, 0.2661] | 0.2065 [0.1431, 0.2770] |
| Lag | 10–12 | 0.5840 | 0.5755 | 0.5798 | — | — | — |
| Rewire | 10–12 | 0.6687 | 0.6670 | 0.6678 | 0.0847 [0.0040, 0.1808] | 0.0915 [0.0188, 0.1682] | 0.0881 [0.0127, 0.1731] |
| Flips | 10–12 | 0.7398 | 0.7439 | 0.7419 | 0.1558 [0.0886, 0.2303] | 0.1684 [0.1086, 0.2308] | 0.1621 [0.1003, 0.2295] |
| Both changes | 10–12 | 0.7706 | 0.7621 | 0.7663 | 0.1866 [0.1101, 0.2718] | 0.1865 [0.1244, 0.2501] | 0.1866 [0.1188, 0.2593] |
| Quiet | 10–12 | 0.5964 | 0.5990 | 0.5977 | 0.0124 [-0.0771, 0.1033] | 0.0234 [-0.0530, 0.1065] | 0.0179 [-0.0629, 0.1019] |
| Fixed offset | 10–12 | 0.6217 | 0.6237 | 0.6227 | 0.0377 [-0.0397, 0.1233] | 0.0481 [-0.0104, 0.1096] | 0.0429 [-0.0237, 0.1144] |
| New offset | 10–12 | 0.6453 | 0.6504 | 0.6479 | 0.0613 [-0.0350, 0.1641] | 0.0749 [-0.0004, 0.1533] | 0.0681 [-0.0165, 0.1574] |
| Long Changing | 10–20 | 0.8785 | 0.8736 | 0.8761 | 0.1085 [0.0592, 0.1646] | 0.0999 [0.0601, 0.1451] | 0.1042 [0.0607, 0.1525] |
| Lag | 10–20 | 0.7700 | 0.7737 | 0.7719 | — | — | — |
| Rewire | 10–20 | 0.8278 | 0.8217 | 0.8247 | 0.0578 [0.0069, 0.1192] | 0.0480 [-0.0029, 0.1041] | 0.0529 [0.0038, 0.1095] |
| Flips | 10–20 | 0.8474 | 0.8510 | 0.8492 | 0.0774 [0.0209, 0.1409] | 0.0773 [0.0260, 0.1336] | 0.0773 [0.0247, 0.1352] |
| Both changes | 10–20 | 0.8552 | 0.8510 | 0.8531 | 0.0852 [0.0302, 0.1480] | 0.0772 [0.0309, 0.1318] | 0.0812 [0.0318, 0.1381] |
| Quiet | 10–20 | 0.7843 | 0.7860 | 0.7851 | 0.0143 [-0.0612, 0.0897] | 0.0122 [-0.0698, 0.0919] | 0.0133 [-0.0631, 0.0883] |
| Fixed offset | 10–20 | 0.8103 | 0.8280 | 0.8192 | 0.0403 [-0.0249, 0.1111] | 0.0543 [0.0074, 0.1080] | 0.0473 [-0.0070, 0.1072] |
| New offset | 10–20 | 0.8167 | 0.8272 | 0.8220 | 0.0467 [-0.0235, 0.1193] | 0.0535 [-0.0021, 0.1160] | 0.0501 [-0.0109, 0.1151] |

We also expected Rewire to help on the unchanged rover because its motor effects rotate with its heading. Rewire − Lag on rover reward averaged 0.1070 [-0.0123, 0.2194] across both delays, with 7/12 fits improving. The rover comparison and single-motor checks are descriptive and do not enter the pass criteria.

## Retention and historical checks

Retention checks each previous body against Long Changing separately. A lower limit at or below −0.05 misses the margin. These checks and the comparison with Rank are separate from the transfer criteria above.

| Controller | Missed retention margin against Long Changing |
| --- | ---: |
| Lag | Polar, Tracker, Rover, Tray, Tanks |
| Rewire | Polar, Arm, Rover, Tray, Tanks |
| Flips | Polar, Rover, Tray, Tanks |
| Both changes | Polar, Arm, Rover, Tray, Tanks |
| Quiet | Polar, Rover, Tray, Tanks |
| Fixed offset | Polar, Rover, Tray, Tanks |
| New offset | Polar, Rover, Tray, Tanks |

| Body | Lag | Rewire | Flips | Both changes | Quiet | Fixed offset | New offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | -0.2474 [-0.3364, -0.1584] | -0.2006 [-0.2809, -0.1277] | -0.2686 [-0.3886, -0.1549] | -0.2834 [-0.4237, -0.1517] | -0.1981 [-0.2885, -0.1099] | -0.1559 [-0.2335, -0.0764] | -0.1979 [-0.2624, -0.1261] |
| Arm | 0.0179 [-0.0343, 0.0738] | -0.0056 [-0.0644, 0.0518] | 0.0027 [-0.0496, 0.0513] | -0.0001 [-0.0712, 0.0828] | 0.0324 [-0.0167, 0.0882] | 0.0298 [-0.0053, 0.0668] | 0.0381 [-0.0011, 0.0859] |
| Cartpole | 0.1105 [0.0567, 0.1612] | 0.1110 [0.0470, 0.1705] | 0.1125 [0.0681, 0.1545] | 0.0884 [0.0429, 0.1349] | 0.1236 [0.0594, 0.1826] | 0.1039 [0.0443, 0.1579] | 0.1275 [0.0862, 0.1668] |
| Tracker | -0.0351 [-0.0627, -0.0135] | -0.0223 [-0.0406, -0.0069] | -0.0307 [-0.0482, -0.0161] | -0.0328 [-0.0442, -0.0215] | -0.0257 [-0.0458, -0.0068] | -0.0226 [-0.0330, -0.0122] | -0.0275 [-0.0490, -0.0133] |
| Quad | 0.0679 [0.0474, 0.0884] | 0.0731 [0.0561, 0.0895] | 0.0713 [0.0568, 0.0861] | 0.0812 [0.0587, 0.1014] | 0.0665 [0.0512, 0.0822] | 0.0766 [0.0632, 0.0902] | 0.0679 [0.0485, 0.0874] |
| Rover | -0.4288 [-0.5223, -0.3337] | -0.3218 [-0.4690, -0.1864] | -0.2457 [-0.3855, -0.1177] | -0.1983 [-0.3237, -0.1070] | -0.4879 [-0.5836, -0.3814] | -0.4420 [-0.5767, -0.3200] | -0.4385 [-0.5607, -0.3155] |
| Tray | -0.4106 [-0.5297, -0.2914] | -0.3579 [-0.5113, -0.2019] | -0.5396 [-0.6710, -0.3916] | -0.4956 [-0.6768, -0.3381] | -0.4991 [-0.6428, -0.3455] | -0.3891 [-0.5682, -0.1999] | -0.3804 [-0.6017, -0.1797] |
| Crane | 0.0740 [0.0056, 0.1444] | 0.1005 [-0.0076, 0.2059] | 0.0715 [0.0089, 0.1281] | 0.1143 [0.0768, 0.1521] | 0.1251 [0.0318, 0.2210] | 0.2305 [0.1259, 0.3358] | 0.0641 [-0.0400, 0.1724] |
| Tanks | -0.0667 [-0.1227, -0.0205] | -0.0278 [-0.0514, -0.0081] | -0.0408 [-0.0755, -0.0175] | -0.0422 [-0.0612, -0.0242] | -0.0394 [-0.0654, -0.0168] | -0.0389 [-0.0812, -0.0099] | -0.0480 [-0.0745, -0.0276] |
| Wheel | 0.1271 [0.0634, 0.2049] | 0.0657 [0.0240, 0.1134] | 0.0505 [-0.0009, 0.1105] | 0.0070 [-0.0101, 0.0241] | 0.1220 [0.0745, 0.1680] | 0.0788 [0.0286, 0.1339] | 0.1261 [0.0777, 0.1918] |

The historical screen requires a positive mean and at least ten improved fits on the main seven bodies at each delay with no higher failure counts at 0 ms and no consistent losses against Rank.

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Parent | yes | none | none |
| Lag | no | none | Rover, Reversal, Late |
| Rewire | no | none | Rover, Reversal |
| Flips | no | none | Rover, Reversal |
| Both changes | no | none | Reversal |
| Quiet | no | none | Rover, Reversal, Late |
| Fixed offset | no | none | Rover, Reversal |
| New offset | no | none | Rover, Reversal |

Each of the 21 protected outcomes shows its mean difference against Rank and counts of positive / negative fits. A negative mean with at least ten negative fits counts as a consistent loss.

| Outcome | Long Changing | Lag | Rewire | Flips | Both changes | Quiet | Fixed offset | New offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.1551 (12/0) | -0.0612 (4/8) | -0.0193 (6/6) | -0.0458 (5/7) | -0.0768 (6/6) | -0.0051 (6/6) | 0.0409 (8/4) | -0.0143 (4/8) |
| Arm | 0.1868 (10/2) | 0.1681 (12/0) | 0.1185 (9/3) | 0.1628 (10/2) | 0.1674 (9/3) | 0.1891 (10/2) | 0.1734 (10/2) | 0.1929 (12/0) |
| Raw drone | 0.0339 (12/0) | 0.3252 (12/0) | 0.2660 (12/0) | 0.2862 (12/0) | 0.2028 (12/0) | 0.3327 (12/0) | 0.2990 (12/0) | 0.3298 (12/0) |
| Cartpole | 0.5768 (12/0) | 0.6630 (12/0) | 0.6747 (12/0) | 0.6886 (12/0) | 0.6690 (12/0) | 0.6881 (12/0) | 0.6680 (12/0) | 0.6920 (12/0) |
| Tracker | 0.2069 (12/0) | 0.1673 (12/0) | 0.1842 (12/0) | 0.1808 (12/0) | 0.1767 (12/0) | 0.1780 (12/0) | 0.1849 (12/0) | 0.1744 (12/0) |
| Quad | 0.0591 (12/0) | 0.1268 (12/0) | 0.1316 (12/0) | 0.1276 (12/0) | 0.1384 (12/0) | 0.1249 (12/0) | 0.1295 (12/0) | 0.1258 (12/0) |
| Rover | 0.1682 (11/1) | -0.4285 (2/10) | -0.2754 (2/10) | -0.1732 (2/10) | -0.1422 (3/9) | -0.4651 (0/12) | -0.3957 (1/11) | -0.4103 (2/10) |
| Tray | 1.3222 (12/0) | 0.9459 (12/0) | 1.0226 (12/0) | 0.7927 (12/0) | 0.8453 (12/0) | 0.7979 (12/0) | 0.9919 (12/0) | 0.9881 (12/0) |
| Crane | 0.1548 (11/1) | 0.2043 (11/1) | 0.2435 (11/1) | 0.2115 (11/1) | 0.2756 (12/0) | 0.2672 (11/1) | 0.3996 (12/0) | 0.2017 (10/2) |
| Ring | 0.2727 (12/0) | 0.2085 (11/1) | 0.2183 (12/0) | 0.1956 (11/1) | 0.2138 (12/0) | 0.1808 (12/0) | 0.2531 (12/0) | 0.2298 (12/0) |
| Ring feedback benefit | 0.3660 (12/0) | 0.2597 (11/1) | 0.2941 (12/0) | 0.2339 (11/1) | 0.2530 (11/1) | 0.2558 (12/0) | 0.3050 (11/1) | 0.2777 (12/0) |
| Hidden goal reversal | 0.1175 (11/1) | -0.2078 (0/12) | -0.1100 (2/10) | -0.1978 (1/11) | -0.1405 (1/11) | -0.1659 (1/11) | -0.1196 (2/10) | -0.1544 (1/11) |
| Moving | 0.3348 (12/0) | 0.0741 (10/2) | 0.1276 (10/2) | 0.0651 (9/3) | 0.0799 (9/3) | 0.0788 (9/3) | 0.1193 (10/2) | 0.0994 (8/4) |
| Moving goal feedback benefit | 0.3271 (12/0) | 0.1011 (11/1) | 0.1361 (10/2) | 0.0843 (9/3) | 0.1079 (9/3) | 0.1078 (10/2) | 0.1472 (11/1) | 0.1301 (9/3) |
| Reversed motors, first 2 s | 0.3616 (12/0) | 0.0108 (7/5) | 0.0631 (7/5) | 0.2085 (11/1) | 0.2228 (11/1) | 0.0168 (7/5) | 0.0471 (9/3) | 0.0308 (7/5) |
| Reversed motors, full 10 s | 0.2031 (12/0) | -0.1404 (1/11) | -0.0841 (5/7) | 0.0499 (8/4) | 0.0733 (9/3) | -0.1664 (0/12) | -0.0520 (6/6) | -0.1119 (3/9) |
| 60 ms delay throughout | 0.2817 (12/0) | 0.2079 (12/0) | 0.2302 (12/0) | 0.2070 (12/0) | 0.2174 (12/0) | 0.2022 (12/0) | 0.2394 (12/0) | 0.2283 (12/0) |
| New 60 ms delay, second half | 0.2601 (12/0) | 0.1927 (12/0) | 0.2172 (12/0) | 0.2237 (12/0) | 0.2057 (12/0) | 0.2018 (12/0) | 0.2244 (12/0) | 0.2075 (12/0) |
| Tanks | 0.1479 (12/0) | 0.0872 (10/2) | 0.1167 (12/0) | 0.0992 (11/1) | 0.0860 (10/2) | 0.1101 (12/0) | 0.1008 (11/1) | 0.0878 (10/2) |
| Tanks, second half | 0.1934 (12/0) | 0.1142 (10/2) | 0.1555 (12/0) | 0.1282 (10/2) | 0.1288 (11/1) | 0.1473 (11/1) | 0.1437 (11/1) | 0.1203 (10/2) |
| Wheel | 0.0191 (8/4) | 0.1877 (8/4) | 0.1088 (10/2) | 0.0561 (7/5) | 0.0045 (8/4) | 0.1653 (10/2) | 0.0909 (9/3) | 0.1636 (10/2) |

## Uninterrupted flight and crashes

The first 20 seconds also begin the 60-second visit. Clear flights contribute the whole duration to mean time to first crash. Crash rates use total time under control and exclude downtime. Distance averages the scored airborne time.

| Controller | Delay, ms | Length, s | Reward | Clear | Crashes | First crash, s | Crashes/min | Target miss, m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0 | 20 | -0.8303 | 0/96 | 1040 | 0.65 | 68.62 | 1.055 |
| Lag | 0 | 20 | -0.5391 | 0/96 | 416 | 2.44 | 16.51 | 0.937 |
| Rewire | 0 | 20 | -0.5983 | 2/96 | 458 | 2.23 | 18.68 | 0.972 |
| Flips | 0 | 20 | -0.5781 | 4/96 | 418 | 3.36 | 16.60 | 0.951 |
| Both changes | 0 | 20 | -0.6614 | 1/96 | 532 | 2.61 | 22.71 | 1.052 |
| Quiet | 0 | 20 | -0.5315 | 3/96 | 392 | 3.02 | 15.34 | 0.936 |
| Fixed offset | 0 | 20 | -0.5653 | 3/96 | 439 | 2.84 | 17.66 | 0.930 |
| New offset | 0 | 20 | -0.5345 | 3/96 | 415 | 2.70 | 16.48 | 0.915 |
| Zero command | 0 | 20 | -0.8219 | 0/96 | 864 | 1.30 | 46.15 | 1.111 |
| Privileged expert | 0 | 20 | 0.7793 | 96/96 | 0 | 20.00 | 0.00 | 0.113 |
| Hover at launch | 0 | 20 | -0.6190 | 96/96 | 0 | 20.00 | 0.00 | 0.941 |
| Long Changing | 40 | 20 | -0.8409 | 0/96 | 1113 | 0.68 | 80.03 | 1.012 |
| Lag | 40 | 20 | -0.7160 | 0/96 | 611 | 1.35 | 27.69 | 1.058 |
| Rewire | 40 | 20 | -0.7595 | 0/96 | 695 | 1.03 | 33.66 | 1.082 |
| Flips | 40 | 20 | -0.7783 | 0/96 | 686 | 1.19 | 32.88 | 1.152 |
| Both changes | 40 | 20 | -0.7844 | 0/96 | 761 | 1.24 | 38.75 | 1.106 |
| Quiet | 40 | 20 | -0.7294 | 0/96 | 648 | 1.17 | 30.21 | 1.092 |
| Fixed offset | 40 | 20 | -0.7302 | 1/96 | 621 | 1.53 | 28.39 | 1.069 |
| New offset | 40 | 20 | -0.7334 | 0/96 | 660 | 1.04 | 30.96 | 1.074 |
| Zero command | 40 | 20 | -0.8219 | 0/96 | 864 | 1.30 | 46.15 | 1.111 |
| Privileged expert | 40 | 20 | 0.7807 | 96/96 | 0 | 20.00 | 0.00 | 0.113 |
| Hover at launch | 40 | 20 | -0.6189 | 96/96 | 0 | 20.00 | 0.00 | 0.941 |
| Long Changing | 0 | 60 | -0.8248 | 0/96 | 3042 | 0.65 | 66.55 | 1.047 |
| Lag | 0 | 60 | -0.5116 | 0/96 | 1099 | 2.44 | 14.12 | 0.940 |
| Rewire | 0 | 60 | -0.5872 | 0/96 | 1299 | 2.64 | 17.43 | 0.986 |
| Flips | 0 | 60 | -0.5852 | 0/96 | 1245 | 3.74 | 16.50 | 0.992 |
| Both changes | 0 | 60 | -0.6365 | 0/96 | 1461 | 2.65 | 20.34 | 1.041 |
| Quiet | 0 | 60 | -0.5276 | 0/96 | 1017 | 3.43 | 12.85 | 0.982 |
| Fixed offset | 0 | 60 | -0.5358 | 0/96 | 1128 | 3.58 | 14.58 | 0.946 |
| New offset | 0 | 60 | -0.5244 | 0/96 | 1059 | 2.98 | 13.49 | 0.946 |
| Zero command | 0 | 60 | -0.8264 | 0/96 | 2496 | 1.30 | 45.88 | 1.107 |
| Privileged expert | 0 | 60 | 0.7887 | 96/96 | 0 | 60.00 | 0.00 | 0.113 |
| Hover at launch | 0 | 60 | -0.5993 | 96/96 | 0 | 60.00 | 0.00 | 0.924 |
| Long Changing | 40 | 60 | -0.8415 | 0/96 | 3305 | 0.68 | 79.96 | 1.020 |
| Lag | 40 | 60 | -0.6973 | 0/96 | 1689 | 1.35 | 24.82 | 1.071 |
| Rewire | 40 | 60 | -0.7580 | 0/96 | 1970 | 1.03 | 31.09 | 1.104 |
| Flips | 40 | 60 | -0.7578 | 0/96 | 1987 | 1.19 | 31.51 | 1.125 |
| Both changes | 40 | 60 | -0.7848 | 0/96 | 2195 | 1.24 | 36.72 | 1.124 |
| Quiet | 40 | 60 | -0.7063 | 0/96 | 1806 | 1.17 | 27.30 | 1.072 |
| Fixed offset | 40 | 60 | -0.7158 | 0/96 | 1781 | 1.76 | 26.75 | 1.070 |
| New offset | 40 | 60 | -0.7308 | 0/96 | 1856 | 1.04 | 28.39 | 1.091 |
| Zero command | 40 | 60 | -0.8264 | 0/96 | 2496 | 1.30 | 45.88 | 1.107 |
| Privileged expert | 40 | 60 | 0.7896 | 96/96 | 0 | 60.00 | 0.00 | 0.112 |
| Hover at launch | 40 | 60 | -0.5993 | 96/96 | 0 | 60.00 | 0.00 | 0.924 |

These results leave the viewer default and the sealed comparison unchanged.

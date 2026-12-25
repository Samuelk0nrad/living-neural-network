# What do more data and more parameters buy?

[Overview](README.md) · [Design](capacity-design.md) · [Reproduction](reproduce.md)

Eight paired training runs with fresh starts. Baseline uses the original physics-first files. Longer repeats the same recipe with four times as many updates in all three stages. Wider changes the recurrent width from 128 to 256. Retain keeps practicing predictions during the goal stage. Each method uses one recurrent controller and receives every available 40 ms packet in the main comparison.

## Primary comparison after online practice

| Change from baseline | Mean gain [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Longer · 4× training | 0.0528 [0.0342, 0.0750] | 8/8 | 0.01172 | Yes |
| Wider · 256 | -0.0030 [-0.0210, 0.0154] | 5/8 | 0.72656 | No |
| Keep forecasting | -0.0059 [-0.0271, 0.0146] | 4/8 | 0.72656 | No |

Intervals resample the eight paired training blocks. The adjusted one-sided sign test accounts for these three comparisons. This experiment is too small to qualify a replacement for the installed model.

## Does the wider network benefit more from training?

We added Wider + longer after seeing Baseline, Longer and Wider on the first training block. This exploratory family has its own correction. It uses the same eight blocks. The last row subtracts the benefit of longer training at width 128 from that benefit at width 256, within each block.

| Comparison | Mean gain [95% interval] | Improved runs | Adjusted p |
| --- | ---: | ---: | ---: |
| More training at width 256 | -0.0248 [-0.0594, 0.0059] | 3/8 | 1.00000 |
| More parameters with 4× training | -0.0806 [-0.1112, -0.0471] | 1/8 | 1.00000 |
| Difference in training gains | -0.0776 [-0.1178, -0.0389] | 1/8 | 1.00000 |

## After online practice · 40 ms

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.2325 | 0.2481 | 0.2169 | 0.1435 | 0.2741 | -0.0204 | 2.0000 |
| Longer · 4× training | 0.2854 | 0.2983 | 0.2725 | 0.2215 | 0.3046 | 0.0330 | 2.0000 |
| Wider · 256 | 0.2295 | 0.2501 | 0.2089 | 0.1665 | 0.2502 | -0.0098 | 2.0000 |
| Keep forecasting | 0.2266 | 0.2430 | 0.2102 | 0.1566 | 0.2455 | -0.0339 | 2.0000 |
| Wider + longer | 0.2047 | 0.2109 | 0.1986 | 0.2330 | 0.1687 | -0.0192 | 2.0000 |

| Body | Baseline | Longer · 4× training | Wider · 256 | Keep forecasting | Wider + longer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7607 | 0.7859 | 0.6537 | 0.7081 | 0.6431 |
| Arm | 0.2227 | 0.3322 | 0.3235 | 0.2646 | 0.2193 |
| Raw drone | -0.8274 | -0.8369 | -0.8310 | -0.8342 | -0.8380 |
| Cartpole | 0.4792 | 0.5791 | 0.4229 | 0.4448 | 0.4920 |
| Tracker | 0.8361 | 0.8672 | 0.8405 | 0.8424 | 0.7694 |
| Quad | -0.4672 | -0.4622 | -0.4898 | -0.4666 | -0.4885 |
| Rover | 0.6236 | 0.7323 | 0.6867 | 0.6271 | 0.6358 |
| Tray | 0.4170 | 0.4791 | 0.2953 | 0.3955 | 0.4282 |
| Crane | -0.7973 | -0.6831 | -0.6031 | -0.7802 | -0.6788 |
| Tanks | 0.8078 | 0.8362 | 0.7940 | 0.7975 | 0.6883 |
| Wheel | -0.5089 | -0.5001 | -0.5253 | -0.5483 | -0.5148 |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Baseline | 304 / 301 | 566 / 603 | 672 / 730 |
| Longer · 4× training | 250 / 227 | 566 / 604 | 690 / 726 |
| Wider · 256 | 336 / 344 | 615 / 626 | 716 / 748 |
| Keep forecasting | 316 / 331 | 581 / 609 | 710 / 743 |
| Wider + longer | 298 / 296 | 598 / 626 | 724 / 749 |

| Seed | Baseline | Longer · 4× training | Wider · 256 | Keep forecasting | Wider + longer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1240 | 0.2465 | 0.3170 | 0.2083 | 0.2305 | 0.2201 |
| 1241 | 0.2613 | 0.3002 | 0.2735 | 0.2384 | 0.2561 |
| 1242 | 0.2658 | 0.2910 | 0.2497 | 0.2082 | 0.2069 |
| 1243 | 0.2104 | 0.2302 | 0.2138 | 0.2506 | 0.2369 |
| 1244 | 0.1932 | 0.2541 | 0.2397 | 0.2063 | 0.1306 |
| 1245 | 0.1915 | 0.3095 | 0.1942 | 0.2131 | 0.1934 |
| 1246 | 0.2300 | 0.2627 | 0.1924 | 0.2394 | 0.2172 |
| 1247 | 0.2617 | 0.3182 | 0.2645 | 0.2264 | 0.1766 |

## Before online practice · 80 ms

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.1378 | 0.1654 | 0.1103 | -0.0247 | 0.2016 | 0.1179 | — |
| Longer · 4× training | 0.1886 | 0.2251 | 0.1520 | 0.0317 | 0.2443 | 0.1079 | — |
| Wider · 256 | 0.1084 | 0.1433 | 0.0736 | -0.0263 | 0.1542 | 0.0913 | — |
| Keep forecasting | 0.1542 | 0.1803 | 0.1281 | -0.0077 | 0.2136 | 0.0746 | — |
| Wider + longer | 0.1759 | 0.1957 | 0.1561 | 0.0715 | 0.2050 | 0.0825 | — |

| Body | Baseline | Longer · 4× training | Wider · 256 | Keep forecasting | Wider + longer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7016 | 0.7880 | 0.7122 | 0.7440 | 0.7963 |
| Arm | 0.1531 | 0.1366 | 0.1230 | 0.1434 | 0.0934 |
| Raw drone | -0.8579 | -0.8598 | -0.8695 | -0.8543 | -0.8611 |
| Cartpole | 0.1866 | 0.2619 | -0.0005 | 0.2077 | 0.1958 |
| Tracker | 0.8657 | 0.8726 | 0.8456 | 0.8559 | 0.8813 |
| Quad | -0.4973 | -0.5009 | -0.5257 | -0.5061 | -0.5013 |
| Rover | 0.4132 | 0.6216 | 0.4739 | 0.4887 | 0.6266 |
| Tray | 0.5995 | 0.7425 | 0.6023 | 0.6018 | 0.7537 |
| Crane | -0.4947 | -0.7342 | -0.5933 | -0.6727 | -0.7315 |
| Tanks | 0.8329 | 0.8456 | 0.8212 | 0.8221 | 0.8382 |
| Wheel | -0.4659 | -0.4224 | -0.4648 | -0.4526 | -0.5304 |

| Policy | Cartpole 0 / 40 ms | Quad 0 / 40 ms | Raw drone 0 / 40 ms |
| --- | ---: | ---: | ---: |
| Baseline | 440 / 542 | 635 / 642 | 797 / 800 |
| Longer · 4× training | 357 / 526 | 621 / 647 | 814 / 834 |
| Wider · 256 | 552 / 682 | 678 / 672 | 849 / 851 |
| Keep forecasting | 400 / 558 | 639 / 647 | 806 / 810 |
| Wider + longer | 445 / 529 | 642 / 657 | 810 / 839 |

| Seed | Baseline | Longer · 4× training | Wider · 256 | Keep forecasting | Wider + longer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1240 | 0.1354 | 0.1835 | 0.1293 | 0.1685 | 0.1765 |
| 1241 | 0.1976 | 0.2340 | 0.1762 | 0.1506 | 0.2073 |
| 1242 | 0.1496 | 0.1980 | 0.1086 | 0.1670 | 0.1401 |
| 1243 | 0.1148 | 0.1814 | 0.0455 | 0.1426 | 0.1925 |
| 1244 | 0.1272 | 0.1557 | 0.0757 | 0.1234 | 0.1379 |
| 1245 | 0.1210 | 0.2017 | 0.1540 | 0.1555 | 0.1932 |
| 1246 | 0.1427 | 0.1793 | 0.0779 | 0.1738 | 0.1911 |
| 1247 | 0.1144 | 0.1748 | 0.1003 | 0.1522 | 0.1682 |

## Does the motion forecast still work after goal training?

Mean absolute change prediction error under the same random commands on unseen spring cables. Smaller is better. The two references reuse the previous measurement or extrapolate at constant velocity. Baseline and Keep forecasting share the exact starting weights after physics. A larger error can reflect a stale output or different hidden states. It cannot establish that the internal representation of motion is gone.

| Run | Parameters | After physics | After goals | Unchanged | Velocity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 101640 | 0.033371 | 0.261488 | 0.073865 | 0.071004 |
| Longer · 4× training | 101640 | 0.026688 | 0.284980 | 0.073865 | 0.071004 |
| Wider · 256 | 399880 | 0.029145 | 0.193277 | 0.073865 | 0.071004 |
| Keep forecasting | 101640 | 0.033371 | 0.065787 | 0.073865 | 0.071004 |
| Wider + longer | 399880 | 0.024569 | 0.179551 | 0.073865 | 0.071004 |

## Can it distinguish different commands?

After online practice, compare seven alternatives including the issued command, with the controller reacting to the new observations in each trial. The order statistic weights each nonzero pair by the absolute difference in reward. Fixed history means all readers saw exactly the observations and commands of Baseline. An em dash means every outcome tied. At 160 ms we are testing beyond the trained horizon.

| Run | Lag | Horizon | Weighted order | Fixed history | Gap MAE | Zero gap MAE | Fixed gap MAE | Sensor MAE | Fixed sensor MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 40 | 0.5145 | 0.5145 | 0.007848 | 0.003945 | 0.007848 | 0.034132 | 0.034132 |
| Baseline | 0 | 160 | 0.5067 | 0.5067 | 0.011066 | 0.008083 | 0.011066 | 0.034132 | 0.034132 |
| Baseline | 40 | 40 | — | — | 0.005677 | 0.000000 | 0.005677 | 0.033583 | 0.033583 |
| Baseline | 40 | 160 | 0.5317 | 0.5317 | 0.009777 | 0.006377 | 0.009777 | 0.033583 | 0.033583 |
| Longer · 4× training | 0 | 40 | 0.5180 | 0.5186 | 0.007826 | 0.004649 | 0.006892 | 0.033857 | 0.032579 |
| Longer · 4× training | 0 | 160 | 0.5126 | 0.5235 | 0.011813 | 0.009454 | 0.010270 | 0.033857 | 0.032579 |
| Longer · 4× training | 40 | 40 | — | — | 0.004701 | 0.000000 | 0.004456 | 0.030458 | 0.031742 |
| Longer · 4× training | 40 | 160 | 0.5299 | 0.5075 | 0.009489 | 0.006826 | 0.008952 | 0.030458 | 0.031742 |
| Wider · 256 | 0 | 40 | 0.5249 | 0.5418 | 0.007697 | 0.004079 | 0.007624 | 0.037897 | 0.035805 |
| Wider · 256 | 0 | 160 | 0.5255 | 0.5476 | 0.011622 | 0.008870 | 0.010888 | 0.037897 | 0.035805 |
| Wider · 256 | 40 | 40 | — | — | 0.005435 | 0.000000 | 0.005584 | 0.034852 | 0.035165 |
| Wider · 256 | 40 | 160 | 0.5090 | 0.5248 | 0.009925 | 0.006664 | 0.009840 | 0.034852 | 0.035165 |
| Keep forecasting | 0 | 40 | 0.6038 | 0.5951 | 0.008769 | 0.003822 | 0.009981 | 0.031040 | 0.031340 |
| Keep forecasting | 0 | 160 | 0.5994 | 0.5731 | 0.011868 | 0.008399 | 0.012789 | 0.031040 | 0.031340 |
| Keep forecasting | 40 | 40 | — | — | 0.007580 | 0.000000 | 0.008587 | 0.029397 | 0.030823 |
| Keep forecasting | 40 | 160 | 0.5713 | 0.5790 | 0.010892 | 0.006829 | 0.011771 | 0.029397 | 0.030823 |
| Wider + longer | 0 | 40 | 0.5763 | 0.6133 | 0.007125 | 0.004528 | 0.006217 | 0.035899 | 0.034862 |
| Wider + longer | 0 | 160 | 0.5838 | 0.5899 | 0.011428 | 0.009581 | 0.009538 | 0.035899 | 0.034862 |
| Wider + longer | 40 | 40 | — | — | 0.004187 | 0.000000 | 0.004003 | 0.031538 | 0.031759 |
| Wider + longer | 40 | 160 | 0.5832 | 0.5781 | 0.008716 | 0.006567 | 0.008255 | 0.031538 | 0.031759 |

Gap MAE is the absolute error of the predicted advantage over the mean of six alternatives. Zero gap MAE shows the error of always predicting equality. Sensor MAE measures the first 40 ms reading even in the longer return test.

## Same number of updates after online practice

[Protocol and interpretation](equal-design.md) · [Evaluation in another simulator](external.md)

Equal trades 2,048 goal updates for the same number of random-command prediction updates. Both it and Direct see 9,216 total updates. Physics sees 11,264. All three receive the same final online practice, and here they act every 40 ms.

| Training | Main seven | Extra four | 0 ms | 40 ms | Failures on main seven |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal | 0.248383 | 0.008523 | 0.263431 | 0.233335 | 4707 |
| Direct | 0.139703 | -0.092818 | 0.166395 | 0.113011 | 5405 |
| Physics | 0.257000 | 0.019361 | 0.269057 | 0.244943 | 4708 |

| Comparison | Mean [95% interval] | Improved blocks | Omit one block |
| --- | ---: | ---: | ---: |
| Equal − Direct | 0.108680 [0.050609, 0.176743] | 12 / 12 | 0.086280 to 0.117728 |
| Physics − Equal | 0.008617 [-0.005446, 0.022376] | 7 / 12 | 0.005038 to 0.012988 |

Omit one block gives the range of paired mean gains when leaving out each training seed in turn. The next table gives the ordinary rewards by training seed.

| Seed | Equal | Direct | Physics |
| --- | ---: | ---: | ---: |
| 1240 | 0.2006 | 0.1827 | 0.1937 |
| 1241 | 0.2154 | -0.0818 | 0.2633 |
| 1242 | 0.2780 | 0.2492 | 0.3016 |
| 1243 | 0.2608 | 0.2009 | 0.2214 |
| 1244 | 0.2261 | 0.2169 | 0.2635 |
| 1245 | 0.2354 | -0.1196 | 0.2694 |
| 1246 | 0.2497 | 0.1928 | 0.2681 |
| 1247 | 0.2647 | 0.1848 | 0.2875 |
| 1248 | 0.2354 | -0.0011 | 0.2379 |
| 1249 | 0.3014 | 0.2552 | 0.2892 |
| 1250 | 0.2394 | 0.2108 | 0.2307 |
| 1251 | 0.2735 | 0.1857 | 0.2577 |

| Body | Equal | Direct | Physics |
| --- | ---: | ---: | ---: |
| Polar | 0.747331 | 0.621357 | 0.747303 |
| Arm | 0.360595 | 0.305206 | 0.336776 |
| Raw drone | -0.825000 | -0.849276 | -0.825742 |
| Cartpole | 0.476070 | 0.266565 | 0.499864 |
| Tracker | 0.846689 | 0.757303 | 0.844271 |
| Quad | -0.467948 | -0.480682 | -0.469372 |
| Rover | 0.600944 | 0.357446 | 0.665902 |
| Tray | 0.414417 | 0.015495 | 0.448296 |
| Crane | -0.704819 | -0.626222 | -0.689787 |
| Tanks | 0.807180 | 0.747155 | 0.805996 |
| Wheel | -0.482686 | -0.507700 | -0.487061 |

These are the original matched 420000 visits. The 12 training blocks are the sampling units. Equal uses an early goal snapshot from a longer learning-rate schedule. Physics prediction takes more computation per step.

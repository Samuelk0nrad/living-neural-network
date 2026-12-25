# More computation between real packets

[Protocol](between-design.md) · [Revisions without a new measurement](private-design.md) · [Individual decisions](request-design.md)

One development initialization. Every 40 ms a real reading produces a motor command. The columns vary the number of internal memory writes after sending the command. No extra motor movement or observation is allowed. Vary during training draws a new depth every interval. Hold draws once per life. Both use zero, one or two. Four tests extrapolation.

| Training | None | One | Two | Four | Vary | Two − none, same weights | Two − matched no-write training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No writes · CM | 0.2224 | -0.2176 | -0.5014 | -0.6457 | -0.1020 | -0.7238 | -0.7238 |
| No writes + effects · CE | 0.2422 | -0.2525 | -0.5176 | -0.6439 | -0.2023 | -0.7598 | -0.7400 |
| Vary | 0.1797 | 0.2273 | 0.1599 | -0.1916 | 0.2345 | -0.0198 | -0.0625 |
| Vary + effects | 0.1646 | 0.2464 | 0.1544 | -0.1755 | 0.2224 | -0.0102 | -0.0878 |
| Hold | 0.2371 | 0.2497 | 0.2121 | 0.0814 | 0.2290 | -0.0250 | -0.0104 |
| Hold + effects | 0.2253 | 0.2224 | 0.1817 | 0.0006 | 0.2004 | -0.0436 | -0.0605 |

Two different comparisons matter. A gain over skipping private calls on a trained network can mean the network relies on them. The last column also compares with equal driving practice without silent updates, using the matching training objective.

| Training | Calls per 40 ms including the real packet | 0 ms | 40 ms | Late | Other bodies | Failures on main bodies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No writes · CM · none | 1.00 | 0.2316 | 0.2133 | 0.2726 | 0.0957 | 803 |
| No writes · CM · one | 2.00 | -0.0477 | -0.3875 | -0.1907 | -0.3201 | 857 |
| No writes · CM · two | 3.00 | -0.4219 | -0.5809 | -0.4936 | -0.5121 | 978 |
| No writes · CM · four | 5.00 | -0.5997 | -0.6918 | -0.6538 | -0.5588 | 1047 |
| No writes · CM · vary | 2.00 | 0.0615 | -0.2655 | -0.0395 | -0.3027 | 917 |
| No writes + effects · CE · none | 1.00 | 0.2501 | 0.2343 | 0.2869 | 0.0925 | 774 |
| No writes + effects · CE · one | 2.00 | -0.1377 | -0.3673 | -0.2255 | -0.3327 | 894 |
| No writes + effects · CE · two | 3.00 | -0.4416 | -0.5936 | -0.5349 | -0.4780 | 971 |
| No writes + effects · CE · four | 5.00 | -0.6156 | -0.6723 | -0.6594 | -0.5581 | 1020 |
| No writes + effects · CE · vary | 2.00 | -0.0728 | -0.3318 | -0.1772 | -0.3204 | 926 |
| Vary · none | 1.00 | 0.1810 | 0.1784 | 0.2790 | 0.1344 | 919 |
| Vary · one | 2.00 | 0.2438 | 0.2108 | 0.2861 | 0.0283 | 784 |
| Vary · two | 3.00 | 0.1786 | 0.1412 | 0.2136 | -0.0282 | 782 |
| Vary · four | 5.00 | -0.0551 | -0.3281 | -0.1810 | -0.2643 | 893 |
| Vary · vary | 2.00 | 0.2585 | 0.2105 | 0.2959 | 0.0715 | 792 |
| Vary + effects · none | 1.00 | 0.1633 | 0.1659 | 0.2700 | 0.1787 | 952 |
| Vary + effects · one | 2.00 | 0.2573 | 0.2354 | 0.3122 | 0.1374 | 792 |
| Vary + effects · two | 3.00 | 0.2262 | 0.0827 | 0.2034 | -0.0458 | 829 |
| Vary + effects · four | 5.00 | -0.0305 | -0.3206 | -0.1557 | -0.2745 | 887 |
| Vary + effects · vary | 2.00 | 0.2438 | 0.2009 | 0.2961 | 0.1261 | 813 |
| Hold · none | 1.00 | 0.2417 | 0.2324 | 0.3082 | 0.1725 | 818 |
| Hold · one | 2.00 | 0.2680 | 0.2314 | 0.3023 | 0.1079 | 759 |
| Hold · two | 3.00 | 0.2333 | 0.1908 | 0.2499 | 0.0787 | 788 |
| Hold · four | 5.00 | 0.1413 | 0.0215 | 0.1283 | -0.0595 | 885 |
| Hold · vary | 2.00 | 0.2359 | 0.2221 | 0.2969 | 0.0922 | 773 |
| Hold + effects · none | 1.00 | 0.2366 | 0.2141 | 0.2866 | 0.1810 | 831 |
| Hold + effects · one | 2.00 | 0.2422 | 0.2025 | 0.2693 | 0.0996 | 764 |
| Hold + effects · two | 3.00 | 0.1862 | 0.1771 | 0.2316 | 0.1002 | 826 |
| Hold + effects · four | 5.00 | 0.0569 | -0.0558 | 0.0578 | -0.1369 | 892 |
| Hold + effects · vary | 2.00 | 0.2214 | 0.1794 | 0.2620 | 0.1468 | 817 |

## Does the record of the issued command matter?

At each of eight decision points we perturb the issued action. During the next two private updates the network receives the actual command, its opposite perturbation, or no updates. All three send the actual command. The next real packet always reports it correctly. Results average the next 160 ms over the seven primary bodies and both directions. The motor difference is the mean absolute change in the following command.

| Training | True − crossed | Starts better | 0 ms | 40 ms | True − skipped | Starts better | Motor difference vs crossed | vs skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No writes · CM | 0.0000007 | 9 | 0.0000035 | -0.0000020 | -0.0000099 | 8 | 0.056002 | 0.430147 |
| No writes + effects · CE | 0.0000072 | 13 | 0.0000101 | 0.0000043 | -0.0002211 | 5 | 0.053628 | 0.388003 |
| Vary | 0.0000541 | 14 | 0.0000421 | 0.0000662 | 0.0005668 | 14 | 0.063299 | 0.221797 |
| Vary + effects | 0.0000454 | 14 | 0.0000196 | 0.0000711 | 0.0002297 | 12 | 0.063501 | 0.225093 |
| Hold | 0.0001204 | 16 | 0.0001137 | 0.0001271 | 0.0007530 | 15 | 0.065632 | 0.242957 |
| Hold + effects | 0.0001888 | 16 | 0.0002156 | 0.0001621 | 0.0006796 | 15 | 0.061945 | 0.271516 |

Positive starts count the 16 physical starts after averaging bodies, motor lags, times and directions. These starts share one training history. Reading the issued command accurately could help state estimation even if the network never simulates another course of action.

## By body

| Training | Writes | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No writes · CM | none | 0.8174 | 0.0039 | -0.8553 | 0.5468 | 0.8590 | -0.4872 | 0.6724 | 0.5797 | -0.6279 | 0.8531 | -0.4221 |
| No writes · CM | one | -0.6256 | -0.1414 | -0.8182 | 0.1973 | 0.2696 | -0.5070 | 0.1020 | -0.8303 | -0.4636 | 0.5052 | -0.4917 |
| No writes · CM | two | -0.6768 | -0.6682 | -0.8515 | 0.0207 | -0.5008 | -0.5133 | -0.3200 | -0.8450 | -0.7378 | 0.0814 | -0.5468 |
| No writes · CM | four | -0.8070 | -0.7361 | -0.8593 | -0.0729 | -0.8056 | -0.5282 | -0.7111 | -0.8398 | -0.5883 | -0.3453 | -0.4618 |
| No writes · CM | vary | -0.2637 | 0.0537 | -0.8391 | 0.1549 | 0.3083 | -0.5036 | 0.3755 | -0.7744 | -0.4588 | 0.5845 | -0.5620 |
| No writes + effects · CE | none | 0.8480 | -0.0228 | -0.8599 | 0.6417 | 0.8785 | -0.4727 | 0.6828 | 0.5951 | -0.7201 | 0.8626 | -0.3676 |
| No writes + effects · CE | one | -0.6874 | -0.0306 | -0.8360 | 0.1326 | 0.0457 | -0.4966 | 0.1050 | -0.7411 | -0.5644 | 0.4512 | -0.4767 |
| No writes + effects · CE | two | -0.7429 | -0.6244 | -0.8448 | 0.0108 | -0.4989 | -0.5405 | -0.3824 | -0.8204 | -0.6499 | 0.0674 | -0.5092 |
| No writes + effects · CE | four | -0.8248 | -0.7458 | -0.8544 | -0.0919 | -0.8294 | -0.5175 | -0.6437 | -0.8263 | -0.6911 | -0.2797 | -0.4353 |
| No writes + effects · CE | vary | -0.4801 | -0.0622 | -0.8544 | 0.1892 | 0.1416 | -0.5158 | 0.1657 | -0.7549 | -0.5992 | 0.6120 | -0.5395 |
| Vary | none | 0.8149 | 0.0976 | -0.8852 | 0.3560 | 0.8524 | -0.4881 | 0.5101 | 0.7587 | -0.6451 | 0.8523 | -0.4285 |
| Vary | one | 0.7442 | 0.1325 | -0.8506 | 0.5341 | 0.8572 | -0.4464 | 0.6204 | 0.4870 | -0.8233 | 0.8545 | -0.4049 |
| Vary | two | 0.5713 | 0.1207 | -0.8408 | 0.4891 | 0.8226 | -0.4458 | 0.4022 | 0.0051 | -0.5634 | 0.8340 | -0.3884 |
| Vary | four | -0.2965 | -0.1826 | -0.8539 | 0.1975 | 0.5329 | -0.4885 | -0.2502 | -0.7714 | -0.5188 | 0.6459 | -0.4127 |
| Vary | vary | 0.7786 | 0.1462 | -0.8585 | 0.5858 | 0.8613 | -0.4594 | 0.5874 | 0.5928 | -0.7288 | 0.8518 | -0.4300 |
| Vary + effects | none | 0.7996 | 0.1465 | -0.8872 | 0.2790 | 0.8463 | -0.4906 | 0.4585 | 0.8173 | -0.6440 | 0.8537 | -0.3123 |
| Vary + effects | one | 0.7806 | 0.1904 | -0.8625 | 0.5527 | 0.8669 | -0.4592 | 0.6556 | 0.6100 | -0.5941 | 0.8597 | -0.3261 |
| Vary + effects | two | 0.4836 | 0.1017 | -0.8570 | 0.4357 | 0.8286 | -0.4861 | 0.5743 | -0.0762 | -0.5922 | 0.8291 | -0.3438 |
| Vary + effects | four | -0.0982 | -0.1934 | -0.8470 | 0.2041 | 0.3828 | -0.5021 | -0.1750 | -0.7971 | -0.4325 | 0.6170 | -0.4852 |
| Vary + effects | vary | 0.8176 | 0.0658 | -0.8653 | 0.5385 | 0.8625 | -0.4561 | 0.5936 | 0.6901 | -0.6548 | 0.8563 | -0.3872 |
| Hold | none | 0.8277 | 0.1828 | -0.8652 | 0.6118 | 0.8690 | -0.4959 | 0.5293 | 0.8121 | -0.5914 | 0.8593 | -0.3901 |
| Hold | one | 0.8109 | 0.1292 | -0.8560 | 0.6180 | 0.8652 | -0.4603 | 0.6410 | 0.7463 | -0.7766 | 0.8434 | -0.3815 |
| Hold | two | 0.7509 | 0.1297 | -0.8534 | 0.5490 | 0.8561 | -0.4576 | 0.5096 | 0.6088 | -0.8370 | 0.8325 | -0.2893 |
| Hold | four | 0.4982 | 0.0410 | -0.8700 | 0.3380 | 0.7823 | -0.4836 | 0.2640 | -0.0672 | -0.6299 | 0.7798 | -0.3208 |
| Hold | vary | 0.8115 | 0.0690 | -0.8692 | 0.6585 | 0.8541 | -0.4626 | 0.5415 | 0.7263 | -0.7041 | 0.8292 | -0.4828 |
| Hold + effects | none | 0.8333 | 0.1372 | -0.8729 | 0.5601 | 0.8669 | -0.4677 | 0.5204 | 0.8008 | -0.5297 | 0.8602 | -0.4073 |
| Hold + effects | one | 0.7965 | 0.0840 | -0.8463 | 0.6107 | 0.8613 | -0.4538 | 0.5043 | 0.6688 | -0.6892 | 0.8493 | -0.4303 |
| Hold + effects | two | 0.7023 | 0.0532 | -0.8619 | 0.4960 | 0.8418 | -0.4534 | 0.4938 | 0.4820 | -0.5153 | 0.8250 | -0.3909 |
| Hold + effects | four | 0.4218 | -0.1300 | -0.8578 | 0.2815 | 0.6861 | -0.4770 | 0.0793 | -0.3180 | -0.5069 | 0.7302 | -0.4530 |
| Hold + effects | vary | 0.8011 | 0.0324 | -0.8683 | 0.5284 | 0.8530 | -0.4721 | 0.5280 | 0.7064 | -0.5043 | 0.8352 | -0.4501 |

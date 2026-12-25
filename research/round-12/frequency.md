# How often should a training goal change?

[Design](frequency-design.md) · [Second simulator](frequency-transfer.md) · [Exact viewer files](frequency-fixed.md) · [Overview](README.md)

Twelve independent training blocks. Each uses eight starts on every body and both delays. Short and Long differ by a factor of four in the number of generated lives and updates. Mixed includes hidden changes in 20% of practice lives. Changing raises the probability to 60% with the same parent and training budget. We started this follow-up after the Long Mixed file failed the earlier reversal check against Rank. Only Rank uses a menu.

## Ordinary control and a hidden goal reversal

Primary averages the seven main bodies and both delays. Additional averages four more bodies. After a hidden goal change we score the first two seconds and the full ten seconds. Previous gives a second copy feedback from the earlier goal and scores its last ten seconds on the new goal. Benefit compares the two copies with the same weights.

| Training | 0 ms | 40 ms | Primary | Additional | First 2 s | Full 10 s | Previous | Benefit [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0722 | 0.0087 | 0.0404 | -0.3723 | -0.1430 | 0.4591 | -0.5474 | 1.0065 [0.9573, 1.0538] |
| Short | 0.2606 | 0.2331 | 0.2469 | 0.0226 | -0.1870 | 0.1894 | -0.4218 | 0.6112 [0.5737, 0.6592] |
| Long | 0.2926 | 0.2673 | 0.2800 | 0.0526 | -0.2909 | 0.1265 | -0.4719 | 0.5984 [0.5589, 0.6376] |
| Short mixed | 0.2858 | 0.2473 | 0.2666 | 0.0351 | -0.1223 | 0.4618 | -0.5314 | 0.9932 [0.9721, 1.0145] |
| Short changing | 0.2452 | 0.1901 | 0.2176 | -0.0246 | 0.0419 | 0.5907 | -0.5534 | 1.1441 [1.1243, 1.1627] |
| Long mixed | 0.2991 | 0.2671 | 0.2831 | 0.0349 | -0.1546 | 0.4331 | -0.5403 | 0.9734 [0.9287, 1.0182] |
| Long changing | 0.2802 | 0.2340 | 0.2571 | 0.0507 | 0.0608 | 0.5932 | -0.5642 | 1.1574 [1.1135, 1.2012] |

## Planned checks of Long Changing

Positive counts refer to paired training blocks. The last two columns use a Holm correction across the planned one-sided sign tests. The intervals resample paired blocks.

| Measure | Compared with | Difference [95% interval] | Positive | Adjusted p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Short changing | 0.0394 [0.0239, 0.0546] | 10/12 | 0.019287 | Yes |
| Reversal | Long mixed | 0.1601 [0.1221, 0.1986] | 12/12 | 0.000977 | Yes |
| Ordinary | Rank | 0.2166 [0.1981, 0.2373] | 12/12 | 0.000977 | Yes |
| Reversal | Rank | 0.1341 [0.1048, 0.1627] | 12/12 | 0.000977 | Yes |

## What changed?

Each row subtracts the named controller from Long Changing. The last row subtracts the Short effect of switching from Mixed to Changing from the Long effect. Intervals outside the planned comparisons describe the observed variation across runs.

| Comparison | Primary | Additional | After reversal | Benefit of new feedback |
| --- | ---: | ---: | ---: | ---: |
| Rank | 0.2166 [0.1981, 0.2373] | 0.4231 [0.3896, 0.4528] | 0.1341 [0.1048, 0.1627] | 0.1510 [0.1133, 0.1862] |
| Short | 0.0102 [-0.0105, 0.0310] | 0.0282 [-0.0041, 0.0588] | 0.4038 [0.3551, 0.4442] | 0.5462 [0.4644, 0.6154] |
| Long | -0.0229 [-0.0408, -0.0051] | -0.0019 [-0.0435, 0.0399] | 0.4667 [0.4400, 0.4948] | 0.5590 [0.5077, 0.6072] |
| Short mixed | -0.0095 [-0.0263, 0.0078] | 0.0156 [-0.0410, 0.0625] | 0.1314 [0.0898, 0.1681] | 0.1643 [0.1092, 0.2130] |
| Short changing | 0.0394 [0.0239, 0.0546] | 0.0753 [0.0255, 0.1155] | 0.0025 [-0.0349, 0.0374] | 0.0134 [-0.0326, 0.0563] |
| Long mixed | -0.0260 [-0.0379, -0.0130] | 0.0158 [-0.0138, 0.0434] | 0.1601 [0.1221, 0.1986] | 0.1841 [0.1394, 0.2265] |
| Interaction | 0.0229 [0.0028, 0.0453] | 0.0755 [0.0375, 0.1087] | 0.0312 [-0.0172, 0.0810] | 0.0332 [-0.0207, 0.0854] |

## Protected outcomes

These checks preserve the previous thresholds against Rank, including every individual failure count at zero delay. A loss here can outweigh an average improvement. The separate comparison of the exact viewer files also includes Fit 460.

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Short | no | none | Reversal |
| Long | no | none | Reversal |
| Short mixed | yes | none | none |
| Short changing | yes | none | none |
| Long mixed | yes | none | none |
| Long changing | yes | none | none |

# Can one controller keep both improvements?

[Design](duration-design.md) · [Second simulator](duration-transfer.md) · [Exact viewer files](duration-fixed.md) · [Overview](README.md)

Twelve independent training blocks. Each uses eight starts on every body and both delays. Short and Long differ by a factor of four in the number of generated lives and updates. Visible and Mixed add equally long training from those parents. Mixed includes hidden goal changes in 20% of practice lives. Only Rank uses a menu.

## Ordinary control and a hidden goal reversal

Primary averages the seven main bodies and both delays. Additional averages four more bodies. After a hidden goal change we score the first two seconds and the full ten seconds. Previous gives a second copy feedback from the earlier goal and scores its last ten seconds on the new goal. Benefit compares the two copies with the same weights.

| Training | 0 ms | 40 ms | Primary | Additional | First 2 s | Full 10 s | Previous | Benefit [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.0635 | 0.0043 | 0.0339 | -0.3840 | -0.1251 | 0.4835 | -0.5391 | 1.0226 [0.9926, 1.0537] |
| Short | 0.2503 | 0.2286 | 0.2394 | 0.0015 | -0.2209 | 0.1610 | -0.4329 | 0.5939 [0.5338, 0.6577] |
| Long | 0.2923 | 0.2650 | 0.2786 | 0.0360 | -0.2817 | 0.1413 | -0.4698 | 0.6111 [0.5588, 0.6603] |
| Short visible | 0.2828 | 0.2510 | 0.2669 | 0.0291 | -0.2246 | 0.2446 | -0.4829 | 0.7274 [0.6806, 0.7769] |
| Short mixed | 0.2605 | 0.2357 | 0.2481 | 0.0453 | -0.1319 | 0.4620 | -0.5331 | 0.9951 [0.9550, 1.0332] |
| Long visible | 0.3229 | 0.2855 | 0.3042 | 0.0620 | -0.3024 | 0.1935 | -0.4867 | 0.6801 [0.6356, 0.7214] |
| Long mixed | 0.3025 | 0.2696 | 0.2860 | 0.0543 | -0.1168 | 0.4754 | -0.5332 | 1.0085 [0.9754, 1.0399] |

## Planned checks of Long Mixed

Positive counts refer to paired training blocks. The last two columns use a Holm correction across the planned one-sided sign tests. The intervals resample paired blocks.

| Measure | Compared with | Difference [95% interval] | Positive | Adjusted p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Short mixed | 0.0380 [0.0233, 0.0532] | 11/12 | 0.003174 | Yes |
| Reversal | Long visible | 0.2819 [0.2482, 0.3241] | 12/12 | 0.000732 | Yes |
| Ordinary | Rank | 0.2521 [0.2366, 0.2702] | 12/12 | 0.000732 | Yes |

## What changed?

Each row subtracts the named controller from Long Mixed. The last row subtracts the Short effect of switching from Visible to Mixed from the Long effect. Intervals outside the planned comparisons describe the observed variation across runs.

| Comparison | Primary | Additional | After reversal | Benefit of new feedback |
| --- | ---: | ---: | ---: | ---: |
| Rank | 0.2521 [0.2366, 0.2702] | 0.4383 [0.4152, 0.4625] | -0.0082 [-0.0378, 0.0283] | -0.0141 [-0.0482, 0.0228] |
| Short | 0.0466 [0.0322, 0.0618] | 0.0528 [0.0124, 0.0914] | 0.3143 [0.2465, 0.3711] | 0.4146 [0.3258, 0.4917] |
| Long | 0.0074 [-0.0041, 0.0206] | 0.0183 [-0.0176, 0.0570] | 0.3340 [0.2888, 0.3913] | 0.3974 [0.3541, 0.4459] |
| Short visible | 0.0191 [0.0056, 0.0333] | 0.0252 [-0.0244, 0.0781] | 0.2308 [0.1818, 0.2734] | 0.2811 [0.2139, 0.3422] |
| Short mixed | 0.0380 [0.0233, 0.0532] | 0.0090 [-0.0268, 0.0457] | 0.0134 [-0.0245, 0.0450] | 0.0135 [-0.0317, 0.0513] |
| Long visible | -0.0182 [-0.0289, -0.0069] | -0.0077 [-0.0347, 0.0208] | 0.2819 [0.2482, 0.3241] | 0.3284 [0.3004, 0.3626] |
| Interaction | 0.0007 [-0.0126, 0.0136] | -0.0239 [-0.0791, 0.0193] | 0.0645 [0.0336, 0.1075] | 0.0608 [0.0175, 0.1063] |

## Protected outcomes

These checks preserve the previous thresholds against Rank, including every individual failure count at zero delay. A loss here can outweigh an average improvement. The separate comparison of the exact viewer files also includes Fit 460.

| Policy | Passed against Rank | Higher failure counts at 0 ms | Consistent losses |
| --- | ---: | ---: | ---: |
| Short | no | none | Reversal |
| Long | no | none | Reversal |
| Short visible | no | none | Reversal |
| Short mixed | yes | none | none |
| Long visible | no | none | Reversal |
| Long mixed | yes | none | none |

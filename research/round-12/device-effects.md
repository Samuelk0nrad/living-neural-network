# How much does retraining on different hardware change the score?

[Hardware change](device-design.md) · [Original study](coverage-design.md)

Both versions start from the same parent and exogenous draws. Every row gives GPU minus CPU reward on the same initial conditions with unchanged deployment code. The comparison combines matrix precision, optimizer implementation and other numerical details. It cannot identify any single cause. It also cannot estimate how widely scores vary across all retrainings.

The first two columns for each recipe average eight planar starts per delay. The other ten bodies and rover average both delays. The rover contributes to the ten-body mean. Mean absolute change takes the absolute value after averaging each block, so opposite effects within a block can cancel.

## Lag

| Run | Flight 0 ms | Flight 40 ms | Other ten | Rover |
| --- | ---: | ---: | ---: | ---: |
| 1240 | -0.04566 | 0.05990 | 0.00656 | 0.34727 |
| 1241 | -0.00699 | -0.05351 | 0.00227 | 0.02664 |
| 1242 | 0.16147 | -0.08990 | -0.03152 | -0.09373 |
| 1243 | -0.21400 | -0.05355 | -0.06597 | 0.23555 |
| 1244 | -0.12210 | -0.14235 | 0.00286 | 0.13365 |
| 1245 | 0.06573 | -0.03704 | 0.05239 | 0.15262 |
| 1246 | 0.15046 | -0.01716 | -0.15951 | -0.28542 |
| 1247 | 0.06304 | 0.09704 | -0.05114 | -0.43589 |
| 1248 | 0.11979 | 0.01639 | 0.03729 | -0.03941 |
| 1249 | 0.01845 | -0.04976 | 0.00232 | 0.02478 |
| 1250 | 0.08420 | -0.12180 | 0.00259 | -0.33845 |
| 1251 | 0.20987 | 0.01537 | -0.01675 | -0.05491 |
| Mean | 0.04036 | -0.03136 | -0.01822 | -0.02727 |
| Mean absolute | 0.10515 | 0.06281 | 0.03593 | 0.18069 |

## Focus

| Run | Flight 0 ms | Flight 40 ms | Other ten | Rover |
| --- | ---: | ---: | ---: | ---: |
| 1240 | 0.00929 | 0.18745 | -0.05187 | -0.07116 |
| 1241 | 0.07516 | -0.01622 | 0.01094 | 0.14503 |
| 1242 | 0.06659 | -0.11651 | 0.12052 | 0.19433 |
| 1243 | 0.14424 | -0.22985 | 0.08417 | 0.00523 |
| 1244 | 0.22520 | 0.17963 | 0.02906 | -0.04452 |
| 1245 | 0.32215 | 0.15485 | 0.08773 | 0.18271 |
| 1246 | 0.22189 | 0.09306 | -0.03846 | -0.27445 |
| 1247 | 0.16461 | -0.08077 | 0.04099 | 0.00911 |
| 1248 | 0.12580 | -0.07062 | 0.07723 | -0.21531 |
| 1249 | 0.07668 | 0.07067 | -0.04416 | -0.00600 |
| 1250 | -0.26988 | 0.13763 | -0.05649 | -0.04102 |
| 1251 | 0.43877 | 0.02048 | -0.00406 | 0.06897 |
| Mean | 0.13337 | 0.02748 | 0.02130 | -0.00392 |
| Mean absolute | 0.17836 | 0.11315 | 0.05380 | 0.10482 |

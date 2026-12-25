# Do fewer forecasts still work?

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

[Budget plan](budget-plan.md) · [Raw visits](data/budgets.npz) · [CPU timing](timing.md)

**At eleven forecasts, refinement improved over Rank by +0.013604 on average and won 10 of 12 blocks.** Its score still fell short of full Rank. The median time was 1.197 ms for eleven forecasts in two passes and 0.930 ms for full Rank in one pass.

Rank scored 0.045237 with the normal 5,000 forecasts per 20-second visit. Every method replans 250 times. The reduced methods use 2,750 forecasts (45% fewer). The wider controls use 10,000 or 32,000. The table shows changes from full Rank on the same starts. Controller time is the median in milliseconds from the second timing pass. The tests reuse the main starts and the intervals are exploratory.

| Method | Forecasts | Score | Change | 95% interval | Wins | Transfer | CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank · 20 | 5000 | 0.045237 | — | — | — | — | 0.930 |
| Rank · 11 | 2750 | 0.025075 | −0.020162 | [−0.030557, −0.010335] | 1/12 | −0.011314 | 0.843 |
| Direct · 11 | 2750 | 0.016758 | −0.028479 | [−0.038859, −0.018266] | 1/12 | −0.006409 | 0.893 |
| Refinement · 11 | 2750 | 0.038679 | −0.006558 | [−0.015155, +0.001756] | 4/12 | +0.003939 | 1.197 |
| Hybrid · 11 | 2750 | 0.010497 | −0.034740 | [−0.042511, −0.027078] | 0/12 | +0.012658 | 1.201 |
| Rank · 40 | 10000 | 0.053228 | +0.007991 | [+0.002327, +0.013478] | 9/12 | −0.002541 | 1.255 |
| Rank · 128 | 32000 | 0.045697 | +0.000460 | [−0.004408, +0.004866] | 6/12 | −0.005231 | 2.580 |

Doubling the standard budget gave the best mean here. It also increased ordinary drone and quadcopter crashes. At 128 forecasts the average improvement almost disappeared. The two wider searches both scored lower on the four transfer bodies. More search alone offered no reliable route to better control across bodies.

## Which methods use eleven forecasts best?

The first comparison is against Rank with the same 11-command allowance. The second compares each method to its own full version. All estimates use 12 paired training blocks.

| Method | vs Rank 11 | 95% interval | Wins | vs own full | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank · 11 | +0.000000 | [+0.000000, +0.000000] | 0/12 | −0.020162 | [−0.030557, −0.010335] | 1/12 |
| Direct · 11 | −0.008317 | [−0.021795, +0.005898] | 5/12 | +0.013253 | [+0.002343, +0.024719] | 8/12 |
| Refinement · 11 | +0.013604 | [+0.005201, +0.022923] | 10/12 | −0.006816 | [−0.016836, +0.002071] | 6/12 |
| Hybrid · 11 | −0.014578 | [−0.028711, −0.000507] | 2/12 | −0.003382 | [−0.010298, +0.003874] | 4/12 |

## Delay and ordinary failures

Changes are relative to Rank with the standard menu. Counts are ordinary crashes and falls over 96 starts for each body.

| Method | 0 ms | 40 ms | Drone | Pole | Quad |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank · 20 | — | — | 1192 | 992 | 963 |
| Rank · 11 | −0.014639 | −0.025685 | 1162 | 975 | 948 |
| Direct · 11 | −0.017584 | −0.039374 | 1218 | 1000 | 982 |
| Refinement · 11 | −0.005841 | −0.007275 | 1178 | 985 | 970 |
| Hybrid · 11 | −0.021478 | −0.048001 | 1202 | 979 | 988 |
| Rank · 40 | +0.011298 | +0.004683 | 1204 | 983 | 966 |
| Rank · 128 | +0.007406 | −0.006486 | 1224 | 999 | 977 |

## Body-level changes from full Rank

| Body | Rank · 11 | Direct · 11 | Refinement · 11 | Hybrid · 11 | Rank · 40 | Rank · 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | −0.026076 | −0.129086 | −0.005675 | −0.154465 | +0.002758 | −0.020723 |
| Reaching arm | −0.022812 | −0.004491 | +0.002324 | −0.026546 | −0.000896 | +0.011551 |
| Drone | +0.000262 | −0.003501 | +0.000949 | −0.000713 | −0.000874 | −0.005226 |
| Cart and pole | +0.011445 | −0.030488 | +0.001544 | −0.001751 | −0.009069 | −0.034562 |
| Tracker | −0.033872 | −0.026465 | −0.007574 | −0.035229 | +0.015840 | +0.013213 |
| Quadcopter | −0.003359 | −0.010136 | −0.005513 | −0.010385 | −0.002892 | −0.005687 |
| Rover | −0.066720 | +0.004815 | −0.031960 | −0.014090 | +0.051068 | +0.044654 |
| Tilting tray | −0.010040 | −0.000541 | +0.014970 | +0.062342 | −0.014003 | −0.007857 |
| Overhead crane | −0.007183 | −0.009433 | −0.006642 | −0.009462 | −0.015292 | −0.009342 |
| Connected tanks | −0.022909 | +0.012420 | −0.000386 | +0.003130 | +0.011876 | +0.002443 |
| Wheel | −0.005124 | −0.028083 | +0.007813 | −0.005378 | +0.007255 | −0.006166 |

## How much depends on a single body?

At 40 forecasts, the main gain was +0.007991. Removing the rover reduced it to +0.000811 with a 95% interval of [−0.003635, +0.005200]. We checked this after seeing the results. Each row leaves out the named body and averages the other six with equal weight. The four transfer bodies remain separate.

| Omitted body | Rank · 11 | Direct · 11 | Refinement · 11 | Hybrid · 11 | Rank · 40 | Rank · 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | −0.019176 | −0.011711 | −0.006705 | −0.014785 | +0.008863 | +0.003990 |
| Reaching arm | −0.019720 | −0.032477 | −0.008038 | −0.036105 | +0.009472 | −0.001389 |
| Drone | −0.023566 | −0.032642 | −0.007809 | −0.040411 | +0.009468 | +0.001408 |
| Cart and pole | −0.025430 | −0.028144 | −0.007908 | −0.040238 | +0.010834 | +0.006297 |
| Tracker | −0.017877 | −0.028814 | −0.006389 | −0.034658 | +0.006683 | −0.001666 |
| Quadcopter | −0.022962 | −0.031536 | −0.006732 | −0.038799 | +0.009805 | +0.001484 |
| Rover | −0.012402 | −0.034028 | −0.002324 | −0.038181 | +0.000811 | −0.006906 |

Budget counts refer to two-step forecasts. The smaller methods still generate the full set of possible directions before forecasting the retained subset. The two wider searches use one larger batch and the unchanged original ranking model. This measures the cost of the deployed implementation, including its batching choices.

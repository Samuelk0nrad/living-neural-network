# Can the same ranker learn to use the new commands?

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

**Mixing generated and ordinary menus during training did not yield a clear improvement.** The most promising scorer was the existing residual version, trained only on ordinary menus. It can correct the score even when its two forecasts agree.

[Selection plan](selection-plan.md) · [Fixed-state records](data/selection.npz) · [Autonomous follow-up](horizon.md)

## What would perfect blending buy?

The mean gap between Rank and the best option was 0.026565 across the four main-set menus. An ideal controller allowed to set an independent blend for each option could recover at most 0.012989, or 48.9%. Even that generous model would leave **51.1% of the gap**. Resampling the paired fits gives a 95% interval of 47.5% to 54.7% for that share of missed reward. In 43.7% of individual menus the best return was unreachable. The calculation applies only to these two forecasts and this blend.

Each command has two mean forecasts after subtracting their respective menu averages. Put the candidate at its higher endpoint and all other actions at their lower endpoint. If the candidate still cannot reach the largest lower endpoint, no blend can select it. Among all potentially winning actions we take the best measured reward, allowing ties in its favor. The live rule has no future labels and must infer its blend from shared parameters.

## Exactly the same final menus

Each new fit used 32,768 shared records, one 19- or 21-command menu per record, 655,360 labels and 1,024 optimizer updates. The mixture draws a quarter of its records from each proposal family including Rank. All four models were retrained from the same initial shared weights within each fit. Blend has 801 weights and Residual has 817. The original model comes from Round 10 and differs in its training data.

The 12 fitted blocks each contribute two new starts, 11 bodies, two delays and eight checkpoints. This gives 4,224 physical states and 16,896 full menus. The main seven bodies supply 2,688 of those states. The original Rank driver determines the history, the original probe scores determine the proposals and only final scoring varies. Values after Rank show differences from its choice on the same menu.

| Menu | Rank | Blend ordinary | Blend mixed | Residual ordinary | Residual mixed | Ideal blend | Best offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | −0.002907 | −0.000404 | −0.000346 | −0.000171 | −0.000011 | +0.011075 | +0.023526 |
| Direct | −0.004365 | −0.000319 | +0.000273 | +0.000537 | +0.000193 | +0.014845 | +0.029726 |
| Refinement | −0.002847 | −0.000003 | +0.000145 | +0.000740 | +0.000233 | +0.012584 | +0.026078 |
| Hybrid | −0.004268 | +0.000172 | +0.000271 | +0.000894 | +0.000265 | +0.013453 | +0.026932 |

## Matched contrasts across the four sources

| Budget | Scoring contrast | Change | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: |
| Full | Mixed vs ordinary · blend | +0.000224 | [−0.000215, +0.000721] | 7/12 |
| Full | Mixed vs ordinary · residual | −0.000330 | [−0.001039, +0.000351] | 5/12 |
| Full | Residual vs blend · ordinary | +0.000638 | [+0.000195, +0.001056] | 10/12 |
| Full | Residual vs Rank · ordinary | +0.000500 | [+0.000037, +0.000921] | 10/12 |
| 11 | Mixed vs ordinary · blend | +0.000266 | [−0.000153, +0.000783] | 8/12 |
| 11 | Mixed vs ordinary · residual | −0.000004 | [−0.000576, +0.000500] | 8/12 |
| 11 | Residual vs blend · ordinary | +0.000664 | [−0.000006, +0.001306] | 9/12 |
| 11 | Residual vs Rank · ordinary | +0.000466 | [−0.000181, +0.001002] | 9/12 |

Averaging menu sources first keeps each fit as one unit. All intervals are exploratory. The ordinary residual result prompted a new test with one shared residual ranker making both probe and final decisions in the [closed loop](horizon.md).

## Does the effect of mixed training vary with the source?

Within each score rule, compare mixed training minus ordinary training on the same offered commands. Positive means that changing the menu distribution during training improved the chosen reward.

| Budget | Menu | Blend | 95% interval | Wins | Residual | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | Rank | +0.000058 | [−0.000372, +0.000518] | 6/12 | +0.000160 | [−0.000515, +0.000879] | 7/12 |
| Full | Direct | +0.000592 | [−0.000055, +0.001277] | 7/12 | −0.000344 | [−0.001573, +0.000810] | 5/12 |
| Full | Refinement | +0.000147 | [−0.000377, +0.000731] | 6/12 | −0.000507 | [−0.001318, +0.000100] | 4/12 |
| Full | Hybrid | +0.000098 | [−0.000709, +0.000913] | 4/12 | −0.000629 | [−0.001246, +0.000013] | 3/12 |
| 11 | Rank | +0.000192 | [−0.000305, +0.000842] | 5/12 | +0.000273 | [−0.000183, +0.000781] | 8/12 |
| 11 | Direct | +0.000223 | [−0.000260, +0.000742] | 7/12 | −0.000247 | [−0.001108, +0.000436] | 7/12 |
| 11 | Refinement | +0.000360 | [−0.000126, +0.000910] | 7/12 | −0.000086 | [−0.000477, +0.000319] | 5/12 |
| 11 | Hybrid | +0.000291 | [−0.000346, +0.000943] | 7/12 | +0.000043 | [−0.000966, +0.000886] | 8/12 |

## How much is lost with only eleven options?

The remaining nine probes and two extra commands form a subset of the full menu. The 11-command Rank keeps the first five symmetric pairs plus zero. Original Rank scores all menus in this table. Own compares against the same source with its full allowance. Rank 11 uses the smaller baseline. The final interval and wins refer to the normal Rank budget.

| Source | Score | vs own full | vs Rank 11 | vs Rank full | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | −0.003875 | −0.000968 | +0.000000 | −0.000968 | [−0.001805, −0.000073] | 2/12 |
| Direct | −0.004451 | −0.000086 | −0.000576 | −0.001544 | [−0.002467, −0.000531] | 2/12 |
| Refinement | −0.003807 | −0.000960 | +0.000068 | −0.000900 | [−0.001629, −0.000148] | 3/12 |
| Hybrid | −0.004672 | −0.000404 | −0.000796 | −0.001764 | [−0.002483, −0.000972] | 1/12 |

The selected command can improve while the best option degrades. See [autonomous budget tests](budgets.md) for what happens after the next observation.

## How much can blending recover by body?

Each row averages over all four full menus. Gap is best offered minus Rank. Recoverable is the ideal blend minus Rank. Outside is the reward difference unreachable with these forecasts. Residual shows the actual change from using the ordinary residual rule.

| Body | Gap | Recoverable | Outside | Residual |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | 0.015040 | 0.004804 | 0.010236 | −0.000270 |
| Reaching arm | 0.087892 | 0.056432 | 0.031459 | +0.002881 |
| Drone | 0.008126 | 0.002946 | 0.005180 | +0.000959 |
| Cart and pole | 0.021093 | 0.006780 | 0.014313 | +0.000583 |
| Tracker | 0.034169 | 0.012077 | 0.022092 | −0.000290 |
| Quadcopter | 0.000554 | 0.000102 | 0.000452 | −0.000121 |
| Rover | 0.019085 | 0.007784 | 0.011301 | −0.000242 |
| Tilting tray | 0.003420 | 0.000802 | 0.002618 | −0.000001 |
| Overhead crane | 0.000667 | 0.000095 | 0.000571 | −0.000017 |
| Connected tanks | 0.013633 | 0.007320 | 0.006313 | −0.000543 |
| Wheel | 0.011168 | 0.002930 | 0.008238 | +0.000207 |

# Decisions on identical histories

[Round 10](README.md) · [Test plan](confirmation.md) · [Full visits](driving.md) · [Replication](replication.md)

How much could the controller have gained by choosing another available command? Lower is better. At each checkpoint, the simulator holds every command for 160 ms in private copies. Subtract the chosen command’s mean reward from the best measured one. This includes ties and failures. The model sees only its earlier reports and the current forecasts. Only Original drives the shared history.

There are 10,752 decisions on seven main bodies and 6,144 on four extra bodies. The starts, bodies, delays and checkpoints are matched. The independent units are the 12 fitted networks and their assigned starts. Uncertainty intervals use 20,000 paired resamples of these units.

## Three primary comparisons

Changes are candidate minus Original. The intervals are ordinary paired 95% bootstrap intervals. The one-sided sign test excludes ties and uses Holm adjustment across these three tests. Passing here concerns only immediate decisions.

| Controller | Change | 95% interval | Wins | Adjusted p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switch by value | +0.000004 | -0.000187 to +0.000167 | 4 | 1.000000 | No |
| Sequence by value | -0.00000009 | -0.000008 to +0.000007 | 2 | 1.000000 | No |
| Relative ranking | -0.000433 | -0.000616 to -0.000264 | 11 | 0.009521 | Yes |

## Was the right history useful?

For each current menu, give the scorer each of the eight histories at the same fit, body, delay and checkpoint once, including its own. This is the exact expected cost of uniform reassignment. The menu already contains the ordinary reward correction and therefore its own memory. This test isolates the **additional** evidence consumed by the new scorer. A value of zero wins can also mean the controller ignores this input entirely.

| Controller | Main | Shuffled | Wins vs Original | Wins vs shuffle | Extra bodies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.023895 | 0.023895 | — | 0 | 0.005693 |
| Prior only | 0.022113 | 0.022113 | 11 | 0 | 0.004427 |
| Fit cross | 0.022144 | 0.022144 | 11 | 0 | 0.005908 |
| Fixed blend | 0.023886 | 0.023886 | 3 | 0 | 0.005685 |
| Recent error | 0.022831 | 0.022790 | 11 | 5 | 0.004832 |
| Extended fixed blend | 0.024329 | 0.024329 | 1 | 0 | 0.005835 |
| Switch by value | 0.023899 | 0.023867 | 4 | 6 | 0.005544 |
| Switch by wins | 0.023894 | 0.023854 | 6 | 6 | 0.005563 |
| Switch without history | 0.024033 | 0.024033 | 1 | 0 | 0.005638 |
| Sequence by value | 0.023895 | 0.023892 | 2 | 2 | 0.005690 |
| Unordered sequence by value | 0.023895 | 0.023895 | 1 | 0 | 0.005693 |
| Sequence by error | 0.023810 | 0.023651 | 10 | 2 | 0.005678 |
| Sequence by margin | 0.023086 | 0.022899 | 12 | 4 | 0.005507 |
| Unordered sequence by margin | 0.022996 | 0.022974 | 12 | 5 | 0.005480 |
| Shared reward differences | 0.023690 | 0.023650 | 9 | 5 | 0.005648 |
| Per-command reward differences | 0.023774 | 0.023648 | 7 | 4 | 0.005663 |
| Relative ranking | 0.023462 | 0.023365 | 11 | 5 | 0.005600 |
| Shared ranking | 0.023633 | 0.023517 | 10 | 3 | 0.005596 |
| Ranking with a residual | 0.023519 | 0.023741 | 10 | 7 | 0.005450 |
| Ranking with a directional correction | 0.023529 | 0.023420 | 10 | 6 | 0.005558 |
| Switch with 160 ms replanning | 0.023948 | 0.023862 | 4 | 4 | 0.005563 |
| Switch with 800 ms replanning | 0.023698 | 0.023464 | 6 | 3 | 0.005484 |

Relative ranking vs shuffled evidence changed cost by +0.000097 with interval -0.000084 to +0.000323. A positive change favors shuffling. For a separate test that removes this input during training too, see the [new fits](replication.md).

## Does the order of the same observations help?

This exploratory check permutes completed records **within** a history. Keep each reward with its original forecasts and errors, and leave all padding in place. Use eight independently seeded orders per menu with the same permutations for every method. The second test keeps the latest record last. Changed is the fraction of choices affected on the main bodies. Differences are chronological minus permuted cost, with negative values favoring chronological evidence. Parentheses count lower-cost fits.

| Method | Changed | All records | 95% interval | Keep latest | Extra, all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switch by value | 5.00% | +0.000072 (4/12) | -0.000089 to +0.000218 | +0.000022 (5/12) | +0.000029 (5/12) |
| Switch without history | 0.00% | 0.000000 (0/12) | 0.000000 to 0.000000 | 0.000000 (0/12) | 0.000000 (0/12) |
| Sequence by value | 0.17% | -0.000002 (1/12) | -0.000080 to +0.000074 | +0.000014 (1/12) | -0.000001 (1/12) |
| Unordered sequence by value | 0.00% | 0.000000 (0/12) | 0.000000 to 0.000000 | 0.000000 (0/12) | 0.000000 (0/12) |
| Sequence by margin | 5.13% | +0.000479 (0/12) | +0.000302 to +0.000672 | +0.000361 (0/12) | +0.000116 (1/12) |
| Unordered sequence by margin | 0.00% | 0.000000 (0/12) | 0.000000 to 0.000000 | 0.000000 (0/12) | 0.000000 (0/12) |
| Relative ranking | 5.10% | +0.000071 (6/12) | -0.000131 to +0.000344 | 0.000000 (0/12) | -0.000004 (6/12) |
| Ranking with a residual | 9.19% | -0.000243 (9/12) | -0.000618 to +0.000093 | 0.000000 (0/12) | -0.000005 (7/12) |
| Switch with 800 ms replanning | 6.53% | +0.000203 (4/12) | -0.000045 to +0.000448 | +0.000115 (4/12) | +0.000026 (3/12) |

A model built from means, spreads and the last record can use the latest observation but has no explicit representation of the order among older records. Changing a decision alone does not demonstrate a gain. The [smooth weighting control](share.md) also uses error order.

## What changed in the commands?

All counts refer to the 10,752 main choices. Third means neither the prior winner nor the corrected winner. Saved and lost are sums of reward differences compared with Original, before division by the decision count.

| Controller | Same | Third | Helped | Hurt | Saved | Lost | Best or tied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 10752 | 0 | 0 | 0 | 0.000000 | 0.000000 | 4231 |
| Prior only | 7405 | 0 | 1428 | 1473 | 71.467603 | 52.310392 | 4256 |
| Fit cross | 7190 | 3172 | 1658 | 1346 | 54.971974 | 36.146588 | 4386 |
| Fixed blend | 10735 | 16 | 8 | 9 | 0.138218 | 0.046800 | 4229 |
| Recent error | 9105 | 0 | 782 | 727 | 35.990586 | 24.552766 | 4278 |
| Extended fixed blend | 10305 | 447 | 178 | 247 | 1.011463 | 5.681821 | 4219 |
| Switch by value | 10091 | 0 | 214 | 268 | 3.248180 | 3.289842 | 4222 |
| Switch by wins | 9822 | 0 | 306 | 306 | 7.371903 | 7.361206 | 4247 |
| Switch without history | 10157 | 0 | 162 | 326 | 2.145639 | 3.637488 | 4217 |
| Sequence by value | 10741 | 0 | 3 | 2 | 0.030487 | 0.029570 | 4231 |
| Unordered sequence by value | 10751 | 0 | 1 | 0 | 0.000527 | 0.000000 | 4232 |
| Sequence by error | 10618 | 98 | 52 | 37 | 1.134175 | 0.225333 | 4231 |
| Sequence by margin | 9815 | 664 | 471 | 340 | 14.296079 | 5.604525 | 4257 |
| Unordered sequence by margin | 9823 | 694 | 463 | 369 | 15.140529 | 5.483283 | 4249 |
| Shared reward differences | 10517 | 115 | 95 | 68 | 3.379092 | 1.183772 | 4232 |
| Per-command reward differences | 10445 | 195 | 114 | 101 | 3.125877 | 1.832211 | 4224 |
| Relative ranking | 9944 | 532 | 325 | 336 | 9.493088 | 4.839326 | 4231 |
| Shared ranking | 10255 | 295 | 204 | 189 | 6.483101 | 3.672433 | 4232 |
| Ranking with a residual | 9118 | 1422 | 712 | 687 | 19.689465 | 15.645245 | 4178 |
| Ranking with a directional correction | 9096 | 1363 | 713 | 684 | 17.081885 | 13.146895 | 4170 |
| Switch with 160 ms replanning | 10073 | 0 | 213 | 290 | 3.225798 | 3.800382 | 4214 |
| Switch with 800 ms replanning | 9676 | 0 | 370 | 463 | 12.716323 | 10.601445 | 4219 |

## Reassign choices instead of evidence

For controllers limited to the two proposed winners, reassign their binary decisions among disagreements in the same block. Each disagreement gets exactly the block frequency of picking Live. Keep agreements fixed. This control asks whether timing helped beyond how often the controller switched.

| Controller | Actual | Reassigned | Change | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recent error | 0.022831 | 0.022763 | +0.000068 | -0.000275 to +0.000448 | 7 |
| Switch by value | 0.023899 | 0.023758 | +0.000140 | -0.000060 to +0.000323 | 4 |
| Switch by wins | 0.023894 | 0.023585 | +0.000309 | +0.000145 to +0.000474 | 2 |
| Switch without history | 0.024033 | 0.023863 | +0.000170 | +0.000030 to +0.000316 | 4 |
| Switch with 160 ms replanning | 0.023948 | 0.023655 | +0.000293 | +0.000120 to +0.000455 | 2 |
| Switch with 800 ms replanning | 0.023698 | 0.023392 | +0.000306 | +0.000135 to +0.000487 | 1 |

## Body contributions

Each entry is the change in mean cost from Original for that body. The last column recomputes the relative ranking difference over the rest of the same group after leaving that body out.

| Body | Original cost | Prior | Switch | Sequence | Ranking | Without body |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| polar | 0.014853 | -0.002613 | -0.000085 | 0.000000 | +0.000089 | -0.000520 |
| arm | 0.073383 | +0.004171 | +0.000401 | -0.000003 | -0.001588 | -0.000240 |
| raw_drone | 0.008245 | -0.000207 | -0.000126 | 0.000000 | +0.000119 | -0.000525 |
| cartpole | 0.019959 | -0.001988 | +0.000069 | 0.000000 | -0.001343 | -0.000281 |
| tracker | 0.029544 | -0.005992 | -0.000307 | +0.000003 | -0.000251 | -0.000463 |
| quad | 0.000514 | +0.000226 | +0.000086 | 0.000000 | -0.000005 | -0.000504 |
| rover | 0.020766 | -0.006069 | -0.000011 | -0.00000034 | -0.000051 | -0.000496 |
| tray | 0.002285 | -0.000106 | -0.000031 | 0.000000 | -0.000027 | -0.000114 |
| crane | 0.000601 | -0.000030 | -0.000005 | 0.000000 | -0.000004 | -0.000122 |
| tanks | 0.011738 | -0.004872 | -0.000354 | 0.000000 | -0.000119 | -0.000083 |
| wheel | 0.008146 | -0.000056 | -0.000206 | -0.000008 | -0.000219 | -0.000050 |

## Motor delay and transfer

Actual costs for both delays. The extra mechanisms are the tray, crane, connected tanks and telescoping wheel.

| Controller | Main 0 ms | Main 40 ms | Extra 0 ms | Extra 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.030555 | 0.017234 | 0.007984 | 0.003401 |
| Prior only | 0.029064 | 0.015162 | 0.006196 | 0.002657 |
| Fit cross | 0.028724 | 0.015564 | 0.008213 | 0.003603 |
| Fixed blend | 0.030538 | 0.017234 | 0.007971 | 0.003399 |
| Recent error | 0.029191 | 0.016471 | 0.006700 | 0.002964 |
| Extended fixed blend | 0.031194 | 0.017464 | 0.008186 | 0.003485 |
| Switch by value | 0.030512 | 0.017285 | 0.007756 | 0.003331 |
| Switch by wins | 0.030488 | 0.017299 | 0.007737 | 0.003390 |
| Switch without history | 0.030832 | 0.017235 | 0.007893 | 0.003383 |
| Sequence by value | 0.030554 | 0.017235 | 0.007980 | 0.003401 |
| Unordered sequence by value | 0.030555 | 0.017234 | 0.007984 | 0.003401 |
| Sequence by error | 0.030417 | 0.017204 | 0.007960 | 0.003397 |
| Sequence by margin | 0.029381 | 0.016791 | 0.007733 | 0.003282 |
| Unordered sequence by margin | 0.029167 | 0.016826 | 0.007721 | 0.003239 |
| Shared reward differences | 0.030366 | 0.017015 | 0.007889 | 0.003407 |
| Per-command reward differences | 0.030458 | 0.017090 | 0.007924 | 0.003403 |
| Relative ranking | 0.029957 | 0.016967 | 0.007816 | 0.003385 |
| Shared ranking | 0.030272 | 0.016995 | 0.007802 | 0.003390 |
| Ranking with a residual | 0.030173 | 0.016864 | 0.007599 | 0.003300 |
| Ranking with a directional correction | 0.030057 | 0.017000 | 0.007725 | 0.003391 |
| Switch with 160 ms replanning | 0.030656 | 0.017241 | 0.007755 | 0.003371 |
| Switch with 800 ms replanning | 0.030740 | 0.016656 | 0.007683 | 0.003285 |

## Direct comparisons between variants

Negative changes favor the first named method. These are exploratory checks for the loss, history, scoring freedom and replanning horizon. Selecting the most favorable entry would need a new test.

| Method | Compared with | Change | 95% interval | Wins |
| --- | --- | ---: | ---: | ---: |
| Switch by value | Switch by wins | +0.000005 | -0.000340 to +0.000387 | 7 |
| Switch by value | Switch without history | -0.000135 | -0.000323 to +0.000040 | 8 |
| Sequence by value | Unordered sequence by value | -0.00000004 | -0.000008 to +0.000008 | 1 |
| Sequence by value | Sequence by error | +0.000084 | +0.000034 to +0.000140 | 2 |
| Sequence by margin | Unordered sequence by margin | +0.000090 | -0.000047 to +0.000227 | 4 |
| Sequence by margin | Sequence by value | -0.000808 | -0.001060 to -0.000554 | 12 |
| Relative ranking | Shared ranking | -0.000171 | -0.000426 to +0.000066 | 7 |
| Relative ranking | Per-command reward differences | -0.000313 | -0.000529 to -0.000114 | 10 |
| Per-command reward differences | Shared reward differences | +0.000084 | -0.000122 to +0.000289 | 5 |
| Ranking with a directional correction | Extended fixed blend | -0.000800 | -0.001016 to -0.000602 | 12 |
| Ranking with a directional correction | Ranking with a residual | +0.000010 | -0.000384 to +0.000397 | 7 |
| Ranking with a directional correction | Relative ranking | +0.000067 | -0.000183 to +0.000336 | 6 |
| Ranking with a residual | Extended fixed blend | -0.000811 | -0.001167 to -0.000400 | 10 |
| Ranking with a residual | Relative ranking | +0.000057 | -0.000262 to +0.000435 | 9 |
| Switch with 160 ms replanning | Switch by value | +0.000050 | -0.000076 to +0.000179 | 5 |
| Switch with 800 ms replanning | Switch by value | -0.000201 | -0.000526 to +0.000080 | 8 |
| Switch with 800 ms replanning | Switch with 160 ms replanning | -0.000250 | -0.000578 to +0.000035 | 8 |

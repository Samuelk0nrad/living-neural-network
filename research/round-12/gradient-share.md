# How much do gradients agree across different rigs?

[Protocol](device-design.md) · [Overview](README.md)

Each fixed CPU checkpoint from fit 1240 acts on the same random draws in 24 independent groups. Each group continues 80 lives over four windows with derivatives stopped between windows. We measure all 101,640 parameter gradients after the usual internal bounds and before global clipping. No weights change. Both loss settings keep the computation cost.

| Checkpoint | Auxiliary | Agreement [95% interval] | Implied batch | Batch interval | Draws ≤ 0 | Draws > 1 | Undefined draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.0 | 3.37% [1.38%, 5.92%] | 2291 | [1271, 5698] | 0 | 0 | 0 |
| Parent | 0.065 | 10.17% [8.43%, 12.25%] | 706 | [573, 869] | 0 | 0 | 0 |
| Lag 512 | 0.0 | 1.73% [0.73%, 2.92%] | 4537 | [2659, 10892] | 9 | 0 | 0 |
| Lag 512 | 0.065 | 1.97% [0.96%, 3.16%] | 3981 | [2455, 8216] | 1 | 0 | 0 |
| Lag 1,024 | 0.0 | 0.87% [0.15%, 1.85%] | 9089 | [4245, 53852] | 221 | 0 | 0 |
| Lag 1,024 | 0.065 | 1.03% [0.31%, 2.01%] | 7683 | [3903, 25921] | 74 | 0 | 0 |

Agreement s divides the mean dot product across different groups by the mean squared length of one window gradient. The 20,000 bootstrap draws resample complete groups. Copies of the same original group never form pairs. Signed estimates enter the percentiles. Draws without eligible pairs or gradient energy are undefined.

The implied batch 80 × (1 − s) / s assumes independent examples with equal variance. Unequal repetition of groups can yield estimates above one. We transform only the portion of the agreement interval above zero and at most one. A dash means no admissible estimate, and an interval reaching zero has no finite upper batch limit. This single-fit diagnostic cannot establish that increasing batch size improves control.

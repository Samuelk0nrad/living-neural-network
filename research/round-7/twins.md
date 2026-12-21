# Can different goals for the same motion improve control?

**Keep the existing recommendation.** No new recipe passed all three comparisons.
The [registered test](learning-protocol.md) keeps the deployed controller
unchanged. Each training run uses the same physical history, actions,
batch order and number of updates as the matching [baseline](scale.md).
All GPU models use Adaptive 8/16. Failure counts are planar crashes,
cart falls and quad crashes. Fits show ordinary / 40 ms wins out of six.

The [alternate labels](reward-evidence.md) reverse a hidden target or
change which readings matter. The [contrast loss](decision-evidence.md)
emphasizes how changing that objective changes which command helps.
Both labels are available only during pretraining.

## Did the change work across movement models?

Each row averages the three movement models before counting positive
changes among six matched training seeds. Both counts model types whose
two mean scores improved. Pass also requires at least four of six wins
at both timings and a positive gain after omitting any one body.
These rows reuse training seeds and starts.

| Change | Size | Ordinary | 40 ms | Fits | Both | Pass |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Opposite labels vs base | small | -0.00161 | +0.00032 | 3 / 2 | 0/3 | 0/3 |
| Opposite labels vs base | large | -0.00380 | -0.00245 | 3 / 3 | 1/3 | 0/3 |
| Opposite contrast vs base | small | -0.00259 | +0.00069 | 4 / 3 | 0/3 | 0/3 |
| Opposite contrast vs base | large | +0.00463 | +0.00260 | 5 / 2 | 1/3 | 0/3 |
| New source labels vs base | small | -0.25185 | -0.20105 | 0 / 0 | 0/3 | 0/3 |
| New source labels vs base | large | -0.24710 | -0.19558 | 0 / 0 | 0/3 | 0/3 |
| New source contrast vs base | small | -0.25635 | -0.20232 | 0 / 0 | 0/3 | 0/3 |
| New source contrast vs base | large | -0.25132 | -0.19463 | 0 / 0 | 0/3 | 0/3 |
| Opposite contrast vs labels | small | -0.00098 | +0.00037 | 2 / 3 | 1/3 | 0/3 |
| Opposite contrast vs labels | large | +0.00842 | +0.00505 | 4 / 3 | 1/3 | 1/3 |
| New source contrast vs labels | small | -0.00450 | -0.00127 | 2 / 3 | 1/3 | 0/3 |
| New source contrast vs labels | large | -0.00422 | +0.00095 | 2 / 3 | 1/3 | 1/3 |

### Does emphasizing the difference help beyond seeing two goals?

Subtract Labels from Contrast using identical pairs of reward histories.
Passing this extra comparison is required to credit the changed loss.
It has no role in picking the overall recipe.

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Pass |
| --- | ---: | ---: | --- | --- | --- | --- |
| Opposite contrast, small original | +0.00024 | +0.01845 | 3 / 2 | +1 / -18 / +1 | +0 / -7 / -1 | no |
| Opposite contrast, small attention | -0.00197 | -0.01532 | 2 / 2 | +4 / -6 / +3 | +6 / +4 / +0 | no |
| Opposite contrast, small signed | -0.00122 | -0.00201 | 4 / 3 | +1 / +7 / +0 | +1 / +3 / +9 | no |
| Opposite contrast, large original | +0.03024 | -0.00959 | 6 / 2 | +7 / -20 / +4 | -4 / +4 / -5 | no |
| Opposite contrast, large attention | -0.01064 | +0.00261 | 3 / 3 | +6 / -2 / -8 | +5 / -8 / +2 | no |
| Opposite contrast, large signed | +0.00566 | +0.02213 | 4 / 6 | -1 / -12 / +3 | -7 / -1 / +3 | yes |
| New source contrast, small original | +0.00223 | -0.01099 | 3 / 2 | +0 / -13 / +2 | +5 / +7 / +4 | no |
| New source contrast, small attention | +0.00421 | +0.00376 | 2 / 4 | +10 / -4 / +0 | +1 / +2 / +0 | no |
| New source contrast, small signed | -0.01996 | +0.00342 | 1 / 4 | +2 / +3 / +6 | +2 / +7 / -2 | no |
| New source contrast, large original | +0.00523 | +0.01185 | 4 / 4 | +2 / +6 / +1 | -5 / +0 / -4 | yes |
| New source contrast, large attention | -0.01759 | -0.01739 | 2 / 1 | +0 / -4 / -3 | +1 / -10 / -7 | no |
| New source contrast, large signed | -0.00031 | +0.00839 | 3 / 5 | -3 / -5 / -6 | +3 / -4 / +6 | no |

## Which settings qualified?

Of 24 interventions, **2** raised both means against all three controls.
Of those, **1** also won at least four of six pairs at each timing.
**0** also kept a positive combined gain after omitting any one body.
All three requirements apply separately to each reference.

The minimum is the lowest mean gain across both timings and the six
remaining bodies. Losses flag ordinary bodies and goal checks where
the mean fell and at least five fits lost. Count those losses across
the three comparisons, then count increases in ordinary failure types.
Prefer lower counts in that order, then the largest worst timing gain
across the three comparisons, then the case key. Use unrounded values.

### Changes from the same GPU model with original training

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Opposite labels, small original | -0.00879 | -0.00168 | 2 / 3 | +1 / +17 / +0 | -6 / -6 / +2 | -0.00744 | Reaching arm | None |
| Opposite labels, small attention | -0.00390 | +0.01074 | 2 / 4 | -7 / +0 / -2 | -7 / -5 / -5 | +0.00179 | Cart and pole | Telescoping arm, Reaching arm, Tracker, After reversal |
| Opposite labels, small signed | +0.00786 | -0.00810 | 4 / 0 | +2 / +4 / -4 | -1 / +4 / -2 | -0.00259 | Reaching arm | Telescoping arm |
| Opposite labels, large original | -0.01668 | -0.01175 | 2 / 1 | -2 / +13 / -7 | +3 / +2 / +6 | -0.01744 | Quadcopter | Cart and pole, Rover |
| Opposite labels, large attention | +0.01014 | +0.00729 | 4 / 4 | +3 / +6 / +8 | -9 / +3 / -6 | -0.00103 | Rover | None |
| Opposite labels, large signed | -0.00484 | -0.00289 | 3 / 3 | -2 / +17 / -7 | +4 / -2 / +0 | -0.00700 | Telescoping arm | None |
| Opposite contrast, small original | -0.00855 | +0.01677 | 3 / 4 | +2 / -1 / +1 | -6 / -13 / +1 | +0.00226 | Cart and pole | Rover |
| Opposite contrast, small attention | -0.00587 | -0.00458 | 3 / 2 | -3 / -6 / +1 | -1 / -1 / -5 | -0.00737 | Cart and pole | None |
| Opposite contrast, small signed | +0.00663 | -0.01011 | 3 / 2 | +3 / +11 / -4 | +0 / +7 / +7 | -0.00498 | Reaching arm | Telescoping arm, Cart and pole, Ring |
| Opposite contrast, large original | +0.01356 | -0.02134 | 5 / 1 | +5 / -7 / -3 | -1 / +6 / +1 | -0.00512 | Planar drone | None |
| Opposite contrast, large attention | -0.00050 | +0.00990 | 3 / 4 | +9 / +4 / +0 | -4 / -5 / -4 | +0.00086 | Telescoping arm | Planar drone |
| Opposite contrast, large signed | +0.00082 | +0.01924 | 3 / 5 | -3 / +5 / -4 | -3 / -3 / +3 | +0.00049 | Rover | None |
| New source labels, small original | -0.23377 | -0.20649 | 0 / 0 | -36 / +26 / -15 | -33 / -23 / -8 | -0.25995 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source labels, small attention | -0.25724 | -0.19088 | 0 / 0 | -52 / +8 / -19 | -31 / -25 / -15 | -0.26608 | Cart and pole | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source labels, small signed | -0.26453 | -0.20579 | 0 / 0 | -45 / +21 / -17 | -25 / -14 / -12 | -0.27918 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source labels, large original | -0.25383 | -0.24466 | 0 / 0 | -43 / +17 / -17 | -22 / -9 / -7 | -0.29552 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source labels, large attention | -0.24083 | -0.16541 | 0 / 0 | -45 / +10 / -10 | -30 / -19 / -7 | -0.24035 | Quadcopter | Telescoping arm, Reaching arm, Tracker, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source labels, large signed | -0.24663 | -0.17668 | 0 / 0 | -44 / +13 / -6 | -25 / -19 / -13 | -0.25220 | Rover | Telescoping arm, Reaching arm, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source contrast, small original | -0.23154 | -0.21749 | 0 / 0 | -36 / +13 / -13 | -28 / -16 / -4 | -0.26374 | Quadcopter | Telescoping arm, Reaching arm, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source contrast, small attention | -0.25302 | -0.18712 | 0 / 0 | -42 / +4 / -19 | -30 / -23 / -15 | -0.26238 | Quadcopter | Telescoping arm, Reaching arm, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source contrast, small signed | -0.28449 | -0.20237 | 0 / 0 | -43 / +24 / -11 | -23 / -7 / -14 | -0.28727 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source contrast, large original | -0.24860 | -0.23281 | 0 / 0 | -41 / +23 / -16 | -27 / -9 / -11 | -0.28537 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring feedback benefit, After reversal |
| New source contrast, large attention | -0.25842 | -0.18280 | 0 / 0 | -45 / +6 / -13 | -29 / -29 / -14 | -0.26296 | Cart and pole | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring feedback benefit, After reversal, Moving, Moving benefit |
| New source contrast, large signed | -0.24694 | -0.16829 | 0 / 0 | -47 / +8 / -12 | -22 / -23 / -7 | -0.24728 | Cart and pole | Telescoping arm, Reaching arm, Tracker, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |

<details>
<summary>Changes from CPU Fixed 8</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Opposite labels, small original | +0.02949 | +0.03745 | 5 / 5 | +1 / +24 / +7 | -1 / +17 / +3 | +0.01049 | Telescoping arm | Quadcopter |
| Opposite labels, small attention | +0.01431 | +0.09827 | 4 / 6 | -4 / +22 / +5 | +3 / +17 / -2 | +0.00273 | Telescoping arm | Moving benefit |
| Opposite labels, small signed | +0.03242 | +0.10190 | 6 / 6 | +3 / +19 / +4 | +4 / +22 / +0 | +0.01006 | Telescoping arm | Moving benefit |
| Opposite labels, large original | +0.01633 | +0.08050 | 4 / 6 | -2 / +18 / +5 | +6 / +11 / +8 | +0.00667 | Telescoping arm | Moving benefit |
| Opposite labels, large attention | +0.01999 | +0.09196 | 4 / 6 | -1 / +31 / +11 | +0 / +30 / -2 | +0.00338 | Telescoping arm | Cart and pole |
| Opposite labels, large signed | +0.00528 | +0.09545 | 3 / 6 | -1 / +40 / +5 | +5 / +23 / +4 | -0.00861 | Telescoping arm | Cart and pole, Quadcopter |
| Opposite contrast, small original | +0.02973 | +0.05590 | 4 / 6 | +2 / +6 / +8 | -1 / +10 / +2 | +0.01845 | Telescoping arm | None |
| Opposite contrast, small attention | +0.01234 | +0.08295 | 3 / 6 | +0 / +16 / +8 | +9 / +21 / -2 | -0.00611 | Telescoping arm | Moving benefit |
| Opposite contrast, small signed | +0.03120 | +0.09989 | 6 / 6 | +4 / +26 / +4 | +5 / +25 / +9 | +0.01166 | Telescoping arm | Cart and pole, Moving benefit |
| Opposite contrast, large original | +0.04657 | +0.07091 | 6 / 5 | +5 / -2 / +9 | +2 / +15 / +3 | +0.01983 | Telescoping arm | Moving, Moving benefit |
| Opposite contrast, large attention | +0.00935 | +0.09457 | 4 / 6 | +5 / +29 / +3 | +5 / +22 / +0 | -0.00417 | Telescoping arm | Cart and pole, Quadcopter, Moving benefit |
| Opposite contrast, large signed | +0.01094 | +0.11758 | 3 / 6 | -2 / +28 / +8 | -2 / +22 / +7 | +0.00817 | Telescoping arm | Cart and pole, Quadcopter |
| New source labels, small original | -0.19550 | -0.16736 | 0 / 0 | -36 / +33 / -8 | -28 / +0 / -7 | -0.21376 | Planar drone | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source labels, small attention | -0.23902 | -0.10335 | 0 / 0 | -49 / +30 / -12 | -21 / -3 / -12 | -0.20235 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source labels, small signed | -0.23997 | -0.09578 | 0 / 0 | -44 / +36 / -9 | -20 / +4 / -10 | -0.20223 | Rover | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source labels, large original | -0.22082 | -0.15241 | 0 / 0 | -43 / +22 / -5 | -19 / +0 / -5 | -0.22102 | Quadcopter | Telescoping arm, Reaching arm, Tracker, Moving, Moving benefit |
| New source labels, large attention | -0.23098 | -0.08074 | 0 / 0 | -49 / +35 / -7 | -21 / +8 / -3 | -0.18419 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source labels, large signed | -0.23651 | -0.07834 | 0 / 0 | -43 / +36 / +6 | -24 / +6 / -9 | -0.18989 | Rover | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source contrast, small original | -0.19327 | -0.17835 | 0 / 0 | -36 / +20 / -6 | -23 / +7 / -3 | -0.21779 | Planar drone | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source contrast, small attention | -0.23481 | -0.09959 | 0 / 0 | -39 / +26 / -12 | -20 / -1 / -12 | -0.19980 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source contrast, small signed | -0.25993 | -0.09237 | 0 / 0 | -42 / +39 / -3 | -18 / +11 / -12 | -0.20746 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source contrast, large original | -0.21559 | -0.14057 | 0 / 0 | -41 / +28 / -4 | -24 / +0 / -9 | -0.21087 | Quadcopter | Telescoping arm, Reaching arm, Tracker, Moving, Moving benefit |
| New source contrast, large attention | -0.24857 | -0.09813 | 0 / 0 | -49 / +31 / -10 | -20 / -2 / -10 | -0.20540 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |
| New source contrast, large signed | -0.23682 | -0.06995 | 0 / 0 | -46 / +31 / +0 | -21 / +2 / -3 | -0.18105 | Planar drone | Telescoping arm, Reaching arm, Cart and pole, Tracker, Moving, Moving benefit |

</details>

<details>
<summary>Changes from CPU Adaptive 8/16</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Opposite labels, small original | +0.02171 | +0.02047 | 5 / 5 | -5 / +22 / +4 | -2 / +20 / -1 | +0.00335 | Telescoping arm | Cart and pole |
| Opposite labels, small attention | +0.00653 | +0.08128 | 4 / 6 | -10 / +20 / +2 | +2 / +20 / -6 | -0.00441 | Telescoping arm | None |
| Opposite labels, small signed | +0.02464 | +0.08492 | 6 / 6 | -3 / +17 / +1 | +3 / +25 / -4 | +0.00292 | Telescoping arm | Cart and pole |
| Opposite labels, large original | +0.00855 | +0.06352 | 4 / 5 | -8 / +16 / +2 | +5 / +14 / +4 | -0.00046 | Telescoping arm | Cart and pole |
| Opposite labels, large attention | +0.01221 | +0.07498 | 4 / 6 | -7 / +29 / +8 | -1 / +33 / -6 | -0.00376 | Telescoping arm | None |
| Opposite labels, large signed | -0.00250 | +0.07846 | 3 / 6 | -7 / +38 / +2 | +4 / +26 / +0 | -0.01574 | Telescoping arm | Reaching arm, Cart and pole, Quadcopter |
| Opposite contrast, small original | +0.02195 | +0.03892 | 4 / 6 | -4 / +4 / +5 | -2 / +13 / -2 | +0.01132 | Telescoping arm | None |
| Opposite contrast, small attention | +0.00456 | +0.06597 | 5 / 5 | -6 / +14 / +5 | +8 / +24 / -6 | -0.01325 | Telescoping arm | Reaching arm, Planar drone |
| Opposite contrast, small signed | +0.02342 | +0.08291 | 6 / 6 | -2 / +24 / +1 | +4 / +28 / +5 | +0.00452 | Telescoping arm | None |
| Opposite contrast, large original | +0.03879 | +0.05392 | 6 / 5 | -1 / -4 / +6 | +1 / +18 / -1 | +0.01270 | Telescoping arm | None |
| Opposite contrast, large attention | +0.00158 | +0.07758 | 2 / 6 | -1 / +27 / +0 | +4 / +25 / -4 | -0.01131 | Telescoping arm | Cart and pole |
| Opposite contrast, large signed | +0.00317 | +0.10060 | 2 / 6 | -8 / +26 / +5 | -3 / +25 / +3 | +0.00103 | Telescoping arm | Cart and pole |
| New source labels, small original | -0.20328 | -0.18434 | 0 / 0 | -42 / +31 / -11 | -29 / +3 / -11 | -0.22920 | Planar drone | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source labels, small attention | -0.24680 | -0.12033 | 0 / 0 | -55 / +28 / -15 | -22 / +0 / -16 | -0.21775 | Planar drone | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving benefit |
| New source labels, small signed | -0.24775 | -0.11277 | 0 / 0 | -50 / +34 / -12 | -21 / +7 / -14 | -0.21471 | Rover | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source labels, large original | -0.22860 | -0.16940 | 0 / 0 | -49 / +20 / -8 | -20 / +3 / -9 | -0.23630 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source labels, large attention | -0.23876 | -0.09772 | 0 / 0 | -55 / +33 / -10 | -22 / +11 / -7 | -0.19947 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source labels, large signed | -0.24428 | -0.09533 | 0 / 0 | -49 / +34 / +3 | -25 / +9 / -13 | -0.20236 | Rover | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source contrast, small original | -0.20104 | -0.19534 | 0 / 0 | -42 / +18 / -9 | -24 / +10 / -7 | -0.23324 | Planar drone | Telescoping arm, Reaching arm, Tracker, After reversal, Moving, Moving benefit |
| New source contrast, small attention | -0.24259 | -0.11657 | 0 / 0 | -45 / +24 / -15 | -21 / +2 / -16 | -0.21507 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source contrast, small signed | -0.26771 | -0.10935 | 0 / 0 | -48 / +37 / -6 | -19 / +14 / -16 | -0.22273 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |
| New source contrast, large original | -0.22337 | -0.15755 | 0 / 0 | -47 / +26 / -7 | -25 / +3 / -13 | -0.22615 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving |
| New source contrast, large attention | -0.25634 | -0.11512 | 0 / 0 | -55 / +29 / -13 | -21 / +1 / -14 | -0.22068 | Quadcopter | Telescoping arm, Reaching arm, Cart and pole, Tracker, Rover, After reversal, Moving, Moving benefit |
| New source contrast, large signed | -0.24459 | -0.08693 | 0 / 0 | -52 / +29 / -3 | -22 / +5 / -7 | -0.19650 | Planar drone | Telescoping arm, Reaching arm, Cart and pole, Tracker, After reversal, Moving, Moving benefit |

</details>

## How did the individual models perform?

Each row covers 24 starts per body and timing. A visit can have
several failures. GPU seconds give the median over six fits for
8,192 updates and copying results to the CPU, excluding setup,
data generation and evaluation. The GPU controls reuse the
earlier GPU fits and their recorded times.

| Model | Ordinary | 40 ms | Failures | Delayed failures | GPU seconds |
| --- | ---: | ---: | --- | --- | ---: |
| Fixed 8 | +0.05141 | -0.09107 | 294 / 235 / 240 | 291 / 261 / 251 | — |
| Adaptive 8/16 | +0.05919 | -0.07408 | 300 / 237 / 243 | 292 / 258 / 255 | — |
| Original training, small original | +0.08968 | -0.05193 | 294 / 242 / 247 | 296 / 284 / 252 | 4.335 |
| Original training, small attention | +0.06962 | -0.00353 | 297 / 257 / 247 | 301 / 283 / 254 | 8.092 |
| Original training, small signed | +0.07597 | +0.01893 | 295 / 250 / 248 | 296 / 279 / 253 | 8.076 |
| Original training, large original | +0.08442 | +0.00118 | 294 / 240 / 252 | 294 / 270 / 253 | 6.515 |
| Original training, large attention | +0.06126 | -0.00640 | 290 / 260 / 243 | 300 / 288 / 255 | 10.283 |
| Original training, large signed | +0.06153 | +0.00728 | 295 / 258 / 252 | 292 / 286 / 255 | 10.265 |
| Opposite labels, small original | +0.08090 | -0.05361 | 295 / 259 / 247 | 290 / 278 / 254 | 4.970 |
| Opposite labels, small attention | +0.06572 | +0.00720 | 290 / 257 / 245 | 294 / 278 / 249 | 8.839 |
| Opposite labels, small signed | +0.08383 | +0.01083 | 297 / 254 / 244 | 295 / 283 / 251 | 8.809 |
| Opposite labels, large original | +0.06774 | -0.01057 | 292 / 253 / 245 | 297 / 272 / 259 | 7.169 |
| Opposite labels, large attention | +0.07140 | +0.00090 | 293 / 266 / 251 | 291 / 291 / 249 | 11.084 |
| Opposite labels, large signed | +0.05669 | +0.00438 | 293 / 275 / 245 | 296 / 284 / 255 | 11.256 |
| Opposite contrast, small original | +0.08114 | -0.03516 | 296 / 241 / 248 | 290 / 271 / 253 | 5.202 |
| Opposite contrast, small attention | +0.06375 | -0.00811 | 294 / 251 / 248 | 300 / 282 / 249 | 9.071 |
| Opposite contrast, small signed | +0.08260 | +0.00882 | 298 / 261 / 244 | 296 / 286 / 260 | 8.985 |
| Opposite contrast, large original | +0.09798 | -0.02016 | 299 / 233 / 249 | 293 / 276 / 254 | 7.421 |
| Opposite contrast, large attention | +0.06076 | +0.00350 | 299 / 264 / 243 | 296 / 283 / 251 | 11.354 |
| Opposite contrast, large signed | +0.06235 | +0.02652 | 292 / 263 / 248 | 289 / 283 / 258 | 11.342 |
| New source labels, small original | -0.14409 | -0.25843 | 258 / 268 / 232 | 263 / 261 / 244 | 4.926 |
| New source labels, small attention | -0.18762 | -0.19441 | 245 / 265 / 228 | 270 / 258 / 239 | 8.808 |
| New source labels, small signed | -0.18856 | -0.18685 | 250 / 271 / 231 | 271 / 265 / 241 | 8.706 |
| New source labels, large original | -0.16941 | -0.24348 | 251 / 257 / 235 | 272 / 261 / 246 | 7.056 |
| New source labels, large attention | -0.17957 | -0.17180 | 245 / 270 / 233 | 270 / 269 / 248 | 10.948 |
| New source labels, large signed | -0.18510 | -0.16941 | 251 / 271 / 246 | 267 / 267 / 242 | 11.029 |
| New source contrast, small original | -0.14186 | -0.26942 | 258 / 255 / 234 | 268 / 268 / 248 | 5.131 |
| New source contrast, small attention | -0.18340 | -0.19065 | 255 / 261 / 228 | 271 / 260 / 239 | 8.957 |
| New source contrast, small signed | -0.20852 | -0.18343 | 252 / 274 / 237 | 273 / 272 / 239 | 8.936 |
| New source contrast, large original | -0.16418 | -0.23163 | 253 / 263 / 236 | 267 / 261 / 242 | 7.339 |
| New source contrast, large attention | -0.19716 | -0.18920 | 245 / 266 / 230 | 271 / 259 / 241 | 11.113 |
| New source contrast, large signed | -0.18541 | -0.16101 | 248 / 266 / 240 | 270 / 263 / 248 | 11.183 |

<details>
<summary>All six fits</summary>

| Ordinary / 40 ms | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.13010 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Original training, small original | +0.14769 / -0.03837 | +0.04043 / -0.09573 | +0.05163 / -0.06081 | +0.11811 / -0.02372 | +0.05333 / -0.07392 | +0.12692 / -0.01905 |
| Original training, small attention | +0.10916 / +0.05608 | +0.04243 / -0.06335 | +0.02376 / -0.03583 | +0.09095 / +0.01034 | +0.04012 / -0.00749 | +0.11129 / +0.01905 |
| Original training, small signed | +0.12465 / +0.03650 | +0.03547 / -0.00805 | +0.01286 / +0.00811 | +0.10568 / +0.04178 | +0.08012 / -0.01709 | +0.09704 / +0.05237 |
| Original training, large original | +0.10211 / +0.03580 | +0.09588 / -0.02720 | +0.06312 / -0.02640 | +0.10495 / +0.03012 | +0.04479 / -0.05741 | +0.09566 / +0.05217 |
| Original training, large attention | +0.05473 / +0.04178 | +0.08313 / -0.02453 | +0.04260 / -0.04215 | +0.11538 / +0.03376 | +0.01288 / -0.04947 | +0.05884 / +0.00222 |
| Original training, large signed | +0.11575 / +0.05286 | +0.06910 / +0.02264 | +0.00394 / -0.03875 | +0.11160 / +0.04071 | -0.00095 / -0.05936 | +0.06977 / +0.02556 |
| Opposite labels, small original | +0.12769 / -0.08390 | -0.00052 / -0.07621 | +0.07310 / -0.07531 | +0.10696 / +0.00050 | +0.06390 / -0.06489 | +0.11425 / -0.02187 |
| Opposite labels, small attention | +0.09300 / +0.06129 | +0.04667 / +0.00655 | +0.01375 / -0.06213 | +0.10052 / +0.03077 | +0.02910 / -0.01518 | +0.11128 / +0.02191 |
| Opposite labels, small signed | +0.10862 / +0.02333 | +0.06987 / -0.00977 | +0.04171 / +0.00759 | +0.12315 / +0.02618 | +0.04959 / -0.03047 | +0.11003 / +0.04816 |
| Opposite labels, large original | +0.11035 / -0.00446 | +0.05820 / +0.01748 | +0.03291 / -0.05204 | +0.10836 / +0.02939 | +0.01473 / -0.06991 | +0.08186 / +0.01614 |
| Opposite labels, large attention | +0.07898 / +0.01656 | +0.02236 / -0.06357 | +0.05716 / -0.00138 | +0.09517 / +0.05036 | +0.06840 / -0.01206 | +0.10632 / +0.01546 |
| Opposite labels, large signed | +0.07177 / +0.04559 | +0.02984 / -0.03133 | +0.03456 / -0.02588 | +0.09103 / +0.01600 | +0.02664 / -0.03460 | +0.08630 / +0.05651 |
| Opposite contrast, small original | +0.09871 / +0.04429 | +0.04082 / -0.07928 | +0.06434 / -0.08676 | +0.12679 / -0.01288 | +0.02939 / -0.04819 | +0.12678 / -0.02815 |
| Opposite contrast, small attention | +0.08974 / +0.03199 | +0.00766 / -0.08559 | +0.00508 / -0.04558 | +0.09860 / +0.02543 | +0.04622 / -0.01664 | +0.13517 / +0.04171 |
| Opposite contrast, small signed | +0.11212 / -0.00166 | +0.07464 / -0.00468 | +0.03624 / +0.02354 | +0.10041 / +0.03476 | +0.05432 / -0.03363 | +0.11788 / +0.03462 |
| Opposite contrast, large original | +0.14335 / +0.02444 | +0.09577 / -0.00234 | +0.06644 / -0.09375 | +0.12451 / +0.02674 | +0.06106 / -0.06766 | +0.09673 / -0.00838 |
| Opposite contrast, large attention | +0.08018 / +0.02633 | +0.04654 / -0.00932 | +0.03498 / +0.01383 | +0.09657 / +0.00090 | +0.03220 / -0.01892 | +0.07410 / +0.00819 |
| Opposite contrast, large signed | +0.08350 / +0.06222 | +0.03250 / -0.02369 | +0.09147 / -0.00074 | +0.11219 / +0.05460 | -0.01780 / -0.00317 | +0.07224 / +0.06988 |
| New source labels, small original | -0.10373 / -0.22919 | -0.18550 / -0.25064 | -0.18530 / -0.29337 | -0.13757 / -0.23193 | -0.15182 / -0.28748 | -0.10061 / -0.25795 |
| New source labels, small attention | -0.15506 / -0.13471 | -0.18285 / -0.21322 | -0.25445 / -0.23644 | -0.17100 / -0.17757 | -0.23245 / -0.25269 | -0.12989 / -0.15185 |
| New source labels, small signed | -0.16116 / -0.12935 | -0.20159 / -0.18553 | -0.25650 / -0.23935 | -0.17449 / -0.16617 | -0.20728 / -0.27144 | -0.13036 / -0.12926 |
| New source labels, large original | -0.17814 / -0.24078 | -0.12608 / -0.21872 | -0.17873 / -0.25173 | -0.16337 / -0.24605 | -0.21201 / -0.28938 | -0.15813 / -0.21421 |
| New source labels, large attention | -0.15517 / -0.13793 | -0.17333 / -0.15018 | -0.22672 / -0.20795 | -0.14206 / -0.16780 | -0.25653 / -0.25489 | -0.12360 / -0.11208 |
| New source labels, large signed | -0.15637 / -0.14831 | -0.17086 / -0.15534 | -0.23415 / -0.19844 | -0.12041 / -0.17434 | -0.23207 / -0.23488 | -0.19673 / -0.10514 |
| New source contrast, small original | -0.10823 / -0.27356 | -0.14304 / -0.25501 | -0.21283 / -0.30687 | -0.13276 / -0.26761 | -0.16096 / -0.28270 | -0.09333 / -0.23076 |
| New source contrast, small attention | -0.10637 / -0.15241 | -0.16872 / -0.19155 | -0.27280 / -0.25836 | -0.17824 / -0.17243 | -0.24102 / -0.22462 | -0.13325 / -0.14454 |
| New source contrast, small signed | -0.15713 / -0.14722 | -0.20370 / -0.18351 | -0.26877 / -0.22780 | -0.17677 / -0.16459 | -0.24367 / -0.23546 | -0.20108 / -0.14201 |
| New source contrast, large original | -0.14963 / -0.23706 | -0.14268 / -0.22971 | -0.20912 / -0.26673 | -0.14560 / -0.17435 | -0.19668 / -0.26884 | -0.14139 / -0.21309 |
| New source contrast, large attention | -0.13640 / -0.14421 | -0.18866 / -0.17894 | -0.21209 / -0.19912 | -0.18609 / -0.16941 | -0.31257 / -0.30412 | -0.14714 / -0.13939 |
| New source contrast, large signed | -0.14010 / -0.13906 | -0.19128 / -0.17658 | -0.24097 / -0.18673 | -0.16201 / -0.15032 | -0.19886 / -0.21284 | -0.17922 / -0.10056 |

</details>

<details>
<summary>Goal and feedback checks in the last ten seconds</summary>

Benefit subtracts the score under center feedback on that same task.

| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39925 | +0.37103 | +0.11465 |
| Original training, small original | +0.88188 | +0.57069 | +0.97970 | +0.42484 | +0.39537 | +0.13301 |
| Original training, small attention | +0.90857 | +0.58911 | +1.03456 | +0.47736 | +0.41454 | +0.14478 |
| Original training, small signed | +0.90087 | +0.59789 | +1.03479 | +0.44723 | +0.43126 | +0.14981 |
| Original training, large original | +0.88023 | +0.54819 | +0.95315 | +0.41177 | +0.38061 | +0.10166 |
| Original training, large attention | +0.89670 | +0.55723 | +0.98348 | +0.44054 | +0.39326 | +0.11440 |
| Original training, large signed | +0.88971 | +0.56372 | +0.98222 | +0.44701 | +0.38290 | +0.11164 |
| Opposite labels, small original | +0.88613 | +0.56695 | +0.97669 | +0.45121 | +0.40093 | +0.13724 |
| Opposite labels, small attention | +0.90941 | +0.57882 | +1.02632 | +0.43594 | +0.37904 | +0.10769 |
| Opposite labels, small signed | +0.90650 | +0.58963 | +1.03645 | +0.47817 | +0.40314 | +0.12260 |
| Opposite labels, large original | +0.87613 | +0.55354 | +0.94903 | +0.42847 | +0.41257 | +0.13961 |
| Opposite labels, large attention | +0.88849 | +0.56558 | +0.98283 | +0.43848 | +0.41813 | +0.13511 |
| Opposite labels, large signed | +0.90365 | +0.56442 | +1.00224 | +0.46631 | +0.41013 | +0.13235 |
| Opposite contrast, small original | +0.88143 | +0.57258 | +0.98014 | +0.44840 | +0.40375 | +0.14559 |
| Opposite contrast, small attention | +0.90054 | +0.59966 | +1.03307 | +0.47592 | +0.41248 | +0.13587 |
| Opposite contrast, small signed | +0.90601 | +0.56793 | +1.01296 | +0.46415 | +0.40460 | +0.12656 |
| Opposite contrast, large original | +0.88549 | +0.57628 | +0.98196 | +0.42642 | +0.36108 | +0.08266 |
| Opposite contrast, large attention | +0.90452 | +0.56296 | +0.99663 | +0.45045 | +0.41012 | +0.14009 |
| Opposite contrast, large signed | +0.89396 | +0.57004 | +0.99883 | +0.45827 | +0.43383 | +0.15171 |
| New source labels, small original | +0.85453 | +0.51860 | +0.88208 | +0.31162 | +0.28177 | +0.01229 |
| New source labels, small attention | +0.87858 | +0.51141 | +0.90955 | +0.30581 | +0.32117 | +0.04163 |
| New source labels, small signed | +0.88848 | +0.51116 | +0.92391 | +0.29374 | +0.28513 | +0.00879 |
| New source labels, large original | +0.86287 | +0.50414 | +0.88208 | +0.27685 | +0.25011 | -0.02212 |
| New source labels, large attention | +0.88357 | +0.52526 | +0.93012 | +0.23229 | +0.26284 | -0.01780 |
| New source labels, large signed | +0.88371 | +0.49208 | +0.89861 | +0.28403 | +0.23585 | -0.03402 |
| New source contrast, small original | +0.86402 | +0.52461 | +0.90239 | +0.29369 | +0.26422 | +0.00029 |
| New source contrast, small attention | +0.87870 | +0.50318 | +0.90973 | +0.29860 | +0.27007 | -0.00779 |
| New source contrast, small signed | +0.87354 | +0.53517 | +0.93248 | +0.29099 | +0.26130 | -0.00316 |
| New source contrast, large original | +0.85361 | +0.49954 | +0.86647 | +0.29790 | +0.32115 | +0.04312 |
| New source contrast, large attention | +0.88785 | +0.49069 | +0.90135 | +0.28877 | +0.27528 | -0.00097 |
| New source contrast, large signed | +0.87499 | +0.48733 | +0.87902 | +0.22930 | +0.21161 | -0.06013 |

</details>

<details>
<summary>Ordinary reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Original training, small original | +0.59378 | +0.21518 | -0.82859 | -0.02380 | +0.68491 | -0.53765 | +0.52396 |
| Original training, small attention | +0.64626 | +0.20175 | -0.83762 | -0.10087 | +0.67730 | -0.52594 | +0.42646 |
| Original training, small signed | +0.65499 | +0.19456 | -0.83448 | -0.07321 | +0.65362 | -0.53806 | +0.47437 |
| Original training, large original | +0.62357 | +0.23409 | -0.83308 | -0.02907 | +0.66512 | -0.55173 | +0.48203 |
| Original training, large attention | +0.61567 | +0.19787 | -0.82723 | -0.10892 | +0.65931 | -0.52690 | +0.41901 |
| Original training, large signed | +0.60831 | +0.20250 | -0.83270 | -0.11602 | +0.65740 | -0.54871 | +0.45995 |
| Opposite labels, small original | +0.60611 | +0.23745 | -0.82425 | -0.10803 | +0.68995 | -0.53457 | +0.49961 |
| Opposite labels, small attention | +0.60758 | +0.18293 | -0.83583 | -0.09704 | +0.66437 | -0.54238 | +0.48040 |
| Opposite labels, small signed | +0.64814 | +0.22573 | -0.83287 | -0.09173 | +0.67114 | -0.52768 | +0.49408 |
| Opposite labels, large original | +0.59428 | +0.21849 | -0.82479 | -0.08181 | +0.65617 | -0.52901 | +0.44081 |
| Opposite labels, large attention | +0.63680 | +0.20668 | -0.82919 | -0.14214 | +0.66183 | -0.53934 | +0.50516 |
| Opposite labels, large signed | +0.65452 | +0.14836 | -0.83546 | -0.16542 | +0.65679 | -0.54578 | +0.48382 |
| Opposite contrast, small original | +0.58700 | +0.21375 | -0.83041 | -0.04771 | +0.68226 | -0.52782 | +0.49089 |
| Opposite contrast, small attention | +0.61371 | +0.16202 | -0.83983 | -0.07917 | +0.65856 | -0.54231 | +0.47326 |
| Opposite contrast, small signed | +0.63480 | +0.23862 | -0.83009 | -0.11673 | +0.67475 | -0.53332 | +0.51020 |
| Opposite contrast, large original | +0.64189 | +0.23761 | -0.83145 | -0.00519 | +0.66864 | -0.53680 | +0.51114 |
| Opposite contrast, large attention | +0.64253 | +0.17557 | -0.83778 | -0.12048 | +0.67051 | -0.53665 | +0.43163 |
| Opposite contrast, large signed | +0.60277 | +0.15794 | -0.82890 | -0.12323 | +0.66272 | -0.54839 | +0.51356 |
| New source labels, small original | -0.25822 | +0.06029 | -0.81765 | -0.14474 | +0.20767 | -0.52297 | +0.46700 |
| New source labels, small attention | -0.18073 | -0.02140 | -0.80332 | -0.13202 | -0.06358 | -0.50157 | +0.38931 |
| New source labels, small signed | -0.15037 | -0.04187 | -0.81726 | -0.16481 | -0.13862 | -0.49179 | +0.48480 |
| New source labels, large original | -0.28477 | +0.01418 | -0.81111 | -0.11788 | +0.06514 | -0.50644 | +0.45500 |
| New source labels, large attention | -0.09389 | -0.03868 | -0.80942 | -0.16042 | -0.07555 | -0.50905 | +0.43003 |
| New source labels, large signed | -0.09103 | -0.07231 | -0.81004 | -0.16176 | -0.12359 | -0.52673 | +0.48978 |
| New source contrast, small original | -0.23611 | +0.04859 | -0.82379 | -0.10963 | +0.16258 | -0.51566 | +0.48102 |
| New source contrast, small attention | -0.17442 | -0.01479 | -0.82332 | -0.13579 | -0.06784 | -0.48458 | +0.41692 |
| New source contrast, small signed | -0.16476 | -0.05565 | -0.81256 | -0.18072 | -0.16132 | -0.50575 | +0.42111 |
| New source contrast, large original | -0.25719 | +0.06617 | -0.81267 | -0.13690 | +0.03567 | -0.49953 | +0.45516 |
| New source contrast, large attention | -0.08677 | -0.08090 | -0.81551 | -0.14925 | -0.06776 | -0.50496 | +0.32505 |
| New source contrast, large signed | -0.10380 | -0.03293 | -0.81350 | -0.14495 | -0.10433 | -0.51898 | +0.42065 |

</details>

<details>
<summary>40 ms reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12612 | +0.49330 | -0.53267 | +0.39439 |
| Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Original training, small original | +0.07050 | +0.13374 | -0.82812 | -0.20380 | +0.60421 | -0.53806 | +0.39800 |
| Original training, small attention | +0.39557 | +0.14359 | -0.82723 | -0.20386 | +0.63297 | -0.54363 | +0.37786 |
| Original training, small signed | +0.44913 | +0.18128 | -0.82756 | -0.18503 | +0.63712 | -0.53653 | +0.41413 |
| Original training, large original | +0.29044 | +0.18961 | -0.82850 | -0.15178 | +0.59829 | -0.52430 | +0.43452 |
| Original training, large attention | +0.41396 | +0.14411 | -0.82787 | -0.21918 | +0.62486 | -0.54425 | +0.36357 |
| Original training, large signed | +0.47777 | +0.19168 | -0.82930 | -0.22297 | +0.61245 | -0.54537 | +0.36667 |
| Opposite labels, small original | +0.04418 | +0.12753 | -0.82458 | -0.19008 | +0.59738 | -0.53954 | +0.40982 |
| Opposite labels, small attention | +0.45530 | +0.18109 | -0.82725 | -0.18127 | +0.62526 | -0.54249 | +0.33978 |
| Opposite labels, small signed | +0.47898 | +0.17951 | -0.82322 | -0.20222 | +0.63411 | -0.53803 | +0.34671 |
| Opposite labels, large original | +0.31099 | +0.18180 | -0.83123 | -0.16693 | +0.60393 | -0.53672 | +0.36419 |
| Opposite labels, large attention | +0.41395 | +0.16654 | -0.82674 | -0.23874 | +0.61212 | -0.53271 | +0.41183 |
| Opposite labels, large signed | +0.46144 | +0.16934 | -0.82924 | -0.22307 | +0.63998 | -0.54359 | +0.35582 |
| Opposite contrast, small original | +0.09856 | +0.11536 | -0.82641 | -0.14946 | +0.61234 | -0.52844 | +0.43191 |
| Opposite contrast, small attention | +0.43422 | +0.14208 | -0.83042 | -0.21025 | +0.62061 | -0.52890 | +0.31585 |
| Opposite contrast, small signed | +0.45049 | +0.17259 | -0.83016 | -0.21877 | +0.63707 | -0.55247 | +0.40303 |
| Opposite contrast, large original | +0.25001 | +0.16164 | -0.82321 | -0.18471 | +0.59854 | -0.53799 | +0.39461 |
| Opposite contrast, large attention | +0.44260 | +0.14733 | -0.83419 | -0.20491 | +0.63262 | -0.53529 | +0.37635 |
| Opposite contrast, large signed | +0.50644 | +0.16669 | -0.82195 | -0.20719 | +0.62834 | -0.53430 | +0.44758 |
| New source labels, small original | -0.50046 | -0.04510 | -0.80805 | -0.12596 | -0.12424 | -0.51515 | +0.30997 |
| New source labels, small attention | -0.21917 | -0.09182 | -0.81641 | -0.11650 | +0.03319 | -0.52559 | +0.37542 |
| New source labels, small signed | -0.16746 | -0.09004 | -0.81613 | -0.14462 | +0.02838 | -0.52482 | +0.40673 |
| New source labels, large original | -0.40505 | -0.08355 | -0.81442 | -0.12937 | -0.10238 | -0.51273 | +0.34314 |
| New source labels, large attention | -0.11136 | -0.05382 | -0.81747 | -0.16298 | +0.08055 | -0.52150 | +0.38395 |
| New source labels, large signed | -0.10367 | -0.06209 | -0.81356 | -0.14844 | +0.06467 | -0.52276 | +0.40000 |
| New source contrast, small original | -0.56799 | -0.04344 | -0.81485 | -0.14022 | -0.10019 | -0.53832 | +0.31907 |
| New source contrast, small attention | -0.20960 | -0.09739 | -0.81165 | -0.11727 | +0.04633 | -0.51742 | +0.37244 |
| New source contrast, small signed | -0.20313 | -0.02426 | -0.81896 | -0.16218 | +0.05184 | -0.52967 | +0.40233 |
| New source contrast, large original | -0.35180 | -0.07829 | -0.81150 | -0.12630 | -0.05301 | -0.52192 | +0.32139 |
| New source contrast, large attention | -0.14935 | -0.06819 | -0.81980 | -0.11189 | +0.04919 | -0.51590 | +0.29154 |
| New source contrast, large signed | -0.05722 | -0.06678 | -0.81195 | -0.13332 | +0.09173 | -0.52358 | +0.37403 |

</details>

<details>
<summary>Training cost and loss, which changes definition with the objective</summary>

| Setting | Weights | Peak MiB | Setup s | Training s | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original training, small original | 4,058 | 165.4 | 0.197 | 4.335 | 0.150732 |
| Original training, small attention | 4,073 | 167.8 | 0.237 | 8.092 | 0.135632 |
| Original training, small signed | 4,073 | 167.8 | 0.266 | 8.076 | 0.132380 |
| Original training, large original | 277,818 | 226.6 | 0.273 | 6.515 | 0.143767 |
| Original training, large attention | 276,602 | 232.5 | 0.304 | 10.283 | 0.130639 |
| Original training, large signed | 276,602 | 232.5 | 0.255 | 10.265 | 0.127245 |
| Opposite labels, small original | 4,058 | 177.4 | 0.544 | 4.970 | 0.150739 |
| Opposite labels, small attention | 4,073 | 179.8 | 0.433 | 8.839 | 0.135583 |
| Opposite labels, small signed | 4,073 | 179.8 | 0.413 | 8.809 | 0.132346 |
| Opposite labels, large original | 277,818 | 239.8 | 0.326 | 7.169 | 0.143518 |
| Opposite labels, large attention | 276,602 | 243.7 | 0.416 | 11.084 | 0.130623 |
| Opposite labels, large signed | 276,602 | 243.7 | 0.381 | 11.256 | 0.127188 |
| Opposite contrast, small original | 4,058 | 177.4 | 0.315 | 5.202 | 0.150630 |
| Opposite contrast, small attention | 4,073 | 179.8 | 0.429 | 9.071 | 0.135438 |
| Opposite contrast, small signed | 4,073 | 179.8 | 0.398 | 8.985 | 0.132201 |
| Opposite contrast, large original | 277,818 | 239.8 | 0.343 | 7.421 | 0.143559 |
| Opposite contrast, large attention | 276,602 | 243.7 | 0.383 | 11.354 | 0.130470 |
| Opposite contrast, large signed | 276,602 | 243.7 | 0.383 | 11.342 | 0.126928 |
| New source labels, small original | 4,058 | 177.4 | 0.555 | 4.926 | 0.163747 |
| New source labels, small attention | 4,073 | 179.8 | 0.358 | 8.808 | 0.148339 |
| New source labels, small signed | 4,073 | 179.8 | 0.357 | 8.706 | 0.145005 |
| New source labels, large original | 277,818 | 239.8 | 0.281 | 7.056 | 0.156467 |
| New source labels, large attention | 276,602 | 243.7 | 0.373 | 10.948 | 0.143258 |
| New source labels, large signed | 276,602 | 243.7 | 0.385 | 11.029 | 0.139649 |
| New source contrast, small original | 4,058 | 177.4 | 0.331 | 5.131 | 0.163578 |
| New source contrast, small attention | 4,073 | 179.8 | 0.393 | 8.957 | 0.148155 |
| New source contrast, small signed | 4,073 | 179.8 | 0.389 | 8.936 | 0.144835 |
| New source contrast, large original | 277,818 | 237.8 | 0.311 | 7.339 | 0.156237 |
| New source contrast, large attention | 276,602 | 243.7 | 0.365 | 11.113 | 0.143077 |
| New source contrast, large signed | 276,602 | 243.7 | 0.422 | 11.183 | 0.139443 |

</details>

[Data and fingerprints](./data/twins.json) · [Training](../../lab/continual/attention/learning.py) ·
[Analysis](../../lab/continual/attention/learning_choice.py) · [Reproduction](reproduce.md)

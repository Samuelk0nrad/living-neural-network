# Do smaller steps help wide networks?

**Nominate Full ratio, largest signed for independent testing.**
The [registered test](learning-protocol.md) keeps the deployed controller
unchanged. Each training run uses the same physical history, actions,
batch order and number of updates as the matching [baseline](scale.md).
All GPU models use Adaptive 8/16. Failure counts are planar crashes,
cart falls and quad crashes. Fits show ordinary / 40 ms wins out of six.

The selected recipe changed ordinary reward by +0.05609 and
delayed reward by +0.05845 relative to the same GPU model
trained as before. These six development fits helped choose it.

The multipliers scale each Adam step after moment normalization.
Only the shared hidden matrix, movement readout and retrieval output
change. The ratio is the small layer's input count divided by this
layer's input count. See the [first-step measurements](width-evidence.md).

## Did the change work across movement models?

Each row averages the three movement models before counting positive
changes among six matched training seeds. Both counts model types whose
two mean scores improved. Pass also requires at least four of six wins
at both timings and a positive gain after omitting any one body.
These rows reuse training seeds and starts.

| Change | Size | Ordinary | 40 ms | Fits | Both | Pass |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Square root of ratio vs base | medium | +0.00262 | +0.00727 | 3 / 3 | 2/3 | 0/3 |
| Square root of ratio vs base | large | -0.01072 | -0.01128 | 2 / 1 | 0/3 | 0/3 |
| Square root of ratio vs base | largest | +0.02687 | +0.04309 | 5 / 6 | 3/3 | 2/3 |
| Full ratio vs base | medium | +0.00685 | +0.01468 | 3 / 4 | 3/3 | 1/3 |
| Full ratio vs base | large | +0.00030 | +0.00335 | 3 / 3 | 1/3 | 0/3 |
| Full ratio vs base | largest | +0.04063 | +0.05388 | 6 / 5 | 3/3 | 2/3 |

## Which settings qualified?

Of 18 interventions, **11** raised both means against all three controls.
Of those, **4** also won at least four of six pairs at each timing.
**1** also kept a positive combined gain after omitting any one body.
All three requirements apply separately to each reference.

The minimum is the lowest mean gain across both timings and the six
remaining bodies. Losses flag ordinary bodies and goal checks where
the mean fell and at least five fits lost. Count those losses across
the three comparisons, then count increases in ordinary failure types.
Prefer lower counts in that order, then the largest worst timing gain
across the three comparisons, then the case key. Use unrounded values.

| Qualified setting in order | Losses | Increased failure types | Worst timing gain |
| --- | ---: | ---: | ---: |
| Full ratio, largest signed | 1 | 6 | +0.03018 |

### Changes from the same GPU model with original training

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Square root of ratio, medium original | +0.00046 | +0.01740 | 1 / 5 | +0 / -8 / -2 | +4 / +4 / -6 | +0.00297 | Telescoping arm | Ring, Ring feedback benefit |
| Square root of ratio, medium attention | +0.01384 | +0.01119 | 2 / 3 | +5 / -13 / +3 | +4 / -7 / +2 | -0.00269 | Telescoping arm | Ring, Ring feedback benefit |
| Square root of ratio, medium signed | -0.00643 | -0.00678 | 2 / 2 | +8 / -10 / +2 | +3 / -15 / +5 | -0.01663 | Cart and pole | Moving, Moving benefit |
| Square root of ratio, large original | -0.03611 | -0.03119 | 2 / 1 | -4 / +22 / -3 | -5 / +6 / +1 | -0.03939 | Planar drone | Cart and pole |
| Square root of ratio, large attention | -0.00953 | -0.00088 | 2 / 3 | +7 / +6 / +7 | -3 / -2 / -2 | -0.00822 | Telescoping arm | Cart and pole, Quadcopter |
| Square root of ratio, large signed | +0.01348 | -0.00179 | 4 / 2 | -2 / +4 / -5 | -2 / -1 / -6 | +0.00356 | Telescoping arm | None |
| Square root of ratio, largest original | +0.01848 | +0.06505 | 2 / 5 | -1 / +22 / +6 | +3 / -14 / -2 | +0.02193 | Telescoping arm | None |
| Square root of ratio, largest attention | +0.03169 | +0.03000 | 4 / 5 | +9 / -2 / -2 | -2 / -6 / -8 | +0.01508 | Rover | None |
| Square root of ratio, largest signed | +0.03043 | +0.03421 | 5 / 6 | +4 / +7 / +1 | -1 / -9 / +0 | +0.02205 | Rover | Moving benefit |
| Full ratio, medium original | +0.00286 | +0.02843 | 3 / 5 | -2 / -17 / -2 | -3 / -4 / -1 | +0.00304 | Telescoping arm | None |
| Full ratio, medium attention | +0.01218 | +0.00801 | 3 / 4 | -1 / -25 / +6 | +2 / -6 / +1 | -0.00215 | Telescoping arm | Rover |
| Full ratio, medium signed | +0.00550 | +0.00762 | 5 / 4 | +6 / -11 / +3 | -5 / -10 / +3 | +0.00052 | Cart and pole | Planar drone, Rover, Moving |
| Full ratio, large original | -0.00851 | -0.00626 | 2 / 3 | +0 / +20 / -8 | -2 / +16 / +2 | -0.01531 | Telescoping arm | Cart and pole |
| Full ratio, large attention | +0.01114 | +0.00681 | 3 / 5 | +7 / -6 / +6 | -10 / -2 / -4 | +0.00340 | Telescoping arm | Moving |
| Full ratio, large signed | -0.00174 | +0.00950 | 3 / 3 | +1 / +17 / -4 | -1 / +1 / -6 | -0.00542 | Rover | None |
| Full ratio, largest original | +0.04442 | +0.08333 | 1 / 5 | -3 / +22 / +1 | -3 / -7 / +2 | +0.03982 | Telescoping arm | Cart and pole |
| Full ratio, largest attention | +0.02137 | +0.01986 | 4 / 4 | +8 / +10 / +1 | -2 / +0 / -7 | +0.00780 | Rover | None |
| Full ratio, largest signed | +0.05609 | +0.05845 | 6 / 6 | +2 / -18 / -5 | -2 / -13 / +0 | +0.03661 | Rover | None |

<details>
<summary>Changes from CPU Fixed 8</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Square root of ratio, medium original | +0.02064 | +0.06792 | 5 / 6 | +5 / +21 / +10 | +8 / +26 / -1 | +0.00367 | Telescoping arm | None |
| Square root of ratio, medium attention | +0.02359 | +0.10420 | 4 / 6 | +7 / +19 / +8 | +7 / +14 / +2 | +0.00713 | Telescoping arm | Moving benefit |
| Square root of ratio, medium signed | +0.01714 | +0.07833 | 4 / 6 | +4 / +18 / +7 | +8 / +13 / +6 | +0.00024 | Telescoping arm | Cart and pole, Moving, Moving benefit |
| Square root of ratio, large original | -0.00310 | +0.06106 | 4 / 6 | -4 / +27 / +9 | -2 / +15 / +3 | -0.00714 | Telescoping arm | Cart and pole, Moving benefit |
| Square root of ratio, large attention | +0.00032 | +0.08379 | 3 / 6 | +3 / +31 / +10 | +6 / +25 / +2 | -0.01326 | Telescoping arm | Cart and pole, Quadcopter |
| Square root of ratio, large signed | +0.02361 | +0.09655 | 4 / 6 | -1 / +27 / +7 | -1 / +24 / -2 | +0.00196 | Telescoping arm | Cart and pole |
| Square root of ratio, largest original | +0.00112 | +0.08550 | 3 / 6 | +3 / +35 / +15 | +8 / +14 / -1 | -0.00620 | Telescoping arm | Cart and pole, Rover, Moving benefit |
| Square root of ratio, largest attention | +0.01930 | +0.10364 | 4 / 6 | +3 / +21 / +6 | +3 / +18 / -2 | +0.00577 | Telescoping arm | Cart and pole, Moving benefit |
| Square root of ratio, largest signed | +0.01230 | +0.10064 | 4 / 6 | +5 / +40 / +11 | +7 / +21 / +3 | +0.00053 | Telescoping arm | Cart and pole, Quadcopter |
| Full ratio, medium original | +0.02304 | +0.07895 | 4 / 6 | +3 / +12 / +10 | +1 / +18 / +4 | +0.00374 | Telescoping arm | Cart and pole, Moving benefit |
| Full ratio, medium attention | +0.02193 | +0.10101 | 3 / 6 | +1 / +7 / +11 | +5 / +15 / +1 | +0.00767 | Telescoping arm | None |
| Full ratio, medium signed | +0.02908 | +0.09273 | 6 / 6 | +2 / +17 / +8 | +0 / +18 / +4 | +0.00524 | Telescoping arm | Moving benefit |
| Full ratio, large original | +0.02450 | +0.08599 | 6 / 6 | +0 / +25 / +4 | +1 / +25 / +4 | +0.00723 | Telescoping arm | Cart and pole, Moving, Moving benefit |
| Full ratio, large attention | +0.02099 | +0.09148 | 5 / 6 | +3 / +19 / +9 | -1 / +25 / +0 | -0.00163 | Telescoping arm | Cart and pole, Moving, Moving benefit |
| Full ratio, large signed | +0.00839 | +0.10785 | 4 / 6 | +2 / +40 / +8 | +0 / +26 / -2 | +0.00110 | Telescoping arm | Cart and pole, Moving |
| Full ratio, largest original | +0.02706 | +0.10378 | 5 / 6 | +1 / +35 / +10 | +2 / +21 / +3 | +0.01169 | Telescoping arm | Cart and pole, Quadcopter |
| Full ratio, largest attention | +0.00898 | +0.09349 | 5 / 6 | +2 / +33 / +9 | +3 / +24 / -1 | -0.00091 | Telescoping arm | Cart and pole, Quadcopter, Moving benefit |
| Full ratio, largest signed | +0.03795 | +0.12489 | 6 / 6 | +3 / +15 / +5 | +6 / +17 / +3 | +0.02303 | Telescoping arm | Cart and pole |

</details>

<details>
<summary>Changes from CPU Adaptive 8/16</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Square root of ratio, medium original | +0.01286 | +0.05093 | 4 / 6 | -1 / +19 / +7 | +7 / +29 / -5 | -0.00347 | Telescoping arm | Cart and pole |
| Square root of ratio, medium attention | +0.01581 | +0.08722 | 4 / 6 | +1 / +17 / +5 | +6 / +17 / -2 | -0.00000 | Telescoping arm | Reaching arm, Cart and pole |
| Square root of ratio, medium signed | +0.00936 | +0.06134 | 4 / 6 | -2 / +16 / +4 | +7 / +16 / +2 | -0.00689 | Telescoping arm | Cart and pole |
| Square root of ratio, large original | -0.01088 | +0.04407 | 3 / 5 | -10 / +25 / +6 | -3 / +18 / -1 | -0.01427 | Telescoping arm | None |
| Square root of ratio, large attention | -0.00745 | +0.06681 | 3 / 6 | -3 / +29 / +7 | +5 / +28 / -2 | -0.02039 | Telescoping arm | Cart and pole |
| Square root of ratio, large signed | +0.01583 | +0.07957 | 5 / 6 | -7 / +25 / +4 | -2 / +27 / -6 | -0.00518 | Telescoping arm | Cart and pole |
| Square root of ratio, largest original | -0.00666 | +0.06852 | 3 / 5 | -3 / +33 / +12 | +7 / +17 / -5 | -0.01333 | Telescoping arm | Cart and pole, Rover |
| Square root of ratio, largest attention | +0.01152 | +0.08665 | 4 / 6 | -3 / +19 / +3 | +2 / +21 / -6 | -0.00137 | Telescoping arm | Cart and pole |
| Square root of ratio, largest signed | +0.00452 | +0.08365 | 4 / 6 | -1 / +38 / +8 | +6 / +24 / -1 | -0.00661 | Telescoping arm | Cart and pole, Quadcopter |
| Full ratio, medium original | +0.01526 | +0.06196 | 5 / 6 | -3 / +10 / +7 | +0 / +21 / +0 | -0.00340 | Telescoping arm | None |
| Full ratio, medium attention | +0.01415 | +0.08403 | 4 / 6 | -5 / +5 / +8 | +4 / +18 / -3 | +0.00054 | Telescoping arm | None |
| Full ratio, medium signed | +0.02130 | +0.07575 | 6 / 6 | -4 / +15 / +5 | -1 / +21 / +0 | -0.00190 | Telescoping arm | Cart and pole |
| Full ratio, large original | +0.01672 | +0.06901 | 4 / 6 | -6 / +23 / +1 | +0 / +28 / +0 | +0.00009 | Telescoping arm | Cart and pole |
| Full ratio, large attention | +0.01321 | +0.07449 | 5 / 6 | -3 / +17 / +6 | -2 / +28 / -4 | -0.00877 | Telescoping arm | Cart and pole |
| Full ratio, large signed | +0.00061 | +0.09086 | 1 / 6 | -4 / +38 / +5 | -1 / +29 / -6 | -0.00603 | Telescoping arm | Cart and pole |
| Full ratio, largest original | +0.01928 | +0.08680 | 4 / 6 | -5 / +33 / +7 | +1 / +24 / -1 | +0.00456 | Telescoping arm | Cart and pole |
| Full ratio, largest attention | +0.00120 | +0.07650 | 2 / 6 | -4 / +31 / +6 | +2 / +27 / -5 | -0.00804 | Telescoping arm | Cart and pole, Quadcopter |
| Full ratio, largest signed | +0.03018 | +0.10790 | 5 / 6 | -3 / +13 / +2 | +5 / +20 / -1 | +0.01590 | Telescoping arm | None |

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
| Original training, medium original | +0.07159 | -0.04055 | 299 / 264 / 252 | 295 / 283 / 256 | 4.944 |
| Original training, medium attention | +0.06116 | +0.00194 | 296 / 267 / 245 | 294 / 282 / 251 | 8.301 |
| Original training, medium signed | +0.07498 | -0.00596 | 290 / 263 / 245 | 296 / 289 / 252 | 8.282 |
| Original training, large original | +0.08442 | +0.00118 | 294 / 240 / 252 | 294 / 270 / 253 | 6.515 |
| Original training, large attention | +0.06126 | -0.00640 | 290 / 260 / 243 | 300 / 288 / 255 | 10.283 |
| Original training, large signed | +0.06153 | +0.00728 | 295 / 258 / 252 | 292 / 286 / 255 | 10.265 |
| Original training, largest original | +0.03405 | -0.07061 | 298 / 248 / 249 | 296 / 289 / 252 | 10.313 |
| Original training, largest attention | +0.03902 | -0.01743 | 288 / 258 / 248 | 296 / 285 / 257 | 14.789 |
| Original training, largest signed | +0.03328 | -0.02464 | 295 / 268 / 250 | 299 / 291 / 254 | 14.765 |
| Square root of ratio, medium original | +0.07205 | -0.02315 | 299 / 256 / 250 | 299 / 287 / 250 | 4.988 |
| Square root of ratio, medium attention | +0.07500 | +0.01313 | 301 / 254 / 248 | 298 / 275 / 253 | 8.345 |
| Square root of ratio, medium signed | +0.06855 | -0.01274 | 298 / 253 / 247 | 299 / 274 / 257 | 8.326 |
| Square root of ratio, large original | +0.04831 | -0.03001 | 290 / 262 / 249 | 289 / 276 / 254 | 6.543 |
| Square root of ratio, large attention | +0.05173 | -0.00727 | 297 / 266 / 250 | 297 / 286 / 253 | 10.318 |
| Square root of ratio, large signed | +0.07502 | +0.00549 | 293 / 262 / 247 | 290 / 285 / 249 | 10.293 |
| Square root of ratio, largest original | +0.05253 | -0.00557 | 297 / 270 / 255 | 299 / 275 / 250 | 10.444 |
| Square root of ratio, largest attention | +0.07070 | +0.01257 | 297 / 256 / 246 | 294 / 279 / 249 | 14.859 |
| Square root of ratio, largest signed | +0.06371 | +0.00957 | 299 / 275 / 251 | 298 / 282 / 254 | 14.849 |
| Full ratio, medium original | +0.07445 | -0.01212 | 297 / 247 / 250 | 292 / 279 / 255 | 4.984 |
| Full ratio, medium attention | +0.07334 | +0.00995 | 295 / 242 / 251 | 296 / 276 / 252 | 8.345 |
| Full ratio, medium signed | +0.08048 | +0.00166 | 296 / 252 / 248 | 291 / 279 / 255 | 8.320 |
| Full ratio, large original | +0.07591 | -0.00508 | 294 / 260 / 244 | 292 / 286 / 255 | 6.547 |
| Full ratio, large attention | +0.07240 | +0.00041 | 297 / 254 / 249 | 290 / 286 / 251 | 10.326 |
| Full ratio, large signed | +0.05979 | +0.01678 | 296 / 275 / 248 | 291 / 287 / 249 | 10.302 |
| Full ratio, largest original | +0.07847 | +0.01272 | 295 / 270 / 250 | 293 / 282 / 254 | 10.452 |
| Full ratio, largest attention | +0.06039 | +0.00242 | 296 / 268 / 249 | 294 / 285 / 250 | 14.867 |
| Full ratio, largest signed | +0.08936 | +0.03382 | 297 / 250 / 245 | 297 / 278 / 254 | 14.844 |

<details>
<summary>All six fits</summary>

| Ordinary / 40 ms | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.13010 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Original training, medium original | +0.09752 / +0.02720 | +0.00876 / -0.07713 | +0.03631 / -0.08373 | +0.09839 / -0.02554 | +0.06840 / -0.05172 | +0.12017 / -0.03236 |
| Original training, medium attention | +0.10519 / +0.06536 | -0.05672 / -0.10427 | +0.05900 / -0.04147 | +0.07894 / +0.04169 | +0.06796 / -0.00803 | +0.11259 / +0.05836 |
| Original training, medium signed | +0.09221 / +0.02134 | +0.02964 / -0.07187 | +0.07652 / -0.00086 | +0.10095 / +0.04224 | +0.05190 / -0.03566 | +0.09868 / +0.00905 |
| Original training, large original | +0.10211 / +0.03580 | +0.09588 / -0.02720 | +0.06312 / -0.02640 | +0.10495 / +0.03012 | +0.04479 / -0.05741 | +0.09566 / +0.05217 |
| Original training, large attention | +0.05473 / +0.04178 | +0.08313 / -0.02453 | +0.04260 / -0.04215 | +0.11538 / +0.03376 | +0.01288 / -0.04947 | +0.05884 / +0.00222 |
| Original training, large signed | +0.11575 / +0.05286 | +0.06910 / +0.02264 | +0.00394 / -0.03875 | +0.11160 / +0.04071 | -0.00095 / -0.05936 | +0.06977 / +0.02556 |
| Original training, largest original | +0.07154 / -0.00015 | +0.08399 / -0.04619 | +0.08015 / -0.03999 | +0.13337 / +0.01450 | -0.27575 / -0.33490 | +0.11097 / -0.01695 |
| Original training, largest attention | -0.01821 / -0.05546 | -0.00495 / -0.04016 | +0.05588 / -0.01436 | +0.07364 / +0.02967 | +0.06885 / -0.03404 | +0.05891 / +0.00974 |
| Original training, largest signed | +0.01564 / -0.05560 | +0.03728 / -0.04477 | -0.00145 / -0.07383 | +0.05812 / +0.02222 | +0.03768 / -0.02787 | +0.05240 / +0.03203 |
| Square root of ratio, medium original | +0.08838 / +0.03516 | +0.09189 / -0.05718 | +0.01571 / -0.01801 | +0.08255 / -0.01848 | +0.06030 / -0.05429 | +0.09348 / -0.02609 |
| Square root of ratio, medium attention | +0.07941 / +0.04467 | +0.04573 / -0.03575 | +0.05328 / +0.01192 | +0.12327 / +0.02580 | +0.05366 / -0.00520 | +0.09466 / +0.03737 |
| Square root of ratio, medium signed | +0.07315 / -0.00550 | +0.08868 / -0.06586 | +0.04438 / -0.00489 | +0.09524 / +0.01952 | +0.08022 / -0.00348 | +0.02964 / -0.01622 |
| Square root of ratio, large original | +0.07297 / -0.00351 | -0.08230 / -0.11687 | +0.04247 / -0.04778 | +0.08514 / -0.00163 | +0.07101 / -0.03086 | +0.10055 / +0.02058 |
| Square root of ratio, large attention | +0.06112 / +0.03522 | +0.06167 / -0.06318 | +0.00636 / -0.02564 | +0.09493 / +0.03904 | +0.03874 / -0.02628 | +0.04758 / -0.00281 |
| Square root of ratio, large signed | +0.08828 / +0.03024 | +0.05471 / +0.00233 | +0.04802 / -0.04495 | +0.12594 / +0.02535 | +0.04636 / -0.02048 | +0.08680 / +0.04042 |
| Square root of ratio, largest original | +0.07488 / +0.06244 | +0.05674 / -0.00354 | +0.03692 / -0.01333 | +0.09247 / +0.02136 | -0.01151 / -0.08222 | +0.06569 / -0.01810 |
| Square root of ratio, largest attention | +0.09749 / +0.06248 | +0.07351 / -0.04805 | -0.00633 / -0.01344 | +0.10964 / +0.04733 | +0.03352 / -0.02061 | +0.11639 / +0.04772 |
| Square root of ratio, largest signed | +0.06799 / +0.02124 | +0.06613 / -0.01479 | +0.03765 / -0.03214 | +0.09850 / +0.04016 | +0.01402 / -0.00733 | +0.09796 / +0.05028 |
| Full ratio, medium original | +0.09263 / +0.02668 | +0.02771 / -0.07550 | +0.03151 / -0.02237 | +0.11252 / -0.01646 | +0.07348 / -0.00226 | +0.10884 / +0.01718 |
| Full ratio, medium attention | +0.09335 / +0.01815 | +0.03349 / -0.02269 | -0.00019 / -0.04021 | +0.09758 / +0.03197 | +0.11376 / -0.00666 | +0.10206 / +0.07912 |
| Full ratio, medium signed | +0.10786 / +0.02575 | +0.08880 / -0.01853 | +0.01265 / -0.02223 | +0.10741 / +0.02442 | +0.05410 / -0.01678 | +0.11208 / +0.01735 |
| Full ratio, large original | +0.12637 / +0.04679 | +0.08189 / +0.00017 | +0.02757 / -0.04229 | +0.11941 / +0.00311 | +0.02800 / -0.03181 | +0.07224 / -0.00643 |
| Full ratio, large attention | +0.05350 / -0.03432 | +0.07742 / -0.01829 | +0.03371 / -0.00993 | +0.12244 / +0.05426 | +0.05517 / -0.01964 | +0.09216 / +0.03039 |
| Full ratio, large signed | +0.08356 / +0.04778 | +0.01652 / +0.00808 | +0.06092 / -0.02470 | +0.07418 / +0.03127 | +0.04129 / +0.01217 | +0.08230 / +0.02608 |
| Full ratio, largest original | +0.07038 / -0.00840 | +0.07822 / -0.02792 | +0.04210 / +0.00197 | +0.11890 / +0.01894 | +0.07722 / +0.01379 | +0.08399 / +0.07792 |
| Full ratio, largest attention | +0.06410 / +0.03376 | +0.06480 / -0.01262 | +0.03887 / -0.06398 | +0.07913 / +0.00903 | +0.03432 / -0.00752 | +0.08110 / +0.05586 |
| Full ratio, largest signed | +0.11869 / +0.08137 | +0.10887 / +0.03047 | +0.06496 / -0.00795 | +0.08803 / +0.02737 | +0.08202 / +0.00637 | +0.07362 / +0.06530 |

</details>

<details>
<summary>Goal and feedback checks in the last ten seconds</summary>

Benefit subtracts the score under center feedback on that same task.

| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39925 | +0.37103 | +0.11465 |
| Original training, medium original | +0.88058 | +0.58129 | +0.98428 | +0.42562 | +0.38623 | +0.10373 |
| Original training, medium attention | +0.91044 | +0.60490 | +1.05238 | +0.45099 | +0.41379 | +0.13733 |
| Original training, medium signed | +0.90721 | +0.60205 | +1.04437 | +0.46599 | +0.43763 | +0.14906 |
| Original training, large original | +0.88023 | +0.54819 | +0.95315 | +0.41177 | +0.38061 | +0.10166 |
| Original training, large attention | +0.89670 | +0.55723 | +0.98348 | +0.44054 | +0.39326 | +0.11440 |
| Original training, large signed | +0.88971 | +0.56372 | +0.98222 | +0.44701 | +0.38290 | +0.11164 |
| Original training, largest original | +0.86929 | +0.53194 | +0.92979 | +0.40646 | +0.33232 | +0.06220 |
| Original training, largest attention | +0.89920 | +0.57168 | +1.00147 | +0.45154 | +0.36902 | +0.09115 |
| Original training, largest signed | +0.87731 | +0.58656 | +1.01730 | +0.44228 | +0.41706 | +0.16795 |
| Square root of ratio, medium original | +0.86385 | +0.55706 | +0.94745 | +0.40706 | +0.39730 | +0.13083 |
| Square root of ratio, medium attention | +0.90435 | +0.58021 | +1.01824 | +0.47412 | +0.41681 | +0.13703 |
| Square root of ratio, medium signed | +0.90215 | +0.59953 | +1.03883 | +0.48436 | +0.37854 | +0.09955 |
| Square root of ratio, large original | +0.86821 | +0.56813 | +0.95794 | +0.41501 | +0.40848 | +0.13463 |
| Square root of ratio, large attention | +0.89991 | +0.59145 | +1.02473 | +0.44773 | +0.39131 | +0.11084 |
| Square root of ratio, large signed | +0.91117 | +0.58603 | +1.03502 | +0.46302 | +0.44930 | +0.17188 |
| Square root of ratio, largest original | +0.89270 | +0.56773 | +0.99242 | +0.43601 | +0.34257 | +0.06978 |
| Square root of ratio, largest attention | +0.89981 | +0.62160 | +1.05181 | +0.45154 | +0.37852 | +0.09939 |
| Square root of ratio, largest signed | +0.90311 | +0.59233 | +1.02661 | +0.45290 | +0.42325 | +0.14837 |
| Full ratio, medium original | +0.88839 | +0.57273 | +0.98617 | +0.44236 | +0.37035 | +0.09388 |
| Full ratio, medium attention | +0.90107 | +0.62194 | +1.05374 | +0.46795 | +0.42285 | +0.14732 |
| Full ratio, medium signed | +0.90446 | +0.58425 | +1.02176 | +0.46461 | +0.39728 | +0.13495 |
| Full ratio, large original | +0.88839 | +0.56421 | +0.98308 | +0.43792 | +0.37392 | +0.10264 |
| Full ratio, large attention | +0.90336 | +0.57033 | +1.00669 | +0.44921 | +0.37093 | +0.09575 |
| Full ratio, large signed | +0.90044 | +0.58984 | +1.02537 | +0.48047 | +0.40948 | +0.13855 |
| Full ratio, largest original | +0.89072 | +0.54543 | +0.97039 | +0.44491 | +0.38541 | +0.11584 |
| Full ratio, largest attention | +0.90508 | +0.57706 | +1.01775 | +0.44887 | +0.40371 | +0.12182 |
| Full ratio, largest signed | +0.90253 | +0.59118 | +1.03373 | +0.46504 | +0.43396 | +0.15287 |

</details>

<details>
<summary>Ordinary reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Original training, medium original | +0.61026 | +0.24553 | -0.83623 | -0.13423 | +0.67904 | -0.56178 | +0.49855 |
| Original training, medium attention | +0.54321 | +0.18319 | -0.83115 | -0.13835 | +0.67195 | -0.54569 | +0.54494 |
| Original training, medium signed | +0.65122 | +0.17642 | -0.82326 | -0.13120 | +0.67117 | -0.53198 | +0.51252 |
| Original training, large original | +0.62357 | +0.23409 | -0.83308 | -0.02907 | +0.66512 | -0.55173 | +0.48203 |
| Original training, large attention | +0.61567 | +0.19787 | -0.82723 | -0.10892 | +0.65931 | -0.52690 | +0.41901 |
| Original training, large signed | +0.60831 | +0.20250 | -0.83270 | -0.11602 | +0.65740 | -0.54871 | +0.45995 |
| Original training, largest original | +0.47205 | +0.18788 | -0.83870 | -0.06133 | +0.65323 | -0.53032 | +0.35553 |
| Original training, largest attention | +0.60750 | +0.15200 | -0.82368 | -0.09538 | +0.64803 | -0.55041 | +0.33507 |
| Original training, largest signed | +0.62103 | +0.13625 | -0.82820 | -0.14454 | +0.64928 | -0.54057 | +0.33969 |
| Square root of ratio, medium original | +0.61005 | +0.23107 | -0.83284 | -0.10050 | +0.69829 | -0.54567 | +0.44397 |
| Square root of ratio, medium attention | +0.64012 | +0.16290 | -0.82989 | -0.08008 | +0.66314 | -0.53918 | +0.50800 |
| Square root of ratio, medium signed | +0.57240 | +0.19950 | -0.83777 | -0.08068 | +0.66929 | -0.53383 | +0.49093 |
| Square root of ratio, large original | +0.57987 | +0.18006 | -0.83386 | -0.12797 | +0.65703 | -0.54324 | +0.42626 |
| Square root of ratio, large attention | +0.62668 | +0.14239 | -0.82806 | -0.14617 | +0.67180 | -0.53882 | +0.43431 |
| Square root of ratio, large signed | +0.63898 | +0.21105 | -0.82458 | -0.12393 | +0.67111 | -0.52923 | +0.48171 |
| Square root of ratio, largest original | +0.60005 | +0.22960 | -0.83142 | -0.16060 | +0.67039 | -0.53598 | +0.39568 |
| Square root of ratio, largest attention | +0.65896 | +0.20857 | -0.83050 | -0.09742 | +0.66242 | -0.53707 | +0.42997 |
| Square root of ratio, largest signed | +0.64494 | +0.23995 | -0.83229 | -0.17150 | +0.67446 | -0.55202 | +0.44243 |
| Full ratio, medium original | +0.61712 | +0.19316 | -0.82863 | -0.06723 | +0.69400 | -0.55414 | +0.46686 |
| Full ratio, medium attention | +0.60427 | +0.17147 | -0.82501 | -0.03784 | +0.66370 | -0.54935 | +0.48614 |
| Full ratio, medium signed | +0.64916 | +0.19191 | -0.83461 | -0.08868 | +0.68725 | -0.53331 | +0.49167 |
| Full ratio, large original | +0.60702 | +0.23499 | -0.83197 | -0.10650 | +0.69064 | -0.54630 | +0.48351 |
| Full ratio, large attention | +0.63475 | +0.22716 | -0.83203 | -0.08692 | +0.68215 | -0.54274 | +0.42443 |
| Full ratio, large signed | +0.63602 | +0.14131 | -0.83495 | -0.18270 | +0.66727 | -0.52974 | +0.52135 |
| Full ratio, largest original | +0.65575 | +0.23889 | -0.82620 | -0.15820 | +0.67506 | -0.53646 | +0.50045 |
| Full ratio, largest attention | +0.60967 | +0.19571 | -0.82954 | -0.13914 | +0.68133 | -0.54860 | +0.45328 |
| Full ratio, largest signed | +0.66235 | +0.20979 | -0.83014 | -0.07966 | +0.66068 | -0.52468 | +0.52719 |

</details>

<details>
<summary>40 ms reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12612 | +0.49330 | -0.53267 | +0.39439 |
| Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Original training, medium original | +0.18389 | +0.13649 | -0.82517 | -0.21190 | +0.60061 | -0.55551 | +0.38776 |
| Original training, medium attention | +0.36581 | +0.14256 | -0.82538 | -0.18685 | +0.62031 | -0.53663 | +0.43377 |
| Original training, medium signed | +0.42980 | +0.16657 | -0.82811 | -0.23431 | +0.63555 | -0.55071 | +0.33949 |
| Original training, large original | +0.29044 | +0.18961 | -0.82850 | -0.15178 | +0.59829 | -0.52430 | +0.43452 |
| Original training, large attention | +0.41396 | +0.14411 | -0.82787 | -0.21918 | +0.62486 | -0.54425 | +0.36357 |
| Original training, large signed | +0.47777 | +0.19168 | -0.82930 | -0.22297 | +0.61245 | -0.54537 | +0.36667 |
| Original training, largest original | +0.19472 | +0.11312 | -0.82463 | -0.22921 | +0.59810 | -0.53362 | +0.18723 |
| Original training, largest attention | +0.42863 | +0.14424 | -0.82451 | -0.20705 | +0.61949 | -0.54913 | +0.26630 |
| Original training, largest signed | +0.41330 | +0.12722 | -0.82936 | -0.24179 | +0.61470 | -0.53337 | +0.27687 |
| Square root of ratio, medium original | +0.27341 | +0.18437 | -0.83002 | -0.21477 | +0.61228 | -0.53489 | +0.34758 |
| Square root of ratio, medium attention | +0.47643 | +0.13338 | -0.82568 | -0.17429 | +0.61113 | -0.54991 | +0.42088 |
| Square root of ratio, medium signed | +0.40054 | +0.09147 | -0.82721 | -0.17771 | +0.63504 | -0.55112 | +0.33982 |
| Square root of ratio, large original | +0.21902 | +0.13031 | -0.82612 | -0.18640 | +0.60781 | -0.54209 | +0.38740 |
| Square root of ratio, large attention | +0.42880 | +0.16995 | -0.82746 | -0.21575 | +0.62714 | -0.53844 | +0.30484 |
| Square root of ratio, large signed | +0.48621 | +0.16026 | -0.82129 | -0.21135 | +0.61989 | -0.54207 | +0.34675 |
| Square root of ratio, largest original | +0.38825 | +0.19175 | -0.82634 | -0.17700 | +0.61368 | -0.54043 | +0.31114 |
| Square root of ratio, largest attention | +0.43995 | +0.16258 | -0.82380 | -0.19602 | +0.62323 | -0.54026 | +0.42231 |
| Square root of ratio, largest signed | +0.44689 | +0.20370 | -0.82630 | -0.20702 | +0.62741 | -0.53969 | +0.36200 |
| Full ratio, medium original | +0.35951 | +0.15183 | -0.82977 | -0.19351 | +0.60397 | -0.54100 | +0.36413 |
| Full ratio, medium attention | +0.47183 | +0.18188 | -0.82689 | -0.17759 | +0.62310 | -0.55236 | +0.34966 |
| Full ratio, medium signed | +0.44820 | +0.11072 | -0.83069 | -0.19122 | +0.64351 | -0.52931 | +0.36044 |
| Full ratio, large original | +0.38731 | +0.16186 | -0.82767 | -0.21678 | +0.61859 | -0.56095 | +0.40210 |
| Full ratio, large attention | +0.47972 | +0.16405 | -0.82048 | -0.21077 | +0.63625 | -0.53989 | +0.29398 |
| Full ratio, large signed | +0.47193 | +0.18946 | -0.82769 | -0.23595 | +0.63426 | -0.53921 | +0.42464 |
| Full ratio, largest original | +0.42744 | +0.18856 | -0.82590 | -0.20030 | +0.62556 | -0.54222 | +0.41590 |
| Full ratio, largest attention | +0.42606 | +0.19835 | -0.82294 | -0.21890 | +0.63051 | -0.53923 | +0.34312 |
| Full ratio, largest signed | +0.50871 | +0.20023 | -0.82969 | -0.19290 | +0.63040 | -0.53186 | +0.45184 |

</details>

<details>
<summary>Training cost and loss, which changes definition with the objective</summary>

| Setting | Weights | Peak MiB | Setup s | Training s | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original training, medium original | 49,818 | 185.7 | 0.193 | 4.944 | 0.144524 |
| Original training, medium attention | 49,913 | 187.5 | 0.294 | 8.301 | 0.131905 |
| Original training, medium signed | 49,913 | 187.5 | 0.261 | 8.282 | 0.128553 |
| Original training, large original | 277,818 | 226.6 | 0.273 | 6.515 | 0.143767 |
| Original training, large attention | 276,602 | 232.5 | 0.304 | 10.283 | 0.130639 |
| Original training, large signed | 276,602 | 232.5 | 0.255 | 10.265 | 0.127245 |
| Original training, largest original | 1,079,610 | 308.2 | 0.231 | 10.313 | 0.144864 |
| Original training, largest attention | 1,075,130 | 317.0 | 0.378 | 14.789 | 0.130779 |
| Original training, largest signed | 1,075,130 | 317.0 | 0.348 | 14.765 | 0.128677 |
| Square root of ratio, medium original | 49,818 | 185.5 | 0.440 | 4.988 | 0.141207 |
| Square root of ratio, medium attention | 49,913 | 187.2 | 0.376 | 8.345 | 0.130379 |
| Square root of ratio, medium signed | 49,913 | 187.2 | 0.363 | 8.326 | 0.126393 |
| Square root of ratio, large original | 277,818 | 229.1 | 0.302 | 6.543 | 0.137890 |
| Square root of ratio, large attention | 276,602 | 233.0 | 0.365 | 10.318 | 0.127487 |
| Square root of ratio, large signed | 276,602 | 233.0 | 0.355 | 10.293 | 0.123320 |
| Square root of ratio, largest original | 1,079,610 | 313.2 | 0.323 | 10.444 | 0.136091 |
| Square root of ratio, largest attention | 1,075,130 | 321.9 | 0.407 | 14.859 | 0.125799 |
| Square root of ratio, largest signed | 1,075,130 | 321.9 | 0.404 | 14.849 | 0.121780 |
| Full ratio, medium original | 49,818 | 185.5 | 0.279 | 4.984 | 0.138991 |
| Full ratio, medium attention | 49,913 | 187.2 | 0.361 | 8.345 | 0.128587 |
| Full ratio, medium signed | 49,913 | 187.2 | 0.342 | 8.320 | 0.124879 |
| Full ratio, large original | 277,818 | 229.1 | 0.258 | 6.547 | 0.134178 |
| Full ratio, large attention | 276,602 | 233.0 | 0.382 | 10.326 | 0.125715 |
| Full ratio, large signed | 276,602 | 233.0 | 0.371 | 10.302 | 0.121676 |
| Full ratio, largest original | 1,079,610 | 313.2 | 0.337 | 10.452 | 0.131561 |
| Full ratio, largest attention | 1,075,130 | 321.9 | 0.388 | 14.867 | 0.123871 |
| Full ratio, largest signed | 1,075,130 | 321.9 | 0.376 | 14.844 | 0.120043 |

</details>

[Data and fingerprints](./data/width.json) · [Training](../../lab/continual/attention/learning.py) ·
[Analysis](../../lab/continual/attention/learning_choice.py) · [Reproduction](reproduce.md)

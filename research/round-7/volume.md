# Do more worlds help more than repeated practice?

**Nominate Repeat, large attention for independent testing.**
The [rule](volume-protocol.md) was fixed at `51224b4` after partial
results from the earlier study and before the larger batches ran.
The same development seeds 340–345 and starts 44000–44023 have
informed many decisions. A nomination requires an independent test.
This screen cannot choose a live checkpoint or establish transfer to new bodies.

| Nominee minus reference | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Fixed 8 | +0.02854 | +0.11227 | 5 / 6 | -3 / +18 / +9 | +7 / +27 / +1 | +0.01493 |
| Adaptive 8/16 | +0.02076 | +0.09528 | 5 / 6 | -9 / +16 / +6 | +6 / +30 / -3 | +0.00779 |
| Base, large attention | +0.01869 | +0.02760 | 4 / 6 | +1 / -7 / +6 | -2 / +0 / -3 | +0.01348 |

All GPU fits use Adaptive 8/16, the same two-step planner and 8,192
updates. Each new fit uses the same eight blocks of simulated examples
as its [GPU control](scale.md), either as its full dataset or as the
first eighth of each layout. All models in each setting use the same
data for a given seed. The two CPU controls use the [original fits](memory.md).

| Setting | Unique visits | Batch pairs | Passes | Pairs processed |
| --- | ---: | ---: | ---: | ---: |
| Base | 32,768 | 256 | 8 | 2,097,152 |
| Repeat | 32,768 | 2,048 | 64 | 16,777,216 |
| Expand | 262,144 | 2,048 | 8 | 16,777,216 |

Repeat versus Base changes both batch size and total practice. Only
Expand versus Repeat keeps both fixed. Equal example counts need
not imply equal training times.

Each mean weights seven bodies equally with four starts per fit and
body at each timing. Each visit uses 250 decisions and 5,000 proposals
over 20 seconds. Higher reward is better. Fits count wins out of six
with ordinary motors and with 40 ms delay. Failure triples count planar
crashes, cart falls and quad crashes. A positive failure change is worse.

## Did more distinct worlds help at equal batch size?

**0 of 6 models** passed the separate diversity check.
Subtract Repeat from Expand. Both used batches of 2,048 and processed
16,777,216 fork pairs. Each new world replaces repeat exposures and
also changes the shuffle. A pass requires higher means, at least
four of six paired wins at each timing and a positive combined gain
after dropping any one body. This comparison cannot nominate a model.

| Predictor | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Pass |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Small original | -0.00102 | -0.01337 | 3 / 4 | +8 / +1 / +6 | +3 / +11 / +2 | -0.01576 | Rover | No |
| Small attention | +0.00951 | +0.01141 | 2 / 3 | -9 / -14 / +6 | +10 / -6 / +3 | +0.00334 | Reaching arm | No |
| Small signed | -0.00930 | -0.00747 | 1 / 2 | -5 / -7 / +0 | +4 / -3 / +4 | -0.01463 | Cart and pole | No |
| Large original | -0.00543 | -0.00218 | 2 / 3 | -2 / +16 / -5 | +0 / +4 / +0 | -0.00753 | Rover | No |
| Large attention | -0.00198 | +0.01416 | 3 / 4 | -3 / +1 / +1 | -8 / -4 / +0 | +0.00414 | Rover | No |
| Large signed | -0.00308 | -0.00158 | 3 / 4 | +6 / +5 / +6 | -3 / -6 / +3 | -0.00799 | Rover | No |

These changes in the last ten seconds use ordinary motors. Benefit
compares the same task under its own feedback and center feedback.

| Predictor | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small original | -0.00457 | -0.01042 | -0.01477 | +0.00841 | -0.04296 | -0.04531 |
| Small attention | +0.01827 | +0.00763 | +0.02712 | +0.00987 | +0.00445 | -0.00025 |
| Small signed | +0.00439 | -0.01941 | -0.01740 | +0.01457 | +0.01643 | +0.00858 |
| Large original | +0.01475 | +0.02006 | +0.04211 | +0.00933 | -0.00702 | -0.00510 |
| Large attention | +0.00324 | -0.01181 | -0.00597 | +0.00747 | +0.02858 | +0.02794 |
| Large signed | -0.00236 | +0.02816 | +0.03649 | -0.02226 | +0.02757 | +0.02754 |

## Which settings qualified?

Of 12 interventions, **3** raised both means against all three controls.
Of those, **1** also won at least four of six pairs at each timing.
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
| Repeat, large attention | 5 | 6 | +0.01869 |

### Changes from the same GPU model with batches of 256

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Repeat, small original | -0.00068 | +0.03819 | 3 / 5 | -2 / +3 / -5 | +0 / -18 / +1 | +0.00888 | Telescoping arm | None |
| Repeat, small attention | +0.01409 | -0.00005 | 4 / 5 | +0 / -10 / -5 | -14 / -5 / -2 | +0.00374 | Rover | Reaching arm |
| Repeat, small signed | +0.01091 | -0.00238 | 3 / 3 | +0 / +5 / -3 | -2 / +3 / -3 | -0.00091 | Rover | None |
| Repeat, large original | +0.00103 | -0.00193 | 3 / 3 | -3 / +6 / -5 | -2 / +3 / +1 | -0.00392 | Tracker | None |
| Repeat, large attention | +0.01869 | +0.02760 | 4 / 6 | +1 / -7 / +6 | -2 / +0 / -3 | +0.01348 | Rover | Quadcopter |
| Repeat, large signed | +0.00633 | -0.00242 | 4 / 3 | -6 / -5 / -8 | +5 / -8 / -6 | -0.00335 | Cart and pole | None |
| Expand, small original | -0.00169 | +0.02482 | 2 / 6 | +6 / +4 / +1 | +3 / -7 / +3 | +0.00632 | Telescoping arm | Cart and pole, Moving benefit |
| Expand, small attention | +0.02361 | +0.01136 | 4 / 3 | -9 / -24 / +1 | -4 / -11 / +1 | +0.00960 | Cart and pole | None |
| Expand, small signed | +0.00162 | -0.00984 | 4 / 2 | -5 / -2 / -3 | +2 / +0 / +1 | -0.00850 | Tracker | Rover |
| Expand, large original | -0.00440 | -0.00411 | 2 / 2 | -5 / +22 / -10 | -2 / +7 / +1 | -0.00744 | Telescoping arm | Cart and pole |
| Expand, large attention | +0.01671 | +0.04176 | 3 / 6 | -2 / -6 / +7 | -10 / -4 / -3 | +0.01762 | Rover | None |
| Expand, large signed | +0.00324 | -0.00400 | 4 / 4 | +0 / +0 / -2 | +2 / -14 / -3 | -0.00501 | Cart and pole | None |

<details>
<summary>Changes from CPU Fixed 8</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Repeat, small original | +0.03760 | +0.07732 | 6 / 6 | -2 / +10 / +2 | +5 / +5 / +2 | +0.02431 | Telescoping arm | Moving benefit |
| Repeat, small attention | +0.03231 | +0.08749 | 5 / 5 | +3 / +12 / +2 | -4 / +17 / +1 | +0.00858 | Telescoping arm | Moving benefit |
| Repeat, small signed | +0.03548 | +0.10763 | 6 / 6 | +1 / +20 / +5 | +3 / +21 / -1 | +0.01333 | Telescoping arm | Cart and pole, Moving, Moving benefit |
| Repeat, large original | +0.03404 | +0.09032 | 5 / 6 | -3 / +11 / +7 | +1 / +12 / +3 | +0.01969 | Telescoping arm | None |
| Repeat, large attention | +0.02854 | +0.11227 | 5 / 6 | -3 / +18 / +9 | +7 / +27 / +1 | +0.01493 | Telescoping arm | Cart and pole, Quadcopter, Moving benefit |
| Repeat, large signed | +0.01645 | +0.09592 | 5 / 6 | -5 / +18 / +4 | +6 / +17 / -2 | +0.00487 | Telescoping arm | Moving benefit |
| Expand, small original | +0.03658 | +0.06395 | 5 / 6 | +6 / +11 / +8 | +8 / +16 / +4 | +0.02175 | Telescoping arm | Cart and pole, Moving benefit |
| Expand, small attention | +0.04182 | +0.09890 | 5 / 6 | -6 / -2 / +8 | +6 / +11 / +4 | +0.02075 | Telescoping arm | None |
| Expand, small signed | +0.02618 | +0.10016 | 5 / 6 | -4 / +13 / +5 | +7 / +18 / +3 | +0.00786 | Telescoping arm | Quadcopter, Moving benefit |
| Expand, large original | +0.02861 | +0.08814 | 4 / 6 | -5 / +27 / +2 | +1 / +16 / +3 | +0.01509 | Telescoping arm | Cart and pole |
| Expand, large attention | +0.02656 | +0.12642 | 5 / 6 | -6 / +19 / +10 | -1 / +23 / +1 | +0.02122 | Telescoping arm | Quadcopter |
| Expand, large signed | +0.01337 | +0.09434 | 4 / 6 | +1 / +23 / +10 | +3 / +11 / +1 | +0.00503 | Telescoping arm | None |

</details>

<details>
<summary>Changes from CPU Adaptive 8/16</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Repeat, small original | +0.02982 | +0.06034 | 6 / 5 | -8 / +8 / -1 | +4 / +8 / -2 | +0.01717 | Telescoping arm | None |
| Repeat, small attention | +0.02453 | +0.07050 | 6 / 6 | -3 / +10 / -1 | -5 / +20 / -3 | +0.00144 | Telescoping arm | Reaching arm |
| Repeat, small signed | +0.02770 | +0.09064 | 5 / 6 | -5 / +18 / +2 | +2 / +24 / -5 | +0.00619 | Telescoping arm | None |
| Repeat, large original | +0.02626 | +0.07333 | 5 / 6 | -9 / +9 / +4 | +0 / +15 / -1 | +0.01256 | Telescoping arm | None |
| Repeat, large attention | +0.02076 | +0.09528 | 5 / 6 | -9 / +16 / +6 | +6 / +30 / -3 | +0.00779 | Telescoping arm | Quadcopter |
| Repeat, large signed | +0.00868 | +0.07894 | 4 / 6 | -11 / +16 / +1 | +5 / +20 / -6 | -0.00227 | Telescoping arm | None |
| Expand, small original | +0.02880 | +0.04697 | 6 / 5 | +0 / +9 / +5 | +7 / +19 / +0 | +0.01461 | Telescoping arm | Cart and pole |
| Expand, small attention | +0.03404 | +0.08191 | 6 / 6 | -12 / -4 / +5 | +5 / +14 / +0 | +0.01362 | Telescoping arm | None |
| Expand, small signed | +0.01840 | +0.08317 | 6 / 6 | -10 / +11 / +2 | +6 / +21 / -1 | +0.00073 | Telescoping arm | Reaching arm |
| Expand, large original | +0.02084 | +0.07116 | 4 / 6 | -11 / +25 / -1 | +0 / +19 / -1 | +0.00795 | Telescoping arm | Cart and pole |
| Expand, large attention | +0.01878 | +0.10944 | 5 / 6 | -12 / +17 / +7 | -2 / +26 / -3 | +0.01409 | Telescoping arm | None |
| Expand, large signed | +0.00559 | +0.07736 | 3 / 6 | -5 / +21 / +7 | +2 / +14 / -3 | -0.00211 | Telescoping arm | Cart and pole |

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
| Base, small original | +0.08968 | -0.05193 | 294 / 242 / 247 | 296 / 284 / 252 | 4.335 |
| Base, small attention | +0.06962 | -0.00353 | 297 / 257 / 247 | 301 / 283 / 254 | 8.092 |
| Base, small signed | +0.07597 | +0.01893 | 295 / 250 / 248 | 296 / 279 / 253 | 8.076 |
| Base, large original | +0.08442 | +0.00118 | 294 / 240 / 252 | 294 / 270 / 253 | 6.515 |
| Base, large attention | +0.06126 | -0.00640 | 290 / 260 / 243 | 300 / 288 / 255 | 10.283 |
| Base, large signed | +0.06153 | +0.00728 | 295 / 258 / 252 | 292 / 286 / 255 | 10.265 |
| Repeat, small original | +0.08901 | -0.01375 | 292 / 245 / 242 | 296 / 266 / 253 | 7.678 |
| Repeat, small attention | +0.08371 | -0.00358 | 297 / 247 / 242 | 287 / 278 / 252 | 23.805 |
| Repeat, small signed | +0.08688 | +0.01656 | 295 / 255 / 245 | 294 / 282 / 250 | 23.835 |
| Repeat, large original | +0.08545 | -0.00075 | 291 / 246 / 247 | 292 / 273 / 254 | 43.277 |
| Repeat, large attention | +0.07995 | +0.02120 | 291 / 253 / 249 | 298 / 288 / 252 | 60.226 |
| Repeat, large signed | +0.06786 | +0.00485 | 289 / 253 / 244 | 297 / 278 / 249 | 59.900 |
| Expand, small original | +0.08799 | -0.02711 | 300 / 246 / 248 | 299 / 277 / 255 | 7.690 |
| Expand, small attention | +0.09323 | +0.00783 | 288 / 233 / 248 | 297 / 272 / 255 | 23.774 |
| Expand, small signed | +0.07759 | +0.00909 | 290 / 248 / 245 | 298 / 279 / 254 | 23.727 |
| Expand, large original | +0.08002 | -0.00293 | 289 / 262 / 242 | 292 / 277 / 254 | 43.239 |
| Expand, large attention | +0.07797 | +0.03536 | 288 / 254 / 250 | 290 / 284 / 252 | 60.119 |
| Expand, large signed | +0.06478 | +0.00328 | 295 / 258 / 250 | 294 / 272 / 252 | 60.378 |

<details>
<summary>All six fits</summary>

| Ordinary / 40 ms | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.13010 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Base, small original | +0.14769 / -0.03837 | +0.04043 / -0.09573 | +0.05163 / -0.06081 | +0.11811 / -0.02372 | +0.05333 / -0.07392 | +0.12692 / -0.01905 |
| Base, small attention | +0.10916 / +0.05608 | +0.04243 / -0.06335 | +0.02376 / -0.03583 | +0.09095 / +0.01034 | +0.04012 / -0.00749 | +0.11129 / +0.01905 |
| Base, small signed | +0.12465 / +0.03650 | +0.03547 / -0.00805 | +0.01286 / +0.00811 | +0.10568 / +0.04178 | +0.08012 / -0.01709 | +0.09704 / +0.05237 |
| Base, large original | +0.10211 / +0.03580 | +0.09588 / -0.02720 | +0.06312 / -0.02640 | +0.10495 / +0.03012 | +0.04479 / -0.05741 | +0.09566 / +0.05217 |
| Base, large attention | +0.05473 / +0.04178 | +0.08313 / -0.02453 | +0.04260 / -0.04215 | +0.11538 / +0.03376 | +0.01288 / -0.04947 | +0.05884 / +0.00222 |
| Base, large signed | +0.11575 / +0.05286 | +0.06910 / +0.02264 | +0.00394 / -0.03875 | +0.11160 / +0.04071 | -0.00095 / -0.05936 | +0.06977 / +0.02556 |
| Repeat, small original | +0.11377 / +0.06239 | +0.06080 / -0.10613 | +0.07513 / -0.02662 | +0.13364 / -0.01445 | +0.05288 / -0.00269 | +0.09783 / +0.00502 |
| Repeat, small attention | +0.09650 / +0.07356 | +0.06071 / -0.05752 | +0.04422 / -0.09066 | +0.12529 / +0.03474 | +0.06970 / -0.00506 | +0.10586 / +0.02345 |
| Repeat, small signed | +0.11446 / +0.07390 | +0.08363 / -0.00220 | +0.06432 / -0.02643 | +0.07779 / +0.05209 | +0.06617 / -0.03832 | +0.11494 / +0.04032 |
| Repeat, large original | +0.08247 / +0.00881 | +0.07261 / -0.01003 | +0.03310 / -0.03174 | +0.13080 / +0.02325 | +0.05822 / -0.04761 | +0.13552 / +0.05284 |
| Repeat, large attention | +0.11308 / +0.04686 | +0.00361 / -0.00309 | +0.05537 / +0.00324 | +0.10417 / +0.04281 | +0.09233 / -0.00590 | +0.11112 / +0.04331 |
| Repeat, large signed | +0.11722 / +0.03829 | +0.06419 / -0.04350 | +0.03255 / +0.00268 | +0.05472 / -0.00449 | +0.06043 / +0.00508 | +0.07806 / +0.03107 |
| Expand, small original | +0.09293 / -0.03364 | +0.09089 / -0.03950 | +0.04103 / -0.02511 | +0.11041 / -0.00217 | +0.06961 / -0.06974 | +0.12308 / +0.00749 |
| Expand, small attention | +0.09390 / +0.05441 | +0.08746 / -0.02623 | +0.11522 / -0.00739 | +0.11152 / +0.00881 | +0.05072 / -0.02549 | +0.10055 / +0.04287 |
| Expand, small signed | +0.10373 / +0.04916 | +0.05667 / -0.01695 | +0.04238 / -0.03284 | +0.11138 / +0.05837 | +0.05092 / -0.02556 | +0.10044 / +0.02237 |
| Expand, large original | +0.08778 / +0.02280 | +0.07008 / -0.03286 | +0.06399 / -0.02633 | +0.10351 / +0.01873 | +0.02695 / -0.03432 | +0.12783 / +0.03442 |
| Expand, large attention | +0.12791 / +0.09167 | +0.06656 / +0.02361 | +0.00264 / +0.00667 | +0.11051 / +0.03643 | +0.06724 / -0.00595 | +0.09296 / +0.05971 |
| Expand, large signed | +0.12265 / +0.07121 | +0.04707 / -0.01249 | +0.07906 / +0.01480 | +0.00537 / -0.07057 | +0.04101 / -0.05300 | +0.09351 / +0.06970 |

</details>

<details>
<summary>Goal and feedback checks in the last ten seconds</summary>

Benefit subtracts the score under center feedback on that same task.

| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39925 | +0.37103 | +0.11465 |
| Base, small original | +0.88188 | +0.57069 | +0.97970 | +0.42484 | +0.39537 | +0.13301 |
| Base, small attention | +0.90857 | +0.58911 | +1.03456 | +0.47736 | +0.41454 | +0.14478 |
| Base, small signed | +0.90087 | +0.59789 | +1.03479 | +0.44723 | +0.43126 | +0.14981 |
| Base, large original | +0.88023 | +0.54819 | +0.95315 | +0.41177 | +0.38061 | +0.10166 |
| Base, large attention | +0.89670 | +0.55723 | +0.98348 | +0.44054 | +0.39326 | +0.11440 |
| Base, large signed | +0.88971 | +0.56372 | +0.98222 | +0.44701 | +0.38290 | +0.11164 |
| Repeat, small original | +0.89465 | +0.59949 | +1.02471 | +0.45561 | +0.41184 | +0.13738 |
| Repeat, small attention | +0.89688 | +0.60575 | +1.03696 | +0.46553 | +0.40246 | +0.13088 |
| Repeat, small signed | +0.90837 | +0.63464 | +1.08121 | +0.46841 | +0.39233 | +0.11743 |
| Repeat, large original | +0.88404 | +0.59025 | +1.00072 | +0.44483 | +0.40940 | +0.13395 |
| Repeat, large attention | +0.90427 | +0.62223 | +1.05822 | +0.47451 | +0.40249 | +0.12898 |
| Repeat, large signed | +0.90589 | +0.59553 | +1.03769 | +0.49472 | +0.40380 | +0.12683 |
| Expand, small original | +0.89008 | +0.58907 | +1.00995 | +0.46402 | +0.36888 | +0.09208 |
| Expand, small attention | +0.91515 | +0.61339 | +1.06408 | +0.47541 | +0.40690 | +0.13062 |
| Expand, small signed | +0.91276 | +0.61523 | +1.06381 | +0.48298 | +0.40876 | +0.12602 |
| Expand, large original | +0.89879 | +0.61031 | +1.04283 | +0.45416 | +0.40238 | +0.12886 |
| Expand, large attention | +0.90751 | +0.61042 | +1.05224 | +0.48198 | +0.43107 | +0.15692 |
| Expand, large signed | +0.90353 | +0.62369 | +1.07418 | +0.47246 | +0.43137 | +0.15437 |

</details>

<details>
<summary>Ordinary reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Base, small original | +0.59378 | +0.21518 | -0.82859 | -0.02380 | +0.68491 | -0.53765 | +0.52396 |
| Base, small attention | +0.64626 | +0.20175 | -0.83762 | -0.10087 | +0.67730 | -0.52594 | +0.42646 |
| Base, small signed | +0.65499 | +0.19456 | -0.83448 | -0.07321 | +0.65362 | -0.53806 | +0.47437 |
| Base, large original | +0.62357 | +0.23409 | -0.83308 | -0.02907 | +0.66512 | -0.55173 | +0.48203 |
| Base, large attention | +0.61567 | +0.19787 | -0.82723 | -0.10892 | +0.65931 | -0.52690 | +0.41901 |
| Base, large signed | +0.60831 | +0.20250 | -0.83270 | -0.11602 | +0.65740 | -0.54871 | +0.45995 |
| Repeat, small original | +0.64020 | +0.21962 | -0.83412 | -0.04693 | +0.68101 | -0.53175 | +0.49501 |
| Repeat, small attention | +0.65657 | +0.16654 | -0.83203 | -0.05543 | +0.68567 | -0.50806 | +0.47273 |
| Repeat, small signed | +0.68910 | +0.18502 | -0.83525 | -0.09436 | +0.67187 | -0.53962 | +0.53143 |
| Repeat, large original | +0.62275 | +0.25269 | -0.83291 | -0.05902 | +0.67787 | -0.53386 | +0.47063 |
| Repeat, large attention | +0.66688 | +0.23864 | -0.83058 | -0.09944 | +0.65040 | -0.53630 | +0.47002 |
| Repeat, large signed | +0.60608 | +0.23055 | -0.82358 | -0.08506 | +0.61687 | -0.52054 | +0.45071 |
| Expand, small original | +0.62483 | +0.20801 | -0.83191 | -0.06368 | +0.69330 | -0.53875 | +0.52412 |
| Expand, small attention | +0.63156 | +0.22330 | -0.82915 | -0.00776 | +0.66569 | -0.52932 | +0.49828 |
| Expand, small signed | +0.65515 | +0.14657 | -0.82209 | -0.04584 | +0.69043 | -0.54461 | +0.46349 |
| Expand, large original | +0.62005 | +0.24700 | -0.82308 | -0.11491 | +0.67118 | -0.52579 | +0.48571 |
| Expand, large attention | +0.63856 | +0.18978 | -0.83128 | -0.08004 | +0.67302 | -0.54203 | +0.49778 |
| Expand, large signed | +0.57931 | +0.23115 | -0.83212 | -0.11770 | +0.66073 | -0.52412 | +0.45619 |

</details>

<details>
<summary>40 ms reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12612 | +0.49330 | -0.53267 | +0.39439 |
| Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Base, small original | +0.07050 | +0.13374 | -0.82812 | -0.20380 | +0.60421 | -0.53806 | +0.39800 |
| Base, small attention | +0.39557 | +0.14359 | -0.82723 | -0.20386 | +0.63297 | -0.54363 | +0.37786 |
| Base, small signed | +0.44913 | +0.18128 | -0.82756 | -0.18503 | +0.63712 | -0.53653 | +0.41413 |
| Base, large original | +0.29044 | +0.18961 | -0.82850 | -0.15178 | +0.59829 | -0.52430 | +0.43452 |
| Base, large attention | +0.41396 | +0.14411 | -0.82787 | -0.21918 | +0.62486 | -0.54425 | +0.36357 |
| Base, large signed | +0.47777 | +0.19168 | -0.82930 | -0.22297 | +0.61245 | -0.54537 | +0.36667 |
| Repeat, small original | +0.18010 | +0.19914 | -0.82894 | -0.13409 | +0.61935 | -0.54462 | +0.41284 |
| Repeat, small attention | +0.38662 | +0.12204 | -0.82968 | -0.19762 | +0.64067 | -0.53214 | +0.38504 |
| Repeat, small signed | +0.46023 | +0.14359 | -0.82540 | -0.20340 | +0.65612 | -0.54302 | +0.42779 |
| Repeat, large original | +0.31903 | +0.19349 | -0.81998 | -0.17145 | +0.62626 | -0.54218 | +0.38959 |
| Repeat, large attention | +0.44720 | +0.18236 | -0.82903 | -0.22353 | +0.63276 | -0.53613 | +0.47477 |
| Repeat, large signed | +0.42973 | +0.20780 | -0.82270 | -0.18641 | +0.61731 | -0.52328 | +0.31153 |
| Expand, small original | +0.12548 | +0.17545 | -0.82777 | -0.18731 | +0.60563 | -0.55344 | +0.47217 |
| Expand, small attention | +0.41198 | +0.17170 | -0.83239 | -0.16743 | +0.62616 | -0.54305 | +0.38783 |
| Expand, small signed | +0.44242 | +0.14837 | -0.82816 | -0.19369 | +0.64469 | -0.54457 | +0.39458 |
| Expand, large original | +0.32378 | +0.18886 | -0.82719 | -0.19277 | +0.62007 | -0.54489 | +0.41167 |
| Expand, large attention | +0.48522 | +0.20181 | -0.82334 | -0.20969 | +0.64302 | -0.53214 | +0.48262 |
| Expand, large signed | +0.42189 | +0.15200 | -0.83452 | -0.16649 | +0.62074 | -0.53993 | +0.36925 |

</details>

<details>
<summary>GPU costs and training loss</summary>

Measured on NVIDIA GeForce RTX 4080 SUPER with PyTorch 2.13.0+cu130 and CUDA 13.0.
Seconds are medians, memory is the maximum peak allocation and
losses average the first and final 1,024 updates across six fits.
Loss is measured on the examples in training and cannot determine
the controller's reward on another mechanism.

| Recipe and model | Weights | Setup s | Train s | Peak MiB | First loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base, small original | 4,058 | 0.197 | 4.335 | 165.4 | 0.210680 | 0.150732 |
| Base, small attention | 4,073 | 0.237 | 8.092 | 167.8 | 0.186518 | 0.135632 |
| Base, small signed | 4,073 | 0.266 | 8.076 | 167.8 | 0.177265 | 0.132380 |
| Base, large original | 277,818 | 0.273 | 6.515 | 226.6 | 0.213141 | 0.143767 |
| Base, large attention | 276,602 | 0.304 | 10.283 | 232.5 | 0.181787 | 0.130639 |
| Base, large signed | 276,602 | 0.255 | 10.265 | 232.5 | 0.171702 | 0.127245 |
| Repeat, small original | 4,058 | 0.537 | 7.678 | 381.8 | 0.202842 | 0.145633 |
| Repeat, small attention | 4,073 | 0.455 | 23.805 | 402.6 | 0.181599 | 0.132602 |
| Repeat, small signed | 4,073 | 0.551 | 23.835 | 402.5 | 0.172526 | 0.128856 |
| Repeat, large original | 277,818 | 0.509 | 43.277 | 855.8 | 0.205533 | 0.135542 |
| Repeat, large attention | 276,602 | 0.598 | 60.226 | 888.3 | 0.177015 | 0.124317 |
| Repeat, large signed | 276,602 | 0.590 | 59.900 | 888.2 | 0.165971 | 0.120308 |
| Expand, small original | 4,058 | 1.392 | 7.690 | 1188.8 | 0.202696 | 0.145614 |
| Expand, small attention | 4,073 | 1.388 | 23.774 | 1209.6 | 0.181632 | 0.132415 |
| Expand, small signed | 4,073 | 1.404 | 23.727 | 1209.5 | 0.172380 | 0.128954 |
| Expand, large original | 277,818 | 1.384 | 43.239 | 1662.0 | 0.205714 | 0.137548 |
| Expand, large attention | 276,602 | 1.540 | 60.119 | 1695.5 | 0.175933 | 0.125679 |
| Expand, large signed | 276,602 | 1.427 | 60.378 | 1695.5 | 0.166108 | 0.121460 |

</details>

[Training and visits](./data/volume.json) · [Timings](./data/volume-times.json) ·
[Training code](../../lab/continual/attention/volume.py) ·
[Validation and selection](../../lab/continual/attention/volume_choice.py)

Regenerate with `.venv/bin/python -m lab.continual.attention.volume_choice`.
Use `--check` to compare with the saved report. For local weights and
regenerated data also add `--verify lab/.cache/r7/volume` and
`--controls lab/.cache/r7/scale`. These checks use no training or control visits.

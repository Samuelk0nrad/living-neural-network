# Do broader simulated motor dynamics transfer?

**Nominate Direction, attention for independent testing.**
The [rule](physics-protocol.md) was fixed at `36a93e9` before training.
This is a development screen on six reused training seeds (340–345)
and 24 reused starts (44000–44023). It cannot establish performance
on unseen tasks or choose an individual file for the live viewer.

| Nominee minus reference | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Fixed 8 | +0.02859 | +0.10182 | 5 / 6 | -3 / +3 / +7 | +10 / +20 / +3 | +0.01922 |
| Adaptive 8/16 | +0.02081 | +0.08484 | 6 / 6 | -9 / +1 / +4 | +9 / +23 / -1 | +0.01208 |
| Unchanged, attention | +0.01038 | +0.01429 | 5 / 4 | -6 / -19 / +0 | +0 / -2 / +0 | +0.00636 |

The original predictor has 4,058 weights. Attention and signed mixing
have 4,073 each. All GPU models use Adaptive 8/16 and plan two 80 ms
commands ahead. Compare each change with the same model trained on
unchanged data and with both [CPU references](memory.md). The 18 GPU
controls match the [earlier records](scale.md) including training data
hashes, weights, visits and timing. The 90 new fits each use 32,768
generated visits and 8,192 updates with batches of 256 command pairs.

The same random half of visits within each family, layout and delay
receives each change. The commands and goal sampling rule stay fixed.
Reaching a different state can change a sampled goal. [Tick feedback](tick-feedback.md)
uses the mean reward over four physics ticks with unchanged sensor inputs.

Higher reward is better. Each mean weights the seven bodies equally.
Each fit has four starts per body per timing. A visit lasts 20 seconds,
with 250 decisions and 5,000 proposals. Fits count wins out of six
with ordinary motors and with 40 ms delay, in order. Failure triples
give planar crashes, cart falls and quad crashes. Positive changes
in failures are worse.

## Which changes helped across predictors?

Each row subtracts the matching GPU control, then averages over the
three predictors. Fits count positive changes among the six seeds
after averaging predictors within each seed. Both higher counts
predictors with higher means at both timings out of three.
These summaries reuse the same starts. They describe the effects
of the intervention and have no vote in selection.

| Change | Ordinary | 40 ms | Fits | Both higher |
| --- | ---: | ---: | --- | ---: |
| Direction | +0.00387 | +0.00868 | 2 / 3 | 2/3 |
| Response | -0.01919 | -0.05027 | 1 / 0 | 0/3 |
| Direction + response | -0.01439 | -0.04245 | 1 / 0 | 0/3 |
| Tick feedback | -0.00374 | -0.00153 | 3 / 3 | 0/3 |
| All three | -0.02093 | -0.04618 | 1 / 0 | 0/3 |
| Add direction to response | +0.00481 | +0.00782 | 4 / 3 | 2/3 |
| Add response to direction | -0.01826 | -0.05112 | 1 / 0 | 0/3 |
| Add tick feedback to both | -0.00654 | -0.00373 | 1 / 4 | 0/3 |

<details>
<summary>Change by body, averaged across both timings and all three predictors</summary>

| Change | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direction | -0.00849 | +0.01482 | +0.00024 | +0.02768 | -0.00306 | -0.00162 | +0.01435 |
| Response | -0.15692 | +0.00386 | +0.00002 | -0.05941 | -0.03481 | -0.00362 | +0.00774 |
| Direction + response | -0.12859 | +0.00062 | +0.00068 | -0.04191 | -0.03119 | -0.00833 | +0.00980 |
| Tick feedback | +0.00308 | -0.00480 | +0.00149 | +0.00353 | -0.00427 | -0.00035 | -0.01714 |
| All three | -0.13870 | +0.00016 | -0.00049 | -0.04060 | -0.02502 | -0.00581 | -0.02442 |
| Add direction to response | +0.02832 | -0.00324 | +0.00066 | +0.01750 | +0.00362 | -0.00472 | +0.00206 |
| Add response to direction | -0.12011 | -0.01420 | +0.00044 | -0.06958 | -0.02813 | -0.00672 | -0.00455 |
| Add tick feedback to both | -0.01011 | -0.00046 | -0.00116 | +0.00131 | +0.00617 | +0.00253 | -0.03422 |

</details>

Direction changes force geometry and adds hidden rotation together.
Response changes drag and drive strength together. The final row
isolates reward timing after both changes to dynamics. We lack the
two cases pairing reward timing with just one dynamics change.

## Which settings qualified?

Of 15 interventions, **2** raised both means against all three controls.
Of those, **2** also won at least four of six pairs at each timing.
**2** also kept a positive combined gain after omitting any one body.
All three requirements apply separately to each reference.

The minimum is the lowest mean gain across both timings and the six
remaining bodies. Losses flag ordinary bodies and goal checks where
the mean fell and at least five fits lost. Count those losses across
the three comparisons, then count increases in ordinary failure types.
Prefer lower counts in that order, then the largest worst timing gain
across the three comparisons, then the case key. Use unrounded values.

| Qualified setting in order | Losses | Increased failure types | Worst timing gain |
| --- | ---: | ---: | ---: |
| Direction, attention | 3 | 4 | +0.01038 |
| Direction, signed | 4 | 6 | +0.00277 |

### Changes from the same GPU model on unchanged data

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Direction, original | -0.00648 | +0.00896 | 2 / 5 | -1 / +8 / +6 | -5 / -14 / +3 | -0.00076 | Telescoping arm | None |
| Direction, attention | +0.01038 | +0.01429 | 5 / 4 | -6 / -19 / +0 | +0 / -2 / +0 | +0.00636 | Cart and pole | Telescoping arm, Ring feedback benefit, After reversal |
| Direction, signed | +0.00772 | +0.00277 | 4 / 4 | +2 / +0 / +0 | +8 / -8 / +2 | +0.00103 | Reaching arm | Moving, Moving benefit |
| Response, original | -0.04925 | -0.04981 | 0 / 0 | +7 / +31 / -3 | -4 / +11 / -4 | -0.05992 | Rover | Telescoping arm, Cart and pole, Tracker, Rover, Ring, Ring feedback benefit, After reversal, Moving benefit |
| Response, attention | -0.01095 | -0.04186 | 2 / 0 | +7 / +10 / +7 | -5 / +8 / +2 | -0.03530 | Rover | Telescoping arm, Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| Response, signed | +0.00262 | -0.05913 | 3 / 0 | -2 / +9 / -2 | +5 / +11 / +4 | -0.03503 | Reaching arm | Telescoping arm, Ring, Ring feedback benefit |
| Direction + response, original | -0.03480 | -0.04750 | 0 / 0 | +4 / +23 / +2 | +3 / +1 / +0 | -0.04816 | Rover | Telescoping arm, Cart and pole, Tracker, Ring feedback benefit, Moving, Moving benefit |
| Direction + response, attention | -0.00560 | -0.02971 | 3 / 1 | +1 / +2 / +0 | -6 / +6 / +1 | -0.02564 | Rover | Telescoping arm, Tracker, Ring, Ring feedback benefit, After reversal |
| Direction + response, signed | -0.00277 | -0.05013 | 3 / 1 | +5 / +6 / -1 | +2 / +14 / +3 | -0.03057 | Planar drone | Ring, Ring feedback benefit, After reversal, Moving, Moving benefit |
| Tick feedback, original | -0.00165 | +0.00973 | 3 / 3 | +1 / +2 / +2 | -1 / -6 / +4 | +0.00318 | Rover | Moving, Moving benefit |
| Tick feedback, attention | -0.01110 | -0.00199 | 2 / 3 | -4 / -7 / +8 | -5 / -4 / -1 | -0.01017 | Cart and pole | Telescoping arm, Ring feedback benefit, After reversal |
| Tick feedback, signed | +0.00154 | -0.01234 | 4 / 1 | +12 / +6 / -2 | +4 / -2 / +3 | -0.00878 | Reaching arm | Ring, Ring feedback benefit |
| All three, original | -0.03554 | -0.05553 | 0 / 0 | -5 / +25 / +0 | -2 / +0 / +3 | -0.05407 | Quadcopter | Telescoping arm, Cart and pole, Tracker, Ring, Ring feedback benefit, Moving |
| All three, attention | -0.02091 | -0.04208 | 0 / 0 | -4 / +0 / +5 | -5 / +3 / -1 | -0.03671 | Planar drone | Telescoping arm, Quadcopter, Ring feedback benefit, After reversal, Moving benefit |
| All three, signed | -0.00633 | -0.04093 | 2 / 1 | +4 / +11 / +2 | +0 / +8 / +8 | -0.03087 | Reaching arm | Telescoping arm, Ring, Ring feedback benefit, Moving |

<details>
<summary>Changes from CPU Fixed 8</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Direction, original | +0.03180 | +0.04810 | 6 / 5 | -1 / +15 / +13 | +0 / +9 / +4 | +0.01467 | Telescoping arm | Moving benefit |
| Direction, attention | +0.02859 | +0.10182 | 5 / 6 | -3 / +3 / +7 | +10 / +20 / +3 | +0.01922 | Telescoping arm | None |
| Direction, signed | +0.03228 | +0.11278 | 5 / 6 | +3 / +15 / +8 | +13 / +10 / +4 | +0.02036 | Telescoping arm | Moving, Moving benefit |
| Response, original | -0.01097 | -0.01068 | 4 / 2 | +7 / +38 / +4 | +1 / +34 / -3 | -0.02368 | Rover | Cart and pole, Quadcopter, Moving, Moving benefit |
| Response, attention | +0.00726 | +0.04568 | 3 / 5 | +10 / +32 / +14 | +5 / +30 / +5 | -0.00766 | Telescoping arm | Cart and pole, Quadcopter |
| Response, signed | +0.02718 | +0.05087 | 5 / 5 | -1 / +24 / +6 | +10 / +29 / +6 | +0.00010 | Telescoping arm | None |
| Direction + response, original | +0.00347 | -0.00837 | 4 / 2 | +4 / +30 / +9 | +8 / +24 / +1 | -0.01192 | Rover | Cart and pole, Moving, Moving benefit |
| Direction + response, attention | +0.01262 | +0.05782 | 5 / 6 | +4 / +24 / +7 | +4 / +28 / +4 | -0.00134 | Telescoping arm | Cart and pole |
| Direction + response, signed | +0.02180 | +0.05987 | 4 / 5 | +6 / +21 / +7 | +7 / +32 / +5 | -0.00051 | Telescoping arm | Cart and pole, Quadcopter, Moving |
| Tick feedback, original | +0.03662 | +0.04887 | 5 / 6 | +1 / +9 / +9 | +4 / +17 / +5 | +0.01906 | Telescoping arm | None |
| Tick feedback, attention | +0.00711 | +0.08554 | 3 / 6 | -1 / +15 / +15 | +5 / +18 / +2 | -0.00819 | Telescoping arm | None |
| Tick feedback, signed | +0.02610 | +0.09766 | 5 / 6 | +13 / +21 / +6 | +9 / +16 / +5 | +0.00641 | Telescoping arm | Moving benefit |
| All three, original | +0.00274 | -0.01640 | 5 / 2 | -5 / +32 / +7 | +3 / +23 / +4 | -0.01619 | Tracker | Cart and pole |
| All three, attention | -0.00270 | +0.04545 | 3 / 6 | -1 / +22 / +12 | +5 / +25 / +2 | -0.01594 | Telescoping arm | Cart and pole, Quadcopter, Rover, Moving benefit |
| All three, signed | +0.01823 | +0.06907 | 2 / 6 | +5 / +26 / +10 | +5 / +26 / +10 | +0.00276 | Telescoping arm | Cart and pole, Quadcopter, Moving, Moving benefit |

</details>

<details>
<summary>Changes from CPU Adaptive 8/16</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Direction, original | +0.02402 | +0.03111 | 6 / 5 | -7 / +13 / +10 | -1 / +12 / +0 | +0.00753 | Telescoping arm | None |
| Direction, attention | +0.02081 | +0.08484 | 6 / 6 | -9 / +1 / +4 | +9 / +23 / -1 | +0.01208 | Telescoping arm | None |
| Direction, signed | +0.02450 | +0.09579 | 6 / 6 | -3 / +13 / +5 | +12 / +13 / +0 | +0.01323 | Telescoping arm | None |
| Response, original | -0.01875 | -0.02767 | 2 / 2 | +1 / +36 / +1 | +0 / +37 / -7 | -0.03615 | Rover | Cart and pole, After reversal |
| Response, attention | -0.00052 | +0.02869 | 4 / 4 | +4 / +30 / +11 | +4 / +33 / +1 | -0.01479 | Telescoping arm | Cart and pole |
| Response, signed | +0.01940 | +0.03388 | 4 / 4 | -7 / +22 / +3 | +9 / +32 / +2 | -0.00704 | Telescoping arm | None |
| Direction + response, original | -0.00431 | -0.02536 | 2 / 2 | -2 / +28 / +6 | +7 / +27 / -3 | -0.02439 | Rover | Cart and pole, After reversal |
| Direction + response, attention | +0.00484 | +0.04084 | 4 / 6 | -2 / +22 / +4 | +3 / +31 / +0 | -0.00848 | Telescoping arm | Cart and pole |
| Direction + response, signed | +0.01402 | +0.04289 | 3 / 5 | +0 / +19 / +4 | +6 / +35 / +1 | -0.00765 | Telescoping arm | Cart and pole |
| Tick feedback, original | +0.02885 | +0.03188 | 5 / 5 | -5 / +7 / +6 | +3 / +20 / +1 | +0.01192 | Telescoping arm | Cart and pole |
| Tick feedback, attention | -0.00067 | +0.06856 | 2 / 6 | -7 / +13 / +12 | +4 / +21 / -2 | -0.01532 | Telescoping arm | None |
| Tick feedback, signed | +0.01832 | +0.08068 | 5 / 6 | +7 / +19 / +3 | +8 / +19 / +1 | -0.00073 | Telescoping arm | None |
| All three, original | -0.00504 | -0.03339 | 3 / 2 | -11 / +30 / +4 | +2 / +26 / +0 | -0.02982 | Tracker | Cart and pole, Moving |
| All three, attention | -0.01048 | +0.02847 | 1 / 4 | -7 / +20 / +9 | +4 / +28 / -2 | -0.02308 | Telescoping arm | Cart and pole, Quadcopter |
| All three, signed | +0.01046 | +0.05209 | 4 / 5 | -1 / +24 / +7 | +4 / +29 / +6 | -0.00438 | Telescoping arm | Cart and pole, Quadcopter |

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
| Unchanged, original | +0.08968 | -0.05193 | 294 / 242 / 247 | 296 / 284 / 252 | 4.335 |
| Unchanged, attention | +0.06962 | -0.00353 | 297 / 257 / 247 | 301 / 283 / 254 | 8.092 |
| Unchanged, signed | +0.07597 | +0.01893 | 295 / 250 / 248 | 296 / 279 / 253 | 8.076 |
| Direction, original | +0.08321 | -0.04297 | 293 / 250 / 253 | 291 / 270 / 255 | 4.346 |
| Direction, attention | +0.08000 | +0.01076 | 291 / 238 / 247 | 301 / 281 / 254 | 8.096 |
| Direction, signed | +0.08369 | +0.02171 | 297 / 250 / 248 | 304 / 271 / 255 | 8.080 |
| Response, original | +0.04044 | -0.10175 | 301 / 273 / 244 | 292 / 295 / 248 | 4.342 |
| Response, attention | +0.05867 | -0.04539 | 304 / 267 / 254 | 296 / 291 / 256 | 8.099 |
| Response, signed | +0.07859 | -0.04020 | 293 / 259 / 246 | 301 / 290 / 257 | 8.083 |
| Direction + response, original | +0.05488 | -0.09944 | 298 / 265 / 249 | 299 / 285 / 252 | 4.346 |
| Direction + response, attention | +0.06402 | -0.03324 | 298 / 259 / 247 | 295 / 289 / 255 | 8.097 |
| Direction + response, signed | +0.07320 | -0.03119 | 300 / 256 / 247 | 298 / 293 / 256 | 8.081 |
| Tick feedback, original | +0.08803 | -0.04220 | 295 / 244 / 249 | 295 / 278 / 256 | 4.347 |
| Tick feedback, attention | +0.05852 | -0.00553 | 293 / 250 / 255 | 296 / 279 / 253 | 8.099 |
| Tick feedback, signed | +0.07751 | +0.00659 | 307 / 256 / 246 | 300 / 277 / 256 | 8.080 |
| All three, original | +0.05414 | -0.10747 | 289 / 267 / 247 | 294 / 284 / 255 | 4.344 |
| All three, attention | +0.04871 | -0.04561 | 293 / 257 / 252 | 296 / 286 / 253 | 8.095 |
| All three, signed | +0.06964 | -0.02199 | 299 / 261 / 250 | 296 / 287 / 261 | 8.082 |

<details>
<summary>All six fits</summary>

| Ordinary / 40 ms | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.13010 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Unchanged, original | +0.14769 / -0.03837 | +0.04043 / -0.09573 | +0.05163 / -0.06081 | +0.11811 / -0.02372 | +0.05333 / -0.07392 | +0.12692 / -0.01905 |
| Unchanged, attention | +0.10916 / +0.05608 | +0.04243 / -0.06335 | +0.02376 / -0.03583 | +0.09095 / +0.01034 | +0.04012 / -0.00749 | +0.11129 / +0.01905 |
| Unchanged, signed | +0.12465 / +0.03650 | +0.03547 / -0.00805 | +0.01286 / +0.00811 | +0.10568 / +0.04178 | +0.08012 / -0.01709 | +0.09704 / +0.05237 |
| Direction, original | +0.11944 / -0.01226 | +0.06566 / -0.06819 | +0.04380 / -0.09649 | +0.11988 / -0.00363 | +0.05240 / -0.06893 | +0.09805 / -0.00832 |
| Direction, attention | +0.09485 / +0.02378 | +0.07303 / -0.01344 | +0.02707 / -0.02766 | +0.10211 / +0.04506 | +0.05750 / -0.01278 | +0.12545 / +0.04957 |
| Direction, signed | +0.13505 / +0.04151 | +0.07448 / +0.02382 | +0.00710 / -0.00924 | +0.12607 / +0.04317 | +0.05668 / -0.02428 | +0.10274 / +0.05527 |
| Response, original | +0.04112 / -0.07154 | -0.05160 / -0.17787 | +0.04579 / -0.13238 | +0.08615 / -0.07362 | +0.04689 / -0.13169 | +0.07426 / -0.02339 |
| Response, attention | +0.08869 / -0.06257 | +0.00234 / -0.06595 | +0.04441 / -0.06997 | +0.10953 / -0.01060 | +0.00942 / -0.08080 | +0.09759 / +0.01755 |
| Response, signed | +0.13248 / +0.00499 | +0.09608 / -0.09647 | +0.00843 / -0.06497 | +0.08342 / +0.02180 | +0.03537 / -0.11168 | +0.11574 / +0.00514 |
| Direction + response, original | +0.08657 / -0.07731 | +0.02646 / -0.12892 | +0.03106 / -0.11079 | +0.07712 / -0.07714 | +0.04319 / -0.14924 | +0.06488 / -0.05322 |
| Direction + response, attention | +0.11176 / +0.00881 | +0.02090 / -0.03178 | +0.02440 / -0.06532 | +0.09611 / -0.05542 | +0.03984 / -0.06121 | +0.09114 / +0.00546 |
| Direction + response, signed | +0.08985 / +0.04494 | +0.04473 / -0.05812 | +0.06508 / -0.07718 | +0.08513 / +0.00663 | +0.03643 / -0.11644 | +0.11802 / +0.01301 |
| Tick feedback, original | +0.15294 / -0.04341 | +0.02137 / -0.11360 | +0.06103 / -0.02966 | +0.10266 / -0.02794 | +0.07064 / -0.03811 | +0.11955 / -0.00049 |
| Tick feedback, attention | +0.06393 / +0.02852 | +0.01071 / -0.05161 | -0.00833 / -0.05113 | +0.07345 / +0.03585 | +0.07145 / -0.02303 | +0.13989 / +0.02824 |
| Tick feedback, signed | +0.12478 / +0.03435 | +0.04419 / +0.00293 | +0.04757 / -0.03623 | +0.09058 / +0.01795 | +0.05716 / -0.02406 | +0.10076 / +0.04462 |
| All three, original | +0.10342 / -0.08598 | -0.00765 / -0.16728 | +0.02664 / -0.12253 | +0.08049 / -0.07751 | +0.04362 / -0.15257 | +0.07834 / -0.03893 |
| All three, attention | +0.09344 / +0.00868 | +0.01482 / -0.08964 | -0.00866 / -0.07280 | +0.06877 / -0.03980 | +0.03963 / -0.07017 | +0.08427 / -0.00995 |
| All three, signed | +0.09325 / +0.04689 | +0.05641 / -0.07152 | +0.08588 / -0.05041 | +0.06404 / +0.00791 | +0.02759 / -0.09928 | +0.09068 / +0.03446 |

</details>

<details>
<summary>Goal and feedback checks in the last ten seconds</summary>

Benefit subtracts the score under center feedback on that same task.

| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39925 | +0.37103 | +0.11465 |
| Unchanged, original | +0.88188 | +0.57069 | +0.97970 | +0.42484 | +0.39537 | +0.13301 |
| Unchanged, attention | +0.90857 | +0.58911 | +1.03456 | +0.47736 | +0.41454 | +0.14478 |
| Unchanged, signed | +0.90087 | +0.59789 | +1.03479 | +0.44723 | +0.43126 | +0.14981 |
| Direction, original | +0.87249 | +0.57335 | +0.96730 | +0.42025 | +0.40311 | +0.12851 |
| Direction, attention | +0.88822 | +0.58120 | +1.00231 | +0.42481 | +0.41506 | +0.14144 |
| Direction, signed | +0.89719 | +0.58063 | +1.01077 | +0.46660 | +0.38161 | +0.10574 |
| Response, original | +0.82415 | +0.52875 | +0.87831 | +0.38306 | +0.32947 | +0.06892 |
| Response, attention | +0.85739 | +0.56379 | +0.94221 | +0.42423 | +0.36670 | +0.09434 |
| Response, signed | +0.86997 | +0.55222 | +0.95007 | +0.45213 | +0.40547 | +0.14098 |
| Direction + response, original | +0.82385 | +0.52554 | +0.87514 | +0.37325 | +0.36775 | +0.10947 |
| Direction + response, attention | +0.86882 | +0.55783 | +0.94708 | +0.42996 | +0.40663 | +0.13547 |
| Direction + response, signed | +0.87598 | +0.54423 | +0.94302 | +0.39758 | +0.34257 | +0.08860 |
| Tick feedback, original | +0.87496 | +0.57066 | +0.96740 | +0.43321 | +0.34061 | +0.07519 |
| Tick feedback, attention | +0.90014 | +0.58135 | +1.01736 | +0.46368 | +0.40839 | +0.14521 |
| Tick feedback, signed | +0.90106 | +0.57531 | +1.01100 | +0.47201 | +0.40951 | +0.12969 |
| All three, original | +0.82373 | +0.50394 | +0.85437 | +0.39050 | +0.35967 | +0.14434 |
| All three, attention | +0.84414 | +0.56245 | +0.94083 | +0.39708 | +0.39018 | +0.13001 |
| All three, signed | +0.84891 | +0.54449 | +0.94783 | +0.42323 | +0.36018 | +0.08516 |

</details>

<details>
<summary>Ordinary reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Unchanged, original | +0.59378 | +0.21518 | -0.82859 | -0.02380 | +0.68491 | -0.53765 | +0.52396 |
| Unchanged, attention | +0.64626 | +0.20175 | -0.83762 | -0.10087 | +0.67730 | -0.52594 | +0.42646 |
| Unchanged, signed | +0.65499 | +0.19456 | -0.83448 | -0.07321 | +0.65362 | -0.53806 | +0.47437 |
| Direction, original | +0.61538 | +0.19593 | -0.83159 | -0.05380 | +0.68367 | -0.53299 | +0.50583 |
| Direction, attention | +0.61075 | +0.19255 | -0.82672 | -0.02167 | +0.68081 | -0.53425 | +0.45853 |
| Direction, signed | +0.65770 | +0.24231 | -0.83052 | -0.05372 | +0.66031 | -0.53904 | +0.44877 |
| Response, original | +0.49612 | +0.19168 | -0.83475 | -0.16747 | +0.65267 | -0.53215 | +0.47696 |
| Response, attention | +0.59457 | +0.21769 | -0.83347 | -0.13936 | +0.65915 | -0.54880 | +0.46087 |
| Response, signed | +0.61629 | +0.25528 | -0.83053 | -0.10510 | +0.67006 | -0.54535 | +0.48945 |
| Direction + response, original | +0.53700 | +0.20220 | -0.83165 | -0.13007 | +0.65885 | -0.54651 | +0.49436 |
| Direction + response, attention | +0.58500 | +0.21575 | -0.83524 | -0.10458 | +0.65021 | -0.53456 | +0.47157 |
| Direction + response, signed | +0.60351 | +0.18097 | -0.83465 | -0.10060 | +0.67154 | -0.53929 | +0.53095 |
| Tick feedback, original | +0.61015 | +0.19674 | -0.83078 | -0.04800 | +0.68344 | -0.53031 | +0.53497 |
| Tick feedback, attention | +0.63984 | +0.16606 | -0.83331 | -0.08027 | +0.66584 | -0.54151 | +0.39295 |
| Tick feedback, signed | +0.63034 | +0.20480 | -0.83647 | -0.09201 | +0.67681 | -0.52716 | +0.48622 |
| All three, original | +0.51330 | +0.20715 | -0.83029 | -0.14058 | +0.67382 | -0.52642 | +0.48203 |
| All three, attention | +0.60830 | +0.19415 | -0.83225 | -0.10585 | +0.65826 | -0.55164 | +0.37000 |
| All three, signed | +0.60533 | +0.22387 | -0.83603 | -0.11902 | +0.67318 | -0.54299 | +0.48314 |

</details>

<details>
<summary>40 ms reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12612 | +0.49330 | -0.53267 | +0.39439 |
| Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Unchanged, original | +0.07050 | +0.13374 | -0.82812 | -0.20380 | +0.60421 | -0.53806 | +0.39800 |
| Unchanged, attention | +0.39557 | +0.14359 | -0.82723 | -0.20386 | +0.63297 | -0.54363 | +0.37786 |
| Unchanged, signed | +0.44913 | +0.18128 | -0.82756 | -0.18503 | +0.63712 | -0.53653 | +0.41413 |
| Direction, original | +0.07547 | +0.14341 | -0.82852 | -0.15135 | +0.58094 | -0.53198 | +0.41124 |
| Direction, attention | +0.37909 | +0.19026 | -0.83465 | -0.18664 | +0.63714 | -0.54232 | +0.43241 |
| Direction, signed | +0.42090 | +0.19457 | -0.83020 | -0.15735 | +0.62892 | -0.54899 | +0.44411 |
| Response, original | -0.25007 | +0.12162 | -0.82447 | -0.24654 | +0.54697 | -0.53034 | +0.47060 |
| Response, attention | +0.17541 | +0.16172 | -0.82996 | -0.25275 | +0.57102 | -0.54050 | +0.39732 |
| Response, signed | +0.23641 | +0.14529 | -0.83031 | -0.23578 | +0.58141 | -0.54443 | +0.36602 |
| Direction + response, original | -0.20042 | +0.11231 | -0.82764 | -0.21836 | +0.55669 | -0.54805 | +0.42940 |
| Direction + response, attention | +0.23171 | +0.18898 | -0.81956 | -0.24025 | +0.56633 | -0.55325 | +0.39334 |
| Direction + response, signed | +0.28185 | +0.17361 | -0.83081 | -0.24815 | +0.59939 | -0.54822 | +0.35398 |
| Tick feedback, original | +0.06718 | +0.15542 | -0.82429 | -0.16991 | +0.59874 | -0.52797 | +0.40542 |
| Tick feedback, attention | +0.41452 | +0.11752 | -0.82359 | -0.19406 | +0.61747 | -0.54682 | +0.37629 |
| Tick feedback, signed | +0.46666 | +0.20075 | -0.82626 | -0.18513 | +0.62222 | -0.54817 | +0.31609 |
| All three, original | -0.21911 | +0.11054 | -0.83059 | -0.21417 | +0.56114 | -0.53793 | +0.37783 |
| All three, attention | +0.18989 | +0.14366 | -0.83303 | -0.23332 | +0.56864 | -0.54098 | +0.38585 |
| All three, signed | +0.28031 | +0.19168 | -0.82434 | -0.22122 | +0.60499 | -0.55476 | +0.36940 |

</details>

[Saved visits, training and times](./data/physics.json) ·
[Generated worlds](../../lab/continual/attention/physics.py) ·
[Validation and selection](../../lab/continual/attention/physics_choice.py)

Regenerate with `.venv/bin/python -m lab.continual.attention.physics_choice`.
Add `--check` to compare against this report. For local weights and
regenerated training data also add `--verify lab/.cache/r7/physics`
and `--controls lab/.cache/r7/scale`. These checks use no training
or controller rollouts.

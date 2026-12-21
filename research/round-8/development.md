# Can full action sets improve control? · Development

**All pairs · small attention** advances to the independent test.
0 of 36 methods passed all four comparisons.
The independent test is exploratory. The nominee cannot be promoted.

The [registered plan](protocol.md) at `cc6494a` fixed the score,
selection rule and budgets. No single weight file is selected here.
The [earlier GPU study](../round-7/scale.md) supplies the original
training controls. Zero uses the same full action sets as each
new loss but measures each candidate against zero drive. Both
controllers can choose nonzero commands. The CPU references share
the same weights with different amounts of feedback.

## Chosen recipe against all four references

Fits ahead counts wins out of six at ordinary timing and at 40 ms.
Worst omission is the smallest change in combined reward after
removing one of the seven bodies. Failures count planar crashes,
cart falls and quad crashes, including repeats. Losses flag checks
where at least five fits and the average got worse.

| Reference | Ordinary | 40 ms | Fits ahead | Worst omission | Extra failures | With delay | Losses | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Original training | +0.01952 | -0.00054 | 4 / 2 | -0.00073 | -1 / -12 / -2 | -1 / -3 / -5 | reversal | No |
| Same menus vs zero | +0.01602 | +0.00575 | 5 / 4 | +0.00260 | -1 / -3 / 3 | 0 / 1 / -5 | raw_drone, tracker, ring | Yes |
| Fixed 8 (CPU) | +0.03773 | +0.08699 | 6 / 6 | +0.01484 | 2 / 10 / 5 | 9 / 19 / -2 | None | Yes |
| Adaptive 8/16 (CPU) | +0.02996 | +0.07001 | 5 / 6 | +0.00771 | -4 / 8 / 2 | 8 / 22 / -6 | cartpole | Yes |

## Which part of the change helped?

Changes are in mean reward. For each of six seeds, first average
over the nine predictors. Both counts the predictors with a positive
average at both timings. Failure changes sum over predictors.
Comparing Effects with All pairs isolates centered movement error.

| Method | Against | Ordinary | 40 ms | Fits ahead | Both | Extra ordinary failures |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Zero | Original training | -0.01083 | -0.01965 | 0 / 0 | 0/9 | 20 / 11 / -18 |
| All pairs | Original training | -0.00898 | -0.02029 | 1 / 0 | 1/9 | 23 / -26 / -12 |
| All pairs | Zero | +0.00185 | -0.00065 | 3 / 3 | 3/9 | 3 / -37 / 6 |
| Soft ranking | Original training | -0.00813 | -0.01260 | 1 / 1 | 0/9 | -6 / -25 / -8 |
| Soft ranking | Zero | +0.00270 | +0.00705 | 3 / 5 | 3/9 | -26 / -36 / 10 |
| Regret | Original training | -0.02594 | -0.01959 | 0 / 0 | 0/9 | -8 / 27 / -32 |
| Regret | Zero | -0.01510 | +0.00006 | 1 / 4 | 1/9 | -28 / 16 / -14 |
| Effects | Original training | -0.01449 | -0.00363 | 1 / 2 | 1/9 | 17 / 11 / -12 |
| Effects | Zero | -0.00366 | +0.01602 | 1 / 4 | 2/9 | -3 / 0 / 6 |
| Effects | All pairs | -0.00551 | +0.01666 | 1 / 5 | 3/9 | -6 / 37 / 0 |

## All 36 contenders

Rank first by failed comparisons, then consistent losses,
then increased failure categories and finally the worst mean gain.
The scores in the last four columns show changes against the
previous GPU training and against the same examples trained
with zero as the reference. Each change uses the same architecture.

| Method and predictor | Failed | Losses | Failures | Worst change | Original | Original 40 ms | Zero | Zero 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All pairs · small attention | 1 | 5 | 6 | -0.00054 | +0.01952 | -0.00054 | +0.01602 | +0.00575 |
| Effects · small attention | 2 | 6 | 6 | -0.00721 | -0.00371 | +0.00898 | -0.00721 | +0.01527 |
| Effects · medium original | 2 | 7 | 3 | +0.00497 | +0.00497 | +0.01541 | +0.03232 | +0.04778 |
| Soft ranking · medium signed | 2 | 9 | 6 | -0.00264 | -0.00264 | +0.00314 | +0.02411 | -0.00057 |
| All pairs · small signed | 2 | 10 | 8 | -0.01280 | +0.00240 | -0.01280 | +0.01347 | -0.00526 |
| Soft ranking · small original | 2 | 11 | 5 | -0.01574 | -0.01574 | -0.00520 | -0.00410 | +0.01189 |
| Effects · small signed | 3 | 2 | 7 | -0.01153 | -0.00692 | -0.01153 | +0.00414 | -0.00399 |
| Effects · large attention | 3 | 2 | 9 | -0.00666 | -0.00188 | +0.01820 | -0.00666 | +0.03138 |
| All pairs · large signed | 3 | 3 | 8 | +0.00161 | +0.00161 | +0.00467 | +0.00919 | +0.01157 |
| All pairs · medium signed | 3 | 4 | 3 | -0.00962 | -0.00632 | -0.00592 | +0.02043 | -0.00962 |
| Soft ranking · medium original | 3 | 4 | 6 | -0.02412 | -0.00272 | -0.02412 | +0.02463 | +0.00825 |
| All pairs · medium original | 3 | 5 | 9 | -0.02201 | -0.00234 | -0.02201 | +0.02501 | +0.01036 |
| Soft ranking · medium attention | 3 | 6 | 4 | -0.01605 | +0.00286 | -0.01605 | +0.00199 | +0.00394 |
| Effects · medium signed | 3 | 6 | 7 | -0.01045 | -0.01045 | +0.01249 | +0.01630 | +0.00878 |
| Effects · small original | 3 | 6 | 7 | -0.01940 | -0.01940 | +0.00524 | -0.00777 | +0.02233 |
| Soft ranking · small signed | 3 | 8 | 8 | -0.00804 | -0.00804 | +0.00179 | +0.00302 | +0.00933 |
| All pairs · small original | 3 | 10 | 12 | -0.02020 | -0.02020 | -0.00665 | -0.00856 | +0.01044 |
| Soft ranking · small attention | 3 | 11 | 6 | -0.00256 | +0.00094 | -0.00070 | -0.00256 | +0.00559 |
| Effects · large signed | 4 | 1 | 9 | -0.00895 | -0.00895 | -0.00148 | -0.00137 | +0.00543 |
| Soft ranking · large original | 4 | 5 | 7 | -0.05786 | -0.02732 | -0.05786 | -0.00508 | +0.01929 |
| Soft ranking · large attention | 4 | 5 | 9 | -0.01233 | -0.00551 | -0.01233 | -0.01029 | +0.00085 |
| Regret · medium attention | 4 | 6 | 5 | -0.02216 | +0.00047 | -0.02216 | -0.00040 | -0.00216 |
| All pairs · large original | 4 | 6 | 5 | -0.07114 | -0.04342 | -0.07114 | -0.02117 | +0.00601 |
| Regret · large original | 4 | 6 | 6 | -0.06248 | -0.03209 | -0.06248 | -0.00984 | +0.01467 |
| Soft ranking · large signed | 4 | 7 | 6 | -0.01497 | -0.01497 | -0.00206 | -0.00739 | +0.00484 |
| All pairs · large attention | 4 | 7 | 10 | -0.03231 | -0.02754 | -0.03050 | -0.03231 | -0.01732 |
| Regret · small attention | 4 | 8 | 7 | -0.02862 | -0.02512 | -0.00385 | -0.02862 | +0.00244 |
| Regret · medium original | 4 | 10 | 4 | -0.01983 | -0.01983 | -0.00992 | +0.00752 | +0.02245 |
| Regret · medium signed | 4 | 10 | 7 | -0.02686 | -0.02686 | -0.00078 | -0.00012 | -0.00448 |
| Regret · small signed | 4 | 11 | 3 | -0.03026 | -0.01796 | -0.03026 | -0.00689 | -0.02272 |
| All pairs · medium attention | 4 | 12 | 7 | -0.03773 | -0.00453 | -0.03773 | -0.00540 | -0.01774 |
| Regret · large signed | 4 | 12 | 7 | -0.04385 | -0.04385 | -0.03795 | -0.03628 | -0.03104 |
| Effects · medium attention | 4 | 12 | 8 | -0.02375 | -0.01443 | -0.02375 | -0.01530 | -0.00375 |
| Regret · small original | 4 | 14 | 5 | -0.03313 | -0.03313 | +0.01251 | -0.02150 | +0.02960 |
| Regret · large attention | 4 | 14 | 10 | -0.03982 | -0.03504 | -0.02139 | -0.03982 | -0.00821 |
| Effects · large original | 4 | 16 | 11 | -0.06962 | -0.06962 | -0.05624 | -0.04737 | +0.02091 |

## Resource cost

All GPU models use 1,835,008 simulated commands and 4,194,304 two-step
forecasts per fit. Timing is descriptive and excludes setup and data
generation. Fitting several alternatives per prefix changes how the
GPU groups the work. The original measurements come from Round 7.

| Method | Fits | Median GPU training seconds | Total GPU training seconds |
| --- | ---: | ---: | ---: |
| Original training | 54 | 8.09 | 414.6 |
| Zero | 54 | 12.66 | 648.1 |
| All pairs | 54 | 12.73 | 655.7 |
| Soft ranking | 54 | 12.75 | 662.1 |
| Regret | 54 | 12.81 | 670.1 |
| Effects | 54 | 12.90 | 661.1 |

## Every model on the same starts

Each row pools 24 visits per body at each timing. Feedback measures
how much ring reward changes when the correct feedback replaces
the wrong feedback. Moving measures performance on a moving target.

| Model | Ordinary | 40 ms | Feedback | After reversal | Moving | Failures | Delayed failures |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Fixed 8 (CPU) | +0.05141 | -0.09107 | +0.69261 | +0.26288 | +0.41456 | 294 / 235 / 240 | 291 / 261 / 251 |
| Adaptive 8/16 (CPU) | +0.05919 | -0.07408 | +0.85979 | +0.39925 | +0.37103 | 300 / 237 / 243 | 292 / 258 / 255 |
| Original training · small original | +0.08968 | -0.05193 | +0.97970 | +0.42484 | +0.39537 | 294 / 242 / 247 | 296 / 284 / 252 |
| Zero · small original | +0.07805 | -0.06902 | +0.95193 | +0.41507 | +0.36597 | 292 / 251 / 244 | 298 / 267 / 255 |
| All pairs · small original | +0.06949 | -0.05859 | +0.95327 | +0.38703 | +0.32414 | 302 / 257 / 253 | 296 / 263 / 252 |
| Soft ranking · small original | +0.07395 | -0.05713 | +0.91836 | +0.43896 | +0.35621 | 292 / 240 / 246 | 293 / 270 / 251 |
| Regret · small original | +0.05655 | -0.03942 | +0.89114 | +0.38112 | +0.37130 | 288 / 261 / 241 | 292 / 270 / 248 |
| Effects · small original | +0.07028 | -0.04669 | +0.96006 | +0.43139 | +0.37843 | 292 / 250 / 252 | 295 / 270 / 250 |
| Original training · small attention | +0.06962 | -0.00353 | +1.03456 | +0.47736 | +0.41454 | 297 / 257 / 247 | 301 / 283 / 254 |
| Zero · small attention | +0.07312 | -0.00982 | +1.00551 | +0.42455 | +0.35425 | 297 / 248 / 242 | 300 / 279 / 254 |
| All pairs · small attention | +0.08914 | -0.00407 | +0.98819 | +0.43070 | +0.40332 | 296 / 245 / 245 | 300 / 280 / 249 |
| Soft ranking · small attention | +0.07056 | -0.00423 | +0.97478 | +0.44430 | +0.35666 | 296 / 257 / 243 | 295 / 274 / 250 |
| Regret · small attention | +0.04450 | -0.00738 | +1.00533 | +0.40844 | +0.37538 | 296 / 267 / 243 | 299 / 274 / 248 |
| Effects · small attention | +0.06591 | +0.00545 | +0.99844 | +0.44432 | +0.37339 | 294 / 254 / 246 | 299 / 279 / 248 |
| Original training · small signed | +0.07597 | +0.01893 | +1.03479 | +0.44723 | +0.43126 | 295 / 250 / 248 | 296 / 279 / 253 |
| Zero · small signed | +0.06491 | +0.01140 | +0.98199 | +0.43136 | +0.39281 | 295 / 263 / 244 | 298 / 278 / 248 |
| All pairs · small signed | +0.07837 | +0.00614 | +0.99025 | +0.44256 | +0.37182 | 296 / 244 / 245 | 298 / 274 / 251 |
| Soft ranking · small signed | +0.06793 | +0.02073 | +1.00074 | +0.46432 | +0.36707 | 295 / 254 / 249 | 299 / 270 / 256 |
| Regret · small signed | +0.05801 | -0.01132 | +1.01023 | +0.43900 | +0.35965 | 294 / 262 / 240 | 295 / 281 / 249 |
| Effects · small signed | +0.06905 | +0.00741 | +1.00383 | +0.44192 | +0.39543 | 301 / 245 / 242 | 290 / 277 / 251 |
| Original training · medium original | +0.07159 | -0.04055 | +0.98428 | +0.42562 | +0.38623 | 299 / 264 / 252 | 295 / 283 / 256 |
| Zero · medium original | +0.04425 | -0.07292 | +0.93474 | +0.42323 | +0.37830 | 293 / 261 / 250 | 292 / 273 / 255 |
| All pairs · medium original | +0.06926 | -0.06256 | +0.95403 | +0.40462 | +0.38501 | 301 / 240 / 252 | 291 / 266 / 257 |
| Soft ranking · medium original | +0.06887 | -0.06466 | +0.91547 | +0.41342 | +0.42545 | 295 / 247 / 248 | 290 / 274 / 249 |
| Regret · medium original | +0.05176 | -0.05047 | +0.91122 | +0.41140 | +0.40220 | 288 / 241 / 244 | 293 / 273 / 250 |
| Effects · medium original | +0.07657 | -0.02514 | +0.96479 | +0.39977 | +0.36284 | 292 / 236 / 244 | 295 / 279 / 250 |
| Original training · medium attention | +0.06116 | +0.00194 | +1.05238 | +0.45099 | +0.41379 | 296 / 267 / 245 | 294 / 282 / 251 |
| Zero · medium attention | +0.06203 | -0.01805 | +1.01585 | +0.43582 | +0.40031 | 301 / 260 / 246 | 301 / 283 / 251 |
| All pairs · medium attention | +0.05663 | -0.03579 | +0.97626 | +0.43309 | +0.41073 | 295 / 239 / 250 | 295 / 288 / 252 |
| Soft ranking · medium attention | +0.06402 | -0.01411 | +0.98629 | +0.42369 | +0.39942 | 291 / 258 / 244 | 289 / 284 / 256 |
| Regret · medium attention | +0.06163 | -0.02021 | +0.98377 | +0.43092 | +0.41119 | 298 / 246 / 241 | 296 / 290 / 249 |
| Effects · medium attention | +0.04673 | -0.02181 | +0.98039 | +0.44015 | +0.37855 | 299 / 274 / 244 | 292 / 280 / 250 |
| Original training · medium signed | +0.07498 | -0.00596 | +1.04437 | +0.46599 | +0.43763 | 290 / 263 / 245 | 296 / 289 / 252 |
| Zero · medium signed | +0.04823 | -0.00225 | +1.00403 | +0.43965 | +0.42662 | 299 / 265 / 250 | 298 / 278 / 252 |
| All pairs · medium signed | +0.06866 | -0.01187 | +0.99376 | +0.42399 | +0.40962 | 294 / 260 / 240 | 295 / 283 / 254 |
| Soft ranking · medium signed | +0.07235 | -0.00282 | +1.00808 | +0.39778 | +0.40832 | 298 / 249 / 245 | 303 / 278 / 250 |
| Regret · medium signed | +0.04812 | -0.00674 | +1.00402 | +0.41706 | +0.41765 | 299 / 259 / 246 | 299 / 277 / 245 |
| Effects · medium signed | +0.06453 | +0.00653 | +1.03647 | +0.44306 | +0.40238 | 289 / 273 / 246 | 295 / 269 / 256 |
| Original training · large original | +0.08442 | +0.00118 | +0.95315 | +0.41177 | +0.38061 | 294 / 240 / 252 | 294 / 270 / 253 |
| Zero · large original | +0.06217 | -0.07597 | +0.94885 | +0.41165 | +0.35822 | 292 / 246 / 245 | 292 / 290 / 249 |
| All pairs · large original | +0.04100 | -0.06996 | +0.93882 | +0.40329 | +0.37904 | 290 / 265 / 242 | 286 / 273 / 251 |
| Soft ranking · large original | +0.05709 | -0.05668 | +0.92543 | +0.42866 | +0.36587 | 286 / 250 / 250 | 291 / 281 / 253 |
| Regret · large original | +0.05233 | -0.06130 | +0.92450 | +0.39460 | +0.42286 | 292 / 243 / 248 | 296 / 278 / 253 |
| Effects · large original | +0.01480 | -0.05506 | +0.96844 | +0.41749 | +0.33968 | 302 / 255 / 247 | 289 / 281 / 258 |
| Original training · large attention | +0.06126 | -0.00640 | +0.98348 | +0.44054 | +0.39326 | 290 / 260 / 243 | 300 / 288 / 255 |
| Zero · large attention | +0.06603 | -0.01958 | +0.95509 | +0.45095 | +0.40985 | 303 / 249 / 244 | 296 / 275 / 253 |
| All pairs · large attention | +0.03372 | -0.03690 | +0.98487 | +0.43501 | +0.40929 | 300 / 266 / 245 | 295 / 284 / 256 |
| Soft ranking · large attention | +0.05575 | -0.01873 | +0.98766 | +0.39190 | +0.39980 | 298 / 257 / 247 | 297 / 282 / 254 |
| Regret · large attention | +0.02622 | -0.02779 | +0.98121 | +0.40787 | +0.37731 | 295 / 274 / 247 | 301 / 286 / 250 |
| Effects · large attention | +0.05938 | +0.01180 | +0.97502 | +0.44295 | +0.43854 | 299 / 254 / 251 | 303 / 292 / 256 |
| Original training · large signed | +0.06153 | +0.00728 | +0.98222 | +0.44701 | +0.38290 | 295 / 258 / 252 | 292 / 286 / 255 |
| Zero · large signed | +0.05396 | +0.00037 | +0.99344 | +0.44467 | +0.38982 | 298 / 269 / 248 | 298 / 280 / 255 |
| All pairs · large signed | +0.06315 | +0.01194 | +0.97919 | +0.41441 | +0.37897 | 299 / 259 / 247 | 291 / 281 / 254 |
| Soft ranking · large signed | +0.04656 | +0.00521 | +0.99994 | +0.46200 | +0.39714 | 293 / 264 / 251 | 292 / 283 / 256 |
| Regret · large signed | +0.01768 | -0.03067 | +0.96735 | +0.43711 | +0.36071 | 292 / 275 / 249 | 298 / 288 / 254 |
| Effects · large signed | +0.05259 | +0.00580 | +1.01637 | +0.44331 | +0.40277 | 299 / 271 / 247 | 296 / 281 / 252 |

[Decision costs](development-decisions.md) · [Independent test](fresh.md) ·
[All new runs](data/development.json) · [Reproduction](reproduce.md)

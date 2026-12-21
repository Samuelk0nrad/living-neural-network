# Can a larger predictor or more generated worlds improve control?

**Nominate Small signed, Adaptive 8/16 for fresh testing.**
The [rule](scale-protocol.md) was locked at `7475e2d`. All 108 fits
use development seeds 340–345. Every file runs with both feedback rules
on starts 44000–44023. These reused examples cannot establish transfer
to new bodies or justify changing the [live file](checkpoint-choice.md).

Each primary mean weights seven bodies equally with four starts per fit per body.
Each 20 s visit uses 250 decisions and 5,000 proposals. Ordered pairs
of fit counts give ordinary and 40 ms wins out of six. Failure triples
give planar drone crashes, cart falls and quad crashes in that order.
Positive failure changes are worse. Selection uses unrounded values.

Fixed 8 fits reward from the latest eight outcomes. Adaptive 8/16 uses
two recent outcomes to weigh shorter and longer fits. Both plan two
80 ms commands ahead. The trained network stays frozen during a visit.

| Nominee minus control | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Fixed 8 | +0.02456 | +0.11000 | 5 / 6 | +1 / +15 / +8 | +5 / +18 / +2 | +0.01212 |
| Adaptive 8/16 | +0.01678 | +0.09302 | 5 / 6 | -5 / +13 / +5 | +4 / +21 / -2 | +0.00498 |
| Fresh signed, Adaptive 8/16 | +0.02524 | +0.03981 | 4 / 5 | -9 / +0 / +3 | -2 / -9 / -1 | +0.01852 |
| Small original, Adaptive 8/16 | -0.01371 | +0.07087 | 1 / 6 | +1 / +8 / +1 | +0 / -5 / +1 | -0.00331 |
| Small signed, Fixed 8 | +0.01545 | +0.00611 | 5 / 4 | -9 / -8 / +4 | +0 / +4 / +10 | +0.00805 |

## Did fresh data, more weights or a different way of reading history help?

Each row averages the first setting minus its matched controls.
The second column counts comparisons where both mean rewards rose.
The third counts how many of those gains also increased at least
one type of ordinary failure. Each count uses the same denominator.
The same seeds, starts and weights recur in these comparisons.
The counts describe a pattern across settings, with only six training seeds.

| Comparison | Both higher | Both higher with more failures | Ordinary | 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Fresh vs replay | 1/6 | 0/6 | -0.01430 | -0.00982 |
| Small vs fresh | 6/6 | 3/6 | +0.03551 | +0.04116 |
| Medium vs small | 1/6 | 1/6 | -0.00917 | +0.00204 |
| Large vs small | 1/6 | 1/6 | -0.00997 | +0.01216 |
| Largest vs small | 0/6 | 0/6 | -0.04458 | -0.02730 |
| Large vs medium | 2/6 | 1/6 | -0.00080 | +0.01012 |
| Largest vs large | 0/6 | 0/6 | -0.03461 | -0.03946 |
| Attention vs original | 5/12 | 3/12 | -0.00638 | +0.03374 |
| Signed vs original | 7/12 | 6/12 | -0.00222 | +0.05000 |
| Attention vs signed | 2/12 | 1/12 | -0.00416 | -0.01626 |
| Adaptive vs fixed | 15/18 | 14/18 | +0.01060 | +0.00929 |

Replay trains on 4,096 generated visits eight times. Fresh uses 32,768
visits once at the same batch size, processing the same number of
examples in a different order. Small uses the same worlds as Fresh
with eight times the batch size and eight passes.
That comparison changes batch size and examples processed together.
Small through Largest hold the examples, order and schedule fixed.

Attention retrieves sensor movements using a normalized weighted average.
Signed starts from the same weights and allows negative contributions.
Original uses the shared predictor without retrieval. Its width changes
to match the parameter count within 1%. All three see eight past commands.
A gain for a specific change requires higher reward at both timings against
its own control. The last row changes only the feedback rule at inference.

<details>
<summary>Every matched comparison, including changes in failures</summary>

| Model | Matched control | Ordinary | 40 ms | Fits | Failures | Delayed failures |
| --- | --- | ---: | ---: | --- | --- | --- |
| Fresh original, Fixed 8 | Replay original, Fixed 8 | -0.02850 | -0.01135 | 2 / 2 | +6 / +38 / +10 | +0 / +12 / -1 |
| Fresh original, Adaptive 8/16 | Replay original, Adaptive 8/16 | -0.01819 | -0.03076 | 2 / 1 | -1 / +27 / +7 | +0 / +21 / -4 |
| Fresh attention, Fixed 8 | Replay attention, Fixed 8 | -0.00578 | +0.02089 | 2 / 4 | +6 / -13 / +6 | -1 / +3 / +4 |
| Fresh attention, Adaptive 8/16 | Replay attention, Adaptive 8/16 | +0.00332 | +0.00683 | 2 / 4 | -6 / -17 / -1 | +6 / -1 / +4 |
| Fresh signed, Fixed 8 | Replay signed, Fixed 8 | -0.02680 | -0.02905 | 1 / 2 | +5 / -2 / +1 | +4 / +3 / +8 |
| Fresh signed, Adaptive 8/16 | Replay signed, Adaptive 8/16 | -0.00987 | -0.01549 | 1 / 1 | +3 / -4 / -3 | -1 / +6 / -3 |
| Small original, Fixed 8 | Fresh original, Fixed 8 | +0.06362 | +0.04315 | 6 / 5 | -5 / -51 / -11 | +0 / -3 / -3 |
| Small original, Adaptive 8/16 | Fresh original, Adaptive 8/16 | +0.04869 | +0.05291 | 6 / 6 | -5 / -22 / -3 | +4 / +5 / +1 |
| Small attention, Fixed 8 | Fresh attention, Fixed 8 | +0.02561 | +0.01528 | 4 / 5 | -7 / +8 / -3 | +5 / -2 / -2 |
| Small attention, Adaptive 8/16 | Fresh attention, Adaptive 8/16 | +0.02291 | +0.04275 | 4 / 6 | +1 / +12 / +2 | +1 / -3 / -1 |
| Small signed, Fixed 8 | Fresh signed, Fixed 8 | +0.02698 | +0.05308 | 6 / 6 | -1 / -1 / -3 | -3 / -4 / -11 |
| Small signed, Adaptive 8/16 | Fresh signed, Adaptive 8/16 | +0.02524 | +0.03981 | 4 / 5 | -9 / +0 / +3 | -2 / -9 / -1 |
| Medium original, Fixed 8 | Small original, Fixed 8 | -0.03226 | +0.01770 | 0 / 4 | +3 / +42 / +7 | +6 / +11 / +5 |
| Medium original, Adaptive 8/16 | Small original, Adaptive 8/16 | -0.01809 | +0.01139 | 1 / 3 | +5 / +22 / +5 | -1 / -1 / +4 |
| Medium attention, Fixed 8 | Small attention, Fixed 8 | +0.00064 | +0.01995 | 5 / 5 | +3 / -9 / -3 | -7 / -10 / +1 |
| Medium attention, Adaptive 8/16 | Small attention, Adaptive 8/16 | -0.00846 | +0.00547 | 3 / 3 | -1 / +10 / -2 | -7 / -1 / -3 |
| Medium signed, Fixed 8 | Small signed, Fixed 8 | +0.00412 | -0.01739 | 4 / 3 | -13 / +7 / +0 | +4 / +9 / +6 |
| Medium signed, Adaptive 8/16 | Small signed, Adaptive 8/16 | -0.00099 | -0.02489 | 2 / 1 | -5 / +13 / -3 | +0 / +10 / -1 |
| Large original, Fixed 8 | Small original, Fixed 8 | -0.01936 | +0.04535 | 1 / 6 | +3 / +22 / +11 | +9 / +0 / +5 |
| Large original, Adaptive 8/16 | Small original, Adaptive 8/16 | -0.00527 | +0.05311 | 2 / 6 | +0 / -2 / +5 | -2 / -14 / +1 |
| Large attention, Fixed 8 | Small attention, Fixed 8 | +0.00098 | +0.00596 | 4 / 3 | +1 / +6 / -3 | -1 / -4 / +3 |
| Large attention, Adaptive 8/16 | Small attention, Adaptive 8/16 | -0.00836 | -0.00287 | 3 / 2 | -7 / +3 / -4 | -1 / +5 / +1 |
| Large signed, Fixed 8 | Small signed, Fixed 8 | -0.01339 | -0.01693 | 2 / 1 | -6 / +19 / +3 | -3 / +16 / +12 |
| Large signed, Adaptive 8/16 | Small signed, Adaptive 8/16 | -0.01444 | -0.01166 | 2 / 2 | +0 / +8 / +4 | -4 / +7 / +2 |
| Largest original, Fixed 8 | Small original, Fixed 8 | -0.07250 | -0.01676 | 0 / 4 | +3 / +42 / -2 | +8 / +5 / +0 |
| Largest original, Adaptive 8/16 | Small original, Adaptive 8/16 | -0.05564 | -0.01868 | 3 / 5 | +4 / +6 / +2 | +0 / +5 / +0 |
| Largest attention, Fixed 8 | Small attention, Fixed 8 | -0.03189 | -0.01447 | 0 / 4 | -4 / -3 / +0 | -4 / +1 / +6 |
| Largest attention, Adaptive 8/16 | Small attention, Adaptive 8/16 | -0.03060 | -0.01390 | 2 / 3 | -9 / +1 / +1 | -5 / +2 / +3 |
| Largest signed, Fixed 8 | Small signed, Fixed 8 | -0.03419 | -0.05641 | 1 / 0 | -9 / +12 / -4 | -2 / +23 / +8 |
| Largest signed, Adaptive 8/16 | Small signed, Adaptive 8/16 | -0.04269 | -0.04357 | 1 / 0 | +0 / +18 / +2 | +3 / +12 / +1 |
| Large original, Fixed 8 | Medium original, Fixed 8 | +0.01289 | +0.02765 | 4 / 5 | +0 / -20 / +4 | +3 / -11 / +0 |
| Large original, Adaptive 8/16 | Medium original, Adaptive 8/16 | +0.01283 | +0.04173 | 4 / 5 | -5 / -24 / +0 | -1 / -13 / -3 |
| Large attention, Fixed 8 | Medium attention, Fixed 8 | +0.00034 | -0.01399 | 3 / 3 | -2 / +15 / +0 | +6 / +6 / +2 |
| Large attention, Adaptive 8/16 | Medium attention, Adaptive 8/16 | +0.00010 | -0.00834 | 2 / 1 | -6 / -7 / -2 | +6 / +6 / +4 |
| Large signed, Fixed 8 | Medium signed, Fixed 8 | -0.01751 | +0.00045 | 2 / 4 | +7 / +12 / +3 | -7 / +7 / +6 |
| Large signed, Adaptive 8/16 | Medium signed, Adaptive 8/16 | -0.01345 | +0.01323 | 3 / 3 | +5 / -5 / +7 | -4 / -3 / +3 |
| Largest original, Fixed 8 | Large original, Fixed 8 | -0.05314 | -0.06212 | 2 / 2 | +0 / +20 / -13 | -1 / +5 / -5 |
| Largest original, Adaptive 8/16 | Large original, Adaptive 8/16 | -0.05037 | -0.07179 | 3 / 0 | +4 / +8 / -3 | +2 / +19 / -1 |
| Largest attention, Fixed 8 | Large attention, Fixed 8 | -0.03287 | -0.02043 | 2 / 1 | -5 / -9 / +3 | -3 / +5 / +3 |
| Largest attention, Adaptive 8/16 | Large attention, Adaptive 8/16 | -0.02224 | -0.01103 | 3 / 3 | -2 / -2 / +5 | -4 / -3 / +2 |
| Largest signed, Fixed 8 | Large signed, Fixed 8 | -0.02080 | -0.03947 | 2 / 0 | -3 / -7 / -7 | +1 / +7 / -4 |
| Largest signed, Adaptive 8/16 | Large signed, Adaptive 8/16 | -0.02826 | -0.03191 | 1 / 2 | +0 / +10 / -2 | +7 / +5 / -1 |
| Replay attention, Fixed 8 | Replay original, Fixed 8 | -0.01220 | +0.02900 | 1 / 3 | +2 / +28 / -1 | +6 / +23 / -5 |
| Replay attention, Adaptive 8/16 | Replay original, Adaptive 8/16 | -0.01580 | +0.02098 | 1 / 5 | +2 / +25 / +3 | +2 / +29 / -4 |
| Fresh attention, Fixed 8 | Fresh original, Fixed 8 | +0.01052 | +0.06124 | 4 / 6 | +2 / -23 / -5 | +5 / +14 / +0 |
| Fresh attention, Adaptive 8/16 | Fresh original, Adaptive 8/16 | +0.00571 | +0.05856 | 3 / 5 | -3 / -19 / -5 | +8 / +7 / +4 |
| Small attention, Fixed 8 | Small original, Fixed 8 | -0.02749 | +0.03337 | 0 / 6 | +0 / +36 / +3 | +10 / +15 / +1 |
| Small attention, Adaptive 8/16 | Small original, Adaptive 8/16 | -0.02006 | +0.04840 | 1 / 6 | +3 / +15 / +0 | +5 / -1 / +2 |
| Medium attention, Fixed 8 | Medium original, Fixed 8 | +0.00542 | +0.03561 | 5 / 5 | +0 / -15 / -7 | -3 / -6 / -3 |
| Medium attention, Adaptive 8/16 | Medium original, Adaptive 8/16 | -0.01043 | +0.04249 | 2 / 5 | -3 / +3 / -7 | -1 / -1 / -5 |
| Large attention, Fixed 8 | Large original, Fixed 8 | -0.00714 | -0.00603 | 2 / 3 | -2 / +20 / -11 | +0 / +11 / -1 |
| Large attention, Adaptive 8/16 | Large original, Adaptive 8/16 | -0.02316 | -0.00758 | 1 / 4 | -4 / +20 / -9 | +6 / +18 / +2 |
| Largest attention, Fixed 8 | Largest original, Fixed 8 | +0.01312 | +0.03566 | 1 / 3 | -7 / -9 / +5 | -2 / +11 / +7 |
| Largest attention, Adaptive 8/16 | Largest original, Adaptive 8/16 | +0.00497 | +0.05318 | 1 / 5 | -10 / +10 / -1 | +0 / -4 / +5 |
| Replay signed, Fixed 8 | Replay original, Fixed 8 | +0.00894 | +0.07926 | 4 / 6 | +6 / +26 / +6 | +4 / +16 / -5 |
| Replay signed, Adaptive 8/16 | Replay original, Adaptive 8/16 | +0.00142 | +0.06870 | 4 / 6 | +1 / +17 / +5 | +7 / +24 / +2 |
| Fresh signed, Fixed 8 | Fresh original, Fixed 8 | +0.01064 | +0.06156 | 4 / 6 | +5 / -14 / -3 | +8 / +7 / +4 |
| Fresh signed, Adaptive 8/16 | Fresh original, Adaptive 8/16 | +0.00974 | +0.08397 | 4 / 6 | +5 / -14 / -5 | +6 / +9 / +3 |
| Small signed, Fixed 8 | Small original, Fixed 8 | -0.02601 | +0.07149 | 0 / 6 | +9 / +36 / +5 | +5 / +6 / -4 |
| Small signed, Adaptive 8/16 | Small original, Adaptive 8/16 | -0.01371 | +0.07087 | 1 / 6 | +1 / +8 / +1 | +0 / -5 / +1 |
| Medium signed, Fixed 8 | Medium original, Fixed 8 | +0.01037 | +0.03641 | 4 / 6 | -7 / +1 / -2 | +3 / +4 / -3 |
| Medium signed, Adaptive 8/16 | Medium original, Adaptive 8/16 | +0.00339 | +0.03459 | 3 / 5 | -9 / -1 / -7 | +1 / +6 / -4 |
| Large signed, Fixed 8 | Large original, Fixed 8 | -0.02003 | +0.00921 | 1 / 4 | +0 / +33 / -3 | -7 / +22 / +3 |
| Large signed, Adaptive 8/16 | Large original, Adaptive 8/16 | -0.02289 | +0.00609 | 2 / 3 | +1 / +18 / +0 | -2 / +16 / +2 |
| Largest signed, Fixed 8 | Largest original, Fixed 8 | +0.01230 | +0.03185 | 2 / 2 | -3 / +6 / +3 | -5 / +24 / +4 |
| Largest signed, Adaptive 8/16 | Largest original, Adaptive 8/16 | -0.00077 | +0.04598 | 1 / 4 | -3 / +20 / +1 | +3 / +2 / +2 |
| Replay attention, Fixed 8 | Replay signed, Fixed 8 | -0.02113 | -0.05026 | 1 / 1 | -4 / +2 / -7 | +2 / +7 / +0 |
| Replay attention, Adaptive 8/16 | Replay signed, Adaptive 8/16 | -0.01721 | -0.04772 | 2 / 0 | +1 / +8 / -2 | -5 / +5 / -6 |
| Fresh attention, Fixed 8 | Fresh signed, Fixed 8 | -0.00011 | -0.00033 | 2 / 3 | -3 / -9 / -2 | -3 / +7 / -4 |
| Fresh attention, Adaptive 8/16 | Fresh signed, Adaptive 8/16 | -0.00403 | -0.02540 | 3 / 2 | -8 / -5 / +0 | +2 / -2 / +1 |
| Small attention, Fixed 8 | Small signed, Fixed 8 | -0.00148 | -0.03813 | 4 / 1 | -9 / +0 / -2 | +5 / +9 / +5 |
| Small attention, Adaptive 8/16 | Small signed, Adaptive 8/16 | -0.00635 | -0.02247 | 3 / 2 | +2 / +7 / -1 | +5 / +4 / +1 |
| Medium attention, Fixed 8 | Medium signed, Fixed 8 | -0.00495 | -0.00079 | 3 / 3 | +7 / -16 / -5 | -6 / -10 / +0 |
| Medium attention, Adaptive 8/16 | Medium signed, Adaptive 8/16 | -0.01382 | +0.00790 | 3 / 3 | +6 / +4 / +0 | -2 / -7 / -1 |
| Large attention, Fixed 8 | Large signed, Fixed 8 | +0.01289 | -0.01523 | 5 / 1 | -2 / -13 / -8 | +7 / -11 / -4 |
| Large attention, Adaptive 8/16 | Large signed, Adaptive 8/16 | -0.00027 | -0.01367 | 4 / 1 | -5 / +2 / -9 | +8 / +2 / +0 |
| Largest attention, Fixed 8 | Largest signed, Fixed 8 | +0.00082 | +0.00381 | 3 / 2 | -4 / -15 / +2 | +3 / -13 / +3 |
| Largest attention, Adaptive 8/16 | Largest signed, Adaptive 8/16 | +0.00574 | +0.00720 | 4 / 4 | -7 / -10 / -2 | -3 / -6 / +3 |
| Replay original, Adaptive 8/16 | Replay original, Fixed 8 | +0.00778 | +0.01639 | 3 / 3 | +6 / +2 / +3 | +1 / -2 / +4 |
| Replay attention, Adaptive 8/16 | Replay attention, Fixed 8 | +0.00417 | +0.00837 | 4 / 5 | +6 / -1 / +7 | -3 / +4 / +5 |
| Replay signed, Adaptive 8/16 | Replay signed, Fixed 8 | +0.00026 | +0.00583 | 3 / 5 | +1 / -7 / +2 | +4 / +6 / +11 |
| Fresh original, Adaptive 8/16 | Fresh original, Fixed 8 | +0.01809 | -0.00301 | 6 / 3 | -1 / -9 / +0 | +1 / +7 / +1 |
| Fresh attention, Adaptive 8/16 | Fresh attention, Fixed 8 | +0.01327 | -0.00569 | 4 / 3 | -6 / -5 / +0 | +4 / +0 / +5 |
| Fresh signed, Adaptive 8/16 | Fresh signed, Fixed 8 | +0.01719 | +0.01939 | 5 / 6 | -1 / -9 / -2 | -1 / +9 / +0 |
| Small original, Adaptive 8/16 | Small original, Fixed 8 | +0.00316 | +0.00674 | 4 / 3 | -1 / +20 / +8 | +5 / +15 / +5 |
| Small attention, Adaptive 8/16 | Small attention, Fixed 8 | +0.01058 | +0.02177 | 4 / 6 | +2 / -1 / +5 | +0 / -1 / +6 |
| Small signed, Adaptive 8/16 | Small signed, Fixed 8 | +0.01545 | +0.00611 | 5 / 4 | -9 / -8 / +4 | +0 / +4 / +10 |
| Medium original, Adaptive 8/16 | Medium original, Fixed 8 | +0.01732 | +0.00043 | 5 / 4 | +1 / +0 / +6 | -2 / +3 / +4 |
| Medium attention, Adaptive 8/16 | Medium attention, Fixed 8 | +0.00147 | +0.00730 | 3 / 5 | -2 / +18 / +6 | +0 / +8 / +2 |
| Medium signed, Adaptive 8/16 | Medium signed, Fixed 8 | +0.01034 | -0.00139 | 5 / 4 | -1 / -2 / +1 | -4 / +5 / +3 |
| Large original, Adaptive 8/16 | Large original, Fixed 8 | +0.01725 | +0.01450 | 6 / 5 | -4 / -4 / +2 | -6 / +1 / +1 |
| Large attention, Adaptive 8/16 | Large attention, Fixed 8 | +0.00124 | +0.01295 | 2 / 5 | -6 / -4 / +4 | +0 / +8 / +4 |
| Large signed, Adaptive 8/16 | Large signed, Fixed 8 | +0.01440 | +0.01139 | 5 / 5 | -3 / -19 / +5 | -1 / -5 / +0 |
| Largest original, Adaptive 8/16 | Largest original, Fixed 8 | +0.02002 | +0.00483 | 4 / 4 | +0 / -16 / +12 | -3 / +15 / +5 |
| Largest attention, Adaptive 8/16 | Largest attention, Fixed 8 | +0.01187 | +0.02234 | 4 / 6 | -3 / +3 / +6 | -1 / +0 / +3 |
| Largest signed, Adaptive 8/16 | Largest signed, Fixed 8 | +0.00694 | +0.01895 | 4 / 5 | +0 / -2 / +10 | +5 / -7 / +3 |

</details>

## Did the same schedule give the same controller?

These differences subtract [earlier CPU fits](motion.md) from the
corresponding GPU replays. The original, attention and signed comparisons
with fixed feedback match the old motion study. The adaptive control uses
the [archived feedback comparison](memory.md). A new numerical implementation
and training precision (32-bit CUDA versus 64-bit CPU) can change
decisions even at fixed size and data.

| Replay minus CPU | Ordinary | 40 ms | Fits | Failures | Delayed failures |
| --- | ---: | ---: | --- | --- | --- |
| Replay original, Fixed 8 | +0.00000 | +0.00059 | 0 / 1 | +0 / +0 / +0 | +0 / -1 / +0 |
| Replay attention, Fixed 8 | +0.00000 | +0.00000 | 0 / 0 | +0 / +0 / +0 | +0 / +0 / +0 |
| Replay signed, Fixed 8 | +0.00000 | -0.00015 | 0 / 0 | +0 / +0 / +0 | +0 / +0 / +0 |
| Replay original, Adaptive 8/16 | +0.00000 | +0.00000 | 0 / 0 | +0 / +0 / +0 | +0 / +0 / +0 |

## What did the controllers achieve?

The first two rows are the archived CPU controls. Higher reward is better.
Failures count all incidents across 24 visits per mechanism, including
restarts. The two feedback rules share the same frozen weights within each fit.

| Model | Ordinary | 40 ms | Failures | Delayed failures |
| --- | ---: | ---: | --- | --- |
| Fixed 8 | +0.05141 | -0.09107 | 294 / 235 / 240 | 291 / 261 / 251 |
| Adaptive 8/16 | +0.05919 | -0.07408 | 300 / 237 / 243 | 292 / 258 / 255 |
| Replay original, Fixed 8 | +0.05141 | -0.09047 | 294 / 235 / 240 | 291 / 260 / 251 |
| Replay original, Adaptive 8/16 | +0.05919 | -0.07408 | 300 / 237 / 243 | 292 / 258 / 255 |
| Replay attention, Fixed 8 | +0.03921 | -0.06147 | 296 / 263 / 239 | 297 / 283 / 246 |
| Replay attention, Adaptive 8/16 | +0.04339 | -0.05311 | 302 / 262 / 246 | 294 / 287 / 251 |
| Replay signed, Fixed 8 | +0.06035 | -0.01121 | 300 / 261 / 246 | 295 / 276 / 246 |
| Replay signed, Adaptive 8/16 | +0.06060 | -0.00538 | 301 / 254 / 248 | 299 / 282 / 257 |
| Fresh original, Fixed 8 | +0.02291 | -0.10182 | 300 / 273 / 250 | 291 / 272 / 250 |
| Fresh original, Adaptive 8/16 | +0.04099 | -0.10484 | 299 / 264 / 250 | 292 / 279 / 251 |
| Fresh attention, Fixed 8 | +0.03343 | -0.04059 | 302 / 250 / 245 | 296 / 286 / 250 |
| Fresh attention, Adaptive 8/16 | +0.04671 | -0.04628 | 296 / 245 / 245 | 300 / 286 / 255 |
| Fresh signed, Fixed 8 | +0.03354 | -0.04026 | 305 / 259 / 247 | 299 / 279 / 254 |
| Fresh signed, Adaptive 8/16 | +0.05073 | -0.02087 | 304 / 250 / 245 | 298 / 288 / 254 |
| Small original, Fixed 8 | +0.08653 | -0.05867 | 295 / 222 / 239 | 291 / 269 / 247 |
| Small original, Adaptive 8/16 | +0.08968 | -0.05193 | 294 / 242 / 247 | 296 / 284 / 252 |
| Small attention, Fixed 8 | +0.05904 | -0.02531 | 295 / 258 / 242 | 301 / 284 / 248 |
| Small attention, Adaptive 8/16 | +0.06962 | -0.00353 | 297 / 257 / 247 | 301 / 283 / 254 |
| Small signed, Fixed 8 | +0.06052 | +0.01282 | 304 / 258 / 244 | 296 / 275 / 243 |
| Small signed, Adaptive 8/16 | +0.07597 | +0.01893 | 295 / 250 / 248 | 296 / 279 / 253 |
| Medium original, Fixed 8 | +0.05427 | -0.04097 | 298 / 264 / 246 | 297 / 280 / 252 |
| Medium original, Adaptive 8/16 | +0.07159 | -0.04055 | 299 / 264 / 252 | 295 / 283 / 256 |
| Medium attention, Fixed 8 | +0.05969 | -0.00536 | 298 / 249 / 239 | 294 / 274 / 249 |
| Medium attention, Adaptive 8/16 | +0.06116 | +0.00194 | 296 / 267 / 245 | 294 / 282 / 251 |
| Medium signed, Fixed 8 | +0.06464 | -0.00457 | 291 / 265 / 244 | 300 / 284 / 249 |
| Medium signed, Adaptive 8/16 | +0.07498 | -0.00596 | 290 / 263 / 245 | 296 / 289 / 252 |
| Large original, Fixed 8 | +0.06717 | -0.01332 | 298 / 244 / 250 | 300 / 269 / 252 |
| Large original, Adaptive 8/16 | +0.08442 | +0.00118 | 294 / 240 / 252 | 294 / 270 / 253 |
| Large attention, Fixed 8 | +0.06002 | -0.01934 | 296 / 264 / 239 | 300 / 280 / 251 |
| Large attention, Adaptive 8/16 | +0.06126 | -0.00640 | 290 / 260 / 243 | 300 / 288 / 255 |
| Large signed, Fixed 8 | +0.04713 | -0.00411 | 298 / 277 / 247 | 293 / 291 / 255 |
| Large signed, Adaptive 8/16 | +0.06153 | +0.00728 | 295 / 258 / 252 | 292 / 286 / 255 |
| Largest original, Fixed 8 | +0.01403 | -0.07544 | 298 / 264 / 237 | 299 / 274 / 247 |
| Largest original, Adaptive 8/16 | +0.03405 | -0.07061 | 298 / 248 / 249 | 296 / 289 / 252 |
| Largest attention, Fixed 8 | +0.02715 | -0.03978 | 291 / 255 / 242 | 297 / 285 / 254 |
| Largest attention, Adaptive 8/16 | +0.03902 | -0.01743 | 288 / 258 / 248 | 296 / 285 / 257 |
| Largest signed, Fixed 8 | +0.02633 | -0.04359 | 295 / 270 / 240 | 294 / 298 / 251 |
| Largest signed, Adaptive 8/16 | +0.03328 | -0.02464 | 295 / 268 / 250 | 299 / 291 / 254 |

<details>
<summary>All six training seeds by model</summary>

| Ordinary / 40 ms | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.13010 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Replay original, Fixed 8 | +0.09984 / -0.04514 | +0.05900 / -0.12654 | +0.00865 / -0.08848 | +0.06500 / -0.13232 | +0.02784 / -0.09969 | +0.04813 / -0.05067 |
| Replay original, Adaptive 8/16 | +0.08849 / -0.04995 | +0.04773 / -0.08531 | +0.00479 / -0.09375 | +0.08642 / -0.08631 | +0.04267 / -0.06946 | +0.08502 / -0.05971 |
| Replay attention, Fixed 8 | +0.08872 / -0.05464 | +0.02208 / -0.07569 | -0.01286 / -0.04704 | +0.03837 / -0.00955 | +0.02754 / -0.10848 | +0.07143 / -0.07344 |
| Replay attention, Adaptive 8/16 | +0.08337 / -0.04441 | +0.03857 / -0.07289 | +0.01636 / -0.07591 | +0.04948 / -0.00919 | -0.00023 / -0.07826 | +0.07277 / -0.03797 |
| Replay signed, Fixed 8 | +0.07354 / -0.01984 | +0.07069 / -0.01741 | +0.02742 / -0.06052 | +0.04149 / +0.00969 | +0.04087 / -0.03610 | +0.10807 / +0.05689 |
| Replay signed, Adaptive 8/16 | +0.07325 / -0.00407 | +0.06967 / -0.01251 | +0.02998 / -0.05993 | +0.04306 / -0.00619 | +0.05154 / -0.01661 | +0.09612 / +0.06700 |
| Fresh original, Fixed 8 | +0.03426 / -0.07161 | -0.02755 / -0.12878 | -0.01401 / -0.10193 | +0.07233 / -0.07918 | -0.02910 / -0.20031 | +0.10153 / -0.02913 |
| Fresh original, Adaptive 8/16 | +0.04066 / -0.06831 | -0.00803 / -0.14898 | +0.00228 / -0.12400 | +0.11046 / -0.05372 | -0.00381 / -0.16743 | +0.10441 / -0.06660 |
| Fresh attention, Fixed 8 | +0.06179 / -0.01407 | +0.00167 / -0.09138 | -0.03589 / -0.06983 | +0.04724 / -0.00160 | +0.01487 / -0.07483 | +0.11092 / +0.00818 |
| Fresh attention, Adaptive 8/16 | +0.05151 / -0.01857 | +0.02216 / -0.08584 | -0.00227 / -0.05992 | +0.10230 / -0.05446 | -0.00709 / -0.05935 | +0.11363 / +0.00046 |
| Fresh signed, Fixed 8 | +0.03353 / -0.00919 | +0.01203 / -0.06643 | +0.00233 / -0.07731 | +0.07905 / +0.01012 | +0.02797 / -0.10232 | +0.04637 / +0.00356 |
| Fresh signed, Adaptive 8/16 | +0.04697 / -0.00594 | +0.05065 / -0.02628 | +0.02584 / -0.06476 | +0.09500 / +0.04852 | +0.00953 / -0.10147 | +0.07640 / +0.02469 |
| Small original, Fixed 8 | +0.14305 / -0.00699 | +0.04939 / -0.12955 | +0.02869 / -0.08279 | +0.09850 / -0.06070 | +0.08491 / -0.06864 | +0.11461 / -0.00337 |
| Small original, Adaptive 8/16 | +0.14769 / -0.03837 | +0.04043 / -0.09573 | +0.05163 / -0.06081 | +0.11811 / -0.02372 | +0.05333 / -0.07392 | +0.12692 / -0.01905 |
| Small attention, Fixed 8 | +0.05820 / +0.04656 | +0.04064 / -0.08190 | +0.01107 / -0.05649 | +0.09368 / -0.01537 | +0.05717 / -0.06148 | +0.09350 / +0.01684 |
| Small attention, Adaptive 8/16 | +0.10916 / +0.05608 | +0.04243 / -0.06335 | +0.02376 / -0.03583 | +0.09095 / +0.01034 | +0.04012 / -0.00749 | +0.11129 / +0.01905 |
| Small signed, Fixed 8 | +0.09618 / +0.04000 | +0.02200 / -0.03267 | +0.01803 / -0.01799 | +0.08196 / +0.03563 | +0.05346 / +0.00186 | +0.09149 / +0.05011 |
| Small signed, Adaptive 8/16 | +0.12465 / +0.03650 | +0.03547 / -0.00805 | +0.01286 / +0.00811 | +0.10568 / +0.04178 | +0.08012 / -0.01709 | +0.09704 / +0.05237 |
| Medium original, Fixed 8 | +0.07301 / -0.00802 | +0.02198 / -0.07921 | -0.01015 / -0.05069 | +0.08021 / +0.00092 | +0.05575 / -0.05947 | +0.10484 / -0.04937 |
| Medium original, Adaptive 8/16 | +0.09752 / +0.02720 | +0.00876 / -0.07713 | +0.03631 / -0.08373 | +0.09839 / -0.02554 | +0.06840 / -0.05172 | +0.12017 / -0.03236 |
| Medium attention, Fixed 8 | +0.09022 / +0.04338 | -0.04228 / -0.07877 | +0.03586 / -0.05277 | +0.09437 / +0.02579 | +0.07266 / -0.02671 | +0.10728 / +0.05692 |
| Medium attention, Adaptive 8/16 | +0.10519 / +0.06536 | -0.05672 / -0.10427 | +0.05900 / -0.04147 | +0.07894 / +0.04169 | +0.06796 / -0.00803 | +0.11259 / +0.05836 |
| Medium signed, Fixed 8 | +0.08302 / +0.02527 | -0.00803 / -0.03197 | +0.05273 / -0.01739 | +0.09779 / +0.04183 | +0.06405 / -0.05287 | +0.09828 / +0.00773 |
| Medium signed, Adaptive 8/16 | +0.09221 / +0.02134 | +0.02964 / -0.07187 | +0.07652 / -0.00086 | +0.10095 / +0.04224 | +0.05190 / -0.03566 | +0.09868 / +0.00905 |
| Large original, Fixed 8 | +0.10171 / +0.01386 | +0.08613 / -0.04076 | +0.02119 / -0.05291 | +0.08984 / +0.01527 | +0.03534 / -0.05329 | +0.06878 / +0.03792 |
| Large original, Adaptive 8/16 | +0.10211 / +0.03580 | +0.09588 / -0.02720 | +0.06312 / -0.02640 | +0.10495 / +0.03012 | +0.04479 / -0.05741 | +0.09566 / +0.05217 |
| Large attention, Fixed 8 | +0.06412 / +0.01484 | +0.05068 / -0.04269 | +0.05168 / -0.03140 | +0.10654 / +0.02951 | +0.02666 / -0.07479 | +0.06047 / -0.01154 |
| Large attention, Adaptive 8/16 | +0.05473 / +0.04178 | +0.08313 / -0.02453 | +0.04260 / -0.04215 | +0.11538 / +0.03376 | +0.01288 / -0.04947 | +0.05884 / +0.00222 |
| Large signed, Fixed 8 | +0.05966 / +0.03822 | +0.04851 / -0.00142 | -0.00940 / -0.06554 | +0.10004 / +0.02965 | +0.01748 / -0.04030 | +0.06652 / +0.01472 |
| Large signed, Adaptive 8/16 | +0.11575 / +0.05286 | +0.06910 / +0.02264 | +0.00394 / -0.03875 | +0.11160 / +0.04071 | -0.00095 / -0.05936 | +0.06977 / +0.02556 |
| Largest original, Fixed 8 | +0.10128 / -0.00110 | +0.02796 / -0.06792 | +0.02706 / -0.04605 | +0.08784 / +0.02213 | -0.26838 / -0.32795 | +0.10842 / -0.03174 |
| Largest original, Adaptive 8/16 | +0.07154 / -0.00015 | +0.08399 / -0.04619 | +0.08015 / -0.03999 | +0.13337 / +0.01450 | -0.27575 / -0.33490 | +0.11097 / -0.01695 |
| Largest attention, Fixed 8 | -0.00993 / -0.07025 | -0.00967 / -0.07881 | -0.01481 / -0.04061 | +0.06173 / +0.01060 | +0.05323 / -0.04201 | +0.08238 / -0.01757 |
| Largest attention, Adaptive 8/16 | -0.01821 / -0.05546 | -0.00495 / -0.04016 | +0.05588 / -0.01436 | +0.07364 / +0.02967 | +0.06885 / -0.03404 | +0.05891 / +0.00974 |
| Largest signed, Fixed 8 | -0.00971 / -0.06631 | +0.03182 / -0.07438 | +0.01211 / -0.07302 | +0.04612 / +0.01916 | +0.01962 / -0.05424 | +0.05803 / -0.01274 |
| Largest signed, Adaptive 8/16 | +0.01564 / -0.05560 | +0.03728 / -0.04477 | -0.00145 / -0.07383 | +0.05812 / +0.02222 | +0.03768 / -0.02787 | +0.05240 / +0.03203 |

</details>

<details>
<summary>Changed goals and feedback checks</summary>

Scores cover the last ten seconds. Benefit subtracts the score of
a controller given center feedback while evaluated on the other goal.

| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26288 | +0.41456 | +0.16332 |
| Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39925 | +0.37103 | +0.11465 |
| Replay original, Fixed 8 | +0.81684 | +0.37000 | +0.69261 | +0.26076 | +0.41456 | +0.16332 |
| Replay original, Adaptive 8/16 | +0.84270 | +0.50191 | +0.85979 | +0.39894 | +0.37103 | +0.11465 |
| Replay attention, Fixed 8 | +0.85652 | +0.36270 | +0.72743 | +0.28683 | +0.42114 | +0.14782 |
| Replay attention, Adaptive 8/16 | +0.89367 | +0.53992 | +0.96085 | +0.41255 | +0.42171 | +0.14084 |
| Replay signed, Fixed 8 | +0.87689 | +0.37091 | +0.76739 | +0.27673 | +0.42846 | +0.16524 |
| Replay signed, Adaptive 8/16 | +0.89747 | +0.53212 | +0.96381 | +0.41445 | +0.37041 | +0.10190 |
| Fresh original, Fixed 8 | +0.83500 | +0.37186 | +0.71170 | +0.24171 | +0.36651 | +0.10450 |
| Fresh original, Adaptive 8/16 | +0.85944 | +0.52135 | +0.90444 | +0.39186 | +0.39530 | +0.13263 |
| Fresh attention, Fixed 8 | +0.85715 | +0.36984 | +0.74006 | +0.28535 | +0.41830 | +0.15014 |
| Fresh attention, Adaptive 8/16 | +0.88436 | +0.52491 | +0.93568 | +0.44002 | +0.37654 | +0.09938 |
| Fresh signed, Fixed 8 | +0.87141 | +0.36818 | +0.78623 | +0.28052 | +0.38267 | +0.10635 |
| Fresh signed, Adaptive 8/16 | +0.88483 | +0.51037 | +0.92742 | +0.41439 | +0.38568 | +0.11076 |
| Small original, Fixed 8 | +0.87722 | +0.36391 | +0.76898 | +0.31666 | +0.42717 | +0.16604 |
| Small original, Adaptive 8/16 | +0.88188 | +0.57069 | +0.97970 | +0.42484 | +0.39537 | +0.13301 |
| Small attention, Fixed 8 | +0.89423 | +0.40346 | +0.82363 | +0.32237 | +0.41388 | +0.14464 |
| Small attention, Adaptive 8/16 | +0.90857 | +0.58911 | +1.03456 | +0.47736 | +0.41454 | +0.14478 |
| Small signed, Fixed 8 | +0.88400 | +0.41117 | +0.82439 | +0.32975 | +0.42625 | +0.14576 |
| Small signed, Adaptive 8/16 | +0.90087 | +0.59789 | +1.03479 | +0.44723 | +0.43126 | +0.14981 |
| Medium original, Fixed 8 | +0.86758 | +0.41511 | +0.79915 | +0.31999 | +0.38971 | +0.12254 |
| Medium original, Adaptive 8/16 | +0.88058 | +0.58129 | +0.98428 | +0.42562 | +0.38623 | +0.10373 |
| Medium attention, Fixed 8 | +0.88513 | +0.38983 | +0.80132 | +0.31831 | +0.40998 | +0.13366 |
| Medium attention, Adaptive 8/16 | +0.91044 | +0.60490 | +1.05238 | +0.45099 | +0.41379 | +0.13733 |
| Medium signed, Fixed 8 | +0.89431 | +0.39490 | +0.82216 | +0.35042 | +0.44595 | +0.16816 |
| Medium signed, Adaptive 8/16 | +0.90721 | +0.60205 | +1.04437 | +0.46599 | +0.43763 | +0.14906 |
| Large original, Fixed 8 | +0.85773 | +0.42829 | +0.81065 | +0.30210 | +0.40525 | +0.14024 |
| Large original, Adaptive 8/16 | +0.88023 | +0.54819 | +0.95315 | +0.41177 | +0.38061 | +0.10166 |
| Large attention, Fixed 8 | +0.88639 | +0.41100 | +0.82722 | +0.32738 | +0.45396 | +0.17476 |
| Large attention, Adaptive 8/16 | +0.89670 | +0.55723 | +0.98348 | +0.44054 | +0.39326 | +0.11440 |
| Large signed, Fixed 8 | +0.86695 | +0.38779 | +0.79034 | +0.31056 | +0.41340 | +0.14585 |
| Large signed, Adaptive 8/16 | +0.88971 | +0.56372 | +0.98222 | +0.44701 | +0.38290 | +0.11164 |
| Largest original, Fixed 8 | +0.85713 | +0.39452 | +0.78331 | +0.24200 | +0.37614 | +0.11170 |
| Largest original, Adaptive 8/16 | +0.86929 | +0.53194 | +0.92979 | +0.40646 | +0.33232 | +0.06220 |
| Largest attention, Fixed 8 | +0.88148 | +0.40038 | +0.80135 | +0.31173 | +0.44692 | +0.17632 |
| Largest attention, Adaptive 8/16 | +0.89920 | +0.57168 | +1.00147 | +0.45154 | +0.36902 | +0.09115 |
| Largest signed, Fixed 8 | +0.85529 | +0.39337 | +0.79046 | +0.29221 | +0.40795 | +0.16590 |
| Largest signed, Adaptive 8/16 | +0.87731 | +0.58656 | +1.01730 | +0.44228 | +0.41706 | +0.16795 |

</details>

<details>
<summary>Ordinary reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Replay original, Fixed 8 | +0.46991 | +0.19609 | -0.83429 | -0.00940 | +0.64307 | -0.52614 | +0.42061 |
| Replay original, Adaptive 8/16 | +0.51185 | +0.22261 | -0.83383 | -0.02086 | +0.64240 | -0.53034 | +0.42248 |
| Replay attention, Fixed 8 | +0.51930 | +0.18514 | -0.83161 | -0.11760 | +0.63147 | -0.52849 | +0.41628 |
| Replay attention, Adaptive 8/16 | +0.55803 | +0.17191 | -0.83002 | -0.10700 | +0.63827 | -0.53770 | +0.41020 |
| Replay signed, Fixed 8 | +0.58241 | +0.16503 | -0.83510 | -0.10426 | +0.63010 | -0.53404 | +0.51827 |
| Replay signed, Adaptive 8/16 | +0.60868 | +0.18451 | -0.83678 | -0.09198 | +0.63278 | -0.53042 | +0.45743 |
| Fresh original, Fixed 8 | +0.44826 | +0.13796 | -0.83566 | -0.17135 | +0.64464 | -0.53714 | +0.47366 |
| Fresh original, Adaptive 8/16 | +0.52849 | +0.15319 | -0.83188 | -0.12881 | +0.64339 | -0.55093 | +0.47351 |
| Fresh attention, Fixed 8 | +0.54282 | +0.10456 | -0.83515 | -0.07005 | +0.65350 | -0.52489 | +0.36324 |
| Fresh attention, Adaptive 8/16 | +0.53094 | +0.16679 | -0.83452 | -0.04946 | +0.64671 | -0.53947 | +0.40596 |
| Fresh signed, Fixed 8 | +0.50835 | +0.13175 | -0.83311 | -0.09905 | +0.62855 | -0.52678 | +0.42511 |
| Fresh signed, Adaptive 8/16 | +0.53145 | +0.15392 | -0.83311 | -0.07139 | +0.64393 | -0.53026 | +0.46057 |
| Small original, Fixed 8 | +0.58646 | +0.17739 | -0.82430 | +0.03877 | +0.68743 | -0.52934 | +0.46928 |
| Small original, Adaptive 8/16 | +0.59378 | +0.21518 | -0.82859 | -0.02380 | +0.68491 | -0.53765 | +0.52396 |
| Small attention, Fixed 8 | +0.60885 | +0.20364 | -0.83352 | -0.10652 | +0.65816 | -0.53369 | +0.41637 |
| Small attention, Adaptive 8/16 | +0.64626 | +0.20175 | -0.83762 | -0.10087 | +0.67730 | -0.52594 | +0.42646 |
| Small signed, Fixed 8 | +0.63534 | +0.15708 | -0.83783 | -0.10297 | +0.65030 | -0.54177 | +0.46348 |
| Small signed, Adaptive 8/16 | +0.65499 | +0.19456 | -0.83448 | -0.07321 | +0.65362 | -0.53806 | +0.47437 |
| Medium original, Fixed 8 | +0.57501 | +0.16317 | -0.83504 | -0.12982 | +0.65938 | -0.53590 | +0.48310 |
| Medium original, Adaptive 8/16 | +0.61026 | +0.24553 | -0.83623 | -0.13423 | +0.67904 | -0.56178 | +0.49855 |
| Medium attention, Fixed 8 | +0.51699 | +0.16382 | -0.82871 | -0.07049 | +0.66858 | -0.53146 | +0.49907 |
| Medium attention, Adaptive 8/16 | +0.54321 | +0.18319 | -0.83115 | -0.13835 | +0.67195 | -0.54569 | +0.54494 |
| Medium signed, Fixed 8 | +0.63820 | +0.13934 | -0.82741 | -0.13675 | +0.66113 | -0.51882 | +0.49679 |
| Medium signed, Adaptive 8/16 | +0.65122 | +0.17642 | -0.82326 | -0.13120 | +0.67117 | -0.53198 | +0.51252 |
| Large original, Fixed 8 | +0.59439 | +0.16804 | -0.83420 | -0.03675 | +0.64742 | -0.53815 | +0.46940 |
| Large original, Adaptive 8/16 | +0.62357 | +0.23409 | -0.83308 | -0.02907 | +0.66512 | -0.55173 | +0.48203 |
| Large attention, Fixed 8 | +0.60908 | +0.17522 | -0.83513 | -0.12716 | +0.66467 | -0.52762 | +0.46110 |
| Large attention, Adaptive 8/16 | +0.61567 | +0.19787 | -0.82723 | -0.10892 | +0.65931 | -0.52690 | +0.41901 |
| Large signed, Fixed 8 | +0.62164 | +0.16632 | -0.82772 | -0.17609 | +0.66933 | -0.54242 | +0.41887 |
| Large signed, Adaptive 8/16 | +0.60831 | +0.20250 | -0.83270 | -0.11602 | +0.65740 | -0.54871 | +0.45995 |
| Largest original, Fixed 8 | +0.43953 | +0.17709 | -0.83362 | -0.13267 | +0.63921 | -0.51906 | +0.32773 |
| Largest original, Adaptive 8/16 | +0.47205 | +0.18788 | -0.83870 | -0.06133 | +0.65323 | -0.53032 | +0.35553 |
| Largest attention, Fixed 8 | +0.60336 | +0.10592 | -0.82713 | -0.09439 | +0.65489 | -0.53972 | +0.28714 |
| Largest attention, Adaptive 8/16 | +0.60750 | +0.15200 | -0.82368 | -0.09538 | +0.64803 | -0.55041 | +0.33507 |
| Largest signed, Fixed 8 | +0.60961 | +0.10749 | -0.82786 | -0.15666 | +0.65135 | -0.51594 | +0.31633 |
| Largest signed, Adaptive 8/16 | +0.62103 | +0.13625 | -0.82820 | -0.14454 | +0.64928 | -0.54057 | +0.33969 |

</details>

<details>
<summary>40 ms reward by body</summary>

| Model | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12612 | +0.49330 | -0.53267 | +0.39439 |
| Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Replay original, Fixed 8 | -0.16233 | +0.11243 | -0.81647 | -0.12196 | +0.49330 | -0.53267 | +0.39439 |
| Replay original, Adaptive 8/16 | -0.11657 | +0.15820 | -0.82896 | -0.11270 | +0.50371 | -0.53845 | +0.41621 |
| Replay attention, Fixed 8 | +0.19664 | +0.09725 | -0.82607 | -0.21226 | +0.53645 | -0.53492 | +0.31258 |
| Replay attention, Adaptive 8/16 | +0.24983 | +0.12815 | -0.83160 | -0.23026 | +0.54213 | -0.53355 | +0.30356 |
| Replay signed, Fixed 8 | +0.33944 | +0.13929 | -0.83124 | -0.18667 | +0.57535 | -0.51593 | +0.40127 |
| Replay signed, Adaptive 8/16 | +0.37863 | +0.18179 | -0.83338 | -0.20487 | +0.58705 | -0.52576 | +0.37884 |
| Fresh original, Fixed 8 | -0.17451 | +0.12498 | -0.82733 | -0.16460 | +0.50012 | -0.54199 | +0.37057 |
| Fresh original, Adaptive 8/16 | -0.18775 | +0.12314 | -0.83073 | -0.19163 | +0.51579 | -0.54137 | +0.37868 |
| Fresh attention, Fixed 8 | +0.23454 | +0.10116 | -0.82747 | -0.21799 | +0.57061 | -0.55020 | +0.40523 |
| Fresh attention, Adaptive 8/16 | +0.21825 | +0.11605 | -0.83344 | -0.21872 | +0.56321 | -0.55137 | +0.38208 |
| Fresh signed, Fixed 8 | +0.30409 | +0.13263 | -0.82773 | -0.19651 | +0.57002 | -0.54737 | +0.28304 |
| Fresh signed, Adaptive 8/16 | +0.33955 | +0.14788 | -0.82351 | -0.22873 | +0.58944 | -0.54466 | +0.37391 |
| Small original, Fixed 8 | +0.01782 | +0.08435 | -0.82661 | -0.14430 | +0.59724 | -0.53941 | +0.40019 |
| Small original, Adaptive 8/16 | +0.07050 | +0.13374 | -0.82812 | -0.20380 | +0.60421 | -0.53806 | +0.39800 |
| Small attention, Fixed 8 | +0.36529 | +0.09522 | -0.82607 | -0.21318 | +0.60618 | -0.53740 | +0.33281 |
| Small attention, Adaptive 8/16 | +0.39557 | +0.14359 | -0.82723 | -0.20386 | +0.63297 | -0.54363 | +0.37786 |
| Small signed, Fixed 8 | +0.42740 | +0.19725 | -0.82642 | -0.16707 | +0.62196 | -0.53408 | +0.37072 |
| Small signed, Adaptive 8/16 | +0.44913 | +0.18128 | -0.82756 | -0.18503 | +0.63712 | -0.53653 | +0.41413 |
| Medium original, Fixed 8 | +0.20126 | +0.10583 | -0.82338 | -0.20601 | +0.58668 | -0.54792 | +0.39672 |
| Medium original, Adaptive 8/16 | +0.18389 | +0.13649 | -0.82517 | -0.21190 | +0.60061 | -0.55551 | +0.38776 |
| Medium attention, Fixed 8 | +0.35100 | +0.11361 | -0.82640 | -0.16103 | +0.63070 | -0.53569 | +0.39030 |
| Medium attention, Adaptive 8/16 | +0.36581 | +0.14256 | -0.82538 | -0.18685 | +0.62031 | -0.53663 | +0.43377 |
| Medium signed, Fixed 8 | +0.41685 | +0.12623 | -0.83155 | -0.20537 | +0.62978 | -0.54242 | +0.37451 |
| Medium signed, Adaptive 8/16 | +0.42980 | +0.16657 | -0.82811 | -0.23431 | +0.63555 | -0.55071 | +0.33949 |
| Large original, Fixed 8 | +0.29344 | +0.16187 | -0.82663 | -0.15911 | +0.59244 | -0.53619 | +0.38096 |
| Large original, Adaptive 8/16 | +0.29044 | +0.18961 | -0.82850 | -0.15178 | +0.59829 | -0.52430 | +0.43452 |
| Large attention, Fixed 8 | +0.37916 | +0.08815 | -0.82447 | -0.20047 | +0.60996 | -0.52748 | +0.33975 |
| Large attention, Adaptive 8/16 | +0.41396 | +0.14411 | -0.82787 | -0.21918 | +0.62486 | -0.54425 | +0.36357 |
| Large signed, Fixed 8 | +0.46182 | +0.13165 | -0.82714 | -0.23999 | +0.61935 | -0.53597 | +0.36149 |
| Large signed, Adaptive 8/16 | +0.47777 | +0.19168 | -0.82930 | -0.22297 | +0.61245 | -0.54537 | +0.36667 |
| Largest original, Fixed 8 | +0.14753 | +0.06733 | -0.82192 | -0.17650 | +0.57345 | -0.52753 | +0.20957 |
| Largest original, Adaptive 8/16 | +0.19472 | +0.11312 | -0.82463 | -0.22921 | +0.59810 | -0.53362 | +0.18723 |
| Largest attention, Fixed 8 | +0.37710 | +0.09276 | -0.82906 | -0.21275 | +0.59746 | -0.53323 | +0.22929 |
| Largest attention, Adaptive 8/16 | +0.42863 | +0.14424 | -0.82451 | -0.20705 | +0.61949 | -0.54913 | +0.26630 |
| Largest signed, Fixed 8 | +0.37680 | +0.07490 | -0.82496 | -0.26731 | +0.60067 | -0.52719 | +0.26198 |
| Largest signed, Adaptive 8/16 | +0.41330 | +0.12722 | -0.82936 | -0.24179 | +0.61470 | -0.53337 | +0.27687 |

</details>

## Which settings qualified?

Against **each** CPU reference, require higher ordinary and delayed
reward with at least four of six paired wins at each timing. Minimum
is the lowest combined change after leaving out any one body. It must
also be positive. Losses flag ordinary bodies and goal checks that fell
in the mean and in at least five fits. Rank qualifiers by fewer losses,
then fewer increases in ordinary failure types across both comparisons,
then the highest worst timing gain, then the setting key.

Of 34 alternatives, 17 raised both means against both references.
Of those, 13 also met the paired win requirement.
**6 passed all checks**, including dropping each body in turn.
Both original GPU replays are calibration controls and cannot qualify.

Settings that passed all checks

- Small original, Fixed 8
- Small original, Adaptive 8/16
- Small signed, Adaptive 8/16
- Medium attention, Fixed 8
- Medium attention, Adaptive 8/16
- Large original, Adaptive 8/16

<details>
<summary>Selection against CPU Fixed 8</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Replay attention, Fixed 8 | -0.01220 | +0.02959 | 1 / 3 | +2 / +28 / -1 | +6 / +22 / -5 | -0.02388 | Telescoping arm | Cart and pole, Tracker |
| Replay attention, Adaptive 8/16 | -0.00802 | +0.03796 | 2 / 6 | +8 / +27 / +6 | +3 / +26 / +0 | -0.02423 | Telescoping arm | Moving benefit |
| Replay signed, Fixed 8 | +0.00894 | +0.07985 | 4 / 6 | +6 / +26 / +6 | +4 / +15 / -5 | +0.00060 | Telescoping arm | Reaching arm, Cart and pole |
| Replay signed, Adaptive 8/16 | +0.00919 | +0.08568 | 4 / 6 | +7 / +19 / +8 | +8 / +21 / +6 | -0.00130 | Telescoping arm | Moving, Moving benefit |
| Fresh original, Fixed 8 | -0.02850 | -0.01076 | 2 / 3 | +6 / +38 / +10 | +0 / +11 / -1 | -0.02534 | Rover | Cart and pole, Quadcopter |
| Fresh original, Adaptive 8/16 | -0.01041 | -0.01377 | 2 / 1 | +5 / +29 / +10 | +1 / +18 / +0 | -0.01721 | Rover | Quadcopter |
| Fresh attention, Fixed 8 | -0.01798 | +0.05048 | 1 / 6 | +8 / +15 / +5 | +5 / +25 / -1 | -0.02019 | Telescoping arm | Reaching arm, Cart and pole |
| Fresh attention, Adaptive 8/16 | -0.00470 | +0.04479 | 2 / 6 | +2 / +10 / +5 | +9 / +25 / +4 | -0.01342 | Telescoping arm | Quadcopter, Moving benefit |
| Fresh signed, Fixed 8 | -0.01786 | +0.05081 | 2 / 5 | +11 / +24 / +7 | +8 / +18 / +3 | -0.02286 | Telescoping arm | Reaching arm, Cart and pole, Ring, Moving benefit |
| Fresh signed, Adaptive 8/16 | -0.00068 | +0.07019 | 3 / 5 | +10 / +15 / +5 | +7 / +27 / +3 | -0.00640 | Telescoping arm | Cart and pole, Moving benefit |
| Small original, Fixed 8 | +0.03512 | +0.03239 | 5 / 6 | +1 / -13 / -1 | +0 / +8 / -4 | +0.01466 | Telescoping arm | None |
| Small original, Adaptive 8/16 | +0.03828 | +0.03913 | 5 / 6 | +0 / +7 / +7 | +5 / +23 / +1 | +0.01543 | Telescoping arm | Moving |
| Small attention, Fixed 8 | +0.00763 | +0.06576 | 4 / 6 | +1 / +23 / +2 | +10 / +23 / -3 | -0.01273 | Telescoping arm | Cart and pole |
| Small attention, Adaptive 8/16 | +0.01821 | +0.08753 | 5 / 6 | +3 / +22 / +7 | +10 / +22 / +3 | +0.00050 | Telescoping arm | None |
| Small signed, Fixed 8 | +0.00911 | +0.10389 | 4 / 6 | +10 / +23 / +4 | +5 / +14 / -8 | +0.00299 | Telescoping arm | Quadcopter |
| Small signed, Adaptive 8/16 | +0.02456 | +0.11000 | 5 / 6 | +1 / +15 / +8 | +5 / +18 / +2 | +0.01212 | Telescoping arm | Cart and pole |
| Medium original, Fixed 8 | +0.00286 | +0.05009 | 3 / 6 | +4 / +29 / +6 | +6 / +19 / +1 | -0.00817 | Telescoping arm | Quadcopter |
| Medium original, Adaptive 8/16 | +0.02018 | +0.05052 | 4 / 6 | +5 / +29 / +12 | +4 / +22 / +5 | +0.00070 | Telescoping arm | Cart and pole, Quadcopter, Moving, Moving benefit |
| Medium attention, Fixed 8 | +0.00828 | +0.08571 | 4 / 6 | +4 / +14 / -1 | +3 / +13 / -2 | +0.00812 | Telescoping arm | Cart and pole, Moving benefit |
| Medium attention, Adaptive 8/16 | +0.00975 | +0.09301 | 5 / 6 | +2 / +32 / +5 | +3 / +21 / +0 | +0.00982 | Telescoping arm | Cart and pole, Quadcopter, Moving benefit |
| Medium signed, Fixed 8 | +0.01323 | +0.08650 | 4 / 6 | -3 / +30 / +4 | +9 / +23 / -2 | -0.00411 | Telescoping arm | Cart and pole |
| Medium signed, Adaptive 8/16 | +0.02357 | +0.08511 | 4 / 6 | -4 / +28 / +5 | +5 / +28 / +1 | -0.00106 | Telescoping arm | Cart and pole |
| Large original, Fixed 8 | +0.01576 | +0.07775 | 6 / 6 | +4 / +9 / +10 | +9 / +8 / +1 | +0.00619 | Telescoping arm | Cart and pole |
| Large original, Adaptive 8/16 | +0.03301 | +0.09225 | 6 / 6 | +0 / +5 / +12 | +3 / +9 / +2 | +0.02253 | Telescoping arm | Quadcopter, Moving benefit |
| Large attention, Fixed 8 | +0.00861 | +0.07172 | 3 / 6 | +2 / +29 / -1 | +9 / +19 / +0 | -0.00986 | Telescoping arm | Cart and pole |
| Large attention, Adaptive 8/16 | +0.00985 | +0.08467 | 4 / 6 | -4 / +25 / +3 | +9 / +27 / +4 | -0.00503 | Telescoping arm | Cart and pole, Moving benefit |
| Large signed, Fixed 8 | -0.00428 | +0.08695 | 2 / 6 | +4 / +42 / +7 | +2 / +30 / +4 | -0.01643 | Telescoping arm | Reaching arm, Cart and pole, Quadcopter |
| Large signed, Adaptive 8/16 | +0.01012 | +0.09834 | 4 / 6 | +1 / +23 / +12 | +1 / +25 / +4 | -0.00160 | Telescoping arm | Cart and pole, Moving benefit |
| Largest original, Fixed 8 | -0.03738 | +0.01563 | 4 / 5 | +4 / +29 / -3 | +8 / +13 / -4 | -0.03598 | Telescoping arm | Cart and pole, Moving benefit |
| Largest original, Adaptive 8/16 | -0.01736 | +0.02045 | 4 / 5 | +4 / +13 / +9 | +5 / +28 / +1 | -0.02813 | Telescoping arm | Moving, Moving benefit |
| Largest attention, Fixed 8 | -0.02426 | +0.05129 | 2 / 5 | -3 / +20 / +2 | +6 / +24 / +3 | -0.04030 | Telescoping arm | Quadcopter |
| Largest attention, Adaptive 8/16 | -0.01239 | +0.07363 | 4 / 5 | -6 / +23 / +8 | +5 / +24 / +6 | -0.02499 | Telescoping arm | Quadcopter |
| Largest signed, Fixed 8 | -0.02508 | +0.04748 | 2 / 5 | +1 / +35 / +0 | +3 / +37 / +0 | -0.04350 | Telescoping arm | Reaching arm, Cart and pole |
| Largest signed, Adaptive 8/16 | -0.01813 | +0.06643 | 2 / 5 | +1 / +33 / +10 | +8 / +30 / +3 | -0.03239 | Telescoping arm | Cart and pole |

</details>

<details>
<summary>Selection against CPU Adaptive 8/16</summary>

| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |
| Replay attention, Fixed 8 | -0.01997 | +0.01261 | 1 / 3 | -4 / +26 / -4 | +5 / +25 / -9 | -0.03102 | Telescoping arm | Reaching arm, Cart and pole, Tracker, Ring, Ring feedback benefit, After reversal |
| Replay attention, Adaptive 8/16 | -0.01580 | +0.02098 | 1 / 5 | +2 / +25 / +3 | +2 / +29 / -4 | -0.03136 | Telescoping arm | Reaching arm, Cart and pole |
| Replay signed, Fixed 8 | +0.00116 | +0.06287 | 3 / 6 | +0 / +24 / +3 | +3 / +18 / -9 | -0.00653 | Telescoping arm | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Replay signed, Adaptive 8/16 | +0.00142 | +0.06870 | 4 / 6 | +1 / +17 / +5 | +7 / +24 / +2 | -0.00844 | Telescoping arm | Reaching arm, Cart and pole |
| Fresh original, Fixed 8 | -0.03628 | -0.02774 | 1 / 2 | +0 / +36 / +7 | -1 / +14 / -5 | -0.03781 | Rover | Planar drone, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Fresh original, Adaptive 8/16 | -0.01819 | -0.03076 | 2 / 1 | -1 / +27 / +7 | +0 / +21 / -4 | -0.02968 | Rover | Reaching arm, Cart and pole, Quadcopter |
| Fresh attention, Fixed 8 | -0.02575 | +0.03349 | 1 / 4 | +2 / +13 / +2 | +4 / +28 / -5 | -0.02733 | Telescoping arm | Reaching arm, Ring, Ring feedback benefit, After reversal |
| Fresh attention, Adaptive 8/16 | -0.01248 | +0.02780 | 2 / 5 | -4 / +8 / +2 | +8 / +28 / +0 | -0.02055 | Telescoping arm | Reaching arm |
| Fresh signed, Fixed 8 | -0.02564 | +0.03382 | 0 / 5 | +5 / +22 / +4 | +7 / +21 / -1 | -0.02999 | Telescoping arm | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Fresh signed, Adaptive 8/16 | -0.00846 | +0.05321 | 3 / 5 | +4 / +13 / +2 | +6 / +30 / -1 | -0.01354 | Telescoping arm | Reaching arm, Cart and pole |
| Small original, Fixed 8 | +0.02734 | +0.01541 | 6 / 5 | -5 / -15 / -4 | -1 / +11 / -8 | +0.00752 | Telescoping arm | Reaching arm, Ring, Ring feedback benefit, After reversal |
| Small original, Adaptive 8/16 | +0.03050 | +0.02215 | 5 / 4 | -6 / +5 / +4 | +4 / +26 / -3 | +0.00829 | Telescoping arm | Quadcopter |
| Small attention, Fixed 8 | -0.00014 | +0.04878 | 4 / 6 | -5 / +21 / -1 | +9 / +26 / -7 | -0.01987 | Telescoping arm | Cart and pole, Quadcopter, Ring, After reversal |
| Small attention, Adaptive 8/16 | +0.01043 | +0.07055 | 4 / 6 | -3 / +20 / +4 | +9 / +25 / -1 | -0.00664 | Telescoping arm | Cart and pole |
| Small signed, Fixed 8 | +0.00133 | +0.08690 | 4 / 6 | +4 / +21 / +1 | +4 / +17 / -12 | -0.00415 | Telescoping arm | Planar drone, Cart and pole, Quadcopter, Ring |
| Small signed, Adaptive 8/16 | +0.01678 | +0.09302 | 5 / 6 | -5 / +13 / +5 | +4 / +21 / -2 | +0.00498 | Telescoping arm | None |
| Medium original, Fixed 8 | -0.00492 | +0.03311 | 2 / 6 | -2 / +27 / +3 | +5 / +22 / -3 | -0.01530 | Telescoping arm | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Medium original, Adaptive 8/16 | +0.01240 | +0.03354 | 5 / 6 | -1 / +27 / +9 | +3 / +25 / +1 | -0.00644 | Telescoping arm | Planar drone |
| Medium attention, Fixed 8 | +0.00050 | +0.06872 | 5 / 6 | -2 / +12 / -4 | +2 / +16 / -6 | +0.00099 | Telescoping arm | Reaching arm, Ring, Ring feedback benefit, After reversal |
| Medium attention, Adaptive 8/16 | +0.00197 | +0.07602 | 4 / 5 | -4 / +30 / +2 | +2 / +24 / -4 | +0.00268 | Telescoping arm | Quadcopter |
| Medium signed, Fixed 8 | +0.00545 | +0.06951 | 4 / 6 | -9 / +28 / +1 | +8 / +26 / -6 | -0.01125 | Telescoping arm | Cart and pole, Ring, After reversal |
| Medium signed, Adaptive 8/16 | +0.01580 | +0.06812 | 5 / 6 | -10 / +26 / +2 | +4 / +31 / -3 | -0.00819 | Telescoping arm | Cart and pole |
| Large original, Fixed 8 | +0.00798 | +0.06076 | 4 / 6 | -2 / +7 / +7 | +8 / +11 / -3 | -0.00095 | Telescoping arm | Ring, Ring feedback benefit, After reversal |
| Large original, Adaptive 8/16 | +0.02523 | +0.07526 | 6 / 6 | -6 / +3 / +9 | +2 / +12 / -2 | +0.01539 | Telescoping arm | Quadcopter |
| Large attention, Fixed 8 | +0.00084 | +0.05474 | 3 / 5 | -4 / +27 / -4 | +8 / +22 / -4 | -0.01700 | Telescoping arm | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Large attention, Adaptive 8/16 | +0.00207 | +0.06768 | 3 / 6 | -10 / +23 / +0 | +8 / +30 / +0 | -0.01217 | Telescoping arm | Cart and pole |
| Large signed, Fixed 8 | -0.01205 | +0.06997 | 2 / 6 | -2 / +40 / +4 | +1 / +33 / +0 | -0.02356 | Telescoping arm | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Large signed, Adaptive 8/16 | +0.00235 | +0.08136 | 3 / 6 | -5 / +21 / +9 | +0 / +28 / +0 | -0.00874 | Telescoping arm | Cart and pole, Quadcopter |
| Largest original, Fixed 8 | -0.04516 | -0.00136 | 4 / 5 | -2 / +27 / -6 | +7 / +16 / -8 | -0.04311 | Telescoping arm | Cart and pole, Ring, Ring feedback benefit, After reversal |
| Largest original, Adaptive 8/16 | -0.02514 | +0.00347 | 4 / 5 | -2 / +11 / +6 | +4 / +31 / -3 | -0.03527 | Telescoping arm | Planar drone, Moving |
| Largest attention, Fixed 8 | -0.03203 | +0.03431 | 1 / 5 | -9 / +18 / -1 | +5 / +27 / -1 | -0.04744 | Telescoping arm | Reaching arm, Ring, After reversal |
| Largest attention, Adaptive 8/16 | -0.02017 | +0.05665 | 2 / 5 | -12 / +21 / +5 | +4 / +27 / +2 | -0.03212 | Telescoping arm | Cart and pole, Rover |
| Largest signed, Fixed 8 | -0.03285 | +0.03050 | 1 / 5 | -5 / +33 / -3 | +2 / +40 / -4 | -0.05064 | Telescoping arm | Reaching arm, Cart and pole, Rover, Ring, Ring feedback benefit, After reversal |
| Largest signed, Adaptive 8/16 | -0.02591 | +0.04945 | 0 / 5 | -5 / +31 / +7 | +7 / +33 / -1 | -0.03952 | Telescoping arm | Reaching arm, Cart and pole, Rover |

</details>

## What did training cost?

Measured on NVIDIA GeForce RTX 4080 SUPER with PyTorch 2.13.0+cu130 and CUDA 13.0.
Setup includes transfer, warm-up, graph capture and optimizer preparation.
Training covers 8,192 updates and copying results back to the CPU, timed
with synchronization. Medians and ranges use six fits. Peak gives the
largest recorded GPU tensor memory use in MiB across those fits.
Data generation, checkpoint checks and CPU control are outside these
timings. They do not measure decision latency or equalize compute.

| Predictor | Weights | Visits | Batch | Pairs processed | Setup s | Training s | Range s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay original | 4,058 | 4,096 | 32 | 262,144 | 0.167 | 3.32 | 3.29–3.33 | 34.6 |
| Replay attention | 4,073 | 4,096 | 32 | 262,144 | 0.214 | 4.87 | 4.85–4.87 | 34.9 |
| Replay signed | 4,073 | 4,096 | 32 | 262,144 | 0.161 | 4.85 | 4.83–4.85 | 34.9 |
| Fresh original | 4,058 | 32,768 | 32 | 262,144 | 0.216 | 3.32 | 3.30–3.32 | 136.7 |
| Fresh attention | 4,073 | 32,768 | 32 | 262,144 | 0.203 | 4.87 | 4.85–4.88 | 137.2 |
| Fresh signed | 4,073 | 32,768 | 32 | 262,144 | 0.171 | 4.85 | 4.84–4.86 | 137.2 |
| Small original | 4,058 | 32,768 | 256 | 2,097,152 | 0.197 | 4.34 | 4.32–4.34 | 165.4 |
| Small attention | 4,073 | 32,768 | 256 | 2,097,152 | 0.237 | 8.09 | 8.06–8.10 | 167.8 |
| Small signed | 4,073 | 32,768 | 256 | 2,097,152 | 0.266 | 8.08 | 8.07–8.09 | 167.8 |
| Medium original | 49,818 | 32,768 | 256 | 2,097,152 | 0.193 | 4.94 | 4.93–4.95 | 185.7 |
| Medium attention | 49,913 | 32,768 | 256 | 2,097,152 | 0.294 | 8.30 | 8.29–8.31 | 187.5 |
| Medium signed | 49,913 | 32,768 | 256 | 2,097,152 | 0.261 | 8.28 | 8.27–8.29 | 187.5 |
| Large original | 277,818 | 32,768 | 256 | 2,097,152 | 0.273 | 6.51 | 6.49–6.53 | 226.6 |
| Large attention | 276,602 | 32,768 | 256 | 2,097,152 | 0.304 | 10.28 | 10.27–10.31 | 232.5 |
| Large signed | 276,602 | 32,768 | 256 | 2,097,152 | 0.255 | 10.26 | 10.25–10.30 | 232.5 |
| Largest original | 1,079,610 | 32,768 | 256 | 2,097,152 | 0.231 | 10.31 | 10.30–10.33 | 308.2 |
| Largest attention | 1,075,130 | 32,768 | 256 | 2,097,152 | 0.378 | 14.79 | 14.77–14.81 | 317.0 |
| Largest signed | 1,075,130 | 32,768 | 256 | 2,097,152 | 0.348 | 14.76 | 14.75–14.80 | 317.0 |

[Training and visits](./data/scale.json) · [Measured times](./data/scale-times.json) ·
[Training code](../../lab/continual/attention/scale.py) ·
[Validation and selection](../../lab/continual/attention/scale_choice.py)

Regenerate with `.venv/bin/python -m lab.continual.attention.scale_choice`.
Use `--check` to verify this report. Adding `--verify lab/.cache/r7/scale`
checks every local weight file and regenerates the data hashes, including
the exact original data prefix. Neither option trains or evaluates a policy.

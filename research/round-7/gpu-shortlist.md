# Which six exact files will share the next starts?

**One exploratory choice per training seed.** The [file protocol](gpu-files-protocol.md)
was locked at `ce54533` after partial development results were visible.
It compares all 108 GPU files under both feedback rules, including the
two original replays. The [training recipe decision](scale.md) is separate.

Each row uses four starts for each of seven bodies. Compare a file only
to the double-precision Adaptive 8/16 controller trained with the same
seed, which saw those same starts. Higher scores are better. The smaller
gain is the lower of the two differences at ordinary and 40 ms motor delay.

| Fit | Chosen controller | Weights | Ordinary | 40 ms | Ordinary gain | 40 ms gain | Smaller gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 340 | Small original, Fixed 8 | 4,058 | +0.14305 | -0.00699 | +0.05456 | +0.04296 | +0.04296 |
| 341 | Large original, Adaptive 8/16 | 277,818 | +0.09588 | -0.02720 | +0.04815 | +0.05812 | +0.04815 |
| 342 | Medium signed, Adaptive 8/16 | 49,913 | +0.07652 | -0.00086 | +0.07173 | +0.09290 | +0.07173 |
| 343 | Largest original, Adaptive 8/16 | 1,079,610 | +0.13337 | +0.01450 | +0.04695 | +0.10081 | +0.04695 |
| 344 | Small signed, Adaptive 8/16 | 4,073 | +0.08012 | -0.01709 | +0.03745 | +0.05237 | +0.03745 |
| 345 | Small original, Adaptive 8/16 | 4,058 | +0.12692 | -0.01905 | +0.04190 | +0.04066 | +0.04066 |

## Frozen identities

The full case key includes the feedback rule. That rule is applied
when loading the file and cannot be recovered from the weights alone.

| Fit | Case and rule | SHA-256 of the trained file |
| ---: | --- | --- |
| 340 | `small-original/fixed8` | `73078237a155860c631cf95157725f37e82c1623cf7f357c564a643ab2f60d7d` |
| 341 | `large-original/adaptive` | `78a1bee8bad33a13e3d405206b605eceb85e353dc389fd590cb247bfeddc7834` |
| 342 | `medium-signed/adaptive` | `37f7947a76f57fa235382c24d6e5518cde01a747ad13abdeab7a66a2830b5835` |
| 343 | `largest-original/adaptive` | `79f691c493892ed2cab2fcf27d17fd10997970d40a420bcbdf94b077fb32fbd6` |
| 344 | `small-signed/adaptive` | `55aac4d4a780fd44a160e6b6551d6b2bbc53c067223cc227e31df1a31a4c0f01` |
| 345 | `small-original/adaptive` | `71b934b934a80580e799e9965bdf93386dbcec88639f0b8932e517ecb23dcaf4` |

## All 216 options on their own development starts

Maximize the smaller gain. Break ties by fewer kinds of increased
ordinary failures relative to that seed's Adaptive control, higher average
gain, fewer weights and case key. All comparisons use unrounded scores.
Counts list planar drone crashes, cart falls and quadcopter crashes.
The first row in each group gives the CPU reference. Only GPU rows compete.

<details>
<summary>Fit 340 on starts 44000–44003</summary>

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16 | +0.08849 | -0.04995 | +0.00000 | 49 / 45 / 42 | 50 / 44 / 43 |
| Small original, Fixed 8 | +0.14305 | -0.00699 | +0.04296 | 48 / 33 / 38 | 48 / 37 / 42 |
| Small signed, Adaptive 8/16 | +0.12465 | +0.03650 | +0.03616 | 47 / 41 / 42 | 48 / 47 / 42 |
| Large signed, Adaptive 8/16 | +0.11575 | +0.05286 | +0.02726 | 48 / 39 / 42 | 48 / 47 / 43 |
| Small attention, Adaptive 8/16 | +0.10916 | +0.05608 | +0.02067 | 48 / 37 / 41 | 50 / 43 / 43 |
| Medium attention, Adaptive 8/16 | +0.10519 | +0.06536 | +0.01670 | 50 / 42 / 42 | 48 / 46 / 42 |
| Large original, Adaptive 8/16 | +0.10211 | +0.03580 | +0.01362 | 49 / 36 / 41 | 47 / 44 / 43 |
| Large original, Fixed 8 | +0.10171 | +0.01386 | +0.01323 | 49 / 37 / 42 | 48 / 43 / 41 |
| Largest original, Fixed 8 | +0.10128 | -0.00110 | +0.01280 | 50 / 44 / 41 | 48 / 46 / 43 |
| Small original, Adaptive 8/16 | +0.14769 | -0.03837 | +0.01158 | 49 / 34 / 41 | 47 / 46 / 41 |
| Medium original, Adaptive 8/16 | +0.09752 | +0.02720 | +0.00903 | 50 / 45 / 42 | 50 / 49 / 43 |
| Small signed, Fixed 8 | +0.09618 | +0.04000 | +0.00769 | 50 / 40 / 40 | 47 / 47 / 41 |
| Replay original, Fixed 8 | +0.09984 | -0.04514 | +0.00481 | 48 / 42 / 40 | 47 / 45 / 41 |
| Medium signed, Adaptive 8/16 | +0.09221 | +0.02134 | +0.00372 | 50 / 44 / 41 | 50 / 44 / 42 |
| Medium attention, Fixed 8 | +0.09022 | +0.04338 | +0.00173 | 50 / 43 / 38 | 49 / 46 / 41 |
| Replay original, Adaptive 8/16 | +0.08849 | -0.04995 | +0.00000 | 49 / 45 / 42 | 50 / 44 / 43 |
| Replay attention, Fixed 8 | +0.08872 | -0.05464 | -0.00469 | 46 / 47 / 41 | 52 / 47 / 40 |
| Replay attention, Adaptive 8/16 | +0.08337 | -0.04441 | -0.00511 | 48 / 46 / 42 | 50 / 47 / 42 |
| Medium signed, Fixed 8 | +0.08302 | +0.02527 | -0.00547 | 49 / 45 / 41 | 48 / 47 / 43 |
| Replay signed, Fixed 8 | +0.07354 | -0.01984 | -0.01495 | 48 / 48 / 40 | 49 / 50 / 41 |
| Replay signed, Adaptive 8/16 | +0.07325 | -0.00407 | -0.01524 | 50 / 47 / 44 | 48 / 46 / 43 |
| Medium original, Fixed 8 | +0.07301 | -0.00802 | -0.01548 | 49 / 48 / 41 | 51 / 49 / 41 |
| Largest original, Adaptive 8/16 | +0.07154 | -0.00015 | -0.01695 | 49 / 48 / 43 | 48 / 51 / 42 |
| Large attention, Fixed 8 | +0.06412 | +0.01484 | -0.02437 | 48 / 44 / 40 | 48 / 48 / 43 |
| Fresh attention, Fixed 8 | +0.06179 | -0.01407 | -0.02670 | 51 / 44 / 40 | 49 / 47 / 40 |
| Large signed, Fixed 8 | +0.05966 | +0.03822 | -0.02883 | 48 / 51 / 40 | 48 / 49 / 44 |
| Small attention, Fixed 8 | +0.05820 | +0.04656 | -0.03029 | 49 / 42 / 41 | 49 / 45 / 42 |
| Large attention, Adaptive 8/16 | +0.05473 | +0.04178 | -0.03376 | 46 / 44 / 40 | 50 / 48 / 42 |
| Fresh attention, Adaptive 8/16 | +0.05151 | -0.01857 | -0.03698 | 50 / 48 / 42 | 50 / 50 / 45 |
| Fresh signed, Adaptive 8/16 | +0.04697 | -0.00594 | -0.04152 | 51 / 46 / 42 | 50 / 49 / 41 |
| Fresh original, Adaptive 8/16 | +0.04066 | -0.06831 | -0.04783 | 49 / 46 / 41 | 49 / 48 / 43 |
| Fresh original, Fixed 8 | +0.03426 | -0.07161 | -0.05423 | 50 / 50 / 41 | 49 / 45 / 42 |
| Fresh signed, Fixed 8 | +0.03353 | -0.00919 | -0.05496 | 52 / 48 / 41 | 48 / 48 / 43 |
| Largest signed, Adaptive 8/16 | +0.01564 | -0.05560 | -0.07285 | 50 / 46 / 42 | 51 / 50 / 42 |
| Largest signed, Fixed 8 | -0.00971 | -0.06631 | -0.09820 | 51 / 48 / 41 | 50 / 50 / 44 |
| Largest attention, Fixed 8 | -0.00993 | -0.07025 | -0.09842 | 49 / 40 / 40 | 49 / 49 / 42 |
| Largest attention, Adaptive 8/16 | -0.01821 | -0.05546 | -0.10670 | 48 / 46 / 41 | 49 / 50 / 41 |

</details>

<details>
<summary>Fit 341 on starts 44004–44007</summary>

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16 | +0.04773 | -0.08531 | +0.00000 | 49 / 39 / 40 | 50 / 47 / 40 |
| Large original, Adaptive 8/16 | +0.09588 | -0.02720 | +0.04815 | 47 / 39 / 44 | 49 / 48 / 43 |
| Large original, Fixed 8 | +0.08613 | -0.04076 | +0.03840 | 50 / 38 / 43 | 53 / 46 / 42 |
| Largest original, Adaptive 8/16 | +0.08399 | -0.04619 | +0.03626 | 50 / 36 / 40 | 50 / 49 / 41 |
| Large attention, Adaptive 8/16 | +0.08313 | -0.02453 | +0.03539 | 50 / 40 / 41 | 54 / 46 / 41 |
| Replay signed, Fixed 8 | +0.07069 | -0.01741 | +0.02296 | 51 / 42 / 43 | 51 / 48 / 41 |
| Replay signed, Adaptive 8/16 | +0.06967 | -0.01251 | +0.02194 | 48 / 46 / 39 | 52 / 50 / 44 |
| Large signed, Adaptive 8/16 | +0.06910 | +0.02264 | +0.02137 | 50 / 44 / 41 | 52 / 45 / 43 |
| Large attention, Fixed 8 | +0.05068 | -0.04269 | +0.00295 | 49 / 43 / 40 | 51 / 45 / 40 |
| Fresh signed, Adaptive 8/16 | +0.05065 | -0.02628 | +0.00292 | 50 / 35 / 40 | 48 / 50 / 42 |
| Large signed, Fixed 8 | +0.04851 | -0.00142 | +0.00077 | 51 / 46 / 42 | 50 / 48 / 42 |
| Replay original, Adaptive 8/16 | +0.04773 | -0.08531 | +0.00000 | 49 / 39 / 40 | 50 / 47 / 40 |
| Small attention, Adaptive 8/16 | +0.04243 | -0.06335 | -0.00530 | 50 / 48 / 41 | 49 / 50 / 41 |
| Small attention, Fixed 8 | +0.04064 | -0.08190 | -0.00709 | 49 / 43 / 40 | 50 / 53 / 40 |
| Replay attention, Adaptive 8/16 | +0.03857 | -0.07289 | -0.00916 | 50 / 49 / 40 | 48 / 53 / 40 |
| Small original, Adaptive 8/16 | +0.04043 | -0.09573 | -0.01041 | 49 / 41 / 40 | 49 / 47 / 42 |
| Largest signed, Adaptive 8/16 | +0.03728 | -0.04477 | -0.01045 | 48 / 40 / 41 | 49 / 50 / 41 |
| Small signed, Adaptive 8/16 | +0.03547 | -0.00805 | -0.01226 | 47 / 44 / 40 | 52 / 46 / 41 |
| Largest signed, Fixed 8 | +0.03182 | -0.07438 | -0.01591 | 50 / 40 / 39 | 49 / 50 / 40 |
| Medium signed, Adaptive 8/16 | +0.02964 | -0.07187 | -0.01809 | 48 / 45 / 41 | 49 / 50 / 40 |
| Largest original, Fixed 8 | +0.02796 | -0.06792 | -0.01977 | 50 / 47 / 39 | 53 / 45 / 41 |
| Fresh attention, Adaptive 8/16 | +0.02216 | -0.08584 | -0.02557 | 47 / 44 / 41 | 48 / 48 / 43 |
| Replay attention, Fixed 8 | +0.02208 | -0.07569 | -0.02565 | 50 / 49 / 40 | 49 / 50 / 41 |
| Small signed, Fixed 8 | +0.02200 | -0.03267 | -0.02573 | 48 / 47 / 40 | 49 / 46 / 41 |
| Medium original, Fixed 8 | +0.02198 | -0.07921 | -0.02575 | 50 / 43 / 43 | 50 / 49 / 43 |
| Fresh signed, Fixed 8 | +0.01203 | -0.06643 | -0.03570 | 49 / 45 / 41 | 48 / 52 / 41 |
| Medium original, Adaptive 8/16 | +0.00876 | -0.07713 | -0.03897 | 50 / 49 / 45 | 50 / 50 / 43 |
| Replay original, Fixed 8 | +0.05900 | -0.12654 | -0.04122 | 52 / 32 / 40 | 51 / 47 / 40 |
| Small original, Fixed 8 | +0.04939 | -0.12955 | -0.04424 | 50 / 36 / 40 | 49 / 49 / 42 |
| Fresh attention, Fixed 8 | +0.00167 | -0.09138 | -0.04606 | 50 / 46 / 42 | 49 / 50 / 42 |
| Largest attention, Adaptive 8/16 | -0.00495 | -0.04016 | -0.05268 | 45 / 46 / 40 | 51 / 49 / 41 |
| Medium signed, Fixed 8 | -0.00803 | -0.03197 | -0.05576 | 48 / 52 / 41 | 51 / 49 / 41 |
| Largest attention, Fixed 8 | -0.00967 | -0.07881 | -0.05740 | 46 / 43 / 41 | 51 / 51 / 44 |
| Fresh original, Adaptive 8/16 | -0.00803 | -0.14898 | -0.06367 | 50 / 45 / 41 | 48 / 47 / 43 |
| Fresh original, Fixed 8 | -0.02755 | -0.12878 | -0.07528 | 50 / 48 / 41 | 50 / 47 / 40 |
| Medium attention, Fixed 8 | -0.04228 | -0.07877 | -0.09001 | 48 / 42 / 38 | 51 / 45 / 39 |
| Medium attention, Adaptive 8/16 | -0.05672 | -0.10427 | -0.10445 | 51 / 52 / 40 | 50 / 51 / 39 |

</details>

<details>
<summary>Fit 342 on starts 44008–44011</summary>

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16 | +0.00479 | -0.09375 | +0.00000 | 51 / 36 / 42 | 48 / 37 / 42 |
| Medium signed, Adaptive 8/16 | +0.07652 | -0.00086 | +0.07173 | 49 / 38 / 40 | 51 / 47 / 40 |
| Large original, Adaptive 8/16 | +0.06312 | -0.02640 | +0.05832 | 49 / 41 / 42 | 51 / 46 / 40 |
| Largest original, Adaptive 8/16 | +0.08015 | -0.03999 | +0.05376 | 49 / 37 / 41 | 50 / 49 / 43 |
| Medium attention, Adaptive 8/16 | +0.05900 | -0.04147 | +0.05229 | 49 / 46 / 42 | 49 / 50 / 41 |
| Largest attention, Adaptive 8/16 | +0.05588 | -0.01436 | +0.05109 | 49 / 39 / 42 | 49 / 48 / 45 |
| Medium signed, Fixed 8 | +0.05273 | -0.01739 | +0.04794 | 50 / 43 / 40 | 51 / 47 / 41 |
| Large attention, Fixed 8 | +0.05168 | -0.03140 | +0.04689 | 50 / 41 / 38 | 49 / 46 / 41 |
| Large attention, Adaptive 8/16 | +0.04260 | -0.04215 | +0.03781 | 50 / 45 / 39 | 48 / 48 / 43 |
| Small original, Adaptive 8/16 | +0.05163 | -0.06081 | +0.03294 | 50 / 46 / 41 | 51 / 49 / 42 |
| Medium attention, Fixed 8 | +0.03586 | -0.05277 | +0.03107 | 51 / 42 / 40 | 47 / 45 / 42 |
| Replay signed, Adaptive 8/16 | +0.02998 | -0.05993 | +0.02519 | 52 / 35 / 42 | 49 / 45 / 42 |
| Replay signed, Fixed 8 | +0.02742 | -0.06052 | +0.02262 | 53 / 43 / 41 | 50 / 43 / 40 |
| Largest original, Fixed 8 | +0.02706 | -0.04605 | +0.02227 | 51 / 46 / 40 | 48 / 46 / 38 |
| Fresh signed, Adaptive 8/16 | +0.02584 | -0.06476 | +0.02105 | 51 / 45 / 39 | 49 / 47 / 42 |
| Small attention, Adaptive 8/16 | +0.02376 | -0.03583 | +0.01897 | 51 / 41 / 40 | 51 / 48 / 42 |
| Large original, Fixed 8 | +0.02119 | -0.05291 | +0.01639 | 47 / 47 / 41 | 50 / 46 / 42 |
| Small signed, Fixed 8 | +0.01803 | -0.01799 | +0.01324 | 51 / 43 / 41 | 49 / 47 / 39 |
| Replay attention, Adaptive 8/16 | +0.01636 | -0.07591 | +0.01157 | 52 / 36 / 41 | 49 / 48 / 44 |
| Small original, Fixed 8 | +0.02869 | -0.08279 | +0.01096 | 50 / 44 / 39 | 49 / 47 / 41 |
| Medium original, Adaptive 8/16 | +0.03631 | -0.08373 | +0.01002 | 51 / 42 / 40 | 48 / 48 / 43 |
| Small signed, Adaptive 8/16 | +0.01286 | +0.00811 | +0.00807 | 51 / 41 / 41 | 48 / 47 / 42 |
| Largest signed, Fixed 8 | +0.01211 | -0.07302 | +0.00732 | 47 / 44 / 41 | 49 / 49 / 41 |
| Small attention, Fixed 8 | +0.01107 | -0.05649 | +0.00628 | 51 / 44 / 38 | 52 / 47 / 42 |
| Replay original, Fixed 8 | +0.00865 | -0.08848 | +0.00386 | 46 / 40 / 41 | 49 / 41 / 42 |
| Replay original, Adaptive 8/16 | +0.00479 | -0.09375 | +0.00000 | 51 / 36 / 42 | 48 / 37 / 42 |
| Large signed, Adaptive 8/16 | +0.00394 | -0.03875 | -0.00085 | 46 / 44 / 43 | 50 / 52 / 44 |
| Fresh signed, Fixed 8 | +0.00233 | -0.07731 | -0.00246 | 50 / 43 / 38 | 51 / 47 / 43 |
| Largest signed, Adaptive 8/16 | -0.00145 | -0.07383 | -0.00624 | 50 / 45 / 40 | 52 / 49 / 43 |
| Fresh attention, Adaptive 8/16 | -0.00227 | -0.05992 | -0.00707 | 49 / 42 / 39 | 50 / 47 / 41 |
| Large signed, Fixed 8 | -0.00940 | -0.06554 | -0.01419 | 47 / 45 / 43 | 50 / 50 / 42 |
| Medium original, Fixed 8 | -0.01015 | -0.05069 | -0.01494 | 52 / 49 / 40 | 50 / 47 / 43 |
| Replay attention, Fixed 8 | -0.01286 | -0.04704 | -0.01765 | 52 / 41 / 40 | 48 / 45 / 43 |
| Fresh original, Fixed 8 | -0.01401 | -0.10193 | -0.01880 | 51 / 47 / 43 | 47 / 43 / 41 |
| Largest attention, Fixed 8 | -0.01481 | -0.04061 | -0.01961 | 49 / 49 / 40 | 47 / 50 / 42 |
| Fresh original, Adaptive 8/16 | +0.00228 | -0.12400 | -0.03024 | 50 / 46 / 41 | 48 / 47 / 41 |
| Fresh attention, Fixed 8 | -0.03589 | -0.06983 | -0.04069 | 49 / 41 / 39 | 49 / 48 / 41 |

</details>

<details>
<summary>Fit 343 on starts 44012–44015</summary>

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16 | +0.08642 | -0.08631 | +0.00000 | 51 / 38 / 40 | 48 / 44 / 43 |
| Largest original, Adaptive 8/16 | +0.13337 | +0.01450 | +0.04695 | 50 / 37 / 41 | 50 / 46 / 43 |
| Small original, Adaptive 8/16 | +0.11811 | -0.02372 | +0.03170 | 50 / 39 / 44 | 50 / 47 / 43 |
| Large attention, Adaptive 8/16 | +0.11538 | +0.03376 | +0.02896 | 48 / 42 / 41 | 48 / 50 / 43 |
| Large signed, Adaptive 8/16 | +0.11160 | +0.04071 | +0.02518 | 49 / 41 / 41 | 46 / 46 / 43 |
| Fresh original, Adaptive 8/16 | +0.11046 | -0.05372 | +0.02404 | 49 / 36 / 42 | 49 / 45 / 42 |
| Large attention, Fixed 8 | +0.10654 | +0.02951 | +0.02012 | 47 / 43 / 40 | 49 / 46 / 43 |
| Small signed, Adaptive 8/16 | +0.10568 | +0.04178 | +0.01926 | 49 / 40 / 40 | 46 / 45 / 43 |
| Large original, Adaptive 8/16 | +0.10495 | +0.03012 | +0.01853 | 48 / 41 / 43 | 49 / 44 / 44 |
| Fresh attention, Adaptive 8/16 | +0.10230 | -0.05446 | +0.01588 | 50 / 34 / 42 | 51 / 47 / 42 |
| Medium signed, Adaptive 8/16 | +0.10095 | +0.04224 | +0.01453 | 47 / 46 / 42 | 48 / 50 / 43 |
| Large signed, Fixed 8 | +0.10004 | +0.02965 | +0.01362 | 50 / 44 / 40 | 47 / 47 / 41 |
| Small original, Fixed 8 | +0.09850 | -0.06070 | +0.01208 | 48 / 38 / 41 | 48 / 48 / 42 |
| Medium original, Adaptive 8/16 | +0.09839 | -0.02554 | +0.01197 | 51 / 46 / 40 | 49 / 48 / 43 |
| Medium signed, Fixed 8 | +0.09779 | +0.04183 | +0.01137 | 47 / 45 / 39 | 49 / 47 / 40 |
| Fresh signed, Adaptive 8/16 | +0.09500 | +0.04852 | +0.00858 | 48 / 41 / 41 | 51 / 45 / 43 |
| Medium attention, Fixed 8 | +0.09437 | +0.02579 | +0.00795 | 49 / 43 / 41 | 48 / 48 / 42 |
| Small attention, Fixed 8 | +0.09368 | -0.01537 | +0.00726 | 48 / 43 / 42 | 49 / 46 / 42 |
| Small attention, Adaptive 8/16 | +0.09095 | +0.01034 | +0.00453 | 50 / 44 / 43 | 49 / 49 / 44 |
| Large original, Fixed 8 | +0.08984 | +0.01527 | +0.00342 | 50 / 41 / 42 | 48 / 43 / 43 |
| Largest original, Fixed 8 | +0.08784 | +0.02213 | +0.00142 | 48 / 44 / 40 | 50 / 43 / 43 |
| Replay original, Adaptive 8/16 | +0.08642 | -0.08631 | +0.00000 | 51 / 38 / 40 | 48 / 44 / 43 |
| Small signed, Fixed 8 | +0.08196 | +0.03563 | -0.00446 | 53 / 42 / 44 | 49 / 42 / 42 |
| Medium original, Fixed 8 | +0.08021 | +0.00092 | -0.00621 | 48 / 47 / 41 | 47 / 44 / 42 |
| Fresh signed, Fixed 8 | +0.07905 | +0.01012 | -0.00737 | 50 / 42 / 40 | 52 / 41 / 42 |
| Medium attention, Adaptive 8/16 | +0.07894 | +0.04169 | -0.00748 | 49 / 46 / 41 | 47 / 48 / 43 |
| Largest attention, Adaptive 8/16 | +0.07364 | +0.02967 | -0.01278 | 49 / 44 / 41 | 47 / 48 / 45 |
| Fresh original, Fixed 8 | +0.07233 | -0.07918 | -0.01409 | 48 / 43 / 42 | 48 / 45 / 41 |
| Largest attention, Fixed 8 | +0.06173 | +0.01060 | -0.02469 | 50 / 43 / 40 | 52 / 46 / 43 |
| Largest signed, Adaptive 8/16 | +0.05812 | +0.02222 | -0.02830 | 47 / 47 / 43 | 49 / 49 / 44 |
| Replay attention, Adaptive 8/16 | +0.04948 | -0.00919 | -0.03694 | 50 / 40 / 41 | 50 / 47 / 42 |
| Fresh attention, Fixed 8 | +0.04724 | -0.00160 | -0.03918 | 50 / 42 / 42 | 48 / 48 / 43 |
| Largest signed, Fixed 8 | +0.04612 | +0.01916 | -0.04030 | 48 / 48 / 40 | 47 / 51 / 43 |
| Replay signed, Adaptive 8/16 | +0.04306 | -0.00619 | -0.04336 | 49 / 46 / 42 | 50 / 47 / 44 |
| Replay signed, Fixed 8 | +0.04149 | +0.00969 | -0.04493 | 49 / 43 / 42 | 48 / 44 / 43 |
| Replay original, Fixed 8 | +0.06500 | -0.13232 | -0.04602 | 49 / 40 / 40 | 49 / 43 / 43 |
| Replay attention, Fixed 8 | +0.03837 | -0.00955 | -0.04805 | 50 / 41 / 39 | 48 / 42 / 41 |

</details>

<details>
<summary>Fit 344 on starts 44016–44019</summary>

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16 | +0.04267 | -0.06946 | +0.00000 | 48 / 38 / 39 | 46 / 43 / 42 |
| Small signed, Adaptive 8/16 | +0.08012 | -0.01709 | +0.03745 | 50 / 37 / 42 | 51 / 46 / 43 |
| Medium attention, Fixed 8 | +0.07266 | -0.02671 | +0.02999 | 50 / 38 / 40 | 49 / 47 / 42 |
| Largest attention, Adaptive 8/16 | +0.06885 | -0.03404 | +0.02617 | 48 / 34 / 43 | 50 / 47 / 43 |
| Medium attention, Adaptive 8/16 | +0.06796 | -0.00803 | +0.02528 | 49 / 38 / 40 | 51 / 43 / 43 |
| Medium original, Adaptive 8/16 | +0.06840 | -0.05172 | +0.01774 | 49 / 43 / 43 | 49 / 44 / 41 |
| Medium signed, Fixed 8 | +0.06405 | -0.05287 | +0.01659 | 49 / 39 / 40 | 50 / 46 / 42 |
| Small signed, Fixed 8 | +0.05346 | +0.00186 | +0.01079 | 51 / 42 / 39 | 52 / 43 / 40 |
| Largest attention, Fixed 8 | +0.05323 | -0.04201 | +0.01055 | 50 / 38 / 40 | 51 / 42 / 41 |
| Medium original, Fixed 8 | +0.05575 | -0.05947 | +0.00999 | 50 / 32 / 41 | 49 / 47 / 41 |
| Medium signed, Adaptive 8/16 | +0.05190 | -0.03566 | +0.00923 | 48 / 43 / 41 | 49 / 47 / 43 |
| Replay signed, Adaptive 8/16 | +0.05154 | -0.01661 | +0.00887 | 50 / 43 / 40 | 50 / 50 / 42 |
| Small attention, Fixed 8 | +0.05717 | -0.06148 | +0.00798 | 50 / 40 / 39 | 50 / 45 / 40 |
| Large original, Adaptive 8/16 | +0.04479 | -0.05741 | +0.00212 | 50 / 41 / 42 | 50 / 42 / 42 |
| Small original, Fixed 8 | +0.08491 | -0.06864 | +0.00082 | 49 / 29 / 40 | 49 / 47 / 41 |
| Replay original, Adaptive 8/16 | +0.04267 | -0.06946 | +0.00000 | 48 / 38 / 39 | 46 / 43 / 42 |
| Replay signed, Fixed 8 | +0.04087 | -0.03610 | -0.00180 | 48 / 46 / 39 | 49 / 48 / 40 |
| Small attention, Adaptive 8/16 | +0.04012 | -0.00749 | -0.00255 | 47 / 42 / 39 | 49 / 44 / 42 |
| Small original, Adaptive 8/16 | +0.05333 | -0.07392 | -0.00446 | 47 / 40 / 40 | 50 / 46 / 43 |
| Largest signed, Adaptive 8/16 | +0.03768 | -0.02787 | -0.00500 | 50 / 41 / 43 | 49 / 46 / 42 |
| Large original, Fixed 8 | +0.03534 | -0.05329 | -0.00733 | 51 / 36 / 40 | 49 / 44 / 43 |
| Large attention, Fixed 8 | +0.02666 | -0.07479 | -0.01601 | 50 / 44 / 41 | 51 / 45 / 41 |
| Largest signed, Fixed 8 | +0.01962 | -0.05424 | -0.02305 | 50 / 42 / 40 | 51 / 49 / 42 |
| Large signed, Fixed 8 | +0.01748 | -0.04030 | -0.02519 | 49 / 46 / 41 | 48 / 48 / 42 |
| Fresh attention, Fixed 8 | +0.01487 | -0.07483 | -0.02780 | 51 / 36 / 40 | 49 / 48 / 42 |
| Large attention, Adaptive 8/16 | +0.01288 | -0.04947 | -0.02980 | 47 / 42 / 41 | 50 / 44 / 44 |
| Replay original, Fixed 8 | +0.02784 | -0.09969 | -0.03023 | 48 / 35 / 40 | 47 / 43 / 41 |
| Fresh signed, Fixed 8 | +0.02797 | -0.10232 | -0.03286 | 50 / 36 / 43 | 50 / 46 / 42 |
| Fresh signed, Adaptive 8/16 | +0.00953 | -0.10147 | -0.03315 | 51 / 40 / 40 | 50 / 49 / 42 |
| Replay attention, Fixed 8 | +0.02754 | -0.10848 | -0.03902 | 48 / 43 / 39 | 50 / 50 / 41 |
| Replay attention, Adaptive 8/16 | -0.00023 | -0.07826 | -0.04291 | 50 / 46 / 42 | 48 / 46 / 41 |
| Large signed, Adaptive 8/16 | -0.00095 | -0.05936 | -0.04362 | 50 / 42 / 43 | 47 / 46 / 42 |
| Fresh attention, Adaptive 8/16 | -0.00709 | -0.05935 | -0.04976 | 49 / 40 / 39 | 52 / 46 / 41 |
| Fresh original, Adaptive 8/16 | -0.00381 | -0.16743 | -0.09797 | 51 / 47 / 43 | 50 / 47 / 40 |
| Fresh original, Fixed 8 | -0.02910 | -0.20031 | -0.13085 | 52 / 44 / 41 | 49 / 48 / 43 |
| Largest original, Fixed 8 | -0.26838 | -0.32795 | -0.31106 | 50 / 41 / 39 | 48 / 49 / 41 |
| Largest original, Adaptive 8/16 | -0.27575 | -0.33490 | -0.31842 | 50 / 46 / 43 | 49 / 44 / 41 |

</details>

<details>
<summary>Fit 345 on starts 44020–44023</summary>

| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | ---: | --- | --- |
| Adaptive 8/16 | +0.08502 | -0.05971 | +0.00000 | 52 / 41 / 40 | 50 / 43 / 45 |
| Small original, Adaptive 8/16 | +0.12692 | -0.01905 | +0.04066 | 49 / 42 / 41 | 49 / 49 / 41 |
| Small original, Fixed 8 | +0.11461 | -0.00337 | +0.02959 | 50 / 42 / 41 | 48 / 41 / 39 |
| Fresh attention, Adaptive 8/16 | +0.11363 | +0.00046 | +0.02861 | 51 / 37 / 42 | 49 / 48 / 43 |
| Medium attention, Adaptive 8/16 | +0.11259 | +0.05836 | +0.02757 | 48 / 43 / 40 | 49 / 44 / 43 |
| Medium original, Adaptive 8/16 | +0.12017 | -0.03236 | +0.02734 | 48 / 39 / 42 | 49 / 44 / 43 |
| Small attention, Adaptive 8/16 | +0.11129 | +0.01905 | +0.02627 | 51 / 45 / 43 | 53 / 49 / 42 |
| Largest original, Adaptive 8/16 | +0.11097 | -0.01695 | +0.02595 | 50 / 44 / 41 | 49 / 50 / 42 |
| Fresh attention, Fixed 8 | +0.11092 | +0.00818 | +0.02590 | 51 / 41 / 42 | 52 / 45 / 42 |
| Largest original, Fixed 8 | +0.10842 | -0.03174 | +0.02340 | 49 / 42 / 38 | 52 / 45 / 41 |
| Replay signed, Fixed 8 | +0.10807 | +0.05689 | +0.02306 | 51 / 39 / 41 | 48 / 43 / 41 |
| Medium attention, Fixed 8 | +0.10728 | +0.05692 | +0.02226 | 50 / 41 / 42 | 50 / 43 / 43 |
| Fresh original, Fixed 8 | +0.10153 | -0.02913 | +0.01651 | 49 / 41 / 42 | 48 / 44 / 43 |
| Medium signed, Adaptive 8/16 | +0.09868 | +0.00905 | +0.01366 | 48 / 47 / 40 | 49 / 51 / 44 |
| Medium signed, Fixed 8 | +0.09828 | +0.00773 | +0.01326 | 48 / 41 / 43 | 51 / 48 / 42 |
| Small signed, Adaptive 8/16 | +0.09704 | +0.05237 | +0.01202 | 51 / 47 / 43 | 51 / 48 / 42 |
| Replay signed, Adaptive 8/16 | +0.09612 | +0.06700 | +0.01110 | 52 / 37 / 41 | 50 / 44 / 42 |
| Large original, Adaptive 8/16 | +0.09566 | +0.05217 | +0.01065 | 51 / 42 / 40 | 48 / 46 / 41 |
| Medium original, Fixed 8 | +0.10484 | -0.04937 | +0.01034 | 49 / 45 / 40 | 50 / 44 / 42 |
| Small attention, Fixed 8 | +0.09350 | +0.01684 | +0.00848 | 48 / 46 / 42 | 51 / 48 / 42 |
| Small signed, Fixed 8 | +0.09149 | +0.05011 | +0.00647 | 51 / 44 / 40 | 50 / 50 / 40 |
| Replay original, Adaptive 8/16 | +0.08502 | -0.05971 | +0.00000 | 52 / 41 / 40 | 50 / 43 / 45 |
| Largest attention, Fixed 8 | +0.08238 | -0.01757 | -0.00264 | 47 / 42 / 41 | 47 / 47 / 42 |
| Fresh original, Adaptive 8/16 | +0.10441 | -0.06660 | -0.00689 | 50 / 44 / 42 | 48 / 45 / 42 |
| Fresh signed, Adaptive 8/16 | +0.07640 | +0.02469 | -0.00861 | 53 / 43 / 43 | 50 / 48 / 44 |
| Replay attention, Adaptive 8/16 | +0.07277 | -0.03797 | -0.01225 | 52 / 45 / 40 | 49 / 46 / 42 |
| Replay attention, Fixed 8 | +0.07143 | -0.07344 | -0.01373 | 50 / 42 / 40 | 50 / 49 / 40 |
| Large signed, Adaptive 8/16 | +0.06977 | +0.02556 | -0.01524 | 52 / 48 / 42 | 49 / 50 / 40 |
| Large original, Fixed 8 | +0.06878 | +0.03792 | -0.01624 | 51 / 45 / 42 | 52 / 47 / 41 |
| Large signed, Fixed 8 | +0.06652 | +0.01472 | -0.01850 | 53 / 45 / 41 | 50 / 49 / 44 |
| Large attention, Fixed 8 | +0.06047 | -0.01154 | -0.02455 | 52 / 49 / 40 | 52 / 50 / 43 |
| Largest attention, Adaptive 8/16 | +0.05891 | +0.00974 | -0.02611 | 49 / 49 / 41 | 50 / 43 / 42 |
| Large attention, Adaptive 8/16 | +0.05884 | +0.00222 | -0.02618 | 49 / 47 / 41 | 50 / 52 / 42 |
| Largest signed, Fixed 8 | +0.05803 | -0.01274 | -0.02699 | 49 / 48 / 39 | 48 / 49 / 41 |
| Largest signed, Adaptive 8/16 | +0.05240 | +0.03203 | -0.03262 | 50 / 49 / 41 | 49 / 47 / 42 |
| Replay original, Fixed 8 | +0.04813 | -0.05067 | -0.03689 | 51 / 46 / 39 | 48 / 41 / 44 |
| Fresh signed, Fixed 8 | +0.04637 | +0.00356 | -0.03865 | 54 / 45 / 44 | 50 / 45 / 43 |

</details>

These six files need the same 16 starts against Adaptive 341 and the
live default 460 before we can choose a single challenger. Four other
mechanisms and all confirmation scores are excluded from this ranking.

[GPU visits](./data/scale.json) · [CPU references](./data/memory.json) ·
[Ranking code](../../lab/continual/attention/gpu_files_shortlist.py)

Check with `.venv/bin/python -m lab.continual.attention.gpu_files_shortlist --check`.
Add `--verify lab/.cache/r7/scale` to verify the six model files.

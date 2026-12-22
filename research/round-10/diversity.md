# Does a more varied simulator help?

[Round 10](README.md) · [Design](diversity-plan.md) · [Balancing examples](balance-pilot.md) · [Replication](replication.md)

The generated examples give a strong incentive to trust the latest feedback. On the main evaluation bodies that incentive reverses. This observation motivated two follow-ups. First, change how often helpful and harmful examples appear. Second, expose the network to more kinds of tasks and reporting errors.

## Why ordinary training often chooses Live

Compare the measured reward of the corrected winner with the prior winner at the exact same state. A gain of 0.2 and a loss of 0.1 produce a ratio of 2. The ratio sums reward differences, so many small wins can be outweighed by a few large losses. Equal outcomes count toward the total. A ratio below 1 means prior wins on average in this fixed-history test. This does not predict the best controller over a whole visit.

| Sample | Menus | Disagree | Helped | Hurt | Gain / loss | Prior cost | Live cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| post | 786432 | 244355 | 176630 | 67708 | 5.01 | 0.043717 | 0.029820 |
| tune | 196608 | 61026 | 44129 | 16896 | 4.95 | 0.043722 | 0.030106 |
| main | 10752 | 3347 | 1473 | 1428 | 0.73 | 0.022113 | 0.023895 |
| transfer | 6144 | 2319 | 1000 | 1316 | 0.31 | 0.004427 | 0.005693 |
| outlier | 98304 | 39867 | 30072 | 9795 | 6.35 | 0.055105 | 0.033689 |
| reversal | 98304 | 36777 | 23187 | 13590 | 2.61 | 0.050940 | 0.039770 |
| sensor-blip | 49152 | 14354 | 10291 | 4062 | 5.31 | 0.043466 | 0.030561 |
| sensor-shift | 49152 | 15832 | 11844 | 3986 | 5.87 | 0.047662 | 0.031870 |
| motor | 49152 | 12490 | 9611 | 2879 | 9.12 | 0.030335 | 0.020508 |
| gravity | 49152 | 11728 | 8879 | 2835 | 8.50 | 0.037332 | 0.024829 |
| noise | 49152 | 14428 | 8781 | 5647 | 2.72 | 0.039644 | 0.031191 |
| drift | 49152 | 17534 | 9487 | 8047 | 1.29 | 0.045476 | 0.042414 |
| center | 147456 | 21425 | 15080 | 6345 | 7.69 | 0.024963 | 0.019991 |
| shifted | 147456 | 59920 | 49398 | 10522 | 12.64 | 0.056195 | 0.029617 |
| polar | 1536 | 229 | 78 | 151 | 0.25 | 0.012240 | 0.014853 |
| arm | 1536 | 900 | 550 | 349 | 1.18 | 0.077554 | 0.073383 |
| raw_drone | 1536 | 329 | 94 | 97 | 0.84 | 0.008037 | 0.008245 |
| cartpole | 1536 | 437 | 274 | 94 | 0.51 | 0.017971 | 0.019959 |
| tracker | 1536 | 246 | 52 | 194 | 0.15 | 0.023551 | 0.029544 |
| quad | 1536 | 833 | 306 | 289 | 6.41 | 0.000740 | 0.000514 |
| rover | 1536 | 373 | 119 | 254 | 0.17 | 0.014697 | 0.020766 |
| tray | 1536 | 674 | 262 | 412 | 0.59 | 0.002180 | 0.002285 |
| crane | 1536 | 804 | 399 | 402 | 0.47 | 0.000571 | 0.000601 |
| tanks | 1536 | 378 | 99 | 279 | 0.13 | 0.006866 | 0.011738 |
| wheel | 1536 | 463 | 240 | 223 | 0.96 | 0.008090 | 0.008146 |

The main history also has larger endpoint motion errors. Mean per-observation root mean square error was 0.032603 on post-training records and 0.081747 on the main histories. Measures use the body’s own sensor units. They can differ simply because a sensor has a different scale or because the driver visited different states. They cannot establish why transfer changed.

## Factorial pilot on fits 984 and 985

Reuse exactly the same base weights and training algorithm within each fit. Original keeps the generator unchanged. Teacher mixes the frozen model’s response at the physical endpoint with the original goal using a per-world beta draw with shape 0.35 on both sides. Noise adds a reporting error with persistent correlation between 0 and 0.97, standard deviation up to 0.45, and a 25% chance of no added noise. Both combines the treatments. The learner sees the reported value. Only the simulator knows the true score.

The independent target uses a Gaussian function of mean squared distance across all sensors. The half-height radius ranges from 0.15 to 1.2 on a logarithmic scale. Uncertain adds reporting noise to that target. The independent and uncertain test sets share bodies, mixtures and proposals, with cleanly separated training and test streams. The original generator’s own interventions remain active in all cells.

Costs below average 8,192 new menus per fit. The second number in each pair uses another history from the same fit, family, layout and checkpoint, rotating by 32 of 64 rows. This single permutation is a pilot diagnostic. The main test averages every possible history for a given menu.

| Model | Training | Original | Shuffle | Independent | Shuffle | Uncertain | Shuffle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch by value | original | 0.030392 | 0.030914 | 0.030087 | 0.030250 | 0.036134 | 0.036606 |
| Switch by value | teacher | 0.030796 | 0.031295 | 0.029847 | 0.030253 | 0.035755 | 0.036340 |
| Switch by value | noise | 0.030705 | 0.031686 | 0.029920 | 0.030548 | 0.033097 | 0.034943 |
| Switch by value | both | 0.031843 | 0.034128 | 0.029935 | 0.031150 | 0.032181 | 0.034723 |
| Sequence by margin | original | 0.030823 | 0.031456 | 0.030040 | 0.030223 | 0.034797 | 0.035321 |
| Sequence by margin | teacher | 0.031344 | 0.032597 | 0.029607 | 0.030408 | 0.033913 | 0.034708 |
| Sequence by margin | noise | 0.031014 | 0.032175 | 0.029749 | 0.030402 | 0.033250 | 0.034540 |
| Sequence by margin | both | 0.032953 | 0.034228 | 0.029896 | 0.030986 | 0.032180 | 0.033905 |
| Relative ranking | original | 0.030318 | 0.031553 | 0.029969 | 0.030344 | 0.034841 | 0.035715 |
| Relative ranking | teacher | 0.031015 | 0.032280 | 0.029785 | 0.030389 | 0.034791 | 0.035533 |
| Relative ranking | noise | 0.031076 | 0.033977 | 0.029974 | 0.031232 | 0.032969 | 0.034983 |
| Relative ranking | both | 0.033304 | 0.036060 | 0.029979 | 0.031471 | 0.032266 | 0.033731 |

### Reference costs by fit

| Fit | Test | Prior | Live | Gain / loss |
| --- | --- | ---: | ---: | ---: |
| 984 | original | 0.046379 | 0.030782 | 5.53 |
| 984 | independent | 0.035854 | 0.031465 | 1.87 |
| 984 | uncertain | 0.034719 | 0.037598 | 0.74 |
| 985 | original | 0.043747 | 0.030063 | 4.95 |
| 985 | independent | 0.033999 | 0.028841 | 2.19 |
| 985 | uncertain | 0.032403 | 0.036176 | 0.66 |

### Relative ranking on each fit

| Fit | Training | Original | Independent | Uncertain |
| --- | --- | ---: | ---: | ---: |
| 984 | original | 0.030690 | 0.031297 | 0.036100 |
| 984 | teacher | 0.031319 | 0.031223 | 0.035964 |
| 984 | noise | 0.031643 | 0.031195 | 0.033809 |
| 984 | both | 0.033870 | 0.031100 | 0.032819 |
| 985 | original | 0.029946 | 0.028640 | 0.033583 |
| 985 | teacher | 0.030710 | 0.028346 | 0.033618 |
| 985 | noise | 0.030509 | 0.028753 | 0.032129 |
| 985 | both | 0.032738 | 0.028859 | 0.031713 |

Noisy training helped relative ranking on the uncertain test for both seeds and cost reward on the original test in both. The teacher changes which objectives the learner encounters. Its performance on tasks deliberately defined by its own predictions would have been circular evidence. These two exploratory seeds cannot select the live controller. We carried the noise-only treatment into the independent repeat.

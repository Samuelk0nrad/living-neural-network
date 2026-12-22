# Does ranking help on 12 fresh fits?

[Round 10](README.md) · [Replication plan](replication-plan.md) · [Timing intervention](integrated.md)

Seeds 1020–1031 and starts 180000–180095 were kept separate from the first study. The base network was trained again. Rank repeats the winning primary short-choice method. Menu removes the extra 16-row record in both training and use. **Both retain the ordinary correction in the forecasts.** Comparing them measures the value of the added record beyond that shared information.

Average uses mean reward across four simulator ticks when generating labels and feedback. Average menu also removes the extra record. Noisy uses endpoint reward with randomly corrupted reports. These changes can alter the training trajectories as well as the labels. Every controller drives using ordinary unmodified test feedback.

## Three formal replication tests

All changes in this table use loss units. Negative favors Rank. For reversal the entry is the comparison controller’s reward minus Rank’s, over the second half of a 20-second visit. Tests use the same direction, win count, paired interval and Holm rules as the first group.

| Test | Change | 95% interval | Wins | Adjusted p | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main missed reward | -0.000588 | -0.000930 to -0.000248 | 11 | 0.003174 | Yes |
| Reversal vs Original | -0.073701 | -0.097634 to -0.053217 | 12 | 0.000732 | Yes |
| Reversal vs Menu | -0.042629 | -0.055655 to -0.030099 | 12 | 0.000732 | Yes |

## Fixed-history decision costs

Lower is better. The matched shuffle preserves each current menu. Menu and Average menu are unchanged by the operation, since the extra input is blanked. Prior only is included as a fixed-history diagnostic and did not drive a full repetition.

| Controller | Main | Shuffled | Wins vs Original | Wins vs shuffle | Extra bodies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.023133 | 0.023133 | — | 0 | 0.005898 |
| Prior only | 0.021267 | 0.021267 | 9 | 0 | 0.004435 |
| Rank | 0.022546 | 0.022564 | 11 | 6 | 0.005719 |
| Menu | 0.022679 | 0.022679 | 9 | 0 | 0.005794 |
| Average | 0.022368 | 0.022639 | 11 | 9 | 0.005724 |
| Average menu | 0.022740 | 0.022740 | 9 | 0 | 0.005817 |
| Noisy | 0.021303 | 0.021588 | 12 | 9 | 0.005096 |

| Method | Cost vs Menu control | Cost vs shuffled |
| --- | ---: | ---: |
| Rank | -0.000133 (7/12) | -0.000018 (6/12) |
| Average | -0.000372 (8/12) | -0.000271 (9/12) |

Values in parentheses on these differences count fits with **lower** cost. Use the paired full-visit trials below to check whether a short-choice effect transfers to control.

## Whole-visit reward and failures

Higher reward is better. Parentheses here count **higher** scores than Original. The failure counts are ordinary-timing resets across 96 visits per mechanism, exactly as in the [first driving test](driving.md).

| Controller | Ordinary | 40 ms | Reversal | Ring | Moving |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.065330 | -0.007981 | 0.416429 | 0.621869 | 0.371917 |
| Rank | 0.070628 (8) | -0.000170 (9) | 0.490131 (12) | 0.668046 | 0.418951 |
| Menu | 0.067335 (7) | -0.005750 (6) | 0.447502 (11) | 0.626463 | 0.404876 |
| Average | 0.071247 (8) | -0.002278 (9) | 0.487345 (12) | 0.665579 | 0.432154 |
| Average menu | 0.063132 (6) | -0.003769 (9) | 0.451970 (11) | 0.643802 | 0.390317 |
| Noisy | 0.077456 (7) | 0.007576 (8) | 0.461658 (11) | 0.687754 | 0.413967 |

| Controller | Drone | Pole | Quad | Consistent losses | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1195 | 1021 | 974 | — | Reference |
| Rank | 1187 | 998 | 954 | — | No |
| Menu | 1190 | 999 | 976 | — | No |
| Average | 1196 | 1007 | 955 | — | No |
| Average menu | 1176 | 1030 | 977 | — | No |
| Noisy | 1189 | 1003 | 960 | — | No |

## What changed when we removed the history or changed the feedback?

For this table positive means the first method earned more reward. Intervals are descriptive. Repeated measurements within a fit stay together in the bootstrap.

| Method | Against | Metric | Reward change | 95% interval | Wins |
| --- | --- | --- | ---: | ---: | ---: |
| Rank | Menu | main | +0.003292 | -0.004089 to +0.012178 | 6 |
| Rank | Menu | delayed | +0.005580 | -0.000444 to +0.011124 | 7 |
| Rank | Menu | reversal | +0.042629 | +0.030099 to +0.055655 | 12 |
| Rank | Menu | moving | +0.014075 | -0.003911 to +0.033003 | 7 |
| Average | Rank | main | +0.000620 | -0.009300 to +0.010656 | 7 |
| Average | Rank | delayed | -0.002108 | -0.014419 to +0.008844 | 5 |
| Average | Rank | reversal | -0.002786 | -0.015950 to +0.011254 | 5 |
| Average | Rank | moving | +0.013203 | -0.008532 to +0.034447 | 8 |
| Average | Average menu | main | +0.008115 | -0.003611 to +0.019447 | 7 |
| Average | Average menu | delayed | +0.001491 | -0.008791 to +0.011785 | 6 |
| Average | Average menu | reversal | +0.035375 | +0.011874 to +0.059912 | 9 |
| Average | Average menu | moving | +0.041837 | +0.025241 to +0.063793 | 12 |
| Average menu | Menu | main | -0.004203 | -0.013139 to +0.004752 | 5 |
| Average menu | Menu | delayed | +0.001981 | -0.003681 to +0.008497 | 7 |
| Average menu | Menu | reversal | +0.004468 | -0.012554 to +0.025450 | 6 |
| Average menu | Menu | moving | -0.014558 | -0.026414 to -0.003331 | 3 |
| Noisy | Rank | main | +0.006828 | -0.005367 to +0.020087 | 6 |
| Noisy | Rank | delayed | +0.007746 | -0.004760 to +0.021716 | 5 |
| Noisy | Rank | reversal | -0.028473 | -0.052032 to -0.006336 | 2 |
| Noisy | Rank | moving | -0.004984 | -0.026690 to +0.016794 | 6 |

## Matched cable visits

True, reported and clean refer to the 64-command post-event window in the [cable study](stress.md). The last column removes the difference between the clean copies, so baseline performance alone cannot explain the gain.

| Controller | True | Reported | Clean | Gain vs Original | Wins | Adjusted for clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.205030 | 0.204698 | 0.291770 | — | — | — |
| Rank | 0.221792 | 0.221453 | 0.308267 | +0.016762 | 9 | +0.000264 |
| Menu | 0.218453 | 0.218139 | 0.303488 | +0.013423 | 10 | +0.001705 |
| Average | 0.218508 | 0.218179 | 0.300159 | +0.013478 | 10 | +0.005088 |
| Average menu | 0.214876 | 0.214557 | 0.298616 | +0.009846 | 9 | +0.003000 |
| Noisy | 0.219279 | 0.218968 | 0.303788 | +0.014249 | 9 | +0.002230 |

### False reports, reversals and noise

Eight-command cost is clean minus perturbed reward. Smaller is better. The 64-command score uses the actual goal and keeps all visits.

| Controller | Event | 8-command cost | 64-command true | Clean | Adjusted change |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | outlier | 0.083957 | 0.220971 | 0.251281 | — |
| Rank | outlier | 0.090481 | 0.226608 | 0.273461 | -0.016543 |
| Menu | outlier | 0.086514 | 0.217999 | 0.266762 | -0.018453 |
| Average | outlier | 0.095741 | 0.212186 | 0.249719 | -0.007223 |
| Average menu | outlier | 0.076957 | 0.225062 | 0.257446 | -0.002074 |
| Noisy | outlier | 0.089404 | 0.216395 | 0.268559 | -0.021854 |
| Original | reversal | 0.467936 | 0.101371 | 0.251281 | — |
| Rank | reversal | 0.463425 | 0.122027 | 0.273461 | -0.001523 |
| Menu | reversal | 0.465931 | 0.119200 | 0.266762 | +0.002348 |
| Average | reversal | 0.418590 | 0.131547 | 0.249719 | +0.031738 |
| Average menu | reversal | 0.474813 | 0.109480 | 0.257446 | +0.001944 |
| Noisy | reversal | 0.400852 | 0.138792 | 0.268559 | +0.020143 |
| Original | noise | 0.048897 | 0.249245 | 0.314918 | — |
| Rank | noise | 0.052772 | 0.283589 | 0.335123 | +0.014139 |
| Menu | noise | 0.044854 | 0.259282 | 0.306605 | +0.018350 |
| Average | noise | 0.040362 | 0.262896 | 0.326590 | +0.001980 |
| Average menu | noise | 0.053585 | 0.271036 | 0.302482 | +0.034228 |
| Noisy | noise | 0.054956 | 0.264515 | 0.314300 | +0.015888 |

# What did the chosen command cost?

Every observer faced the same 10,752 decisions. Original drove. We measured
each model’s choice before simulating any alternatives. The cost is
the reward the best available command earned over 160 ms minus the
reward the chosen command earned over the same time. Lower is better.
All commands in the set were equally good in
18.86% of decisions. At least one choice caused a crash or fall in
5.39%. Random selection would cost 0.038420 on average,
always choosing zero would cost 0.032900. All decisions count.

## Three planned comparisons

Each change subtracts Original. Intervals use 20,000 paired resamples
of twelve training seeds. Wins count lower cost by training seed.
The one-sided sign test omits exact ties. Holm adjusts the three
probabilities together. Intervals themselves are unadjusted.

| Model | Cost | Change [95% interval] | Wins | Sign p | Holm p | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 0.037230 | +0.013447 [+0.011730, +0.015196] | 0/12 | 1.00000 | 1.00000 | No |
| Cross | 0.024001 | +0.000218 [-0.000769, +0.001253] | 5/12 | 0.80615 | 1.00000 | No |
| Matched + cross | 0.036916 | +0.013133 [+0.009786, +0.016765] | 0/12 | 1.00000 | 1.00000 | No |

The test needs at least ten wins, an interval below zero and adjusted p
at most 0.05. Crediting a gain to interactions also requires beating
the Local model with the same parameter count. For the combination
we also compare with each change in isolation. See the controls below.
A complete control recommendation requires [whole visits](visits.md).

## What the models chose

The two timing columns give the cost at each motor delay. Best counts
any tied optimum. Best when different excludes decisions where all
commands tied. Rank compares pairs and gives half credit to ties.

| Training | Cost | 0 ms | 40 ms | Best | Best when different | Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.023783 | 0.029799 | 0.017767 | 37.86% | 23.42% | 62.47% |
| Ridge | 0.023946 | 0.029954 | 0.017937 | 38.27% | 23.92% | 62.72% |
| Window | 0.025387 | 0.031666 | 0.019108 | 37.42% | 22.87% | 61.90% |
| Ridge + window | 0.026349 | 0.033762 | 0.018936 | 37.15% | 22.54% | 61.15% |
| Slope | 0.033063 | 0.044551 | 0.021575 | 36.58% | 21.84% | 57.44% |
| Ridge + slope | 0.034836 | 0.046706 | 0.022966 | 36.56% | 21.81% | 56.74% |
| Window + slope | 0.036838 | 0.049454 | 0.024222 | 35.40% | 20.38% | 55.59% |
| Matched | 0.037230 | 0.050167 | 0.024293 | 35.63% | 20.67% | 55.69% |
| Local | 0.025278 | 0.033140 | 0.017416 | 37.59% | 23.09% | 61.24% |
| Cross | 0.024001 | 0.031269 | 0.016734 | 38.25% | 23.90% | 61.72% |
| Matched + local | 0.030183 | 0.040331 | 0.020035 | 37.02% | 22.38% | 58.79% |
| Matched + cross | 0.036916 | 0.049134 | 0.024698 | 35.17% | 20.09% | 55.21% |

## Which setting helped?

The first three rows average each training change over all four
settings of the other two switches. Below them, each pair differs
by one setting or compares a recipe with Original. A positive
number in the last column means the candidate could cost more
after excluding just one body. These are diagnostic comparisons.

| Change | Cost difference [95% interval] | Lower cost | Lowest after omission | Highest after omission |
| --- | ---: | ---: | ---: | ---: |
| Ridge on average | +0.000822 [+0.000137, +0.001544] | 3/12 | — | — |
| Window on average | +0.002544 [+0.001837, +0.003244] | 0/12 | — | — |
| Slope on average | +0.010626 [+0.009235, +0.012022] | 0/12 | — | — |
| Ridge vs Original | +0.000163 [-0.000522, +0.000893] | 6/12 | -0.000166 | +0.000257 |
| Window vs Original | +0.001604 [+0.000940, +0.002157] | 1/12 | +0.000709 | +0.001877 |
| Ridge + window vs Original | +0.002566 [+0.001236, +0.004361] | 1/12 | +0.001794 | +0.003149 |
| Ridge + window vs Ridge | +0.002403 [+0.001013, +0.004204] | 1/12 | +0.001606 | +0.002951 |
| Ridge + window vs Window | +0.000961 [-0.000361, +0.002723] | 4/12 | +0.000249 | +0.001499 |
| Slope vs Original | +0.009280 [+0.007344, +0.011217] | 0/12 | +0.005154 | +0.011173 |
| Ridge + slope vs Original | +0.011053 [+0.009475, +0.012754] | 0/12 | +0.006812 | +0.012910 |
| Ridge + slope vs Ridge | +0.010891 [+0.009368, +0.012494] | 0/12 | +0.006591 | +0.012715 |
| Ridge + slope vs Slope | +0.001773 [+0.000319, +0.003648] | 3/12 | +0.001166 | +0.002067 |
| Window + slope vs Original | +0.013055 [+0.011081, +0.015240] | 0/12 | +0.008602 | +0.015220 |
| Window + slope vs Window | +0.011451 [+0.009744, +0.013460] | 0/12 | +0.007024 | +0.013357 |
| Window + slope vs Slope | +0.003775 [+0.001624, +0.006522] | 2/12 | +0.002087 | +0.004518 |
| Matched vs Original | +0.013447 [+0.011730, +0.015196] | 0/12 | +0.008771 | +0.015745 |
| Matched vs Ridge + window | +0.010881 [+0.008510, +0.013035] | 0/12 | +0.006944 | +0.012752 |
| Matched vs Ridge + slope | +0.002394 [+0.000732, +0.004161] | 3/12 | +0.001337 | +0.002977 |
| Matched vs Window + slope | +0.000391 [-0.001801, +0.002460] | 4/12 | +0.000165 | +0.000672 |
| Local vs Original | +0.001495 [+0.000671, +0.002262] | 2/12 | +0.000645 | +0.002483 |
| Cross vs Original | +0.000218 [-0.000769, +0.001253] | 5/12 | -0.000033 | +0.000449 |
| Cross vs Local | -0.001277 [-0.002147, -0.000306] | 10/12 | -0.002213 | -0.000197 |
| Matched + local vs Original | +0.006400 [+0.005360, +0.007516] | 0/12 | +0.002884 | +0.009181 |
| Matched + local vs Matched | -0.007046 [-0.008467, -0.005465] | 12/12 | -0.008238 | -0.004494 |
| Matched + local vs Local | +0.004905 [+0.003693, +0.005929] | 1/12 | +0.002161 | +0.006698 |
| Matched + cross vs Original | +0.013133 [+0.009786, +0.016765] | 0/12 | +0.008599 | +0.015451 |
| Matched + cross vs Matched + local | +0.006733 [+0.003625, +0.010334] | 0/12 | +0.004069 | +0.007945 |
| Matched + cross vs Matched | -0.000314 [-0.003082, +0.002939] | 7/12 | -0.000425 | -0.000172 |
| Matched + cross vs Cross | +0.012915 [+0.009819, +0.016234] | 0/12 | +0.008523 | +0.015197 |

## Where did choices change?

Difference in cost against Original on each main body. The first
row gives Original’s absolute cost. Negative changes save reward.

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.01629 | 0.07300 | 0.00816 | 0.01977 | 0.02882 | 0.00076 | 0.01968 |
| Ridge | -0.00012 | +0.00214 | -0.00021 | -0.00005 | -0.00019 | -0.00003 | -0.00040 |
| Window | +0.00090 | +0.00697 | +0.00025 | +0.00133 | +0.00176 | +0.00005 | -0.00003 |
| Ridge + window | +0.00260 | +0.00720 | +0.00000 | -0.00093 | +0.00700 | +0.00005 | +0.00204 |
| Slope | +0.01427 | -0.00208 | +0.00003 | +0.00536 | +0.03404 | -0.00009 | +0.01345 |
| Ridge + slope | +0.01516 | +0.00334 | +0.00022 | +0.00753 | +0.03650 | -0.00009 | +0.01471 |
| Window + slope | +0.01863 | +0.01183 | +0.00095 | +0.00467 | +0.03977 | +0.00007 | +0.01546 |
| Matched | +0.01818 | +0.01207 | -0.00034 | +0.00642 | +0.04150 | -0.00012 | +0.01641 |
| Local | +0.00219 | -0.00443 | -0.00044 | +0.00045 | +0.00612 | -0.00002 | +0.00659 |
| Cross | +0.00007 | -0.00010 | -0.00000 | +0.00172 | +0.00107 | -0.00008 | -0.00117 |
| Matched + local | +0.01180 | -0.01028 | -0.00024 | +0.00473 | +0.02750 | -0.00015 | +0.01144 |
| Matched + cross | +0.01761 | +0.01243 | -0.00078 | +0.00656 | +0.04034 | -0.00011 | +0.01588 |

## Did the forecasts improve?

The first two errors are root mean squared errors in movement
and reward relative to zero drive. True endpoints replaces predicted
readings with actual readings at 80 and 160 ms for a second ranking.
The controller never gets these readings before acting. No failures
excludes sets where any alternative failed. Both cost columns use
the same 160 ms reward. Other diagnostics include every set.

| Training | Movement error | Reward gap error | Cost with true endpoints | Cost with no failures | Predicted minus earned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.081605 | 0.068185 | 0.017471 | 0.021824 | +0.017992 |
| Ridge | 0.081595 | 0.064654 | 0.017671 | 0.021963 | +0.016751 |
| Window | 0.081590 | 0.066028 | 0.018891 | 0.023254 | +0.016651 |
| Ridge + window | 0.081569 | 0.063621 | 0.021333 | 0.024590 | +0.016961 |
| Slope | 0.081572 | 0.101144 | 0.029386 | 0.030863 | +0.077853 |
| Ridge + slope | 0.081578 | 0.098990 | 0.031472 | 0.032377 | +0.083270 |
| Window + slope | 0.081629 | 0.094284 | 0.033940 | 0.034812 | +0.081290 |
| Matched | 0.081710 | 0.091894 | 0.034558 | 0.035241 | +0.093590 |
| Local | 0.081587 | 0.070309 | 0.019492 | 0.023336 | +0.019546 |
| Cross | 0.081601 | 0.084675 | 0.018133 | 0.021940 | +0.027816 |
| Matched + local | 0.081611 | 0.114819 | 0.025901 | 0.027929 | +0.081566 |
| Matched + cross | 0.081668 | 0.097411 | 0.033951 | 0.034950 | +0.091713 |

[All measurements](data/decisions.json) · [Round 8 replay](bridge.md) · [Complete visits](visits.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

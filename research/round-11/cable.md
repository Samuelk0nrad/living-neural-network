# How well do the proposals transfer to a cable?

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

**The hybrid performed better with its history, yet it remained below the original sampler.** Refinement approximately tied Rank overall. Noisy Rank helped most when reports stayed unreliable. Its average on consistently clean reports was lower than Rank, with an interval spanning zero.

[Protocol](cable-plan.md) · [Independent axes](axes.md) · [Measurements](data/cable.npz) · [All paired comparisons](data/cable.csv)

We ran 110,592 autonomous visits on the held-out cable, including 12 models or controls and eight goal and report conditions per start. For each of 12 fits there were 24 physical starts per motor count. Each visit covered 96 choices. The first 32 preceded a possible goal or reporting change. True reward is measured at each 80 ms endpoint. Intervals use fitted blocks, preserving all the copies of a start together.

## True mean reward over the next 64 commands

Fixed and reversed give the changes from Rank with the goal held or reversed. Power is the mean squared motor coordinate after the change.

| Method | Score | Change | 95% interval | Wins | Fixed | Reversed | Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | −0.055720 | +0.000000 | [+0.000000, +0.000000] | 0/12 | +0.000000 | +0.000000 | 0.359173 |
| Direct | −0.182050 | −0.126330 | [−0.135632, −0.117263] | 0/12 | −0.132585 | −0.120075 | 0.740327 |
| Refinement | −0.056010 | −0.000290 | [−0.009504, +0.009900] | 6/12 | −0.006360 | +0.005780 | 0.422547 |
| Hybrid | −0.094629 | −0.038909 | [−0.051781, −0.025764] | 0/12 | −0.038309 | −0.039508 | 0.675134 |
| Uniform draws | −0.063299 | −0.007579 | [−0.016529, +0.001350] | 4/12 | −0.006155 | −0.009002 | 0.385738 |
| Full strength | −0.214659 | −0.158939 | [−0.167051, −0.150501] | 0/12 | −0.180563 | −0.137315 | 0.866098 |
| Direct alone | −0.240918 | −0.185198 | [−0.220865, −0.163241] | 0/12 | −0.191632 | −0.178764 | 0.810262 |
| Direct without history | −0.206986 | −0.151266 | [−0.156549, −0.145457] | 0/12 | −0.170469 | −0.132063 | 0.820676 |
| Hybrid without history | −0.175484 | −0.119764 | [−0.132983, −0.106669] | 0/12 | −0.133187 | −0.106340 | 0.846432 |
| Prior | −0.173024 | −0.117304 | [−0.127070, −0.107297] | 0/12 | −0.152666 | −0.081942 | 0.338241 |
| Noisy Rank | −0.054187 | +0.001533 | [−0.005860, +0.009156] | 5/12 | +0.000512 | +0.002554 | 0.355033 |
| Hybrid with Noisy Rank | −0.086345 | −0.030625 | [−0.038483, −0.023337] | 0/12 | −0.030181 | −0.031069 | 0.664478 |

## Directly matched alternatives

The history controls omit the generator’s completed action and feedback record. The static hybrid still sees current probes and their forecasts. The Noisy variants replace the scoring weights, leaving proposal weights fixed.

| Pair | Change | 95% interval | Wins |
| --- | ---: | ---: | ---: |
| Direct vs Direct without history | +0.024936 | [+0.015245, +0.034355] | 11/12 |
| Hybrid vs Hybrid without history | +0.080855 | [+0.066857, +0.094861] | 12/12 |
| Hybrid with Noisy Rank vs Hybrid | +0.008284 | [−0.001513, +0.018983] | 9/12 |
| Noisy Rank vs Rank | +0.001533 | [−0.005860, +0.009156] | 5/12 |

## By motor count

The tables highlight selected comparisons. The [full CSV](data/cable.csv) lists every method against Rank for each motor count, delay, goal and report schedule. It includes all 96 combinations and separate margins. Each line gives the absolute scores, paired change, 95% interval and counts of positive and negative training blocks. These exploratory intervals are unadjusted.

Each additional port still drives a combination of two physical directions. The cable tests redundancy. The [slider study](axes.md) varies actual physical dimensions.

| Motors | Method | Rank | Change | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Direct | 0.117010 | −0.129298 | [−0.147760, −0.110589] | 0/12 |
| 2 | Refinement | 0.117010 | −0.037086 | [−0.055341, −0.016787] | 2/12 |
| 2 | Hybrid | 0.117010 | −0.059882 | [−0.081672, −0.036715] | 2/12 |
| 4 | Direct | 0.004420 | −0.124021 | [−0.140693, −0.106000] | 0/12 |
| 4 | Refinement | 0.004420 | +0.008926 | [−0.003774, +0.023013] | 7/12 |
| 4 | Hybrid | 0.004420 | −0.058515 | [−0.081431, −0.035230] | 1/12 |
| 8 | Direct | −0.082358 | −0.131836 | [−0.149299, −0.111791] | 0/12 |
| 8 | Refinement | −0.082358 | +0.008755 | [−0.005004, +0.023500] | 7/12 |
| 8 | Hybrid | −0.082358 | −0.045747 | [−0.065491, −0.022946] | 2/12 |
| 16 | Direct | −0.261952 | −0.120165 | [−0.139319, −0.096860] | 0/12 |
| 16 | Refinement | −0.261952 | +0.018245 | [−0.003337, +0.039708] | 8/12 |
| 16 | Hybrid | −0.261952 | +0.008510 | [−0.020752, +0.038743] | 7/12 |

## By delay

| Method | 0 ms | 40 ms | 60 ms |
| --- | ---: | ---: | ---: |
| Direct | −0.084931 | −0.167596 | −0.126463 |
| Refinement | +0.017401 | +0.002473 | −0.020743 |
| Hybrid | −0.065504 | −0.063176 | +0.011954 |
| Uniform draws | −0.000807 | −0.013678 | −0.008251 |
| Full strength | −0.106566 | −0.219546 | −0.150704 |
| Direct alone | −0.136314 | −0.238618 | −0.180662 |
| Direct without history | −0.089902 | −0.215870 | −0.148025 |
| Hybrid without history | −0.057090 | −0.172826 | −0.129375 |
| Prior | −0.239901 | −0.097910 | −0.014100 |
| Noisy Rank | −0.015357 | +0.011633 | +0.008324 |
| Hybrid with Noisy Rank | −0.062711 | −0.054447 | +0.025283 |

## By reliability of the feedback channel

An unreliable channel substitutes an independent random value on half the reports in expectation. Scoring always uses the uncorrupted reward. The initial reward estimate, Prior, cannot react to corrupted reports. It still adapts its motion estimates.

| Report schedule | Method | Change | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: |
| Clean → clean | Direct | −0.145734 | [−0.160998, −0.130723] | 0/12 |
| Clean → clean | Refinement | +0.004340 | [−0.010014, +0.019200] | 7/12 |
| Clean → clean | Hybrid | −0.018522 | [−0.038684, +0.000764] | 2/12 |
| Clean → clean | Prior | −0.283137 | [−0.294630, −0.269807] | 0/12 |
| Clean → clean | Noisy Rank | −0.014867 | [−0.030934, +0.001239] | 4/12 |
| Clean → clean | Hybrid with Noisy Rank | −0.033388 | [−0.053036, −0.013549] | 3/12 |
| Clean → unreliable | Direct | −0.100572 | [−0.111430, −0.089476] | 0/12 |
| Clean → unreliable | Refinement | +0.000084 | [−0.013307, +0.013851] | 5/12 |
| Clean → unreliable | Hybrid | −0.026501 | [−0.038112, −0.013355] | 2/12 |
| Clean → unreliable | Prior | +0.013646 | [−0.001352, +0.028551] | 9/12 |
| Clean → unreliable | Noisy Rank | +0.005081 | [−0.001724, +0.012179] | 7/12 |
| Clean → unreliable | Hybrid with Noisy Rank | −0.022990 | [−0.033249, −0.013044] | 2/12 |
| Unreliable → clean | Direct | −0.157612 | [−0.176648, −0.136290] | 0/12 |
| Unreliable → clean | Refinement | −0.002149 | [−0.018742, +0.017197] | 3/12 |
| Unreliable → clean | Hybrid | −0.046877 | [−0.063071, −0.030167] | 1/12 |
| Unreliable → clean | Prior | −0.245076 | [−0.257520, −0.233848] | 0/12 |
| Unreliable → clean | Noisy Rank | −0.012232 | [−0.023088, +0.000221] | 3/12 |
| Unreliable → clean | Hybrid with Noisy Rank | −0.032298 | [−0.046781, −0.018832] | 2/12 |
| Unreliable → unreliable | Direct | −0.101403 | [−0.116320, −0.086958] | 0/12 |
| Unreliable → unreliable | Refinement | −0.003435 | [−0.011828, +0.003813] | 7/12 |
| Unreliable → unreliable | Hybrid | −0.063734 | [−0.078694, −0.047171] | 1/12 |
| Unreliable → unreliable | Prior | +0.045351 | [+0.030547, +0.060888] | 12/12 |
| Unreliable → unreliable | Noisy Rank | +0.028151 | [+0.011741, +0.042150] | 11/12 |
| Unreliable → unreliable | Hybrid with Noisy Rank | −0.033824 | [−0.044601, −0.022186] | 1/12 |

On consistently unreliable feedback, ignoring reports in the reward calculation (Prior) still beat Noisy Rank by +0.017200 on average, with a paired interval of [+0.001448, +0.032022] and 9/12 positive blocks. Prior performed poorly on reliable feedback. The system has yet to learn which conditions warrant each behavior.

## Does the loss persist?

These are absolute rewards averaged over all report schedules, delays and motor counts. Before uses 32 commands, early uses the first 8 commands after the event and late uses the final 16. The two goal groups must have the same pre-event score.

| Goal | Method | Before | Early | Late |
| --- | ---: | ---: | ---: | ---: |
| Fixed | Rank | −0.128048 | −0.028094 | −0.000546 |
| Fixed | Direct | −0.187932 | −0.149998 | −0.136699 |
| Fixed | Refinement | −0.127963 | −0.027974 | −0.006561 |
| Fixed | Hybrid | −0.136945 | −0.055185 | −0.039099 |
| Fixed | Noisy Rank | −0.129174 | −0.023623 | 0.010034 |
| Fixed | Hybrid with Noisy Rank | −0.121619 | −0.035908 | −0.035239 |
| Reversed | Rank | −0.128048 | −0.286937 | −0.022087 |
| Reversed | Direct | −0.187932 | −0.383920 | −0.150195 |
| Reversed | Refinement | −0.127963 | −0.287074 | −0.017030 |
| Reversed | Hybrid | −0.136945 | −0.363561 | −0.049130 |
| Reversed | Noisy Rank | −0.129174 | −0.259278 | −0.010034 |
| Reversed | Hybrid with Noisy Rank | −0.121619 | −0.338318 | −0.046461 |

Post-change performance combines the position reached by the time of the change and the response afterward. A lower average after a reversal alone cannot identify how quickly a controller understood the new goal. The separate [coasting comparison](axes.md) tests that distinction on independent sliders.

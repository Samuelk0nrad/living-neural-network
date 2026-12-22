# When did the reward correction switch off?

These counts describe the [calibration follow-up](calibration.md). All seven
frozen estimators used the same live computation on sampled training
histories and on real histories from the evaluation driver. These are
measurements after training. The original loss used no slope multiplier.

Off means calibration suppressed the varying part of the correction
in every window used to rank actions. Full means the opposite. Partial
includes mixtures. The prior and the mean adjustment still contribute.
The last two columns average the within-history standard deviations of
the prior and measured reward over up to eight recent outcomes.

## With all eighteen outcomes

| Source | Model | Choices | Off | Partial | Full | Prior SD | Reward SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Original | 12,288 | 65.67% | 27.66% | 6.67% | 0.07434 | 0.13159 |
| Training | Slope | 12,288 | 19.89% | 30.12% | 49.99% | 0.06286 | 0.13159 |
| Training | Stop slope | 12,288 | 49.69% | 43.96% | 6.35% | 0.10972 | 0.13159 |
| Training | Matched | 12,288 | 9.07% | 28.99% | 61.95% | 0.04896 | 0.13159 |
| Training | Stop matched | 12,288 | 47.60% | 44.91% | 7.49% | 0.10936 | 0.13159 |
| Training | Stop both | 12,288 | 49.19% | 44.41% | 6.40% | 0.11066 | 0.13159 |
| Training | Anchored | 12,288 | 18.75% | 23.57% | 57.68% | 0.05188 | 0.13159 |
| Driving | Original | 9,408 | 45.31% | 31.83% | 22.85% | 0.01705 | 0.17396 |
| Driving | Slope | 9,408 | 19.84% | 31.69% | 48.47% | 0.04029 | 0.17396 |
| Driving | Stop slope | 9,408 | 46.26% | 32.59% | 21.15% | 0.04111 | 0.17396 |
| Driving | Matched | 9,408 | 9.83% | 33.50% | 56.66% | 0.04102 | 0.17396 |
| Driving | Stop matched | 9,408 | 42.69% | 33.28% | 24.03% | 0.04206 | 0.17396 |
| Driving | Stop both | 9,408 | 45.72% | 32.97% | 21.31% | 0.04175 | 0.17396 |
| Driving | Anchored | 9,408 | 16.55% | 28.20% | 55.25% | 0.03227 | 0.17396 |

## With shorter histories

| Source | Model | Choices | Off | Partial | Full | Prior SD | Reward SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Original | 12,288 | 56.41% | 35.31% | 8.28% | 0.06182 | 0.10326 |
| Training | Slope | 12,288 | 19.19% | 29.64% | 51.17% | 0.05121 | 0.10326 |
| Training | Stop slope | 12,288 | 41.75% | 49.26% | 8.99% | 0.09006 | 0.10326 |
| Training | Matched | 12,288 | 9.33% | 28.68% | 62.00% | 0.03904 | 0.10326 |
| Training | Stop matched | 12,288 | 40.24% | 49.45% | 10.31% | 0.08972 | 0.10326 |
| Training | Stop both | 12,288 | 41.76% | 49.24% | 9.01% | 0.09087 | 0.10326 |
| Training | Anchored | 12,288 | 16.88% | 24.46% | 58.66% | 0.04044 | 0.10326 |
| Driving | Original | 1,344 | 28.12% | 58.85% | 13.02% | 0.02825 | 0.06779 |
| Driving | Slope | 1,344 | 9.97% | 39.66% | 50.37% | 0.04600 | 0.06779 |
| Driving | Stop slope | 1,344 | 24.03% | 61.76% | 14.21% | 0.05559 | 0.06779 |
| Driving | Matched | 1,344 | 4.39% | 32.89% | 62.72% | 0.04709 | 0.06779 |
| Driving | Stop matched | 1,344 | 23.14% | 61.76% | 15.10% | 0.05526 | 0.06779 |
| Driving | Stop both | 1,344 | 23.66% | 62.05% | 14.29% | 0.05622 | 0.06779 |
| Driving | Anchored | 1,344 | 9.23% | 33.18% | 57.59% | 0.03893 | 0.06779 |

## Where did the cost arise?

All 10,752 evaluation decisions count. Each model groups them by its own
state. Within each group, compare missed reward against Original on the
same choices, or bypass the slope on the same weights. Endpoints gives
the model measured future readings for scoring. Gap contribution is the
difference from Original multiplied by the group’s share of decisions.
Sum the three contributions to recover the overall gap before rounding.

High costs in a group can reflect difficult choices. The groups change
with the weights and cannot establish that clipping caused an error.
Bypass also recomputes the window mixture without slope calibration.

| Model | State | Choices | Cost | Original | Endpoints | Bypass | Gap contribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Off | 4,641 | 0.025969 | 0.025969 | 0.016800 | 0.036587 | +0.000000 |
| Original | Partial | 3,786 | 0.024579 | 0.024579 | 0.018430 | 0.025057 | +0.000000 |
| Original | Full | 2,325 | 0.018741 | 0.018741 | 0.016017 | 0.018626 | +0.000000 |
| Slope | Off | 2,001 | 0.043973 | 0.032482 | 0.041434 | 0.048217 | +0.002139 |
| Slope | Partial | 3,514 | 0.032883 | 0.023249 | 0.028943 | 0.033121 | +0.003148 |
| Slope | Full | 5,237 | 0.028779 | 0.021092 | 0.025240 | 0.028557 | +0.003744 |
| Stop slope | Off | 4,675 | 0.030511 | 0.030474 | 0.022093 | 0.043445 | +0.000016 |
| Stop slope | Partial | 3,896 | 0.019222 | 0.017577 | 0.015699 | 0.021224 | +0.000596 |
| Stop slope | Full | 2,181 | 0.023581 | 0.021185 | 0.020188 | 0.023162 | +0.000486 |
| Matched | Off | 984 | 0.056417 | 0.033006 | 0.060917 | 0.056486 | +0.002142 |
| Matched | Partial | 3,594 | 0.041813 | 0.025902 | 0.038999 | 0.041694 | +0.005318 |
| Matched | Full | 6,174 | 0.031075 | 0.021312 | 0.028318 | 0.031112 | +0.005606 |
| Stop matched | Off | 4,327 | 0.034140 | 0.031063 | 0.025747 | 0.047655 | +0.001238 |
| Stop matched | Partial | 3,961 | 0.020383 | 0.017428 | 0.016756 | 0.022955 | +0.001089 |
| Stop matched | Full | 2,464 | 0.029095 | 0.021798 | 0.024288 | 0.028810 | +0.001672 |
| Stop both | Off | 4,619 | 0.031604 | 0.031342 | 0.022627 | 0.046502 | +0.000113 |
| Stop both | Partial | 3,936 | 0.018708 | 0.016943 | 0.015160 | 0.021536 | +0.000646 |
| Stop both | Full | 2,197 | 0.024579 | 0.020800 | 0.020563 | 0.024146 | +0.000772 |
| Anchored | Off | 1,681 | 0.043686 | 0.030853 | 0.041607 | 0.048719 | +0.002006 |
| Anchored | Partial | 3,099 | 0.033510 | 0.024857 | 0.029943 | 0.033674 | +0.002494 |
| Anchored | Full | 5,972 | 0.030570 | 0.021476 | 0.026662 | 0.030342 | +0.005051 |

[Diagnostic design](saturation-protocol.md) · [Counts and sums per fit](data/saturation.json) · [Verified decisions](data/calibration-decisions.json)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

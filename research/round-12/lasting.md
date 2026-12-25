# How long does a good command stay good?

[Design](lasting-design.md) · [Generated practice worlds](time-credit.md) · [Action comparison](consequences.md)

Amplified sent the original command. We changed that one action and followed each branch for another 31 decisions. Forecast uses its 160 ms prediction. The best actual choices know which of seven commands would have worked at the named horizon. No controller received this information.

## Seven main bodies

## Does the best short move stay good?

Each training run supplies 896 questions. A row specifies how we picked one command. Each column scores that same choice over a different amount of time. Values are changes in mean reward relative to the issued command. The actual winners require outcomes available only to the evaluator. An exact tie shares weight equally.

| Choice | 160 ms | 320 ms | 640 ms | 1,280 ms |
| --- | ---: | ---: | ---: | ---: |
| Issued command | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Uniform over all seven | -0.004615 | -0.006508 | -0.008875 | -0.009547 |
| Uniform over six alternatives | -0.005384 | -0.007593 | -0.010354 | -0.011139 |
| Highest forecast | -0.001013 | -0.001866 | -0.003130 | -0.005057 |
| Best actual 160 ms | 0.004630 | 0.004224 | 0.003158 | 0.001312 |
| Best actual 320 ms | 0.003191 | 0.006594 | 0.009435 | 0.008245 |
| Best actual 640 ms | 0.001281 | 0.004545 | 0.016104 | 0.023072 |
| Best actual 1280 ms | -0.000995 | 0.001559 | 0.012281 | 0.038554 |

The true 160 ms winner gained 0.004630 [0.004350, 0.004910] over that first interval. Scoring the same command over 1,280 ms gave 0.001312 [-0.000859, 0.003693]. It beat the issued action on average in 6 of twelve runs at 1,280 ms. Intervals are descriptive paired 95% resamples of the twelve training runs.

## Which part of the missed opportunity came from the clock?

The horizon cost measures the loss from choosing the true 160 ms winner instead of the true winner for the scoring interval. The forecast cost measures the further change in lost reward from choosing the highest forecast. Its sign can be negative when an error helps over a longer interval. The two costs sum to total missed reward. Each interval is calculated on the paired differences.

| Scoring interval | Horizon cost | Forecast cost | Total missed reward |
| --- | ---: | ---: | ---: |
| 160 ms | 0.000000 [0.000000, 0.000000] | 0.005644 [0.005330, 0.005958] | 0.005644 [0.005330, 0.005958] |
| 320 ms | 0.002369 [0.002019, 0.002704] | 0.006090 [0.005472, 0.006684] | 0.008460 [0.008003, 0.008903] |
| 640 ms | 0.012946 [0.012282, 0.013645] | 0.006288 [0.005296, 0.007267] | 0.019233 [0.018218, 0.020279] |
| 1,280 ms | 0.037242 [0.035472, 0.039032] | 0.006369 [0.004390, 0.008568] | 0.043611 [0.041453, 0.045743] |

The forecast predicted a gain of 0.001584 [0.001469, 0.001717] for its favorite. The measured 160 ms gain was -0.001013 [-0.001166, -0.000840]. Mean optimism (predicted minus measured) was 0.002598 [0.002391, 0.002819]. Across all six alternatives the mean absolute error in their predicted gains was 0.009696 [0.009336, 0.010024].

## How often did the choice matter?

Upside and harm average the positive gains and the magnitudes of losses against the issued action, each including zeros for all other cases. Their difference gives the net gain. Worse counts strict losses. Best includes exact ties. Near includes choices within 5% of the actual range of all seven outcomes from the same state. All choices count as best and near when the outcomes coincide.

| Scored over | Choice | Upside | Harm | Worse | Best | Near |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 160 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 37.5% | 44.1% |
| 160 ms | Highest forecast | 0.001182 | 0.002196 | 28.5% | 36.7% | 42.0% |
| 160 ms | Best actual 160 ms | 0.004630 | 0.000000 | 0.0% | 100.0% | 100.0% |
| 320 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 36.3% | 44.4% |
| 320 ms | Highest forecast | 0.001467 | 0.003333 | 30.5% | 34.1% | 40.3% |
| 320 ms | Best actual 160 ms | 0.005065 | 0.000840 | 14.7% | 65.1% | 72.2% |
| 640 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 30.2% | 38.2% |
| 640 ms | Highest forecast | 0.003818 | 0.006948 | 31.3% | 28.7% | 34.8% |
| 640 ms | Best actual 160 ms | 0.008354 | 0.005196 | 26.7% | 43.2% | 49.9% |
| 1,280 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 22.7% | 30.9% |
| 1,280 ms | Highest forecast | 0.009019 | 0.014075 | 31.8% | 21.5% | 28.3% |
| 1,280 ms | Best actual 160 ms | 0.015819 | 0.014507 | 33.1% | 28.6% | 36.1% |

## Four additional bodies

## Does the best short move stay good?

Each training run supplies 512 questions. A row specifies how we picked one command. Each column scores that same choice over a different amount of time. Values are changes in mean reward relative to the issued command. The actual winners require outcomes available only to the evaluator. An exact tie shares weight equally.

| Choice | 160 ms | 320 ms | 640 ms | 1,280 ms |
| --- | ---: | ---: | ---: | ---: |
| Issued command | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Uniform over all seven | -0.001423 | -0.002743 | -0.005131 | -0.009753 |
| Uniform over six alternatives | -0.001661 | -0.003200 | -0.005986 | -0.011379 |
| Highest forecast | -0.000209 | -0.000521 | -0.001884 | -0.007146 |
| Best actual 160 ms | 0.002368 | 0.003492 | 0.004621 | 0.002815 |
| Best actual 320 ms | 0.001913 | 0.004077 | 0.006618 | 0.005634 |
| Best actual 640 ms | 0.001004 | 0.002843 | 0.009188 | 0.018628 |
| Best actual 1280 ms | 0.000319 | 0.001122 | 0.005603 | 0.027900 |

The true 160 ms winner gained 0.002368 [0.002237, 0.002511] over that first interval. Scoring the same command over 1,280 ms gave 0.002815 [0.000695, 0.005111]. It beat the issued action on average in 9 of twelve runs at 1,280 ms. Intervals are descriptive paired 95% resamples of the twelve training runs.

## Which part of the missed opportunity came from the clock?

The horizon cost measures the loss from choosing the true 160 ms winner instead of the true winner for the scoring interval. The forecast cost measures the further change in lost reward from choosing the highest forecast. Its sign can be negative when an error helps over a longer interval. The two costs sum to total missed reward. Each interval is calculated on the paired differences.

| Scoring interval | Horizon cost | Forecast cost | Total missed reward |
| --- | ---: | ---: | ---: |
| 160 ms | 0.000000 [0.000000, 0.000000] | 0.002577 [0.002432, 0.002723] | 0.002577 [0.002432, 0.002723] |
| 320 ms | 0.000585 [0.000512, 0.000664] | 0.004013 [0.003758, 0.004271] | 0.004598 [0.004369, 0.004824] |
| 640 ms | 0.004567 [0.004108, 0.005054] | 0.006505 [0.005818, 0.007156] | 0.011072 [0.010607, 0.011557] |
| 1,280 ms | 0.025085 [0.022514, 0.027563] | 0.009961 [0.007912, 0.012096] | 0.035046 [0.032528, 0.037299] |

The forecast predicted a gain of 0.002754 [0.002482, 0.003022] for its favorite. The measured 160 ms gain was -0.000209 [-0.000294, -0.000131]. Mean optimism (predicted minus measured) was 0.002963 [0.002648, 0.003275]. Across all six alternatives the mean absolute error in their predicted gains was 0.006221 [0.005933, 0.006511].

## How often did the choice matter?

Upside and harm average the positive gains and the magnitudes of losses against the issued action, each including zeros for all other cases. Their difference gives the net gain. Worse counts strict losses. Best includes exact ties. Near includes choices within 5% of the actual range of all seven outcomes from the same state. All choices count as best and near when the outcomes coincide.

| Scored over | Choice | Upside | Harm | Worse | Best | Near |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 160 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 29.6% | 34.9% |
| 160 ms | Highest forecast | 0.000686 | 0.000895 | 33.2% | 38.6% | 40.9% |
| 160 ms | Best actual 160 ms | 0.002368 | 0.000000 | 0.0% | 100.0% | 100.0% |
| 320 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 29.1% | 35.4% |
| 320 ms | Highest forecast | 0.001217 | 0.001738 | 34.2% | 37.0% | 40.0% |
| 320 ms | Best actual 160 ms | 0.003730 | 0.000238 | 6.2% | 83.8% | 87.6% |
| 640 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 27.1% | 33.5% |
| 640 ms | Highest forecast | 0.002635 | 0.004519 | 35.1% | 32.1% | 35.4% |
| 640 ms | Best actual 160 ms | 0.006667 | 0.002046 | 16.8% | 62.0% | 66.9% |
| 1,280 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 25.0% | 31.4% |
| 1,280 ms | Highest forecast | 0.007962 | 0.015109 | 35.2% | 27.4% | 31.9% |
| 1,280 ms | Best actual 160 ms | 0.012829 | 0.010015 | 24.8% | 44.7% | 49.8% |

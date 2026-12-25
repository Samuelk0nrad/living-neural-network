# How long does a good action stay good?

[Study design](time-credit-design.md) · [Action comparison](consequence-design.md) · [Overview](README.md)

We changed one command in a copy of a generated practice world. Amplified immediately resumed acting on the resulting observations and feedback. We judged every choice four ways, using the same physical trajectories. The model was trained to predict effects over 160 ms.

## Does the best short move stay good?

Each training run supplies 576 questions. A row specifies how we picked one command. Each column scores that same choice over a different amount of time. Values are changes in mean reward relative to the issued command. The actual winners require outcomes available only to the evaluator. An exact tie shares weight equally.

| Choice | 160 ms | 320 ms | 640 ms | 1,280 ms |
| --- | ---: | ---: | ---: | ---: |
| Issued command | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Uniform over all seven | -0.003748 | -0.006976 | -0.013308 | -0.019128 |
| Uniform over six alternatives | -0.004373 | -0.008138 | -0.015526 | -0.022316 |
| Highest forecast | -0.000186 | -0.002001 | -0.005447 | -0.010060 |
| Best actual 160 ms | 0.006894 | 0.005605 | -0.000227 | -0.008111 |
| Best actual 320 ms | 0.004581 | 0.008815 | 0.010748 | 0.003445 |
| Best actual 640 ms | 0.001837 | 0.005886 | 0.017958 | 0.019326 |
| Best actual 1280 ms | 0.000339 | 0.003063 | 0.013605 | 0.028718 |

The true 160 ms winner gained 0.006894 [0.006473, 0.007309] over that first interval. Scoring the same command over 1,280 ms gave -0.008111 [-0.011196, -0.005150]. It beat the issued action on average in 1 of twelve runs at 1,280 ms. Intervals are descriptive paired 95% resamples of the twelve training runs.

## Which part of the missed opportunity came from the clock?

The horizon cost measures the loss from choosing the true 160 ms winner instead of the true winner for the scoring interval. The forecast cost measures the further change in lost reward from choosing the highest forecast. Its sign can be negative when an error helps over a longer interval. The two costs sum to total missed reward. Each interval is calculated on the paired differences.

| Scoring interval | Horizon cost | Forecast cost | Total missed reward |
| --- | ---: | ---: | ---: |
| 160 ms | 0.000000 [0.000000, 0.000000] | 0.007080 [0.006596, 0.007558] | 0.007080 [0.006596, 0.007558] |
| 320 ms | 0.003210 [0.002728, 0.003715] | 0.007606 [0.006553, 0.008754] | 0.010816 [0.010024, 0.011641] |
| 640 ms | 0.018185 [0.016223, 0.020395] | 0.005219 [0.002999, 0.007219] | 0.023404 [0.022307, 0.024554] |
| 1,280 ms | 0.036829 [0.033464, 0.040364] | 0.001949 [-0.001266, 0.004886] | 0.038778 [0.036984, 0.040482] |

The forecast predicted a gain of 0.001545 [0.001371, 0.001754] for its favorite. The measured 160 ms gain was -0.000186 [-0.000444, 0.000037]. Mean optimism (predicted minus measured) was 0.001731 [0.001475, 0.002038]. Across all six alternatives the mean absolute error in their predicted gains was 0.010394 [0.009704, 0.011066].

## How often did the choice matter?

Upside and harm average the positive gains and the magnitudes of losses against the issued action, each including zeros for all other cases. Their difference gives the net gain. Worse counts strict losses. Best includes exact ties. Near includes choices within 5% of the actual range of all seven outcomes from the same state. All choices count as best and near when the outcomes coincide.

| Scored over | Choice | Upside | Harm | Worse | Best | Near |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 160 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 28.2% | 35.8% |
| 160 ms | Highest forecast | 0.001963 | 0.002149 | 31.6% | 27.0% | 33.2% |
| 160 ms | Best actual 160 ms | 0.006894 | 0.000000 | 0.0% | 100.0% | 100.0% |
| 320 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 29.5% | 38.4% |
| 320 ms | Highest forecast | 0.002070 | 0.004071 | 35.6% | 26.4% | 33.2% |
| 320 ms | Best actual 160 ms | 0.007144 | 0.001540 | 15.9% | 64.6% | 72.5% |
| 640 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 28.4% | 37.9% |
| 640 ms | Highest forecast | 0.004335 | 0.009781 | 36.0% | 25.0% | 32.5% |
| 640 ms | Best actual 160 ms | 0.009847 | 0.010075 | 28.2% | 43.5% | 51.6% |
| 1,280 ms | Issued command | 0.000000 | 0.000000 | 0.0% | 26.8% | 36.5% |
| 1,280 ms | Highest forecast | 0.007358 | 0.017418 | 35.8% | 22.9% | 30.8% |
| 1,280 ms | Best actual 160 ms | 0.013018 | 0.021129 | 32.7% | 35.1% | 42.7% |

These questions compare seven possible first commands. A better performance by a choice made with hindsight cannot show that the controller could have identified it in advance. The experiments leave open whether changing the training horizon improves sustained steering or transfers to other bodies.

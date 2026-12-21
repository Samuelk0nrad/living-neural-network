# What did the model leave on the table? · Fresh runs

**10,752 identical decision points per observer.** The original GPU
model drove each matching body. Observers received the same real
history and candidates. They had to choose before we tried each one
twice on an independent copy. The driver completed the original visit
with its recorded scores, crash count and proposal budget unchanged.

Regret is the 160 ms mean reward lost against the best command in
that set. Lower is better. Full visits allow replanning every 80 ms.
On development data the nine architectures each have their own driver.
A model only competes against others on the same recorded histories.

Random choice costs 0.038885 reward on average. Zero drive costs
0.033331. All actions tie in 19.63% of sets. At least one
branch crashes or falls in 5.22% of sets. All sets count.

## Choice and forecast quality

Best includes true ties. Best when different excludes decisions
where every command tied. If some commands tie for the highest
reward, any of those counts. Rank gives half credit to ties and compares
every pair. Errors are root mean squared errors in movement and reward
relative to zero drive. The perfect-endpoint check scores the measured
positions after prediction. This diagnostic is unavailable during control.

| Observer | Regret | Best | Best when different | Rank | Movement error | Reward gap error | Perfect endpoints | No failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original training | 0.024961 | 38.99% | 24.08% | 62.44% | 0.08111 | 0.07130 | 0.018175 | 0.023044 |
| Same menus vs zero | 0.025440 | 38.83% | 23.89% | 62.17% | 0.08203 | 0.07211 | 0.018510 | 0.023252 |
| All pairs | 0.025487 | 38.82% | 23.87% | 62.04% | 0.08211 | 0.07031 | 0.019123 | 0.023338 |
| Fixed 8 (CPU) | 0.029438 | 36.82% | 21.39% | 60.16% | 0.08930 | 0.06597 | 0.023053 | 0.027224 |
| Adaptive 8/16 (CPU) | 0.027532 | 37.18% | 21.84% | 60.79% | 0.08930 | 0.06733 | 0.020180 | 0.025203 |

## How much did the choice cost change?

Negative means lower regret. Resample whole training seeds 20,000
times after averaging all starts, timings, bodies and architectures
within each seed. Intervals are descriptive and unadjusted for
the number of tests. The 19-action decisions fall at different times
than the 21-action decisions. Their difference cannot isolate set size.

| Observer | Against | Change | 95% interval | Lower fits | Ordinary | 40 ms | 19 actions | 21 actions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same menus vs zero | Original training | +0.000479 | [-0.000186, +0.001175] | 4/12 | +0.000741 | +0.000217 | +0.000630 | +0.000328 |
| All pairs | Original training | +0.000526 | [-0.000204, +0.001273] | 4/12 | +0.000834 | +0.000218 | +0.000697 | +0.000354 |
| All pairs | Same menus vs zero | +0.000047 | [-0.000239, +0.000353] | 6/12 | +0.000093 | +0.000001 | +0.000067 | +0.000026 |
| Fixed 8 (CPU) | Original training | +0.004477 | [+0.003629, +0.005381] | 0/12 | +0.006352 | +0.002603 | +0.004075 | +0.004880 |
| Fixed 8 (CPU) | Same menus vs zero | +0.003998 | [+0.002801, +0.005198] | 0/12 | +0.005611 | +0.002386 | +0.003444 | +0.004552 |
| Adaptive 8/16 (CPU) | Original training | +0.002571 | [+0.001940, +0.003217] | 0/12 | +0.003036 | +0.002106 | +0.002699 | +0.002443 |
| Adaptive 8/16 (CPU) | Same menus vs zero | +0.002092 | [+0.001239, +0.002920] | 1/12 | +0.002295 | +0.001889 | +0.002069 | +0.002115 |

## Regret by body

| Body | Original training | Same menus vs zero | All pairs | Fixed 8 (CPU) | Adaptive 8/16 (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | 0.017199 | 0.017507 | 0.017726 | 0.023345 | 0.022481 |
| Reaching arm | 0.078808 | 0.079135 | 0.079014 | 0.090287 | 0.083020 |
| Planar drone | 0.007163 | 0.007403 | 0.007196 | 0.007652 | 0.007961 |
| Cart and pole | 0.020505 | 0.022123 | 0.022229 | 0.023369 | 0.023092 |
| Tracker | 0.029441 | 0.030485 | 0.030856 | 0.036867 | 0.033754 |
| Quadcopter | 0.000623 | 0.000703 | 0.000630 | 0.000716 | 0.000715 |
| Rover | 0.020987 | 0.020723 | 0.020756 | 0.023831 | 0.021702 |

## Where would perfect movement forecasts help?

For All pairs, replace the predicted readings with the actual
readings at 80 and 160 ms. Keep the reward estimator and its history
fixed. No true rewards are supplied until after the choice. This
offline comparison cannot separate uncertainty about the goal from
reward information missing in the sensors, such as a crash between
readings. A negative change in regret favors measured readings.

The last two columns show how often at least one alternative caused
a fall or crash and what fraction of all missed reward came from
those sets under the original predictions. A risky alternative can
be present even if the chosen command was safe. All starts count.

| Body | Regret | Measured readings | Change | Lower fits | Risky sets | Share of regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | 0.017726 | 0.014702 | -0.003024 | 11/12 | 0.00% | 0.00% |
| Reaching arm | 0.079014 | 0.060782 | -0.018232 | 12/12 | 0.00% | 0.00% |
| Planar drone | 0.007196 | 0.007257 | +0.000061 | 7/12 | 17.84% | 73.80% |
| Cart and pole | 0.022229 | 0.018000 | -0.004229 | 10/12 | 11.20% | 80.14% |
| Tracker | 0.030856 | 0.022765 | -0.008091 | 12/12 | 0.00% | 0.00% |
| Quadcopter | 0.000630 | 0.000713 | +0.000083 | 5/12 | 7.49% | 74.91% |
| Rover | 0.020756 | 0.009640 | -0.011116 | 12/12 | 0.00% | 0.00% |
| All seven | 0.025487 | 0.019123 | -0.006364 | 12/12 | 5.22% | 13.23% |

[Full visits](fresh.md) · [Measured choices](data/fresh-decisions.json) · [Protocol](protocol.md)

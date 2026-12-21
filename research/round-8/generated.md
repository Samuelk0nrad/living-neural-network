# What transferred to other generated worlds?

**12,288 physical situations per model, each scored four ways.**
These are new instances of the four training families. The
[separate body test](fresh-decisions.md) asks a different question.
The test crossed histories of 32 and 128 commands, random actions
or actions held four times, 0 and 40 ms motor delays, two goals and
two ways of presenting each goal. Use both 19 and 21 options.

Each goal was either reached earlier in the history or sampled
independently. The network received previous rewards. We presented
the same measurements both directly and translated relative to
the target. A change of coordinates leaves movement and reward
labels untouched. The four views share the same underlying state.

## Consequences, reward differences and choices

Movement and reward errors compare effects relative to zero drive.
The errors are root mean squared within a fit, then averaged across
twelve fits. Best includes ties. Rank compares pairs of nonzero
commands. Reward missed compares the model's pick with the best
mean reward available over 160 ms. Smaller is better for errors
and missed reward. No goal labels trained the first row.

| Observer | Movement error | Reward gap error | Best | Rank | Reward missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before goal training | 0.050119 | 0.030142 | 41.53% | 68.65% | 0.022715 |
| Physics first | 0.049414 | 0.025681 | 48.72% | 75.47% | 0.014238 |
| Restart | 0.049476 | 0.025651 | 48.99% | 75.83% | 0.013825 |
| Cold | 0.050122 | 0.025885 | 47.73% | 74.80% | 0.014458 |
| Physics then zero | 0.049390 | 0.025744 | 48.63% | 75.44% | 0.014171 |
| Joint | 0.049476 | 0.025654 | 49.00% | 75.84% | 0.013838 |
| Same menus vs zero | 0.049439 | 0.025818 | 48.90% | 75.71% | 0.013864 |
| Original training | 0.049033 | 0.025333 | 49.93% | 76.30% | 0.013352 |
| Fixed 8 (CPU) | 0.051161 | 0.025850 | 46.38% | 73.86% | 0.015120 |
| Adaptive 8/16 (CPU) | 0.051161 | 0.025668 | 46.52% | 74.04% | 0.014828 |

Predicting the same movement for every action gives 0.061802 error.
Predicting the same reward gives 0.029750 error.
Choosing uniformly at random costs 0.037951 reward on average.

## Which changes reduced missed reward?

Negative means the first model did better. Fits count the twelve
paired training runs. Intervals use 20,000 resamples of whole fits.
The final columns separate random histories from held commands
and original coordinates from those relative to the goal.

| Model | Reference | Change | 95% interval | Lower fits | Random | Held | Original | Relative |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | Original training | +0.000486 | [+0.000311, +0.000649] | 1 | +0.000669 | +0.000303 | +0.000514 | +0.000458 |
| Joint | Same menus vs zero | -0.000026 | [-0.000090, +0.000038] | 7 | +0.000032 | -0.000085 | +0.000034 | -0.000086 |
| Same menus vs zero | Original training | +0.000512 | [+0.000332, +0.000695] | 0 | +0.000637 | +0.000388 | +0.000480 | +0.000544 |
| Physics first | Restart | +0.000413 | [+0.000156, +0.000653] | 2 | +0.000487 | +0.000339 | +0.000583 | +0.000242 |
| Physics first | Joint | +0.000400 | [+0.000149, +0.000638] | 2 | +0.000466 | +0.000334 | +0.000568 | +0.000232 |
| Physics first | Cold | -0.000220 | [-0.000431, -0.000016] | 8 | -0.000640 | +0.000199 | -0.000166 | -0.000274 |
| Physics first | Physics then zero | +0.000067 | [-0.000023, +0.000168] | 4 | +0.000095 | +0.000039 | +0.000183 | -0.000049 |

These diagnostics cannot select a method or change the default.
[Protocol](stages-protocol.md) · [Raw cells](data/generated.json) · [Reproduction](reproduce.md)

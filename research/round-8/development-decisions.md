# What did the model leave on the table? · Development

**24,192 identical decision points per observer.** The original GPU
model drove each matching body. Observers received the same real
history and candidates. They had to choose before we tried each one
twice on an independent copy. The driver completed the original visit
with its recorded scores, crash count and proposal budget unchanged.

Regret is the 160 ms mean reward lost against the best command in
that set. Lower is better. Full visits allow replanning every 80 ms.
On development data the nine architectures each have their own driver.
A model only competes against others on the same recorded histories.

Random choice costs 0.039441 reward on average. Zero drive costs
0.033861. All actions tie in 19.65% of sets. At least one
branch crashes or falls in 5.49% of sets. All sets count.

## Choice and forecast quality

Best includes true ties. Best when different excludes decisions
where every command tied. If some commands tie for the highest
reward, any of those counts. Rank gives half credit to ties and compares
every pair. Errors are root mean squared errors in movement and reward
relative to zero drive. The perfect-endpoint check scores the measured
positions after prediction. This diagnostic is unavailable during control.

| Observer | Regret | Best | Best when different | Rank | Movement error | Reward gap error | Perfect endpoints | No failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original training | 0.025071 | 38.72% | 23.74% | 62.26% | 0.08369 | 0.07415 | 0.018185 | 0.022368 |
| Same menus vs zero | 0.025777 | 38.41% | 23.36% | 61.72% | 0.08504 | 0.07110 | 0.018912 | 0.023283 |
| All pairs | 0.026231 | 38.22% | 23.11% | 61.62% | 0.08518 | 0.07017 | 0.019451 | 0.023789 |
| Soft ranking | 0.025632 | 38.60% | 23.59% | 61.85% | 0.08507 | 0.07119 | 0.018830 | 0.023200 |
| Regret | 0.026903 | 38.10% | 22.96% | 61.23% | 0.08559 | 0.07035 | 0.020773 | 0.024510 |
| Effects | 0.026024 | 38.46% | 23.41% | 61.79% | 0.08370 | 0.07213 | 0.019301 | 0.023558 |

## How much did the choice cost change?

Negative means lower regret. Resample whole training seeds 20,000
times after averaging all starts, timings, bodies and architectures
within each seed. Intervals are descriptive and unadjusted for
the number of tests. The 19-action decisions fall at different times
than the 21-action decisions. Their difference cannot isolate set size.

| Observer | Against | Change | 95% interval | Lower fits | Ordinary | 40 ms | 19 actions | 21 actions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same menus vs zero | Original training | +0.000706 | [-0.000475, +0.002324] | 1/6 | +0.000808 | +0.000604 | +0.000583 | +0.000829 |
| All pairs | Original training | +0.001160 | [+0.000138, +0.002350] | 1/6 | +0.001723 | +0.000597 | +0.000816 | +0.001505 |
| All pairs | Same menus vs zero | +0.000454 | [-0.000066, +0.000986] | 1/6 | +0.000915 | -0.000007 | +0.000233 | +0.000676 |
| Soft ranking | Original training | +0.000561 | [-0.000470, +0.001953] | 2/6 | +0.000842 | +0.000280 | +0.000412 | +0.000710 |
| Soft ranking | Same menus vs zero | -0.000145 | [-0.000394, +0.000075] | 4/6 | +0.000034 | -0.000324 | -0.000171 | -0.000119 |
| Regret | Original training | +0.001832 | [+0.000669, +0.003043] | 1/6 | +0.003146 | +0.000517 | +0.001661 | +0.002002 |
| Regret | Same menus vs zero | +0.001126 | [+0.000298, +0.002061] | 1/6 | +0.002338 | -0.000087 | +0.001078 | +0.001173 |
| Effects | Original training | +0.000953 | [+0.000156, +0.001931] | 1/6 | +0.001575 | +0.000330 | +0.000807 | +0.001098 |
| Effects | Same menus vs zero | +0.000247 | [-0.000469, +0.000855] | 2/6 | +0.000768 | -0.000275 | +0.000225 | +0.000269 |

## Regret by body

| Body | Original training | Same menus vs zero | All pairs | Soft ranking | Regret | Effects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | 0.017018 | 0.018550 | 0.018565 | 0.018470 | 0.019136 | 0.017864 |
| Reaching arm | 0.075250 | 0.076229 | 0.078705 | 0.075595 | 0.080441 | 0.078717 |
| Planar drone | 0.010937 | 0.010193 | 0.010164 | 0.010351 | 0.010570 | 0.010285 |
| Cart and pole | 0.022109 | 0.021455 | 0.021358 | 0.021018 | 0.020620 | 0.021222 |
| Tracker | 0.029311 | 0.031910 | 0.032662 | 0.031746 | 0.034347 | 0.032131 |
| Quadcopter | 0.001152 | 0.001075 | 0.001043 | 0.000970 | 0.001188 | 0.001115 |
| Rover | 0.019722 | 0.021027 | 0.021124 | 0.021273 | 0.022019 | 0.020832 |

## Regret by predictor

| Predictor | Original training | Same menus vs zero | All pairs | Soft ranking | Regret | Effects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small original | 0.024300 | 0.024477 | 0.025129 | 0.024435 | 0.025608 | 0.025566 |
| Small attention | 0.026326 | 0.027368 | 0.028174 | 0.026821 | 0.028579 | 0.028022 |
| Small signed | 0.024904 | 0.024780 | 0.025575 | 0.024924 | 0.026629 | 0.025415 |
| Medium original | 0.025900 | 0.027893 | 0.027028 | 0.027209 | 0.028188 | 0.027855 |
| Medium attention | 0.024185 | 0.025078 | 0.025267 | 0.024911 | 0.026599 | 0.025141 |
| Medium signed | 0.025699 | 0.026199 | 0.026813 | 0.026072 | 0.027053 | 0.026511 |
| Large original | 0.023549 | 0.023993 | 0.025289 | 0.024585 | 0.025281 | 0.025128 |
| Large attention | 0.027008 | 0.027689 | 0.027759 | 0.027429 | 0.028161 | 0.027086 |
| Large signed | 0.023770 | 0.024517 | 0.025049 | 0.024303 | 0.026028 | 0.023492 |

[Full visits](development.md) · [Measured choices](data/development-decisions.json) · [Protocol](protocol.md)

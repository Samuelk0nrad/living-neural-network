# Further experiments · Paired measurements

The [study guide](README.md) and each prespecified protocol explain
the decisions. Each table uses a named reference. **Positive gain** means
more reward or less error and fewer crashes, as appropriate. For a cost
the gain is the reference value minus the test value. Each seed column
reports the average paired gain at one independent training initialization.

A paired win is strict. Panels of 24 or 48 trials have four or eight
trials per training seed. Source evaluations aggregate by seed, so
those rows use six comparisons. The [motor experiment](drives.md) and
[signal scale test](signal-scale.md) also compare six fits. Each fit uses
the same physical recordings for a given apparatus. A trial that combines
multiple bodies or visits counts only once. Values below are rounded after the comparisons.
The same measurement can appear under more than one reference.

## Does predicting two steps help on a new arm?

Two-step training improved control of the new sliding arm in all six fits. The average reward remained negative and the quadcopter crashed slightly more often, so the original model remains the default.

Two versions of the same network saw the same pairs of commands. One trained on measured history before each step. The other had to predict the second outcome using its own first forecast. Both used the same two-step planner during evaluation. See the [design](center-path.md) and [raw trials](./data/center-path.json).

### Telescoping arm · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.316819 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.225117 | 0.091702 | 16/24 | 0 | 0.168570 | 0.113927 | 0.041983 | 0.083095 | 0.060288 | 0.082350 |
| No motor input | −0.707237 | −0.390418 | 2/24 | 0 | −0.008076 | −0.666948 | −0.394497 | −0.506435 | −0.115964 | −0.650586 |
| Random commands | −0.793962 | −0.477143 | 1/24 | 0 | −0.461548 | −0.573760 | −0.277882 | −0.535711 | −0.444622 | −0.569334 |

### Telescoping arm · Full visit vs. no motor input

Mean reward. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.316819 | 0.390418 | 22/24 | 0 | 0.008076 | 0.666948 | 0.394497 | 0.506435 | 0.115964 | 0.650586 |
| Two steps | −0.225117 | 0.482120 | 22/24 | 0 | 0.176646 | 0.780875 | 0.436481 | 0.589531 | 0.176251 | 0.732936 |
| No motor input | −0.707237 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.793962 | −0.086725 | 13/24 | 0 | −0.453472 | 0.093188 | 0.116615 | −0.029276 | −0.328658 | 0.081251 |

### Telescoping arm · Full visit vs. random commands

Mean reward. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.316819 | 0.477143 | 23/24 | 0 | 0.461548 | 0.573760 | 0.277882 | 0.535711 | 0.444622 | 0.569334 |
| Two steps | −0.225117 | 0.568845 | 24/24 | 0 | 0.630119 | 0.687687 | 0.319866 | 0.618807 | 0.504910 | 0.651685 |
| No motor input | −0.707237 | 0.086725 | 11/24 | 0 | 0.453472 | −0.093188 | −0.116615 | 0.029276 | 0.328658 | −0.081251 |
| Random commands | −0.793962 | — | — | — | — | — | — | — | — | — |

### Reaching arm · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.158451 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.163166 | −0.004715 | 12/24 | 0 | 0.015278 | 0.072590 | −0.029021 | −0.058387 | 0.010904 | −0.039654 |
| No motor input | −0.792191 | −0.633740 | 0/24 | 0 | −0.514053 | −0.399847 | −0.696788 | −0.726545 | −0.651111 | −0.814095 |
| Random commands | −0.785601 | −0.627150 | 1/24 | 0 | −0.564785 | −0.409336 | −0.777409 | −0.579889 | −0.597820 | −0.833660 |

### Planar drone · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.883049 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.878553 | 0.004496 | 13/24 | 0 | −0.012272 | 0.008029 | 0.007480 | −0.012586 | 0.011239 | 0.025086 |
| No motor input | −0.810226 | 0.072824 | 23/24 | 0 | 0.090424 | 0.044167 | 0.031567 | 0.089631 | 0.089910 | 0.091243 |
| Random commands | −0.855516 | 0.027533 | 17/24 | 0 | 0.030662 | 0.016198 | −0.000255 | 0.032893 | 0.050113 | 0.035589 |

### Cart and pole · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.389587 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.386836 | 0.002751 | 14/24 | 0 | −0.062969 | −0.069586 | 0.088072 | −0.017375 | 0.028179 | 0.050184 |
| No motor input | −0.107470 | 0.282117 | 23/24 | 0 | 0.235500 | 0.222301 | 0.348591 | 0.310438 | 0.236701 | 0.339170 |
| Random commands | −0.299171 | 0.090415 | 20/24 | 0 | 0.085016 | 0.036270 | 0.174434 | 0.079186 | 0.008888 | 0.158698 |

### Tracker · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 0.156088 | — | — | — | — | — | — | — | — | — |
| Two steps | 0.140032 | −0.016055 | 9/24 | 0 | −0.013001 | 0.053367 | −0.058548 | −0.109229 | 0.015117 | 0.015962 |
| No motor input | −0.391780 | −0.547868 | 1/24 | 0 | −0.597929 | −0.472015 | −0.584225 | −0.586799 | −0.672796 | −0.373444 |
| Random commands | −0.861966 | −1.018054 | 0/24 | 0 | −0.942344 | −1.064457 | −0.964658 | −1.094987 | −1.011433 | −1.030442 |

### Quadcopter · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.553647 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.566391 | −0.012743 | 9/24 | 0 | −0.029735 | −0.037936 | 0.012853 | 0.019299 | −0.034333 | −0.006608 |
| No motor input | −0.294278 | 0.259369 | 24/24 | 0 | 0.244529 | 0.240824 | 0.281534 | 0.253713 | 0.249916 | 0.285699 |
| Random commands | −0.516915 | 0.036733 | 17/24 | 0 | 0.018105 | 0.072618 | 0.031239 | 0.040753 | 0.036905 | 0.020776 |

### Rover · Full visit

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 0.144512 | — | — | — | — | — | — | — | — | — |
| Two steps | 0.111713 | −0.032798 | 10/24 | 0 | 0.038115 | −0.053416 | −0.029726 | −0.143710 | 0.054960 | −0.063012 |
| No motor input | −0.867225 | −1.011736 | 0/24 | 0 | −1.059262 | −0.911988 | −0.971560 | −1.146046 | −0.981599 | −0.999962 |
| Random commands | −0.832615 | −0.977127 | 0/24 | 0 | −1.034865 | −0.762309 | −0.839883 | −0.991686 | −1.101337 | −1.132681 |

### Telescoping arm · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.507175 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.412748 | 0.094427 | 19/24 | 0 | 0.159562 | 0.033867 | 0.040426 | 0.150314 | 0.072761 | 0.109632 |
| No motor input | −0.707237 | −0.200062 | 4/24 | 0 | 0.002552 | −0.285222 | −0.193790 | −0.190832 | 0.001515 | −0.534597 |
| Random commands | −0.746427 | −0.239252 | 3/24 | 0 | −0.332037 | −0.255618 | −0.092876 | −0.128817 | −0.132053 | −0.494110 |

### Reaching arm · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.215259 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.211839 | 0.003420 | 9/24 | 0 | −0.046013 | −0.058627 | 0.030738 | −0.040622 | 0.165486 | −0.030441 |
| No motor input | −0.773418 | −0.558160 | 2/24 | 0 | −0.249599 | −0.514275 | −0.645292 | −0.545168 | −0.576328 | −0.818297 |
| Random commands | −0.779619 | −0.564361 | 1/24 | 0 | −0.564741 | −0.486676 | −0.770227 | −0.364991 | −0.347237 | −0.852294 |

### Planar drone · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.891903 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.888615 | 0.003288 | 12/24 | 0 | 0.013278 | 0.006862 | −0.007199 | −0.002357 | 0.006672 | 0.002472 |
| No motor input | −0.841503 | 0.050400 | 23/24 | 0 | 0.096314 | 0.031807 | 0.017796 | 0.058087 | 0.015325 | 0.083070 |
| Random commands | −0.868957 | 0.022946 | 17/24 | 0 | 0.055648 | 0.021657 | 0.001945 | 0.001767 | 0.016617 | 0.040041 |

### Cart and pole · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.260294 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.226537 | 0.033758 | 16/24 | 0 | 0.012514 | 0.008222 | 0.112139 | −0.014115 | −0.031651 | 0.115435 |
| No motor input | −0.041861 | 0.218433 | 19/24 | 0 | 0.371620 | −0.091938 | 0.380203 | 0.214470 | 0.068766 | 0.367477 |
| Random commands | −0.243105 | 0.017189 | 15/24 | 0 | 0.108011 | −0.125328 | 0.118220 | −0.007453 | −0.179426 | 0.189113 |

### Tracker · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 0.133913 | — | — | — | — | — | — | — | — | — |
| Two steps | 0.097626 | −0.036287 | 8/24 | 0 | −0.025504 | 0.047210 | −0.069355 | −0.124098 | 0.002546 | −0.048518 |
| No motor input | −0.413750 | −0.547663 | 1/24 | 0 | −0.501697 | −0.645278 | −0.564006 | −0.573950 | −0.522639 | −0.478407 |
| Random commands | −0.673806 | −0.807719 | 0/24 | 0 | −0.671511 | −0.850037 | −0.707052 | −0.845412 | −0.823140 | −0.949160 |

### Quadcopter · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.489582 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.479227 | 0.010355 | 14/24 | 0 | −0.003604 | −0.039464 | 0.055893 | 0.011982 | −0.002480 | 0.039802 |
| No motor input | −0.193461 | 0.296121 | 24/24 | 0 | 0.296918 | 0.241415 | 0.345043 | 0.245804 | 0.311177 | 0.336370 |
| Random commands | −0.445962 | 0.043620 | 19/24 | 0 | 0.081528 | 0.027173 | 0.066912 | −0.004273 | 0.059804 | 0.030575 |

### Rover · First five seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.441613 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.459589 | −0.017976 | 12/24 | 0 | 0.222981 | −0.022467 | −0.139178 | −0.209042 | −0.000181 | 0.040031 |
| No motor input | −0.867225 | −0.425612 | 1/24 | 0 | −0.257569 | −0.199247 | −0.418308 | −0.732249 | −0.479545 | −0.466754 |
| Random commands | −0.883820 | −0.442208 | 1/24 | 0 | −0.260398 | −0.207027 | −0.421587 | −0.676828 | −0.568802 | −0.518606 |

### Telescoping arm · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.261003 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.139997 | 0.121006 | 19/24 | 0 | 0.183335 | 0.062056 | 0.040764 | 0.102900 | 0.180533 | 0.156445 |
| No motor input | −0.707237 | −0.446234 | 2/24 | 0 | 0.024156 | −0.875442 | −0.485822 | −0.564773 | −0.111339 | −0.664187 |
| Random commands | −0.828114 | −0.567111 | 1/24 | 0 | −0.521570 | −0.773669 | −0.384049 | −0.660979 | −0.473801 | −0.588601 |

### Reaching arm · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.161533 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.167476 | −0.005943 | 9/24 | 0 | 0.033152 | 0.159670 | −0.061646 | −0.041074 | −0.054491 | −0.071269 |
| No motor input | −0.806811 | −0.645278 | 0/24 | 0 | −0.722497 | −0.393219 | −0.630966 | −0.759801 | −0.650797 | −0.714386 |
| Random commands | −0.778971 | −0.617438 | 1/24 | 0 | −0.652072 | −0.345351 | −0.662266 | −0.643216 | −0.715769 | −0.685956 |

### Planar drone · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.876201 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.867895 | 0.008307 | 13/24 | 0 | 0.000389 | −0.007441 | 0.011857 | −0.007482 | 0.035825 | 0.016691 |
| No motor input | −0.784136 | 0.092065 | 19/24 | 0 | 0.101284 | 0.052764 | 0.042959 | 0.118779 | 0.159916 | 0.076687 |
| Random commands | −0.836285 | 0.039917 | 16/24 | 0 | 0.046069 | 0.013390 | 0.001926 | 0.056192 | 0.083638 | 0.038286 |

### Cart and pole · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.410823 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.441559 | −0.030735 | 11/24 | 0 | −0.085349 | −0.120733 | 0.111061 | −0.054230 | −0.104926 | 0.069765 |
| No motor input | −0.138642 | 0.272181 | 22/24 | 0 | 0.142595 | 0.239799 | 0.337404 | 0.333260 | 0.222325 | 0.357705 |
| Random commands | −0.323574 | 0.087250 | 17/24 | 0 | 0.042544 | 0.072647 | 0.163097 | 0.093230 | −0.005686 | 0.157665 |

### Tracker · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 0.175511 | — | — | — | — | — | — | — | — | — |
| Two steps | 0.167045 | −0.008466 | 10/24 | 0 | −0.021909 | 0.058028 | −0.044762 | −0.155179 | 0.038823 | 0.074204 |
| No motor input | −0.389807 | −0.565318 | 3/24 | 0 | −0.769101 | −0.343183 | −0.607637 | −0.564591 | −0.884084 | −0.223313 |
| Random commands | −0.927109 | −1.102620 | 0/24 | 0 | −1.167701 | −1.100259 | −1.054564 | −1.134627 | −1.111642 | −1.046927 |

### Quadcopter · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | −0.585158 | — | — | — | — | — | — | — | — | — |
| Two steps | −0.592383 | −0.007225 | 10/24 | 0 | −0.022351 | −0.037362 | 0.018595 | 0.041222 | −0.042874 | −0.000578 |
| No motor input | −0.295886 | 0.289272 | 24/24 | 0 | 0.269935 | 0.267500 | 0.318139 | 0.298077 | 0.273087 | 0.308897 |
| Random commands | −0.547264 | 0.037894 | 15/24 | 0 | 0.020462 | 0.053600 | 0.041333 | 0.030919 | 0.032504 | 0.048547 |

### Rover · Last ten seconds

Mean reward. Higher is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 0.405081 | — | — | — | — | — | — | — | — | — |
| Two steps | 0.364094 | −0.040987 | 7/24 | 0 | −0.103089 | −0.039526 | 0.002251 | −0.090403 | 0.047421 | −0.062575 |
| No motor input | −0.867225 | −1.272306 | 0/24 | 0 | −1.405670 | −1.309116 | −1.209602 | −1.275875 | −1.230497 | −1.203074 |
| Random commands | −0.807953 | −1.213034 | 0/24 | 0 | −1.363557 | −1.089821 | −0.966345 | −1.125113 | −1.363251 | −1.370118 |

### Planar drone · Crashes or falls

Crashes or falls. Lower is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 13.125000 | — | — | — | — | — | — | — | — | — |
| Two steps | 13.041667 | 0.083333 | 7/24 | 12 | 0.250000 | 0.500000 | 0.000000 | 0.250000 | −0.500000 | 0.000000 |
| No motor input | 9.000000 | 4.125000 | 24/24 | 0 | 4.250000 | 4.000000 | 4.000000 | 4.500000 | 3.750000 | 4.250000 |
| Random commands | 12.416667 | 0.708333 | 12/24 | 10 | 1.250000 | 0.500000 | 0.250000 | 1.500000 | 0.500000 | 0.250000 |

### Cart and pole · Crashes or falls

Crashes or falls. Lower is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 13.625000 | — | — | — | — | — | — | — | — | — |
| Two steps | 13.625000 | 0.000000 | 8/24 | 10 | −1.000000 | −1.000000 | 1.250000 | −0.250000 | 0.500000 | 0.500000 |
| No motor input | 10.666667 | 2.958333 | 22/24 | 2 | 2.250000 | 2.250000 | 3.750000 | 3.500000 | 2.500000 | 3.500000 |
| Random commands | 12.708333 | 0.916667 | 15/24 | 7 | 0.500000 | 0.500000 | 1.750000 | 1.000000 | 0.250000 | 1.500000 |

### Quadcopter · Crashes or falls

Crashes or falls. Lower is better. The reference is **One step**.

| Method | Mean | Gain | Wins | Ties | 320 | 321 | 322 | 323 | 324 | 325 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One step | 10.916667 | — | — | — | — | — | — | — | — | — |
| Two steps | 11.083333 | −0.166667 | 2/24 | 17 | 0.000000 | −0.750000 | 0.250000 | 0.250000 | −0.750000 | 0.000000 |
| No motor input | 7.000000 | 3.916667 | 24/24 | 0 | 4.000000 | 3.750000 | 4.250000 | 4.000000 | 3.500000 | 4.000000 |
| Random commands | 10.000000 | 0.916667 | 19/24 | 5 | 1.000000 | 1.250000 | 1.250000 | 1.000000 | 0.500000 | 0.500000 |

## Can the model recover from reversed motors?

Training on unexpected reversals helped in the first two seconds in four of six fits. That missed the five-fit threshold. Over the next eight seconds the average advantage disappeared.

Half the training episodes had a silent change of motor signs. Each trained model drove an arm, a tracker and a rover with fixed weights. Paired copies kept the original wiring or started with reversed signs. The primary comparison averages the three bodies per trial. See the [design](motor-switch.md) and [raw trials](./data/motor-switch.json).

### Three bodies · First 2 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.152486 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.101778 | 0.050708 | 12/24 | 0 | −0.272862 | 0.058701 | 0.370699 | 0.003781 | 0.254614 | −0.110683 |

### Three bodies · Next 8 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.173364 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.135988 | −0.037376 | 11/24 | 0 | −0.117667 | −0.074995 | 0.019623 | −0.032748 | 0.040927 | −0.059397 |

### Three bodies · Reversed halfway · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.052822 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.056494 | 0.003672 | 14/24 | 0 | −0.120824 | −0.002730 | 0.082010 | 0.022459 | 0.051799 | −0.010680 |

### Three bodies · Unchanged · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.071722 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.089750 | 0.018028 | 14/24 | 0 | −0.089694 | 0.027432 | 0.049377 | 0.047443 | 0.021972 | 0.051640 |

### Three bodies · Reversed from start · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.103418 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.084448 | −0.018970 | 9/24 | 0 | −0.021840 | 0.009201 | 0.001319 | −0.022275 | −0.063441 | −0.016785 |

### Three bodies · Effect of reversal halfway

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.018900 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.033256 | −0.014356 | 12/24 | 0 | −0.031130 | −0.030162 | 0.032633 | −0.024984 | 0.029827 | −0.062320 |

### Three bodies · Effect of reversing at start

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.031697 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.005302 | −0.036999 | 8/24 | 0 | 0.067854 | −0.018232 | −0.048058 | −0.069718 | −0.085413 | −0.068424 |

### Three bodies · Reached recovery threshold

Recovery fraction. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.986111 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.986111 | 0.000000 | 1/24 | 22 | 0.000000 | −0.083333 | 0.000000 | 0.083333 | 0.000000 | 0.000000 |

### Reaching arm · First 2 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.316892 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.358444 | −0.041553 | 12/24 | 0 | −0.029637 | −0.115152 | 0.245626 | −0.159932 | 0.125502 | −0.315722 |

### Reaching arm · Next 8 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.117487 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.119435 | −0.001948 | 10/24 | 0 | 0.098746 | −0.059171 | 0.027720 | −0.046576 | −0.039301 | 0.006892 |

### Reaching arm · Reversed halfway · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.107713 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.104219 | 0.003493 | 12/24 | 0 | 0.059359 | −0.037233 | 0.066171 | −0.030495 | 0.004606 | −0.041448 |

### Reaching arm · Unchanged · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.098384 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.089832 | 0.008552 | 15/24 | 0 | 0.034775 | −0.041091 | −0.012767 | 0.027213 | −0.040729 | 0.083913 |

### Reaching arm · Reversed from start · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.073957 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.098160 | −0.024202 | 10/24 | 0 | −0.030352 | 0.049813 | 0.015531 | −0.047876 | −0.086849 | −0.045480 |

### Reaching arm · Effect of reversal halfway

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.009329 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.014388 | −0.005059 | 13/24 | 0 | 0.024584 | 0.003859 | 0.078937 | −0.057709 | 0.045335 | −0.125361 |

### Reaching arm · Effect of reversing at start

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.024427 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.008328 | −0.032755 | 8/24 | 0 | −0.065126 | 0.090904 | 0.028297 | −0.075089 | −0.046120 | −0.129393 |

### Reaching arm · Reached recovery threshold

Recovery fraction. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.958333 | — | — | — | — | — | — | — | — | — |
| Switch training | 1.000000 | 0.041667 | 1/24 | 23 | 0.000000 | 0.000000 | 0.000000 | 0.250000 | 0.000000 | 0.000000 |

### Tracker · First 2 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.328973 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.216794 | 0.112180 | 16/24 | 0 | −0.443327 | 0.143914 | 0.507990 | 0.099348 | 0.286452 | 0.078701 |

### Tracker · Next 8 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.214600 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.183285 | −0.031315 | 13/24 | 0 | 0.015769 | −0.173699 | 0.004335 | −0.077628 | 0.165722 | −0.122388 |

### Tracker · Reversed halfway · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.149707 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.145368 | −0.004339 | 11/24 | 0 | −0.064335 | −0.067078 | 0.049255 | −0.040400 | 0.112459 | −0.015938 |

### Tracker · Unchanged · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.187787 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.197941 | 0.010155 | 11/24 | 0 | −0.054211 | 0.021584 | 0.010452 | −0.005788 | 0.093419 | −0.004527 |

### Tracker · Reversed from start · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.198106 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.169116 | −0.028991 | 10/24 | 0 | 0.003696 | −0.008460 | −0.044286 | −0.016255 | −0.127540 | 0.018902 |

### Tracker · Effect of reversal halfway

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.038080 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.052574 | −0.014494 | 13/24 | 0 | −0.010123 | −0.088663 | 0.038803 | −0.034612 | 0.019041 | −0.011411 |

### Tracker · Effect of reversing at start

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.010320 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.028826 | −0.039145 | 11/24 | 0 | 0.057907 | −0.030044 | −0.054738 | −0.010467 | −0.220959 | 0.023430 |

### Tracker · Reached recovery threshold

Recovery fraction. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 1.000000 | — | — | — | — | — | — | — | — | — |
| Switch training | 1.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### Rover · First 2 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.188407 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.269904 | 0.081497 | 16/24 | 0 | −0.345622 | 0.147342 | 0.358480 | 0.071925 | 0.351887 | −0.095029 |

### Rover · Next 8 s after reversal

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.422980 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.344114 | −0.078866 | 10/24 | 0 | −0.467518 | 0.007884 | 0.026812 | 0.025960 | −0.003639 | −0.062695 |

### Rover · Reversed halfway · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.116471 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.128334 | 0.011863 | 15/24 | 0 | −0.357496 | 0.096122 | 0.130606 | 0.138271 | 0.038332 | 0.025345 |

### Rover · Unchanged · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.125763 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.161141 | 0.035378 | 14/24 | 0 | −0.249646 | 0.101804 | 0.150446 | 0.120904 | 0.013227 | 0.075533 |

### Rover · Reversed from start · full visit

Mean reward. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.186106 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.182388 | −0.003718 | 14/24 | 0 | −0.038863 | −0.013750 | 0.032712 | −0.002694 | 0.024066 | −0.023777 |

### Rover · Effect of reversal halfway

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | −0.009291 | — | — | — | — | — | — | — | — | — |
| Switch training | −0.032806 | −0.023515 | 11/24 | 0 | −0.107850 | −0.005683 | −0.019840 | 0.017367 | 0.025105 | −0.050188 |

### Rover · Effect of reversing at start

Reward change vs. unchanged. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 0.060343 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.021248 | −0.039096 | 10/24 | 0 | 0.210783 | −0.115554 | −0.117734 | −0.123598 | 0.010839 | −0.099310 |

### Rover · Reached recovery threshold

Recovery fraction. Higher is better. The reference is **Steady wiring**.

| Method | Mean | Gain | Wins | Ties | 300 | 301 | 302 | 303 | 304 | 305 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady wiring | 1.000000 | — | — | — | — | — | — | — | — | — |
| Switch training | 0.958333 | −0.041667 | 0/24 | 23 | 0.000000 | −0.250000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

## Did the model overlook a better command?

The model ranked proposals better than a random nonzero choice on the arm and tracker in every fit. On the cart it did worse in every fit. Neither drone showed a consistent direction.

At twelve planned decisions per visit we forked the simulator and held each command twice. The learner never saw these outcomes. The best realized choice is an upper bound for these proposals over 200 ms. True readings show what the same reward estimate would choose with perfect sensor forecasts. See the [design](candidates.md) and [raw trials](./data/candidates.json).

### Reaching arm · All starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.193675 | 0.031144 | 19/24 | 0 | 0.006977 | 0.021991 | 0.068524 | 0.028596 | 0.018593 | 0.042184 |
| Random nonzero | −0.224819 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.201918 | 0.022901 | 23/24 | 0 | 0.029868 | 0.018816 | 0.024416 | 0.018626 | 0.018410 | 0.027269 |
| Best in hindsight | −0.053343 | 0.171476 | 24/24 | 0 | 0.177627 | 0.084532 | 0.171857 | 0.198436 | 0.176543 | 0.219864 |
| With true readings | −0.161087 | 0.063733 | 22/24 | 0 | 0.027929 | 0.039236 | 0.088889 | 0.066318 | 0.060979 | 0.099044 |

### Reaching arm · All starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.193675 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.224819 | −0.031144 | 5/24 | 0 | −0.006977 | −0.021991 | −0.068524 | −0.028596 | −0.018593 | −0.042184 |
| Zero command | −0.201918 | −0.008243 | 11/24 | 0 | 0.022891 | −0.003176 | −0.044108 | −0.009970 | −0.000183 | −0.014915 |
| Best in hindsight | −0.053343 | 0.140332 | 24/24 | 0 | 0.170649 | 0.062541 | 0.103333 | 0.169840 | 0.157950 | 0.177680 |
| With true readings | −0.161087 | 0.032588 | 21/24 | 0 | 0.020952 | 0.017244 | 0.020365 | 0.037722 | 0.042386 | 0.056860 |

### Reaching arm · All starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.193675 | 0.008243 | 13/24 | 0 | −0.022891 | 0.003176 | 0.044108 | 0.009970 | 0.000183 | 0.014915 |
| Random nonzero | −0.224819 | −0.022901 | 1/24 | 0 | −0.029868 | −0.018816 | −0.024416 | −0.018626 | −0.018410 | −0.027269 |
| Zero command | −0.201918 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.053343 | 0.148575 | 24/24 | 0 | 0.147759 | 0.065716 | 0.147441 | 0.179809 | 0.158132 | 0.192595 |
| With true readings | −0.161087 | 0.040832 | 22/24 | 0 | −0.001939 | 0.020420 | 0.064473 | 0.047692 | 0.042569 | 0.071775 |

### Planar drone · All starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.906843 | −0.001690 | 10/24 | 0 | −0.002872 | −0.004190 | −0.004401 | 0.000529 | 0.000563 | 0.000230 |
| Random nonzero | −0.905153 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.905048 | 0.000105 | 17/24 | 0 | 0.000636 | 0.000568 | 0.000335 | −0.003816 | 0.000386 | 0.002520 |
| Best in hindsight | −0.888804 | 0.016348 | 24/24 | 0 | 0.016649 | 0.021080 | 0.010658 | 0.036146 | 0.003420 | 0.010136 |
| With true readings | −0.907203 | −0.002051 | 9/24 | 0 | 0.001229 | −0.000806 | −0.000300 | −0.006426 | −0.000916 | −0.005087 |

### Planar drone · All starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.906843 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.905153 | 0.001690 | 14/24 | 0 | 0.002872 | 0.004190 | 0.004401 | −0.000529 | −0.000563 | −0.000230 |
| Zero command | −0.905048 | 0.001795 | 15/24 | 0 | 0.003509 | 0.004758 | 0.004736 | −0.004345 | −0.000177 | 0.002290 |
| Best in hindsight | −0.888804 | 0.018039 | 24/24 | 0 | 0.019522 | 0.025270 | 0.015059 | 0.035617 | 0.002857 | 0.009906 |
| With true readings | −0.907203 | −0.000361 | 12/24 | 0 | 0.004102 | 0.003384 | 0.004101 | −0.006954 | −0.001479 | −0.005317 |

### Planar drone · All starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.906843 | −0.001795 | 9/24 | 0 | −0.003509 | −0.004758 | −0.004736 | 0.004345 | 0.000177 | −0.002290 |
| Random nonzero | −0.905153 | −0.000105 | 7/24 | 0 | −0.000636 | −0.000568 | −0.000335 | 0.003816 | −0.000386 | −0.002520 |
| Zero command | −0.905048 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.888804 | 0.016244 | 24/24 | 0 | 0.016013 | 0.020513 | 0.010323 | 0.039962 | 0.003034 | 0.007616 |
| With true readings | −0.907203 | −0.002156 | 9/24 | 0 | 0.000593 | −0.001373 | −0.000635 | −0.002609 | −0.001302 | −0.007607 |

### Cart and pole · All starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.523386 | −0.024262 | 2/24 | 0 | −0.043110 | −0.009061 | −0.013493 | −0.025181 | −0.032585 | −0.022141 |
| Random nonzero | −0.499124 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.498014 | 0.001111 | 13/24 | 0 | 0.009333 | −0.002446 | 0.000768 | 0.000168 | 0.000691 | −0.001851 |
| Best in hindsight | −0.454078 | 0.045046 | 24/24 | 0 | 0.049913 | 0.040556 | 0.043185 | 0.054783 | 0.060688 | 0.021151 |
| With true readings | −0.498741 | 0.000383 | 11/24 | 0 | 0.002534 | −0.026034 | 0.035174 | −0.023527 | 0.018873 | −0.004721 |

### Cart and pole · All starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.523386 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.499124 | 0.024262 | 22/24 | 0 | 0.043110 | 0.009061 | 0.013493 | 0.025181 | 0.032585 | 0.022141 |
| Zero command | −0.498014 | 0.025372 | 22/24 | 0 | 0.052443 | 0.006615 | 0.014261 | 0.025350 | 0.033277 | 0.020290 |
| Best in hindsight | −0.454078 | 0.069308 | 24/24 | 0 | 0.093022 | 0.049618 | 0.056678 | 0.079964 | 0.093273 | 0.043292 |
| With true readings | −0.498741 | 0.024645 | 20/24 | 0 | 0.045644 | −0.016973 | 0.048666 | 0.001655 | 0.051458 | 0.017420 |

### Cart and pole · All starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.523386 | −0.025372 | 2/24 | 0 | −0.052443 | −0.006615 | −0.014261 | −0.025350 | −0.033277 | −0.020290 |
| Random nonzero | −0.499124 | −0.001111 | 11/24 | 0 | −0.009333 | 0.002446 | −0.000768 | −0.000168 | −0.000691 | 0.001851 |
| Zero command | −0.498014 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.454078 | 0.043935 | 24/24 | 0 | 0.040579 | 0.043003 | 0.042417 | 0.054615 | 0.059996 | 0.023002 |
| With true readings | −0.498741 | −0.000727 | 7/24 | 0 | −0.006799 | −0.023588 | 0.034406 | −0.023695 | 0.018181 | −0.002870 |

### Tracker · All starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.167377 | 0.067659 | 24/24 | 0 | 0.078712 | 0.062607 | 0.055673 | 0.100145 | 0.057817 | 0.050999 |
| Random nonzero | 0.099718 | — | — | — | — | — | — | — | — | — |
| Zero command | 0.111075 | 0.011357 | 24/24 | 0 | 0.009659 | 0.013090 | 0.012218 | 0.006793 | 0.014884 | 0.011498 |
| Best in hindsight | 0.239042 | 0.139324 | 24/24 | 0 | 0.137274 | 0.138636 | 0.135079 | 0.150099 | 0.135329 | 0.139528 |
| With true readings | 0.177673 | 0.077955 | 24/24 | 0 | 0.080177 | 0.065654 | 0.071484 | 0.113098 | 0.074285 | 0.063034 |

### Tracker · All starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.167377 | — | — | — | — | — | — | — | — | — |
| Random nonzero | 0.099718 | −0.067659 | 0/24 | 0 | −0.078712 | −0.062607 | −0.055673 | −0.100145 | −0.057817 | −0.050999 |
| Zero command | 0.111075 | −0.056302 | 0/24 | 0 | −0.069053 | −0.049517 | −0.043455 | −0.093352 | −0.042933 | −0.039501 |
| Best in hindsight | 0.239042 | 0.071665 | 24/24 | 0 | 0.058562 | 0.076029 | 0.079406 | 0.049953 | 0.077512 | 0.088529 |
| With true readings | 0.177673 | 0.010296 | 18/24 | 0 | 0.001465 | 0.003047 | 0.015811 | 0.012952 | 0.016468 | 0.012035 |

### Tracker · All starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.167377 | 0.056302 | 24/24 | 0 | 0.069053 | 0.049517 | 0.043455 | 0.093352 | 0.042933 | 0.039501 |
| Random nonzero | 0.099718 | −0.011357 | 0/24 | 0 | −0.009659 | −0.013090 | −0.012218 | −0.006793 | −0.014884 | −0.011498 |
| Zero command | 0.111075 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | 0.239042 | 0.127967 | 24/24 | 0 | 0.127615 | 0.125546 | 0.122861 | 0.143305 | 0.120445 | 0.128030 |
| With true readings | 0.177673 | 0.066598 | 24/24 | 0 | 0.070518 | 0.052564 | 0.059266 | 0.106304 | 0.059400 | 0.051536 |

### Quadcopter · All starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.498487 | 0.000437 | 13/24 | 0 | 0.001623 | 0.000450 | −0.001841 | 0.003368 | 0.000276 | −0.001255 |
| Random nonzero | −0.498923 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.498508 | 0.000415 | 16/24 | 0 | −0.000535 | 0.000514 | 0.000225 | 0.001074 | 0.000326 | 0.000888 |
| Best in hindsight | −0.495342 | 0.003581 | 24/24 | 0 | 0.001855 | 0.005275 | 0.002577 | 0.005511 | 0.001091 | 0.005178 |
| With true readings | −0.498882 | 0.000042 | 10/24 | 0 | −0.000539 | 0.000522 | −0.001846 | 0.001056 | 0.000215 | 0.000840 |

### Quadcopter · All starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.498487 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.498923 | −0.000437 | 11/24 | 0 | −0.001623 | −0.000450 | 0.001841 | −0.003368 | −0.000276 | 0.001255 |
| Zero command | −0.498508 | −0.000021 | 14/24 | 0 | −0.002157 | 0.000064 | 0.002066 | −0.002294 | 0.000050 | 0.002143 |
| Best in hindsight | −0.495342 | 0.003144 | 24/24 | 0 | 0.000233 | 0.004825 | 0.004418 | 0.002143 | 0.000815 | 0.006433 |
| With true readings | −0.498882 | −0.000395 | 9/24 | 0 | −0.002162 | 0.000072 | −0.000005 | −0.002311 | −0.000061 | 0.002095 |

### Quadcopter · All starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.498487 | 0.000021 | 10/24 | 0 | 0.002157 | −0.000064 | −0.002066 | 0.002294 | −0.000050 | −0.002143 |
| Random nonzero | −0.498923 | −0.000415 | 8/24 | 0 | 0.000535 | −0.000514 | −0.000225 | −0.001074 | −0.000326 | −0.000888 |
| Zero command | −0.498508 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.495342 | 0.003166 | 24/24 | 0 | 0.002390 | 0.004760 | 0.002352 | 0.004437 | 0.000765 | 0.004290 |
| With true readings | −0.498882 | −0.000374 | 8/24 | 0 | −0.000004 | 0.000008 | −0.002071 | −0.000017 | −0.000111 | −0.000048 |

### Reaching arm · Active starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.193675 | 0.031144 | 19/24 | 0 | 0.006977 | 0.021991 | 0.068524 | 0.028596 | 0.018593 | 0.042184 |
| Random nonzero | −0.224819 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.201918 | 0.022901 | 23/24 | 0 | 0.029868 | 0.018816 | 0.024416 | 0.018626 | 0.018410 | 0.027269 |
| Best in hindsight | −0.053343 | 0.171476 | 24/24 | 0 | 0.177627 | 0.084532 | 0.171857 | 0.198436 | 0.176543 | 0.219864 |
| With true readings | −0.161087 | 0.063733 | 22/24 | 0 | 0.027929 | 0.039236 | 0.088889 | 0.066318 | 0.060979 | 0.099044 |

### Reaching arm · Active starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.193675 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.224819 | −0.031144 | 5/24 | 0 | −0.006977 | −0.021991 | −0.068524 | −0.028596 | −0.018593 | −0.042184 |
| Zero command | −0.201918 | −0.008243 | 11/24 | 0 | 0.022891 | −0.003176 | −0.044108 | −0.009970 | −0.000183 | −0.014915 |
| Best in hindsight | −0.053343 | 0.140332 | 24/24 | 0 | 0.170649 | 0.062541 | 0.103333 | 0.169840 | 0.157950 | 0.177680 |
| With true readings | −0.161087 | 0.032588 | 21/24 | 0 | 0.020952 | 0.017244 | 0.020365 | 0.037722 | 0.042386 | 0.056860 |

### Reaching arm · Active starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.193675 | 0.008243 | 13/24 | 0 | −0.022891 | 0.003176 | 0.044108 | 0.009970 | 0.000183 | 0.014915 |
| Random nonzero | −0.224819 | −0.022901 | 1/24 | 0 | −0.029868 | −0.018816 | −0.024416 | −0.018626 | −0.018410 | −0.027269 |
| Zero command | −0.201918 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.053343 | 0.148575 | 24/24 | 0 | 0.147759 | 0.065716 | 0.147441 | 0.179809 | 0.158132 | 0.192595 |
| With true readings | −0.161087 | 0.040832 | 22/24 | 0 | −0.001939 | 0.020420 | 0.064473 | 0.047692 | 0.042569 | 0.071775 |

### Planar drone · Active starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.765875 | −0.009668 | 10/24 | 0 | −0.004899 | −0.006050 | −0.018408 | −0.021405 | −0.004559 | −0.002686 |
| Random nonzero | −0.756207 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.754999 | 0.001208 | 17/24 | 0 | 0.001993 | 0.000894 | 0.002119 | −0.009043 | 0.000999 | 0.010288 |
| Best in hindsight | −0.710633 | 0.045574 | 24/24 | 0 | 0.039567 | 0.035942 | 0.035453 | 0.110026 | 0.017295 | 0.035162 |
| With true readings | −0.762964 | −0.006757 | 9/24 | 0 | 0.003428 | −0.002478 | −0.004790 | −0.021357 | 0.005836 | −0.021182 |

### Planar drone · Active starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.765875 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.756207 | 0.009668 | 14/24 | 0 | 0.004899 | 0.006050 | 0.018408 | 0.021405 | 0.004559 | 0.002686 |
| Zero command | −0.754999 | 0.010876 | 15/24 | 0 | 0.006892 | 0.006943 | 0.020528 | 0.012362 | 0.005558 | 0.012974 |
| Best in hindsight | −0.710633 | 0.055242 | 24/24 | 0 | 0.044466 | 0.041991 | 0.053861 | 0.131431 | 0.021854 | 0.037848 |
| With true readings | −0.762964 | 0.002911 | 12/24 | 0 | 0.008327 | 0.003571 | 0.013618 | 0.000048 | 0.010395 | −0.018495 |

### Planar drone · Active starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.765875 | −0.010876 | 9/24 | 0 | −0.006892 | −0.006943 | −0.020528 | −0.012362 | −0.005558 | −0.012974 |
| Random nonzero | −0.756207 | −0.001208 | 7/24 | 0 | −0.001993 | −0.000894 | −0.002119 | 0.009043 | −0.000999 | −0.010288 |
| Zero command | −0.754999 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.710633 | 0.044366 | 24/24 | 0 | 0.037575 | 0.035048 | 0.033334 | 0.119069 | 0.016296 | 0.024874 |
| With true readings | −0.762964 | −0.007965 | 9/24 | 0 | 0.001436 | −0.003372 | −0.006910 | −0.012314 | 0.004837 | −0.031469 |

### Cart and pole · Active starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.285340 | −0.080966 | 2/24 | 0 | −0.106409 | −0.063971 | −0.051753 | −0.077905 | −0.113858 | −0.071902 |
| Random nonzero | 0.366307 | — | — | — | — | — | — | — | — | — |
| Zero command | 0.370773 | 0.004467 | 13/24 | 0 | 0.026542 | −0.000007 | −0.001708 | 0.009496 | −0.001283 | −0.006241 |
| Best in hindsight | 0.516337 | 0.150030 | 24/24 | 0 | 0.139377 | 0.148461 | 0.158786 | 0.174510 | 0.209055 | 0.069993 |
| With true readings | 0.375214 | 0.008907 | 11/24 | 0 | 0.036679 | −0.102760 | 0.138463 | −0.077615 | 0.075355 | −0.016678 |

### Cart and pole · Active starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.285340 | — | — | — | — | — | — | — | — | — |
| Random nonzero | 0.366307 | 0.080966 | 22/24 | 0 | 0.106409 | 0.063971 | 0.051753 | 0.077905 | 0.113858 | 0.071902 |
| Zero command | 0.370773 | 0.085433 | 22/24 | 0 | 0.132951 | 0.063964 | 0.050045 | 0.087402 | 0.112575 | 0.065661 |
| Best in hindsight | 0.516337 | 0.230997 | 24/24 | 0 | 0.245786 | 0.212432 | 0.210539 | 0.252415 | 0.322913 | 0.141895 |
| With true readings | 0.375214 | 0.089874 | 20/24 | 1 | 0.143088 | −0.038789 | 0.190216 | 0.000290 | 0.189214 | 0.055224 |

### Cart and pole · Active starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.285340 | −0.085433 | 2/24 | 0 | −0.132951 | −0.063964 | −0.050045 | −0.087402 | −0.112575 | −0.065661 |
| Random nonzero | 0.366307 | −0.004467 | 11/24 | 0 | −0.026542 | 0.000007 | 0.001708 | −0.009496 | 0.001283 | 0.006241 |
| Zero command | 0.370773 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | 0.516337 | 0.145564 | 24/24 | 0 | 0.112835 | 0.148468 | 0.160494 | 0.165013 | 0.210339 | 0.076234 |
| With true readings | 0.375214 | 0.004441 | 7/24 | 0 | 0.010137 | −0.102753 | 0.140171 | −0.087111 | 0.076639 | −0.010436 |

### Tracker · Active starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.167377 | 0.067659 | 24/24 | 0 | 0.078712 | 0.062607 | 0.055673 | 0.100145 | 0.057817 | 0.050999 |
| Random nonzero | 0.099718 | — | — | — | — | — | — | — | — | — |
| Zero command | 0.111075 | 0.011357 | 24/24 | 0 | 0.009659 | 0.013090 | 0.012218 | 0.006793 | 0.014884 | 0.011498 |
| Best in hindsight | 0.239042 | 0.139324 | 24/24 | 0 | 0.137274 | 0.138636 | 0.135079 | 0.150099 | 0.135329 | 0.139528 |
| With true readings | 0.177673 | 0.077955 | 24/24 | 0 | 0.080177 | 0.065654 | 0.071484 | 0.113098 | 0.074285 | 0.063034 |

### Tracker · Active starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.167377 | — | — | — | — | — | — | — | — | — |
| Random nonzero | 0.099718 | −0.067659 | 0/24 | 0 | −0.078712 | −0.062607 | −0.055673 | −0.100145 | −0.057817 | −0.050999 |
| Zero command | 0.111075 | −0.056302 | 0/24 | 0 | −0.069053 | −0.049517 | −0.043455 | −0.093352 | −0.042933 | −0.039501 |
| Best in hindsight | 0.239042 | 0.071665 | 24/24 | 0 | 0.058562 | 0.076029 | 0.079406 | 0.049953 | 0.077512 | 0.088529 |
| With true readings | 0.177673 | 0.010296 | 18/24 | 0 | 0.001465 | 0.003047 | 0.015811 | 0.012952 | 0.016468 | 0.012035 |

### Tracker · Active starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | 0.167377 | 0.056302 | 24/24 | 0 | 0.069053 | 0.049517 | 0.043455 | 0.093352 | 0.042933 | 0.039501 |
| Random nonzero | 0.099718 | −0.011357 | 0/24 | 0 | −0.009659 | −0.013090 | −0.012218 | −0.006793 | −0.014884 | −0.011498 |
| Zero command | 0.111075 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | 0.239042 | 0.127967 | 24/24 | 0 | 0.127615 | 0.125546 | 0.122861 | 0.143305 | 0.120445 | 0.128030 |
| With true readings | 0.177673 | 0.066598 | 24/24 | 0 | 0.070518 | 0.052564 | 0.059266 | 0.106304 | 0.059400 | 0.051536 |

### Quadcopter · Active starts vs. random nonzero

Mean reward over 200 ms. Higher is better. The reference is **Random nonzero**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.139322 | 0.001103 | 13/24 | 0 | 0.006025 | 0.000641 | −0.004552 | 0.005784 | 0.000854 | −0.002136 |
| Random nonzero | −0.140425 | — | — | — | — | — | — | — | — | — |
| Zero command | −0.140497 | −0.000072 | 16/24 | 0 | −0.002614 | 0.000770 | −0.001425 | 0.000338 | 0.000979 | 0.001520 |
| Best in hindsight | −0.133088 | 0.007337 | 24/24 | 0 | 0.006395 | 0.008220 | 0.007476 | 0.008249 | 0.002725 | 0.010956 |
| With true readings | −0.141075 | −0.000650 | 10/24 | 0 | −0.002656 | 0.000912 | −0.004572 | 0.000305 | 0.000643 | 0.001466 |

### Quadcopter · Active starts vs. model choice

Mean reward over 200 ms. Higher is better. The reference is **Model choice**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.139322 | — | — | — | — | — | — | — | — | — |
| Random nonzero | −0.140425 | −0.001103 | 11/24 | 0 | −0.006025 | −0.000641 | 0.004552 | −0.005784 | −0.000854 | 0.002136 |
| Zero command | −0.140497 | −0.001175 | 14/24 | 0 | −0.008639 | 0.000129 | 0.003127 | −0.005446 | 0.000124 | 0.003656 |
| Best in hindsight | −0.133088 | 0.006234 | 24/24 | 0 | 0.000370 | 0.007579 | 0.012028 | 0.002466 | 0.001871 | 0.013091 |
| With true readings | −0.141075 | −0.001753 | 8/24 | 0 | −0.008682 | 0.000271 | −0.000020 | −0.005478 | −0.000211 | 0.003601 |

### Quadcopter · Active starts vs. zero command

Mean reward over 200 ms. Higher is better. The reference is **Zero command**.

| Method | Mean | Gain | Wins | Ties | 310 | 311 | 312 | 313 | 314 | 315 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model choice | −0.139322 | 0.001175 | 10/24 | 0 | 0.008639 | −0.000129 | −0.003127 | 0.005446 | −0.000124 | −0.003656 |
| Random nonzero | −0.140425 | 0.000072 | 8/24 | 0 | 0.002614 | −0.000770 | 0.001425 | −0.000338 | −0.000979 | −0.001520 |
| Zero command | −0.140497 | — | — | — | — | — | — | — | — | — |
| Best in hindsight | −0.133088 | 0.007409 | 24/24 | 0 | 0.009009 | 0.007450 | 0.008901 | 0.007912 | 0.001746 | 0.009435 |
| With true readings | −0.141075 | −0.000578 | 8/24 | 0 | −0.000042 | 0.000142 | −0.003147 | −0.000032 | −0.000335 | −0.000055 |

## Can feedback teach a new goal?

Centered motion learned to stay closer to a new ring using only feedback. It improved the last ten seconds in 22 of 24 pairs against center feedback and beat both simple controls in every pair.

Two copies began on identical bodies. One received feedback for approaching the center and the other for staying a fixed distance away. Both trajectories were scored on both goals. The networks never saw this new reward function during pretraining. Each pair averages four familiar simulator families. See the [design](ring.md) and [raw trials](./data/ring.json).

Counts across individual paired body visits. First change is the average decision number among visits that diverged. The comparison tables below first average the four families per seed.

| Model | Visits | Any change | Plans | Changed plans | First change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Centered motion | 96 | 96 | 15656 | 14187 | 11.604167 |
| Motion | 96 | 96 | 15656 | 14358 | 10.322917 |
| Mixed · slow | 96 | 96 | 15656 | 12389 | 32.645833 |
| Measured · slow | 96 | 96 | 15656 | 12803 | 27.677083 |
| Mixed · frozen | 96 | 0 | 15656 | 0 | — |
| Measured · frozen | 96 | 0 | 15656 | 0 | — |

### Centered motion · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.306320 | 0.407984 | 22/24 | 0 | 0.117765 | 0.415152 | 0.541078 | 0.619964 | 0.307706 | 0.446243 |
| Center feedback | −0.101664 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.521646 | −0.419982 | 2/24 | 0 | −0.695941 | −0.259417 | −0.319357 | −0.364736 | −0.611971 | −0.268468 |
| Random commands | −0.438352 | −0.336688 | 5/24 | 0 | −0.560383 | −0.238655 | −0.058940 | −0.396307 | −0.403422 | −0.362419 |

### Centered motion · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.306320 | 0.827966 | 24/24 | 0 | 0.813705 | 0.674568 | 0.860434 | 0.984700 | 0.919678 | 0.714711 |
| Center feedback | −0.101664 | 0.419982 | 22/24 | 0 | 0.695941 | 0.259417 | 0.319357 | 0.364736 | 0.611971 | 0.268468 |
| No motor input | −0.521646 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.438352 | 0.083294 | 18/24 | 0 | 0.135558 | 0.020762 | 0.260417 | −0.031572 | 0.208549 | −0.093951 |

### Centered motion · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.306320 | 0.744672 | 24/24 | 0 | 0.678148 | 0.653807 | 0.600017 | 1.016271 | 0.711128 | 0.808662 |
| Center feedback | −0.101664 | 0.336688 | 19/24 | 0 | 0.560383 | 0.238655 | 0.058940 | 0.396307 | 0.403422 | 0.362419 |
| No motor input | −0.521646 | −0.083294 | 6/24 | 0 | −0.135558 | −0.020762 | −0.260417 | 0.031572 | −0.208549 | 0.093951 |
| Random commands | −0.438352 | — | — | — | — | — | — | — | — | — |

### Centered motion · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.284045 | 0.363082 | 22/24 | 0 | 0.113733 | 0.299608 | 0.518432 | 0.547838 | 0.285874 | 0.413005 |
| Center feedback | −0.079037 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.361022 | −0.281985 | 4/24 | 0 | −0.558896 | −0.141333 | −0.156695 | −0.200736 | −0.508183 | −0.126068 |
| Random commands | −0.364807 | −0.285770 | 4/24 | 0 | −0.540579 | −0.263061 | 0.013289 | −0.306455 | −0.384427 | −0.233386 |

### Centered motion · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.072936 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.606799 | 0.679735 | 24/24 | 0 | 0.592243 | 0.661467 | 0.704735 | 0.752646 | 0.626038 | 0.741278 |
| No motor input | −0.592341 | −0.519405 | 0/24 | 0 | −0.454985 | −0.445084 | −0.554758 | −0.626438 | −0.518493 | −0.516671 |
| Random commands | −0.527208 | −0.454272 | 0/24 | 0 | −0.446755 | −0.437445 | −0.277845 | −0.627426 | −0.443842 | −0.492321 |

### Centered motion · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.082954 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.531881 | 0.614835 | 24/24 | 0 | 0.527740 | 0.579480 | 0.658867 | 0.688398 | 0.578488 | 0.656036 |
| No motor input | −0.490056 | −0.407102 | 2/24 | 0 | −0.357538 | −0.295317 | −0.475229 | −0.522246 | −0.426856 | −0.365426 |
| Random commands | −0.481912 | −0.398958 | 0/24 | 0 | −0.418232 | −0.351471 | −0.274290 | −0.544584 | −0.405263 | −0.399908 |

### Motion · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.169625 | 0.098740 | 15/24 | 0 | −0.045673 | −0.083962 | 0.364242 | 0.225228 | −0.038681 | 0.171288 |
| Center feedback | 0.070885 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.521646 | −0.592531 | 0/24 | 0 | −0.721980 | −0.617425 | −0.453227 | −0.539859 | −0.693360 | −0.529334 |
| Random commands | −0.438352 | −0.509237 | 1/24 | 0 | −0.586423 | −0.596664 | −0.192809 | −0.571431 | −0.484811 | −0.623285 |

### Motion · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.169625 | 0.691271 | 23/24 | 0 | 0.676307 | 0.533463 | 0.817468 | 0.765087 | 0.654679 | 0.700622 |
| Center feedback | 0.070885 | 0.592531 | 24/24 | 0 | 0.721980 | 0.617425 | 0.453227 | 0.539859 | 0.693360 | 0.529334 |
| No motor input | −0.521646 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.438352 | 0.083294 | 18/24 | 0 | 0.135558 | 0.020762 | 0.260417 | −0.031572 | 0.208549 | −0.093951 |

### Motion · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.169625 | 0.607977 | 23/24 | 0 | 0.540750 | 0.512702 | 0.557051 | 0.796659 | 0.446130 | 0.794573 |
| Center feedback | 0.070885 | 0.509237 | 23/24 | 0 | 0.586423 | 0.596664 | 0.192809 | 0.571431 | 0.484811 | 0.623285 |
| No motor input | −0.521646 | −0.083294 | 6/24 | 0 | −0.135558 | −0.020762 | −0.260417 | 0.031572 | −0.208549 | 0.093951 |
| Random commands | −0.438352 | — | — | — | — | — | — | — | — | — |

### Motion · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.174055 | 0.117680 | 16/24 | 0 | −0.020511 | −0.012891 | 0.314006 | 0.220045 | 0.036365 | 0.169068 |
| Center feedback | 0.056375 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.361022 | −0.417397 | 2/24 | 0 | −0.569568 | −0.360268 | −0.316840 | −0.366729 | −0.539762 | −0.351216 |
| Random commands | −0.364807 | −0.421182 | 1/24 | 0 | −0.551252 | −0.481996 | −0.146855 | −0.472449 | −0.416006 | −0.458534 |

### Motion · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.150870 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.397540 | 0.548410 | 24/24 | 0 | 0.504025 | 0.499721 | 0.548984 | 0.736160 | 0.491246 | 0.510323 |
| No motor input | −0.592341 | −0.441471 | 0/24 | 0 | −0.333028 | −0.369717 | −0.586482 | −0.484671 | −0.349528 | −0.525401 |
| Random commands | −0.527208 | −0.376338 | 1/24 | 0 | −0.324798 | −0.362079 | −0.309568 | −0.485658 | −0.274876 | −0.501051 |

### Motion · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.147641 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.340640 | 0.488281 | 24/24 | 0 | 0.378962 | 0.477933 | 0.557418 | 0.579352 | 0.472053 | 0.463966 |
| No motor input | −0.490056 | −0.342416 | 2/24 | 0 | −0.271279 | −0.251753 | −0.483624 | −0.408272 | −0.285143 | −0.354422 |
| Random commands | −0.481912 | −0.334272 | 0/24 | 0 | −0.331974 | −0.307907 | −0.282685 | −0.430611 | −0.263551 | −0.388903 |

### Mixed · slow · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.091372 | 0.035088 | 15/24 | 0 | 0.064600 | −0.045585 | 0.053739 | 0.052355 | 0.068188 | 0.017230 |
| Center feedback | 0.056284 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.521646 | −0.577930 | 1/24 | 0 | −0.838029 | −0.227250 | −0.634017 | −0.505939 | −0.864410 | −0.397932 |
| Random commands | −0.438352 | −0.494636 | 4/24 | 0 | −0.702471 | −0.206489 | −0.373600 | −0.537511 | −0.655861 | −0.491883 |

### Mixed · slow · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.091372 | 0.613017 | 23/24 | 0 | 0.902629 | 0.181665 | 0.687756 | 0.558294 | 0.932599 | 0.415162 |
| Center feedback | 0.056284 | 0.577930 | 23/24 | 0 | 0.838029 | 0.227250 | 0.634017 | 0.505939 | 0.864410 | 0.397932 |
| No motor input | −0.521646 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.438352 | 0.083294 | 18/24 | 0 | 0.135558 | 0.020762 | 0.260417 | −0.031572 | 0.208549 | −0.093951 |

### Mixed · slow · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.091372 | 0.529724 | 22/24 | 0 | 0.767072 | 0.160904 | 0.427339 | 0.589865 | 0.724050 | 0.509113 |
| Center feedback | 0.056284 | 0.494636 | 20/24 | 0 | 0.702471 | 0.206489 | 0.373600 | 0.537511 | 0.655861 | 0.491883 |
| No motor input | −0.521646 | −0.083294 | 6/24 | 0 | −0.135558 | −0.020762 | −0.260417 | 0.031572 | −0.208549 | 0.093951 |
| Random commands | −0.438352 | — | — | — | — | — | — | — | — | — |

### Mixed · slow · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.087405 | 0.027122 | 16/24 | 0 | 0.051367 | −0.031622 | 0.028733 | 0.040876 | 0.046369 | 0.027006 |
| Center feedback | 0.060283 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.361022 | −0.421306 | 4/24 | 0 | −0.666268 | −0.068934 | −0.483981 | −0.361776 | −0.724836 | −0.222039 |
| Random commands | −0.364807 | −0.425090 | 3/24 | 0 | −0.647951 | −0.190662 | −0.313997 | −0.467495 | −0.601080 | −0.329357 |

### Mixed · slow · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.504400 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.520417 | 0.016017 | 14/24 | 0 | 0.043553 | −0.046680 | 0.048209 | 0.032187 | −0.018101 | 0.036932 |
| No motor input | −0.592341 | −1.096741 | 0/24 | 0 | −0.905079 | −1.268039 | −1.008996 | −1.246387 | −1.019521 | −1.132424 |
| Random commands | −0.527208 | −1.031608 | 0/24 | 0 | −0.896849 | −1.260400 | −0.732082 | −1.247375 | −0.944869 | −1.108075 |

### Mixed · slow · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.430788 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.443548 | 0.012760 | 15/24 | 0 | 0.021237 | −0.025001 | 0.040666 | 0.017128 | −0.014690 | 0.037221 |
| No motor input | −0.490056 | −0.920844 | 0/24 | 0 | −0.784167 | −1.002327 | −0.903377 | −1.057932 | −0.901858 | −0.875404 |
| Random commands | −0.481912 | −0.912701 | 0/24 | 0 | −0.844862 | −1.058481 | −0.702438 | −1.080271 | −0.880265 | −0.909886 |

### Measured · slow · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.114208 | 0.029904 | 15/24 | 0 | 0.046574 | 0.077181 | 0.059703 | −0.017991 | −0.044005 | 0.057962 |
| Center feedback | 0.084304 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.521646 | −0.605949 | 2/24 | 0 | −0.747742 | −0.265317 | −0.634428 | −0.691026 | −0.868352 | −0.428832 |
| Random commands | −0.438352 | −0.522656 | 2/24 | 0 | −0.612185 | −0.244555 | −0.374011 | −0.722598 | −0.659803 | −0.522783 |

### Measured · slow · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.114208 | 0.635853 | 23/24 | 0 | 0.794316 | 0.342498 | 0.694131 | 0.673035 | 0.824347 | 0.486794 |
| Center feedback | 0.084304 | 0.605949 | 22/24 | 0 | 0.747742 | 0.265317 | 0.634428 | 0.691026 | 0.868352 | 0.428832 |
| No motor input | −0.521646 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.438352 | 0.083294 | 18/24 | 0 | 0.135558 | 0.020762 | 0.260417 | −0.031572 | 0.208549 | −0.093951 |

### Measured · slow · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.114208 | 0.552560 | 22/24 | 0 | 0.658758 | 0.321736 | 0.433714 | 0.704606 | 0.615798 | 0.580745 |
| Center feedback | 0.084304 | 0.522656 | 22/24 | 0 | 0.612185 | 0.244555 | 0.374011 | 0.722598 | 0.659803 | 0.522783 |
| No motor input | −0.521646 | −0.083294 | 6/24 | 0 | −0.135558 | −0.020762 | −0.260417 | 0.031572 | −0.208549 | 0.093951 |
| Random commands | −0.438352 | — | — | — | — | — | — | — | — | — |

### Measured · slow · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.124498 | 0.025868 | 16/24 | 0 | 0.036385 | 0.035745 | 0.037637 | −0.006177 | 0.009641 | 0.041979 |
| Center feedback | 0.098629 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.361022 | −0.459652 | 3/24 | 0 | −0.610230 | −0.125159 | −0.497837 | −0.511574 | −0.734171 | −0.278938 |
| Random commands | −0.364807 | −0.463436 | 0/24 | 0 | −0.591914 | −0.246887 | −0.327853 | −0.617294 | −0.610415 | −0.386256 |

### Measured · slow · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.426789 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.481103 | 0.054315 | 15/24 | 0 | 0.106096 | 0.078786 | 0.031457 | −0.032842 | 0.112079 | 0.030312 |
| No motor input | −0.592341 | −1.019129 | 0/24 | 0 | −0.899664 | −1.125971 | −0.981832 | −1.161169 | −0.851631 | −1.094509 |
| Random commands | −0.527208 | −0.953997 | 0/24 | 0 | −0.891434 | −1.118332 | −0.704919 | −1.162157 | −0.776980 | −1.070159 |

### Measured · slow · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.357193 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.400600 | 0.043407 | 16/24 | 0 | 0.125090 | 0.055252 | 0.001143 | 0.006327 | 0.052157 | 0.020474 |
| No motor input | −0.490056 | −0.847249 | 0/24 | 0 | −0.697801 | −0.911624 | −0.874753 | −0.974703 | −0.810055 | −0.814559 |
| Random commands | −0.481912 | −0.839105 | 0/24 | 0 | −0.758495 | −0.967778 | −0.673814 | −0.997042 | −0.788462 | −0.849041 |

### Mixed · frozen · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.079455 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Center feedback | 0.079455 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.521646 | −0.601101 | 1/24 | 0 | −0.865285 | −0.282430 | −0.693661 | −0.540763 | −0.866303 | −0.358162 |
| Random commands | −0.438352 | −0.517807 | 3/24 | 0 | −0.729728 | −0.261668 | −0.433244 | −0.572334 | −0.657754 | −0.452113 |

### Mixed · frozen · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.079455 | 0.601101 | 23/24 | 0 | 0.865285 | 0.282430 | 0.693661 | 0.540763 | 0.866303 | 0.358162 |
| Center feedback | 0.079455 | 0.601101 | 23/24 | 0 | 0.865285 | 0.282430 | 0.693661 | 0.540763 | 0.866303 | 0.358162 |
| No motor input | −0.521646 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.438352 | 0.083294 | 18/24 | 0 | 0.135558 | 0.020762 | 0.260417 | −0.031572 | 0.208549 | −0.093951 |

### Mixed · frozen · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.079455 | 0.517807 | 21/24 | 0 | 0.729728 | 0.261668 | 0.433244 | 0.572334 | 0.657754 | 0.452113 |
| Center feedback | 0.079455 | 0.517807 | 21/24 | 0 | 0.729728 | 0.261668 | 0.433244 | 0.572334 | 0.657754 | 0.452113 |
| No motor input | −0.521646 | −0.083294 | 6/24 | 0 | −0.135558 | −0.020762 | −0.260417 | 0.031572 | −0.208549 | 0.093951 |
| Random commands | −0.438352 | — | — | — | — | — | — | — | — | — |

### Mixed · frozen · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.073955 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Center feedback | 0.073955 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.361022 | −0.434978 | 4/24 | 0 | −0.695289 | −0.085901 | −0.501803 | −0.393024 | −0.730673 | −0.203175 |
| Random commands | −0.364807 | −0.438762 | 1/24 | 0 | −0.676972 | −0.207629 | −0.331819 | −0.498744 | −0.606917 | −0.310493 |

### Mixed · frozen · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.466411 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.466411 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| No motor input | −0.592341 | −1.058752 | 0/24 | 0 | −0.867348 | −1.187734 | −0.998991 | −1.261698 | −0.995389 | −1.041350 |
| Random commands | −0.527208 | −0.993619 | 0/24 | 0 | −0.859117 | −1.180095 | −0.722077 | −1.262686 | −0.920738 | −1.017001 |

### Mixed · frozen · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.402468 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.402468 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| No motor input | −0.490056 | −0.892524 | 0/24 | 0 | −0.756532 | −0.959968 | −0.918625 | −1.049607 | −0.868277 | −0.802134 |
| Random commands | −0.481912 | −0.884380 | 0/24 | 0 | −0.817227 | −1.016122 | −0.717686 | −1.071945 | −0.846684 | −0.836616 |

### Measured · frozen · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.125525 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Center feedback | 0.125525 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.521646 | −0.647171 | 0/24 | 0 | −0.765502 | −0.396026 | −0.672351 | −0.658940 | −0.900621 | −0.489586 |
| Random commands | −0.438352 | −0.563877 | 1/24 | 0 | −0.629944 | −0.375264 | −0.411934 | −0.690511 | −0.692072 | −0.583537 |

### Measured · frozen · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.125525 | 0.647171 | 24/24 | 0 | 0.765502 | 0.396026 | 0.672351 | 0.658940 | 0.900621 | 0.489586 |
| Center feedback | 0.125525 | 0.647171 | 24/24 | 0 | 0.765502 | 0.396026 | 0.672351 | 0.658940 | 0.900621 | 0.489586 |
| No motor input | −0.521646 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.438352 | 0.083294 | 18/24 | 0 | 0.135558 | 0.020762 | 0.260417 | −0.031572 | 0.208549 | −0.093951 |

### Measured · frozen · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.125525 | 0.563877 | 23/24 | 0 | 0.629944 | 0.375264 | 0.411934 | 0.690511 | 0.692072 | 0.583537 |
| Center feedback | 0.125525 | 0.563877 | 23/24 | 0 | 0.629944 | 0.375264 | 0.411934 | 0.690511 | 0.692072 | 0.583537 |
| No motor input | −0.521646 | −0.083294 | 6/24 | 0 | −0.135558 | −0.020762 | −0.260417 | 0.031572 | −0.208549 | 0.093951 |
| Random commands | −0.438352 | — | — | — | — | — | — | — | — | — |

### Measured · frozen · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.126842 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Center feedback | 0.126842 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.361022 | −0.487864 | 2/24 | 0 | −0.631861 | −0.201704 | −0.517176 | −0.517654 | −0.749778 | −0.309012 |
| Random commands | −0.364807 | −0.491649 | 0/24 | 0 | −0.613544 | −0.323432 | −0.347191 | −0.623374 | −0.626022 | −0.416330 |

### Measured · frozen · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.392114 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.392114 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| No motor input | −0.592341 | −0.984455 | 0/24 | 0 | −0.884939 | −1.113636 | −0.937886 | −1.141386 | −0.895694 | −0.933187 |
| Random commands | −0.527208 | −0.919322 | 0/24 | 0 | −0.876708 | −1.105997 | −0.660973 | −1.142373 | −0.821043 | −0.908838 |

### Measured · frozen · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 240 | 241 | 242 | 243 | 244 | 245 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.341187 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.341187 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| No motor input | −0.490056 | −0.831243 | 0/24 | 0 | −0.724414 | −0.898815 | −0.854795 | −0.964511 | −0.808707 | −0.736213 |
| Random commands | −0.481912 | −0.823099 | 0/24 | 0 | −0.785109 | −0.954969 | −0.653856 | −0.986850 | −0.787114 | −0.770695 |

## Can the model learn local sensor units?

Scaling each reading by its recent motion made the next prediction worse than the original units or training from scratch on both devices, in all six fits.

Six pairs of networks predicted motor speed and tank level from recorded commands and past readings. We changed units during training and deployment, at deployment only, or neither. There are five motor recordings and one tank record. Repeating the fit does not add devices. See the [design](signal-scale.md) and [raw trials](./data/signal-scale.json).

Counts are properties of the recordings and stay the same across training runs. Clipped changes exceed the original model’s input limit.

| Record | Forecast starts | Changes | Clipped | Fraction clipped |
| --- | ---: | ---: | ---: | ---: |
| 1 | 76 | 99 | 63 | 0.636364 |
| 2 | 76 | 99 | 81 | 0.818182 |
| 3 | 76 | 99 | 35 | 0.353535 |
| 11 | 76 | 99 | 23 | 0.232323 |
| 12 | 76 | 99 | 38 | 0.383838 |
| tanks | 1000 | 1023 | 15 | 0.014663 |

### Motor · 100 ms vs. original units

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.836032 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.942016 | −0.105984 | 0/6 | 0 | −0.100890 | −0.087249 | −0.109578 | −0.114253 | −0.108627 | −0.115306 |
| Train and deploy | 1.173538 | −0.337506 | 0/6 | 0 | −0.289389 | −0.299945 | −0.393961 | −0.336778 | −0.393336 | −0.311627 |
| Scratch | 0.879884 | −0.043852 | 0/6 | 0 | −0.050426 | −0.035253 | −0.064714 | −0.025244 | −0.035985 | −0.051490 |
| Local frozen | 1.544802 | −0.708770 | 0/6 | 0 | −0.673808 | −0.628101 | −0.824180 | −0.783340 | −0.794211 | −0.548982 |
| Last value | 0.834044 | 0.001988 | 4/6 | 0 | 0.003506 | 0.005634 | 0.002116 | 0.006387 | −0.002899 | −0.002817 |
| Linear fit | 1.146539 | −0.310507 | 0/6 | 0 | −0.308990 | −0.306861 | −0.310379 | −0.306108 | −0.315394 | −0.315312 |

### Motor · 100 ms vs. change at deployment

Speed RMSE. Lower is better. The reference is **Change at deployment**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.836032 | 0.105984 | 6/6 | 0 | 0.100890 | 0.087249 | 0.109578 | 0.114253 | 0.108627 | 0.115306 |
| Change at deployment | 0.942016 | — | — | — | — | — | — | — | — | — |
| Train and deploy | 1.173538 | −0.231522 | 0/6 | 0 | −0.188499 | −0.212695 | −0.284383 | −0.222524 | −0.284710 | −0.196321 |
| Scratch | 0.879884 | 0.062132 | 6/6 | 0 | 0.050464 | 0.051997 | 0.044864 | 0.089010 | 0.072642 | 0.063816 |
| Local frozen | 1.544802 | −0.602787 | 0/6 | 0 | −0.572918 | −0.540852 | −0.714602 | −0.669086 | −0.685585 | −0.433676 |
| Last value | 0.834044 | 0.107972 | 6/6 | 0 | 0.104396 | 0.092884 | 0.111694 | 0.120641 | 0.105728 | 0.112489 |
| Linear fit | 1.146539 | −0.204524 | 0/6 | 0 | −0.208100 | −0.219612 | −0.200801 | −0.191854 | −0.206768 | −0.200007 |

### Motor · 100 ms vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.836032 | 0.043852 | 6/6 | 0 | 0.050426 | 0.035253 | 0.064714 | 0.025244 | 0.035985 | 0.051490 |
| Change at deployment | 0.942016 | −0.062132 | 0/6 | 0 | −0.050464 | −0.051997 | −0.044864 | −0.089010 | −0.072642 | −0.063816 |
| Train and deploy | 1.173538 | −0.293654 | 0/6 | 0 | −0.238963 | −0.264692 | −0.329247 | −0.311534 | −0.357352 | −0.260137 |
| Scratch | 0.879884 | — | — | — | — | — | — | — | — | — |
| Local frozen | 1.544802 | −0.664919 | 0/6 | 0 | −0.623382 | −0.592848 | −0.759466 | −0.758096 | −0.758227 | −0.497492 |
| Last value | 0.834044 | 0.045840 | 6/6 | 0 | 0.053932 | 0.040887 | 0.066830 | 0.031631 | 0.033086 | 0.048673 |
| Linear fit | 1.146539 | −0.266656 | 0/6 | 0 | −0.258564 | −0.271608 | −0.245665 | −0.280864 | −0.279410 | −0.263822 |

### Motor · 100 ms vs. last value

Speed RMSE. Lower is better. The reference is **Last value**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.836032 | −0.001988 | 2/6 | 0 | −0.003506 | −0.005634 | −0.002116 | −0.006387 | 0.002899 | 0.002817 |
| Change at deployment | 0.942016 | −0.107972 | 0/6 | 0 | −0.104396 | −0.092884 | −0.111694 | −0.120641 | −0.105728 | −0.112489 |
| Train and deploy | 1.173538 | −0.339494 | 0/6 | 0 | −0.292895 | −0.305579 | −0.396077 | −0.343165 | −0.390437 | −0.308810 |
| Scratch | 0.879884 | −0.045840 | 0/6 | 0 | −0.053932 | −0.040887 | −0.066830 | −0.031631 | −0.033086 | −0.048673 |
| Local frozen | 1.544802 | −0.710758 | 0/6 | 0 | −0.677314 | −0.633735 | −0.826296 | −0.789727 | −0.791312 | −0.546165 |
| Last value | 0.834044 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.146539 | −0.312495 | 0/6 | 0 | −0.312495 | −0.312495 | −0.312495 | −0.312495 | −0.312495 | −0.312495 |

### Motor · 100 ms vs. local frozen

Speed RMSE. Lower is better. The reference is **Local frozen**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.836032 | 0.708770 | 6/6 | 0 | 0.673808 | 0.628101 | 0.824180 | 0.783340 | 0.794211 | 0.548982 |
| Change at deployment | 0.942016 | 0.602787 | 6/6 | 0 | 0.572918 | 0.540852 | 0.714602 | 0.669086 | 0.685585 | 0.433676 |
| Train and deploy | 1.173538 | 0.371265 | 6/6 | 0 | 0.384419 | 0.328156 | 0.430219 | 0.446562 | 0.400875 | 0.237355 |
| Scratch | 0.879884 | 0.664919 | 6/6 | 0 | 0.623382 | 0.592848 | 0.759466 | 0.758096 | 0.758227 | 0.497492 |
| Local frozen | 1.544802 | — | — | — | — | — | — | — | — | — |
| Last value | 0.834044 | 0.710758 | 6/6 | 0 | 0.677314 | 0.633735 | 0.826296 | 0.789727 | 0.791312 | 0.546165 |
| Linear fit | 1.146539 | 0.398263 | 6/6 | 0 | 0.364818 | 0.321240 | 0.513801 | 0.477232 | 0.478817 | 0.233670 |

### Motor · 100 ms vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.836032 | 0.310507 | 6/6 | 0 | 0.308990 | 0.306861 | 0.310379 | 0.306108 | 0.315394 | 0.315312 |
| Change at deployment | 0.942016 | 0.204524 | 6/6 | 0 | 0.208100 | 0.219612 | 0.200801 | 0.191854 | 0.206768 | 0.200007 |
| Train and deploy | 1.173538 | −0.026999 | 3/6 | 0 | 0.019601 | 0.006916 | −0.083582 | −0.030670 | −0.077942 | 0.003685 |
| Scratch | 0.879884 | 0.266656 | 6/6 | 0 | 0.258564 | 0.271608 | 0.245665 | 0.280864 | 0.279410 | 0.263822 |
| Local frozen | 1.544802 | −0.398263 | 0/6 | 0 | −0.364818 | −0.321240 | −0.513801 | −0.477232 | −0.478817 | −0.233670 |
| Last value | 0.834044 | 0.312495 | 6/6 | 0 | 0.312495 | 0.312495 | 0.312495 | 0.312495 | 0.312495 | 0.312495 |
| Linear fit | 1.146539 | — | — | — | — | — | — | — | — | — |

### Tanks · 4 s vs. original units

Water level RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.062306 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.084460 | −0.022155 | 0/6 | 0 | −0.025804 | −0.021751 | −0.017188 | −0.021149 | −0.025207 | −0.021828 |
| Train and deploy | 0.081154 | −0.018848 | 0/6 | 0 | −0.021660 | −0.021791 | −0.014455 | −0.022050 | −0.014291 | −0.018842 |
| Scratch | 0.072067 | −0.009761 | 0/6 | 0 | −0.012162 | −0.009094 | −0.009869 | −0.010297 | −0.010370 | −0.006773 |
| Local frozen | 0.083632 | −0.021326 | 0/6 | 0 | −0.020383 | −0.025508 | −0.020386 | −0.022394 | −0.020266 | −0.019021 |
| Last value | 0.095986 | −0.033680 | 0/6 | 0 | −0.035367 | −0.032317 | −0.033982 | −0.033612 | −0.034319 | −0.032485 |
| Linear fit | 0.068573 | −0.006267 | 0/6 | 0 | −0.007954 | −0.004904 | −0.006569 | −0.006199 | −0.006906 | −0.005072 |

### Tanks · 4 s vs. change at deployment

Water level RMSE. Lower is better. The reference is **Change at deployment**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.062306 | 0.022155 | 6/6 | 0 | 0.025804 | 0.021751 | 0.017188 | 0.021149 | 0.025207 | 0.021828 |
| Change at deployment | 0.084460 | — | — | — | — | — | — | — | — | — |
| Train and deploy | 0.081154 | 0.003306 | 4/6 | 0 | 0.004144 | −0.000040 | 0.002733 | −0.000901 | 0.010916 | 0.002986 |
| Scratch | 0.072067 | 0.012394 | 6/6 | 0 | 0.013642 | 0.012657 | 0.007319 | 0.010852 | 0.014836 | 0.015055 |
| Local frozen | 0.083632 | 0.000828 | 3/6 | 0 | 0.005421 | −0.003757 | −0.003198 | −0.001245 | 0.004940 | 0.002808 |
| Last value | 0.095986 | −0.011526 | 0/6 | 0 | −0.009563 | −0.010566 | −0.016794 | −0.012463 | −0.009112 | −0.010657 |
| Linear fit | 0.068573 | 0.015887 | 6/6 | 0 | 0.017850 | 0.016847 | 0.010619 | 0.014950 | 0.018301 | 0.016756 |

### Tanks · 4 s vs. scratch

Water level RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.062306 | 0.009761 | 6/6 | 0 | 0.012162 | 0.009094 | 0.009869 | 0.010297 | 0.010370 | 0.006773 |
| Change at deployment | 0.084460 | −0.012394 | 0/6 | 0 | −0.013642 | −0.012657 | −0.007319 | −0.010852 | −0.014836 | −0.015055 |
| Train and deploy | 0.081154 | −0.009087 | 0/6 | 0 | −0.009497 | −0.012697 | −0.004586 | −0.011753 | −0.003920 | −0.012069 |
| Scratch | 0.072067 | — | — | — | — | — | — | — | — | — |
| Local frozen | 0.083632 | −0.011565 | 0/6 | 0 | −0.008221 | −0.016414 | −0.010517 | −0.012096 | −0.009896 | −0.012248 |
| Last value | 0.095986 | −0.023919 | 0/6 | 0 | −0.023205 | −0.023223 | −0.024113 | −0.023314 | −0.023948 | −0.025712 |
| Linear fit | 0.068573 | 0.003494 | 6/6 | 0 | 0.004208 | 0.004190 | 0.003300 | 0.004098 | 0.003465 | 0.001700 |

### Tanks · 4 s vs. last value

Water level RMSE. Lower is better. The reference is **Last value**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.062306 | 0.033680 | 6/6 | 0 | 0.035367 | 0.032317 | 0.033982 | 0.033612 | 0.034319 | 0.032485 |
| Change at deployment | 0.084460 | 0.011526 | 6/6 | 0 | 0.009563 | 0.010566 | 0.016794 | 0.012463 | 0.009112 | 0.010657 |
| Train and deploy | 0.081154 | 0.014832 | 6/6 | 0 | 0.013707 | 0.010526 | 0.019527 | 0.011562 | 0.020028 | 0.013643 |
| Scratch | 0.072067 | 0.023919 | 6/6 | 0 | 0.023205 | 0.023223 | 0.024113 | 0.023314 | 0.023948 | 0.025712 |
| Local frozen | 0.083632 | 0.012354 | 6/6 | 0 | 0.014984 | 0.006809 | 0.013597 | 0.011218 | 0.014052 | 0.013465 |
| Last value | 0.095986 | — | — | — | — | — | — | — | — | — |
| Linear fit | 0.068573 | 0.027413 | 6/6 | 0 | 0.027413 | 0.027413 | 0.027413 | 0.027413 | 0.027413 | 0.027413 |

### Tanks · 4 s vs. local frozen

Water level RMSE. Lower is better. The reference is **Local frozen**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.062306 | 0.021326 | 6/6 | 0 | 0.020383 | 0.025508 | 0.020386 | 0.022394 | 0.020266 | 0.019021 |
| Change at deployment | 0.084460 | −0.000828 | 3/6 | 0 | −0.005421 | 0.003757 | 0.003198 | 0.001245 | −0.004940 | −0.002808 |
| Train and deploy | 0.081154 | 0.002478 | 5/6 | 0 | −0.001276 | 0.003716 | 0.005931 | 0.000344 | 0.005975 | 0.000179 |
| Scratch | 0.072067 | 0.011565 | 6/6 | 0 | 0.008221 | 0.016414 | 0.010517 | 0.012096 | 0.009896 | 0.012248 |
| Local frozen | 0.083632 | — | — | — | — | — | — | — | — | — |
| Last value | 0.095986 | −0.012354 | 0/6 | 0 | −0.014984 | −0.006809 | −0.013597 | −0.011218 | −0.014052 | −0.013465 |
| Linear fit | 0.068573 | 0.015059 | 6/6 | 0 | 0.012429 | 0.020604 | 0.013816 | 0.016195 | 0.013361 | 0.013948 |

### Tanks · 4 s vs. linear fit

Water level RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.062306 | 0.006267 | 6/6 | 0 | 0.007954 | 0.004904 | 0.006569 | 0.006199 | 0.006906 | 0.005072 |
| Change at deployment | 0.084460 | −0.015887 | 0/6 | 0 | −0.017850 | −0.016847 | −0.010619 | −0.014950 | −0.018301 | −0.016756 |
| Train and deploy | 0.081154 | −0.012581 | 0/6 | 0 | −0.013706 | −0.016887 | −0.007886 | −0.015851 | −0.007385 | −0.013770 |
| Scratch | 0.072067 | −0.003494 | 0/6 | 0 | −0.004208 | −0.004190 | −0.003300 | −0.004098 | −0.003465 | −0.001700 |
| Local frozen | 0.083632 | −0.015059 | 0/6 | 0 | −0.012429 | −0.020604 | −0.013816 | −0.016195 | −0.013361 | −0.013948 |
| Last value | 0.095986 | −0.027413 | 0/6 | 0 | −0.027413 | −0.027413 | −0.027413 | −0.027413 | −0.027413 | −0.027413 |
| Linear fit | 0.068573 | — | — | — | — | — | — | — | — | — |

### Motor · 200 ms vs. original units

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.827715 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.962960 | −0.135246 | 0/6 | 0 | −0.127167 | −0.150181 | −0.114260 | −0.101565 | −0.180062 | −0.138240 |
| Train and deploy | 1.189811 | −0.362096 | 0/6 | 0 | −0.357564 | −0.305086 | −0.389347 | −0.294848 | −0.450702 | −0.375031 |
| Scratch | 0.896363 | −0.068649 | 0/6 | 0 | −0.077521 | −0.052696 | −0.085119 | −0.049596 | −0.070253 | −0.076706 |
| Local frozen | 1.605675 | −0.777961 | 0/6 | 0 | −0.743958 | −0.620923 | −0.901461 | −0.904302 | −0.895587 | −0.601531 |
| Last value | 0.824007 | 0.003707 | 3/6 | 0 | −0.000182 | 0.005936 | −0.000674 | 0.005353 | −0.000194 | 0.012004 |
| Linear fit | 1.248901 | −0.421186 | 0/6 | 0 | −0.425075 | −0.418958 | −0.425568 | −0.419541 | −0.425088 | −0.412889 |

### Motor · 200 ms vs. change at deployment

Speed RMSE. Lower is better. The reference is **Change at deployment**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.827715 | 0.135246 | 6/6 | 0 | 0.127167 | 0.150181 | 0.114260 | 0.101565 | 0.180062 | 0.138240 |
| Change at deployment | 0.962960 | — | — | — | — | — | — | — | — | — |
| Train and deploy | 1.189811 | −0.226851 | 0/6 | 0 | −0.230397 | −0.154906 | −0.275087 | −0.193283 | −0.270640 | −0.236792 |
| Scratch | 0.896363 | 0.066597 | 6/6 | 0 | 0.049645 | 0.097484 | 0.029141 | 0.051969 | 0.109809 | 0.061534 |
| Local frozen | 1.605675 | −0.642715 | 0/6 | 0 | −0.616792 | −0.470743 | −0.787201 | −0.802738 | −0.715525 | −0.463291 |
| Last value | 0.824007 | 0.138953 | 6/6 | 0 | 0.126985 | 0.156116 | 0.113586 | 0.106918 | 0.179868 | 0.150244 |
| Linear fit | 1.248901 | −0.285941 | 0/6 | 0 | −0.297908 | −0.268777 | −0.311307 | −0.317976 | −0.245026 | −0.274649 |

### Motor · 200 ms vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.827715 | 0.068649 | 6/6 | 0 | 0.077521 | 0.052696 | 0.085119 | 0.049596 | 0.070253 | 0.076706 |
| Change at deployment | 0.962960 | −0.066597 | 0/6 | 0 | −0.049645 | −0.097484 | −0.029141 | −0.051969 | −0.109809 | −0.061534 |
| Train and deploy | 1.189811 | −0.293448 | 0/6 | 0 | −0.280042 | −0.252390 | −0.304228 | −0.245252 | −0.380449 | −0.298325 |
| Scratch | 0.896363 | — | — | — | — | — | — | — | — | — |
| Local frozen | 1.605675 | −0.709312 | 0/6 | 0 | −0.666437 | −0.568227 | −0.816342 | −0.854707 | −0.825334 | −0.524825 |
| Last value | 0.824007 | 0.072356 | 6/6 | 0 | 0.077340 | 0.058632 | 0.084445 | 0.054948 | 0.070059 | 0.088711 |
| Linear fit | 1.248901 | −0.352538 | 0/6 | 0 | −0.347554 | −0.366261 | −0.340449 | −0.369945 | −0.354834 | −0.336183 |

### Motor · 200 ms vs. last value

Speed RMSE. Lower is better. The reference is **Last value**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.827715 | −0.003707 | 3/6 | 0 | 0.000182 | −0.005936 | 0.000674 | −0.005353 | 0.000194 | −0.012004 |
| Change at deployment | 0.962960 | −0.138953 | 0/6 | 0 | −0.126985 | −0.156116 | −0.113586 | −0.106918 | −0.179868 | −0.150244 |
| Train and deploy | 1.189811 | −0.365804 | 0/6 | 0 | −0.357382 | −0.311022 | −0.388673 | −0.300201 | −0.450508 | −0.387036 |
| Scratch | 0.896363 | −0.072356 | 0/6 | 0 | −0.077340 | −0.058632 | −0.084445 | −0.054948 | −0.070059 | −0.088711 |
| Local frozen | 1.605675 | −0.781668 | 0/6 | 0 | −0.743777 | −0.626859 | −0.900787 | −0.909655 | −0.895393 | −0.613536 |
| Last value | 0.824007 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.248901 | −0.424893 | 0/6 | 0 | −0.424893 | −0.424893 | −0.424893 | −0.424893 | −0.424893 | −0.424893 |

### Motor · 200 ms vs. local frozen

Speed RMSE. Lower is better. The reference is **Local frozen**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.827715 | 0.777961 | 6/6 | 0 | 0.743958 | 0.620923 | 0.901461 | 0.904302 | 0.895587 | 0.601531 |
| Change at deployment | 0.962960 | 0.642715 | 6/6 | 0 | 0.616792 | 0.470743 | 0.787201 | 0.802738 | 0.715525 | 0.463291 |
| Train and deploy | 1.189811 | 0.415864 | 6/6 | 0 | 0.386395 | 0.315837 | 0.512114 | 0.609455 | 0.444885 | 0.226500 |
| Scratch | 0.896363 | 0.709312 | 6/6 | 0 | 0.666437 | 0.568227 | 0.816342 | 0.854707 | 0.825334 | 0.524825 |
| Local frozen | 1.605675 | — | — | — | — | — | — | — | — | — |
| Last value | 0.824007 | 0.781668 | 6/6 | 0 | 0.743777 | 0.626859 | 0.900787 | 0.909655 | 0.895393 | 0.613536 |
| Linear fit | 1.248901 | 0.356774 | 6/6 | 0 | 0.318883 | 0.201965 | 0.475893 | 0.484762 | 0.470499 | 0.188642 |

### Motor · 200 ms vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.827715 | 0.421186 | 6/6 | 0 | 0.425075 | 0.418958 | 0.425568 | 0.419541 | 0.425088 | 0.412889 |
| Change at deployment | 0.962960 | 0.285941 | 6/6 | 0 | 0.297908 | 0.268777 | 0.311307 | 0.317976 | 0.245026 | 0.274649 |
| Train and deploy | 1.189811 | 0.059090 | 5/6 | 0 | 0.067511 | 0.113871 | 0.036221 | 0.124693 | −0.025614 | 0.037858 |
| Scratch | 0.896363 | 0.352538 | 6/6 | 0 | 0.347554 | 0.366261 | 0.340449 | 0.369945 | 0.354834 | 0.336183 |
| Local frozen | 1.605675 | −0.356774 | 0/6 | 0 | −0.318883 | −0.201965 | −0.475893 | −0.484762 | −0.470499 | −0.188642 |
| Last value | 0.824007 | 0.424893 | 6/6 | 0 | 0.424893 | 0.424893 | 0.424893 | 0.424893 | 0.424893 | 0.424893 |
| Linear fit | 1.248901 | — | — | — | — | — | — | — | — | — |

### Tanks · 8 s vs. original units

Water level RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.122813 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.161720 | −0.038907 | 0/6 | 0 | −0.044810 | −0.032790 | −0.030249 | −0.044718 | −0.048476 | −0.032400 |
| Train and deploy | 0.150165 | −0.027352 | 0/6 | 0 | −0.030858 | −0.032969 | −0.019036 | −0.036977 | −0.017688 | −0.026584 |
| Scratch | 0.130175 | −0.007362 | 0/6 | 0 | −0.014683 | −0.003932 | −0.006447 | −0.009439 | −0.008758 | −0.000910 |
| Local frozen | 0.159323 | −0.036510 | 0/6 | 0 | −0.027973 | −0.052955 | −0.023147 | −0.037196 | −0.017040 | −0.060749 |
| Last value | 0.184394 | −0.061581 | 0/6 | 0 | −0.067544 | −0.057722 | −0.061457 | −0.063443 | −0.062694 | −0.056626 |
| Linear fit | 0.165081 | −0.042267 | 0/6 | 0 | −0.048230 | −0.038409 | −0.042143 | −0.044130 | −0.043380 | −0.037313 |

### Tanks · 8 s vs. change at deployment

Water level RMSE. Lower is better. The reference is **Change at deployment**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.122813 | 0.038907 | 6/6 | 0 | 0.044810 | 0.032790 | 0.030249 | 0.044718 | 0.048476 | 0.032400 |
| Change at deployment | 0.161720 | — | — | — | — | — | — | — | — | — |
| Train and deploy | 0.150165 | 0.011555 | 5/6 | 0 | 0.013952 | −0.000179 | 0.011213 | 0.007740 | 0.030788 | 0.005817 |
| Scratch | 0.130175 | 0.031545 | 6/6 | 0 | 0.030127 | 0.028857 | 0.023802 | 0.035278 | 0.039718 | 0.031490 |
| Local frozen | 0.159323 | 0.002397 | 4/6 | 0 | 0.016837 | −0.020165 | 0.007102 | 0.007522 | 0.031436 | −0.028348 |
| Last value | 0.184394 | −0.022674 | 0/6 | 0 | −0.022734 | −0.024933 | −0.031208 | −0.018726 | −0.014218 | −0.024226 |
| Linear fit | 0.165081 | −0.003360 | 2/6 | 0 | −0.003420 | −0.005619 | −0.011894 | 0.000588 | 0.005096 | −0.004912 |

### Tanks · 8 s vs. scratch

Water level RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.122813 | 0.007362 | 6/6 | 0 | 0.014683 | 0.003932 | 0.006447 | 0.009439 | 0.008758 | 0.000910 |
| Change at deployment | 0.161720 | −0.031545 | 0/6 | 0 | −0.030127 | −0.028857 | −0.023802 | −0.035278 | −0.039718 | −0.031490 |
| Train and deploy | 0.150165 | −0.019991 | 0/6 | 0 | −0.016175 | −0.029037 | −0.012589 | −0.027538 | −0.008930 | −0.025674 |
| Scratch | 0.130175 | — | — | — | — | — | — | — | — | — |
| Local frozen | 0.159323 | −0.029148 | 0/6 | 0 | −0.013290 | −0.049023 | −0.016700 | −0.027756 | −0.008282 | −0.059839 |
| Last value | 0.184394 | −0.054219 | 0/6 | 0 | −0.052860 | −0.053790 | −0.055010 | −0.054004 | −0.053936 | −0.055716 |
| Linear fit | 0.165081 | −0.034906 | 0/6 | 0 | −0.033547 | −0.034477 | −0.035696 | −0.034690 | −0.034622 | −0.036403 |

### Tanks · 8 s vs. last value

Water level RMSE. Lower is better. The reference is **Last value**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.122813 | 0.061581 | 6/6 | 0 | 0.067544 | 0.057722 | 0.061457 | 0.063443 | 0.062694 | 0.056626 |
| Change at deployment | 0.161720 | 0.022674 | 6/6 | 0 | 0.022734 | 0.024933 | 0.031208 | 0.018726 | 0.014218 | 0.024226 |
| Train and deploy | 0.150165 | 0.034229 | 6/6 | 0 | 0.036685 | 0.024753 | 0.042421 | 0.026466 | 0.045005 | 0.030042 |
| Scratch | 0.130175 | 0.054219 | 6/6 | 0 | 0.052860 | 0.053790 | 0.055010 | 0.054004 | 0.053936 | 0.055716 |
| Local frozen | 0.159323 | 0.025071 | 5/6 | 0 | 0.039571 | 0.004767 | 0.038309 | 0.026247 | 0.045654 | −0.004122 |
| Last value | 0.184394 | — | — | — | — | — | — | — | — | — |
| Linear fit | 0.165081 | 0.019313 | 6/6 | 0 | 0.019313 | 0.019313 | 0.019313 | 0.019313 | 0.019313 | 0.019313 |

### Tanks · 8 s vs. local frozen

Water level RMSE. Lower is better. The reference is **Local frozen**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.122813 | 0.036510 | 6/6 | 0 | 0.027973 | 0.052955 | 0.023147 | 0.037196 | 0.017040 | 0.060749 |
| Change at deployment | 0.161720 | −0.002397 | 2/6 | 0 | −0.016837 | 0.020165 | −0.007102 | −0.007522 | −0.031436 | 0.028348 |
| Train and deploy | 0.150165 | 0.009158 | 4/6 | 0 | −0.002885 | 0.019986 | 0.004111 | 0.000219 | −0.000649 | 0.034165 |
| Scratch | 0.130175 | 0.029148 | 6/6 | 0 | 0.013290 | 0.049023 | 0.016700 | 0.027756 | 0.008282 | 0.059839 |
| Local frozen | 0.159323 | — | — | — | — | — | — | — | — | — |
| Last value | 0.184394 | −0.025071 | 1/6 | 0 | −0.039571 | −0.004767 | −0.038309 | −0.026247 | −0.045654 | 0.004122 |
| Linear fit | 0.165081 | −0.005758 | 2/6 | 0 | −0.020257 | 0.014546 | −0.018996 | −0.006934 | −0.026341 | 0.023436 |

### Tanks · 8 s vs. linear fit

Water level RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.122813 | 0.042267 | 6/6 | 0 | 0.048230 | 0.038409 | 0.042143 | 0.044130 | 0.043380 | 0.037313 |
| Change at deployment | 0.161720 | 0.003360 | 4/6 | 0 | 0.003420 | 0.005619 | 0.011894 | −0.000588 | −0.005096 | 0.004912 |
| Train and deploy | 0.150165 | 0.014915 | 6/6 | 0 | 0.017372 | 0.005440 | 0.023107 | 0.007152 | 0.025692 | 0.010729 |
| Scratch | 0.130175 | 0.034906 | 6/6 | 0 | 0.033547 | 0.034477 | 0.035696 | 0.034690 | 0.034622 | 0.036403 |
| Local frozen | 0.159323 | 0.005758 | 4/6 | 0 | 0.020257 | −0.014546 | 0.018996 | 0.006934 | 0.026341 | −0.023436 |
| Last value | 0.184394 | −0.019313 | 0/6 | 0 | −0.019313 | −0.019313 | −0.019313 | −0.019313 | −0.019313 | −0.019313 |
| Linear fit | 0.165081 | — | — | — | — | — | — | — | — | — |

### Motor · 400 ms vs. original units

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.922245 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 1.230629 | −0.308384 | 0/6 | 0 | −0.264113 | −0.345794 | −0.282320 | −0.264958 | −0.420172 | −0.272947 |
| Train and deploy | 1.564290 | −0.642045 | 0/6 | 0 | −0.745590 | −0.550228 | −0.651455 | −0.496919 | −0.629594 | −0.778482 |
| Scratch | 1.074398 | −0.152153 | 0/6 | 0 | −0.172072 | −0.129704 | −0.178560 | −0.100847 | −0.144970 | −0.186766 |
| Local frozen | 1.691768 | −0.769523 | 0/6 | 0 | −0.809042 | −0.516493 | −1.012788 | −0.724872 | −0.774999 | −0.778941 |
| Last value | 0.920516 | 0.001729 | 3/6 | 0 | −0.005657 | −0.010927 | −0.006956 | 0.024007 | 0.006970 | 0.002938 |
| Linear fit | 1.629811 | −0.707566 | 0/6 | 0 | −0.714952 | −0.720222 | −0.716252 | −0.685288 | −0.702325 | −0.706357 |

### Motor · 400 ms vs. change at deployment

Speed RMSE. Lower is better. The reference is **Change at deployment**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.922245 | 0.308384 | 6/6 | 0 | 0.264113 | 0.345794 | 0.282320 | 0.264958 | 0.420172 | 0.272947 |
| Change at deployment | 1.230629 | — | — | — | — | — | — | — | — | — |
| Train and deploy | 1.564290 | −0.333661 | 0/6 | 0 | −0.481477 | −0.204434 | −0.369135 | −0.231960 | −0.209422 | −0.505535 |
| Scratch | 1.074398 | 0.156231 | 6/6 | 0 | 0.092041 | 0.216090 | 0.103760 | 0.164111 | 0.275201 | 0.086181 |
| Local frozen | 1.691768 | −0.461138 | 0/6 | 0 | −0.544928 | −0.170699 | −0.730468 | −0.459914 | −0.354827 | −0.505994 |
| Last value | 0.920516 | 0.310113 | 6/6 | 0 | 0.258457 | 0.334867 | 0.275363 | 0.288966 | 0.427141 | 0.275885 |
| Linear fit | 1.629811 | −0.399182 | 0/6 | 0 | −0.450838 | −0.374428 | −0.433932 | −0.420330 | −0.282154 | −0.433410 |

### Motor · 400 ms vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.922245 | 0.152153 | 6/6 | 0 | 0.172072 | 0.129704 | 0.178560 | 0.100847 | 0.144970 | 0.186766 |
| Change at deployment | 1.230629 | −0.156231 | 0/6 | 0 | −0.092041 | −0.216090 | −0.103760 | −0.164111 | −0.275201 | −0.086181 |
| Train and deploy | 1.564290 | −0.489891 | 0/6 | 0 | −0.573518 | −0.420524 | −0.472894 | −0.396072 | −0.484624 | −0.591717 |
| Scratch | 1.074398 | — | — | — | — | — | — | — | — | — |
| Local frozen | 1.691768 | −0.617369 | 0/6 | 0 | −0.636969 | −0.386790 | −0.834228 | −0.624025 | −0.630028 | −0.592176 |
| Last value | 0.920516 | 0.153882 | 6/6 | 0 | 0.166416 | 0.118777 | 0.171604 | 0.124854 | 0.151940 | 0.189704 |
| Linear fit | 1.629811 | −0.555413 | 0/6 | 0 | −0.542879 | −0.590518 | −0.537691 | −0.584441 | −0.557355 | −0.519591 |

### Motor · 400 ms vs. last value

Speed RMSE. Lower is better. The reference is **Last value**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.922245 | −0.001729 | 3/6 | 0 | 0.005657 | 0.010927 | 0.006956 | −0.024007 | −0.006970 | −0.002938 |
| Change at deployment | 1.230629 | −0.310113 | 0/6 | 0 | −0.258457 | −0.334867 | −0.275363 | −0.288966 | −0.427141 | −0.275885 |
| Train and deploy | 1.564290 | −0.643774 | 0/6 | 0 | −0.739933 | −0.539301 | −0.644498 | −0.520926 | −0.636564 | −0.781421 |
| Scratch | 1.074398 | −0.153882 | 0/6 | 0 | −0.166416 | −0.118777 | −0.171604 | −0.124854 | −0.151940 | −0.189704 |
| Local frozen | 1.691768 | −0.771252 | 0/6 | 0 | −0.803385 | −0.505567 | −1.005832 | −0.748880 | −0.781968 | −0.781879 |
| Last value | 0.920516 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.629811 | −0.709295 | 0/6 | 0 | −0.709295 | −0.709295 | −0.709295 | −0.709295 | −0.709295 | −0.709295 |

### Motor · 400 ms vs. local frozen

Speed RMSE. Lower is better. The reference is **Local frozen**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.922245 | 0.769523 | 6/6 | 0 | 0.809042 | 0.516493 | 1.012788 | 0.724872 | 0.774999 | 0.778941 |
| Change at deployment | 1.230629 | 0.461138 | 6/6 | 0 | 0.544928 | 0.170699 | 0.730468 | 0.459914 | 0.354827 | 0.505994 |
| Train and deploy | 1.564290 | 0.127478 | 5/6 | 0 | 0.063452 | −0.033735 | 0.361334 | 0.227954 | 0.145405 | 0.000459 |
| Scratch | 1.074398 | 0.617369 | 6/6 | 0 | 0.636969 | 0.386790 | 0.834228 | 0.624025 | 0.630028 | 0.592176 |
| Local frozen | 1.691768 | — | — | — | — | — | — | — | — | — |
| Last value | 0.920516 | 0.771252 | 6/6 | 0 | 0.803385 | 0.505567 | 1.005832 | 0.748880 | 0.781968 | 0.781879 |
| Linear fit | 1.629811 | 0.061957 | 5/6 | 0 | 0.094090 | −0.203728 | 0.296537 | 0.039584 | 0.072673 | 0.072584 |

### Motor · 400 ms vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.922245 | 0.707566 | 6/6 | 0 | 0.714952 | 0.720222 | 0.716252 | 0.685288 | 0.702325 | 0.706357 |
| Change at deployment | 1.230629 | 0.399182 | 6/6 | 0 | 0.450838 | 0.374428 | 0.433932 | 0.420330 | 0.282154 | 0.433410 |
| Train and deploy | 1.564290 | 0.065521 | 4/6 | 0 | −0.030638 | 0.169994 | 0.064797 | 0.188369 | 0.072731 | −0.072125 |
| Scratch | 1.074398 | 0.555413 | 6/6 | 0 | 0.542879 | 0.590518 | 0.537691 | 0.584441 | 0.557355 | 0.519591 |
| Local frozen | 1.691768 | −0.061957 | 1/6 | 0 | −0.094090 | 0.203728 | −0.296537 | −0.039584 | −0.072673 | −0.072584 |
| Last value | 0.920516 | 0.709295 | 6/6 | 0 | 0.709295 | 0.709295 | 0.709295 | 0.709295 | 0.709295 | 0.709295 |
| Linear fit | 1.629811 | — | — | — | — | — | — | — | — | — |

### Tanks · 16 s vs. original units

Water level RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.278993 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.390802 | −0.111808 | 0/6 | 0 | −0.128354 | −0.091212 | −0.089778 | −0.127458 | −0.145202 | −0.088846 |
| Train and deploy | 0.363212 | −0.084218 | 0/6 | 0 | −0.099499 | −0.120336 | −0.048869 | −0.128180 | −0.044121 | −0.064304 |
| Scratch | 0.283897 | −0.004904 | 2/6 | 0 | −0.027059 | 0.009574 | −0.001300 | −0.017182 | −0.004792 | 0.011336 |
| Local frozen | 0.370210 | −0.091217 | 1/6 | 0 | −0.035646 | −0.131598 | −0.026065 | −0.065601 | 0.012923 | −0.301315 |
| Last value | 0.357261 | −0.078268 | 0/6 | 0 | −0.098422 | −0.065190 | −0.075261 | −0.091823 | −0.072887 | −0.066022 |
| Linear fit | 0.427761 | −0.148767 | 0/6 | 0 | −0.168922 | −0.135690 | −0.145761 | −0.162323 | −0.143387 | −0.136522 |

### Tanks · 16 s vs. change at deployment

Water level RMSE. Lower is better. The reference is **Change at deployment**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.278993 | 0.111808 | 6/6 | 0 | 0.128354 | 0.091212 | 0.089778 | 0.127458 | 0.145202 | 0.088846 |
| Change at deployment | 0.390802 | — | — | — | — | — | — | — | — | — |
| Train and deploy | 0.363212 | 0.027590 | 4/6 | 0 | 0.028855 | −0.029124 | 0.040909 | −0.000722 | 0.101081 | 0.024542 |
| Scratch | 0.283897 | 0.106905 | 6/6 | 0 | 0.101296 | 0.100786 | 0.088478 | 0.110276 | 0.140410 | 0.100183 |
| Local frozen | 0.370210 | 0.020591 | 4/6 | 0 | 0.092708 | −0.040386 | 0.063713 | 0.061857 | 0.158125 | −0.212468 |
| Last value | 0.357261 | 0.033541 | 6/6 | 0 | 0.029932 | 0.026022 | 0.014517 | 0.035635 | 0.072315 | 0.022825 |
| Linear fit | 0.427761 | −0.036959 | 1/6 | 0 | −0.040568 | −0.044478 | −0.055983 | −0.034865 | 0.001815 | −0.047675 |

### Tanks · 16 s vs. scratch

Water level RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.278993 | 0.004904 | 4/6 | 0 | 0.027059 | −0.009574 | 0.001300 | 0.017182 | 0.004792 | −0.011336 |
| Change at deployment | 0.390802 | −0.106905 | 0/6 | 0 | −0.101296 | −0.100786 | −0.088478 | −0.110276 | −0.140410 | −0.100183 |
| Train and deploy | 0.363212 | −0.079315 | 0/6 | 0 | −0.072440 | −0.129910 | −0.047569 | −0.110998 | −0.039329 | −0.075640 |
| Scratch | 0.283897 | — | — | — | — | — | — | — | — | — |
| Local frozen | 0.370210 | −0.086313 | 1/6 | 0 | −0.008588 | −0.141172 | −0.024766 | −0.048419 | 0.017715 | −0.312651 |
| Last value | 0.357261 | −0.073364 | 0/6 | 0 | −0.071363 | −0.074764 | −0.073961 | −0.074642 | −0.068095 | −0.077358 |
| Linear fit | 0.427761 | −0.143864 | 0/6 | 0 | −0.141863 | −0.145264 | −0.144461 | −0.145141 | −0.138595 | −0.147858 |

### Tanks · 16 s vs. last value

Water level RMSE. Lower is better. The reference is **Last value**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.278993 | 0.078268 | 6/6 | 0 | 0.098422 | 0.065190 | 0.075261 | 0.091823 | 0.072887 | 0.066022 |
| Change at deployment | 0.390802 | −0.033541 | 0/6 | 0 | −0.029932 | −0.026022 | −0.014517 | −0.035635 | −0.072315 | −0.022825 |
| Train and deploy | 0.363212 | −0.005951 | 3/6 | 0 | −0.001077 | −0.055146 | 0.026392 | −0.036357 | 0.028766 | 0.001718 |
| Scratch | 0.283897 | 0.073364 | 6/6 | 0 | 0.071363 | 0.074764 | 0.073961 | 0.074642 | 0.068095 | 0.077358 |
| Local frozen | 0.370210 | −0.012949 | 4/6 | 0 | 0.062776 | −0.066408 | 0.049196 | 0.026223 | 0.085810 | −0.235293 |
| Last value | 0.357261 | — | — | — | — | — | — | — | — | — |
| Linear fit | 0.427761 | −0.070500 | 0/6 | 0 | −0.070500 | −0.070500 | −0.070500 | −0.070500 | −0.070500 | −0.070500 |

### Tanks · 16 s vs. local frozen

Water level RMSE. Lower is better. The reference is **Local frozen**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.278993 | 0.091217 | 5/6 | 0 | 0.035646 | 0.131598 | 0.026065 | 0.065601 | −0.012923 | 0.301315 |
| Change at deployment | 0.390802 | −0.020591 | 2/6 | 0 | −0.092708 | 0.040386 | −0.063713 | −0.061857 | −0.158125 | 0.212468 |
| Train and deploy | 0.363212 | 0.006999 | 2/6 | 0 | −0.063853 | 0.011262 | −0.022804 | −0.062579 | −0.057044 | 0.237011 |
| Scratch | 0.283897 | 0.086313 | 5/6 | 0 | 0.008588 | 0.141172 | 0.024766 | 0.048419 | −0.017715 | 0.312651 |
| Local frozen | 0.370210 | — | — | — | — | — | — | — | — | — |
| Last value | 0.357261 | 0.012949 | 2/6 | 0 | −0.062776 | 0.066408 | −0.049196 | −0.026223 | −0.085810 | 0.235293 |
| Linear fit | 0.427761 | −0.057550 | 1/6 | 0 | −0.133276 | −0.004092 | −0.119696 | −0.096722 | −0.156310 | 0.164793 |

### Tanks · 16 s vs. linear fit

Water level RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.278993 | 0.148767 | 6/6 | 0 | 0.168922 | 0.135690 | 0.145761 | 0.162323 | 0.143387 | 0.136522 |
| Change at deployment | 0.390802 | 0.036959 | 5/6 | 0 | 0.040568 | 0.044478 | 0.055983 | 0.034865 | −0.001815 | 0.047675 |
| Train and deploy | 0.363212 | 0.064549 | 6/6 | 0 | 0.069423 | 0.015354 | 0.096892 | 0.034143 | 0.099266 | 0.072218 |
| Scratch | 0.283897 | 0.143864 | 6/6 | 0 | 0.141863 | 0.145264 | 0.144461 | 0.145141 | 0.138595 | 0.147858 |
| Local frozen | 0.370210 | 0.057550 | 5/6 | 0 | 0.133276 | 0.004092 | 0.119696 | 0.096722 | 0.156310 | −0.164793 |
| Last value | 0.357261 | 0.070500 | 6/6 | 0 | 0.070500 | 0.070500 | 0.070500 | 0.070500 | 0.070500 | 0.070500 |
| Linear fit | 0.427761 | — | — | — | — | — | — | — | — | — |

### Motor · record 1 · 100 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 1.022061 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 1.102491 | −0.080430 | 0/6 | 0 | −0.068189 | −0.054026 | −0.113967 | −0.100648 | −0.069458 | −0.076292 |
| Train and deploy | 1.435074 | −0.413013 | 0/6 | 0 | −0.356975 | −0.388060 | −0.473322 | −0.394233 | −0.483492 | −0.381997 |
| Scratch | 1.077898 | −0.055838 | 0/6 | 0 | −0.068143 | −0.054723 | −0.083213 | −0.020426 | −0.045502 | −0.063019 |
| Local frozen | 1.938511 | −0.916450 | 0/6 | 0 | −0.896206 | −0.817591 | −1.055213 | −1.007672 | −1.014829 | −0.707191 |
| Last value | 1.020198 | 0.001863 | 3/6 | 0 | 0.002543 | −0.001247 | 0.002037 | 0.020810 | −0.006867 | −0.006101 |
| Linear fit | 1.496578 | −0.474517 | 0/6 | 0 | −0.473837 | −0.477627 | −0.474343 | −0.455570 | −0.483247 | −0.482481 |

### Motor · record 1 · 200 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.912868 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.995381 | −0.082513 | 0/6 | 0 | −0.078979 | −0.105592 | −0.079338 | −0.052386 | −0.097127 | −0.081655 |
| Train and deploy | 1.306938 | −0.394069 | 0/6 | 0 | −0.365569 | −0.365464 | −0.407894 | −0.326378 | −0.508341 | −0.390770 |
| Scratch | 1.001594 | −0.088726 | 0/6 | 0 | −0.099759 | −0.091153 | −0.099150 | −0.051572 | −0.083733 | −0.106989 |
| Local frozen | 1.813477 | −0.900609 | 0/6 | 0 | −0.841629 | −0.717302 | −0.974278 | −1.136304 | −1.031379 | −0.702760 |
| Last value | 0.918597 | −0.005729 | 2/6 | 0 | −0.013396 | −0.019758 | −0.009181 | 0.010580 | 0.000897 | −0.003514 |
| Linear fit | 1.475658 | −0.562790 | 0/6 | 0 | −0.570457 | −0.576819 | −0.566242 | −0.546481 | −0.556164 | −0.560575 |

### Motor · record 1 · 400 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.894820 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 1.202923 | −0.308103 | 0/6 | 0 | −0.310763 | −0.336278 | −0.276604 | −0.228570 | −0.423335 | −0.273070 |
| Train and deploy | 1.504905 | −0.610085 | 0/6 | 0 | −0.618750 | −0.594303 | −0.625020 | −0.486563 | −0.707124 | −0.628748 |
| Scratch | 1.121445 | −0.226625 | 0/6 | 0 | −0.253798 | −0.218902 | −0.220242 | −0.166484 | −0.227501 | −0.272821 |
| Local frozen | 1.555846 | −0.661026 | 0/6 | 0 | −0.558460 | −0.355944 | −0.761269 | −0.868166 | −0.700259 | −0.722055 |
| Last value | 0.911530 | −0.016710 | 1/6 | 0 | −0.045645 | −0.031893 | −0.002015 | 0.001904 | −0.001147 | −0.021463 |
| Linear fit | 1.804639 | −0.909819 | 0/6 | 0 | −0.938755 | −0.925003 | −0.895125 | −0.891205 | −0.894256 | −0.914572 |

### Motor · record 2 · 100 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 1.857030 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 2.160652 | −0.303622 | 0/6 | 0 | −0.277445 | −0.282974 | −0.299237 | −0.312187 | −0.309369 | −0.340519 |
| Train and deploy | 2.804702 | −0.947673 | 0/6 | 0 | −0.794204 | −0.846530 | −1.084139 | −0.998340 | −1.072673 | −0.890148 |
| Scratch | 1.954538 | −0.097508 | 0/6 | 0 | −0.106621 | −0.080565 | −0.158037 | −0.038590 | −0.071500 | −0.129735 |
| Local frozen | 3.633633 | −1.776603 | 0/6 | 0 | −1.638097 | −1.539518 | −2.055891 | −2.002145 | −2.036028 | −1.387938 |
| Last value | 1.816620 | 0.040410 | 6/6 | 0 | 0.047150 | 0.043521 | 0.039828 | 0.058169 | 0.031128 | 0.022662 |
| Linear fit | 2.856376 | −0.999347 | 0/6 | 0 | −0.992606 | −0.996236 | −0.999928 | −0.981587 | −1.008628 | −1.017094 |

### Motor · record 2 · 200 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 1.680191 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 2.100593 | −0.420401 | 0/6 | 0 | −0.342987 | −0.519537 | −0.350771 | −0.334031 | −0.546555 | −0.428528 |
| Train and deploy | 2.696112 | −1.015920 | 0/6 | 0 | −0.981227 | −0.903419 | −1.055392 | −0.864828 | −1.252188 | −1.038468 |
| Scratch | 1.835720 | −0.155529 | 0/6 | 0 | −0.161835 | −0.112688 | −0.206587 | −0.114452 | −0.141590 | −0.196022 |
| Local frozen | 3.705955 | −2.025763 | 0/6 | 0 | −1.884528 | −1.667812 | −2.274956 | −2.291054 | −2.454366 | −1.581863 |
| Last value | 1.664585 | 0.015607 | 6/6 | 0 | 0.014442 | 0.021690 | 0.008490 | 0.013675 | 0.016313 | 0.019030 |
| Linear fit | 2.981101 | −1.300910 | 0/6 | 0 | −1.302074 | −1.294826 | −1.308026 | −1.302842 | −1.300203 | −1.297486 |

### Motor · record 2 · 400 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 1.721390 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 2.542682 | −0.821292 | 0/6 | 0 | −0.621601 | −1.041514 | −0.721897 | −0.745842 | −1.102585 | −0.694314 |
| Train and deploy | 3.208947 | −1.487558 | 0/6 | 0 | −1.866355 | −1.488283 | −1.371724 | −1.187305 | −1.324682 | −1.686997 |
| Scratch | 2.046155 | −0.324766 | 0/6 | 0 | −0.348684 | −0.234491 | −0.405360 | −0.232312 | −0.288816 | −0.438930 |
| Local frozen | 3.851421 | −2.130031 | 0/6 | 0 | −2.272019 | −1.882189 | −2.493135 | −1.888084 | −2.181156 | −2.063604 |
| Last value | 1.683519 | 0.037870 | 6/6 | 0 | 0.036902 | 0.024156 | 0.027713 | 0.079696 | 0.054783 | 0.003971 |
| Linear fit | 4.079608 | −2.358219 | 0/6 | 0 | −2.359186 | −2.371933 | −2.368376 | −2.316393 | −2.341305 | −2.392118 |

### Motor · record 3 · 100 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.379718 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.414432 | −0.034714 | 0/6 | 0 | −0.027905 | −0.018624 | −0.046360 | −0.061083 | −0.033177 | −0.021134 |
| Train and deploy | 0.481770 | −0.102052 | 0/6 | 0 | −0.085964 | −0.069127 | −0.129340 | −0.109442 | −0.150875 | −0.067564 |
| Scratch | 0.419542 | −0.039825 | 0/6 | 0 | −0.041893 | −0.034739 | −0.046266 | −0.035943 | −0.040113 | −0.039993 |
| Local frozen | 0.732565 | −0.352847 | 0/6 | 0 | −0.363915 | −0.306403 | −0.410799 | −0.358640 | −0.416334 | −0.260992 |
| Last value | 0.418304 | −0.038586 | 0/6 | 0 | −0.037193 | −0.038383 | −0.030626 | −0.039021 | −0.046535 | −0.039761 |
| Linear fit | 0.477795 | −0.098077 | 0/6 | 0 | −0.096683 | −0.097874 | −0.090116 | −0.098512 | −0.106025 | −0.099252 |

### Motor · record 3 · 200 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.318592 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.352625 | −0.034033 | 0/6 | 0 | −0.032444 | −0.025051 | −0.042515 | −0.040311 | −0.049238 | −0.014637 |
| Train and deploy | 0.376717 | −0.058125 | 0/6 | 0 | −0.059972 | −0.062959 | −0.052649 | −0.061865 | −0.097498 | −0.013806 |
| Scratch | 0.353032 | −0.034440 | 0/6 | 0 | −0.033793 | −0.033544 | −0.029188 | −0.028817 | −0.057302 | −0.023999 |
| Local frozen | 0.552101 | −0.233509 | 0/6 | 0 | −0.259855 | −0.164839 | −0.258876 | −0.263214 | −0.300274 | −0.153997 |
| Last value | 0.330339 | −0.011747 | 1/6 | 0 | −0.011373 | −0.012972 | −0.005593 | −0.017412 | −0.026494 | 0.003360 |
| Linear fit | 0.485812 | −0.167220 | 0/6 | 0 | −0.166846 | −0.168444 | −0.161065 | −0.172884 | −0.181967 | −0.152113 |

### Motor · record 3 · 400 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.306691 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.433325 | −0.126634 | 0/6 | 0 | −0.151898 | −0.120446 | −0.118828 | −0.134049 | −0.144761 | −0.089820 |
| Train and deploy | 0.405629 | −0.098938 | 0/6 | 0 | −0.105998 | −0.119050 | −0.108378 | −0.118620 | −0.129045 | −0.012538 |
| Scratch | 0.413059 | −0.106367 | 0/6 | 0 | −0.112076 | −0.116818 | −0.103520 | −0.091324 | −0.104687 | −0.109779 |
| Local frozen | 0.417534 | −0.110843 | 0/6 | 0 | −0.061269 | −0.035808 | −0.064591 | −0.175096 | −0.214089 | −0.114206 |
| Last value | 0.344184 | −0.037493 | 0/6 | 0 | −0.041901 | −0.063363 | −0.032065 | −0.041249 | −0.023000 | −0.023378 |
| Linear fit | 0.505375 | −0.198684 | 0/6 | 0 | −0.203092 | −0.224554 | −0.193256 | −0.202440 | −0.184191 | −0.184570 |

### Motor · record 11 · 100 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.363710 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.397625 | −0.033915 | 0/6 | 0 | −0.041548 | −0.013314 | −0.037507 | −0.030008 | −0.038373 | −0.042739 |
| Train and deploy | 0.436448 | −0.072738 | 0/6 | 0 | −0.060839 | −0.076024 | −0.106060 | −0.049848 | −0.078733 | −0.064925 |
| Scratch | 0.361969 | 0.001741 | 2/6 | 0 | −0.002173 | 0.012384 | −0.000973 | −0.004836 | 0.006974 | −0.000928 |
| Local frozen | 0.537098 | −0.173388 | 0/6 | 0 | −0.132030 | −0.187202 | −0.225725 | −0.192832 | −0.169897 | −0.132642 |
| Last value | 0.348806 | 0.014904 | 6/6 | 0 | 0.012197 | 0.023013 | 0.014530 | 0.008207 | 0.016828 | 0.014649 |
| Linear fit | 0.435777 | −0.072067 | 0/6 | 0 | −0.074774 | −0.063958 | −0.072441 | −0.078764 | −0.070143 | −0.072322 |

### Motor · record 11 · 200 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.479612 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.521918 | −0.042306 | 0/6 | 0 | −0.053190 | −0.011673 | −0.029512 | −0.031974 | −0.073989 | −0.053499 |
| Train and deploy | 0.586480 | −0.106868 | 0/6 | 0 | −0.128024 | −0.082319 | −0.146720 | −0.028559 | −0.127033 | −0.128555 |
| Scratch | 0.478223 | 0.001388 | 3/6 | 0 | −0.003391 | 0.012319 | −0.006354 | 0.003960 | 0.003005 | −0.001208 |
| Local frozen | 0.749241 | −0.269629 | 0/6 | 0 | −0.235555 | −0.261164 | −0.364314 | −0.305574 | −0.244234 | −0.206932 |
| Last value | 0.455747 | 0.023865 | 6/6 | 0 | 0.019643 | 0.027230 | 0.016566 | 0.027540 | 0.019059 | 0.033152 |
| Linear fit | 0.561979 | −0.082367 | 0/6 | 0 | −0.086590 | −0.079002 | −0.089666 | −0.078692 | −0.087173 | −0.073080 |

### Motor · record 11 · 400 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.638439 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.736517 | −0.098078 | 0/6 | 0 | −0.075979 | −0.071929 | −0.107242 | −0.087771 | −0.118757 | −0.126787 |
| Train and deploy | 0.916850 | −0.278411 | 0/6 | 0 | −0.317629 | −0.226164 | −0.322777 | −0.129974 | −0.270538 | −0.403383 |
| Scratch | 0.640484 | −0.002044 | 2/6 | 0 | −0.003620 | 0.008240 | −0.022663 | 0.020384 | −0.001430 | −0.013175 |
| Local frozen | 0.975280 | −0.336841 | 0/6 | 0 | −0.352152 | −0.196408 | −0.634162 | −0.224495 | −0.253201 | −0.360628 |
| Last value | 0.603361 | 0.035078 | 6/6 | 0 | 0.031856 | 0.034817 | 0.007978 | 0.057026 | 0.030286 | 0.048508 |
| Linear fit | 0.699035 | −0.060596 | 0/6 | 0 | −0.063818 | −0.060858 | −0.087697 | −0.038649 | −0.065388 | −0.047166 |

### Motor · record 12 · 100 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.557643 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.634881 | −0.077238 | 0/6 | 0 | −0.089362 | −0.067308 | −0.050818 | −0.067342 | −0.092756 | −0.095843 |
| Train and deploy | 0.709696 | −0.152053 | 0/6 | 0 | −0.148963 | −0.119981 | −0.176944 | −0.132024 | −0.180908 | −0.153500 |
| Scratch | 0.585473 | −0.027830 | 0/6 | 0 | −0.033300 | −0.018620 | −0.035081 | −0.026423 | −0.029782 | −0.023774 |
| Local frozen | 0.882206 | −0.324563 | 0/6 | 0 | −0.338792 | −0.289790 | −0.373272 | −0.355411 | −0.333970 | −0.256146 |
| Last value | 0.566292 | −0.008650 | 1/6 | 0 | −0.007169 | 0.001269 | −0.015189 | −0.016228 | −0.009050 | −0.005532 |
| Linear fit | 0.466171 | 0.091471 | 6/6 | 0 | 0.092952 | 0.101391 | 0.084932 | 0.083894 | 0.091071 | 0.094589 |

### Motor · record 12 · 200 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 0.747309 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 0.844285 | −0.096975 | 0/6 | 0 | −0.128234 | −0.089050 | −0.069165 | −0.049122 | −0.133401 | −0.112881 |
| Train and deploy | 0.982808 | −0.235499 | 0/6 | 0 | −0.253026 | −0.111269 | −0.284081 | −0.192609 | −0.268450 | −0.303558 |
| Scratch | 0.813246 | −0.065936 | 0/6 | 0 | −0.088830 | −0.038416 | −0.084317 | −0.057097 | −0.071646 | −0.055313 |
| Local frozen | 1.207603 | −0.460293 | 0/6 | 0 | −0.498226 | −0.293499 | −0.634881 | −0.525367 | −0.447682 | −0.362105 |
| Last value | 0.750769 | −0.003460 | 2/6 | 0 | −0.010224 | 0.013488 | −0.013653 | −0.007618 | −0.010746 | 0.007993 |
| Linear fit | 0.739954 | 0.007355 | 5/6 | 0 | 0.000591 | 0.024303 | −0.002839 | 0.003196 | 0.000069 | 0.018808 |

### Motor · record 12 · 400 ms

Speed RMSE. Lower is better. The reference is **Original units**.

| Method | Mean | Gain | Wins | Ties | 290 | 291 | 292 | 293 | 294 | 295 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original units | 1.049885 | — | — | — | — | — | — | — | — | — |
| Change at deployment | 1.237699 | −0.187814 | 0/6 | 0 | −0.160326 | −0.158803 | −0.187030 | −0.128560 | −0.311420 | −0.180746 |
| Train and deploy | 1.785117 | −0.735232 | 0/6 | 0 | −0.819218 | −0.323341 | −0.829374 | −0.562132 | −0.716581 | −1.160746 |
| Scratch | 1.150849 | −0.100964 | 0/6 | 0 | −0.142183 | −0.086547 | −0.141016 | −0.034500 | −0.102417 | −0.099123 |
| Local frozen | 1.658756 | −0.608872 | 0/6 | 0 | −0.801308 | −0.112117 | −1.110784 | −0.468520 | −0.526288 | −0.634214 |
| Last value | 1.059984 | −0.010100 | 2/6 | 0 | −0.009495 | −0.018349 | −0.036392 | 0.022659 | −0.026074 | 0.007053 |
| Linear fit | 1.060397 | −0.010512 | 2/6 | 0 | −0.009907 | −0.018762 | −0.036804 | 0.022247 | −0.026487 | 0.006640 |

## Can varied rewards teach a new objective?

More varied training reduced reward prediction error on the new ring goal in all six fits. It did not consistently improve the chosen actions and cost reward on the original goal.

The same 4,058 weights saw identical simulated motion. In one condition half the trajectories got new rewards from random smooth functions. Both versions first saw the ring goal at evaluation. To separate inference from action selection we also scored identical exploratory readings with eight or zero labeled outcomes. See the [design](reward-space.md) and [raw trials](./data/reward-space.json).

Counts across individual paired body visits. First change is the average decision number among visits that diverged. The comparison tables below first average the four families per seed.

| Model | Visits | Any change | Plans | Changed plans | First change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original rewards | 96 | 96 | 15680 | 14147 | 10.687500 |
| Diverse rewards | 96 | 96 | 15680 | 14002 | 11.500000 |

### Ring · absolute control

Last ten seconds. Higher is better. The reference is **Original rewards**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards | 0.321604 | — | — | — | — | — | — | — | — | — |
| Diverse rewards | 0.332536 | 0.010933 | 13/24 | 0 | −0.021401 | −0.014950 | 0.015087 | 0.068196 | 0.031986 | −0.013322 |

### Ring · response to feedback

Change in reward. Higher is better. The reference is **Original rewards**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards | 0.422484 | — | — | — | — | — | — | — | — | — |
| Diverse rewards | 0.394050 | −0.028434 | 9/24 | 0 | −0.114765 | 0.029021 | 0.004665 | 0.029493 | 0.009970 | −0.128988 |

### Center · absolute control

Last ten seconds. Higher is better. The reference is **Original rewards**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards | 0.531382 | — | — | — | — | — | — | — | — | — |
| Diverse rewards | 0.475184 | −0.056198 | 6/24 | 0 | −0.120049 | −0.099917 | −0.049738 | 0.048356 | −0.022552 | −0.093290 |

### Center · response to feedback

Change in reward. Higher is better. The reference is **Original rewards**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards | 0.595822 | — | — | — | — | — | — | — | — | — |
| Diverse rewards | 0.555055 | −0.040767 | 9/24 | 0 | −0.092307 | −0.108377 | −0.019917 | 0.082224 | −0.034547 | −0.071680 |

### Original rewards · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.321604 | 0.422484 | 22/24 | 0 | 0.411665 | 0.438942 | 0.295354 | 0.500243 | 0.509481 | 0.379218 |
| Center feedback | −0.100880 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.519046 | −0.418166 | 2/24 | 0 | −0.600750 | −0.320879 | −0.281121 | −0.431211 | −0.465116 | −0.409921 |
| Random commands | −0.439835 | −0.338955 | 2/24 | 0 | −0.417416 | −0.349789 | −0.301109 | −0.386187 | −0.209131 | −0.370096 |

### Original rewards · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.321604 | 0.840650 | 23/24 | 0 | 1.012415 | 0.759821 | 0.576475 | 0.931454 | 0.974597 | 0.789139 |
| Center feedback | −0.100880 | 0.418166 | 22/24 | 0 | 0.600750 | 0.320879 | 0.281121 | 0.431211 | 0.465116 | 0.409921 |
| No motor input | −0.519046 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.439835 | 0.079212 | 17/24 | 0 | 0.183333 | −0.028910 | −0.019988 | 0.045024 | 0.255986 | 0.039825 |

### Original rewards · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.321604 | 0.761439 | 24/24 | 0 | 0.829082 | 0.788731 | 0.596463 | 0.886430 | 0.718612 | 0.749314 |
| Center feedback | −0.100880 | 0.338955 | 22/24 | 0 | 0.417416 | 0.349789 | 0.301109 | 0.386187 | 0.209131 | 0.370096 |
| No motor input | −0.519046 | −0.079212 | 7/24 | 0 | −0.183333 | 0.028910 | 0.019988 | −0.045024 | −0.255986 | −0.039825 |
| Random commands | −0.439835 | — | — | — | — | — | — | — | — | — |

### Original rewards · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.299236 | 0.392018 | 23/24 | 0 | 0.415702 | 0.402584 | 0.293481 | 0.450007 | 0.475485 | 0.314851 |
| Center feedback | −0.092783 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.394183 | −0.301400 | 3/24 | 0 | −0.464151 | −0.276873 | −0.156880 | −0.286322 | −0.281921 | −0.342255 |
| Random commands | −0.376780 | −0.283997 | 2/24 | 0 | −0.317621 | −0.398505 | −0.183357 | −0.311228 | −0.144419 | −0.348852 |

### Original rewards · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.064440 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.531382 | 0.595822 | 24/24 | 0 | 0.643880 | 0.661927 | 0.479997 | 0.538425 | 0.694197 | 0.556507 |
| No motor input | −0.594406 | −0.529966 | 0/24 | 0 | −0.601243 | −0.559208 | −0.382849 | −0.639941 | −0.550159 | −0.446395 |
| Random commands | −0.527537 | −0.463097 | 0/24 | 0 | −0.498325 | −0.469907 | −0.301567 | −0.564767 | −0.465508 | −0.478511 |

### Original rewards · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.068897 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.475056 | 0.543954 | 24/24 | 0 | 0.610119 | 0.584160 | 0.405583 | 0.500429 | 0.635768 | 0.527663 |
| No motor input | −0.501157 | −0.432260 | 1/24 | 0 | −0.525551 | −0.497200 | −0.230614 | −0.521468 | −0.448684 | −0.370043 |
| Random commands | −0.483484 | −0.414586 | 0/24 | 0 | −0.439869 | −0.468068 | −0.282426 | −0.486953 | −0.375917 | −0.434285 |

### Diverse rewards · ring · last 10 seconds vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.332536 | 0.394050 | 22/24 | 0 | 0.296900 | 0.467963 | 0.300020 | 0.529736 | 0.519451 | 0.250230 |
| Center feedback | −0.061514 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.519046 | −0.457533 | 2/24 | 0 | −0.694114 | −0.276908 | −0.291543 | −0.469913 | −0.487132 | −0.525587 |
| Random commands | −0.439835 | −0.378321 | 0/24 | 0 | −0.510780 | −0.305818 | −0.311531 | −0.424889 | −0.231147 | −0.485762 |

### Diverse rewards · ring · last 10 seconds vs. no motor input

Ring score. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.332536 | 0.851583 | 23/24 | 0 | 0.991014 | 0.744871 | 0.591562 | 0.999650 | 1.006583 | 0.775817 |
| Center feedback | −0.061514 | 0.457533 | 22/24 | 0 | 0.694114 | 0.276908 | 0.291543 | 0.469913 | 0.487132 | 0.525587 |
| No motor input | −0.519046 | — | — | — | — | — | — | — | — | — |
| Random commands | −0.439835 | 0.079212 | 17/24 | 0 | 0.183333 | −0.028910 | −0.019988 | 0.045024 | 0.255986 | 0.039825 |

### Diverse rewards · ring · last 10 seconds vs. random commands

Ring score. Higher is better. The reference is **Random commands**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.332536 | 0.772371 | 24/24 | 0 | 0.807681 | 0.773781 | 0.611551 | 0.954626 | 0.750598 | 0.735992 |
| Center feedback | −0.061514 | 0.378321 | 24/24 | 0 | 0.510780 | 0.305818 | 0.311531 | 0.424889 | 0.231147 | 0.485762 |
| No motor input | −0.519046 | −0.079212 | 7/24 | 0 | −0.183333 | 0.028910 | 0.019988 | −0.045024 | −0.255986 | −0.039825 |
| Random commands | −0.439835 | — | — | — | — | — | — | — | — | — |

### Diverse rewards · ring · full visit vs. center feedback

Ring score. Higher is better. The reference is **Center feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | 0.311575 | 0.372086 | 21/24 | 0 | 0.298813 | 0.421221 | 0.303807 | 0.482148 | 0.503787 | 0.222738 |
| Center feedback | −0.060510 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.394183 | −0.333672 | 2/24 | 0 | −0.553452 | −0.253757 | −0.160181 | −0.306320 | −0.305167 | −0.423158 |
| Random commands | −0.376780 | −0.316269 | 2/24 | 0 | −0.406922 | −0.375390 | −0.186658 | −0.331226 | −0.167665 | −0.429755 |

### Diverse rewards · center · last 10 seconds vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.079871 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.475184 | 0.555055 | 24/24 | 0 | 0.551573 | 0.553550 | 0.460080 | 0.620649 | 0.659650 | 0.484827 |
| No motor input | −0.594406 | −0.514535 | 0/24 | 0 | −0.573501 | −0.567668 | −0.353029 | −0.606073 | −0.562155 | −0.424785 |
| Random commands | −0.527537 | −0.447667 | 0/24 | 0 | −0.470583 | −0.478367 | −0.271746 | −0.530900 | −0.477503 | −0.456901 |

### Diverse rewards · center · full visit vs. ring feedback

Center score. Higher is better. The reference is **Ring feedback**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ring feedback | −0.087909 | — | — | — | — | — | — | — | — | — |
| Center feedback | 0.420308 | 0.508218 | 24/24 | 0 | 0.549512 | 0.497162 | 0.401885 | 0.568687 | 0.603585 | 0.428474 |
| No motor input | −0.501157 | −0.413248 | 1/24 | 0 | −0.491885 | −0.500069 | −0.201548 | −0.489115 | −0.451234 | −0.345637 |
| Random commands | −0.483484 | −0.395575 | 0/24 | 0 | −0.406202 | −0.470937 | −0.253360 | −0.454601 | −0.378468 | −0.409879 |

### Ring · all families vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.145948 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.590954 | −0.445006 | 0/24 | 0 | −0.455524 | −0.614125 | −0.309309 | −0.488642 | −0.358058 | −0.444376 |
| Diverse rewards · 8 outcomes | 0.136932 | 0.009016 | 21/24 | 0 | 0.008031 | 0.008008 | 0.007082 | 0.016565 | 0.003630 | 0.010782 |
| Diverse rewards · empty | 0.480923 | −0.334975 | 0/24 | 0 | −0.370034 | −0.484027 | −0.193288 | −0.342500 | −0.306369 | −0.313632 |

### Ring · all families vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.145948 | 0.334975 | 24/24 | 0 | 0.370034 | 0.484027 | 0.193288 | 0.342500 | 0.306369 | 0.313632 |
| Original rewards · empty | 0.590954 | −0.110031 | 0/24 | 0 | −0.085489 | −0.130097 | −0.116020 | −0.146142 | −0.051690 | −0.130744 |
| Diverse rewards · 8 outcomes | 0.136932 | 0.343991 | 24/24 | 0 | 0.378065 | 0.492036 | 0.200370 | 0.359065 | 0.309998 | 0.324414 |
| Diverse rewards · empty | 0.480923 | — | — | — | — | — | — | — | — | — |

### Ring · all families vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.145948 | 0.445006 | 24/24 | 0 | 0.455524 | 0.614125 | 0.309309 | 0.488642 | 0.358058 | 0.444376 |
| Original rewards · empty | 0.590954 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.136932 | 0.454022 | 24/24 | 0 | 0.463555 | 0.622133 | 0.316390 | 0.505207 | 0.361688 | 0.455157 |
| Diverse rewards · empty | 0.480923 | 0.110031 | 24/24 | 0 | 0.085489 | 0.130097 | 0.116020 | 0.146142 | 0.051690 | 0.130744 |

### Ring · slide vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.132633 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.526326 | −0.393693 | 0/24 | 0 | −0.357098 | −0.573057 | −0.243598 | −0.456928 | −0.304501 | −0.426977 |
| Diverse rewards · 8 outcomes | 0.121956 | 0.010677 | 20/24 | 0 | 0.011610 | 0.010695 | 0.006368 | 0.018414 | 0.004033 | 0.012939 |
| Diverse rewards · empty | 0.437672 | −0.305039 | 0/24 | 0 | −0.281024 | −0.461240 | −0.171459 | −0.308967 | −0.340123 | −0.267422 |

### Ring · slide vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.132633 | 0.305039 | 24/24 | 0 | 0.281024 | 0.461240 | 0.171459 | 0.308967 | 0.340123 | 0.267422 |
| Original rewards · empty | 0.526326 | −0.088654 | 4/24 | 0 | −0.076074 | −0.111816 | −0.072139 | −0.147961 | 0.035622 | −0.159554 |
| Diverse rewards · 8 outcomes | 0.121956 | 0.315716 | 24/24 | 0 | 0.292634 | 0.471935 | 0.177826 | 0.327381 | 0.344156 | 0.280362 |
| Diverse rewards · empty | 0.437672 | — | — | — | — | — | — | — | — | — |

### Ring · slide vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.132633 | 0.393693 | 24/24 | 0 | 0.357098 | 0.573057 | 0.243598 | 0.456928 | 0.304501 | 0.426977 |
| Original rewards · empty | 0.526326 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.121956 | 0.404369 | 24/24 | 0 | 0.368708 | 0.583752 | 0.249966 | 0.475341 | 0.308534 | 0.439916 |
| Diverse rewards · empty | 0.437672 | 0.088654 | 20/24 | 0 | 0.076074 | 0.111816 | 0.072139 | 0.147961 | −0.035622 | 0.159554 |

### Ring · lattice vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.067771 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.408589 | −0.340818 | 0/24 | 0 | −0.503202 | −0.548687 | −0.114914 | −0.343748 | −0.153994 | −0.380364 |
| Diverse rewards · 8 outcomes | 0.063175 | 0.004596 | 15/24 | 0 | 0.007045 | 0.004150 | −0.000399 | 0.010081 | −0.002280 | 0.008981 |
| Diverse rewards · empty | 0.383111 | −0.315341 | 0/24 | 0 | −0.428205 | −0.515394 | −0.121729 | −0.302642 | −0.248119 | −0.275954 |

### Ring · lattice vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.067771 | 0.315341 | 24/24 | 0 | 0.428205 | 0.515394 | 0.121729 | 0.302642 | 0.248119 | 0.275954 |
| Original rewards · empty | 0.408589 | −0.025478 | 11/24 | 0 | −0.074997 | −0.033293 | 0.006815 | −0.041106 | 0.094125 | −0.104410 |
| Diverse rewards · 8 outcomes | 0.063175 | 0.319937 | 24/24 | 0 | 0.435250 | 0.519544 | 0.121330 | 0.312723 | 0.245839 | 0.284935 |
| Diverse rewards · empty | 0.383111 | — | — | — | — | — | — | — | — | — |

### Ring · lattice vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.067771 | 0.340818 | 24/24 | 0 | 0.503202 | 0.548687 | 0.114914 | 0.343748 | 0.153994 | 0.380364 |
| Original rewards · empty | 0.408589 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.063175 | 0.345415 | 24/24 | 0 | 0.510247 | 0.552837 | 0.114515 | 0.353829 | 0.151714 | 0.389345 |
| Diverse rewards · empty | 0.383111 | 0.025478 | 13/24 | 0 | 0.074997 | 0.033293 | −0.006815 | 0.041106 | −0.094125 | 0.104410 |

### Ring · rotors vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.195710 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.700992 | −0.505282 | 0/24 | 0 | −0.463075 | −0.529653 | −0.465951 | −0.549792 | −0.480866 | −0.542353 |
| Diverse rewards · 8 outcomes | 0.187901 | 0.007810 | 20/24 | 0 | 0.004565 | 0.003742 | 0.008310 | 0.016978 | 0.002303 | 0.010960 |
| Diverse rewards · empty | 0.546487 | −0.350776 | 0/24 | 0 | −0.380557 | −0.360078 | −0.260621 | −0.389228 | −0.311517 | −0.402657 |

### Ring · rotors vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.195710 | 0.350776 | 24/24 | 0 | 0.380557 | 0.360078 | 0.260621 | 0.389228 | 0.311517 | 0.402657 |
| Original rewards · empty | 0.700992 | −0.154505 | 0/24 | 0 | −0.082518 | −0.169575 | −0.205329 | −0.160564 | −0.169349 | −0.139696 |
| Diverse rewards · 8 outcomes | 0.187901 | 0.358586 | 24/24 | 0 | 0.385122 | 0.363820 | 0.268931 | 0.406206 | 0.313820 | 0.413616 |
| Diverse rewards · empty | 0.546487 | — | — | — | — | — | — | — | — | — |

### Ring · rotors vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.195710 | 0.505282 | 24/24 | 0 | 0.463075 | 0.529653 | 0.465951 | 0.549792 | 0.480866 | 0.542353 |
| Original rewards · empty | 0.700992 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.187901 | 0.513091 | 24/24 | 0 | 0.467640 | 0.533395 | 0.474261 | 0.566770 | 0.483170 | 0.553312 |
| Diverse rewards · empty | 0.546487 | 0.154505 | 24/24 | 0 | 0.082518 | 0.169575 | 0.205329 | 0.160564 | 0.169349 | 0.139696 |

### Ring · contact vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.131658 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.530250 | −0.398592 | 0/24 | 0 | −0.391465 | −0.575945 | −0.254214 | −0.506499 | −0.286674 | −0.376758 |
| Diverse rewards · 8 outcomes | 0.120372 | 0.011286 | 21/24 | 0 | 0.012538 | 0.009461 | 0.009835 | 0.017725 | 0.004894 | 0.013264 |
| Diverse rewards · empty | 0.445059 | −0.313401 | 0/24 | 0 | −0.311283 | −0.465002 | −0.183192 | −0.335199 | −0.315351 | −0.270377 |

### Ring · contact vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.131658 | 0.313401 | 24/24 | 0 | 0.311283 | 0.465002 | 0.183192 | 0.335199 | 0.315351 | 0.270377 |
| Original rewards · empty | 0.530250 | −0.085192 | 5/24 | 0 | −0.080182 | −0.110942 | −0.071022 | −0.171300 | 0.028676 | −0.106380 |
| Diverse rewards · 8 outcomes | 0.120372 | 0.324687 | 24/24 | 0 | 0.323821 | 0.474463 | 0.193027 | 0.352924 | 0.320244 | 0.283642 |
| Diverse rewards · empty | 0.445059 | — | — | — | — | — | — | — | — | — |

### Ring · contact vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.131658 | 0.398592 | 24/24 | 0 | 0.391465 | 0.575945 | 0.254214 | 0.506499 | 0.286674 | 0.376758 |
| Original rewards · empty | 0.530250 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.120372 | 0.409879 | 24/24 | 0 | 0.404004 | 0.585405 | 0.264049 | 0.524224 | 0.291568 | 0.390022 |
| Diverse rewards · empty | 0.445059 | 0.085192 | 19/24 | 0 | 0.080182 | 0.110942 | 0.071022 | 0.171300 | −0.028676 | 0.106380 |

### Center · all families vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.039507 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.346021 | −0.306514 | 0/24 | 0 | −0.374130 | −0.391938 | −0.202094 | −0.334687 | −0.236216 | −0.300021 |
| Diverse rewards · 8 outcomes | 0.040325 | −0.000818 | 9/24 | 0 | 0.001015 | −0.001062 | −0.000726 | −0.000585 | −0.001288 | −0.002264 |
| Diverse rewards · empty | 0.255733 | −0.216226 | 0/24 | 0 | −0.280061 | −0.267047 | −0.116950 | −0.212188 | −0.223558 | −0.197553 |

### Center · all families vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.039507 | 0.216226 | 24/24 | 0 | 0.280061 | 0.267047 | 0.116950 | 0.212188 | 0.223558 | 0.197553 |
| Original rewards · empty | 0.346021 | −0.090288 | 2/24 | 0 | −0.094069 | −0.124891 | −0.085145 | −0.122498 | −0.012658 | −0.102467 |
| Diverse rewards · 8 outcomes | 0.040325 | 0.215408 | 24/24 | 0 | 0.281076 | 0.265985 | 0.116224 | 0.211603 | 0.222270 | 0.195290 |
| Diverse rewards · empty | 0.255733 | — | — | — | — | — | — | — | — | — |

### Center · all families vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.039507 | 0.306514 | 24/24 | 0 | 0.374130 | 0.391938 | 0.202094 | 0.334687 | 0.236216 | 0.300021 |
| Original rewards · empty | 0.346021 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.040325 | 0.305696 | 24/24 | 0 | 0.375145 | 0.390876 | 0.201368 | 0.334101 | 0.234928 | 0.297757 |
| Diverse rewards · empty | 0.255733 | 0.090288 | 22/24 | 0 | 0.094069 | 0.124891 | 0.085145 | 0.122498 | 0.012658 | 0.102467 |

### Center · slide vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.040654 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.360027 | −0.319373 | 0/24 | 0 | −0.341896 | −0.426954 | −0.208455 | −0.340304 | −0.253558 | −0.345073 |
| Diverse rewards · 8 outcomes | 0.039248 | 0.001406 | 16/24 | 0 | 0.002506 | 0.000528 | 0.001936 | 0.002938 | −0.000750 | 0.001275 |
| Diverse rewards · empty | 0.257496 | −0.216842 | 0/24 | 0 | −0.244383 | −0.303169 | −0.121431 | −0.195692 | −0.251002 | −0.185376 |

### Center · slide vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.040654 | 0.216842 | 24/24 | 0 | 0.244383 | 0.303169 | 0.121431 | 0.195692 | 0.251002 | 0.185376 |
| Original rewards · empty | 0.360027 | −0.102531 | 2/24 | 0 | −0.097513 | −0.123785 | −0.087024 | −0.144612 | −0.002555 | −0.159697 |
| Diverse rewards · 8 outcomes | 0.039248 | 0.218248 | 24/24 | 0 | 0.246889 | 0.303698 | 0.123367 | 0.198630 | 0.250252 | 0.186651 |
| Diverse rewards · empty | 0.257496 | — | — | — | — | — | — | — | — | — |

### Center · slide vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.040654 | 0.319373 | 24/24 | 0 | 0.341896 | 0.426954 | 0.208455 | 0.340304 | 0.253558 | 0.345073 |
| Original rewards · empty | 0.360027 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.039248 | 0.320779 | 24/24 | 0 | 0.344402 | 0.427482 | 0.210391 | 0.343242 | 0.252808 | 0.346348 |
| Diverse rewards · empty | 0.257496 | 0.102531 | 22/24 | 0 | 0.097513 | 0.123785 | 0.087024 | 0.144612 | 0.002555 | 0.159697 |

### Center · lattice vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.022245 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.281210 | −0.258965 | 0/24 | 0 | −0.429291 | −0.320730 | −0.125788 | −0.264252 | −0.134365 | −0.279363 |
| Diverse rewards · 8 outcomes | 0.021995 | 0.000250 | 10/24 | 0 | 0.002659 | 0.001202 | −0.000935 | 0.000243 | −0.002466 | 0.000800 |
| Diverse rewards · empty | 0.217551 | −0.195305 | 0/24 | 0 | −0.298001 | −0.244397 | −0.091314 | −0.183276 | −0.185388 | −0.169457 |

### Center · lattice vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.022245 | 0.195305 | 24/24 | 0 | 0.298001 | 0.244397 | 0.091314 | 0.183276 | 0.185388 | 0.169457 |
| Original rewards · empty | 0.281210 | −0.063660 | 6/24 | 0 | −0.131290 | −0.076333 | −0.034475 | −0.080977 | 0.051022 | −0.109906 |
| Diverse rewards · 8 outcomes | 0.021995 | 0.195556 | 24/24 | 0 | 0.300659 | 0.245599 | 0.090379 | 0.183519 | 0.182922 | 0.170257 |
| Diverse rewards · empty | 0.217551 | — | — | — | — | — | — | — | — | — |

### Center · lattice vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.022245 | 0.258965 | 24/24 | 0 | 0.429291 | 0.320730 | 0.125788 | 0.264252 | 0.134365 | 0.279363 |
| Original rewards · empty | 0.281210 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.021995 | 0.259215 | 24/24 | 0 | 0.431950 | 0.321932 | 0.124853 | 0.264495 | 0.131899 | 0.280162 |
| Diverse rewards · empty | 0.217551 | 0.063660 | 18/24 | 0 | 0.131290 | 0.076333 | 0.034475 | 0.080977 | −0.051022 | 0.109906 |

### Center · rotors vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.045810 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.333797 | −0.287987 | 0/24 | 0 | −0.318127 | −0.325005 | −0.240958 | −0.323669 | −0.252615 | −0.267550 |
| Diverse rewards · 8 outcomes | 0.051039 | −0.005229 | 4/24 | 0 | −0.001795 | −0.005504 | −0.004575 | −0.007293 | −0.003541 | −0.008667 |
| Diverse rewards · empty | 0.242961 | −0.197152 | 0/24 | 0 | −0.249965 | −0.167585 | −0.121335 | −0.220314 | −0.191829 | −0.231880 |

### Center · rotors vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.045810 | 0.197152 | 24/24 | 0 | 0.249965 | 0.167585 | 0.121335 | 0.220314 | 0.191829 | 0.231880 |
| Original rewards · empty | 0.333797 | −0.090836 | 2/24 | 0 | −0.068162 | −0.157421 | −0.119623 | −0.103355 | −0.060786 | −0.035669 |
| Diverse rewards · 8 outcomes | 0.051039 | 0.191922 | 24/24 | 0 | 0.248171 | 0.162081 | 0.116761 | 0.213021 | 0.188288 | 0.223214 |
| Diverse rewards · empty | 0.242961 | — | — | — | — | — | — | — | — | — |

### Center · rotors vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.045810 | 0.287987 | 24/24 | 0 | 0.318127 | 0.325005 | 0.240958 | 0.323669 | 0.252615 | 0.267550 |
| Original rewards · empty | 0.333797 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.051039 | 0.282758 | 24/24 | 0 | 0.316332 | 0.319501 | 0.236384 | 0.316376 | 0.249074 | 0.258883 |
| Diverse rewards · empty | 0.242961 | 0.090836 | 22/24 | 0 | 0.068162 | 0.157421 | 0.119623 | 0.103355 | 0.060786 | 0.035669 |

### Center · contact vs. original rewards · 8 outcomes

Reward RMSE. Lower is better. The reference is **Original rewards · 8 outcomes**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.040068 | — | — | — | — | — | — | — | — | — |
| Original rewards · empty | 0.351698 | −0.311630 | 0/24 | 0 | −0.349744 | −0.423820 | −0.206309 | −0.348165 | −0.256309 | −0.285433 |
| Diverse rewards · 8 outcomes | 0.038186 | 0.001882 | 16/24 | 0 | 0.003074 | −0.000774 | 0.001634 | 0.003562 | 0.000751 | 0.003047 |
| Diverse rewards · empty | 0.251906 | −0.211838 | 0/24 | 0 | −0.249489 | −0.301132 | −0.123529 | −0.183480 | −0.250101 | −0.163295 |

### Center · contact vs. diverse rewards · empty

Reward RMSE. Lower is better. The reference is **Diverse rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.040068 | 0.211838 | 24/24 | 0 | 0.249489 | 0.301132 | 0.123529 | 0.183480 | 0.250101 | 0.163295 |
| Original rewards · empty | 0.351698 | −0.099793 | 3/24 | 0 | −0.100255 | −0.122688 | −0.082780 | −0.164686 | −0.006208 | −0.122138 |
| Diverse rewards · 8 outcomes | 0.038186 | 0.213720 | 24/24 | 0 | 0.252563 | 0.300358 | 0.125163 | 0.187042 | 0.250852 | 0.166342 |
| Diverse rewards · empty | 0.251906 | — | — | — | — | — | — | — | — | — |

### Center · contact vs. original rewards · empty

Reward RMSE. Lower is better. The reference is **Original rewards · empty**.

| Method | Mean | Gain | Wins | Ties | 270 | 271 | 272 | 273 | 274 | 275 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rewards · 8 outcomes | 0.040068 | 0.311630 | 24/24 | 0 | 0.349744 | 0.423820 | 0.206309 | 0.348165 | 0.256309 | 0.285433 |
| Original rewards · empty | 0.351698 | — | — | — | — | — | — | — | — | — |
| Diverse rewards · 8 outcomes | 0.038186 | 0.313513 | 24/24 | 0 | 0.352818 | 0.423046 | 0.207943 | 0.351727 | 0.257060 | 0.288481 |
| Diverse rewards · empty | 0.251906 | 0.099793 | 21/24 | 0 | 0.100255 | 0.122688 | 0.082780 | 0.164686 | 0.006208 | 0.122138 |

## Does simulation help predict a real motor?

The primary test failed. With updates every 100 ms the pretrained model missed the next speed by slightly more than a model trained from scratch or a forecast of no change.

At each start the model knows the planned voltages and past sensor changes. It predicts upcoming speed, then learns from the next measurement. Each fit reuses five recordings of one pulley, including three inputs with the same switching pattern. These are offline predictions. No motor was controlled. See the [design](drives.md) and [raw trials](./data/drives.json).

### 100 ms ahead · 100 ms sampling · All starts vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.834378 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.840144 | −0.005766 | 1/6 | 0 | −0.000611 | −0.008186 | −0.006774 | −0.008315 | −0.011345 | 0.000635 |
| Simulation frozen | 0.837931 | −0.003552 | 2/6 | 0 | 0.000225 | −0.011915 | −0.008444 | −0.001746 | −0.001204 | 0.001771 |
| Scratch · slow | 0.833660 | 0.000718 | 5/6 | 0 | 0.000085 | 0.000691 | 0.000793 | 0.001580 | −0.000046 | 0.001207 |
| Simulation · slow | 0.836538 | −0.002160 | 2/6 | 0 | 0.002115 | −0.010241 | −0.006625 | −0.000818 | −0.000880 | 0.003488 |
| Last speed | 0.834044 | 0.000334 | 4/6 | 0 | 0.000813 | 0.000375 | 0.000731 | −0.000638 | −0.000300 | 0.001024 |
| Linear fit | 1.146539 | −0.312161 | 0/6 | 0 | −0.311682 | −0.312120 | −0.311764 | −0.313133 | −0.312795 | −0.311472 |

### 100 ms ahead · 100 ms sampling · All starts vs. simulation frozen

Speed RMSE. Lower is better. The reference is **Simulation frozen**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.834378 | 0.003552 | 4/6 | 0 | −0.000225 | 0.011915 | 0.008444 | 0.001746 | 0.001204 | −0.001771 |
| Simulation + updates | 0.840144 | −0.002213 | 2/6 | 0 | −0.000836 | 0.003730 | 0.001670 | −0.006569 | −0.010140 | −0.001136 |
| Simulation frozen | 0.837931 | — | — | — | — | — | — | — | — | — |
| Scratch · slow | 0.833660 | 0.004271 | 4/6 | 0 | −0.000140 | 0.012607 | 0.009238 | 0.003326 | 0.001159 | −0.000564 |
| Simulation · slow | 0.836538 | 0.001392 | 6/6 | 0 | 0.001890 | 0.001675 | 0.001820 | 0.000929 | 0.000325 | 0.001717 |
| Last speed | 0.834044 | 0.003887 | 5/6 | 0 | 0.000588 | 0.012291 | 0.009175 | 0.001108 | 0.000905 | −0.000747 |
| Linear fit | 1.146539 | −0.308609 | 0/6 | 0 | −0.311907 | −0.300205 | −0.303320 | −0.311387 | −0.311590 | −0.313243 |

### 100 ms ahead · 100 ms sampling · All starts vs. last speed

Speed RMSE. Lower is better. The reference is **Last speed**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.834378 | −0.000334 | 2/6 | 0 | −0.000813 | −0.000375 | −0.000731 | 0.000638 | 0.000300 | −0.001024 |
| Simulation + updates | 0.840144 | −0.006100 | 0/6 | 0 | −0.001424 | −0.008561 | −0.007505 | −0.007677 | −0.011045 | −0.000389 |
| Simulation frozen | 0.837931 | −0.003887 | 1/6 | 0 | −0.000588 | −0.012291 | −0.009175 | −0.001108 | −0.000905 | 0.000747 |
| Scratch · slow | 0.833660 | 0.000384 | 5/6 | 0 | −0.000728 | 0.000316 | 0.000063 | 0.002218 | 0.000254 | 0.000183 |
| Simulation · slow | 0.836538 | −0.002494 | 2/6 | 0 | 0.001302 | −0.010616 | −0.007355 | −0.000180 | −0.000580 | 0.002464 |
| Last speed | 0.834044 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.146539 | −0.312495 | 0/6 | 0 | −0.312495 | −0.312495 | −0.312495 | −0.312495 | −0.312495 | −0.312495 |

### 100 ms ahead · 100 ms sampling · All starts vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.834378 | 0.312161 | 6/6 | 0 | 0.311682 | 0.312120 | 0.311764 | 0.313133 | 0.312795 | 0.311472 |
| Simulation + updates | 0.840144 | 0.306395 | 6/6 | 0 | 0.311072 | 0.303934 | 0.304991 | 0.304818 | 0.301450 | 0.312107 |
| Simulation frozen | 0.837931 | 0.308609 | 6/6 | 0 | 0.311907 | 0.300205 | 0.303320 | 0.311387 | 0.311590 | 0.313243 |
| Scratch · slow | 0.833660 | 0.312880 | 6/6 | 0 | 0.311768 | 0.312812 | 0.312558 | 0.314713 | 0.312749 | 0.312678 |
| Simulation · slow | 0.836538 | 0.310001 | 6/6 | 0 | 0.313797 | 0.301879 | 0.305140 | 0.312316 | 0.311915 | 0.314960 |
| Last speed | 0.834044 | 0.312495 | 6/6 | 0 | 0.312495 | 0.312495 | 0.312495 | 0.312495 | 0.312495 | 0.312495 |
| Linear fit | 1.146539 | — | — | — | — | — | — | — | — | — |

### 100 ms ahead · 100 ms sampling · All starts vs. scratch · slow

Speed RMSE. Lower is better. The reference is **Scratch · slow**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.834378 | −0.000718 | 1/6 | 0 | −0.000085 | −0.000691 | −0.000793 | −0.001580 | 0.000046 | −0.001207 |
| Simulation + updates | 0.840144 | −0.006484 | 0/6 | 0 | −0.000696 | −0.008877 | −0.007567 | −0.009895 | −0.011299 | −0.000572 |
| Simulation frozen | 0.837931 | −0.004271 | 2/6 | 0 | 0.000140 | −0.012607 | −0.009238 | −0.003326 | −0.001159 | 0.000564 |
| Scratch · slow | 0.833660 | — | — | — | — | — | — | — | — | — |
| Simulation · slow | 0.836538 | −0.002878 | 2/6 | 0 | 0.002029 | −0.010932 | −0.007418 | −0.002397 | −0.000834 | 0.002282 |
| Last speed | 0.834044 | −0.000384 | 1/6 | 0 | 0.000728 | −0.000316 | −0.000063 | −0.002218 | −0.000254 | −0.000183 |
| Linear fit | 1.146539 | −0.312880 | 0/6 | 0 | −0.311768 | −0.312812 | −0.312558 | −0.314713 | −0.312749 | −0.312678 |

### 100 ms ahead · 100 ms sampling · record 1

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.020439 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.026171 | −0.005733 | 2/6 | 0 | 0.001945 | −0.004911 | −0.009598 | −0.011080 | −0.012441 | 0.001689 |
| Simulation frozen | 1.025351 | −0.004912 | 2/6 | 0 | 0.006200 | −0.016515 | −0.014042 | −0.002177 | −0.004677 | 0.001736 |
| Scratch · slow | 1.019704 | 0.000735 | 4/6 | 0 | −0.000241 | 0.000739 | 0.000719 | 0.002030 | −0.000830 | 0.001991 |
| Simulation · slow | 1.023768 | −0.003329 | 2/6 | 0 | 0.008216 | −0.013985 | −0.012174 | −0.000986 | −0.004339 | 0.003292 |
| Last speed | 1.020198 | 0.000241 | 3/6 | 0 | 0.001213 | −0.000054 | 0.000477 | −0.000739 | −0.001301 | 0.001847 |
| Linear fit | 1.496578 | −0.476139 | 0/6 | 0 | −0.475167 | −0.476434 | −0.475903 | −0.477118 | −0.477681 | −0.474533 |

### 100 ms ahead · 100 ms sampling · record 2

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.821122 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.855732 | −0.034610 | 0/6 | 0 | −0.019761 | −0.024926 | −0.040115 | −0.045353 | −0.047476 | −0.030028 |
| Simulation frozen | 1.833734 | −0.012612 | 0/6 | 0 | −0.002690 | −0.023907 | −0.021387 | −0.009243 | −0.013380 | −0.005067 |
| Scratch · slow | 1.816635 | 0.004487 | 6/6 | 0 | 0.004321 | 0.005649 | 0.004796 | 0.004658 | 0.003126 | 0.004375 |
| Simulation · slow | 1.836211 | −0.015089 | 0/6 | 0 | −0.004816 | −0.025093 | −0.023927 | −0.013285 | −0.016286 | −0.007125 |
| Last speed | 1.816620 | 0.004502 | 6/6 | 0 | 0.005943 | 0.005209 | 0.005207 | 0.002598 | 0.003757 | 0.004298 |
| Linear fit | 2.856376 | −1.035254 | 0/6 | 0 | −1.033813 | −1.034547 | −1.034550 | −1.037158 | −1.035999 | −1.035458 |

### 100 ms ahead · 100 ms sampling · record 3

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.409976 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.387173 | 0.022803 | 6/6 | 0 | 0.030859 | 0.015740 | 0.017250 | 0.026310 | 0.008767 | 0.037890 |
| Simulation frozen | 0.411625 | −0.001649 | 4/6 | 0 | 0.000897 | −0.014272 | −0.015163 | 0.006419 | 0.000468 | 0.011757 |
| Scratch · slow | 0.416902 | −0.006926 | 0/6 | 0 | −0.009007 | −0.008461 | −0.007997 | −0.001347 | −0.008187 | −0.006557 |
| Simulation · slow | 0.405220 | 0.004756 | 4/6 | 0 | 0.008826 | −0.006288 | −0.007839 | 0.012094 | 0.004280 | 0.017462 |
| Last speed | 0.418304 | −0.008329 | 0/6 | 0 | −0.007219 | −0.010346 | −0.009133 | −0.006257 | −0.009466 | −0.007551 |
| Linear fit | 0.477795 | −0.067819 | 0/6 | 0 | −0.066710 | −0.069837 | −0.068624 | −0.065747 | −0.068957 | −0.067041 |

### 100 ms ahead · 100 ms sampling · record 11

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.351241 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.366560 | −0.015319 | 0/6 | 0 | −0.019261 | −0.022745 | −0.015759 | −0.014478 | −0.015034 | −0.004636 |
| Simulation frozen | 0.356166 | −0.004924 | 1/6 | 0 | −0.008842 | −0.007825 | −0.005922 | −0.005095 | −0.003041 | 0.001178 |
| Scratch · slow | 0.348723 | 0.002518 | 6/6 | 0 | 0.002761 | 0.002126 | 0.000428 | 0.001698 | 0.003700 | 0.004394 |
| Simulation · slow | 0.355733 | −0.004492 | 1/6 | 0 | −0.009453 | −0.007984 | −0.004709 | −0.004302 | −0.002973 | 0.002471 |
| Last speed | 0.348806 | 0.002435 | 6/6 | 0 | 0.002592 | 0.002850 | 0.000098 | 0.000589 | 0.004130 | 0.004352 |
| Linear fit | 0.435777 | −0.084536 | 0/6 | 0 | −0.084379 | −0.084121 | −0.086873 | −0.086382 | −0.082841 | −0.082619 |

### 100 ms ahead · 100 ms sampling · record 12

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.569114 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.565085 | 0.004029 | 4/6 | 0 | 0.003164 | −0.004088 | 0.014353 | 0.003027 | 0.009460 | −0.001740 |
| Simulation frozen | 0.562778 | 0.006336 | 5/6 | 0 | 0.005559 | 0.002941 | 0.014292 | 0.001366 | 0.014608 | −0.000749 |
| Scratch · slow | 0.566336 | 0.002778 | 6/6 | 0 | 0.002591 | 0.003405 | 0.006020 | 0.000860 | 0.001964 | 0.001829 |
| Simulation · slow | 0.561760 | 0.007354 | 6/6 | 0 | 0.007798 | 0.002146 | 0.015525 | 0.002391 | 0.014920 | 0.001341 |
| Last speed | 0.566292 | 0.002822 | 6/6 | 0 | 0.001536 | 0.004216 | 0.007005 | 0.000618 | 0.001382 | 0.002172 |
| Linear fit | 0.466171 | 0.102943 | 6/6 | 0 | 0.101657 | 0.104337 | 0.107127 | 0.100740 | 0.101503 | 0.102293 |

### 100 ms ahead · 100 ms sampling · 2–4.9 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.960465 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.964503 | −0.004039 | 2/6 | 0 | 0.009167 | −0.008043 | −0.008432 | −0.012202 | −0.013173 | 0.008450 |
| Simulation frozen | 0.973014 | −0.012550 | 1/6 | 0 | −0.012449 | −0.019817 | −0.022695 | −0.013552 | −0.008399 | 0.001613 |
| Scratch · slow | 0.961984 | −0.001520 | 2/6 | 0 | −0.004648 | −0.000830 | −0.003296 | 0.001243 | −0.001846 | 0.000259 |
| Simulation · slow | 0.971521 | −0.011056 | 1/6 | 0 | −0.009683 | −0.017612 | −0.020874 | −0.013335 | −0.008198 | 0.003364 |
| Last speed | 0.962365 | −0.001901 | 1/6 | 0 | −0.003838 | −0.000454 | −0.003763 | −0.002214 | −0.002884 | 0.001748 |
| Linear fit | 1.301946 | −0.341481 | 0/6 | 0 | −0.343419 | −0.340035 | −0.343344 | −0.341795 | −0.342464 | −0.337832 |

### 100 ms ahead · 100 ms sampling · 5–9.5 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.733259 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.743149 | −0.009891 | 0/6 | 0 | −0.011936 | −0.010585 | −0.008297 | −0.007246 | −0.012479 | −0.008802 |
| Simulation frozen | 0.729420 | 0.003838 | 5/6 | 0 | 0.010647 | −0.005542 | 0.003478 | 0.008188 | 0.004500 | 0.001759 |
| Scratch · slow | 0.730793 | 0.002466 | 6/6 | 0 | 0.004292 | 0.001801 | 0.004180 | 0.001663 | 0.001029 | 0.001832 |
| Simulation · slow | 0.728290 | 0.004969 | 5/6 | 0 | 0.011552 | −0.004489 | 0.005137 | 0.009667 | 0.004786 | 0.003161 |
| Last speed | 0.731234 | 0.002024 | 6/6 | 0 | 0.004785 | 0.000938 | 0.004354 | 0.000578 | 0.001377 | 0.000113 |
| Linear fit | 1.022749 | −0.289490 | 0/6 | 0 | −0.286729 | −0.290576 | −0.287160 | −0.290936 | −0.290137 | −0.291401 |

### 200 ms ahead · 100 ms sampling · All starts vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.827665 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.829108 | −0.001443 | 2/6 | 0 | −0.002912 | −0.003903 | −0.001783 | 0.004567 | −0.008473 | 0.003847 |
| Simulation frozen | 0.812822 | 0.014843 | 6/6 | 0 | 0.018005 | 0.008645 | 0.012330 | 0.025016 | 0.009092 | 0.015970 |
| Scratch · slow | 0.823861 | 0.003804 | 6/6 | 0 | 0.005659 | 0.003667 | 0.003239 | 0.004192 | 0.002751 | 0.003317 |
| Simulation · slow | 0.812895 | 0.014770 | 6/6 | 0 | 0.017140 | 0.008812 | 0.012655 | 0.025115 | 0.008963 | 0.015935 |
| Last speed | 0.824007 | 0.003658 | 6/6 | 0 | 0.006556 | 0.003771 | 0.002827 | 0.003257 | 0.003207 | 0.002329 |
| Linear fit | 1.248901 | −0.421236 | 0/6 | 0 | −0.418337 | −0.421122 | −0.422067 | −0.421636 | −0.421687 | −0.422564 |

### 200 ms ahead · 100 ms sampling · All starts vs. simulation frozen

Speed RMSE. Lower is better. The reference is **Simulation frozen**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.827665 | −0.014843 | 0/6 | 0 | −0.018005 | −0.008645 | −0.012330 | −0.025016 | −0.009092 | −0.015970 |
| Simulation + updates | 0.829108 | −0.016286 | 0/6 | 0 | −0.020917 | −0.012548 | −0.014112 | −0.020449 | −0.017565 | −0.012123 |
| Simulation frozen | 0.812822 | — | — | — | — | — | — | — | — | — |
| Scratch · slow | 0.823861 | −0.011039 | 0/6 | 0 | −0.012347 | −0.004978 | −0.009091 | −0.020823 | −0.006341 | −0.012653 |
| Simulation · slow | 0.812895 | −0.000073 | 3/6 | 0 | −0.000865 | 0.000167 | 0.000326 | 0.000099 | −0.000129 | −0.000036 |
| Last speed | 0.824007 | −0.011185 | 0/6 | 0 | −0.011449 | −0.004874 | −0.009503 | −0.021758 | −0.005885 | −0.013641 |
| Linear fit | 1.248901 | −0.436079 | 0/6 | 0 | −0.436343 | −0.429768 | −0.434397 | −0.446652 | −0.430778 | −0.438535 |

### 200 ms ahead · 100 ms sampling · All starts vs. last speed

Speed RMSE. Lower is better. The reference is **Last speed**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.827665 | −0.003658 | 0/6 | 0 | −0.006556 | −0.003771 | −0.002827 | −0.003257 | −0.003207 | −0.002329 |
| Simulation + updates | 0.829108 | −0.005101 | 2/6 | 0 | −0.009468 | −0.007674 | −0.004609 | 0.001309 | −0.011680 | 0.001518 |
| Simulation frozen | 0.812822 | 0.011185 | 6/6 | 0 | 0.011449 | 0.004874 | 0.009503 | 0.021758 | 0.005885 | 0.013641 |
| Scratch · slow | 0.823861 | 0.000146 | 3/6 | 0 | −0.000897 | −0.000104 | 0.000413 | 0.000935 | −0.000456 | 0.000988 |
| Simulation · slow | 0.812895 | 0.011112 | 6/6 | 0 | 0.010584 | 0.005041 | 0.009829 | 0.021858 | 0.005756 | 0.013605 |
| Last speed | 0.824007 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.248901 | −0.424893 | 0/6 | 0 | −0.424893 | −0.424893 | −0.424893 | −0.424893 | −0.424893 | −0.424893 |

### 200 ms ahead · 100 ms sampling · All starts vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.827665 | 0.421236 | 6/6 | 0 | 0.418337 | 0.421122 | 0.422067 | 0.421636 | 0.421687 | 0.422564 |
| Simulation + updates | 0.829108 | 0.419793 | 6/6 | 0 | 0.415426 | 0.417220 | 0.420284 | 0.426203 | 0.413213 | 0.426411 |
| Simulation frozen | 0.812822 | 0.436079 | 6/6 | 0 | 0.436343 | 0.429768 | 0.434397 | 0.446652 | 0.430778 | 0.438535 |
| Scratch · slow | 0.823861 | 0.425040 | 6/6 | 0 | 0.423996 | 0.424789 | 0.425306 | 0.425828 | 0.424437 | 0.425881 |
| Simulation · slow | 0.812895 | 0.436006 | 6/6 | 0 | 0.435478 | 0.429934 | 0.434722 | 0.446751 | 0.430650 | 0.438499 |
| Last speed | 0.824007 | 0.424893 | 6/6 | 0 | 0.424893 | 0.424893 | 0.424893 | 0.424893 | 0.424893 | 0.424893 |
| Linear fit | 1.248901 | — | — | — | — | — | — | — | — | — |

### 200 ms ahead · 100 ms sampling · All starts vs. scratch · slow

Speed RMSE. Lower is better. The reference is **Scratch · slow**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.827665 | −0.003804 | 0/6 | 0 | −0.005659 | −0.003667 | −0.003239 | −0.004192 | −0.002751 | −0.003317 |
| Simulation + updates | 0.829108 | −0.005247 | 2/6 | 0 | −0.008570 | −0.007570 | −0.005022 | 0.000375 | −0.011224 | 0.000530 |
| Simulation frozen | 0.812822 | 0.011039 | 6/6 | 0 | 0.012347 | 0.004978 | 0.009091 | 0.020823 | 0.006341 | 0.012653 |
| Scratch · slow | 0.823861 | — | — | — | — | — | — | — | — | — |
| Simulation · slow | 0.812895 | 0.010966 | 6/6 | 0 | 0.011481 | 0.005145 | 0.009416 | 0.020923 | 0.006212 | 0.012618 |
| Last speed | 0.824007 | −0.000146 | 3/6 | 0 | 0.000897 | 0.000104 | −0.000413 | −0.000935 | 0.000456 | −0.000988 |
| Linear fit | 1.248901 | −0.425040 | 0/6 | 0 | −0.423996 | −0.424789 | −0.425306 | −0.425828 | −0.424437 | −0.425881 |

### 200 ms ahead · 100 ms sampling · record 1

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.918195 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.916292 | 0.001902 | 3/6 | 0 | −0.002379 | −0.002787 | 0.003946 | 0.005901 | −0.010567 | 0.017301 |
| Simulation frozen | 0.897266 | 0.020928 | 6/6 | 0 | 0.025889 | 0.009675 | 0.012757 | 0.042393 | 0.006675 | 0.028182 |
| Scratch · slow | 0.918271 | −0.000076 | 2/6 | 0 | 0.003207 | −0.002858 | −0.000247 | 0.001888 | −0.001113 | −0.001336 |
| Simulation · slow | 0.895438 | 0.022757 | 6/6 | 0 | 0.026846 | 0.012064 | 0.014219 | 0.043969 | 0.008048 | 0.031394 |
| Last speed | 0.918597 | −0.000402 | 2/6 | 0 | 0.004152 | −0.003726 | −0.000738 | 0.001703 | −0.000863 | −0.002941 |
| Linear fit | 1.475658 | −0.557463 | 0/6 | 0 | −0.552909 | −0.560787 | −0.557800 | −0.555359 | −0.557924 | −0.560002 |

### 200 ms ahead · 100 ms sampling · record 2

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.670509 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.675754 | −0.005245 | 4/6 | 0 | 0.001621 | 0.004793 | −0.023852 | 0.008795 | −0.025590 | 0.002763 |
| Simulation frozen | 1.664514 | 0.005995 | 3/6 | 0 | 0.014682 | −0.001998 | −0.007616 | 0.020526 | −0.007965 | 0.018338 |
| Scratch · slow | 1.664717 | 0.005792 | 6/6 | 0 | 0.010914 | 0.004697 | 0.005420 | 0.004338 | 0.004050 | 0.005331 |
| Simulation · slow | 1.665469 | 0.005040 | 3/6 | 0 | 0.012875 | −0.001523 | −0.011334 | 0.020606 | −0.008805 | 0.018421 |
| Last speed | 1.664585 | 0.005924 | 6/6 | 0 | 0.012945 | 0.003724 | 0.005869 | 0.004273 | 0.005796 | 0.002938 |
| Linear fit | 2.981101 | −1.310592 | 0/6 | 0 | −1.303571 | −1.312793 | −1.310648 | −1.312243 | −1.310720 | −1.313578 |

### 200 ms ahead · 100 ms sampling · record 3

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.328719 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.323305 | 0.005413 | 4/6 | 0 | 0.011697 | −0.009016 | 0.013676 | 0.010013 | −0.003949 | 0.010058 |
| Simulation frozen | 0.300939 | 0.027779 | 6/6 | 0 | 0.033989 | 0.016215 | 0.027868 | 0.043322 | 0.019917 | 0.025366 |
| Scratch · slow | 0.329875 | −0.001157 | 2/6 | 0 | 0.003442 | −0.003490 | −0.000430 | 0.002715 | −0.004524 | −0.004651 |
| Simulation · slow | 0.300813 | 0.027905 | 6/6 | 0 | 0.033133 | 0.016792 | 0.030160 | 0.042634 | 0.021075 | 0.023638 |
| Last speed | 0.330339 | −0.001621 | 2/6 | 0 | 0.004643 | −0.004166 | −0.000622 | 0.001303 | −0.004864 | −0.006020 |
| Linear fit | 0.485812 | −0.157093 | 0/6 | 0 | −0.150829 | −0.159638 | −0.156094 | −0.154169 | −0.160336 | −0.161492 |

### 200 ms ahead · 100 ms sampling · record 11

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.459341 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.475672 | −0.016331 | 0/6 | 0 | −0.030667 | −0.024785 | −0.018214 | −0.011742 | −0.008313 | −0.004266 |
| Simulation frozen | 0.469088 | −0.009747 | 0/6 | 0 | −0.014895 | −0.013498 | −0.006939 | −0.007171 | −0.008448 | −0.007531 |
| Scratch · slow | 0.455672 | 0.003669 | 5/6 | 0 | 0.003570 | 0.005324 | −0.000990 | 0.002370 | 0.004345 | 0.007396 |
| Simulation · slow | 0.469003 | −0.009661 | 0/6 | 0 | −0.016944 | −0.014199 | −0.004791 | −0.006660 | −0.008175 | −0.007200 |
| Last speed | 0.455747 | 0.003595 | 5/6 | 0 | 0.004012 | 0.006931 | −0.002334 | 0.000672 | 0.005362 | 0.006925 |
| Linear fit | 0.561979 | −0.102638 | 0/6 | 0 | −0.102221 | −0.099302 | −0.108566 | −0.105561 | −0.100871 | −0.099308 |

### 200 ms ahead · 100 ms sampling · record 12

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.761563 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.754516 | 0.007047 | 5/6 | 0 | 0.005169 | 0.012282 | 0.015531 | 0.009869 | 0.006053 | −0.006620 |
| Simulation frozen | 0.732303 | 0.029260 | 6/6 | 0 | 0.030361 | 0.032833 | 0.035579 | 0.026010 | 0.035280 | 0.015498 |
| Scratch · slow | 0.750771 | 0.010793 | 6/6 | 0 | 0.007160 | 0.014663 | 0.012443 | 0.009650 | 0.010996 | 0.009845 |
| Simulation · slow | 0.733754 | 0.027810 | 6/6 | 0 | 0.029790 | 0.030927 | 0.035023 | 0.025026 | 0.032672 | 0.013421 |
| Last speed | 0.750769 | 0.010794 | 6/6 | 0 | 0.007028 | 0.016093 | 0.011958 | 0.008337 | 0.010604 | 0.010744 |
| Linear fit | 0.739954 | 0.021609 | 6/6 | 0 | 0.017843 | 0.026907 | 0.022773 | 0.019152 | 0.021419 | 0.021559 |

### 200 ms ahead · 100 ms sampling · 2–4.9 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.751224 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.758920 | −0.007695 | 1/6 | 0 | −0.014261 | −0.015859 | −0.002414 | −0.003636 | −0.011940 | 0.001938 |
| Simulation frozen | 0.751031 | 0.000193 | 3/6 | 0 | −0.004131 | −0.008721 | −0.000951 | 0.005194 | 0.003071 | 0.006697 |
| Scratch · slow | 0.749129 | 0.002095 | 5/6 | 0 | 0.002919 | 0.002873 | −0.000204 | 0.002254 | 0.001209 | 0.003519 |
| Simulation · slow | 0.751120 | 0.000104 | 3/6 | 0 | −0.004698 | −0.008618 | −0.000211 | 0.004999 | 0.002176 | 0.006975 |
| Last speed | 0.748973 | 0.002252 | 5/6 | 0 | 0.003563 | 0.003558 | −0.000456 | 0.000956 | 0.000956 | 0.004933 |
| Linear fit | 1.375658 | −0.624434 | 0/6 | 0 | −0.623122 | −0.623127 | −0.627141 | −0.625729 | −0.625729 | −0.621753 |

### 200 ms ahead · 100 ms sampling · 5–9.5 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.868569 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.862501 | 0.006068 | 5/6 | 0 | 0.007755 | 0.008007 | 0.001246 | 0.014233 | −0.003744 | 0.008910 |
| Simulation frozen | 0.841436 | 0.027133 | 6/6 | 0 | 0.034160 | 0.024271 | 0.023121 | 0.041931 | 0.014716 | 0.024598 |
| Scratch · slow | 0.863455 | 0.005114 | 6/6 | 0 | 0.007126 | 0.004677 | 0.005718 | 0.005729 | 0.003967 | 0.003466 |
| Simulation · slow | 0.841614 | 0.026955 | 6/6 | 0 | 0.033066 | 0.024207 | 0.023262 | 0.042021 | 0.014960 | 0.024215 |
| Last speed | 0.863728 | 0.004841 | 6/6 | 0 | 0.008175 | 0.004471 | 0.005266 | 0.005097 | 0.004873 | 0.001163 |
| Linear fit | 1.151208 | −0.282640 | 0/6 | 0 | −0.279306 | −0.283009 | −0.282214 | −0.282384 | −0.282608 | −0.286317 |

### 400 ms ahead · 100 ms sampling · All starts vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.929333 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.923063 | 0.006270 | 4/6 | 0 | 0.009204 | −0.003296 | −0.001063 | 0.002933 | 0.009274 | 0.020570 |
| Simulation frozen | 0.904899 | 0.024434 | 6/6 | 0 | 0.020447 | 0.012581 | 0.017008 | 0.033242 | 0.032679 | 0.030648 |
| Scratch · slow | 0.920521 | 0.008812 | 6/6 | 0 | 0.008318 | 0.006617 | 0.006670 | 0.013739 | 0.009128 | 0.008401 |
| Simulation · slow | 0.904327 | 0.025007 | 6/6 | 0 | 0.021020 | 0.014204 | 0.019013 | 0.031426 | 0.034259 | 0.030118 |
| Last speed | 0.920516 | 0.008818 | 6/6 | 0 | 0.012198 | 0.004990 | 0.005402 | 0.012104 | 0.008288 | 0.009924 |
| Linear fit | 1.629811 | −0.700478 | 0/6 | 0 | −0.697098 | −0.704305 | −0.703893 | −0.697191 | −0.701007 | −0.699371 |

### 400 ms ahead · 100 ms sampling · All starts vs. simulation frozen

Speed RMSE. Lower is better. The reference is **Simulation frozen**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.929333 | −0.024434 | 0/6 | 0 | −0.020447 | −0.012581 | −0.017008 | −0.033242 | −0.032679 | −0.030648 |
| Simulation + updates | 0.923063 | −0.018164 | 0/6 | 0 | −0.011244 | −0.015877 | −0.018071 | −0.030309 | −0.023405 | −0.010077 |
| Simulation frozen | 0.904899 | — | — | — | — | — | — | — | — | — |
| Scratch · slow | 0.920521 | −0.015622 | 0/6 | 0 | −0.012129 | −0.005964 | −0.010338 | −0.019503 | −0.023551 | −0.022246 |
| Simulation · slow | 0.904327 | 0.000573 | 4/6 | 0 | 0.000573 | 0.001623 | 0.002006 | −0.001816 | 0.001581 | −0.000529 |
| Last speed | 0.920516 | −0.015616 | 0/6 | 0 | −0.008250 | −0.007591 | −0.011606 | −0.021137 | −0.024391 | −0.020724 |
| Linear fit | 1.629811 | −0.724911 | 0/6 | 0 | −0.717545 | −0.716886 | −0.720901 | −0.730432 | −0.733686 | −0.730019 |

### 400 ms ahead · 100 ms sampling · All starts vs. last speed

Speed RMSE. Lower is better. The reference is **Last speed**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.929333 | −0.008818 | 0/6 | 0 | −0.012198 | −0.004990 | −0.005402 | −0.012104 | −0.008288 | −0.009924 |
| Simulation + updates | 0.923063 | −0.002547 | 2/6 | 0 | −0.002994 | −0.008286 | −0.006466 | −0.009172 | 0.000986 | 0.010646 |
| Simulation frozen | 0.904899 | 0.015616 | 6/6 | 0 | 0.008250 | 0.007591 | 0.011606 | 0.021137 | 0.024391 | 0.020724 |
| Scratch · slow | 0.920521 | −0.000005 | 4/6 | 0 | −0.003879 | 0.001627 | 0.001268 | 0.001635 | 0.000840 | −0.001522 |
| Simulation · slow | 0.904327 | 0.016189 | 6/6 | 0 | 0.008823 | 0.009214 | 0.013611 | 0.019322 | 0.025972 | 0.020194 |
| Last speed | 0.920516 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.629811 | −0.709295 | 0/6 | 0 | −0.709295 | −0.709295 | −0.709295 | −0.709295 | −0.709295 | −0.709295 |

### 400 ms ahead · 100 ms sampling · All starts vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.929333 | 0.700478 | 6/6 | 0 | 0.697098 | 0.704305 | 0.703893 | 0.697191 | 0.701007 | 0.699371 |
| Simulation + updates | 0.923063 | 0.706748 | 6/6 | 0 | 0.706301 | 0.701009 | 0.702829 | 0.700123 | 0.710281 | 0.719942 |
| Simulation frozen | 0.904899 | 0.724911 | 6/6 | 0 | 0.717545 | 0.716886 | 0.720901 | 0.730432 | 0.733686 | 0.730019 |
| Scratch · slow | 0.920521 | 0.709290 | 6/6 | 0 | 0.705416 | 0.710922 | 0.710563 | 0.710930 | 0.710135 | 0.707773 |
| Simulation · slow | 0.904327 | 0.725484 | 6/6 | 0 | 0.718118 | 0.718509 | 0.722906 | 0.728617 | 0.735267 | 0.729489 |
| Last speed | 0.920516 | 0.709295 | 6/6 | 0 | 0.709295 | 0.709295 | 0.709295 | 0.709295 | 0.709295 | 0.709295 |
| Linear fit | 1.629811 | — | — | — | — | — | — | — | — | — |

### 400 ms ahead · 100 ms sampling · All starts vs. scratch · slow

Speed RMSE. Lower is better. The reference is **Scratch · slow**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.929333 | −0.008812 | 0/6 | 0 | −0.008318 | −0.006617 | −0.006670 | −0.013739 | −0.009128 | −0.008401 |
| Simulation + updates | 0.923063 | −0.002542 | 3/6 | 0 | 0.000885 | −0.009913 | −0.007734 | −0.010807 | 0.000146 | 0.012169 |
| Simulation frozen | 0.904899 | 0.015622 | 6/6 | 0 | 0.012129 | 0.005964 | 0.010338 | 0.019503 | 0.023551 | 0.022246 |
| Scratch · slow | 0.920521 | — | — | — | — | — | — | — | — | — |
| Simulation · slow | 0.904327 | 0.016194 | 6/6 | 0 | 0.012702 | 0.007587 | 0.012343 | 0.017687 | 0.025131 | 0.021717 |
| Last speed | 0.920516 | 0.000005 | 2/6 | 0 | 0.003879 | −0.001627 | −0.001268 | −0.001635 | −0.000840 | 0.001522 |
| Linear fit | 1.629811 | −0.709290 | 0/6 | 0 | −0.705416 | −0.710922 | −0.710563 | −0.710930 | −0.710135 | −0.707773 |

### 400 ms ahead · 100 ms sampling · record 1

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.920815 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.899892 | 0.020923 | 5/6 | 0 | 0.031458 | 0.021752 | −0.002108 | 0.008492 | 0.014226 | 0.051718 |
| Simulation frozen | 0.884172 | 0.036643 | 6/6 | 0 | 0.030325 | 0.018947 | 0.018045 | 0.064635 | 0.050733 | 0.037174 |
| Scratch · slow | 0.912002 | 0.008814 | 6/6 | 0 | 0.011434 | 0.001876 | 0.004513 | 0.018869 | 0.011456 | 0.004734 |
| Simulation · slow | 0.882905 | 0.037911 | 6/6 | 0 | 0.030860 | 0.021056 | 0.024580 | 0.060991 | 0.052251 | 0.037724 |
| Last speed | 0.911530 | 0.009285 | 5/6 | 0 | 0.017391 | −0.002223 | 0.004049 | 0.018897 | 0.011577 | 0.006020 |
| Linear fit | 1.804639 | −0.883824 | 0/6 | 0 | −0.875718 | −0.895332 | −0.889060 | −0.874212 | −0.881532 | −0.887089 |

### 400 ms ahead · 100 ms sampling · record 2

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.699837 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.715884 | −0.016047 | 1/6 | 0 | −0.000740 | −0.037972 | −0.025563 | −0.024912 | −0.007634 | 0.000542 |
| Simulation frozen | 1.695064 | 0.004773 | 4/6 | 0 | 0.003299 | −0.007243 | −0.012722 | 0.013398 | 0.007470 | 0.024434 |
| Scratch · slow | 1.684501 | 0.015336 | 6/6 | 0 | 0.015543 | 0.011942 | 0.014949 | 0.016689 | 0.016247 | 0.016646 |
| Simulation · slow | 1.697371 | 0.002465 | 4/6 | 0 | 0.002039 | −0.009094 | −0.017635 | 0.011367 | 0.007149 | 0.020967 |
| Last speed | 1.683519 | 0.016317 | 6/6 | 0 | 0.020399 | 0.009222 | 0.016196 | 0.017759 | 0.016706 | 0.017623 |
| Linear fit | 4.079608 | −2.379771 | 0/6 | 0 | −2.375690 | −2.386866 | −2.379893 | −2.378330 | −2.379383 | −2.378466 |

### 400 ms ahead · 100 ms sampling · record 3

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.346065 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.314347 | 0.031718 | 6/6 | 0 | 0.044776 | 0.020654 | 0.007154 | 0.039133 | 0.029885 | 0.048708 |
| Simulation frozen | 0.291361 | 0.054704 | 6/6 | 0 | 0.040508 | 0.040470 | 0.046667 | 0.079013 | 0.059984 | 0.061579 |
| Scratch · slow | 0.343796 | 0.002268 | 4/6 | 0 | 0.004964 | −0.006332 | 0.001533 | 0.013516 | 0.001128 | −0.001200 |
| Simulation · slow | 0.287771 | 0.058294 | 6/6 | 0 | 0.044572 | 0.046296 | 0.050731 | 0.075941 | 0.067093 | 0.065129 |
| Last speed | 0.344184 | 0.001881 | 2/6 | 0 | 0.011473 | −0.010176 | −0.000298 | 0.011318 | −0.001015 | −0.000017 |
| Linear fit | 0.505375 | −0.159310 | 0/6 | 0 | −0.149718 | −0.171367 | −0.161489 | −0.149873 | −0.162206 | −0.161208 |

### 400 ms ahead · 100 ms sampling · record 11

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.603708 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.624325 | −0.020617 | 0/6 | 0 | −0.030538 | −0.035058 | −0.005375 | −0.019978 | −0.022154 | −0.010597 |
| Simulation frozen | 0.628063 | −0.024355 | 0/6 | 0 | −0.019877 | −0.039363 | −0.017630 | −0.028367 | −0.019107 | −0.021786 |
| Scratch · slow | 0.602268 | 0.001440 | 4/6 | 0 | −0.000212 | 0.005154 | −0.004127 | 0.000807 | 0.001757 | 0.005260 |
| Simulation · slow | 0.626118 | −0.022411 | 0/6 | 0 | −0.017634 | −0.035197 | −0.014370 | −0.027979 | −0.017853 | −0.021430 |
| Last speed | 0.603361 | 0.000347 | 4/6 | 0 | 0.000555 | 0.005626 | −0.006898 | −0.003655 | 0.000364 | 0.006088 |
| Linear fit | 0.699035 | −0.095327 | 0/6 | 0 | −0.095120 | −0.090048 | −0.102572 | −0.099329 | −0.095310 | −0.089586 |

### 400 ms ahead · 100 ms sampling · record 12

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.076242 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.060869 | 0.015373 | 6/6 | 0 | 0.001063 | 0.014145 | 0.020575 | 0.011927 | 0.032045 | 0.012480 |
| Simulation frozen | 1.025837 | 0.050405 | 6/6 | 0 | 0.047981 | 0.050093 | 0.050678 | 0.037528 | 0.064313 | 0.051836 |
| Scratch · slow | 1.060038 | 0.016204 | 6/6 | 0 | 0.009862 | 0.020443 | 0.016484 | 0.018814 | 0.015052 | 0.016567 |
| Simulation · slow | 1.027467 | 0.048775 | 6/6 | 0 | 0.045263 | 0.047958 | 0.051760 | 0.036809 | 0.062657 | 0.048200 |
| Last speed | 1.059984 | 0.016258 | 6/6 | 0 | 0.011169 | 0.022500 | 0.013963 | 0.016203 | 0.013807 | 0.019905 |
| Linear fit | 1.060397 | 0.015845 | 6/6 | 0 | 0.010757 | 0.022087 | 0.013550 | 0.015791 | 0.013394 | 0.019493 |

### 400 ms ahead · 100 ms sampling · 2–4.9 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.021476 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.014971 | 0.006506 | 3/6 | 0 | 0.009683 | −0.008363 | −0.003981 | −0.004843 | 0.017488 | 0.029048 |
| Simulation frozen | 1.006880 | 0.014596 | 5/6 | 0 | 0.011309 | −0.004770 | 0.008161 | 0.015791 | 0.033070 | 0.024016 |
| Scratch · slow | 1.015885 | 0.005591 | 5/6 | 0 | 0.007338 | 0.005761 | −0.000424 | 0.010261 | 0.005480 | 0.005132 |
| Simulation · slow | 1.007199 | 0.014277 | 5/6 | 0 | 0.010522 | −0.005160 | 0.009280 | 0.013111 | 0.033403 | 0.024505 |
| Last speed | 1.015924 | 0.005552 | 5/6 | 0 | 0.011678 | 0.006115 | −0.002381 | 0.006729 | 0.004469 | 0.006704 |
| Linear fit | 1.765519 | −0.744043 | 0/6 | 0 | −0.737917 | −0.743480 | −0.751976 | −0.742866 | −0.745126 | −0.742891 |

### 400 ms ahead · 100 ms sampling · 5–9.5 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.858669 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.849534 | 0.009135 | 6/6 | 0 | 0.011254 | 0.006655 | 0.001904 | 0.013088 | 0.004800 | 0.017108 |
| Simulation frozen | 0.821820 | 0.036848 | 6/6 | 0 | 0.032611 | 0.033528 | 0.026467 | 0.053128 | 0.035507 | 0.039850 |
| Scratch · slow | 0.847304 | 0.011364 | 6/6 | 0 | 0.008462 | 0.007496 | 0.012437 | 0.016882 | 0.011995 | 0.010914 |
| Simulation · slow | 0.820663 | 0.038006 | 6/6 | 0 | 0.034095 | 0.036913 | 0.028967 | 0.051429 | 0.038280 | 0.038350 |
| Last speed | 0.847271 | 0.011397 | 6/6 | 0 | 0.012057 | 0.004227 | 0.011691 | 0.016766 | 0.011234 | 0.012411 |
| Linear fit | 1.528091 | −0.669423 | 0/6 | 0 | −0.668764 | −0.676593 | −0.669129 | −0.664054 | −0.669586 | −0.668409 |

### 100 ms ahead · 20 ms sampling · All starts vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.954236 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.937997 | 0.016239 | 5/6 | 0 | 0.022244 | 0.010541 | 0.029607 | 0.011233 | 0.049385 | −0.025579 |
| Simulation frozen | 0.825313 | 0.128923 | 6/6 | 0 | 0.144058 | 0.091423 | 0.150806 | 0.119999 | 0.177526 | 0.089728 |
| Scratch · slow | 0.806230 | 0.148006 | 6/6 | 0 | 0.149763 | 0.143287 | 0.168639 | 0.145588 | 0.161903 | 0.118856 |
| Simulation · slow | 0.893281 | 0.060955 | 6/6 | 0 | 0.083394 | 0.060305 | 0.066434 | 0.049137 | 0.097121 | 0.009338 |
| Last speed | 0.834044 | 0.120192 | 6/6 | 0 | 0.127376 | 0.117208 | 0.134408 | 0.110859 | 0.139076 | 0.092223 |
| Linear fit | 1.474477 | −0.520242 | 0/6 | 0 | −0.513057 | −0.523226 | −0.506025 | −0.529574 | −0.501357 | −0.548211 |

### 100 ms ahead · 20 ms sampling · All starts vs. simulation frozen

Speed RMSE. Lower is better. The reference is **Simulation frozen**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.954236 | −0.128923 | 0/6 | 0 | −0.144058 | −0.091423 | −0.150806 | −0.119999 | −0.177526 | −0.089728 |
| Simulation + updates | 0.937997 | −0.112684 | 0/6 | 0 | −0.121813 | −0.080882 | −0.121199 | −0.108765 | −0.128142 | −0.115306 |
| Simulation frozen | 0.825313 | — | — | — | — | — | — | — | — | — |
| Scratch · slow | 0.806230 | 0.019083 | 5/6 | 0 | 0.005705 | 0.051865 | 0.017834 | 0.025590 | −0.015623 | 0.029128 |
| Simulation · slow | 0.893281 | −0.067968 | 0/6 | 0 | −0.060664 | −0.031117 | −0.084372 | −0.070861 | −0.080406 | −0.080390 |
| Last speed | 0.834044 | −0.008731 | 2/6 | 0 | −0.016682 | 0.025785 | −0.016397 | −0.009140 | −0.038450 | 0.002495 |
| Linear fit | 1.474477 | −0.649165 | 0/6 | 0 | −0.657115 | −0.614648 | −0.656831 | −0.649573 | −0.678883 | −0.637938 |

### 100 ms ahead · 20 ms sampling · All starts vs. last speed

Speed RMSE. Lower is better. The reference is **Last speed**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.954236 | −0.120192 | 0/6 | 0 | −0.127376 | −0.117208 | −0.134408 | −0.110859 | −0.139076 | −0.092223 |
| Simulation + updates | 0.937997 | −0.103953 | 0/6 | 0 | −0.105132 | −0.106667 | −0.104801 | −0.099626 | −0.089692 | −0.117801 |
| Simulation frozen | 0.825313 | 0.008731 | 4/6 | 0 | 0.016682 | −0.025785 | 0.016397 | 0.009140 | 0.038450 | −0.002495 |
| Scratch · slow | 0.806230 | 0.027814 | 6/6 | 0 | 0.022386 | 0.026080 | 0.034231 | 0.034729 | 0.022827 | 0.026633 |
| Simulation · slow | 0.893281 | −0.059237 | 0/6 | 0 | −0.043982 | −0.056902 | −0.067975 | −0.061722 | −0.041956 | −0.082885 |
| Last speed | 0.834044 | — | — | — | — | — | — | — | — | — |
| Linear fit | 1.474477 | −0.640433 | 0/6 | 0 | −0.640433 | −0.640433 | −0.640433 | −0.640433 | −0.640433 | −0.640433 |

### 100 ms ahead · 20 ms sampling · All starts vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.954236 | 0.520242 | 6/6 | 0 | 0.513057 | 0.523226 | 0.506025 | 0.529574 | 0.501357 | 0.548211 |
| Simulation + updates | 0.937997 | 0.536480 | 6/6 | 0 | 0.535302 | 0.533767 | 0.535632 | 0.540808 | 0.550742 | 0.522632 |
| Simulation frozen | 0.825313 | 0.649165 | 6/6 | 0 | 0.657115 | 0.614648 | 0.656831 | 0.649573 | 0.678883 | 0.637938 |
| Scratch · slow | 0.806230 | 0.668248 | 6/6 | 0 | 0.662820 | 0.666513 | 0.674665 | 0.675163 | 0.663260 | 0.667067 |
| Simulation · slow | 0.893281 | 0.581197 | 6/6 | 0 | 0.596451 | 0.583531 | 0.572459 | 0.578712 | 0.598478 | 0.557549 |
| Last speed | 0.834044 | 0.640433 | 6/6 | 0 | 0.640433 | 0.640433 | 0.640433 | 0.640433 | 0.640433 | 0.640433 |
| Linear fit | 1.474477 | — | — | — | — | — | — | — | — | — |

### 100 ms ahead · 20 ms sampling · All starts vs. scratch · slow

Speed RMSE. Lower is better. The reference is **Scratch · slow**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.954236 | −0.148006 | 0/6 | 0 | −0.149763 | −0.143287 | −0.168639 | −0.145588 | −0.161903 | −0.118856 |
| Simulation + updates | 0.937997 | −0.131767 | 0/6 | 0 | −0.127518 | −0.132746 | −0.139032 | −0.134355 | −0.112518 | −0.144435 |
| Simulation frozen | 0.825313 | −0.019083 | 1/6 | 0 | −0.005705 | −0.051865 | −0.017834 | −0.025590 | 0.015623 | −0.029128 |
| Scratch · slow | 0.806230 | — | — | — | — | — | — | — | — | — |
| Simulation · slow | 0.893281 | −0.087051 | 0/6 | 0 | −0.066368 | −0.082982 | −0.102206 | −0.096451 | −0.064782 | −0.109518 |
| Last speed | 0.834044 | −0.027814 | 0/6 | 0 | −0.022386 | −0.026080 | −0.034231 | −0.034729 | −0.022827 | −0.026633 |
| Linear fit | 1.474477 | −0.668248 | 0/6 | 0 | −0.662820 | −0.666513 | −0.674665 | −0.675163 | −0.663260 | −0.667067 |

### 100 ms ahead · 20 ms sampling · record 1

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.083131 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.029612 | 0.053519 | 5/6 | 0 | 0.032438 | 0.120266 | 0.061564 | 0.048132 | 0.070518 | −0.011805 |
| Simulation frozen | 1.026935 | 0.056195 | 5/6 | 0 | 0.071139 | 0.036854 | 0.057551 | 0.087794 | 0.105772 | −0.021938 |
| Scratch · slow | 0.973463 | 0.109668 | 6/6 | 0 | 0.107635 | 0.124884 | 0.108559 | 0.131043 | 0.105095 | 0.080795 |
| Simulation · slow | 1.144637 | −0.061506 | 0/6 | 0 | −0.033346 | −0.012921 | −0.099610 | −0.100934 | −0.034505 | −0.087722 |
| Last speed | 1.020198 | 0.062933 | 6/6 | 0 | 0.068036 | 0.085032 | 0.051886 | 0.075015 | 0.064085 | 0.033544 |
| Linear fit | 1.776553 | −0.693422 | 0/6 | 0 | −0.688319 | −0.671323 | −0.704469 | −0.681340 | −0.692270 | −0.722811 |

### 100 ms ahead · 20 ms sampling · record 2

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 2.186019 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 2.183738 | 0.002281 | 3/6 | 0 | −0.027841 | 0.006055 | 0.112306 | −0.028933 | 0.063604 | −0.111505 |
| Simulation frozen | 1.793214 | 0.392805 | 6/6 | 0 | 0.388481 | 0.354591 | 0.548157 | 0.360556 | 0.483931 | 0.221114 |
| Scratch · slow | 1.782323 | 0.403696 | 6/6 | 0 | 0.379367 | 0.395098 | 0.540819 | 0.366464 | 0.450053 | 0.290374 |
| Simulation · slow | 1.920494 | 0.265525 | 6/6 | 0 | 0.320305 | 0.244522 | 0.372086 | 0.240636 | 0.363575 | 0.052026 |
| Last speed | 1.816620 | 0.369399 | 6/6 | 0 | 0.348727 | 0.365437 | 0.495271 | 0.322849 | 0.425152 | 0.258959 |
| Linear fit | 3.878437 | −1.692418 | 0/6 | 0 | −1.713090 | −1.696380 | −1.566547 | −1.738969 | −1.636665 | −1.802859 |

### 100 ms ahead · 20 ms sampling · record 3

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.341869 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.338487 | 0.003382 | 3/6 | 0 | 0.010213 | −0.024105 | −0.000530 | 0.023735 | 0.013441 | −0.002463 |
| Simulation frozen | 0.382394 | −0.040525 | 0/6 | 0 | −0.057383 | −0.072256 | −0.029667 | −0.012073 | −0.032744 | −0.039027 |
| Scratch · slow | 0.375962 | −0.034094 | 0/6 | 0 | −0.047688 | −0.039718 | −0.029344 | −0.010461 | −0.039380 | −0.037970 |
| Simulation · slow | 0.311853 | 0.030015 | 6/6 | 0 | 0.014663 | 0.019493 | 0.038527 | 0.045478 | 0.033863 | 0.028069 |
| Last speed | 0.418304 | −0.076435 | 0/6 | 0 | −0.080876 | −0.082845 | −0.077415 | −0.062567 | −0.079789 | −0.075122 |
| Linear fit | 0.609937 | −0.268069 | 0/6 | 0 | −0.272509 | −0.274478 | −0.269048 | −0.254200 | −0.271422 | −0.266755 |

### 100 ms ahead · 20 ms sampling · record 11

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.487755 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.471786 | 0.015969 | 4/6 | 0 | 0.038355 | −0.008635 | −0.023374 | 0.008749 | 0.057422 | 0.023300 |
| Simulation frozen | 0.393428 | 0.094327 | 6/6 | 0 | 0.132349 | 0.070759 | 0.049746 | 0.055056 | 0.126598 | 0.131455 |
| Scratch · slow | 0.350273 | 0.137482 | 6/6 | 0 | 0.146737 | 0.134595 | 0.110963 | 0.134581 | 0.156916 | 0.141101 |
| Simulation · slow | 0.476855 | 0.010900 | 5/6 | 0 | 0.023858 | 0.009191 | −0.015561 | 0.008990 | 0.025180 | 0.013740 |
| Last speed | 0.348806 | 0.138949 | 6/6 | 0 | 0.151165 | 0.133865 | 0.112154 | 0.134630 | 0.159951 | 0.141930 |
| Linear fit | 0.526441 | −0.038686 | 0/6 | 0 | −0.026470 | −0.043770 | −0.065482 | −0.043005 | −0.017684 | −0.035706 |

### 100 ms ahead · 20 ms sampling · record 12

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.672405 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.666363 | 0.006043 | 3/6 | 0 | 0.058058 | −0.040876 | −0.001929 | 0.004484 | 0.041939 | −0.025421 |
| Simulation frozen | 0.530592 | 0.141813 | 6/6 | 0 | 0.185704 | 0.067165 | 0.128243 | 0.108660 | 0.204074 | 0.157033 |
| Scratch · slow | 0.549128 | 0.123277 | 6/6 | 0 | 0.162762 | 0.101578 | 0.112201 | 0.106314 | 0.136831 | 0.119979 |
| Simulation · slow | 0.612565 | 0.059840 | 6/6 | 0 | 0.091491 | 0.041241 | 0.036726 | 0.051517 | 0.097490 | 0.040577 |
| Last speed | 0.566292 | 0.106113 | 6/6 | 0 | 0.149829 | 0.084549 | 0.090147 | 0.084368 | 0.125982 | 0.101803 |
| Linear fit | 0.581018 | 0.091387 | 6/6 | 0 | 0.135102 | 0.069822 | 0.075420 | 0.069642 | 0.111256 | 0.087077 |

### 100 ms ahead · 20 ms sampling · 2–4.9 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.941338 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.986150 | −0.044812 | 1/6 | 0 | −0.050565 | −0.067438 | −0.053719 | −0.043960 | 0.003716 | −0.056903 |
| Simulation frozen | 0.917925 | 0.023413 | 4/6 | 0 | 0.016806 | −0.032562 | 0.017856 | 0.020509 | 0.120341 | −0.002469 |
| Scratch · slow | 0.925544 | 0.015794 | 5/6 | 0 | 0.008116 | 0.010250 | 0.029113 | 0.010817 | 0.053360 | −0.016891 |
| Simulation · slow | 0.824015 | 0.117323 | 6/6 | 0 | 0.111480 | 0.098895 | 0.100448 | 0.112035 | 0.175362 | 0.105716 |
| Last speed | 0.962365 | −0.021027 | 1/6 | 0 | −0.017207 | −0.028632 | −0.009466 | −0.043679 | 0.018553 | −0.045732 |
| Linear fit | 1.366556 | −0.425218 | 0/6 | 0 | −0.421397 | −0.432822 | −0.413656 | −0.447870 | −0.385638 | −0.449923 |

### 100 ms ahead · 20 ms sampling · 5–9.5 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.960705 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.902405 | 0.058300 | 5/6 | 0 | 0.071307 | 0.062704 | 0.087352 | 0.049734 | 0.084555 | −0.005855 |
| Simulation frozen | 0.744408 | 0.216297 | 6/6 | 0 | 0.250148 | 0.186150 | 0.263533 | 0.198692 | 0.234294 | 0.164964 |
| Scratch · slow | 0.712121 | 0.248584 | 6/6 | 0 | 0.257726 | 0.243477 | 0.275222 | 0.244948 | 0.247131 | 0.222996 |
| Simulation · slow | 0.933449 | 0.027256 | 5/6 | 0 | 0.066320 | 0.036268 | 0.045945 | 0.012341 | 0.051067 | −0.048405 |
| Last speed | 0.731234 | 0.229470 | 6/6 | 0 | 0.238097 | 0.229697 | 0.245777 | 0.228616 | 0.235759 | 0.198875 |
| Linear fit | 1.527235 | −0.566530 | 0/6 | 0 | −0.557903 | −0.566303 | −0.550223 | −0.567384 | −0.560241 | −0.597125 |

### 200 ms ahead · 20 ms sampling · All starts vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.179957 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.147930 | 0.032027 | 4/6 | 0 | −0.018934 | 0.020543 | 0.040937 | 0.084503 | 0.126563 | −0.061453 |
| Simulation frozen | 0.888519 | 0.291438 | 6/6 | 0 | 0.331019 | 0.198897 | 0.318052 | 0.224888 | 0.420853 | 0.254920 |
| Scratch · slow | 0.810742 | 0.369215 | 6/6 | 0 | 0.353471 | 0.386630 | 0.384788 | 0.370658 | 0.428923 | 0.290821 |
| Simulation · slow | 1.160021 | 0.019936 | 4/6 | 0 | 0.073705 | 0.047574 | −0.011242 | 0.008141 | 0.072835 | −0.071400 |
| Last speed | 0.824007 | 0.355949 | 6/6 | 0 | 0.347924 | 0.374373 | 0.363161 | 0.355552 | 0.418487 | 0.276199 |
| Linear fit | 2.033904 | −0.853947 | 0/6 | 0 | −0.861973 | −0.835524 | −0.846735 | −0.854345 | −0.791409 | −0.933698 |

### 200 ms ahead · 20 ms sampling · All starts vs. simulation frozen

Speed RMSE. Lower is better. The reference is **Simulation frozen**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.179957 | −0.291438 | 0/6 | 0 | −0.331019 | −0.198897 | −0.318052 | −0.224888 | −0.420853 | −0.254920 |
| Simulation + updates | 1.147930 | −0.259412 | 0/6 | 0 | −0.349953 | −0.178354 | −0.277114 | −0.140385 | −0.294290 | −0.316373 |
| Simulation frozen | 0.888519 | — | — | — | — | — | — | — | — | — |
| Scratch · slow | 0.810742 | 0.077777 | 6/6 | 0 | 0.022453 | 0.187733 | 0.066736 | 0.145770 | 0.008070 | 0.035901 |
| Simulation · slow | 1.160021 | −0.271502 | 0/6 | 0 | −0.257313 | −0.151323 | −0.329294 | −0.216747 | −0.348018 | −0.326320 |
| Last speed | 0.824007 | 0.064511 | 5/6 | 0 | 0.016905 | 0.175476 | 0.045109 | 0.130664 | −0.002366 | 0.021279 |
| Linear fit | 2.033904 | −1.145385 | 0/6 | 0 | −1.192991 | −1.034420 | −1.164787 | −1.079233 | −1.212262 | −1.188618 |

### 200 ms ahead · 20 ms sampling · All starts vs. last speed

Speed RMSE. Lower is better. The reference is **Last speed**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.179957 | −0.355949 | 0/6 | 0 | −0.347924 | −0.374373 | −0.363161 | −0.355552 | −0.418487 | −0.276199 |
| Simulation + updates | 1.147930 | −0.323923 | 0/6 | 0 | −0.366858 | −0.353829 | −0.322224 | −0.271049 | −0.291924 | −0.337652 |
| Simulation frozen | 0.888519 | −0.064511 | 1/6 | 0 | −0.016905 | −0.175476 | −0.045109 | −0.130664 | 0.002366 | −0.021279 |
| Scratch · slow | 0.810742 | 0.013266 | 6/6 | 0 | 0.005548 | 0.012257 | 0.021627 | 0.015106 | 0.010436 | 0.014622 |
| Simulation · slow | 1.160021 | −0.336014 | 0/6 | 0 | −0.274219 | −0.326799 | −0.374403 | −0.347411 | −0.345652 | −0.347599 |
| Last speed | 0.824007 | — | — | — | — | — | — | — | — | — |
| Linear fit | 2.033904 | −1.209896 | 0/6 | 0 | −1.209896 | −1.209896 | −1.209896 | −1.209896 | −1.209896 | −1.209896 |

### 200 ms ahead · 20 ms sampling · All starts vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.179957 | 0.853947 | 6/6 | 0 | 0.861973 | 0.835524 | 0.846735 | 0.854345 | 0.791409 | 0.933698 |
| Simulation + updates | 1.147930 | 0.885974 | 6/6 | 0 | 0.843038 | 0.856067 | 0.887673 | 0.938847 | 0.917972 | 0.872244 |
| Simulation frozen | 0.888519 | 1.145385 | 6/6 | 0 | 1.192991 | 1.034420 | 1.164787 | 1.079233 | 1.212262 | 1.188618 |
| Scratch · slow | 0.810742 | 1.223162 | 6/6 | 0 | 1.215444 | 1.222154 | 1.231523 | 1.225003 | 1.220332 | 1.224518 |
| Simulation · slow | 1.160021 | 0.873883 | 6/6 | 0 | 0.935678 | 0.883098 | 0.835493 | 0.862486 | 0.864244 | 0.862298 |
| Last speed | 0.824007 | 1.209896 | 6/6 | 0 | 1.209896 | 1.209896 | 1.209896 | 1.209896 | 1.209896 | 1.209896 |
| Linear fit | 2.033904 | — | — | — | — | — | — | — | — | — |

### 200 ms ahead · 20 ms sampling · All starts vs. scratch · slow

Speed RMSE. Lower is better. The reference is **Scratch · slow**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.179957 | −0.369215 | 0/6 | 0 | −0.353471 | −0.386630 | −0.384788 | −0.370658 | −0.428923 | −0.290821 |
| Simulation + updates | 1.147930 | −0.337189 | 0/6 | 0 | −0.372406 | −0.366087 | −0.343851 | −0.286155 | −0.302360 | −0.352274 |
| Simulation frozen | 0.888519 | −0.077777 | 0/6 | 0 | −0.022453 | −0.187733 | −0.066736 | −0.145770 | −0.008070 | −0.035901 |
| Scratch · slow | 0.810742 | — | — | — | — | — | — | — | — | — |
| Simulation · slow | 1.160021 | −0.349280 | 0/6 | 0 | −0.279766 | −0.339056 | −0.396030 | −0.362517 | −0.356088 | −0.362221 |
| Last speed | 0.824007 | −0.013266 | 0/6 | 0 | −0.005548 | −0.012257 | −0.021627 | −0.015106 | −0.010436 | −0.014622 |
| Linear fit | 2.033904 | −1.223162 | 0/6 | 0 | −1.215444 | −1.222154 | −1.231523 | −1.225003 | −1.220332 | −1.224518 |

### 200 ms ahead · 20 ms sampling · record 1

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.085965 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.104724 | −0.018759 | 3/6 | 0 | −0.090784 | 0.043550 | −0.105077 | 0.049233 | −0.028351 | 0.018873 |
| Simulation frozen | 0.982187 | 0.103778 | 5/6 | 0 | 0.177229 | −0.012720 | 0.106219 | 0.098045 | 0.121141 | 0.132752 |
| Scratch · slow | 0.892346 | 0.193619 | 6/6 | 0 | 0.179480 | 0.208009 | 0.159417 | 0.242618 | 0.156460 | 0.215732 |
| Simulation · slow | 1.267697 | −0.181732 | 0/6 | 0 | −0.203854 | −0.040396 | −0.345955 | −0.160331 | −0.242468 | −0.097388 |
| Last speed | 0.918597 | 0.167368 | 6/6 | 0 | 0.165237 | 0.187024 | 0.119092 | 0.217763 | 0.130088 | 0.185004 |
| Linear fit | 2.181335 | −1.095370 | 0/6 | 0 | −1.097501 | −1.075714 | −1.143646 | −1.044975 | −1.132650 | −1.077734 |

### 200 ms ahead · 20 ms sampling · record 2

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 2.802928 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 2.574232 | 0.228696 | 5/6 | 0 | 0.033297 | 0.178675 | 0.358135 | 0.400296 | 0.697366 | −0.295592 |
| Simulation frozen | 1.735331 | 1.067597 | 6/6 | 0 | 1.048258 | 1.130103 | 1.238954 | 0.947274 | 1.438747 | 0.602247 |
| Scratch · slow | 1.646461 | 1.156466 | 6/6 | 0 | 1.071295 | 1.298690 | 1.304078 | 1.115617 | 1.461052 | 0.688066 |
| Simulation · slow | 2.516683 | 0.286245 | 5/6 | 0 | 0.500466 | 0.327366 | 0.336319 | 0.246484 | 0.638281 | −0.331447 |
| Last speed | 1.664585 | 1.138343 | 6/6 | 0 | 1.057386 | 1.279808 | 1.279538 | 1.095932 | 1.443880 | 0.673515 |
| Linear fit | 5.542626 | −2.739699 | 0/6 | 0 | −2.820656 | −2.598234 | −2.598503 | −2.782110 | −2.434162 | −3.204527 |

### 200 ms ahead · 20 ms sampling · record 3

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.342383 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.321264 | 0.021120 | 5/6 | 0 | 0.060808 | 0.002577 | 0.031183 | −0.019781 | 0.024114 | 0.027818 |
| Simulation frozen | 0.350415 | −0.008031 | 4/6 | 0 | 0.008938 | −0.090981 | 0.019034 | −0.018874 | 0.018785 | 0.014910 |
| Scratch · slow | 0.320402 | 0.021982 | 6/6 | 0 | 0.027704 | 0.014630 | 0.030877 | 0.003481 | 0.033559 | 0.021640 |
| Simulation · slow | 0.407723 | −0.065340 | 0/6 | 0 | −0.028346 | −0.080309 | −0.046473 | −0.126810 | −0.048388 | −0.061711 |
| Last speed | 0.330339 | 0.012044 | 5/6 | 0 | 0.018395 | 0.007430 | 0.014774 | −0.003199 | 0.023098 | 0.011766 |
| Linear fit | 0.581449 | −0.239066 | 0/6 | 0 | −0.232715 | −0.243680 | −0.236335 | −0.254308 | −0.228012 | −0.239344 |

### 200 ms ahead · 20 ms sampling · record 11

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.653802 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.625392 | 0.028410 | 5/6 | 0 | 0.040533 | 0.013536 | −0.031363 | 0.053278 | 0.044387 | 0.050091 |
| Simulation frozen | 0.532484 | 0.121318 | 5/6 | 0 | 0.209904 | −0.022099 | 0.077982 | 0.014005 | 0.221895 | 0.226221 |
| Scratch · slow | 0.457060 | 0.196742 | 6/6 | 0 | 0.216429 | 0.176415 | 0.160362 | 0.180425 | 0.212595 | 0.234224 |
| Simulation · slow | 0.576109 | 0.077693 | 6/6 | 0 | 0.092301 | 0.027364 | 0.019347 | 0.100834 | 0.079269 | 0.147042 |
| Last speed | 0.455747 | 0.198055 | 6/6 | 0 | 0.231381 | 0.178313 | 0.152754 | 0.177791 | 0.217491 | 0.230600 |
| Linear fit | 0.804480 | −0.150678 | 0/6 | 0 | −0.117352 | −0.170420 | −0.195979 | −0.170942 | −0.131242 | −0.118133 |

### 200 ms ahead · 20 ms sampling · record 12

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.014706 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.114040 | −0.099334 | 0/6 | 0 | −0.138524 | −0.135622 | −0.048191 | −0.060512 | −0.104700 | −0.108457 |
| Simulation frozen | 0.842177 | 0.172529 | 5/6 | 0 | 0.210763 | −0.009818 | 0.148070 | 0.083990 | 0.303697 | 0.298471 |
| Scratch · slow | 0.737439 | 0.277267 | 6/6 | 0 | 0.272449 | 0.235406 | 0.269207 | 0.311149 | 0.280951 | 0.294442 |
| Simulation · slow | 1.031894 | −0.017188 | 2/6 | 0 | 0.007958 | 0.003847 | −0.019448 | −0.019473 | −0.062518 | −0.013495 |
| Last speed | 0.750769 | 0.263937 | 6/6 | 0 | 0.267221 | 0.219290 | 0.249648 | 0.289472 | 0.277880 | 0.280110 |
| Linear fit | 1.059629 | −0.044923 | 0/6 | 0 | −0.041639 | −0.089570 | −0.059212 | −0.019388 | −0.030980 | −0.028750 |

### 200 ms ahead · 20 ms sampling · 2–4.9 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.096538 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.301160 | −0.204621 | 0/6 | 0 | −0.340098 | −0.218214 | −0.184547 | −0.122839 | −0.189209 | −0.172821 |
| Simulation frozen | 0.892934 | 0.203604 | 6/6 | 0 | 0.210231 | 0.087420 | 0.243807 | 0.128701 | 0.347730 | 0.203734 |
| Scratch · slow | 0.742783 | 0.353755 | 6/6 | 0 | 0.312847 | 0.356063 | 0.382460 | 0.402279 | 0.394305 | 0.274580 |
| Simulation · slow | 1.090654 | 0.005884 | 2/6 | 0 | −0.000753 | −0.037202 | −0.008128 | 0.083905 | 0.023808 | −0.026325 |
| Last speed | 0.748973 | 0.347566 | 6/6 | 0 | 0.316016 | 0.352160 | 0.371013 | 0.389037 | 0.390210 | 0.266958 |
| Linear fit | 1.734055 | −0.637516 | 0/6 | 0 | −0.669065 | −0.632922 | −0.614069 | −0.596045 | −0.594872 | −0.718124 |

### 200 ms ahead · 20 ms sampling · 5–9.5 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.192410 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.007892 | 0.184518 | 6/6 | 0 | 0.209466 | 0.164771 | 0.184264 | 0.222505 | 0.317836 | 0.008264 |
| Simulation frozen | 0.880499 | 0.311911 | 6/6 | 0 | 0.384332 | 0.222587 | 0.333193 | 0.258965 | 0.407482 | 0.264906 |
| Scratch · slow | 0.844248 | 0.348162 | 6/6 | 0 | 0.362740 | 0.363987 | 0.353849 | 0.325095 | 0.397760 | 0.285538 |
| Simulation · slow | 1.168507 | 0.023903 | 3/6 | 0 | 0.121181 | 0.091728 | −0.020005 | −0.036102 | 0.070512 | −0.083897 |
| Last speed | 0.863728 | 0.328682 | 6/6 | 0 | 0.350511 | 0.345047 | 0.323396 | 0.306594 | 0.382077 | 0.264468 |
| Linear fit | 2.144905 | −0.952495 | 0/6 | 0 | −0.930666 | −0.936130 | −0.957782 | −0.974584 | −0.899101 | −1.016710 |

### 400 ms ahead · 20 ms sampling · All starts vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.829085 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.500484 | 0.328601 | 5/6 | 0 | 0.377906 | 0.249108 | 0.395223 | 0.390553 | 0.605409 | −0.046594 |
| Simulation frozen | 1.204695 | 0.624390 | 6/6 | 0 | 0.682881 | 0.328135 | 0.794606 | 0.470511 | 0.974164 | 0.496043 |
| Scratch · slow | 0.919265 | 0.909820 | 6/6 | 0 | 0.789775 | 0.964611 | 0.995022 | 0.973190 | 1.065567 | 0.670752 |
| Simulation · slow | 1.597396 | 0.231689 | 5/6 | 0 | 0.412397 | 0.343927 | 0.122761 | 0.267917 | 0.292178 | −0.049046 |
| Last speed | 0.920516 | 0.908569 | 6/6 | 0 | 0.800791 | 0.961626 | 0.985835 | 0.966822 | 1.070866 | 0.665475 |
| Linear fit | 3.149233 | −1.320148 | 0/6 | 0 | −1.427926 | −1.267091 | −1.242882 | −1.261894 | −1.157851 | −1.563242 |

### 400 ms ahead · 20 ms sampling · All starts vs. simulation frozen

Speed RMSE. Lower is better. The reference is **Simulation frozen**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.829085 | −0.624390 | 0/6 | 0 | −0.682881 | −0.328135 | −0.794606 | −0.470511 | −0.974164 | −0.496043 |
| Simulation + updates | 1.500484 | −0.295789 | 0/6 | 0 | −0.304975 | −0.079027 | −0.399383 | −0.079958 | −0.368755 | −0.542637 |
| Simulation frozen | 1.204695 | — | — | — | — | — | — | — | — | — |
| Scratch · slow | 0.919265 | 0.285430 | 6/6 | 0 | 0.106894 | 0.636476 | 0.200416 | 0.502679 | 0.091403 | 0.174709 |
| Simulation · slow | 1.597396 | −0.392701 | 1/6 | 0 | −0.270485 | 0.015792 | −0.671845 | −0.202593 | −0.681986 | −0.545089 |
| Last speed | 0.920516 | 0.284179 | 6/6 | 0 | 0.117910 | 0.633491 | 0.191229 | 0.496312 | 0.096702 | 0.169431 |
| Linear fit | 3.149233 | −1.944538 | 0/6 | 0 | −2.110807 | −1.595226 | −2.037488 | −1.732405 | −2.132015 | −2.059285 |

### 400 ms ahead · 20 ms sampling · All starts vs. last speed

Speed RMSE. Lower is better. The reference is **Last speed**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.829085 | −0.908569 | 0/6 | 0 | −0.800791 | −0.961626 | −0.985835 | −0.966822 | −1.070866 | −0.665475 |
| Simulation + updates | 1.500484 | −0.579969 | 0/6 | 0 | −0.422885 | −0.712518 | −0.590612 | −0.576270 | −0.465457 | −0.712069 |
| Simulation frozen | 1.204695 | −0.284179 | 0/6 | 0 | −0.117910 | −0.633491 | −0.191229 | −0.496312 | −0.096702 | −0.169431 |
| Scratch · slow | 0.919265 | 0.001250 | 4/6 | 0 | −0.011015 | 0.002985 | 0.009187 | 0.006368 | −0.005299 | 0.005278 |
| Simulation · slow | 1.597396 | −0.676880 | 0/6 | 0 | −0.388394 | −0.617699 | −0.863074 | −0.698905 | −0.778688 | −0.714520 |
| Last speed | 0.920516 | — | — | — | — | — | — | — | — | — |
| Linear fit | 3.149233 | −2.228717 | 0/6 | 0 | −2.228717 | −2.228717 | −2.228717 | −2.228717 | −2.228717 | −2.228717 |

### 400 ms ahead · 20 ms sampling · All starts vs. linear fit

Speed RMSE. Lower is better. The reference is **Linear fit**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.829085 | 1.320148 | 6/6 | 0 | 1.427926 | 1.267091 | 1.242882 | 1.261894 | 1.157851 | 1.563242 |
| Simulation + updates | 1.500484 | 1.648748 | 6/6 | 0 | 1.805832 | 1.516198 | 1.638104 | 1.652447 | 1.763260 | 1.516648 |
| Simulation frozen | 1.204695 | 1.944538 | 6/6 | 0 | 2.110807 | 1.595226 | 2.037488 | 1.732405 | 2.132015 | 2.059285 |
| Scratch · slow | 0.919265 | 2.229967 | 6/6 | 0 | 2.217701 | 2.231702 | 2.237903 | 2.235085 | 2.223418 | 2.233994 |
| Simulation · slow | 1.597396 | 1.551837 | 6/6 | 0 | 1.840322 | 1.611017 | 1.365643 | 1.529812 | 1.450029 | 1.514197 |
| Last speed | 0.920516 | 2.228717 | 6/6 | 0 | 2.228717 | 2.228717 | 2.228717 | 2.228717 | 2.228717 | 2.228717 |
| Linear fit | 3.149233 | — | — | — | — | — | — | — | — | — |

### 400 ms ahead · 20 ms sampling · All starts vs. scratch · slow

Speed RMSE. Lower is better. The reference is **Scratch · slow**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.829085 | −0.909820 | 0/6 | 0 | −0.789775 | −0.964611 | −0.995022 | −0.973190 | −1.065567 | −0.670752 |
| Simulation + updates | 1.500484 | −0.581219 | 0/6 | 0 | −0.411870 | −0.715503 | −0.599799 | −0.582637 | −0.460158 | −0.717346 |
| Simulation frozen | 1.204695 | −0.285430 | 0/6 | 0 | −0.106894 | −0.636476 | −0.200416 | −0.502679 | −0.091403 | −0.174709 |
| Scratch · slow | 0.919265 | — | — | — | — | — | — | — | — | — |
| Simulation · slow | 1.597396 | −0.678131 | 0/6 | 0 | −0.377379 | −0.620684 | −0.872260 | −0.705273 | −0.773389 | −0.719798 |
| Last speed | 0.920516 | −0.001250 | 2/6 | 0 | 0.011015 | −0.002985 | −0.009187 | −0.006368 | 0.005299 | −0.005278 |
| Linear fit | 3.149233 | −2.229967 | 0/6 | 0 | −2.217701 | −2.231702 | −2.237903 | −2.235085 | −2.223418 | −2.233994 |

### 400 ms ahead · 20 ms sampling · record 1

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.301048 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.178780 | 0.122268 | 5/6 | 0 | 0.160607 | 0.059655 | 0.094910 | 0.358013 | 0.094877 | −0.034455 |
| Simulation frozen | 1.095014 | 0.206034 | 5/6 | 0 | 0.428685 | −0.335311 | 0.304518 | 0.327328 | 0.278777 | 0.232208 |
| Scratch · slow | 0.908519 | 0.392529 | 6/6 | 0 | 0.407485 | 0.351525 | 0.354259 | 0.570127 | 0.319910 | 0.351865 |
| Simulation · slow | 1.513085 | −0.212037 | 2/6 | 0 | 0.132800 | 0.030339 | −0.662587 | −0.268697 | −0.399664 | −0.104412 |
| Last speed | 0.911530 | 0.389518 | 6/6 | 0 | 0.411525 | 0.346167 | 0.342306 | 0.571388 | 0.317386 | 0.348335 |
| Linear fit | 3.164163 | −1.863115 | 0/6 | 0 | −1.841107 | −1.906466 | −1.910327 | −1.681244 | −1.935246 | −1.904297 |

### 400 ms ahead · 20 ms sampling · record 2

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 4.763219 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 3.371459 | 1.391760 | 6/6 | 0 | 1.278998 | 1.199132 | 1.873667 | 1.466883 | 2.495109 | 0.036774 |
| Simulation frozen | 1.933575 | 2.829645 | 6/6 | 0 | 2.397351 | 2.945417 | 3.448250 | 2.661431 | 3.595763 | 1.929657 |
| Scratch · slow | 1.681428 | 3.081792 | 6/6 | 0 | 2.447748 | 3.487590 | 3.603178 | 3.215919 | 3.641207 | 2.095109 |
| Simulation · slow | 3.633354 | 1.129865 | 5/6 | 0 | 1.696143 | 1.505261 | 1.071244 | 1.271022 | 1.446204 | −0.210682 |
| Last speed | 1.683519 | 3.079700 | 6/6 | 0 | 2.451737 | 3.478818 | 3.594555 | 3.217367 | 3.645509 | 2.090213 |
| Linear fit | 7.905363 | −3.142143 | 0/6 | 0 | −3.770107 | −2.743025 | −2.627288 | −3.004477 | −2.576334 | −4.131630 |

### 400 ms ahead · 20 ms sampling · record 3

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 0.384286 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.408085 | −0.023799 | 1/6 | 0 | 0.033128 | −0.033511 | −0.015146 | −0.079605 | −0.044014 | −0.003645 |
| Simulation frozen | 0.440629 | −0.056343 | 4/6 | 0 | 0.029059 | −0.314878 | 0.000524 | 0.002966 | −0.073211 | 0.017484 |
| Scratch · slow | 0.335703 | 0.048583 | 6/6 | 0 | 0.072077 | 0.029789 | 0.060198 | 0.020392 | 0.057672 | 0.051370 |
| Simulation · slow | 0.486613 | −0.102327 | 0/6 | 0 | −0.044800 | −0.175240 | −0.047866 | −0.112290 | −0.141545 | −0.092224 |
| Last speed | 0.344184 | 0.040102 | 6/6 | 0 | 0.063786 | 0.020513 | 0.048274 | 0.011467 | 0.050680 | 0.045893 |
| Linear fit | 0.791800 | −0.407513 | 0/6 | 0 | −0.383830 | −0.427102 | −0.399342 | −0.436148 | −0.396936 | −0.401723 |

### 400 ms ahead · 20 ms sampling · record 11

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.069055 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 0.970797 | 0.098258 | 5/6 | 0 | 0.190091 | 0.024186 | 0.059931 | 0.200957 | 0.169392 | −0.055008 |
| Simulation frozen | 0.987632 | 0.081423 | 4/6 | 0 | 0.339997 | −0.308230 | 0.180200 | −0.268859 | 0.431798 | 0.113632 |
| Scratch · slow | 0.620780 | 0.448275 | 6/6 | 0 | 0.454360 | 0.417983 | 0.448267 | 0.478416 | 0.558338 | 0.332287 |
| Simulation · slow | 0.806823 | 0.262232 | 6/6 | 0 | 0.290591 | 0.283518 | 0.195948 | 0.257044 | 0.379625 | 0.166666 |
| Last speed | 0.603361 | 0.465694 | 6/6 | 0 | 0.497854 | 0.437371 | 0.453751 | 0.480969 | 0.586114 | 0.338106 |
| Linear fit | 1.644393 | −0.575338 | 0/6 | 0 | −0.543179 | −0.603661 | −0.587282 | −0.560064 | −0.454919 | −0.702926 |

### 400 ms ahead · 20 ms sampling · record 12

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.627817 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.573301 | 0.054516 | 3/6 | 0 | 0.226705 | −0.003923 | −0.037248 | 0.006516 | 0.311681 | −0.176635 |
| Simulation frozen | 1.566626 | 0.061191 | 4/6 | 0 | 0.219314 | −0.346322 | 0.039537 | −0.370313 | 0.637692 | 0.187236 |
| Scratch · slow | 1.049897 | 0.577920 | 6/6 | 0 | 0.567208 | 0.536168 | 0.509205 | 0.581097 | 0.750708 | 0.523130 |
| Simulation · slow | 1.547105 | 0.080712 | 4/6 | 0 | −0.012751 | 0.075755 | 0.057067 | 0.192506 | 0.176271 | −0.004576 |
| Last speed | 1.059984 | 0.567832 | 6/6 | 0 | 0.579053 | 0.525262 | 0.490289 | 0.552921 | 0.754642 | 0.504827 |
| Linear fit | 2.240445 | −0.612628 | 0/6 | 0 | −0.601407 | −0.655199 | −0.690171 | −0.627540 | −0.425819 | −0.675634 |

### 400 ms ahead · 20 ms sampling · 2–4.9 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.890962 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.515112 | 0.375850 | 6/6 | 0 | 0.436096 | 0.270277 | 0.447216 | 0.416023 | 0.621031 | 0.064456 |
| Simulation frozen | 1.315215 | 0.575747 | 6/6 | 0 | 0.600552 | 0.245157 | 0.838737 | 0.430758 | 0.979772 | 0.359508 |
| Scratch · slow | 1.008000 | 0.882962 | 6/6 | 0 | 0.688325 | 0.986158 | 1.018614 | 1.046616 | 1.014093 | 0.543968 |
| Simulation · slow | 1.385792 | 0.505170 | 6/6 | 0 | 0.289529 | 0.738579 | 0.517413 | 0.720833 | 0.602082 | 0.162587 |
| Last speed | 1.015924 | 0.875038 | 6/6 | 0 | 0.696536 | 0.980098 | 1.001020 | 1.027948 | 1.012519 | 0.532110 |
| Linear fit | 2.714888 | −0.823926 | 0/6 | 0 | −1.002429 | −0.718867 | −0.697945 | −0.671016 | −0.686445 | −1.166854 |

### 400 ms ahead · 20 ms sampling · 5–9.5 s vs. scratch

Speed RMSE. Lower is better. The reference is **Scratch**.

| Method | Mean | Gain | Wins | Ties | 280 | 281 | 282 | 283 | 284 | 285 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scratch | 1.701038 | — | — | — | — | — | — | — | — | — |
| Simulation + updates | 1.430334 | 0.270705 | 5/6 | 0 | 0.331649 | 0.200267 | 0.365196 | 0.350911 | 0.539823 | −0.163619 |
| Simulation frozen | 1.108030 | 0.593008 | 6/6 | 0 | 0.709563 | 0.320889 | 0.701764 | 0.458389 | 0.856771 | 0.510670 |
| Scratch · slow | 0.848443 | 0.852595 | 6/6 | 0 | 0.814504 | 0.874617 | 0.904464 | 0.864971 | 0.983470 | 0.673543 |
| Simulation · slow | 1.627694 | 0.073344 | 4/6 | 0 | 0.492908 | 0.122903 | −0.099042 | 0.006759 | 0.080367 | −0.163831 |
| Last speed | 0.847271 | 0.853767 | 6/6 | 0 | 0.826186 | 0.871866 | 0.898470 | 0.863734 | 0.992013 | 0.670332 |
| Linear fit | 3.135688 | −1.434650 | 0/6 | 0 | −1.462231 | −1.416551 | −1.389947 | −1.424683 | −1.296404 | −1.618085 |

## Does replaying earlier experiences help?

Neither replay rule improved average early returns or learning on new arms over using recent experience alone. Keeping diverse examples protected prediction accuracy a little better than random replay.

Each learner gets a single life. Both replay rules store up to 16 blocks of 16 real commands and responses. One samples uniformly over the lifetime. The other favors blocks with different directions of weight change. Both replay the same number of examples at the same update rate. See the [design](episode-replay.md) and [raw trials](./data/episode-replay.json).

Averages per continuing return life. The paused copy has its own update history.

| Memory | Updates | Replayed blocks | Admissions | Rejections |
| --- | ---: | ---: | ---: | ---: |
| Weights frozen | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Recent only | 1200.000000 | 0.000000 | 0.000000 | 0.000000 |
| Uniform replay | 1200.000000 | 1169.000000 | 39.958333 | 34.041667 |
| Diverse replay | 1200.000000 | 1169.000000 | 36.791667 | 37.208333 |

### Returning bodies

Early reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.105026 | −0.097589 | 9/24 | 0 | −0.197177 | 0.142691 | −0.159185 | −0.087729 | −0.373797 | 0.089666 |
| Recent only | −0.007437 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.034259 | −0.026822 | 13/24 | 0 | 0.009729 | 0.056906 | −0.322577 | 0.169843 | −0.121101 | 0.046270 |
| Diverse replay | −0.079829 | −0.072391 | 10/24 | 0 | −0.211204 | 0.219348 | −0.237755 | 0.089302 | −0.228137 | −0.065903 |

### Learning on new arms

Carried minus fresh reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.009550 | 0.141935 | 17/24 | 0 | 0.162570 | 0.140124 | 0.100800 | 0.187784 | 0.066042 | 0.194290 |
| Recent only | −0.151486 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.170902 | −0.019416 | 10/24 | 0 | −0.078306 | −0.029488 | 0.012100 | −0.044025 | 0.006313 | 0.016908 |
| Diverse replay | −0.167801 | −0.016315 | 9/24 | 0 | −0.124965 | −0.002730 | 0.057451 | 0.041399 | −0.052058 | −0.016987 |

### Remembering a paused body

Return minus paused reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.044321 | 0.015904 | 12/24 | 0 | −0.122240 | 0.107539 | 0.035698 | 0.195769 | −0.175147 | 0.053804 |
| Recent only | −0.060225 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.071827 | −0.011602 | 12/24 | 0 | −0.053955 | 0.065326 | −0.049090 | 0.151812 | −0.100595 | −0.083112 |
| Diverse replay | −0.074934 | −0.014709 | 10/24 | 0 | −0.092175 | 0.227607 | −0.035279 | 0.095054 | −0.118707 | −0.164755 |

### New arms with experience

Early reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.202673 | 0.126376 | 19/24 | 0 | 0.117832 | 0.150869 | 0.128620 | 0.120395 | 0.058171 | 0.182368 |
| Recent only | −0.329049 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.347955 | −0.018906 | 10/24 | 0 | −0.078590 | −0.029711 | 0.017491 | −0.044312 | 0.004817 | 0.016868 |
| Diverse replay | −0.344854 | −0.015805 | 9/24 | 0 | −0.125249 | −0.002953 | 0.062842 | 0.041112 | −0.053555 | −0.017027 |

### New arms from birth

Early reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.193123 | −0.015559 | 11/24 | 0 | −0.044739 | 0.010745 | 0.027820 | −0.067389 | −0.007871 | −0.011922 |
| Recent only | −0.177564 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.177054 | 0.000510 | 8/24 | 6 | −0.000284 | −0.000224 | 0.005391 | −0.000287 | −0.001497 | −0.000040 |
| Diverse replay | −0.177054 | 0.000510 | 8/24 | 6 | −0.000284 | −0.000224 | 0.005391 | −0.000287 | −0.001497 | −0.000040 |

### Drone crashes

Crashes per life. Lower is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | 14.583333 | −0.333333 | 6/24 | 7 | −0.250000 | −0.750000 | −0.250000 | 0.000000 | 0.000000 | −0.750000 |
| Recent only | 14.250000 | — | — | — | — | — | — | — | — | — |
| Uniform replay | 14.500000 | −0.250000 | 7/24 | 7 | −0.750000 | −1.500000 | 0.500000 | 0.750000 | 0.250000 | −0.750000 |
| Diverse replay | 14.291667 | −0.041667 | 8/24 | 7 | −0.750000 | −0.750000 | 0.250000 | 0.750000 | 0.750000 | −0.500000 |

### Change in source error

Change in prediction RMSE. Lower is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | 0.000000 | 0.002559 | 24/24 | 0 | 0.001771 | 0.002303 | 0.003605 | 0.002266 | 0.002580 | 0.002831 |
| Recent only | 0.002559 | — | — | — | — | — | — | — | — | — |
| Uniform replay | 0.002907 | −0.000348 | 8/24 | 0 | −0.000654 | −0.000451 | −0.000477 | −0.000853 | 0.000284 | 0.000065 |
| Diverse replay | 0.002426 | 0.000133 | 12/24 | 0 | −0.000101 | −0.000094 | 0.000180 | −0.000075 | 0.000354 | 0.000534 |

### Full return visits

Reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.062227 | −0.042109 | 9/24 | 0 | −0.174427 | 0.211003 | −0.147923 | −0.022068 | −0.239808 | 0.120567 |
| Recent only | −0.020118 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.017072 | 0.003046 | 13/24 | 0 | −0.042879 | 0.163242 | −0.198502 | 0.117864 | −0.050848 | 0.029400 |
| Diverse replay | −0.066679 | −0.046561 | 9/24 | 0 | −0.094606 | 0.178075 | −0.188673 | −0.063766 | −0.102663 | −0.007737 |

### Full new visits with experience

Reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.090710 | 0.052707 | 14/24 | 0 | 0.010428 | 0.186468 | −0.011538 | 0.134352 | −0.045560 | 0.042090 |
| Recent only | −0.143417 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.160232 | −0.016814 | 10/24 | 0 | −0.033039 | 0.081743 | −0.063131 | −0.029424 | −0.054263 | −0.002773 |
| Diverse replay | −0.111573 | 0.031844 | 16/24 | 0 | −0.037254 | 0.140151 | −0.006114 | 0.084450 | 0.017978 | −0.008147 |

### Full new visits from birth

Reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.109166 | −0.077445 | 5/24 | 0 | −0.071945 | −0.059944 | −0.072742 | −0.184962 | −0.058110 | −0.016969 |
| Recent only | −0.031720 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.018325 | 0.013395 | 11/24 | 0 | −0.026732 | −0.039403 | 0.063626 | −0.010613 | 0.046060 | 0.047433 |
| Diverse replay | −0.018325 | 0.013395 | 11/24 | 0 | −0.026732 | −0.039403 | 0.063626 | −0.010613 | 0.046060 | 0.047433 |

### Returns vs. uniform replay

Early reward. Higher is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.105026 | −0.070767 | 10/24 | 0 | −0.206906 | 0.085785 | 0.163392 | −0.257572 | −0.252696 | 0.043396 |
| Recent only | −0.007437 | 0.026822 | 11/24 | 0 | −0.009729 | −0.056906 | 0.322577 | −0.169843 | 0.121101 | −0.046270 |
| Uniform replay | −0.034259 | — | — | — | — | — | — | — | — | — |
| Diverse replay | −0.079829 | −0.045570 | 11/24 | 0 | −0.220933 | 0.162442 | 0.084822 | −0.080541 | −0.107037 | −0.112172 |

### Learning on new arms vs. uniform replay

Carried minus fresh reward. Higher is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.009550 | 0.161351 | 19/24 | 0 | 0.240877 | 0.169612 | 0.088699 | 0.231809 | 0.059729 | 0.177382 |
| Recent only | −0.151486 | 0.019416 | 14/24 | 0 | 0.078306 | 0.029488 | −0.012100 | 0.044025 | −0.006313 | −0.016908 |
| Uniform replay | −0.170902 | — | — | — | — | — | — | — | — | — |
| Diverse replay | −0.167801 | 0.003101 | 12/24 | 0 | −0.046659 | 0.026758 | 0.045351 | 0.085423 | −0.058372 | −0.033896 |

### Retention vs. uniform replay

Return minus paused reward. Higher is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.044321 | 0.027506 | 14/24 | 0 | −0.068285 | 0.042213 | 0.084787 | 0.043957 | −0.074553 | 0.136916 |
| Recent only | −0.060225 | 0.011602 | 12/24 | 0 | 0.053955 | −0.065326 | 0.049090 | −0.151812 | 0.100595 | 0.083112 |
| Uniform replay | −0.071827 | — | — | — | — | — | — | — | — | — |
| Diverse replay | −0.074934 | −0.003107 | 13/24 | 0 | −0.038220 | 0.162282 | 0.013810 | −0.056758 | −0.018113 | −0.081644 |

### New ordinary arms vs. recent only

Carried minus fresh reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | 0.033055 | 0.178662 | 20/24 | 0 | 0.074719 | 0.093966 | 0.177708 | 0.246422 | 0.127516 | 0.351639 |
| Recent only | −0.145607 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.235120 | −0.089513 | 9/24 | 0 | −0.236573 | −0.053031 | −0.056976 | −0.080468 | −0.141268 | 0.031239 |
| Diverse replay | −0.236796 | −0.091189 | 7/24 | 0 | −0.348436 | −0.027375 | 0.086844 | −0.057571 | −0.164062 | −0.036532 |

### New ordinary arms vs. uniform replay

Carried minus fresh reward. Higher is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | 0.033055 | 0.268175 | 19/24 | 0 | 0.311293 | 0.146997 | 0.234685 | 0.326890 | 0.268784 | 0.320401 |
| Recent only | −0.145607 | 0.089513 | 15/24 | 0 | 0.236573 | 0.053031 | 0.056976 | 0.080468 | 0.141268 | −0.031239 |
| Uniform replay | −0.235120 | — | — | — | — | — | — | — | — | — |
| Diverse replay | −0.236796 | −0.001676 | 11/24 | 0 | −0.111863 | 0.025656 | 0.143820 | 0.022897 | −0.022794 | −0.067771 |

### New delayed arms vs. recent only

Carried minus fresh reward. Higher is better. The reference is **Recent only**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.064934 | 0.086852 | 15/24 | 0 | 0.228406 | 0.181951 | −0.029254 | 0.064081 | 0.021681 | 0.054245 |
| Recent only | −0.151786 | — | — | — | — | — | — | — | — | — |
| Uniform replay | −0.114165 | 0.037621 | 15/24 | 0 | 0.050726 | −0.025206 | 0.047513 | −0.003198 | 0.147341 | 0.008548 |
| Diverse replay | −0.118234 | 0.033552 | 12/24 | 0 | 0.080647 | −0.009596 | −0.044051 | 0.126668 | 0.044180 | 0.003463 |

### New delayed arms vs. uniform replay

Carried minus fresh reward. Higher is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | −0.064934 | 0.049231 | 11/24 | 0 | 0.177679 | 0.207157 | −0.076767 | 0.067279 | −0.125660 | 0.045697 |
| Recent only | −0.151786 | −0.037621 | 9/24 | 0 | −0.050726 | 0.025206 | −0.047513 | 0.003198 | −0.147341 | −0.008548 |
| Uniform replay | −0.114165 | — | — | — | — | — | — | — | — | — |
| Diverse replay | −0.118234 | −0.004069 | 14/24 | 0 | 0.029921 | 0.015610 | −0.091565 | 0.129866 | −0.103161 | −0.005085 |

### Source at birth vs. uniform replay

Prediction RMSE. Lower is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | 0.041578 | 0.000000 | 0/6 | 6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Recent only | 0.041578 | 0.000000 | 0/6 | 6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Uniform replay | 0.041578 | — | — | — | — | — | — | — | — | — |
| Diverse replay | 0.041578 | 0.000000 | 0/6 | 6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### Source after a life vs. uniform replay

Prediction RMSE. Lower is better. The reference is **Uniform replay**.

| Method | Mean | Gain | Wins | Ties | 260 | 261 | 262 | 263 | 264 | 265 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights frozen | 0.041578 | 0.002907 | 24/24 | 0 | 0.002425 | 0.002754 | 0.004082 | 0.003119 | 0.002297 | 0.002766 |
| Recent only | 0.044137 | 0.000348 | 16/24 | 0 | 0.000654 | 0.000451 | 0.000477 | 0.000853 | −0.000284 | −0.000065 |
| Uniform replay | 0.044485 | — | — | — | — | — | — | — | — | — |
| Diverse replay | 0.044004 | 0.000481 | 18/24 | 0 | 0.000553 | 0.000357 | 0.000657 | 0.000778 | 0.000071 | 0.000469 |

## Did longer forecasts help a second time?

The mix improved full visits on both routes. Early return control improved in six of six training runs on generated bodies and four on lab bodies. The joint test needed five on each.

Six new fits each ran eight new lives on both routes. We varied only the training schedule. The combined model still had 4,002 weights. Drone crashes also had to stay level or fall with slow updates. Zero motor input still crashed less often. See the [design](wire-confirm.md) and [raw trials](./data/wire-confirm.json).

### Lab · slow · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.645707 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.596204 | 0.049503 | 24/48 | 0 | −0.019866 | 0.151069 | −0.034677 | 0.009820 | 0.171814 | 0.018856 |
| No motor input | −0.805638 | −0.159932 | 9/48 | 0 | −0.302134 | −0.107855 | −0.230712 | −0.144375 | −0.086056 | −0.088458 |

### Lab · slow · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.019645 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.018368 | −0.038013 | 20/48 | 0 | −0.113134 | 0.046428 | −0.132138 | 0.043553 | −0.042767 | −0.030020 |
| No motor input | 0.000000 | −0.019645 | 20/48 | 0 | −0.117183 | 0.047692 | −0.086071 | 0.033471 | −0.013651 | 0.017875 |

### Lab · slow · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.675119 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.596818 | 0.078301 | 33/48 | 0 | 0.042492 | 0.095372 | 0.003567 | 0.061360 | 0.175096 | 0.091921 |
| No motor input | −0.795228 | −0.120109 | 11/48 | 0 | −0.151854 | −0.202590 | −0.121789 | −0.168613 | −0.004606 | −0.071201 |

### Lab · slow · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.501025 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.336015 | 0.165010 | 42/48 | 0 | 0.147905 | 0.253832 | 0.186705 | 0.132012 | 0.216638 | 0.052967 |
| No motor input | −0.648652 | −0.147627 | 10/48 | 0 | −0.108184 | −0.102684 | −0.142658 | −0.189638 | −0.171621 | −0.170973 |

### Lab · slow · Crashes

Crashes per life. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 23.791667 | — | — | — | — | — | — | — | — | — |
| Even mix | 23.416667 | 0.375000 | 23/48 | 8 | −0.250000 | 2.375000 | 1.125000 | 0.250000 | −1.000000 | −0.250000 |
| No motor input | 17.000000 | 6.791667 | 48/48 | 0 | 6.500000 | 8.000000 | 7.500000 | 7.125000 | 5.875000 | 5.750000 |

### Lab · frozen · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.567324 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.565626 | 0.001699 | 26/48 | 0 | 0.141068 | 0.037461 | 0.063622 | −0.080775 | −0.027745 | −0.123439 |
| No motor input | −0.805638 | −0.238314 | 7/48 | 0 | −0.225020 | −0.311038 | −0.166079 | −0.173899 | −0.250267 | −0.303582 |

### Lab · frozen · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.050302 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.033956 | −0.084258 | 16/48 | 0 | −0.134514 | −0.084605 | −0.028960 | −0.065055 | −0.106145 | −0.086264 |
| No motor input | 0.000000 | −0.050302 | 19/48 | 0 | −0.110876 | −0.042789 | −0.009434 | 0.016724 | −0.060424 | −0.095013 |

### Lab · frozen · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.656991 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.531751 | 0.125240 | 38/48 | 0 | 0.187701 | 0.196441 | 0.158871 | 0.068231 | 0.135320 | 0.004879 |
| No motor input | −0.795228 | −0.138237 | 5/48 | 0 | −0.082264 | −0.162990 | −0.059762 | −0.161562 | −0.120299 | −0.242546 |

### Lab · frozen · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.402267 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.271118 | 0.131149 | 44/48 | 0 | 0.111444 | 0.175730 | 0.174617 | 0.101120 | 0.138920 | 0.085063 |
| No motor input | −0.648652 | −0.246385 | 3/48 | 0 | −0.216134 | −0.233664 | −0.249688 | −0.264012 | −0.272738 | −0.242073 |

### Lab · frozen · Crashes

Crashes per life. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 23.229167 | — | — | — | — | — | — | — | — | — |
| Even mix | 23.708333 | −0.479167 | 15/48 | 8 | 0.250000 | 1.125000 | −0.750000 | 0.250000 | −2.000000 | −1.750000 |
| No motor input | 17.000000 | 6.229167 | 48/48 | 0 | 6.500000 | 7.250000 | 6.500000 | 7.000000 | 5.375000 | 4.750000 |

### Generated · slow · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.251894 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.430559 | 0.178666 | 40/48 | 0 | 0.222159 | 0.259414 | 0.160960 | 0.226089 | 0.098792 | 0.104580 |
| No motor input | −0.809121 | −1.061015 | 0/48 | 0 | −0.988756 | −1.118430 | −1.136200 | −0.926788 | −1.016847 | −1.179066 |

### Generated · slow · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.117839 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.092962 | 0.024877 | 25/48 | 0 | 0.015306 | 0.053217 | 0.024722 | 0.042778 | 0.007819 | 0.005419 |
| No motor input | 0.000000 | 0.117839 | 37/48 | 0 | 0.121724 | 0.128893 | 0.074361 | 0.129301 | 0.151992 | 0.100763 |

### Generated · slow · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.278936 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.467429 | 0.188493 | 39/48 | 0 | 0.111851 | 0.296714 | 0.323741 | 0.151012 | 0.142208 | 0.105430 |
| No motor input | −0.815799 | −1.094735 | 0/48 | 0 | −1.057200 | −1.138548 | −1.008661 | −1.067405 | −1.055386 | −1.241210 |

### Generated · slow · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.124265 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.247189 | 0.122924 | 40/48 | 0 | 0.177225 | 0.167153 | 0.155448 | 0.132539 | 0.006274 | 0.098902 |
| No motor input | −0.295916 | −0.420182 | 1/48 | 0 | −0.350460 | −0.398891 | −0.452440 | −0.384888 | −0.450758 | −0.483653 |

### Generated · frozen · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.278239 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.461288 | 0.183048 | 38/48 | 0 | 0.159104 | 0.178246 | 0.274023 | 0.235703 | 0.198342 | 0.052874 |
| No motor input | −0.809121 | −1.087360 | 0/48 | 0 | −1.105219 | −1.214845 | −1.069952 | −0.977662 | −0.972493 | −1.183990 |

### Generated · frozen · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.065431 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.010641 | 0.054791 | 30/48 | 0 | 0.023386 | 0.099407 | 0.082815 | 0.021769 | 0.058335 | 0.043031 |
| No motor input | 0.000000 | 0.065431 | 33/48 | 0 | 0.029645 | 0.122304 | 0.034785 | 0.039313 | 0.067823 | 0.098718 |

### Generated · frozen · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.322332 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.481231 | 0.158899 | 40/48 | 0 | 0.175409 | 0.113709 | 0.218099 | 0.202216 | 0.196682 | 0.047280 |
| No motor input | −0.815799 | −1.138131 | 0/48 | 0 | −1.096467 | −1.299267 | −1.150858 | −1.034213 | −1.001664 | −1.246315 |

### Generated · frozen · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 230 | 231 | 232 | 233 | 234 | 235 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.145821 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.256685 | 0.110864 | 37/48 | 0 | 0.092396 | 0.127544 | 0.119962 | 0.077573 | 0.125912 | 0.121800 |
| No motor input | −0.295916 | −0.441737 | 1/48 | 0 | −0.411872 | −0.443596 | −0.434962 | −0.438695 | −0.411606 | −0.509691 |

## Do the right signals get the weight?

Both target readings ranked first on 97.4% of tracker plans. Moving the weights one place hurt all 48 tracker visits and 44 of 48 arm visits. The arm rarely put both target readings first.

All copies use the same trained weights. We changed how each gain is applied, keeping the total with a rotation or the mean. A fourth copy kept the first plan’s gains. The evaluator identified target wires only after each visit. The original demonstration is excluded from all six new fits. See the [design](assignment.md) and [raw trials](./data/assignment.json).

Illustration only. These original eight tracker visits with archived weights from seed 200 are excluded from the new comparison.

| Body | Visits | Aligned | Rotated | Mean | First |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tracker | 8 | 0.146056 | −0.829376 | −0.590664 | 0.171239 |

### Tracker · full visit vs. rotated

Reward. Higher is better. The reference is **Rotated**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.165435 | 0.916978 | 48/48 | 0 | 0.909892 | 0.946695 | 0.884760 | 1.021639 | 0.882894 | 0.855989 |
| Rotated | −0.751543 | — | — | — | — | — | — | — | — | — |
| Mean | −0.620901 | 0.130641 | 35/48 | 0 | 0.045086 | 0.075617 | 0.195822 | 0.245033 | 0.141257 | 0.081033 |
| First plan | 0.157942 | 0.909485 | 48/48 | 0 | 0.888092 | 0.906285 | 0.889925 | 0.991331 | 0.902475 | 0.878802 |

### Tracker · full visit vs. mean

Reward. Higher is better. The reference is **Mean**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.165435 | 0.786337 | 48/48 | 0 | 0.864806 | 0.871078 | 0.688938 | 0.776606 | 0.741637 | 0.774956 |
| Rotated | −0.751543 | −0.130641 | 13/48 | 0 | −0.045086 | −0.075617 | −0.195822 | −0.245033 | −0.141257 | −0.081033 |
| Mean | −0.620901 | — | — | — | — | — | — | — | — | — |
| First plan | 0.157942 | 0.778843 | 48/48 | 0 | 0.843006 | 0.830667 | 0.694103 | 0.746297 | 0.761219 | 0.797769 |

### Tracker · full visit vs. first plan

Reward. Higher is better. The reference is **First plan**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.165435 | 0.007493 | 26/48 | 0 | 0.021800 | 0.040410 | −0.005164 | 0.030308 | −0.019581 | −0.022814 |
| Rotated | −0.751543 | −0.909485 | 0/48 | 0 | −0.888092 | −0.906285 | −0.889925 | −0.991331 | −0.902475 | −0.878802 |
| Mean | −0.620901 | −0.778843 | 0/48 | 0 | −0.843006 | −0.830667 | −0.694103 | −0.746297 | −0.761219 | −0.797769 |
| First plan | 0.157942 | — | — | — | — | — | — | — | — | — |

### Tracker · first five seconds vs. rotated

Reward. Higher is better. The reference is **Rotated**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.131682 | 0.730537 | 48/48 | 0 | 0.761182 | 0.759014 | 0.629658 | 0.800824 | 0.748580 | 0.683965 |
| Rotated | −0.598855 | — | — | — | — | — | — | — | — | — |
| Mean | −0.516272 | 0.082583 | 32/48 | 0 | 0.050915 | 0.096235 | 0.052524 | 0.107005 | 0.152245 | 0.036572 |
| First plan | 0.146487 | 0.745342 | 48/48 | 0 | 0.767936 | 0.766186 | 0.657185 | 0.785154 | 0.751374 | 0.744218 |

### Tracker · first five seconds vs. mean

Reward. Higher is better. The reference is **Mean**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.131682 | 0.647955 | 48/48 | 0 | 0.710268 | 0.662779 | 0.577133 | 0.693820 | 0.596335 | 0.647392 |
| Rotated | −0.598855 | −0.082583 | 16/48 | 0 | −0.050915 | −0.096235 | −0.052524 | −0.107005 | −0.152245 | −0.036572 |
| Mean | −0.516272 | — | — | — | — | — | — | — | — | — |
| First plan | 0.146487 | 0.662759 | 48/48 | 0 | 0.717021 | 0.669951 | 0.604661 | 0.678150 | 0.599129 | 0.707645 |

### Tracker · first five seconds vs. first plan

Reward. Higher is better. The reference is **First plan**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.131682 | −0.014805 | 20/48 | 0 | −0.006753 | −0.007172 | −0.027528 | 0.015670 | −0.002794 | −0.060253 |
| Rotated | −0.598855 | −0.745342 | 0/48 | 0 | −0.767936 | −0.766186 | −0.657185 | −0.785154 | −0.751374 | −0.744218 |
| Mean | −0.516272 | −0.662759 | 0/48 | 0 | −0.717021 | −0.669951 | −0.604661 | −0.678150 | −0.599129 | −0.707645 |
| First plan | 0.146487 | — | — | — | — | — | — | — | — | — |

### Tracker · last ten seconds vs. rotated

Reward. Higher is better. The reference is **Rotated**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.185942 | 1.000796 | 48/48 | 0 | 0.969610 | 1.004900 | 0.988612 | 1.088526 | 0.964335 | 0.988792 |
| Rotated | −0.814854 | — | — | — | — | — | — | — | — | — |
| Mean | −0.671602 | 0.143252 | 33/48 | 0 | 0.033814 | 0.099994 | 0.175716 | 0.322180 | 0.116623 | 0.111187 |
| First plan | 0.161877 | 0.976731 | 48/48 | 0 | 0.920252 | 0.951146 | 0.993613 | 1.053647 | 0.969447 | 0.972284 |

### Tracker · last ten seconds vs. mean

Reward. Higher is better. The reference is **Mean**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.185942 | 0.857543 | 48/48 | 0 | 0.935796 | 0.904906 | 0.812895 | 0.766346 | 0.847712 | 0.877606 |
| Rotated | −0.814854 | −0.143252 | 15/48 | 0 | −0.033814 | −0.099994 | −0.175716 | −0.322180 | −0.116623 | −0.111187 |
| Mean | −0.671602 | — | — | — | — | — | — | — | — | — |
| First plan | 0.161877 | 0.833479 | 48/48 | 0 | 0.886438 | 0.851152 | 0.817897 | 0.731467 | 0.852823 | 0.861097 |

### Tracker · last ten seconds vs. first plan

Reward. Higher is better. The reference is **First plan**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.185942 | 0.024064 | 28/48 | 0 | 0.049358 | 0.053754 | −0.005002 | 0.034879 | −0.005111 | 0.016508 |
| Rotated | −0.814854 | −0.976731 | 0/48 | 0 | −0.920252 | −0.951146 | −0.993613 | −1.053647 | −0.969447 | −0.972284 |
| Mean | −0.671602 | −0.833479 | 0/48 | 0 | −0.886438 | −0.851152 | −0.817897 | −0.731467 | −0.852823 | −0.861097 |
| First plan | 0.161877 | — | — | — | — | — | — | — | — | — |

### Tracker · mean weight per wire

Weight. Higher is better. The reference is **Other readings**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Other readings | 0.105460 | — | — | — | — | — | — | — | — | — |
| Offsets | 1.950370 | 1.844910 | 48/48 | 0 | 1.862617 | 1.834336 | 1.849373 | 1.827803 | 1.836572 | 1.858760 |

### Tracker · both offsets ranked first

Fraction of plans. Higher is better. The reference is **Random pair**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random pair | 0.166667 | — | — | — | — | — | — | — | — | — |
| Offsets | 0.974342 | 0.807675 | 48/48 | 0 | 0.816631 | 0.806789 | 0.811181 | 0.795791 | 0.803764 | 0.811892 |

### Arm · full visit vs. rotated

Reward. Higher is better. The reference is **Rotated**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.126059 | 0.321741 | 44/48 | 0 | 0.333114 | 0.312302 | 0.257645 | 0.361342 | 0.371751 | 0.294294 |
| Rotated | −0.447800 | — | — | — | — | — | — | — | — | — |
| Mean | −0.436059 | 0.011742 | 27/48 | 0 | 0.120969 | −0.152140 | 0.052514 | 0.109230 | 0.054855 | −0.114978 |
| First plan | −0.157384 | 0.290416 | 45/48 | 0 | 0.301269 | 0.275241 | 0.208602 | 0.361532 | 0.368340 | 0.227514 |

### Arm · full visit vs. mean

Reward. Higher is better. The reference is **Mean**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.126059 | 0.310000 | 48/48 | 0 | 0.212146 | 0.464442 | 0.205131 | 0.252112 | 0.316895 | 0.409272 |
| Rotated | −0.447800 | −0.011742 | 21/48 | 0 | −0.120969 | 0.152140 | −0.052514 | −0.109230 | −0.054855 | 0.114978 |
| Mean | −0.436059 | — | — | — | — | — | — | — | — | — |
| First plan | −0.157384 | 0.278675 | 44/48 | 0 | 0.180301 | 0.427381 | 0.156088 | 0.252302 | 0.313484 | 0.342492 |

### Arm · full visit vs. first plan

Reward. Higher is better. The reference is **First plan**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.126059 | 0.031325 | 28/48 | 0 | 0.031845 | 0.037060 | 0.049043 | −0.000190 | 0.003411 | 0.066780 |
| Rotated | −0.447800 | −0.290416 | 3/48 | 0 | −0.301269 | −0.275241 | −0.208602 | −0.361532 | −0.368340 | −0.227514 |
| Mean | −0.436059 | −0.278675 | 4/48 | 0 | −0.180301 | −0.427381 | −0.156088 | −0.252302 | −0.313484 | −0.342492 |
| First plan | −0.157384 | — | — | — | — | — | — | — | — | — |

### Arm · first five seconds vs. rotated

Reward. Higher is better. The reference is **Rotated**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.234404 | 0.309490 | 44/48 | 0 | 0.318962 | 0.210804 | 0.227649 | 0.438306 | 0.346011 | 0.315205 |
| Rotated | −0.543894 | — | — | — | — | — | — | — | — | — |
| Mean | −0.503074 | 0.040820 | 27/48 | 0 | 0.051402 | −0.052309 | 0.045483 | 0.212800 | 0.038348 | −0.050804 |
| First plan | −0.253431 | 0.290462 | 45/48 | 0 | 0.259789 | 0.225777 | 0.217838 | 0.354280 | 0.373182 | 0.311909 |

### Arm · first five seconds vs. mean

Reward. Higher is better. The reference is **Mean**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.234404 | 0.268669 | 46/48 | 0 | 0.267560 | 0.263113 | 0.182166 | 0.225506 | 0.307663 | 0.366009 |
| Rotated | −0.543894 | −0.040820 | 21/48 | 0 | −0.051402 | 0.052309 | −0.045483 | −0.212800 | −0.038348 | 0.050804 |
| Mean | −0.503074 | — | — | — | — | — | — | — | — | — |
| First plan | −0.253431 | 0.249642 | 44/48 | 0 | 0.208387 | 0.278086 | 0.172354 | 0.141480 | 0.334834 | 0.362713 |

### Arm · first five seconds vs. first plan

Reward. Higher is better. The reference is **First plan**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.234404 | 0.019027 | 24/48 | 3 | 0.059173 | −0.014973 | 0.009811 | 0.084026 | −0.027171 | 0.003296 |
| Rotated | −0.543894 | −0.290462 | 3/48 | 0 | −0.259789 | −0.225777 | −0.217838 | −0.354280 | −0.373182 | −0.311909 |
| Mean | −0.503074 | −0.249642 | 4/48 | 0 | −0.208387 | −0.278086 | −0.172354 | −0.141480 | −0.334834 | −0.362713 |
| First plan | −0.253431 | — | — | — | — | — | — | — | — | — |

### Arm · last ten seconds vs. rotated

Reward. Higher is better. The reference is **Rotated**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.101847 | 0.330378 | 44/48 | 0 | 0.250068 | 0.385956 | 0.326053 | 0.374044 | 0.350088 | 0.296062 |
| Rotated | −0.432226 | — | — | — | — | — | — | — | — | — |
| Mean | −0.428805 | 0.003420 | 28/48 | 0 | 0.124319 | −0.166815 | 0.109834 | 0.086806 | 0.014422 | −0.148044 |
| First plan | −0.167137 | 0.265089 | 40/48 | 0 | 0.175073 | 0.314537 | 0.246710 | 0.380340 | 0.325751 | 0.148124 |

### Arm · last ten seconds vs. mean

Reward. Higher is better. The reference is **Mean**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.101847 | 0.326958 | 44/48 | 0 | 0.125748 | 0.552771 | 0.216219 | 0.287238 | 0.335666 | 0.444105 |
| Rotated | −0.432226 | −0.003420 | 20/48 | 0 | −0.124319 | 0.166815 | −0.109834 | −0.086806 | −0.014422 | 0.148044 |
| Mean | −0.428805 | — | — | — | — | — | — | — | — | — |
| First plan | −0.167137 | 0.261669 | 40/48 | 0 | 0.050754 | 0.481352 | 0.136877 | 0.293534 | 0.311329 | 0.296167 |

### Arm · last ten seconds vs. first plan

Reward. Higher is better. The reference is **First plan**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | −0.101847 | 0.065289 | 32/48 | 0 | 0.074994 | 0.071419 | 0.079342 | −0.006296 | 0.024338 | 0.147938 |
| Rotated | −0.432226 | −0.265089 | 8/48 | 0 | −0.175073 | −0.314537 | −0.246710 | −0.380340 | −0.325751 | −0.148124 |
| Mean | −0.428805 | −0.261669 | 8/48 | 0 | −0.050754 | −0.481352 | −0.136877 | −0.293534 | −0.311329 | −0.296167 |
| First plan | −0.167137 | — | — | — | — | — | — | — | — | — |

### Arm · mean weight per wire

Weight. Higher is better. The reference is **Other readings**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Other readings | 1.261991 | — | — | — | — | — | — | — | — | — |
| Offsets | 1.801043 | 0.539053 | 48/48 | 0 | 0.529542 | 0.552598 | 0.533779 | 0.520851 | 0.534770 | 0.562776 |

### Arm · both offsets ranked first

Fraction of plans. Higher is better. The reference is **Random pair**.

| Method | Mean | Gain | Wins | Ties | 250 | 251 | 252 | 253 | 254 | 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random pair | 0.035714 | — | — | — | — | — | — | — | — | — |
| Offsets | 0.039297 | 0.003583 | 22/48 | 0 | 0.015235 | 0.008637 | 0.002425 | −0.011170 | −0.004064 | 0.010435 |

## Do longer forecasts reveal a motor delay?

Four-step training helped the delayed arm use its own history. It hurt the ordinary arm, where swapping in the wrong history improved predictions in all 48 trials.

Both arms have the same physics, starts and wiring. One delays commands by 100 ms. We measured the effects of opposite commands from matched poses, then tested control in separate visits. The same training data include several other delays. See the [design](delay-path.md) and [raw trials](./data/delay-path.json).

### Delayed arm · whole visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.038632 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.105405 | 0.066773 | 33/48 | 0 | 0.051158 | 0.056467 | 0.074041 | −0.007573 | 0.001792 | 0.224751 |
| Forecasts only | 0.098221 | 0.059589 | 33/48 | 0 | 0.026765 | 0.007604 | 0.036713 | 0.017539 | −0.002759 | 0.271672 |

### Delayed arm · first five seconds

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.098005 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.042353 | 0.055652 | 34/48 | 0 | 0.088162 | −0.014228 | 0.051851 | 0.030787 | 0.065116 | 0.112228 |
| Forecasts only | −0.038552 | 0.059454 | 32/48 | 0 | 0.074836 | −0.022655 | 0.016568 | 0.089220 | 0.097116 | 0.101636 |

### Ordinary arm · whole visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.217368 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.180265 | −0.037103 | 16/48 | 0 | −0.075638 | 0.064199 | −0.210336 | −0.049605 | −0.006965 | 0.055729 |
| Forecasts only | 0.141321 | −0.076047 | 14/48 | 0 | −0.074842 | −0.069465 | −0.086405 | −0.138319 | −0.034288 | −0.052961 |

### Ordinary arm · first five seconds

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.137145 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.082450 | −0.054695 | 19/48 | 0 | 0.003242 | 0.007902 | −0.055049 | −0.062654 | −0.163862 | −0.057750 |
| Forecasts only | 0.014840 | −0.122305 | 12/48 | 0 | −0.018467 | −0.103464 | −0.146890 | −0.162887 | −0.251157 | −0.050964 |

### Matched pose · Delayed arm · all training methods

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.060311 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.046569 | 0.013742 | 48/48 | 0 | 0.014540 | 0.010930 | 0.016720 | 0.012467 | 0.014330 | 0.013463 |
| Forecasts only | 0.045222 | 0.015089 | 48/48 | 0 | 0.014786 | 0.012165 | 0.018976 | 0.013542 | 0.016163 | 0.014900 |

### Matched pose · Delayed arm · cost of swapping

Swapped minus correct error. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.014917 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.008266 | 0.023183 | 48/48 | 0 | 0.027099 | 0.015757 | 0.028277 | 0.021790 | 0.023376 | 0.022797 |
| Forecasts only | 0.010297 | 0.025214 | 48/48 | 0 | 0.026973 | 0.018401 | 0.030685 | 0.023462 | 0.027914 | 0.023851 |

### Matched pose · Delayed arm · Measured history

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.083527 | −0.038132 | 0/48 | 0 | −0.039173 | −0.034871 | −0.040960 | −0.037499 | −0.037135 | −0.039156 |
| Swapped | 0.045394 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.083605 | −0.038211 | 0/48 | 0 | −0.039190 | −0.034711 | −0.040980 | −0.037347 | −0.037201 | −0.039835 |
| 200 ms | 0.087264 | −0.041870 | 0/48 | 0 | −0.042460 | −0.037841 | −0.044939 | −0.041279 | −0.040567 | −0.044133 |
| 400 ms | 0.076657 | −0.031263 | 0/48 | 0 | −0.032483 | −0.027482 | −0.033344 | −0.030601 | −0.032100 | −0.031567 |
| 800 ms | 0.060311 | −0.014917 | 0/48 | 0 | −0.016707 | −0.008725 | −0.019598 | −0.013652 | −0.017261 | −0.013559 |

### Matched pose · Delayed arm · Even mix

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.083527 | −0.028691 | 0/48 | 0 | −0.026614 | −0.030044 | −0.029403 | −0.028176 | −0.028089 | −0.029822 |
| Swapped | 0.054835 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.083631 | −0.028796 | 0/48 | 0 | −0.026610 | −0.029962 | −0.029567 | −0.028208 | −0.028294 | −0.030137 |
| 200 ms | 0.085589 | −0.030754 | 0/48 | 0 | −0.027942 | −0.032116 | −0.031210 | −0.030356 | −0.030388 | −0.032514 |
| 400 ms | 0.069653 | −0.014818 | 0/48 | 0 | −0.013233 | −0.017917 | −0.014416 | −0.013858 | −0.015507 | −0.013976 |
| 800 ms | 0.046569 | 0.008266 | 47/48 | 0 | 0.010393 | 0.007032 | 0.008679 | 0.008138 | 0.006114 | 0.009237 |

### Matched pose · Delayed arm · Forecasts only

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.083527 | −0.028007 | 0/48 | 0 | −0.026987 | −0.028636 | −0.029251 | −0.027579 | −0.025384 | −0.030205 |
| Swapped | 0.055519 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.083562 | −0.028043 | 0/48 | 0 | −0.026973 | −0.028388 | −0.029299 | −0.027524 | −0.025461 | −0.030613 |
| 200 ms | 0.085650 | −0.030130 | 0/48 | 0 | −0.028483 | −0.030794 | −0.030945 | −0.029438 | −0.027945 | −0.033179 |
| 400 ms | 0.068433 | −0.012914 | 1/48 | 0 | −0.012586 | −0.015432 | −0.012620 | −0.012259 | −0.011284 | −0.013302 |
| 800 ms | 0.045222 | 0.010297 | 48/48 | 0 | 0.010266 | 0.009676 | 0.011087 | 0.009810 | 0.010652 | 0.010292 |

### Matched pose · Ordinary arm · all training methods

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.179870 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.190888 | −0.011017 | 0/48 | 0 | −0.015192 | −0.004468 | −0.013235 | −0.010914 | −0.009875 | −0.012419 |
| Forecasts only | 0.190060 | −0.010190 | 0/48 | 0 | −0.012516 | −0.005836 | −0.011484 | −0.010495 | −0.010690 | −0.010118 |

### Matched pose · Ordinary arm · cost of swapping

Swapped minus correct error. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.017184 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.012719 | −0.029903 | 0/48 | 0 | −0.035037 | −0.020701 | −0.034090 | −0.029714 | −0.029957 | −0.029919 |
| Forecasts only | −0.017083 | −0.034267 | 0/48 | 0 | −0.037832 | −0.025858 | −0.038141 | −0.032448 | −0.037939 | −0.033386 |

### Matched pose · Ordinary arm · Measured history

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.227909 | −0.030854 | 0/48 | 0 | −0.030585 | −0.033441 | −0.028419 | −0.032516 | −0.027054 | −0.033111 |
| Swapped | 0.197054 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.227983 | −0.030929 | 0/48 | 0 | −0.030599 | −0.033280 | −0.028438 | −0.032363 | −0.027118 | −0.033773 |
| 200 ms | 0.228957 | −0.031902 | 0/48 | 0 | −0.031505 | −0.033946 | −0.029534 | −0.033440 | −0.027943 | −0.035046 |
| 400 ms | 0.206313 | −0.009259 | 5/48 | 0 | −0.008854 | −0.015043 | −0.005882 | −0.009925 | −0.005855 | −0.009995 |
| 800 ms | 0.179870 | 0.017184 | 48/48 | 0 | 0.019854 | 0.010033 | 0.020942 | 0.016623 | 0.019523 | 0.016129 |

### Matched pose · Ordinary arm · Even mix

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.227909 | −0.049740 | 0/48 | 0 | −0.050429 | −0.049675 | −0.049275 | −0.051315 | −0.047135 | −0.050611 |
| Swapped | 0.178169 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.228009 | −0.049840 | 0/48 | 0 | −0.050425 | −0.049591 | −0.049433 | −0.051347 | −0.047325 | −0.050919 |
| 200 ms | 0.228227 | −0.050058 | 0/48 | 0 | −0.050476 | −0.049816 | −0.049633 | −0.051614 | −0.047597 | −0.051213 |
| 400 ms | 0.212559 | −0.034390 | 0/48 | 0 | −0.037475 | −0.034180 | −0.034351 | −0.035721 | −0.030855 | −0.033760 |
| 800 ms | 0.190888 | −0.012719 | 0/48 | 0 | −0.015183 | −0.010668 | −0.013149 | −0.013090 | −0.010433 | −0.013790 |

### Matched pose · Ordinary arm · Forecasts only

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.227909 | −0.054932 | 0/48 | 0 | −0.055901 | −0.053464 | −0.055076 | −0.054469 | −0.054304 | −0.056378 |
| Swapped | 0.172977 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.227940 | −0.054963 | 0/48 | 0 | −0.055876 | −0.053213 | −0.055123 | −0.054414 | −0.054377 | −0.056777 |
| 200 ms | 0.228097 | −0.055120 | 0/48 | 0 | −0.055874 | −0.053485 | −0.055215 | −0.054508 | −0.054558 | −0.057082 |
| 400 ms | 0.211408 | −0.038431 | 0/48 | 0 | −0.041155 | −0.037549 | −0.038771 | −0.038265 | −0.037300 | −0.037544 |
| 800 ms | 0.190060 | −0.017083 | 0/48 | 0 | −0.017978 | −0.015825 | −0.017199 | −0.015824 | −0.018416 | −0.017257 |

### Matched pose · Difference between arms · all training methods

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.132274 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.160650 | −0.028376 | 0/48 | 0 | −0.032455 | −0.019683 | −0.031937 | −0.028455 | −0.028476 | −0.029251 |
| Forecasts only | 0.165764 | −0.033491 | 0/48 | 0 | −0.036330 | −0.025391 | −0.036616 | −0.031725 | −0.037324 | −0.033558 |

### Matched pose · Difference between arms · Measured history

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.144394 | — | — | — | — | — | — | — | — | — |
| 800 ms | 0.132274 | 0.012121 | 47/48 | 0 | 0.013930 | 0.005838 | 0.015273 | 0.011448 | 0.014558 | 0.011678 |

### Matched pose · Difference between arms · Even mix

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.144394 | — | — | — | — | — | — | — | — | — |
| 800 ms | 0.160650 | −0.016256 | 0/48 | 0 | −0.018525 | −0.013845 | −0.016664 | −0.017007 | −0.013918 | −0.017573 |

### Matched pose · Difference between arms · Forecasts only

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.144394 | — | — | — | — | — | — | — | — | — |
| 800 ms | 0.165764 | −0.021370 | 0/48 | 0 | −0.022400 | −0.019553 | −0.021343 | −0.020277 | −0.022766 | −0.021880 |

### Free motion · Delayed arm · all training methods

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.070273 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.069057 | 0.001216 | 25/48 | 0 | −0.001603 | 0.002875 | 0.000770 | −0.000112 | 0.001501 | 0.003863 |
| Forecasts only | 0.071925 | −0.001652 | 22/48 | 0 | −0.003227 | 0.002413 | −0.002999 | −0.002048 | −0.002919 | −0.001132 |

### Free motion · Delayed arm · cost of swapping

Swapped minus correct error. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.001241 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.005359 | −0.006600 | 12/48 | 0 | −0.008307 | 0.001826 | −0.011419 | −0.007961 | −0.005305 | −0.008433 |
| Forecasts only | −0.006406 | −0.007647 | 13/48 | 0 | −0.008697 | 0.001134 | −0.011660 | −0.009264 | −0.007673 | −0.009720 |

### Free motion · Delayed arm · Measured history

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081994 | −0.010480 | 9/48 | 0 | −0.006736 | −0.020040 | −0.010535 | −0.003575 | −0.013460 | −0.008534 |
| Swapped | 0.071514 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.082063 | −0.010550 | 9/48 | 0 | −0.006723 | −0.019937 | −0.010557 | −0.003493 | −0.013561 | −0.009027 |
| 200 ms | 0.089910 | −0.018397 | 4/48 | 0 | −0.018864 | −0.025031 | −0.017701 | −0.013212 | −0.015667 | −0.019905 |
| 400 ms | 0.082161 | −0.010647 | 10/48 | 0 | −0.003885 | −0.017864 | −0.013442 | −0.004655 | −0.012945 | −0.011093 |
| 800 ms | 0.070273 | 0.001241 | 24/48 | 0 | 0.002433 | −0.005170 | 0.003016 | 0.007124 | −0.002609 | 0.002650 |

### Free motion · Delayed arm · Even mix

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081994 | −0.018296 | 4/48 | 0 | −0.013440 | −0.021089 | −0.022725 | −0.011424 | −0.020267 | −0.020830 |
| Swapped | 0.063698 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.082099 | −0.018401 | 4/48 | 0 | −0.013440 | −0.021035 | −0.022908 | −0.011410 | −0.020572 | −0.021042 |
| 200 ms | 0.081957 | −0.018259 | 2/48 | 0 | −0.014360 | −0.019615 | −0.020609 | −0.013336 | −0.019514 | −0.022119 |
| 400 ms | 0.071932 | −0.008234 | 9/48 | 0 | −0.000221 | −0.009873 | −0.012976 | −0.002865 | −0.010580 | −0.012888 |
| 800 ms | 0.069057 | −0.005359 | 10/48 | 0 | −0.005874 | −0.003344 | −0.008403 | −0.000837 | −0.007914 | −0.005783 |

### Free motion · Delayed arm · Forecasts only

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081994 | −0.016475 | 4/48 | 0 | −0.012206 | −0.021318 | −0.019196 | −0.010792 | −0.018213 | −0.017122 |
| Swapped | 0.065519 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.082040 | −0.016521 | 4/48 | 0 | −0.012247 | −0.021170 | −0.019243 | −0.010729 | −0.018342 | −0.017395 |
| 200 ms | 0.081003 | −0.015484 | 4/48 | 0 | −0.012108 | −0.018221 | −0.015736 | −0.010404 | −0.017809 | −0.018629 |
| 400 ms | 0.072708 | −0.007189 | 14/48 | 0 | −0.000897 | −0.008833 | −0.011599 | −0.001258 | −0.009040 | −0.011506 |
| 800 ms | 0.071925 | −0.006406 | 10/48 | 0 | −0.006264 | −0.004036 | −0.008643 | −0.002140 | −0.010281 | −0.007071 |

### Free motion · Ordinary arm · all training methods

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.134246 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.153165 | −0.018919 | 0/48 | 0 | −0.018449 | −0.011614 | −0.024811 | −0.017974 | −0.020005 | −0.020660 |
| Forecasts only | 0.155802 | −0.021557 | 0/48 | 0 | −0.018302 | −0.017105 | −0.025489 | −0.021340 | −0.024339 | −0.022767 |

### Free motion · Ordinary arm · cost of swapping

Swapped minus correct error. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.041219 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.000950 | −0.042168 | 0/48 | 0 | −0.045731 | −0.031909 | −0.050360 | −0.041441 | −0.042770 | −0.040799 |
| Forecasts only | −0.007947 | −0.049166 | 0/48 | 0 | −0.048453 | −0.042680 | −0.054446 | −0.047400 | −0.053646 | −0.048372 |

### Free motion · Ordinary arm · Measured history

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.223838 | −0.048374 | 0/48 | 0 | −0.045941 | −0.053017 | −0.050546 | −0.043979 | −0.045172 | −0.051588 |
| Swapped | 0.175464 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.223905 | −0.048440 | 0/48 | 0 | −0.045928 | −0.052914 | −0.050568 | −0.043897 | −0.045270 | −0.052065 |
| 200 ms | 0.183960 | −0.008496 | 13/48 | 0 | −0.003244 | −0.017792 | −0.013727 | −0.001319 | −0.001926 | −0.012965 |
| 400 ms | 0.158038 | 0.017427 | 46/48 | 0 | 0.025601 | 0.005046 | 0.020436 | 0.016456 | 0.024323 | 0.012698 |
| 800 ms | 0.134246 | 0.041219 | 48/48 | 0 | 0.046108 | 0.030875 | 0.043740 | 0.041903 | 0.050034 | 0.034652 |

### Free motion · Ordinary arm · Even mix

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.223838 | −0.071623 | 0/48 | 0 | −0.073223 | −0.073312 | −0.076095 | −0.067447 | −0.067937 | −0.071726 |
| Swapped | 0.152215 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.223939 | −0.071724 | 0/48 | 0 | −0.073223 | −0.073258 | −0.076273 | −0.067432 | −0.068224 | −0.071934 |
| 200 ms | 0.191784 | −0.039569 | 0/48 | 0 | −0.041468 | −0.042207 | −0.048775 | −0.032184 | −0.030242 | −0.042534 |
| 400 ms | 0.171184 | −0.018969 | 1/48 | 0 | −0.018525 | −0.022086 | −0.021710 | −0.018165 | −0.009552 | −0.023775 |
| 800 ms | 0.153165 | −0.000950 | 21/48 | 0 | 0.000377 | −0.001035 | −0.006620 | 0.000462 | 0.007265 | −0.006147 |

### Free motion · Ordinary arm · Forecasts only

Action-effect RMSE. Lower is better. The reference is **Swapped**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.223838 | −0.075983 | 0/48 | 0 | −0.076093 | −0.078593 | −0.079503 | −0.070040 | −0.074479 | −0.077194 |
| Swapped | 0.147855 | — | — | — | — | — | — | — | — | — |
| 0 ms | 0.223880 | −0.076025 | 0/48 | 0 | −0.076120 | −0.078442 | −0.079550 | −0.069977 | −0.074603 | −0.077460 |
| 200 ms | 0.192154 | −0.044299 | 0/48 | 0 | −0.044621 | −0.049554 | −0.051777 | −0.036162 | −0.035570 | −0.048112 |
| 400 ms | 0.171344 | −0.023489 | 1/48 | 0 | −0.021228 | −0.028546 | −0.023496 | −0.022238 | −0.017046 | −0.028382 |
| 800 ms | 0.155802 | −0.007947 | 10/48 | 0 | −0.002345 | −0.011806 | −0.010706 | −0.005497 | −0.003611 | −0.013720 |

### Free motion · Difference between arms · all training methods

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.121908 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.160161 | −0.038253 | 0/48 | 0 | −0.040611 | −0.027356 | −0.049721 | −0.036685 | −0.040794 | −0.034351 |
| Forecasts only | 0.169726 | −0.047818 | 0/48 | 0 | −0.045824 | −0.039738 | −0.055593 | −0.044145 | −0.055178 | −0.046433 |

### Free motion · Difference between arms · Measured history

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.141893 | — | — | — | — | — | — | — | — | — |
| 800 ms | 0.121908 | 0.019985 | 42/48 | 0 | 0.023852 | 0.009465 | 0.024787 | 0.021015 | 0.031497 | 0.009291 |

### Free motion · Difference between arms · Even mix

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.141893 | — | — | — | — | — | — | — | — | — |
| 800 ms | 0.160161 | −0.018268 | 2/48 | 0 | −0.016758 | −0.017891 | −0.024934 | −0.015670 | −0.009297 | −0.025060 |

### Free motion · Difference between arms · Forecasts only

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 220 | 221 | 222 | 223 | 224 | 225 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.141893 | — | — | — | — | — | — | — | — | — |
| 800 ms | 0.169726 | −0.027834 | 0/48 | 0 | −0.021972 | −0.030273 | −0.030806 | −0.023130 | −0.023680 | −0.037143 |

## Do longer forecasts help the combined model?

Mixing one-step and four-step updates improved return control on both routes. The model still lost ground to its paused copy.

The same 4,002 weights predict motion and reward, and update the memory of each wire. A forecast block uses four recorded commands and its own predictions. We changed only the loss schedule. A forward pass through imagined states requires more work. See the [design](wire-path.md) and [raw trials](./data/wire-path.json).

### Lab · slow · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.636892 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.541348 | 0.095544 | 15/24 | 0 | 0.366046 | 0.000852 | 0.000141 | 0.093962 | −0.030812 | 0.143075 |
| Forecasts only | −0.503123 | 0.133769 | 18/24 | 0 | 0.240963 | 0.029130 | 0.200682 | 0.122672 | 0.055309 | 0.153859 |
| No motor input | −0.771986 | −0.135094 | 5/24 | 0 | 0.029030 | −0.199281 | −0.123597 | −0.172752 | −0.231370 | −0.112598 |

### Lab · slow · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.000417 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.021441 | −0.021858 | 10/24 | 0 | −0.020206 | 0.017621 | −0.167418 | 0.069626 | −0.028780 | −0.001993 |
| Forecasts only | 0.017961 | 0.017543 | 11/24 | 0 | −0.037047 | 0.050612 | −0.142138 | 0.079930 | 0.098144 | 0.055759 |
| No motor input | 0.000000 | −0.000417 | 15/24 | 0 | −0.011118 | −0.000438 | −0.090962 | 0.058428 | 0.008425 | 0.033159 |

### Lab · slow · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.644605 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.553089 | 0.091516 | 18/24 | 0 | 0.211718 | 0.006513 | 0.202296 | 0.055889 | 0.052880 | 0.019797 |
| Forecasts only | −0.560767 | 0.083838 | 17/24 | 0 | 0.077486 | −0.003779 | 0.211219 | 0.117507 | 0.102942 | −0.002346 |
| No motor input | −0.772889 | −0.128284 | 5/24 | 0 | −0.037394 | −0.160955 | −0.087293 | −0.162685 | −0.135563 | −0.185816 |

### Lab · slow · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.554778 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.373146 | 0.181632 | 24/24 | 0 | 0.183620 | 0.175480 | 0.260959 | 0.224199 | 0.112992 | 0.132540 |
| Forecasts only | −0.334976 | 0.219801 | 24/24 | 0 | 0.243373 | 0.299708 | 0.236724 | 0.247438 | 0.119559 | 0.172005 |
| No motor input | −0.648389 | −0.093612 | 7/24 | 0 | −0.029039 | −0.036101 | −0.095419 | −0.081751 | −0.173446 | −0.145912 |

### Lab · slow · Crashes

Crashes per life. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 23.750000 | — | — | — | — | — | — | — | — | — |
| Even mix | 23.458333 | 0.291667 | 12/24 | 5 | 0.750000 | 1.250000 | 0.750000 | −0.250000 | 1.000000 | −1.750000 |
| Forecasts only | 24.250000 | −0.500000 | 7/24 | 6 | 0.250000 | 0.250000 | −0.250000 | −1.250000 | −0.250000 | −1.750000 |
| No motor input | 17.000000 | 6.750000 | 24/24 | 0 | 6.250000 | 8.000000 | 6.750000 | 6.250000 | 7.250000 | 6.000000 |

### Lab · frozen · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.567651 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.526534 | 0.041116 | 15/24 | 0 | 0.053722 | −0.048137 | −0.031353 | 0.073151 | 0.099628 | 0.099684 |
| Forecasts only | −0.525841 | 0.041810 | 15/24 | 0 | −0.064514 | 0.101270 | 0.123001 | 0.028619 | 0.137100 | −0.074616 |
| No motor input | −0.771986 | −0.204336 | 5/24 | 0 | −0.282644 | −0.154305 | −0.201788 | −0.202497 | −0.161252 | −0.223529 |

### Lab · frozen · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.048753 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.006408 | −0.042345 | 9/24 | 0 | −0.080752 | −0.002917 | −0.203559 | −0.035441 | 0.026425 | 0.042173 |
| Forecasts only | 0.007240 | −0.041513 | 10/24 | 0 | −0.027945 | −0.034042 | −0.139736 | −0.082008 | 0.100173 | −0.065520 |
| No motor input | 0.000000 | −0.048753 | 9/24 | 0 | −0.117020 | −0.033754 | −0.092138 | −0.044743 | 0.018098 | −0.022963 |

### Lab · frozen · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.612805 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.518542 | 0.094264 | 19/24 | 0 | 0.122288 | 0.074013 | 0.048148 | 0.153751 | 0.092177 | 0.075206 |
| Forecasts only | −0.517941 | 0.094865 | 18/24 | 0 | 0.152402 | 0.121760 | 0.061751 | 0.097879 | 0.087554 | 0.047841 |
| No motor input | −0.772889 | −0.160084 | 2/24 | 0 | −0.158179 | −0.126566 | −0.202033 | −0.145416 | −0.136093 | −0.192215 |

### Lab · frozen · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.448479 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.308273 | 0.140206 | 22/24 | 0 | 0.219704 | 0.043737 | 0.123750 | 0.174949 | 0.125339 | 0.153756 |
| Forecasts only | −0.264711 | 0.183768 | 23/24 | 0 | 0.284508 | 0.103219 | 0.086788 | 0.210347 | 0.195415 | 0.222332 |
| No motor input | −0.648389 | −0.199910 | 3/24 | 0 | −0.122435 | −0.236381 | −0.274531 | −0.161414 | −0.187799 | −0.216900 |

### Lab · frozen · Crashes

Crashes per life. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 23.333333 | — | — | — | — | — | — | — | — | — |
| Even mix | 23.875000 | −0.541667 | 8/24 | 6 | −1.500000 | −0.750000 | −1.000000 | −0.250000 | 0.250000 | 0.000000 |
| Forecasts only | 24.041667 | −0.708333 | 4/24 | 7 | −1.500000 | 0.750000 | −0.750000 | −1.750000 | −0.500000 | −0.500000 |
| No motor input | 17.000000 | 6.333333 | 24/24 | 0 | 5.500000 | 7.750000 | 6.000000 | 5.750000 | 6.250000 | 6.750000 |

### Generated · slow · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.330534 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.494029 | 0.163495 | 19/24 | 0 | 0.449130 | 0.082891 | 0.077733 | 0.157286 | 0.049544 | 0.164386 |
| Forecasts only | 0.510231 | 0.179697 | 20/24 | 0 | 0.391702 | 0.156285 | 0.046082 | 0.199678 | 0.112757 | 0.171677 |
| No motor input | −0.793451 | −1.123985 | 0/24 | 0 | −0.767499 | −1.164511 | −1.187936 | −1.128053 | −1.318622 | −1.177290 |

### Generated · slow · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.055407 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.074472 | −0.019066 | 12/24 | 0 | 0.184816 | −0.183295 | −0.026667 | −0.017643 | −0.025356 | −0.046250 |
| Forecasts only | −0.058667 | −0.003260 | 14/24 | 0 | 0.117026 | −0.119110 | −0.017442 | 0.063667 | 0.023485 | −0.087188 |
| No motor input | 0.000000 | 0.055407 | 18/24 | 0 | 0.172092 | −0.017775 | 0.020018 | 0.153598 | −0.003826 | 0.008333 |

### Generated · slow · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.412122 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.559986 | 0.147864 | 23/24 | 0 | 0.322322 | 0.143957 | 0.102077 | 0.104671 | 0.039566 | 0.174591 |
| Forecasts only | 0.538517 | 0.126395 | 22/24 | 0 | 0.276873 | 0.105399 | 0.089169 | 0.089474 | 0.059781 | 0.137674 |
| No motor input | −0.794599 | −1.206721 | 0/24 | 0 | −0.928311 | −1.228824 | −1.197889 | −1.241100 | −1.383025 | −1.261177 |

### Generated · slow · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.184156 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.266164 | 0.082008 | 18/24 | 0 | −0.027155 | 0.056732 | 0.051336 | 0.117285 | 0.190572 | 0.103278 |
| Forecasts only | 0.271322 | 0.087166 | 17/24 | 0 | −0.043022 | 0.106216 | −0.047294 | 0.188562 | 0.135752 | 0.182779 |
| No motor input | −0.283369 | −0.467525 | 0/24 | 0 | −0.499632 | −0.519873 | −0.383301 | −0.348341 | −0.531016 | −0.522989 |

### Generated · frozen · Returns

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.392099 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.459175 | 0.067075 | 15/24 | 0 | −0.001484 | 0.084439 | 0.043071 | 0.056297 | 0.120408 | 0.099721 |
| Forecasts only | 0.474565 | 0.082466 | 19/24 | 0 | 0.076074 | 0.118705 | 0.082927 | 0.042703 | 0.064987 | 0.109401 |
| No motor input | −0.793451 | −1.185551 | 0/24 | 0 | −1.043697 | −1.230266 | −1.145217 | −1.264712 | −1.214211 | −1.215201 |

### Generated · frozen · Retention

Return minus paused reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.030498 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.053144 | −0.022646 | 7/24 | 0 | 0.011494 | −0.136756 | 0.027231 | −0.030008 | 0.038937 | −0.046773 |
| Forecasts only | −0.048427 | −0.017928 | 10/24 | 0 | 0.115245 | −0.105346 | 0.062090 | −0.020364 | −0.084249 | −0.074946 |
| No motor input | 0.000000 | 0.030498 | 13/24 | 0 | 0.061275 | −0.042735 | 0.061148 | 0.038433 | 0.012819 | 0.052050 |

### Generated · frozen · Full returns

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.418622 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.504849 | 0.086227 | 20/24 | 0 | 0.048439 | 0.046813 | 0.057820 | 0.121811 | 0.133039 | 0.109437 |
| Forecasts only | 0.519138 | 0.100516 | 22/24 | 0 | 0.083038 | 0.114005 | 0.042462 | 0.100652 | 0.115767 | 0.147172 |
| No motor input | −0.794599 | −1.213221 | 0/24 | 0 | −1.063878 | −1.302064 | −1.191204 | −1.230275 | −1.213708 | −1.278198 |

### Generated · frozen · First encounters

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 190 | 191 | 192 | 193 | 194 | 195 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.226772 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.278543 | 0.051771 | 16/24 | 0 | 0.008237 | 0.040709 | 0.002376 | 0.031317 | 0.130334 | 0.097652 |
| Forecasts only | 0.304565 | 0.077793 | 20/24 | 0 | −0.019109 | 0.103966 | 0.041431 | 0.089052 | 0.157238 | 0.094181 |
| No motor input | −0.283369 | −0.510141 | 0/24 | 0 | −0.518540 | −0.561682 | −0.456980 | −0.469742 | −0.496792 | −0.557112 |

## Can it infer a hidden motor delay?

Training with delays helped the delayed arm. When we matched both arms at rest, giving the model the wrong history improved its delayed-arm predictions in every trial.

We held opposite commands for 200 ms and compared their measured effects. Fixed training used no added delay. Varied training included several delays but never 100 ms. Swapped histories come from the other arm under exactly the same commands. See the [design](delay-check.md) and [raw trials](./data/delay-check.json).

### Free motion · Delayed arm vs. varied · swapped

Action-effect RMSE. Lower is better. The reference is **Varied · swapped**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081454 | −0.012411 | 7/48 | 0 | −0.012787 | −0.014840 | −0.013210 | −0.010334 | −0.015944 | −0.007354 |
| Fixed · 0 ms | 0.081636 | −0.012593 | 7/48 | 0 | −0.012697 | −0.015010 | −0.013371 | −0.010289 | −0.017336 | −0.006856 |
| Fixed · 200 ms | 0.178346 | −0.109303 | 0/48 | 0 | −0.101229 | −0.127097 | −0.107566 | −0.108394 | −0.121872 | −0.089664 |
| Fixed · 400 ms | 0.162340 | −0.093298 | 0/48 | 0 | −0.079620 | −0.098353 | −0.105453 | −0.096244 | −0.094187 | −0.085930 |
| Fixed · 800 ms | 0.137120 | −0.068077 | 0/48 | 0 | −0.066117 | −0.075019 | −0.063656 | −0.072130 | −0.069109 | −0.062433 |
| Fixed · swapped | 0.169452 | −0.100410 | 0/48 | 0 | −0.092235 | −0.107912 | −0.096697 | −0.101490 | −0.096948 | −0.107177 |
| Varied · 0 ms | 0.081458 | −0.012416 | 6/48 | 0 | −0.012688 | −0.014858 | −0.012937 | −0.010339 | −0.016286 | −0.007387 |
| Varied · 200 ms | 0.088141 | −0.019099 | 1/48 | 0 | −0.020690 | −0.020902 | −0.020631 | −0.018236 | −0.020686 | −0.013448 |
| Varied · 400 ms | 0.078275 | −0.009232 | 12/48 | 0 | −0.010128 | −0.009842 | −0.016948 | −0.009918 | −0.007983 | −0.000576 |
| Varied · 800 ms | 0.067892 | 0.001150 | 27/48 | 0 | 0.000154 | −0.001949 | 0.001357 | 0.001848 | −0.001161 | 0.006652 |
| Varied · swapped | 0.069042 | — | — | — | — | — | — | — | — | — |

### Free motion · Delayed arm vs. varied · 0 ms

Action-effect RMSE. Lower is better. The reference is **Varied · 0 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081454 | 0.000005 | 24/48 | 0 | −0.000099 | 0.000018 | −0.000273 | 0.000005 | 0.000343 | 0.000033 |
| Fixed · 0 ms | 0.081636 | −0.000177 | 23/48 | 0 | −0.000009 | −0.000152 | −0.000434 | 0.000050 | −0.001049 | 0.000530 |
| Fixed · 200 ms | 0.178346 | −0.096888 | 0/48 | 0 | −0.088541 | −0.112238 | −0.094629 | −0.098055 | −0.105585 | −0.082277 |
| Fixed · 400 ms | 0.162340 | −0.080882 | 0/48 | 0 | −0.066932 | −0.083494 | −0.092515 | −0.085905 | −0.077901 | −0.078543 |
| Fixed · 800 ms | 0.137120 | −0.055661 | 0/48 | 0 | −0.053429 | −0.060161 | −0.050719 | −0.061791 | −0.052823 | −0.055046 |
| Fixed · swapped | 0.169452 | −0.087994 | 0/48 | 0 | −0.079547 | −0.093054 | −0.083760 | −0.091151 | −0.080661 | −0.099791 |
| Varied · 0 ms | 0.081458 | — | — | — | — | — | — | — | — | — |
| Varied · 200 ms | 0.088141 | −0.006683 | 10/48 | 0 | −0.008002 | −0.006043 | −0.007694 | −0.007897 | −0.004400 | −0.006062 |
| Varied · 400 ms | 0.078275 | 0.003184 | 28/48 | 0 | 0.002560 | 0.005017 | −0.004011 | 0.000421 | 0.008304 | 0.006811 |
| Varied · 800 ms | 0.067892 | 0.013566 | 46/48 | 0 | 0.012842 | 0.012909 | 0.014294 | 0.012187 | 0.015126 | 0.014039 |
| Varied · swapped | 0.069042 | 0.012416 | 42/48 | 0 | 0.012688 | 0.014858 | 0.012937 | 0.010339 | 0.016286 | 0.007387 |

### Free motion · Delayed arm vs. fixed · 800 ms

Action-effect RMSE. Lower is better. The reference is **Fixed · 800 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081454 | 0.055666 | 48/48 | 0 | 0.053330 | 0.060179 | 0.050445 | 0.061796 | 0.053166 | 0.055079 |
| Fixed · 0 ms | 0.081636 | 0.055484 | 48/48 | 0 | 0.053420 | 0.060009 | 0.050284 | 0.061841 | 0.051774 | 0.055577 |
| Fixed · 200 ms | 0.178346 | −0.041226 | 3/48 | 0 | −0.035112 | −0.052077 | −0.043911 | −0.036264 | −0.052762 | −0.027231 |
| Fixed · 400 ms | 0.162340 | −0.025220 | 4/48 | 0 | −0.013502 | −0.023334 | −0.041797 | −0.024113 | −0.025078 | −0.023497 |
| Fixed · 800 ms | 0.137120 | — | — | — | — | — | — | — | — | — |
| Fixed · swapped | 0.169452 | −0.032332 | 1/48 | 0 | −0.026118 | −0.032893 | −0.033041 | −0.029359 | −0.027839 | −0.044744 |
| Varied · 0 ms | 0.081458 | 0.055661 | 48/48 | 0 | 0.053429 | 0.060161 | 0.050719 | 0.061791 | 0.052823 | 0.055046 |
| Varied · 200 ms | 0.088141 | 0.048979 | 48/48 | 0 | 0.045427 | 0.054118 | 0.043025 | 0.053894 | 0.048423 | 0.048985 |
| Varied · 400 ms | 0.078275 | 0.058845 | 48/48 | 0 | 0.055989 | 0.065178 | 0.046708 | 0.062212 | 0.061127 | 0.061858 |
| Varied · 800 ms | 0.067892 | 0.069228 | 48/48 | 0 | 0.066271 | 0.073070 | 0.065013 | 0.073978 | 0.067948 | 0.069085 |
| Varied · swapped | 0.069042 | 0.068077 | 48/48 | 0 | 0.066117 | 0.075019 | 0.063656 | 0.072130 | 0.069109 | 0.062433 |

### Free motion · Delayed arm vs. no effect

Action-effect RMSE. Lower is better. The reference is **No effect**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.081454 | — | — | — | — | — | — | — | — | — |
| Fixed · 0 ms | 0.081636 | −0.000182 | 26/48 | 0 | 0.000090 | −0.000170 | −0.000161 | 0.000045 | −0.001392 | 0.000497 |
| Fixed · 200 ms | 0.178346 | −0.096892 | 0/48 | 0 | −0.088442 | −0.112257 | −0.094356 | −0.098060 | −0.105928 | −0.082310 |
| Fixed · 400 ms | 0.162340 | −0.080886 | 0/48 | 0 | −0.066833 | −0.083513 | −0.092242 | −0.085910 | −0.078244 | −0.078576 |
| Fixed · 800 ms | 0.137120 | −0.055666 | 0/48 | 0 | −0.053330 | −0.060179 | −0.050445 | −0.061796 | −0.053166 | −0.055079 |
| Fixed · swapped | 0.169452 | −0.087998 | 0/48 | 0 | −0.079448 | −0.093072 | −0.083487 | −0.091156 | −0.081004 | −0.099824 |
| Varied · 0 ms | 0.081458 | −0.000005 | 24/48 | 0 | 0.000099 | −0.000018 | 0.000273 | −0.000005 | −0.000343 | −0.000033 |
| Varied · 200 ms | 0.088141 | −0.006687 | 11/48 | 0 | −0.007903 | −0.006062 | −0.007420 | −0.007902 | −0.004742 | −0.006095 |
| Varied · 400 ms | 0.078275 | 0.003179 | 27/48 | 0 | 0.002659 | 0.004998 | −0.003737 | 0.000416 | 0.007961 | 0.006778 |
| Varied · 800 ms | 0.067892 | 0.013562 | 44/48 | 0 | 0.012940 | 0.012891 | 0.014568 | 0.012182 | 0.014783 | 0.014006 |
| Varied · swapped | 0.069042 | 0.012411 | 41/48 | 0 | 0.012787 | 0.014840 | 0.013210 | 0.010334 | 0.015944 | 0.007354 |

### Free motion · Ordinary arm vs. varied · swapped

Action-effect RMSE. Lower is better. The reference is **Varied · swapped**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.222340 | −0.050309 | 0/48 | 0 | −0.047620 | −0.050163 | −0.050488 | −0.049229 | −0.052637 | −0.051715 |
| Fixed · 0 ms | 0.222492 | −0.050461 | 0/48 | 0 | −0.047526 | −0.050313 | −0.050639 | −0.049184 | −0.053913 | −0.051192 |
| Fixed · 200 ms | 0.168634 | 0.003397 | 27/48 | 0 | 0.001936 | 0.000023 | 0.005169 | −0.001690 | 0.010980 | 0.003963 |
| Fixed · 400 ms | 0.131817 | 0.040214 | 48/48 | 0 | 0.039721 | 0.044824 | 0.039188 | 0.033759 | 0.046827 | 0.036964 |
| Fixed · 800 ms | 0.113800 | 0.058231 | 48/48 | 0 | 0.059557 | 0.053684 | 0.066558 | 0.054444 | 0.066492 | 0.048653 |
| Fixed · swapped | 0.243008 | −0.070977 | 0/48 | 0 | −0.066462 | −0.074814 | −0.064184 | −0.074623 | −0.072986 | −0.072792 |
| Varied · 0 ms | 0.222339 | −0.050307 | 0/48 | 0 | −0.047516 | −0.050181 | −0.050205 | −0.049228 | −0.052968 | −0.051748 |
| Varied · 200 ms | 0.185615 | −0.013584 | 3/48 | 0 | −0.013207 | −0.013036 | −0.011331 | −0.014738 | −0.015935 | −0.013259 |
| Varied · 400 ms | 0.158832 | 0.013200 | 45/48 | 0 | 0.012511 | 0.013738 | 0.012254 | 0.011813 | 0.012988 | 0.015894 |
| Varied · 800 ms | 0.135177 | 0.036854 | 48/48 | 0 | 0.036820 | 0.030603 | 0.039635 | 0.037375 | 0.038564 | 0.038128 |
| Varied · swapped | 0.172031 | — | — | — | — | — | — | — | — | — |

### Free motion · Ordinary arm vs. varied · 0 ms

Action-effect RMSE. Lower is better. The reference is **Varied · 0 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.222340 | −0.000001 | 24/48 | 0 | −0.000104 | 0.000018 | −0.000283 | −0.000001 | 0.000330 | 0.000033 |
| Fixed · 0 ms | 0.222492 | −0.000154 | 23/48 | 0 | −0.000010 | −0.000132 | −0.000434 | 0.000044 | −0.000945 | 0.000556 |
| Fixed · 200 ms | 0.168634 | 0.053704 | 48/48 | 0 | 0.049452 | 0.050204 | 0.055373 | 0.047538 | 0.063947 | 0.055711 |
| Fixed · 400 ms | 0.131817 | 0.090521 | 48/48 | 0 | 0.087237 | 0.095005 | 0.089393 | 0.082987 | 0.099795 | 0.088712 |
| Fixed · 800 ms | 0.113800 | 0.108539 | 48/48 | 0 | 0.107073 | 0.103864 | 0.116763 | 0.103671 | 0.119460 | 0.100401 |
| Fixed · swapped | 0.243008 | −0.020670 | 1/48 | 0 | −0.018946 | −0.024634 | −0.013979 | −0.025396 | −0.020018 | −0.021044 |
| Varied · 0 ms | 0.222339 | — | — | — | — | — | — | — | — | — |
| Varied · 200 ms | 0.185615 | 0.036723 | 48/48 | 0 | 0.034309 | 0.037145 | 0.038874 | 0.034490 | 0.037032 | 0.038489 |
| Varied · 400 ms | 0.158832 | 0.063507 | 48/48 | 0 | 0.060027 | 0.063918 | 0.062459 | 0.061040 | 0.065955 | 0.067642 |
| Varied · 800 ms | 0.135177 | 0.087162 | 48/48 | 0 | 0.084336 | 0.080783 | 0.089840 | 0.086603 | 0.091532 | 0.089876 |
| Varied · swapped | 0.172031 | 0.050307 | 48/48 | 0 | 0.047516 | 0.050181 | 0.050205 | 0.049228 | 0.052968 | 0.051748 |

### Free motion · Ordinary arm vs. fixed · 800 ms

Action-effect RMSE. Lower is better. The reference is **Fixed · 800 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.222340 | −0.108540 | 0/48 | 0 | −0.107177 | −0.103846 | −0.117046 | −0.103672 | −0.119129 | −0.100368 |
| Fixed · 0 ms | 0.222492 | −0.108692 | 0/48 | 0 | −0.107083 | −0.103996 | −0.117197 | −0.103628 | −0.120405 | −0.099845 |
| Fixed · 200 ms | 0.168634 | −0.054834 | 0/48 | 0 | −0.057621 | −0.053660 | −0.061390 | −0.056133 | −0.055512 | −0.044690 |
| Fixed · 400 ms | 0.131817 | −0.018017 | 6/48 | 0 | −0.019836 | −0.008859 | −0.027370 | −0.020684 | −0.019665 | −0.011690 |
| Fixed · 800 ms | 0.113800 | — | — | — | — | — | — | — | — | — |
| Fixed · swapped | 0.243008 | −0.129208 | 0/48 | 0 | −0.126019 | −0.128498 | −0.130742 | −0.129067 | −0.139478 | −0.121445 |
| Varied · 0 ms | 0.222339 | −0.108539 | 0/48 | 0 | −0.107073 | −0.103864 | −0.116763 | −0.103671 | −0.119460 | −0.100401 |
| Varied · 200 ms | 0.185615 | −0.071815 | 0/48 | 0 | −0.072764 | −0.066719 | −0.077889 | −0.069181 | −0.082428 | −0.061912 |
| Varied · 400 ms | 0.158832 | −0.045032 | 0/48 | 0 | −0.047046 | −0.039946 | −0.054304 | −0.042631 | −0.053504 | −0.032759 |
| Varied · 800 ms | 0.135177 | −0.021377 | 5/48 | 0 | −0.022737 | −0.023081 | −0.026923 | −0.017069 | −0.027928 | −0.010525 |
| Varied · swapped | 0.172031 | −0.058231 | 0/48 | 0 | −0.059557 | −0.053684 | −0.066558 | −0.054444 | −0.066492 | −0.048653 |

### Free motion · Ordinary arm vs. no effect

Action-effect RMSE. Lower is better. The reference is **No effect**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.222340 | — | — | — | — | — | — | — | — | — |
| Fixed · 0 ms | 0.222492 | −0.000152 | 26/48 | 0 | 0.000094 | −0.000150 | −0.000151 | 0.000045 | −0.001275 | 0.000523 |
| Fixed · 200 ms | 0.168634 | 0.053706 | 48/48 | 0 | 0.049557 | 0.050186 | 0.055656 | 0.047539 | 0.063617 | 0.055679 |
| Fixed · 400 ms | 0.131817 | 0.090523 | 48/48 | 0 | 0.087342 | 0.094987 | 0.089676 | 0.082988 | 0.099464 | 0.088679 |
| Fixed · 800 ms | 0.113800 | 0.108540 | 48/48 | 0 | 0.107177 | 0.103846 | 0.117046 | 0.103672 | 0.119129 | 0.100368 |
| Fixed · swapped | 0.243008 | −0.020668 | 1/48 | 0 | −0.018842 | −0.024652 | −0.013696 | −0.025395 | −0.020348 | −0.021077 |
| Varied · 0 ms | 0.222339 | 0.000001 | 24/48 | 0 | 0.000104 | −0.000018 | 0.000283 | 0.000001 | −0.000330 | −0.000033 |
| Varied · 200 ms | 0.185615 | 0.036724 | 48/48 | 0 | 0.034413 | 0.037127 | 0.039157 | 0.034491 | 0.036702 | 0.038457 |
| Varied · 400 ms | 0.158832 | 0.063508 | 48/48 | 0 | 0.060131 | 0.063900 | 0.062742 | 0.061042 | 0.065625 | 0.067610 |
| Varied · 800 ms | 0.135177 | 0.087163 | 48/48 | 0 | 0.084440 | 0.080765 | 0.090123 | 0.086604 | 0.091202 | 0.089843 |
| Varied · swapped | 0.172031 | 0.050309 | 48/48 | 0 | 0.047620 | 0.050163 | 0.050488 | 0.049229 | 0.052637 | 0.051715 |

### Free motion · Difference between arms vs. no difference

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.140938 | — | — | — | — | — | — | — | — | — |
| Fixed · 800 ms | 0.184634 | −0.043696 | 2/48 | 0 | −0.042025 | −0.042633 | −0.027879 | −0.057811 | −0.035030 | −0.056796 |
| Varied · 800 ms | 0.124220 | 0.016718 | 46/48 | 0 | 0.015234 | 0.011512 | 0.019229 | 0.019713 | 0.016548 | 0.018072 |

### Matched pose · Delayed arm vs. varied · swapped

Action-effect RMSE. Lower is better. The reference is **Varied · swapped**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.082055 | −0.034055 | 0/48 | 0 | −0.036476 | −0.033013 | −0.032635 | −0.037118 | −0.033079 | −0.032011 |
| Fixed · 0 ms | 0.082185 | −0.034185 | 0/48 | 0 | −0.036355 | −0.032966 | −0.032876 | −0.037088 | −0.034342 | −0.031481 |
| Fixed · 200 ms | 0.102346 | −0.054346 | 0/48 | 0 | −0.053748 | −0.057034 | −0.053442 | −0.056378 | −0.054695 | −0.050777 |
| Fixed · 400 ms | 0.112212 | −0.064212 | 0/48 | 0 | −0.071770 | −0.062948 | −0.065646 | −0.071362 | −0.052973 | −0.060571 |
| Fixed · 800 ms | 0.101024 | −0.053024 | 0/48 | 0 | −0.059597 | −0.058741 | −0.051884 | −0.053230 | −0.044797 | −0.049897 |
| Fixed · swapped | 0.070003 | −0.022003 | 0/48 | 0 | −0.022844 | −0.025808 | −0.026105 | −0.023579 | −0.017388 | −0.016294 |
| Varied · 0 ms | 0.082035 | −0.034034 | 0/48 | 0 | −0.036344 | −0.033003 | −0.032181 | −0.037230 | −0.033395 | −0.032055 |
| Varied · 200 ms | 0.085419 | −0.037419 | 0/48 | 0 | −0.039111 | −0.037130 | −0.035874 | −0.040554 | −0.036331 | −0.035516 |
| Varied · 400 ms | 0.074852 | −0.026852 | 0/48 | 0 | −0.033311 | −0.025020 | −0.027151 | −0.029736 | −0.022143 | −0.023752 |
| Varied · 800 ms | 0.060306 | −0.012306 | 0/48 | 0 | −0.017711 | −0.012018 | −0.013255 | −0.012618 | −0.007838 | −0.010399 |
| Varied · swapped | 0.048000 | — | — | — | — | — | — | — | — | — |

### Matched pose · Delayed arm vs. varied · 0 ms

Action-effect RMSE. Lower is better. The reference is **Varied · 0 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.082055 | −0.000021 | 27/48 | 0 | −0.000132 | −0.000011 | −0.000454 | 0.000112 | 0.000316 | 0.000044 |
| Fixed · 0 ms | 0.082185 | −0.000150 | 23/48 | 0 | −0.000012 | 0.000037 | −0.000696 | 0.000142 | −0.000947 | 0.000573 |
| Fixed · 200 ms | 0.102346 | −0.020311 | 0/48 | 0 | −0.017405 | −0.024032 | −0.021261 | −0.019147 | −0.021300 | −0.018723 |
| Fixed · 400 ms | 0.112212 | −0.030177 | 1/48 | 0 | −0.035427 | −0.029946 | −0.033466 | −0.034131 | −0.019578 | −0.028517 |
| Fixed · 800 ms | 0.101024 | −0.018990 | 1/48 | 0 | −0.023254 | −0.025739 | −0.019703 | −0.015999 | −0.011402 | −0.017842 |
| Fixed · swapped | 0.070003 | 0.012031 | 42/48 | 0 | 0.013500 | 0.007194 | 0.006076 | 0.013651 | 0.016006 | 0.015761 |
| Varied · 0 ms | 0.082035 | — | — | — | — | — | — | — | — | — |
| Varied · 200 ms | 0.085419 | −0.003385 | 0/48 | 0 | −0.002767 | −0.004128 | −0.003694 | −0.003323 | −0.002936 | −0.003461 |
| Varied · 400 ms | 0.074852 | 0.007182 | 45/48 | 0 | 0.003033 | 0.007983 | 0.005030 | 0.007494 | 0.011252 | 0.008302 |
| Varied · 800 ms | 0.060306 | 0.021728 | 48/48 | 0 | 0.018633 | 0.020984 | 0.018926 | 0.024613 | 0.025557 | 0.021656 |
| Varied · swapped | 0.048000 | 0.034034 | 48/48 | 0 | 0.036344 | 0.033003 | 0.032181 | 0.037230 | 0.033395 | 0.032055 |

### Matched pose · Delayed arm vs. fixed · 800 ms

Action-effect RMSE. Lower is better. The reference is **Fixed · 800 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.082055 | 0.018969 | 47/48 | 0 | 0.023122 | 0.025728 | 0.019249 | 0.016111 | 0.011718 | 0.017887 |
| Fixed · 0 ms | 0.082185 | 0.018840 | 47/48 | 0 | 0.023242 | 0.025775 | 0.019008 | 0.016141 | 0.010455 | 0.018416 |
| Fixed · 200 ms | 0.102346 | −0.001321 | 24/48 | 0 | 0.005849 | 0.001707 | −0.001558 | −0.003148 | −0.009898 | −0.000880 |
| Fixed · 400 ms | 0.112212 | −0.011188 | 11/48 | 0 | −0.012173 | −0.004207 | −0.013763 | −0.018132 | −0.008176 | −0.010674 |
| Fixed · 800 ms | 0.101024 | — | — | — | — | — | — | — | — | — |
| Fixed · swapped | 0.070003 | 0.031021 | 48/48 | 0 | 0.036753 | 0.032933 | 0.025779 | 0.029651 | 0.027408 | 0.033603 |
| Varied · 0 ms | 0.082035 | 0.018990 | 47/48 | 0 | 0.023254 | 0.025739 | 0.019703 | 0.015999 | 0.011402 | 0.017842 |
| Varied · 200 ms | 0.085419 | 0.015605 | 45/48 | 0 | 0.020487 | 0.021611 | 0.016010 | 0.012676 | 0.008466 | 0.014381 |
| Varied · 400 ms | 0.074852 | 0.026172 | 48/48 | 0 | 0.026287 | 0.033721 | 0.024733 | 0.023493 | 0.022654 | 0.026145 |
| Varied · 800 ms | 0.060306 | 0.040718 | 48/48 | 0 | 0.041886 | 0.046723 | 0.038629 | 0.040612 | 0.036959 | 0.039499 |
| Varied · swapped | 0.048000 | 0.053024 | 48/48 | 0 | 0.059597 | 0.058741 | 0.051884 | 0.053230 | 0.044797 | 0.049897 |

### Matched pose · Delayed arm vs. no effect

Action-effect RMSE. Lower is better. The reference is **No effect**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.082055 | — | — | — | — | — | — | — | — | — |
| Fixed · 0 ms | 0.082185 | −0.000130 | 24/48 | 0 | 0.000121 | 0.000047 | −0.000242 | 0.000030 | −0.001263 | 0.000529 |
| Fixed · 200 ms | 0.102346 | −0.020291 | 0/48 | 0 | −0.017272 | −0.024021 | −0.020807 | −0.019259 | −0.021617 | −0.018767 |
| Fixed · 400 ms | 0.112212 | −0.030157 | 1/48 | 0 | −0.035294 | −0.029935 | −0.033012 | −0.034243 | −0.019894 | −0.028561 |
| Fixed · 800 ms | 0.101024 | −0.018969 | 1/48 | 0 | −0.023122 | −0.025728 | −0.019249 | −0.016111 | −0.011718 | −0.017887 |
| Fixed · swapped | 0.070003 | 0.012052 | 42/48 | 0 | 0.013632 | 0.007205 | 0.006529 | 0.013539 | 0.015690 | 0.015717 |
| Varied · 0 ms | 0.082035 | 0.000021 | 21/48 | 0 | 0.000132 | 0.000011 | 0.000454 | −0.000112 | −0.000316 | −0.000044 |
| Varied · 200 ms | 0.085419 | −0.003364 | 0/48 | 0 | −0.002635 | −0.004117 | −0.003240 | −0.003435 | −0.003253 | −0.003505 |
| Varied · 400 ms | 0.074852 | 0.007203 | 46/48 | 0 | 0.003165 | 0.007993 | 0.005484 | 0.007382 | 0.010936 | 0.008258 |
| Varied · 800 ms | 0.060306 | 0.021749 | 48/48 | 0 | 0.018765 | 0.020995 | 0.019380 | 0.024501 | 0.025241 | 0.021612 |
| Varied · swapped | 0.048000 | 0.034055 | 48/48 | 0 | 0.036476 | 0.033013 | 0.032635 | 0.037118 | 0.033079 | 0.032011 |

### Matched pose · Ordinary arm vs. varied · swapped

Action-effect RMSE. Lower is better. The reference is **Varied · swapped**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.224060 | −0.028617 | 0/48 | 0 | −0.026569 | −0.027084 | −0.026307 | −0.031386 | −0.033231 | −0.027126 |
| Fixed · 0 ms | 0.224159 | −0.028716 | 0/48 | 0 | −0.026438 | −0.027018 | −0.026541 | −0.031357 | −0.034372 | −0.026570 |
| Fixed · 200 ms | 0.231852 | −0.036409 | 0/48 | 0 | −0.033760 | −0.035902 | −0.034132 | −0.038998 | −0.041852 | −0.033811 |
| Fixed · 400 ms | 0.175882 | 0.019561 | 46/48 | 0 | 0.021157 | 0.029080 | 0.013837 | 0.022719 | 0.010255 | 0.020320 |
| Fixed · 800 ms | 0.125719 | 0.069724 | 48/48 | 0 | 0.072744 | 0.075086 | 0.065300 | 0.073900 | 0.061051 | 0.070265 |
| Fixed · swapped | 0.227493 | −0.032050 | 0/48 | 0 | −0.035315 | −0.034784 | −0.029647 | −0.032550 | −0.029471 | −0.030532 |
| Varied · 0 ms | 0.224032 | −0.028589 | 0/48 | 0 | −0.026425 | −0.027073 | −0.025841 | −0.031494 | −0.033535 | −0.027170 |
| Varied · 200 ms | 0.224889 | −0.029446 | 0/48 | 0 | −0.027213 | −0.028223 | −0.026733 | −0.032288 | −0.034139 | −0.028083 |
| Varied · 400 ms | 0.204962 | −0.009519 | 1/48 | 0 | −0.006072 | −0.006504 | −0.008703 | −0.011968 | −0.014716 | −0.009150 |
| Varied · 800 ms | 0.182177 | 0.013266 | 48/48 | 0 | 0.019319 | 0.012553 | 0.014825 | 0.013351 | 0.007791 | 0.011754 |
| Varied · swapped | 0.195443 | — | — | — | — | — | — | — | — | — |

### Matched pose · Ordinary arm vs. varied · 0 ms

Action-effect RMSE. Lower is better. The reference is **Varied · 0 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.224060 | −0.000028 | 27/48 | 0 | −0.000145 | −0.000011 | −0.000466 | 0.000107 | 0.000304 | 0.000044 |
| Fixed · 0 ms | 0.224159 | −0.000127 | 23/48 | 0 | −0.000013 | 0.000055 | −0.000700 | 0.000137 | −0.000837 | 0.000600 |
| Fixed · 200 ms | 0.231852 | −0.007820 | 0/48 | 0 | −0.007336 | −0.008830 | −0.008291 | −0.007505 | −0.008317 | −0.006641 |
| Fixed · 400 ms | 0.175882 | 0.048151 | 48/48 | 0 | 0.047582 | 0.056152 | 0.039678 | 0.054213 | 0.043790 | 0.047490 |
| Fixed · 800 ms | 0.125719 | 0.098314 | 48/48 | 0 | 0.099168 | 0.102159 | 0.091141 | 0.105393 | 0.094586 | 0.097434 |
| Fixed · swapped | 0.227493 | −0.003461 | 14/48 | 0 | −0.008891 | −0.007712 | −0.003807 | −0.001057 | 0.004064 | −0.003362 |
| Varied · 0 ms | 0.224032 | — | — | — | — | — | — | — | — | — |
| Varied · 200 ms | 0.224889 | −0.000857 | 0/48 | 0 | −0.000788 | −0.001150 | −0.000892 | −0.000795 | −0.000604 | −0.000913 |
| Varied · 400 ms | 0.204962 | 0.019071 | 48/48 | 0 | 0.020353 | 0.020569 | 0.017138 | 0.019525 | 0.018819 | 0.018020 |
| Varied · 800 ms | 0.182177 | 0.041855 | 48/48 | 0 | 0.045744 | 0.039626 | 0.040666 | 0.044844 | 0.041326 | 0.038924 |
| Varied · swapped | 0.195443 | 0.028589 | 48/48 | 0 | 0.026425 | 0.027073 | 0.025841 | 0.031494 | 0.033535 | 0.027170 |

### Matched pose · Ordinary arm vs. fixed · 800 ms

Action-effect RMSE. Lower is better. The reference is **Fixed · 800 ms**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.224060 | −0.098341 | 0/48 | 0 | −0.099313 | −0.102170 | −0.091607 | −0.105286 | −0.094282 | −0.097390 |
| Fixed · 0 ms | 0.224159 | −0.098440 | 0/48 | 0 | −0.099181 | −0.102104 | −0.091841 | −0.105256 | −0.095424 | −0.096835 |
| Fixed · 200 ms | 0.231852 | −0.106134 | 0/48 | 0 | −0.106504 | −0.110989 | −0.099432 | −0.112898 | −0.102903 | −0.104076 |
| Fixed · 400 ms | 0.175882 | −0.050163 | 0/48 | 0 | −0.051587 | −0.046006 | −0.051464 | −0.051180 | −0.050796 | −0.049945 |
| Fixed · 800 ms | 0.125719 | — | — | — | — | — | — | — | — | — |
| Fixed · swapped | 0.227493 | −0.101774 | 0/48 | 0 | −0.108059 | −0.109870 | −0.094948 | −0.106450 | −0.090522 | −0.100796 |
| Varied · 0 ms | 0.224032 | −0.098314 | 0/48 | 0 | −0.099168 | −0.102159 | −0.091141 | −0.105393 | −0.094586 | −0.097434 |
| Varied · 200 ms | 0.224889 | −0.099171 | 0/48 | 0 | −0.099956 | −0.103309 | −0.092033 | −0.106188 | −0.095190 | −0.098348 |
| Varied · 400 ms | 0.204962 | −0.079243 | 0/48 | 0 | −0.078815 | −0.081590 | −0.074003 | −0.085868 | −0.075767 | −0.079415 |
| Varied · 800 ms | 0.182177 | −0.056459 | 0/48 | 0 | −0.053424 | −0.062533 | −0.050475 | −0.060549 | −0.053260 | −0.058511 |
| Varied · swapped | 0.195443 | −0.069724 | 0/48 | 0 | −0.072744 | −0.075086 | −0.065300 | −0.073900 | −0.061051 | −0.070265 |

### Matched pose · Ordinary arm vs. no effect

Action-effect RMSE. Lower is better. The reference is **No effect**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No effect | 0.224060 | — | — | — | — | — | — | — | — | — |
| Fixed · 0 ms | 0.224159 | −0.000099 | 24/48 | 0 | 0.000132 | 0.000066 | −0.000234 | 0.000030 | −0.001142 | 0.000556 |
| Fixed · 200 ms | 0.231852 | −0.007792 | 0/48 | 0 | −0.007191 | −0.008819 | −0.007824 | −0.007612 | −0.008622 | −0.006685 |
| Fixed · 400 ms | 0.175882 | 0.048178 | 48/48 | 0 | 0.047726 | 0.056163 | 0.040144 | 0.054106 | 0.043486 | 0.047446 |
| Fixed · 800 ms | 0.125719 | 0.098341 | 48/48 | 0 | 0.099313 | 0.102170 | 0.091607 | 0.105286 | 0.094282 | 0.097390 |
| Fixed · swapped | 0.227493 | −0.003433 | 14/48 | 0 | −0.008746 | −0.007701 | −0.003340 | −0.001164 | 0.003759 | −0.003406 |
| Varied · 0 ms | 0.224032 | 0.000028 | 21/48 | 0 | 0.000145 | 0.000011 | 0.000466 | −0.000107 | −0.000304 | −0.000044 |
| Varied · 200 ms | 0.224889 | −0.000829 | 11/48 | 0 | −0.000643 | −0.001139 | −0.000426 | −0.000902 | −0.000909 | −0.000957 |
| Varied · 400 ms | 0.204962 | 0.019098 | 48/48 | 0 | 0.020498 | 0.020580 | 0.017604 | 0.019418 | 0.018515 | 0.017976 |
| Varied · 800 ms | 0.182177 | 0.041883 | 48/48 | 0 | 0.045889 | 0.039636 | 0.041132 | 0.044737 | 0.041022 | 0.038880 |
| Varied · swapped | 0.195443 | 0.028617 | 48/48 | 0 | 0.026569 | 0.027084 | 0.026307 | 0.031386 | 0.033231 | 0.027126 |

### Matched pose · Difference between arms vs. no difference

Action-effect RMSE. Lower is better. The reference is **No difference**.

| Method | Mean | Gain | Wins | Ties | 210 | 211 | 212 | 213 | 214 | 215 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No difference | 0.142016 | — | — | — | — | — | — | — | — | — |
| Fixed · 800 ms | 0.104594 | 0.037422 | 48/48 | 0 | 0.041255 | 0.029178 | 0.030094 | 0.043780 | 0.039641 | 0.040585 |
| Varied · 800 ms | 0.133164 | 0.008853 | 46/48 | 0 | 0.013626 | 0.008275 | 0.010227 | 0.009663 | 0.003637 | 0.007688 |

## Do relative sensor weights help again?

The change helped all five planned tests with fresh training runs. It also helped with reassigned goals. The three balancing and flight tasks still trailed zero commands.

One network scores each sensor from its past motion. The other subtracts the mean score across sensors before weighting them. Both use the same eight recent rewards. Each generated trial averages four physical families. The native bodies are scored separately. See the [design](center-check.md) and [raw trials](./data/center-check.json).

### Smaller extra readings

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.038249 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.101416 | 0.139665 | 43/48 | 0 | 0.158463 | 0.079092 | 0.190415 | 0.113256 | 0.138198 | 0.158566 |

### Smaller extra readings · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.692245 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.002164 | 0.690082 | 48/48 | 0 | 0.851275 | 0.397403 | 0.530050 | 0.753231 | 0.742772 | 0.865759 |

### Original units

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.010530 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.214062 | 0.203532 | 46/48 | 0 | 0.241758 | 0.149376 | 0.139969 | 0.192510 | 0.250185 | 0.247393 |

### Original units · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.538569 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.158477 | 0.380092 | 45/48 | 0 | 0.572168 | 0.119206 | 0.106928 | 0.430678 | 0.471785 | 0.579787 |

### Random units

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.174183 | — | — | — | — | — | — | — | — | — |
| Centered motion | −0.063091 | 0.111093 | 40/48 | 0 | 0.080935 | 0.092855 | 0.161636 | 0.110017 | 0.129308 | 0.091805 |

### Random units · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.579029 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.172755 | 0.406275 | 45/48 | 0 | 0.565242 | 0.177864 | 0.208112 | 0.408243 | 0.542159 | 0.536026 |

### Robot arm

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.254673 | — | — | — | — | — | — | — | — | — |
| Centered motion | −0.095148 | 0.159525 | 42/48 | 0 | 0.245857 | 0.118859 | 0.147647 | 0.109737 | 0.174519 | 0.160531 |
| No motor input | −0.783340 | −0.528668 | 4/48 | 0 | −0.370479 | −0.513033 | −0.560246 | −0.667105 | −0.448271 | −0.612871 |

### Robot arm · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.593840 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.256023 | 0.337816 | 45/48 | 0 | 0.497004 | 0.003910 | 0.222609 | 0.409117 | 0.398277 | 0.495980 |

### Tracker

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.204737 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.146123 | 0.350859 | 48/48 | 0 | 0.363780 | 0.252978 | 0.370620 | 0.331596 | 0.387293 | 0.398890 |
| No motor input | −0.374164 | −0.169427 | 11/48 | 0 | −0.127770 | −0.289215 | −0.146649 | −0.247300 | −0.186822 | −0.018807 |

### Tracker · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.662027 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.444677 | 0.217350 | 35/48 | 0 | 0.412232 | −0.050746 | −0.010886 | 0.273821 | 0.315892 | 0.363790 |

### Reassigned reward

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.118567 | — | — | — | — | — | — | — | — | — |
| Centered motion | −0.028312 | 0.090255 | 35/48 | 0 | 0.208570 | 0.076943 | 0.006911 | 0.012438 | 0.147092 | 0.089575 |

### Reassigned reward · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.539910 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.169962 | 0.369948 | 45/48 | 0 | 0.560017 | 0.118665 | 0.100607 | 0.426650 | 0.453236 | 0.560512 |

### Planar drone

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.881104 | — | — | — | — | — | — | — | — | — |
| Centered motion | −0.885327 | −0.004223 | 24/48 | 0 | −0.011583 | 0.003649 | −0.008016 | 0.003924 | −0.002257 | −0.011057 |
| No motor input | −0.843124 | 0.037980 | 40/48 | 0 | 0.002138 | 0.043087 | 0.052349 | 0.039515 | 0.048206 | 0.042582 |

### Planar drone · crashes or falls

Events in 20 seconds. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 12.791667 | — | — | — | — | — | — | — | — | — |
| Centered motion | 13.312500 | −0.520833 | 9/48 | 14 | −0.750000 | 0.125000 | −0.875000 | −0.250000 | −1.375000 | 0.000000 |
| No motor input | 9.000000 | 3.791667 | 48/48 | 0 | 3.250000 | 4.500000 | 3.375000 | 3.875000 | 3.250000 | 4.500000 |

### Planar drone · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.574622 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.172591 | 0.402031 | 48/48 | 0 | 0.505076 | 0.170682 | 0.330339 | 0.450439 | 0.462489 | 0.493164 |

### Cart and pole

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.449469 | — | — | — | — | — | — | — | — | — |
| Centered motion | −0.438488 | 0.010981 | 23/48 | 0 | −0.050883 | 0.043040 | −0.036703 | 0.053874 | 0.013564 | 0.042994 |
| No motor input | −0.097567 | 0.351902 | 48/48 | 0 | 0.316827 | 0.395919 | 0.334685 | 0.358136 | 0.345550 | 0.360295 |

### Cart and pole · crashes or falls

Events in 20 seconds. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 14.208333 | — | — | — | — | — | — | — | — | — |
| Centered motion | 14.166667 | 0.041667 | 14/48 | 19 | −0.750000 | 0.375000 | −0.375000 | 0.375000 | 0.250000 | 0.375000 |
| No motor input | 10.666667 | 3.541667 | 48/48 | 0 | 3.250000 | 4.000000 | 3.250000 | 3.625000 | 3.500000 | 3.625000 |

### Cart and pole · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.537322 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.114549 | 0.422774 | 48/48 | 0 | 0.562819 | 0.202816 | 0.366119 | 0.442971 | 0.455878 | 0.506038 |

### Quadcopter

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.544967 | — | — | — | — | — | — | — | — | — |
| Centered motion | −0.553897 | −0.008929 | 23/48 | 0 | −0.023388 | −0.007113 | 0.015356 | −0.019464 | 0.009047 | −0.028012 |
| No motor input | −0.259698 | 0.285269 | 48/48 | 0 | 0.293049 | 0.270523 | 0.267787 | 0.311491 | 0.314703 | 0.254061 |

### Quadcopter · crashes or falls

Events in 20 seconds. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 11.020833 | — | — | — | — | — | — | — | — | — |
| Centered motion | 11.125000 | −0.104167 | 4/48 | 35 | −0.125000 | −0.250000 | −0.125000 | 0.125000 | 0.000000 | −0.250000 |
| No motor input | 7.000000 | 4.020833 | 48/48 | 0 | 4.000000 | 3.875000 | 4.250000 | 4.125000 | 3.875000 | 4.000000 |

### Quadcopter · saturation

Fraction near a limit. Lower is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.509115 | — | — | — | — | — | — | — | — | — |
| Centered motion | 0.207008 | 0.302107 | 48/48 | 0 | 0.412272 | 0.064763 | 0.208249 | 0.360906 | 0.361091 | 0.405363 |

### Robot arm · vs. no motor input

Whole-visit reward. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.254673 | 0.528668 | 44/48 | 0 | 0.370479 | 0.513033 | 0.560246 | 0.667105 | 0.448271 | 0.612871 |
| Centered motion | −0.095148 | 0.688192 | 45/48 | 0 | 0.616335 | 0.631893 | 0.707892 | 0.776842 | 0.622790 | 0.773402 |
| No motor input | −0.783340 | — | — | — | — | — | — | — | — | — |

### Tracker · vs. no motor input

Whole-visit reward. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.204737 | 0.169427 | 37/48 | 0 | 0.127770 | 0.289215 | 0.146649 | 0.247300 | 0.186822 | 0.018807 |
| Centered motion | 0.146123 | 0.520287 | 47/48 | 0 | 0.491550 | 0.542193 | 0.517269 | 0.578896 | 0.574115 | 0.417697 |
| No motor input | −0.374164 | — | — | — | — | — | — | — | — | — |

### Planar drone · vs. no motor input

Whole-visit reward. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.881104 | −0.037980 | 8/48 | 0 | −0.002138 | −0.043087 | −0.052349 | −0.039515 | −0.048206 | −0.042582 |
| Centered motion | −0.885327 | −0.042203 | 7/48 | 0 | −0.013721 | −0.039438 | −0.060365 | −0.035590 | −0.050463 | −0.053640 |
| No motor input | −0.843124 | — | — | — | — | — | — | — | — | — |

### Cart and pole · vs. no motor input

Whole-visit reward. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.449469 | −0.351902 | 0/48 | 0 | −0.316827 | −0.395919 | −0.334685 | −0.358136 | −0.345550 | −0.360295 |
| Centered motion | −0.438488 | −0.340921 | 0/48 | 0 | −0.367710 | −0.352879 | −0.371388 | −0.304262 | −0.331985 | −0.317302 |
| No motor input | −0.097567 | — | — | — | — | — | — | — | — | — |

### Quadcopter · vs. no motor input

Whole-visit reward. Higher is better. The reference is **No motor input**.

| Method | Mean | Gain | Wins | Ties | 200 | 201 | 202 | 203 | 204 | 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.544967 | −0.285269 | 0/48 | 0 | −0.293049 | −0.270523 | −0.267787 | −0.311491 | −0.314703 | −0.254061 |
| Centered motion | −0.553897 | −0.294198 | 0/48 | 0 | −0.316438 | −0.277637 | −0.252431 | −0.330955 | −0.305655 | −0.282073 |
| No motor input | −0.259698 | — | — | — | — | — | — | — | — | — |

## Which gains transferred to a two-wheel rover?

Training through switches and learning a memory per wire improved return control. Longer forecasts helped the delayed rover and hurt the ordinary one. Generated examples had no clear advantage.

Six new sets of weights each faced eight matched lives on a mechanism excluded from training. The model saw two offsets and controlled two anonymous motors. The heading and extra delay were hidden. Compare within each panel because the known-goal and learned-reward models have different inputs and budgets. See the [design](fresh.md) and [raw trials](./data/fresh.json).

### Known goal · slow · Returns

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.154587 | — | — | — | — | — | — | — | — | — |
| One possible switch | 0.234813 | 0.389400 | 40/48 | 0 | 0.461169 | 0.502973 | 0.291769 | 0.399363 | 0.187236 | 0.493888 |
| No motor input | −0.889967 | −0.735380 | 0/48 | 0 | −0.500205 | −0.719838 | −0.929654 | −0.794432 | −0.780159 | −0.687992 |
| Random commands | −0.864715 | −0.710128 | 1/48 | 0 | −0.429459 | −0.677109 | −0.967703 | −0.774585 | −0.757289 | −0.654625 |

### Known goal · slow · Retention

Return minus paused reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.017226 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.012130 | −0.029356 | 23/48 | 0 | 0.121405 | 0.000019 | −0.136216 | −0.044790 | 0.109460 | −0.226016 |
| No motor input | 0.000000 | −0.017226 | 20/48 | 0 | 0.147103 | −0.044645 | −0.142334 | 0.002419 | 0.044698 | −0.110596 |
| Random commands | 0.000000 | −0.017226 | 20/48 | 0 | 0.147103 | −0.044645 | −0.142334 | 0.002419 | 0.044698 | −0.110596 |

### Known goal · slow · Full returns

Reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.032413 | — | — | — | — | — | — | — | — | — |
| One possible switch | 0.268054 | 0.300467 | 39/48 | 0 | 0.313280 | 0.360614 | 0.277959 | 0.266767 | 0.162139 | 0.422046 |
| No motor input | −0.889967 | −0.857553 | 0/48 | 0 | −0.722544 | −0.787633 | −0.878217 | −0.973571 | −0.946389 | −0.836965 |
| Random commands | −0.874732 | −0.842319 | 0/48 | 0 | −0.699289 | −0.733431 | −0.938793 | −0.962089 | −0.906353 | −0.813958 |

### Known goal · slow · First encounters

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.642426 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.522766 | 0.119659 | 35/48 | 0 | 0.202517 | 0.125902 | 0.116178 | 0.024092 | 0.172417 | 0.076850 |
| No motor input | −0.886162 | −0.243737 | 4/48 | 0 | −0.289802 | −0.228732 | −0.204401 | −0.287349 | −0.232167 | −0.219970 |
| Random commands | −0.862105 | −0.219680 | 5/48 | 0 | −0.272834 | −0.204923 | −0.156835 | −0.285483 | −0.207470 | −0.190535 |

### Known goal · frozen · Returns

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.661702 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.173329 | 0.488373 | 42/48 | 0 | 0.364997 | 0.512012 | 0.568775 | 0.486774 | 0.629607 | 0.368073 |
| No motor input | −0.889967 | −0.228264 | 13/48 | 0 | −0.273320 | −0.008947 | −0.318608 | −0.401264 | −0.207002 | −0.160445 |
| Random commands | −0.864715 | −0.203013 | 14/48 | 0 | −0.202574 | 0.033783 | −0.356658 | −0.381416 | −0.184133 | −0.127077 |

### Known goal · frozen · Retention

Return minus paused reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.036232 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.013107 | −0.049339 | 23/48 | 0 | 0.033921 | 0.120162 | −0.073731 | −0.034106 | −0.199532 | −0.142748 |
| No motor input | 0.000000 | −0.036232 | 20/48 | 0 | −0.001010 | −0.015219 | −0.050933 | −0.057594 | −0.040252 | −0.052384 |
| Random commands | 0.000000 | −0.036232 | 20/48 | 0 | −0.001010 | −0.015219 | −0.050933 | −0.057594 | −0.040252 | −0.052384 |

### Known goal · frozen · Full returns

Reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.649019 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.089709 | 0.559310 | 44/48 | 0 | 0.483765 | 0.541852 | 0.609920 | 0.466444 | 0.787218 | 0.466662 |
| No motor input | −0.889967 | −0.240947 | 13/48 | 0 | −0.221125 | −0.060850 | −0.333281 | −0.522261 | −0.162791 | −0.145376 |
| Random commands | −0.874732 | −0.225713 | 12/48 | 0 | −0.197870 | −0.006648 | −0.393857 | −0.510779 | −0.122755 | −0.122369 |

### Known goal · frozen · First encounters

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.712678 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.534933 | 0.177745 | 36/48 | 0 | 0.219276 | −0.014899 | 0.143766 | 0.044858 | 0.321865 | 0.351602 |
| No motor input | −0.886162 | −0.173485 | 7/48 | 0 | −0.210001 | −0.111846 | −0.201030 | −0.350766 | −0.140341 | −0.026924 |
| Random commands | −0.862105 | −0.149428 | 12/48 | 0 | −0.193033 | −0.088037 | −0.153464 | −0.348899 | −0.115644 | 0.002511 |

### Learned reward · slow · Returns

Early reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | 0.296605 | — | — | — | — | — | — | — | — | — |
| Learned memory | 0.529581 | 0.232976 | 38/48 | 0 | 0.259565 | 0.113190 | 0.254404 | 0.266668 | 0.292010 | 0.212020 |
| No motor input | −0.889967 | −1.186571 | 0/48 | 0 | −1.223735 | −1.258917 | −1.056364 | −1.251528 | −1.160512 | −1.168371 |
| Random commands | −0.864715 | −1.161319 | 0/48 | 0 | −1.152989 | −1.216187 | −1.094413 | −1.231680 | −1.137643 | −1.135004 |

### Learned reward · slow · Retention

Return minus paused reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | −0.007491 | — | — | — | — | — | — | — | — | — |
| Learned memory | −0.030708 | −0.023217 | 19/48 | 0 | −0.027748 | −0.030074 | −0.001276 | −0.033516 | −0.111498 | 0.064812 |
| No motor input | 0.000000 | 0.007491 | 31/48 | 0 | 0.024420 | 0.024009 | 0.049486 | 0.023646 | −0.075043 | −0.001570 |
| Random commands | 0.000000 | 0.007491 | 31/48 | 0 | 0.024420 | 0.024009 | 0.049486 | 0.023646 | −0.075043 | −0.001570 |

### Learned reward · slow · Full returns

Reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | 0.289485 | — | — | — | — | — | — | — | — | — |
| Learned memory | 0.569156 | 0.279671 | 41/48 | 0 | 0.298529 | 0.150714 | 0.304419 | 0.275144 | 0.324879 | 0.324339 |
| No motor input | −0.889967 | −1.179452 | 0/48 | 0 | −1.189482 | −1.234498 | −1.058607 | −1.290156 | −1.144414 | −1.159554 |
| Random commands | −0.874732 | −1.164218 | 0/48 | 0 | −1.166227 | −1.180296 | −1.119183 | −1.278674 | −1.104378 | −1.136548 |

### Learned reward · slow · First encounters

Early reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | −0.491486 | — | — | — | — | — | — | — | — | — |
| Learned memory | −0.515289 | −0.023803 | 22/48 | 0 | −0.084541 | −0.140225 | 0.007450 | 0.110632 | 0.108730 | −0.144865 |
| No motor input | −0.886162 | −0.394676 | 0/48 | 0 | −0.424792 | −0.550503 | −0.289413 | −0.306135 | −0.344056 | −0.453158 |
| Random commands | −0.862105 | −0.370619 | 0/48 | 0 | −0.407823 | −0.526694 | −0.241847 | −0.304268 | −0.319359 | −0.423723 |

### Learned reward · frozen · Returns

Early reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | 0.414463 | — | — | — | — | — | — | — | — | — |
| Learned memory | 0.623613 | 0.209149 | 41/48 | 0 | 0.319322 | 0.124190 | 0.250706 | 0.291765 | 0.170756 | 0.098157 |
| No motor input | −0.889967 | −1.304430 | 0/48 | 0 | −1.227380 | −1.392331 | −1.160956 | −1.339396 | −1.354130 | −1.352386 |
| Random commands | −0.864715 | −1.279178 | 0/48 | 0 | −1.156633 | −1.349602 | −1.199005 | −1.319548 | −1.331261 | −1.319019 |

### Learned reward · frozen · Retention

Return minus paused reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | −0.024973 | — | — | — | — | — | — | — | — | — |
| Learned memory | −0.037629 | −0.012656 | 20/48 | 0 | 0.000389 | −0.072689 | −0.058104 | 0.069508 | −0.008006 | −0.007035 |
| No motor input | 0.000000 | 0.024973 | 25/48 | 0 | 0.032109 | −0.037042 | 0.002741 | 0.078308 | 0.030036 | 0.043687 |
| Random commands | 0.000000 | 0.024973 | 25/48 | 0 | 0.032109 | −0.037042 | 0.002741 | 0.078308 | 0.030036 | 0.043687 |

### Learned reward · frozen · Full returns

Reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | 0.424668 | — | — | — | — | — | — | — | — | — |
| Learned memory | 0.639854 | 0.215187 | 45/48 | 0 | 0.278775 | 0.136587 | 0.255581 | 0.274414 | 0.182202 | 0.163561 |
| No motor input | −0.889967 | −1.314634 | 0/48 | 0 | −1.256775 | −1.401626 | −1.204672 | −1.368602 | −1.329662 | −1.326468 |
| Random commands | −0.874732 | −1.299400 | 0/48 | 0 | −1.233520 | −1.347424 | −1.265247 | −1.357121 | −1.289626 | −1.303461 |

### Learned reward · frozen · First encounters

Early reward. Higher is better. The reference is **Fixed history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed history | −0.426466 | — | — | — | — | — | — | — | — | — |
| Learned memory | −0.456059 | −0.029593 | 24/48 | 0 | −0.004670 | −0.091614 | −0.020483 | −0.043032 | −0.000849 | −0.016909 |
| No motor input | −0.886162 | −0.459696 | 0/48 | 0 | −0.473027 | −0.549133 | −0.480021 | −0.384674 | −0.482254 | −0.389067 |
| Random commands | −0.862105 | −0.435639 | 1/48 | 0 | −0.456059 | −0.525325 | −0.432456 | −0.382807 | −0.457556 | −0.359632 |

### Horizon · Delayed · reward

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.057442 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.245149 | 0.302591 | 40/48 | 0 | 0.111809 | 0.219176 | 0.460608 | 0.437622 | 0.250534 | 0.335796 |
| Even mix | 0.181737 | 0.239179 | 39/48 | 0 | 0.150443 | 0.115796 | 0.475155 | 0.229189 | 0.207289 | 0.257202 |
| Gradual mix | 0.218696 | 0.276137 | 37/48 | 0 | 0.171241 | 0.113185 | 0.328698 | 0.388755 | 0.211299 | 0.443646 |
| No motor input | −0.891638 | −0.834196 | 0/48 | 0 | −1.088467 | −0.849682 | −0.638954 | −0.766565 | −0.904866 | −0.756643 |
| Random commands | −0.834154 | −0.776712 | 0/48 | 0 | −1.017520 | −0.857019 | −0.545976 | −0.698476 | −0.802603 | −0.738680 |

### Horizon · Ordinary · reward

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.458460 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.387358 | −0.071102 | 14/48 | 0 | −0.133895 | −0.021059 | −0.142512 | −0.015769 | −0.007658 | −0.105719 |
| Even mix | 0.355409 | −0.103051 | 15/48 | 0 | −0.120478 | −0.073604 | −0.045012 | −0.103982 | −0.222467 | −0.052764 |
| Gradual mix | 0.399693 | −0.058768 | 17/48 | 0 | −0.077165 | −0.058094 | 0.029953 | −0.103049 | −0.070003 | −0.074247 |
| No motor input | −0.891638 | −1.350098 | 0/48 | 0 | −1.404808 | −1.379798 | −1.249515 | −1.337673 | −1.236674 | −1.492121 |
| Random commands | −0.833963 | −1.292423 | 0/48 | 0 | −1.333305 | −1.387242 | −1.156339 | −1.269081 | −1.134413 | −1.474160 |

### Both rovers vs. measured history · reward

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.200509 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.316254 | 0.115744 | 35/48 | 0 | −0.011043 | 0.099058 | 0.159048 | 0.210926 | 0.121438 | 0.115038 |
| Even mix | 0.268573 | 0.068064 | 34/48 | 0 | 0.014983 | 0.021096 | 0.215072 | 0.062603 | −0.007589 | 0.102219 |
| Gradual mix | 0.309194 | 0.108685 | 35/48 | 0 | 0.047038 | 0.027545 | 0.179326 | 0.142853 | 0.070648 | 0.184699 |
| No motor input | −0.891638 | −1.092147 | 0/48 | 0 | −1.246637 | −1.114740 | −0.944235 | −1.052119 | −1.070770 | −1.124382 |
| Random commands | −0.834058 | −1.034568 | 0/48 | 0 | −1.175412 | −1.122130 | −0.851158 | −0.983778 | −0.968508 | −1.106420 |

### Both rovers vs. predict positions · reward

Reward. Higher is better. The reference is **Predict positions**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.200509 | −0.115744 | 13/48 | 0 | 0.011043 | −0.099058 | −0.159048 | −0.210926 | −0.121438 | −0.115038 |
| Predict positions | 0.316254 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.268573 | −0.047680 | 18/48 | 0 | 0.026025 | −0.077962 | 0.056024 | −0.148323 | −0.129027 | −0.012820 |
| Gradual mix | 0.309194 | −0.007060 | 24/48 | 0 | 0.058081 | −0.071513 | 0.020278 | −0.068074 | −0.050790 | 0.069661 |
| No motor input | −0.891638 | −1.207892 | 0/48 | 0 | −1.235594 | −1.213798 | −1.103283 | −1.263045 | −1.192208 | −1.239420 |
| Random commands | −0.834058 | −1.150312 | 0/48 | 0 | −1.164370 | −1.221188 | −1.010206 | −1.194705 | −1.089946 | −1.221459 |

### Horizon · Delayed · early reward

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.636415 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.469090 | 0.167325 | 35/48 | 0 | 0.044495 | 0.177072 | 0.147560 | 0.237614 | 0.074342 | 0.322870 |
| Even mix | −0.521350 | 0.115065 | 32/48 | 0 | −0.001785 | 0.028562 | 0.319666 | 0.178189 | 0.010916 | 0.154843 |
| Gradual mix | −0.473372 | 0.163043 | 33/48 | 0 | 0.162716 | 0.010584 | 0.135332 | 0.169669 | 0.160246 | 0.339713 |
| No motor input | −0.891638 | −0.255223 | 7/48 | 0 | −0.505682 | −0.220931 | −0.201129 | −0.185754 | −0.343984 | −0.073854 |
| Random commands | −0.876405 | −0.239990 | 9/48 | 0 | −0.489600 | −0.216517 | −0.185857 | −0.171207 | −0.305569 | −0.071188 |

### Horizon · Ordinary · early reward

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.310531 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.321137 | −0.010606 | 21/48 | 0 | −0.098627 | 0.002459 | −0.035657 | −0.009230 | 0.038135 | 0.039284 |
| Even mix | −0.308009 | 0.002523 | 24/48 | 0 | −0.048560 | 0.063330 | 0.065388 | 0.105903 | −0.174693 | 0.003766 |
| Gradual mix | −0.269302 | 0.041229 | 23/48 | 0 | −0.046372 | 0.035889 | 0.184137 | −0.011585 | 0.042371 | 0.042936 |
| No motor input | −0.891638 | −0.581107 | 0/48 | 0 | −0.715732 | −0.609585 | −0.478851 | −0.427448 | −0.522585 | −0.732439 |
| Random commands | −0.875514 | −0.564983 | 1/48 | 0 | −0.698495 | −0.604882 | −0.462869 | −0.412421 | −0.480965 | −0.730265 |

### Both rovers vs. measured history · early reward

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.473473 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.395114 | 0.078360 | 32/48 | 0 | −0.027066 | 0.089765 | 0.055952 | 0.114192 | 0.056238 | 0.181077 |
| Even mix | −0.414679 | 0.058794 | 31/48 | 0 | −0.025173 | 0.045946 | 0.192527 | 0.142046 | −0.081888 | 0.079305 |
| Gradual mix | −0.371337 | 0.102136 | 32/48 | 0 | 0.058172 | 0.023237 | 0.159735 | 0.079042 | 0.101309 | 0.191325 |
| No motor input | −0.891638 | −0.418165 | 0/48 | 0 | −0.610707 | −0.415258 | −0.339990 | −0.306601 | −0.433285 | −0.403147 |
| Random commands | −0.875960 | −0.402486 | 0/48 | 0 | −0.594048 | −0.410699 | −0.324363 | −0.291814 | −0.393267 | −0.400727 |

### Both rovers vs. predict positions · early reward

Early reward. Higher is better. The reference is **Predict positions**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.473473 | −0.078360 | 16/48 | 0 | 0.027066 | −0.089765 | −0.055952 | −0.114192 | −0.056238 | −0.181077 |
| Predict positions | −0.395114 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.414679 | −0.019566 | 21/48 | 0 | 0.001894 | −0.043819 | 0.136576 | 0.027854 | −0.138126 | −0.101772 |
| Gradual mix | −0.371337 | 0.023777 | 26/48 | 0 | 0.085238 | −0.066528 | 0.103783 | −0.035150 | 0.045070 | 0.010248 |
| No motor input | −0.891638 | −0.496524 | 1/48 | 0 | −0.583641 | −0.505023 | −0.395941 | −0.420793 | −0.489523 | −0.584223 |
| Random commands | −0.875960 | −0.480846 | 0/48 | 0 | −0.566982 | −0.500465 | −0.380315 | −0.406006 | −0.449505 | −0.581803 |

### Data · Delayed · early reward

Early reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.594360 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.603267 | −0.008907 | 18/48 | 0 | −0.000794 | 0.029485 | −0.084522 | −0.061404 | −0.059321 | 0.123114 |
| Learned · 1 step | −0.585953 | 0.008407 | 27/48 | 0 | 0.062022 | 0.022079 | −0.057270 | −0.061254 | 0.052861 | 0.032006 |
| Simulator · 1 step | −0.597438 | −0.003078 | 26/48 | 0 | −0.009388 | 0.018232 | −0.064898 | −0.059170 | 0.069229 | 0.027529 |
| Learned · 4 steps | −0.595018 | −0.000658 | 27/48 | 0 | 0.117320 | 0.051513 | −0.160498 | −0.178458 | 0.161111 | 0.005061 |
| Simulator · 4 steps | −0.585237 | 0.009123 | 25/48 | 0 | 0.004203 | −0.061299 | 0.038398 | −0.169401 | 0.172238 | 0.070597 |
| New bodies | −0.560548 | 0.033812 | 25/48 | 0 | 0.099214 | 0.101181 | −0.107938 | −0.036755 | 0.064709 | 0.082461 |
| No motor input | −0.891638 | −0.297278 | 4/48 | 0 | −0.433974 | −0.246515 | −0.295273 | −0.392656 | −0.270603 | −0.144647 |
| Random commands | −0.876405 | −0.282045 | 5/48 | 0 | −0.417892 | −0.242101 | −0.280002 | −0.378109 | −0.232187 | −0.141980 |

### Extra practice · Delayed · early reward

Early reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.594360 | 0.008907 | 30/48 | 0 | 0.000794 | −0.029485 | 0.084522 | 0.061404 | 0.059321 | −0.123114 |
| Extra replay | −0.603267 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | −0.585953 | 0.017314 | 29/48 | 0 | 0.062816 | −0.007406 | 0.027252 | 0.000150 | 0.112182 | −0.091108 |
| Simulator · 1 step | −0.597438 | 0.005829 | 23/48 | 0 | −0.008594 | −0.011253 | 0.019625 | 0.002234 | 0.128550 | −0.095585 |
| Learned · 4 steps | −0.595018 | 0.008249 | 30/48 | 0 | 0.118115 | 0.022027 | −0.075976 | −0.117054 | 0.220432 | −0.118053 |
| Simulator · 4 steps | −0.585237 | 0.018030 | 26/48 | 0 | 0.004997 | −0.090784 | 0.122920 | −0.107997 | 0.231559 | −0.052517 |
| New bodies | −0.560548 | 0.042719 | 26/48 | 0 | 0.100009 | 0.071696 | −0.023416 | 0.024649 | 0.124031 | −0.040653 |
| No motor input | −0.891638 | −0.288371 | 8/48 | 0 | −0.433180 | −0.276001 | −0.210751 | −0.331252 | −0.211281 | −0.267761 |
| Random commands | −0.876405 | −0.273138 | 9/48 | 0 | −0.417098 | −0.271586 | −0.195480 | −0.316705 | −0.172866 | −0.265094 |

### Data · Ordinary · early reward

Early reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.260149 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.219926 | 0.040223 | 26/48 | 0 | 0.000688 | −0.084102 | 0.053621 | 0.065020 | 0.126068 | 0.080045 |
| Learned · 1 step | −0.268084 | −0.007935 | 23/48 | 0 | 0.155179 | −0.097897 | −0.050629 | −0.054340 | 0.069410 | −0.069333 |
| Simulator · 1 step | −0.264332 | −0.004183 | 21/48 | 0 | 0.079996 | −0.018448 | 0.023839 | −0.037284 | 0.013172 | −0.086376 |
| Learned · 4 steps | −0.277605 | −0.017456 | 23/48 | 0 | 0.087409 | −0.098101 | −0.037287 | −0.035091 | 0.067419 | −0.089086 |
| Simulator · 4 steps | −0.278058 | −0.017909 | 20/48 | 0 | 0.034910 | −0.045683 | −0.073839 | −0.053041 | 0.103754 | −0.073555 |
| New bodies | −0.265295 | −0.005146 | 20/48 | 0 | 0.102982 | −0.085004 | 0.012685 | −0.008662 | 0.062350 | −0.115228 |
| No motor input | −0.891638 | −0.631489 | 0/48 | 0 | −0.719637 | −0.718030 | −0.562145 | −0.560391 | −0.561340 | −0.667390 |
| Random commands | −0.875514 | −0.615365 | 0/48 | 0 | −0.702400 | −0.713327 | −0.546164 | −0.545365 | −0.519720 | −0.665217 |

### Extra practice · Ordinary · early reward

Early reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.260149 | −0.040223 | 22/48 | 0 | −0.000688 | 0.084102 | −0.053621 | −0.065020 | −0.126068 | −0.080045 |
| Extra replay | −0.219926 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | −0.268084 | −0.048158 | 19/48 | 0 | 0.154491 | −0.013796 | −0.104249 | −0.119360 | −0.056658 | −0.149378 |
| Simulator · 1 step | −0.264332 | −0.044407 | 22/48 | 0 | 0.079308 | 0.065654 | −0.029781 | −0.102304 | −0.112896 | −0.166420 |
| Learned · 4 steps | −0.277605 | −0.057679 | 20/48 | 0 | 0.086721 | −0.013999 | −0.090908 | −0.100111 | −0.058649 | −0.169131 |
| Simulator · 4 steps | −0.278058 | −0.058132 | 20/48 | 0 | 0.034221 | 0.038419 | −0.127460 | −0.118061 | −0.022314 | −0.153599 |
| New bodies | −0.265295 | −0.045370 | 22/48 | 0 | 0.102294 | −0.000903 | −0.040935 | −0.073682 | −0.063719 | −0.195273 |
| No motor input | −0.891638 | −0.671712 | 0/48 | 0 | −0.720325 | −0.633929 | −0.615766 | −0.625411 | −0.687409 | −0.747434 |
| Random commands | −0.875514 | −0.655589 | 0/48 | 0 | −0.703088 | −0.629226 | −0.599785 | −0.610384 | −0.645789 | −0.745261 |

### Data · Delayed · reward

Reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.013213 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.058966 | −0.045753 | 23/48 | 0 | −0.064712 | −0.111120 | −0.105943 | −0.121176 | −0.078770 | 0.207202 |
| Learned · 1 step | −0.113149 | −0.099935 | 22/48 | 0 | −0.182785 | −0.076315 | −0.186660 | −0.037229 | −0.127483 | 0.010860 |
| Simulator · 1 step | −0.061691 | −0.048478 | 21/48 | 0 | −0.147847 | −0.204176 | −0.169815 | −0.036172 | 0.023304 | 0.243840 |
| Learned · 4 steps | −0.111104 | −0.097891 | 21/48 | 0 | −0.059289 | −0.095279 | −0.235371 | −0.106531 | 0.015445 | −0.106322 |
| Simulator · 4 steps | −0.043565 | −0.030352 | 20/48 | 0 | −0.126820 | −0.151455 | −0.009333 | −0.121435 | 0.108478 | 0.118456 |
| New bodies | −0.086029 | −0.072816 | 21/48 | 0 | −0.140256 | 0.145084 | −0.294798 | −0.175412 | 0.090759 | −0.062274 |
| No motor input | −0.891638 | −0.878425 | 0/48 | 0 | −1.115265 | −0.801631 | −0.894395 | −0.862569 | −0.849367 | −0.747321 |
| Random commands | −0.834154 | −0.820941 | 0/48 | 0 | −1.044319 | −0.808967 | −0.801417 | −0.794479 | −0.747104 | −0.729358 |

### Extra practice · Delayed · reward

Reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.013213 | 0.045753 | 25/48 | 0 | 0.064712 | 0.111120 | 0.105943 | 0.121176 | 0.078770 | −0.207202 |
| Extra replay | −0.058966 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | −0.113149 | −0.054182 | 21/48 | 0 | −0.118073 | 0.034805 | −0.080717 | 0.083947 | −0.048713 | −0.196342 |
| Simulator · 1 step | −0.061691 | −0.002724 | 22/48 | 0 | −0.083135 | −0.093056 | −0.063872 | 0.085004 | 0.102074 | 0.036639 |
| Learned · 4 steps | −0.111104 | −0.052138 | 24/48 | 0 | 0.005424 | 0.015841 | −0.129428 | 0.014646 | 0.094215 | −0.313523 |
| Simulator · 4 steps | −0.043565 | 0.015402 | 24/48 | 0 | −0.062108 | −0.040335 | 0.096610 | −0.000259 | 0.187248 | −0.088745 |
| New bodies | −0.086029 | −0.027063 | 26/48 | 0 | −0.075544 | 0.256204 | −0.188855 | −0.054236 | 0.169529 | −0.269476 |
| No motor input | −0.891638 | −0.832671 | 0/48 | 0 | −1.050553 | −0.690511 | −0.788452 | −0.741393 | −0.770597 | −0.954523 |
| Random commands | −0.834154 | −0.775187 | 2/48 | 0 | −0.979606 | −0.697847 | −0.695474 | −0.673303 | −0.668334 | −0.936560 |

### Data · Ordinary · reward

Reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.484057 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.483382 | −0.000675 | 23/48 | 0 | −0.009171 | −0.096066 | −0.006316 | 0.050709 | 0.058240 | −0.001446 |
| Learned · 1 step | 0.449845 | −0.034212 | 20/48 | 0 | 0.041298 | −0.050373 | −0.130651 | 0.006655 | 0.026435 | −0.098640 |
| Simulator · 1 step | 0.477793 | −0.006265 | 19/48 | 0 | −0.012837 | 0.011598 | −0.029173 | 0.054713 | 0.003630 | −0.065522 |
| Learned · 4 steps | 0.464331 | −0.019727 | 20/48 | 0 | 0.048061 | −0.065119 | −0.057051 | 0.010326 | 0.031935 | −0.086512 |
| Simulator · 4 steps | 0.487456 | 0.003399 | 22/48 | 0 | 0.056031 | 0.010593 | −0.048671 | 0.013053 | 0.049700 | −0.060314 |
| New bodies | 0.472695 | −0.011363 | 25/48 | 0 | 0.067090 | −0.010425 | −0.007945 | −0.010599 | 0.017929 | −0.124225 |
| No motor input | −0.891638 | −1.375695 | 0/48 | 0 | −1.403524 | −1.408416 | −1.349800 | −1.368017 | −1.289654 | −1.434761 |
| Random commands | −0.833963 | −1.318021 | 0/48 | 0 | −1.332021 | −1.415860 | −1.256624 | −1.299425 | −1.187393 | −1.416800 |

### Extra practice · Ordinary · reward

Reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.484057 | 0.000675 | 25/48 | 0 | 0.009171 | 0.096066 | 0.006316 | −0.050709 | −0.058240 | 0.001446 |
| Extra replay | 0.483382 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | 0.449845 | −0.033537 | 22/48 | 0 | 0.050470 | 0.045693 | −0.124335 | −0.044054 | −0.031805 | −0.097193 |
| Simulator · 1 step | 0.477793 | −0.005590 | 24/48 | 0 | −0.003665 | 0.107664 | −0.022857 | 0.004005 | −0.054609 | −0.064076 |
| Learned · 4 steps | 0.464331 | −0.019052 | 23/48 | 0 | 0.057232 | 0.030947 | −0.050735 | −0.040383 | −0.026305 | −0.085066 |
| Simulator · 4 steps | 0.487456 | 0.004074 | 24/48 | 0 | 0.065202 | 0.106660 | −0.042356 | −0.037656 | −0.008540 | −0.058868 |
| New bodies | 0.472695 | −0.010687 | 26/48 | 0 | 0.076261 | 0.085641 | −0.001629 | −0.061308 | −0.040310 | −0.122779 |
| No motor input | −0.891638 | −1.375020 | 0/48 | 0 | −1.394353 | −1.312350 | −1.343485 | −1.418726 | −1.347893 | −1.433315 |
| Random commands | −0.833963 | −1.317345 | 0/48 | 0 | −1.322850 | −1.319794 | −1.250308 | −1.350134 | −1.245632 | −1.415354 |

### Known goal · extra updates · Returns

Early reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | −0.173329 | — | — | — | — | — | — | — | — | — |
| Slow updates | 0.234813 | 0.408142 | 38/48 | 0 | 0.323057 | 0.701852 | 0.334039 | 0.305758 | 0.130786 | 0.653362 |

### Known goal · extra updates · Retention

Return minus paused reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | −0.013107 | — | — | — | — | — | — | — | — | — |
| Slow updates | −0.012130 | 0.000977 | 25/48 | 0 | −0.060628 | −0.090717 | 0.028917 | −0.070697 | 0.224043 | −0.025056 |

### Known goal · extra updates · Full returns

Reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | −0.089709 | — | — | — | — | — | — | — | — | — |
| Slow updates | 0.268054 | 0.357763 | 43/48 | 0 | 0.330934 | 0.545545 | 0.212974 | 0.251633 | 0.158519 | 0.646973 |

### Known goal · extra updates · First encounters

Early reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | −0.534933 | — | — | — | — | — | — | — | — | — |
| Slow updates | −0.522766 | 0.012167 | 22/48 | 0 | 0.063042 | 0.257686 | −0.024217 | −0.084182 | −0.057622 | −0.081705 |

### Learned reward · extra updates · Returns

Early reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.623613 | — | — | — | — | — | — | — | — | — |
| Slow updates | 0.529581 | −0.094032 | 17/48 | 0 | −0.063401 | −0.144415 | −0.100894 | −0.112966 | −0.072364 | −0.070152 |

### Learned reward · extra updates · Retention

Return minus paused reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | −0.037629 | — | — | — | — | — | — | — | — | — |
| Slow updates | −0.030708 | 0.006921 | 23/48 | 0 | −0.020449 | −0.018435 | 0.010083 | −0.048363 | 0.001587 | 0.117104 |

### Learned reward · extra updates · Full returns

Reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.639854 | — | — | — | — | — | — | — | — | — |
| Slow updates | 0.569156 | −0.070698 | 14/48 | 0 | −0.047539 | −0.153001 | −0.097226 | −0.077717 | −0.042571 | −0.006135 |

### Learned reward · extra updates · First encounters

Early reward. Higher is better. The reference is **Frozen**.

| Method | Mean | Gain | Wins | Ties | 170 | 171 | 172 | 173 | 174 | 175 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | −0.456059 | — | — | — | — | — | — | — | — | — |
| Slow updates | −0.515289 | −0.059230 | 19/48 | 0 | −0.128106 | −0.047241 | −0.162675 | 0.075125 | −0.028618 | −0.063865 |

## Should memory stay active across training batches?

Keeping memory through unrelated batches hurt return control in all six runs compared with one switch and a fresh start per batch.

Instead of starting with zero memory every 32 steps, the same network kept each state across shuffled training sequences and passes. Gradients stopped at each boundary. We tested this with and without a switch inside each sequence. See the [design](stream.md) and [raw trials](./data/stream.json).

### Returning bodies · slow updates

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.257684 | −0.198242 | 6/24 | 0 | −0.466360 | −0.260094 | −0.107723 | −0.312358 | −0.211207 | 0.168291 |
| One switch | −0.059442 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.378283 | −0.318841 | 5/24 | 0 | −0.352320 | −0.383751 | −0.232227 | −0.366598 | −0.447202 | −0.130949 |
| Carry and switch | −0.350948 | −0.291506 | 5/24 | 0 | −0.360833 | −0.311847 | −0.280813 | −0.329615 | −0.389158 | −0.076770 |

### Learning on new arms · slow updates

Carried minus fresh reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.158845 | −0.062501 | 10/24 | 0 | −0.100408 | 0.028443 | 0.218594 | −0.180380 | −0.254746 | −0.086509 |
| One switch | −0.096344 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.101014 | −0.004669 | 12/24 | 0 | 0.054462 | 0.064847 | 0.097507 | −0.179390 | −0.138395 | 0.072953 |
| Carry and switch | −0.107459 | −0.011115 | 11/24 | 0 | 0.042660 | 0.041507 | −0.017089 | 0.087295 | −0.089858 | −0.131204 |

### Remembering a paused body · slow updates

Return minus paused reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.192776 | −0.058147 | 9/24 | 0 | −0.298377 | −0.086772 | −0.144836 | 0.073293 | −0.039809 | 0.147620 |
| One switch | −0.134629 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.158957 | −0.024329 | 12/24 | 0 | 0.056768 | −0.090471 | 0.114873 | 0.213748 | −0.357533 | −0.083356 |
| Carry and switch | −0.025591 | 0.109037 | 13/24 | 0 | 0.056089 | 0.242575 | −0.007035 | 0.313839 | −0.192005 | 0.240762 |

### Carrying short-term memory · slow updates

Carried minus cleared reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.181472 | −0.128824 | 8/24 | 0 | −0.479373 | −0.087247 | −0.015903 | −0.090147 | −0.071718 | −0.028558 |
| One switch | −0.052648 | — | — | — | — | — | — | — | — | — |
| Carry state | 0.005609 | 0.058257 | 16/24 | 0 | −0.021594 | 0.072216 | 0.176385 | 0.071527 | −0.010281 | 0.061290 |
| Carry and switch | −0.003486 | 0.049162 | 14/24 | 0 | −0.152727 | 0.076315 | 0.174686 | 0.048691 | 0.038049 | 0.109961 |

### New arms with experience · slow updates

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.422148 | −0.153753 | 8/24 | 0 | −0.220449 | 0.060374 | −0.110748 | −0.184956 | −0.275129 | −0.191612 |
| One switch | −0.268394 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.565834 | −0.297440 | 3/24 | 0 | −0.282619 | −0.311840 | −0.143479 | −0.315477 | −0.486908 | −0.244318 |
| Carry and switch | −0.580499 | −0.312104 | 3/24 | 0 | −0.292477 | −0.283649 | −0.117270 | −0.246633 | −0.570691 | −0.361905 |

### New arms from birth · slow updates

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.263302 | −0.091252 | 7/24 | 0 | −0.120041 | 0.031931 | −0.329342 | −0.004576 | −0.020383 | −0.105103 |
| One switch | −0.172050 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.464821 | −0.292771 | 1/24 | 0 | −0.337081 | −0.376687 | −0.240986 | −0.136087 | −0.348513 | −0.317271 |
| Carry and switch | −0.473039 | −0.300989 | 2/24 | 0 | −0.335137 | −0.325155 | −0.100181 | −0.333928 | −0.480833 | −0.230701 |

### Drone crashes · slow updates

Crashes per life. Lower is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 14.916667 | −0.375000 | 3/24 | 9 | −0.750000 | −0.500000 | 0.500000 | −1.000000 | −0.250000 | −0.250000 |
| One switch | 14.541667 | — | — | — | — | — | — | — | — | — |
| Carry state | 14.708333 | −0.166667 | 8/24 | 5 | −0.500000 | −1.000000 | 0.000000 | −0.250000 | 0.250000 | 0.500000 |
| Carry and switch | 15.083333 | −0.541667 | 7/24 | 4 | −1.250000 | −0.250000 | −0.250000 | −1.250000 | 0.250000 | −0.500000 |

### Change in source error · slow updates

Change in prediction RMSE. Lower is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.002403 | 0.000164 | 13/24 | 0 | 0.000070 | 0.000421 | −0.000490 | −0.000417 | 0.000597 | 0.000804 |
| One switch | 0.002567 | — | — | — | — | — | — | — | — | — |
| Carry state | 0.004407 | −0.001840 | 3/24 | 0 | −0.001772 | −0.004080 | −0.000794 | −0.001384 | −0.002495 | −0.000513 |
| Carry and switch | 0.004288 | −0.001721 | 8/24 | 0 | −0.000392 | −0.001579 | −0.001775 | −0.001532 | −0.003234 | −0.001813 |

### Full return visits · slow updates

Reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.151791 | −0.094832 | 10/24 | 0 | −0.235694 | 0.052873 | −0.212251 | −0.191454 | −0.076454 | 0.093990 |
| One switch | −0.056959 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.389275 | −0.332316 | 2/24 | 0 | −0.222868 | −0.231311 | −0.522297 | −0.295341 | −0.461589 | −0.260491 |
| Carry and switch | −0.345817 | −0.288858 | 3/24 | 0 | −0.252275 | −0.506284 | −0.344036 | −0.137054 | −0.337316 | −0.156184 |

### Full new visits with experience · slow updates

Reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.241467 | −0.094997 | 7/24 | 0 | −0.108712 | −0.032163 | −0.238878 | −0.115881 | −0.000950 | −0.073396 |
| One switch | −0.146471 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.447971 | −0.301500 | 0/24 | 0 | −0.299330 | −0.311361 | −0.301637 | −0.199680 | −0.314861 | −0.382133 |
| Carry and switch | −0.473650 | −0.327179 | 0/24 | 0 | −0.300307 | −0.282293 | −0.360466 | −0.247597 | −0.372175 | −0.400236 |

### Full new visits from birth · slow updates

Reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.136237 | −0.089881 | 8/24 | 0 | −0.096037 | −0.038145 | −0.390679 | 0.024088 | 0.019526 | −0.058037 |
| One switch | −0.046356 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.337341 | −0.290984 | 0/24 | 0 | −0.195057 | −0.389185 | −0.258907 | −0.232072 | −0.271527 | −0.399159 |
| Carry and switch | −0.291345 | −0.244988 | 2/24 | 0 | −0.115303 | −0.375864 | −0.188448 | −0.218363 | −0.293001 | −0.278950 |

### Returning bodies · frozen

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.367016 | −0.294158 | 5/24 | 0 | −0.156802 | −0.286559 | −0.479487 | −0.144522 | −0.248110 | −0.449467 |
| One switch | −0.072858 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.446190 | −0.373332 | 4/24 | 0 | −0.342244 | −0.278209 | −0.588824 | −0.365450 | 0.012125 | −0.677390 |
| Carry and switch | −0.400993 | −0.328135 | 5/24 | 0 | −0.461366 | −0.218198 | −0.380531 | −0.157042 | −0.141972 | −0.609698 |

### Learning on new arms · frozen

Carried minus fresh reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.099051 | −0.068149 | 6/24 | 0 | 0.172770 | −0.122639 | −0.116270 | −0.153227 | −0.228846 | 0.039319 |
| One switch | −0.030902 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.016305 | 0.014597 | 13/24 | 0 | 0.201422 | −0.038069 | −0.044949 | 0.015866 | −0.046110 | −0.000579 |
| Carry and switch | −0.004202 | 0.026700 | 11/24 | 0 | 0.237139 | −0.021625 | −0.034100 | −0.023378 | −0.045420 | 0.047582 |

### Remembering a paused body · frozen

Return minus paused reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.051526 | −0.015287 | 10/24 | 0 | 0.015156 | 0.083805 | 0.217285 | 0.033350 | −0.161825 | −0.279496 |
| One switch | −0.036238 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.102351 | −0.066113 | 8/24 | 0 | 0.095144 | 0.065667 | −0.013862 | −0.263065 | −0.297414 | 0.016850 |
| Carry and switch | −0.012451 | 0.023787 | 15/24 | 0 | 0.196254 | 0.067824 | 0.093412 | −0.072558 | −0.215233 | 0.073025 |

### Carrying short-term memory · frozen

Carried minus cleared reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.092502 | −0.091027 | 10/24 | 0 | −0.041824 | −0.122915 | 0.077822 | −0.000435 | −0.164147 | −0.294662 |
| One switch | −0.001476 | — | — | — | — | — | — | — | — | — |
| Carry state | 0.009181 | 0.010657 | 14/24 | 0 | 0.343513 | −0.131544 | −0.052175 | 0.020015 | 0.001328 | −0.117196 |
| Carry and switch | 0.024413 | 0.025889 | 13/24 | 0 | 0.100338 | −0.107168 | 0.123770 | 0.206569 | −0.140986 | −0.027192 |

### New arms with experience · frozen

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.371502 | −0.151081 | 7/24 | 0 | 0.069852 | −0.066973 | −0.414960 | −0.108024 | −0.264599 | −0.121785 |
| One switch | −0.220420 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.557863 | −0.337443 | 2/24 | 0 | −0.135723 | −0.403876 | −0.409541 | −0.173110 | −0.506780 | −0.395625 |
| Carry and switch | −0.578938 | −0.358518 | 0/24 | 0 | −0.215141 | −0.444089 | −0.229552 | −0.376787 | −0.598489 | −0.287049 |

### New arms from birth · frozen

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.272451 | −0.082933 | 9/24 | 0 | −0.102918 | 0.055666 | −0.298689 | 0.045203 | −0.035752 | −0.161104 |
| One switch | −0.189519 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.541558 | −0.352040 | 0/24 | 0 | −0.337145 | −0.365808 | −0.364592 | −0.188976 | −0.460671 | −0.395047 |
| Carry and switch | −0.574736 | −0.385218 | 1/24 | 0 | −0.452280 | −0.422464 | −0.195453 | −0.353409 | −0.553069 | −0.334631 |

### Drone crashes · frozen

Crashes per life. Lower is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 14.791667 | −0.416667 | 8/24 | 5 | −0.500000 | −1.000000 | 1.250000 | −0.500000 | −1.000000 | −0.750000 |
| One switch | 14.375000 | — | — | — | — | — | — | — | — | — |
| Carry state | 14.375000 | 0.000000 | 9/24 | 6 | 1.000000 | 0.750000 | 0.500000 | 0.000000 | −1.250000 | −1.000000 |
| Carry and switch | 14.500000 | −0.125000 | 10/24 | 6 | 0.000000 | 0.250000 | 0.750000 | −0.250000 | −0.500000 | −1.000000 |

### Change in source error · frozen

Change in prediction RMSE. Lower is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| One switch | 0.000000 | — | — | — | — | — | — | — | — | — |
| Carry state | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Carry and switch | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### Full return visits · frozen

Reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.379725 | −0.284623 | 3/24 | 0 | −0.173515 | −0.282173 | −0.463159 | −0.203540 | −0.280451 | −0.304898 |
| One switch | −0.095103 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.503841 | −0.408739 | 2/24 | 0 | −0.314171 | −0.446544 | −0.556877 | −0.413249 | −0.160917 | −0.560675 |
| Carry and switch | −0.526153 | −0.431050 | 3/24 | 0 | −0.431944 | −0.445101 | −0.473539 | −0.269109 | −0.284005 | −0.682603 |

### Full new visits with experience · frozen

Reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.281638 | −0.141528 | 5/24 | 0 | −0.107514 | −0.033899 | −0.304929 | −0.170588 | −0.173060 | −0.059180 |
| One switch | −0.140110 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.525372 | −0.385262 | 0/24 | 0 | −0.296671 | −0.413766 | −0.452806 | −0.190645 | −0.478350 | −0.479336 |
| Carry and switch | −0.505888 | −0.365779 | 1/24 | 0 | −0.320308 | −0.366891 | −0.298355 | −0.354682 | −0.479578 | −0.374859 |

### Full new visits from birth · frozen

Reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.258227 | −0.125492 | 6/24 | 0 | −0.245909 | 0.027720 | −0.329980 | −0.071768 | −0.018338 | −0.114677 |
| One switch | −0.132735 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.515987 | −0.383252 | 0/24 | 0 | −0.333856 | −0.450599 | −0.493858 | −0.130736 | −0.426670 | −0.463789 |
| Carry and switch | −0.501598 | −0.368863 | 0/24 | 0 | −0.411802 | −0.414107 | −0.347860 | −0.252889 | −0.428069 | −0.358450 |

### Returns · carry alone · slow updates

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.257684 | — | — | — | — | — | — | — | — | — |
| One switch | −0.059442 | 0.198242 | 18/24 | 0 | 0.466360 | 0.260094 | 0.107723 | 0.312358 | 0.211207 | −0.168291 |
| Carry state | −0.378283 | −0.120599 | 11/24 | 0 | 0.114040 | −0.123657 | −0.124504 | −0.054240 | −0.235994 | −0.299240 |
| Carry and switch | −0.350948 | −0.093264 | 11/24 | 0 | 0.105527 | −0.051753 | −0.173089 | −0.017257 | −0.177951 | −0.245061 |

### Returns · carry with switches · slow updates

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.257684 | −0.198242 | 6/24 | 0 | −0.466360 | −0.260094 | −0.107723 | −0.312358 | −0.211207 | 0.168291 |
| One switch | −0.059442 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.378283 | −0.318841 | 5/24 | 0 | −0.352320 | −0.383751 | −0.232227 | −0.366598 | −0.447202 | −0.130949 |
| Carry and switch | −0.350948 | −0.291506 | 5/24 | 0 | −0.360833 | −0.311847 | −0.280813 | −0.329615 | −0.389158 | −0.076770 |

### Learning · carry alone · slow updates

Carried minus fresh reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.158845 | — | — | — | — | — | — | — | — | — |
| One switch | −0.096344 | 0.062501 | 14/24 | 0 | 0.100408 | −0.028443 | −0.218594 | 0.180380 | 0.254746 | 0.086509 |
| Carry state | −0.101014 | 0.057832 | 13/24 | 0 | 0.154870 | 0.036404 | −0.121087 | 0.000990 | 0.116351 | 0.159462 |
| Carry and switch | −0.107459 | 0.051386 | 12/24 | 0 | 0.143068 | 0.013063 | −0.235683 | 0.267675 | 0.164888 | −0.044695 |

### Learning · carry with switches · slow updates

Carried minus fresh reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.158845 | −0.062501 | 10/24 | 0 | −0.100408 | 0.028443 | 0.218594 | −0.180380 | −0.254746 | −0.086509 |
| One switch | −0.096344 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.101014 | −0.004669 | 12/24 | 0 | 0.054462 | 0.064847 | 0.097507 | −0.179390 | −0.138395 | 0.072953 |
| Carry and switch | −0.107459 | −0.011115 | 11/24 | 0 | 0.042660 | 0.041507 | −0.017089 | 0.087295 | −0.089858 | −0.131204 |

### Returns · carry alone · frozen

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.367016 | — | — | — | — | — | — | — | — | — |
| One switch | −0.072858 | 0.294158 | 19/24 | 0 | 0.156802 | 0.286559 | 0.479487 | 0.144522 | 0.248110 | 0.449467 |
| Carry state | −0.446190 | −0.079174 | 12/24 | 0 | −0.185442 | 0.008349 | −0.109337 | −0.220929 | 0.260235 | −0.227923 |
| Carry and switch | −0.400993 | −0.033977 | 12/24 | 0 | −0.304564 | 0.068360 | 0.098956 | −0.012521 | 0.106138 | −0.160231 |

### Returns · carry with switches · frozen

Early reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.367016 | −0.294158 | 5/24 | 0 | −0.156802 | −0.286559 | −0.479487 | −0.144522 | −0.248110 | −0.449467 |
| One switch | −0.072858 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.446190 | −0.373332 | 4/24 | 0 | −0.342244 | −0.278209 | −0.588824 | −0.365450 | 0.012125 | −0.677390 |
| Carry and switch | −0.400993 | −0.328135 | 5/24 | 0 | −0.461366 | −0.218198 | −0.380531 | −0.157042 | −0.141972 | −0.609698 |

### Learning · carry alone · frozen

Carried minus fresh reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.099051 | — | — | — | — | — | — | — | — | — |
| One switch | −0.030902 | 0.068149 | 18/24 | 0 | −0.172770 | 0.122639 | 0.116270 | 0.153227 | 0.228846 | −0.039319 |
| Carry state | −0.016305 | 0.082746 | 18/24 | 0 | 0.028652 | 0.084570 | 0.071321 | 0.169093 | 0.182737 | −0.039898 |
| Carry and switch | −0.004202 | 0.094849 | 19/24 | 0 | 0.064369 | 0.101014 | 0.082170 | 0.129849 | 0.183426 | 0.008263 |

### Learning · carry with switches · frozen

Carried minus fresh reward. Higher is better. The reference is **One switch**.

| Method | Mean | Gain | Wins | Ties | 180 | 181 | 182 | 183 | 184 | 185 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.099051 | −0.068149 | 6/24 | 0 | 0.172770 | −0.122639 | −0.116270 | −0.153227 | −0.228846 | 0.039319 |
| One switch | −0.030902 | — | — | — | — | — | — | — | — | — |
| Carry state | −0.016305 | 0.014597 | 13/24 | 0 | 0.201422 | −0.038069 | −0.044949 | 0.015866 | −0.046110 | −0.000579 |
| Carry and switch | −0.004202 | 0.026700 | 11/24 | 0 | 0.237139 | −0.021625 | −0.034100 | −0.023378 | −0.045420 | 0.047582 |

## Can we stop all sensors getting the same weight?

Centering the scores made reward timing matter again. The stronger result came from centering motion scores, which helped in all five settings.

Subtract the average sensor score before turning scores into weights. Keep the 4,058 parameters and all training examples. The reward-order control reverses past rewards only for this calculation. A saturated weight is within 0.01 of its upper or lower limit. See the [design](balanced.md) and [raw trials](./data/balanced.json).

### Smaller extra readings · centering

Reward after goal change. Higher is better. The reference is **Reward**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.025073 | 0.008637 | 13/24 | 0 | 0.086908 | −0.034574 | 0.000929 | 0.033702 | 0.022727 | −0.057873 |
| Reward | 0.016436 | — | — | — | — | — | — | — | — | — |
| Reversed | 0.016436 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Centered motion | 0.161676 | 0.145240 | 23/24 | 0 | 0.179453 | 0.108978 | 0.157616 | 0.012458 | 0.195092 | 0.217845 |
| Centered reward | 0.170085 | 0.153648 | 23/24 | 0 | 0.165092 | 0.128447 | 0.273233 | 0.085225 | 0.148598 | 0.121295 |
| Centered reversed | 0.134332 | 0.117896 | 20/24 | 0 | 0.093264 | 0.032466 | 0.218056 | 0.041403 | 0.220259 | 0.101929 |

### Smaller extra readings · motion reference

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.025073 | — | — | — | — | — | — | — | — | — |
| Reward | 0.016436 | −0.008637 | 11/24 | 0 | −0.086908 | 0.034574 | −0.000929 | −0.033702 | −0.022727 | 0.057873 |
| Reversed | 0.016436 | −0.008637 | 11/24 | 0 | −0.086908 | 0.034574 | −0.000929 | −0.033702 | −0.022727 | 0.057873 |
| Centered motion | 0.161676 | 0.136604 | 18/24 | 0 | 0.092545 | 0.143552 | 0.156687 | −0.021244 | 0.172364 | 0.275718 |
| Centered reward | 0.170085 | 0.145012 | 21/24 | 0 | 0.078184 | 0.163021 | 0.272305 | 0.051523 | 0.125870 | 0.179168 |
| Centered reversed | 0.134332 | 0.109260 | 20/24 | 0 | 0.006356 | 0.067040 | 0.217127 | 0.007701 | 0.197531 | 0.159802 |

### Smaller extra readings · reward order

Reward after goal change. Higher is better. The reference is **Centered reversed**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.025073 | −0.109260 | 4/24 | 0 | −0.006356 | −0.067040 | −0.217127 | −0.007701 | −0.197531 | −0.159802 |
| Reward | 0.016436 | −0.117896 | 4/24 | 0 | −0.093264 | −0.032466 | −0.218056 | −0.041403 | −0.220259 | −0.101929 |
| Reversed | 0.016436 | −0.117896 | 4/24 | 0 | −0.093264 | −0.032466 | −0.218056 | −0.041403 | −0.220259 | −0.101929 |
| Centered motion | 0.161676 | 0.027344 | 15/24 | 0 | 0.086189 | 0.076512 | −0.060440 | −0.028945 | −0.025167 | 0.115916 |
| Centered reward | 0.170085 | 0.035752 | 13/24 | 0 | 0.071828 | 0.095981 | 0.055177 | 0.043822 | −0.071661 | 0.019366 |
| Centered reversed | 0.134332 | — | — | — | — | — | — | — | — | — |

### Smaller extra readings · centered input

Reward after goal change. Higher is better. The reference is **Centered motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.025073 | −0.136604 | 6/24 | 0 | −0.092545 | −0.143552 | −0.156687 | 0.021244 | −0.172364 | −0.275718 |
| Reward | 0.016436 | −0.145240 | 1/24 | 0 | −0.179453 | −0.108978 | −0.157616 | −0.012458 | −0.195092 | −0.217845 |
| Reversed | 0.016436 | −0.145240 | 1/24 | 0 | −0.179453 | −0.108978 | −0.157616 | −0.012458 | −0.195092 | −0.217845 |
| Centered motion | 0.161676 | — | — | — | — | — | — | — | — | — |
| Centered reward | 0.170085 | 0.008408 | 13/24 | 0 | −0.014362 | 0.019469 | 0.115618 | 0.072767 | −0.046494 | −0.096550 |
| Centered reversed | 0.134332 | −0.027344 | 9/24 | 0 | −0.086189 | −0.076512 | 0.060440 | 0.028945 | 0.025167 | −0.115916 |

### Smaller extra readings · saturation

Fraction near a limit. Lower is better. The reference is **Reward**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.571799 | 0.428201 | 24/24 | 0 | 0.459190 | 0.500273 | 0.269065 | 0.761912 | 0.289423 | 0.289340 |
| Reward | 1.000000 | — | — | — | — | — | — | — | — | — |
| Reversed | 1.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Centered motion | 0.002677 | 0.997323 | 24/24 | 0 | 0.994294 | 0.997045 | 0.998311 | 0.996859 | 0.999074 | 0.998356 |
| Centered reward | 0.000100 | 0.999900 | 24/24 | 0 | 0.999923 | 1.000000 | 0.999925 | 0.999701 | 0.999849 | 1.000000 |
| Centered reversed | 0.000012 | 0.999988 | 24/24 | 0 | 1.000000 | 1.000000 | 1.000000 | 0.999926 | 1.000000 | 1.000000 |

### Original units · motion reference

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.049994 | — | — | — | — | — | — | — | — | — |
| Reward | −0.221429 | −0.271423 | 0/24 | 0 | −0.292802 | −0.270770 | −0.220299 | −0.307148 | −0.277431 | −0.260089 |
| Reversed | −0.221429 | −0.271423 | 0/24 | 0 | −0.292802 | −0.270770 | −0.220299 | −0.307148 | −0.277431 | −0.260089 |
| Centered motion | 0.216990 | 0.166996 | 20/24 | 0 | 0.225669 | 0.100019 | 0.236691 | 0.090221 | 0.200862 | 0.148513 |
| Centered reward | 0.028527 | −0.021468 | 8/24 | 0 | 0.100878 | −0.000787 | −0.029840 | −0.119472 | −0.063593 | −0.015992 |
| Centered reversed | −0.049861 | −0.099855 | 5/24 | 0 | −0.041074 | −0.158004 | −0.134153 | −0.122351 | −0.079659 | −0.063891 |

### Original units · reward order

Reward after goal change. Higher is better. The reference is **Centered reversed**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.049994 | 0.099855 | 19/24 | 0 | 0.041074 | 0.158004 | 0.134153 | 0.122351 | 0.079659 | 0.063891 |
| Reward | −0.221429 | −0.171568 | 3/24 | 0 | −0.251728 | −0.112765 | −0.086146 | −0.184797 | −0.197772 | −0.196198 |
| Reversed | −0.221429 | −0.171568 | 3/24 | 0 | −0.251728 | −0.112765 | −0.086146 | −0.184797 | −0.197772 | −0.196198 |
| Centered motion | 0.216990 | 0.266851 | 23/24 | 0 | 0.266743 | 0.258024 | 0.370844 | 0.212572 | 0.280520 | 0.212404 |
| Centered reward | 0.028527 | 0.078388 | 18/24 | 0 | 0.141952 | 0.157218 | 0.104313 | 0.002879 | 0.016066 | 0.047898 |
| Centered reversed | −0.049861 | — | — | — | — | — | — | — | — | — |

### Original units · centered input

Reward after goal change. Higher is better. The reference is **Centered motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.049994 | −0.166996 | 4/24 | 0 | −0.225669 | −0.100019 | −0.236691 | −0.090221 | −0.200862 | −0.148513 |
| Reward | −0.221429 | −0.438419 | 0/24 | 0 | −0.518471 | −0.370789 | −0.456990 | −0.397369 | −0.478293 | −0.408602 |
| Reversed | −0.221429 | −0.438419 | 0/24 | 0 | −0.518471 | −0.370789 | −0.456990 | −0.397369 | −0.478293 | −0.408602 |
| Centered motion | 0.216990 | — | — | — | — | — | — | — | — | — |
| Centered reward | 0.028527 | −0.188463 | 1/24 | 0 | −0.124791 | −0.100806 | −0.266531 | −0.209693 | −0.264454 | −0.164505 |
| Centered reversed | −0.049861 | −0.266851 | 1/24 | 0 | −0.266743 | −0.258024 | −0.370844 | −0.212572 | −0.280520 | −0.212404 |

### Original units · saturation

Fraction near a limit. Lower is better. The reference is **Reward**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.455136 | 0.544864 | 24/24 | 0 | 0.607442 | 0.662823 | 0.377866 | 0.818066 | 0.409531 | 0.393453 |
| Reward | 1.000000 | — | — | — | — | — | — | — | — | — |
| Reversed | 1.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Centered motion | 0.189567 | 0.810433 | 24/24 | 0 | 0.805569 | 0.829419 | 0.808415 | 0.852335 | 0.786835 | 0.780027 |
| Centered reward | 0.000065 | 0.999935 | 24/24 | 0 | 0.999846 | 1.000000 | 0.999925 | 1.000000 | 0.999840 | 1.000000 |
| Centered reversed | 0.000025 | 0.999975 | 24/24 | 0 | 1.000000 | 1.000000 | 1.000000 | 0.999928 | 1.000000 | 0.999921 |

### Random units · motion reference

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.117910 | — | — | — | — | — | — | — | — | — |
| Reward | −0.299621 | −0.181711 | 2/24 | 0 | −0.147032 | −0.296309 | −0.200181 | −0.024729 | −0.225291 | −0.196726 |
| Reversed | −0.299621 | −0.181711 | 2/24 | 0 | −0.147032 | −0.296309 | −0.200181 | −0.024729 | −0.225291 | −0.196726 |
| Centered motion | 0.004877 | 0.122787 | 20/24 | 0 | 0.111375 | 0.142004 | 0.022913 | 0.163846 | 0.069452 | 0.227132 |
| Centered reward | −0.144362 | −0.026453 | 10/24 | 0 | 0.031855 | −0.040892 | −0.036865 | −0.007956 | −0.073396 | −0.031462 |
| Centered reversed | −0.195384 | −0.077474 | 10/24 | 0 | −0.113720 | −0.163890 | −0.108917 | 0.002082 | −0.117254 | 0.036853 |

### Random units · reward order

Reward after goal change. Higher is better. The reference is **Centered reversed**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.117910 | 0.077474 | 14/24 | 0 | 0.113720 | 0.163890 | 0.108917 | −0.002082 | 0.117254 | −0.036853 |
| Reward | −0.299621 | −0.104237 | 6/24 | 0 | −0.033312 | −0.132419 | −0.091264 | −0.026811 | −0.108037 | −0.233579 |
| Reversed | −0.299621 | −0.104237 | 6/24 | 0 | −0.033312 | −0.132419 | −0.091264 | −0.026811 | −0.108037 | −0.233579 |
| Centered motion | 0.004877 | 0.200261 | 21/24 | 0 | 0.225095 | 0.305894 | 0.131830 | 0.161764 | 0.186706 | 0.190279 |
| Centered reward | −0.144362 | 0.051022 | 13/24 | 0 | 0.145576 | 0.122998 | 0.072052 | −0.010038 | 0.043857 | −0.068316 |
| Centered reversed | −0.195384 | — | — | — | — | — | — | — | — | — |

### Random units · centered input

Reward after goal change. Higher is better. The reference is **Centered motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.117910 | −0.122787 | 4/24 | 0 | −0.111375 | −0.142004 | −0.022913 | −0.163846 | −0.069452 | −0.227132 |
| Reward | −0.299621 | −0.304498 | 2/24 | 0 | −0.258406 | −0.438313 | −0.223094 | −0.188575 | −0.294743 | −0.423858 |
| Reversed | −0.299621 | −0.304498 | 2/24 | 0 | −0.258406 | −0.438313 | −0.223094 | −0.188575 | −0.294743 | −0.423858 |
| Centered motion | 0.004877 | — | — | — | — | — | — | — | — | — |
| Centered reward | −0.144362 | −0.149240 | 6/24 | 0 | −0.079519 | −0.182896 | −0.059778 | −0.171802 | −0.142849 | −0.258594 |
| Centered reversed | −0.195384 | −0.200261 | 3/24 | 0 | −0.225095 | −0.305894 | −0.131830 | −0.161764 | −0.186706 | −0.190279 |

### Random units · saturation

Fraction near a limit. Lower is better. The reference is **Reward**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.484461 | 0.515539 | 24/24 | 0 | 0.496833 | 0.625497 | 0.426954 | 0.809574 | 0.341498 | 0.392874 |
| Reward | 1.000000 | — | — | — | — | — | — | — | — | — |
| Reversed | 1.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Centered motion | 0.188112 | 0.811888 | 24/24 | 0 | 0.793141 | 0.768983 | 0.898312 | 0.796485 | 0.755044 | 0.859361 |
| Centered reward | 0.000077 | 0.999923 | 24/24 | 0 | 0.999920 | 1.000000 | 1.000000 | 0.999694 | 1.000000 | 0.999921 |
| Centered reversed | 0.000050 | 0.999950 | 24/24 | 0 | 1.000000 | 0.999925 | 1.000000 | 1.000000 | 1.000000 | 0.999773 |

### Robot arm · motion reference

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.239421 | — | — | — | — | — | — | — | — | — |
| Reward | −0.297411 | −0.057990 | 9/24 | 0 | 0.019694 | −0.042721 | −0.070949 | −0.185507 | −0.035092 | −0.033367 |
| Reversed | −0.297411 | −0.057990 | 9/24 | 0 | 0.019694 | −0.042721 | −0.070949 | −0.185507 | −0.035092 | −0.033367 |
| Centered motion | −0.136901 | 0.102520 | 20/24 | 0 | 0.208063 | 0.081254 | 0.094838 | 0.043376 | −0.002983 | 0.190569 |
| Centered reward | −0.256181 | −0.016760 | 10/24 | 0 | 0.028402 | 0.080188 | 0.020610 | −0.079260 | −0.187659 | 0.037157 |
| Centered reversed | −0.216493 | 0.022928 | 12/24 | 0 | 0.046136 | 0.024331 | 0.052807 | 0.004608 | −0.068078 | 0.077763 |
| No motor input | −0.822752 | −0.583331 | 0/24 | 0 | −0.588280 | −0.595314 | −0.411217 | −0.450047 | −0.781470 | −0.673660 |

### Robot arm · reward order

Whole-visit reward. Higher is better. The reference is **Centered reversed**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.239421 | −0.022928 | 12/24 | 0 | −0.046136 | −0.024331 | −0.052807 | −0.004608 | 0.068078 | −0.077763 |
| Reward | −0.297411 | −0.080918 | 8/24 | 0 | −0.026441 | −0.067052 | −0.123757 | −0.190115 | 0.032986 | −0.111130 |
| Reversed | −0.297411 | −0.080918 | 8/24 | 0 | −0.026441 | −0.067052 | −0.123757 | −0.190115 | 0.032986 | −0.111130 |
| Centered motion | −0.136901 | 0.079592 | 18/24 | 0 | 0.161928 | 0.056922 | 0.042031 | 0.038768 | 0.065096 | 0.112806 |
| Centered reward | −0.256181 | −0.039688 | 10/24 | 0 | −0.017733 | 0.055857 | −0.032197 | −0.083868 | −0.119581 | −0.040606 |
| Centered reversed | −0.216493 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.822752 | −0.606259 | 0/24 | 0 | −0.634415 | −0.619645 | −0.464024 | −0.454654 | −0.713392 | −0.751423 |

### Robot arm · centered input

Whole-visit reward. Higher is better. The reference is **Centered motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.239421 | −0.102520 | 4/24 | 0 | −0.208063 | −0.081254 | −0.094838 | −0.043376 | 0.002983 | −0.190569 |
| Reward | −0.297411 | −0.160510 | 4/24 | 0 | −0.188369 | −0.123974 | −0.165788 | −0.228883 | −0.032110 | −0.223936 |
| Reversed | −0.297411 | −0.160510 | 4/24 | 0 | −0.188369 | −0.123974 | −0.165788 | −0.228883 | −0.032110 | −0.223936 |
| Centered motion | −0.136901 | — | — | — | — | — | — | — | — | — |
| Centered reward | −0.256181 | −0.119280 | 6/24 | 0 | −0.179661 | −0.001065 | −0.074228 | −0.122636 | −0.184676 | −0.153413 |
| Centered reversed | −0.216493 | −0.079592 | 6/24 | 0 | −0.161928 | −0.056922 | −0.042031 | −0.038768 | −0.065096 | −0.112806 |
| No motor input | −0.822752 | −0.685851 | 0/24 | 0 | −0.796343 | −0.676567 | −0.506056 | −0.493422 | −0.778488 | −0.864229 |

### Robot arm · saturation

Fraction near a limit. Lower is better. The reference is **Reward**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.541607 | 0.458393 | 24/24 | 0 | 0.472422 | 0.590701 | 0.272389 | 0.786242 | 0.344893 | 0.283711 |
| Reward | 1.000000 | — | — | — | — | — | — | — | — | — |
| Reversed | 1.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Centered motion | 0.262114 | 0.737886 | 24/24 | 0 | 0.713200 | 0.746737 | 0.760702 | 0.729011 | 0.726247 | 0.751417 |
| Centered reward | 0.000695 | 0.999305 | 24/24 | 0 | 0.999054 | 1.000000 | 0.999805 | 0.998128 | 0.999214 | 0.999626 |
| Centered reversed | 0.000252 | 0.999748 | 24/24 | 0 | 0.999627 | 1.000000 | 0.999815 | 0.999233 | 1.000000 | 0.999812 |

### Tracker · motion reference

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.163637 | — | — | — | — | — | — | — | — | — |
| Reward | −0.642905 | −0.479268 | 0/24 | 0 | −0.568796 | −0.559627 | −0.539519 | −0.475538 | −0.400936 | −0.331192 |
| Reversed | −0.642905 | −0.479268 | 0/24 | 0 | −0.568796 | −0.559627 | −0.539519 | −0.475538 | −0.400936 | −0.331192 |
| Centered motion | 0.162171 | 0.325808 | 24/24 | 0 | 0.309680 | 0.289705 | 0.374040 | 0.234830 | 0.308513 | 0.438078 |
| Centered reward | −0.110704 | 0.052932 | 15/24 | 0 | 0.041336 | 0.019878 | 0.082029 | 0.069761 | −0.002424 | 0.107014 |
| Centered reversed | −0.177221 | −0.013585 | 14/24 | 0 | −0.006141 | −0.149005 | 0.044687 | −0.108376 | 0.014157 | 0.123170 |
| No motor input | −0.494177 | −0.330540 | 1/24 | 0 | −0.296961 | −0.344425 | −0.398559 | −0.481954 | −0.340546 | −0.120797 |

### Tracker · reward order

Whole-visit reward. Higher is better. The reference is **Centered reversed**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.163637 | 0.013585 | 10/24 | 0 | 0.006141 | 0.149005 | −0.044687 | 0.108376 | −0.014157 | −0.123170 |
| Reward | −0.642905 | −0.465683 | 0/24 | 0 | −0.562655 | −0.410623 | −0.584206 | −0.367163 | −0.415093 | −0.454362 |
| Reversed | −0.642905 | −0.465683 | 0/24 | 0 | −0.562655 | −0.410623 | −0.584206 | −0.367163 | −0.415093 | −0.454362 |
| Centered motion | 0.162171 | 0.339392 | 24/24 | 0 | 0.315821 | 0.438710 | 0.329353 | 0.343206 | 0.294356 | 0.314908 |
| Centered reward | −0.110704 | 0.066517 | 14/24 | 0 | 0.047477 | 0.168882 | 0.037342 | 0.178136 | −0.016580 | −0.016156 |
| Centered reversed | −0.177221 | — | — | — | — | — | — | — | — | — |
| No motor input | −0.494177 | −0.316956 | 1/24 | 0 | −0.290820 | −0.195420 | −0.443246 | −0.373578 | −0.354703 | −0.243967 |

### Tracker · centered input

Whole-visit reward. Higher is better. The reference is **Centered motion**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.163637 | −0.325808 | 0/24 | 0 | −0.309680 | −0.289705 | −0.374040 | −0.234830 | −0.308513 | −0.438078 |
| Reward | −0.642905 | −0.805076 | 0/24 | 0 | −0.878476 | −0.849333 | −0.913558 | −0.710369 | −0.709449 | −0.769270 |
| Reversed | −0.642905 | −0.805076 | 0/24 | 0 | −0.878476 | −0.849333 | −0.913558 | −0.710369 | −0.709449 | −0.769270 |
| Centered motion | 0.162171 | — | — | — | — | — | — | — | — | — |
| Centered reward | −0.110704 | −0.272875 | 0/24 | 0 | −0.268344 | −0.269828 | −0.292010 | −0.165070 | −0.310937 | −0.331064 |
| Centered reversed | −0.177221 | −0.339392 | 0/24 | 0 | −0.315821 | −0.438710 | −0.329353 | −0.343206 | −0.294356 | −0.314908 |
| No motor input | −0.494177 | −0.656348 | 0/24 | 0 | −0.606641 | −0.634130 | −0.772599 | −0.716785 | −0.649059 | −0.558875 |

### Tracker · saturation

Fraction near a limit. Lower is better. The reference is **Reward**.

| Method | Mean | Gain | Wins | Ties | 150 | 151 | 152 | 153 | 154 | 155 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.634812 | 0.365188 | 24/24 | 0 | 0.338680 | 0.549665 | 0.167972 | 0.706559 | 0.227699 | 0.200552 |
| Reward | 1.000000 | — | — | — | — | — | — | — | — | — |
| Reversed | 1.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Centered motion | 0.479426 | 0.520574 | 24/24 | 0 | 0.442980 | 0.503864 | 0.546792 | 0.534731 | 0.506574 | 0.588501 |
| Centered reward | 0.000000 | 1.000000 | 24/24 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Centered reversed | 0.000000 | 1.000000 | 24/24 | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

## Can one training schedule serve both arms?

An even mix raised average reward across the two arms. The ordinary arm still started more slowly. The mix earned a test on the new rover.

For half the updates we learned to predict four successive positions from a measured starting point. For the other half we learned one change at a time. The gradual mix varied the proportion over training. All four models got the same 4,096 updates. See the [design](mixed-horizon.md) and [raw trials](./data/mixed-horizon.json).

### Schedule decision

| Schedule | Ordinary | Delayed | Mean | Worst shortfall |
| --- | ---: | ---: | ---: | ---: |
| teacher | 0.115939 | −0.070236 | 0.022852 | 0.043049 |
| path | 0.075746 | −0.027187 | 0.024279 | 0.040193 |
| mixed | 0.105745 | 0.038001 | 0.071873 | 0.010194 |
| curriculum | 0.066193 | 0.005980 | 0.036087 | 0.049746 |

The rule selected **mixed**. The next table compares cumulative squared error to predicting no motion, pooled separately for each body and forecast horizon. Below one is better than predicting no motion.

| Body | Schedule | 100 ms | 200 ms | 400 ms | 800 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slide | Measured history | 0.123526 | 0.201523 | 0.332103 | 0.508719 |
| Slide | Predict positions | 0.153458 | 0.218303 | 0.330068 | 0.518883 |
| Slide | Even mix | 0.155673 | 0.224630 | 0.342485 | 0.515004 |
| Slide | Gradual mix | 0.155674 | 0.221585 | 0.327528 | 0.492778 |
| Lattice | Measured history | 0.174216 | 0.356777 | 0.684430 | 0.909539 |
| Lattice | Predict positions | 0.224607 | 0.417324 | 0.733657 | 0.972295 |
| Lattice | Even mix | 0.220608 | 0.405518 | 0.703275 | 0.920925 |
| Lattice | Gradual mix | 0.221870 | 0.412760 | 0.723228 | 0.939246 |
| Rotors | Measured history | 0.080113 | 0.170292 | 0.368557 | 0.725894 |
| Rotors | Predict positions | 0.109904 | 0.202067 | 0.395339 | 0.747880 |
| Rotors | Even mix | 0.110925 | 0.202533 | 0.379782 | 0.666782 |
| Rotors | Gradual mix | 0.109682 | 0.202878 | 0.392514 | 0.744644 |
| Contact | Measured history | 0.143873 | 0.213566 | 0.344405 | 0.517724 |
| Contact | Predict positions | 0.171369 | 0.232561 | 0.358042 | 0.554271 |
| Contact | Even mix | 0.172433 | 0.240684 | 0.367948 | 0.547917 |
| Contact | Gradual mix | 0.169855 | 0.232704 | 0.354039 | 0.532137 |
| Ordinary arm | Measured history | 1.076088 | 1.105177 | 1.065311 | 1.182971 |
| Ordinary arm | Predict positions | 1.066751 | 1.094235 | 1.083934 | 1.240028 |
| Ordinary arm | Even mix | 1.051194 | 1.052053 | 0.998205 | 1.090568 |
| Ordinary arm | Gradual mix | 1.062261 | 1.075894 | 1.048310 | 1.204431 |
| Delayed arm | Measured history | 1.103014 | 1.135184 | 1.126503 | 1.301039 |
| Delayed arm | Predict positions | 1.140592 | 1.152648 | 1.100502 | 1.307206 |
| Delayed arm | Even mix | 1.125379 | 1.122325 | 1.052185 | 1.174354 |
| Delayed arm | Gradual mix | 1.136289 | 1.141886 | 1.094013 | 1.265610 |
| Planar drone | Measured history | 1.890604 | 1.736888 | 1.667902 | 1.621563 |
| Planar drone | Predict positions | 1.934764 | 1.705044 | 1.540308 | 1.626017 |
| Planar drone | Even mix | 1.902063 | 1.645896 | 1.440437 | 1.490496 |
| Planar drone | Gradual mix | 1.920121 | 1.653519 | 1.483125 | 1.621744 |

### Ordinary arm · full visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.115939 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.075746 | −0.040193 | 10/24 | 0 | −0.191706 | −0.026044 | −0.122603 | 0.037467 | 0.040775 | 0.020950 |
| Even mix | 0.105745 | −0.010194 | 14/24 | 0 | −0.007509 | 0.070579 | 0.062784 | −0.005258 | −0.103985 | −0.077777 |
| Gradual mix | 0.066193 | −0.049746 | 7/24 | 0 | −0.057097 | −0.044727 | −0.116465 | −0.051824 | −0.034429 | 0.006064 |

### Delayed arm · full visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.070236 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.027187 | 0.043049 | 17/24 | 0 | 0.232603 | 0.007355 | −0.055063 | 0.076271 | 0.162198 | −0.165072 |
| Even mix | 0.038001 | 0.108237 | 19/24 | 0 | 0.230058 | 0.057619 | 0.153653 | 0.041567 | 0.073490 | 0.093036 |
| Gradual mix | 0.005980 | 0.076216 | 17/24 | 0 | 0.243863 | 0.067625 | −0.136898 | 0.041129 | 0.089305 | 0.152274 |

### Planar drone · full visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.888703 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.888908 | −0.000205 | 13/24 | 0 | −0.008793 | 0.008013 | 0.015857 | 0.003400 | −0.020218 | 0.000513 |
| Even mix | −0.884877 | 0.003826 | 15/24 | 0 | −0.001184 | 0.012036 | −0.008758 | 0.011903 | 0.001762 | 0.007194 |
| Gradual mix | −0.886604 | 0.002099 | 12/24 | 0 | 0.002070 | 0.001704 | 0.007950 | 0.003287 | −0.004691 | 0.002271 |

### Ordinary arm · first five seconds

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.049700 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.026099 | −0.023601 | 9/24 | 0 | 0.002731 | −0.076507 | −0.040632 | −0.060239 | −0.108632 | 0.141673 |
| Even mix | −0.044264 | −0.093965 | 9/24 | 0 | 0.032008 | −0.111282 | −0.096477 | −0.080011 | −0.228204 | −0.079823 |
| Gradual mix | 0.015705 | −0.033995 | 8/24 | 0 | 0.001166 | −0.036599 | −0.023751 | −0.089691 | −0.090727 | 0.035631 |

### Delayed arm · first five seconds

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.149704 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.073869 | 0.075835 | 14/24 | 0 | 0.124963 | 0.050640 | 0.158197 | −0.066348 | 0.204859 | −0.017301 |
| Even mix | −0.074660 | 0.075044 | 17/24 | 0 | 0.137719 | 0.026901 | 0.145401 | −0.048250 | 0.163181 | 0.025310 |
| Gradual mix | −0.070733 | 0.078971 | 16/24 | 0 | 0.156540 | 0.018842 | 0.201106 | −0.075198 | 0.159191 | 0.013345 |

### Planar drone · first five seconds

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.892846 | — | — | — | — | — | — | — | — | — |
| Predict positions | −0.902171 | −0.009325 | 11/24 | 0 | −0.056792 | 0.002438 | −0.023168 | 0.007272 | −0.006079 | 0.020377 |
| Even mix | −0.904936 | −0.012090 | 7/24 | 0 | −0.067086 | 0.014004 | −0.023268 | 0.003054 | −0.007398 | 0.008152 |
| Gradual mix | −0.894752 | −0.001906 | 12/24 | 0 | −0.004542 | 0.001798 | −0.023672 | 0.007353 | −0.009812 | 0.017436 |

### Ordinary arm · action effect

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.058513 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.062865 | −0.004352 | 0/24 | 0 | −0.004883 | −0.004204 | −0.003809 | −0.004205 | −0.004725 | −0.004285 |
| Even mix | 0.061828 | −0.003314 | 1/24 | 0 | −0.003718 | −0.003246 | −0.002846 | −0.004205 | −0.003592 | −0.002278 |
| Gradual mix | 0.062646 | −0.004133 | 1/24 | 0 | −0.004741 | −0.003440 | −0.004480 | −0.005096 | −0.004111 | −0.002928 |

### Delayed arm · action effect

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.042897 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.052660 | −0.009763 | 0/24 | 0 | −0.011577 | −0.011533 | −0.009914 | −0.010412 | −0.006247 | −0.008896 |
| Even mix | 0.049879 | −0.006982 | 1/24 | 0 | −0.009998 | −0.005753 | −0.007393 | −0.009740 | −0.003060 | −0.005946 |
| Gradual mix | 0.050541 | −0.007644 | 0/24 | 0 | −0.010538 | −0.007543 | −0.008505 | −0.008363 | −0.004038 | −0.006875 |

### Planar drone · action effect

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.040794 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.040127 | 0.000668 | 14/24 | 0 | −0.003022 | 0.003270 | 0.000905 | 0.002623 | 0.000670 | −0.000440 |
| Even mix | 0.037267 | 0.003528 | 21/24 | 0 | −0.000009 | 0.005853 | 0.003767 | 0.004313 | 0.004264 | 0.002978 |
| Gradual mix | 0.037983 | 0.002812 | 19/24 | 0 | −0.000723 | 0.005036 | 0.002530 | 0.004816 | 0.002966 | 0.002245 |

### Ordinary arm · motion

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.095970 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.096077 | −0.000108 | 11/24 | 0 | −0.000688 | 0.000678 | 0.000079 | 0.000374 | −0.001054 | −0.000034 |
| Even mix | 0.095357 | 0.000612 | 14/24 | 0 | 0.000161 | 0.002211 | −0.000408 | 0.001327 | −0.000890 | 0.001272 |
| Gradual mix | 0.096120 | −0.000151 | 13/24 | 0 | −0.000975 | 0.000721 | 0.000119 | 0.000356 | −0.001104 | −0.000022 |

### Delayed arm · motion

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.098193 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.102449 | −0.004256 | 0/24 | 0 | −0.004454 | −0.005220 | −0.004604 | −0.004063 | −0.004276 | −0.002920 |
| Even mix | 0.101811 | −0.003618 | 0/24 | 0 | −0.004038 | −0.003298 | −0.004941 | −0.003515 | −0.004066 | −0.001852 |
| Gradual mix | 0.102282 | −0.004089 | 0/24 | 0 | −0.004672 | −0.004280 | −0.004433 | −0.003811 | −0.004404 | −0.002937 |

### Planar drone · motion

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.107892 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.110282 | −0.002390 | 6/24 | 0 | −0.006386 | 0.002658 | −0.002319 | −0.003442 | −0.003716 | −0.001136 |
| Even mix | 0.109220 | −0.001328 | 7/24 | 0 | −0.005012 | 0.004082 | −0.002965 | −0.001765 | −0.002600 | 0.000294 |
| Gradual mix | 0.110258 | −0.002366 | 6/24 | 0 | −0.006708 | 0.002785 | −0.002493 | −0.003303 | −0.003007 | −0.001469 |

### Drone crashes

Crashes in 20 seconds. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 13.375000 | — | — | — | — | — | — | — | — | — |
| Predict positions | 13.208333 | 0.166667 | 9/24 | 9 | −0.250000 | −0.250000 | 1.250000 | 0.750000 | −0.500000 | 0.000000 |
| Even mix | 13.208333 | 0.166667 | 10/24 | 7 | −0.250000 | 0.000000 | 1.250000 | 0.500000 | −0.750000 | 0.250000 |
| Gradual mix | 13.375000 | 0.000000 | 8/24 | 8 | −0.500000 | −0.750000 | 1.250000 | 0.500000 | −0.750000 | 0.250000 |

### Source prediction

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.032677 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.036537 | −0.003859 | 0/6 | 0 | −0.003923 | −0.004236 | −0.003699 | −0.003756 | −0.003922 | −0.003620 |
| Even mix | 0.036554 | −0.003877 | 0/6 | 0 | −0.004098 | −0.003639 | −0.003627 | −0.003892 | −0.004115 | −0.003890 |
| Gradual mix | 0.036478 | −0.003801 | 0/6 | 0 | −0.003913 | −0.003808 | −0.003528 | −0.003627 | −0.004233 | −0.003694 |

### Ordinary arm · command choice

Extra squared distance. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.059876 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.078210 | −0.018334 | 5/24 | 1 | −0.035984 | −0.006606 | −0.030516 | 0.002996 | −0.019639 | −0.020255 |
| Even mix | 0.076064 | −0.016188 | 8/24 | 1 | −0.040213 | −0.013968 | −0.021723 | 0.005641 | −0.023038 | −0.003826 |
| Gradual mix | 0.077294 | −0.017418 | 8/24 | 2 | −0.043944 | −0.006014 | −0.019301 | 0.008521 | −0.032129 | −0.011640 |

### Delayed arm · command choice

Extra squared distance. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.043103 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.038424 | 0.004680 | 13/24 | 0 | 0.002132 | 0.000022 | 0.013145 | 0.007269 | −0.007820 | 0.013331 |
| Even mix | 0.037307 | 0.005797 | 14/24 | 1 | 0.005473 | 0.002342 | 0.014166 | 0.006414 | −0.008821 | 0.015206 |
| Gradual mix | 0.038073 | 0.005030 | 13/24 | 1 | 0.005123 | −0.000973 | 0.013582 | 0.005242 | −0.006513 | 0.013720 |

### Planar drone · command choice

Extra squared distance. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.016735 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.020032 | −0.003297 | 5/24 | 2 | −0.007103 | −0.000426 | −0.004000 | −0.003967 | −0.001571 | −0.002715 |
| Even mix | 0.018470 | −0.001735 | 7/24 | 2 | 0.002009 | −0.003320 | −0.005044 | −0.000498 | −0.000836 | −0.002722 |
| Gradual mix | 0.019112 | −0.002377 | 10/24 | 1 | −0.005495 | −0.001926 | −0.003025 | 0.001853 | −0.003250 | −0.002419 |

### Generated worlds · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.376066 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.384601 | −0.008535 | 2/6 | 0 | 0.009959 | −0.019309 | −0.024602 | −0.021061 | −0.005436 | 0.009240 |
| Even mix | 0.376008 | 0.000058 | 3/6 | 0 | −0.009516 | 0.018962 | −0.010385 | 0.000452 | −0.005710 | 0.006546 |
| Gradual mix | 0.378354 | −0.002288 | 3/6 | 0 | 0.005148 | −0.009557 | −0.001136 | 0.003743 | −0.017134 | 0.005211 |

### Ordinary arm · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.349967 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.357648 | −0.007682 | 9/24 | 0 | 0.025236 | −0.003260 | −0.043168 | −0.026764 | −0.001297 | 0.003163 |
| Even mix | 0.335766 | 0.014201 | 16/24 | 0 | 0.021158 | 0.060658 | −0.020094 | −0.005980 | 0.010076 | 0.019384 |
| Gradual mix | 0.353550 | −0.003584 | 12/24 | 0 | 0.035052 | −0.005500 | −0.014085 | −0.013557 | −0.014561 | −0.008850 |

### Delayed arm · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.371578 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.372002 | −0.000423 | 10/24 | 0 | 0.036771 | 0.000276 | −0.028472 | −0.022017 | 0.003958 | 0.006944 |
| Even mix | 0.352404 | 0.019175 | 19/24 | 0 | 0.027207 | 0.059221 | −0.009626 | −0.014882 | 0.025631 | 0.027498 |
| Gradual mix | 0.367380 | 0.004198 | 11/24 | 0 | 0.048991 | −0.005971 | −0.007140 | −0.009114 | 0.004137 | −0.005715 |

### Planar drone · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.365192 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.364890 | 0.000303 | 11/24 | 0 | 0.006652 | −0.016327 | 0.005769 | −0.000670 | 0.022901 | −0.016510 |
| Even mix | 0.350615 | 0.014577 | 17/24 | 0 | −0.021828 | 0.037582 | 0.012320 | 0.013407 | 0.036147 | 0.009835 |
| Gradual mix | 0.363661 | 0.001531 | 13/24 | 0 | 0.021651 | −0.032954 | 0.024675 | 0.010766 | 0.009001 | −0.023950 |

### Generated worlds · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.193206 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.197294 | −0.004088 | 2/6 | 0 | −0.000372 | −0.010796 | 0.000253 | −0.009982 | −0.004769 | 0.001139 |
| Even mix | 0.196984 | −0.003778 | 1/6 | 0 | −0.006304 | −0.002271 | 0.001394 | −0.004261 | −0.005866 | −0.005358 |
| Gradual mix | 0.196367 | −0.003161 | 1/6 | 0 | −0.003203 | −0.009079 | 0.004866 | −0.003072 | −0.006755 | −0.001725 |

### Ordinary arm · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.236738 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.237464 | −0.000726 | 12/24 | 0 | 0.009396 | 0.012379 | −0.007225 | −0.019008 | 0.003182 | −0.003078 |
| Even mix | 0.228087 | 0.008652 | 16/24 | 0 | 0.009009 | 0.034441 | −0.002045 | 0.000195 | 0.008616 | 0.001693 |
| Gradual mix | 0.234349 | 0.002389 | 11/24 | 0 | 0.010789 | 0.007390 | 0.005170 | −0.003491 | 0.000717 | −0.006239 |

### Delayed arm · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.245779 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.244213 | 0.001566 | 10/24 | 0 | 0.016474 | −0.006226 | −0.008886 | −0.003630 | 0.011841 | −0.000178 |
| Even mix | 0.238169 | 0.007609 | 16/24 | 0 | 0.016631 | 0.006856 | −0.007006 | −0.000461 | 0.019811 | 0.009826 |
| Gradual mix | 0.243884 | 0.001895 | 11/24 | 0 | 0.017496 | −0.013238 | −0.001632 | 0.003769 | 0.011674 | −0.006697 |

### Planar drone · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.260335 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.250896 | 0.009439 | 16/24 | 0 | 0.002554 | 0.018242 | 0.005916 | 0.022999 | 0.010859 | −0.003937 |
| Even mix | 0.242383 | 0.017951 | 19/24 | 0 | −0.003205 | 0.033351 | 0.009442 | 0.038448 | 0.020137 | 0.009535 |
| Gradual mix | 0.246248 | 0.014087 | 17/24 | 0 | 0.006544 | 0.015329 | 0.013890 | 0.039203 | 0.012680 | −0.003126 |

### Generated worlds · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.082633 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.087941 | −0.005309 | 0/6 | 0 | −0.003997 | −0.008586 | −0.002200 | −0.007101 | −0.005778 | −0.004189 |
| Even mix | 0.088325 | −0.005693 | 0/6 | 0 | −0.004951 | −0.006186 | −0.003243 | −0.006721 | −0.006441 | −0.006613 |
| Gradual mix | 0.088042 | −0.005409 | 0/6 | 0 | −0.004647 | −0.007508 | −0.001955 | −0.006608 | −0.006523 | −0.005213 |

### Ordinary arm · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.154564 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.152568 | 0.001996 | 15/24 | 0 | 0.008141 | 0.006280 | −0.001321 | −0.001401 | 0.000012 | 0.000262 |
| Even mix | 0.149693 | 0.004871 | 15/24 | 0 | 0.006860 | 0.011889 | 0.001645 | 0.004514 | 0.001163 | 0.003152 |
| Gradual mix | 0.151427 | 0.003137 | 13/24 | 0 | 0.007681 | 0.003336 | 0.005015 | 0.002351 | 0.000064 | 0.000376 |

### Delayed arm · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.158340 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.159982 | −0.001642 | 10/24 | 0 | 0.004408 | −0.008429 | −0.006526 | −0.000591 | 0.001357 | −0.000071 |
| Even mix | 0.157150 | 0.001189 | 12/24 | 0 | 0.005169 | −0.002625 | −0.005392 | −0.000391 | 0.005041 | 0.005334 |
| Gradual mix | 0.159001 | −0.000661 | 11/24 | 0 | 0.003965 | −0.008246 | −0.001990 | −0.000625 | 0.003457 | −0.000528 |

### Planar drone · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.176230 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.175402 | 0.000827 | 13/24 | 0 | 0.000222 | 0.014348 | −0.009338 | 0.005651 | −0.000611 | −0.005307 |
| Even mix | 0.171957 | 0.004273 | 15/24 | 0 | −0.003124 | 0.020884 | −0.006091 | 0.011713 | 0.004603 | −0.002348 |
| Gradual mix | 0.172459 | 0.003770 | 16/24 | 0 | −0.000499 | 0.017445 | −0.003917 | 0.013078 | 0.003420 | −0.006906 |

### Generated worlds · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.032665 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.036867 | −0.004201 | 0/6 | 0 | −0.003476 | −0.005581 | −0.003037 | −0.004660 | −0.004449 | −0.004005 |
| Even mix | 0.036908 | −0.004242 | 0/6 | 0 | −0.003626 | −0.004419 | −0.003328 | −0.004897 | −0.004551 | −0.004632 |
| Gradual mix | 0.036825 | −0.004160 | 0/6 | 0 | −0.003475 | −0.004641 | −0.003021 | −0.004918 | −0.004695 | −0.004209 |

### Ordinary arm · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.099090 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.098276 | 0.000814 | 13/24 | 0 | 0.005049 | 0.000563 | −0.000380 | −0.002055 | 0.000904 | 0.000800 |
| Even mix | 0.097542 | 0.001548 | 13/24 | 0 | 0.006066 | 0.001752 | −0.000335 | −0.000136 | −0.000191 | 0.002130 |
| Gradual mix | 0.098367 | 0.000723 | 12/24 | 0 | 0.005290 | −0.001493 | 0.000941 | −0.001023 | −0.000548 | 0.001169 |

### Delayed arm · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.100949 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.103932 | −0.002983 | 8/24 | 0 | 0.000716 | −0.006958 | −0.004856 | −0.005426 | −0.001649 | 0.000274 |
| Even mix | 0.103013 | −0.002064 | 9/24 | 0 | 0.001492 | −0.005301 | −0.004443 | −0.005365 | −0.001126 | 0.002362 |
| Gradual mix | 0.103844 | −0.002895 | 7/24 | 0 | 0.000535 | −0.007407 | −0.003503 | −0.005481 | −0.001939 | 0.000426 |

### Planar drone · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.101125 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.103167 | −0.002042 | 7/24 | 0 | −0.002255 | 0.009804 | −0.011388 | −0.002463 | −0.002835 | −0.003116 |
| Even mix | 0.102080 | −0.000955 | 10/24 | 0 | −0.002715 | 0.012045 | −0.011580 | 0.000083 | −0.001304 | −0.002258 |
| Gradual mix | 0.102660 | −0.001535 | 8/24 | 0 | −0.002707 | 0.010749 | −0.010114 | −0.000563 | −0.001917 | −0.004657 |

### Ordinary arm · versus position training

Reward. Higher is better. The reference is **Predict positions**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.115939 | 0.040193 | 14/24 | 0 | 0.191706 | 0.026044 | 0.122603 | −0.037467 | −0.040775 | −0.020950 |
| Predict positions | 0.075746 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.105745 | 0.029999 | 12/24 | 0 | 0.184198 | 0.096623 | 0.185387 | −0.042725 | −0.144760 | −0.098727 |
| Gradual mix | 0.066193 | −0.009553 | 9/24 | 0 | 0.134609 | −0.018683 | 0.006138 | −0.089292 | −0.075204 | −0.014886 |

### Delayed arm · versus position training

Reward. Higher is better. The reference is **Predict positions**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.070236 | −0.043049 | 7/24 | 0 | −0.232603 | −0.007355 | 0.055063 | −0.076271 | −0.162198 | 0.165072 |
| Predict positions | −0.027187 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.038001 | 0.065188 | 13/24 | 0 | −0.002545 | 0.050264 | 0.208716 | −0.034704 | −0.088707 | 0.258108 |
| Gradual mix | 0.005980 | 0.033168 | 9/24 | 0 | 0.011260 | 0.060270 | −0.081835 | −0.035143 | −0.072893 | 0.317346 |

### Planar drone · versus position training

Reward. Higher is better. The reference is **Predict positions**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.888703 | 0.000205 | 11/24 | 0 | 0.008793 | −0.008013 | −0.015857 | −0.003400 | 0.020218 | −0.000513 |
| Predict positions | −0.888908 | — | — | — | — | — | — | — | — | — |
| Even mix | −0.884877 | 0.004030 | 15/24 | 0 | 0.007608 | 0.004024 | −0.024615 | 0.008503 | 0.021980 | 0.006682 |
| Gradual mix | −0.886604 | 0.002303 | 14/24 | 0 | 0.010863 | −0.006309 | −0.007907 | −0.000113 | 0.015527 | 0.001759 |

### Both arms · vs. measured history

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.022852 | — | — | — | — | — | — | — | — | — |
| Predict positions | 0.024279 | 0.001428 | 12/24 | 0 | 0.020448 | −0.009344 | −0.088833 | 0.056869 | 0.101486 | −0.072061 |
| Even mix | 0.071873 | 0.049021 | 15/24 | 0 | 0.111275 | 0.064099 | 0.108219 | 0.018154 | −0.015248 | 0.007629 |
| Gradual mix | 0.036087 | 0.013235 | 13/24 | 0 | 0.093383 | 0.011449 | −0.126681 | −0.005348 | 0.027438 | 0.079169 |

### Both arms · vs. predict positions

Reward. Higher is better. The reference is **Predict positions**.

| Method | Mean | Gain | Wins | Ties | 160 | 161 | 162 | 163 | 164 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.022852 | −0.001428 | 12/24 | 0 | −0.020448 | 0.009344 | 0.088833 | −0.056869 | −0.101486 | 0.072061 |
| Predict positions | 0.024279 | — | — | — | — | — | — | — | — | — |
| Even mix | 0.071873 | 0.047594 | 16/24 | 0 | 0.090826 | 0.073443 | 0.197051 | −0.038715 | −0.116734 | 0.079690 |
| Gradual mix | 0.036087 | 0.011807 | 9/24 | 0 | 0.072935 | 0.020793 | −0.037849 | −0.062217 | −0.074048 | 0.151230 |

## Does the timing of body changes matter?

Three changes at fixed intervals hurt early returns compared with one. When the timing varied, three changes roughly matched one with slow online updates.

Each training batch used the same sequences and donor bodies. We varied where the body changed, with one or three changes in 32 steps. The effect of extra switches compares those two counts with each timing rule. See the [design](cadence.md) and [raw trials](./data/cadence.json).

### Returning bodies · slow updates

Early reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.235143 | −0.222205 | 5/24 | 0 | −0.496885 | −0.253545 | 0.008217 | −0.163038 | −0.110091 | −0.317888 |
| One fixed | −0.013675 | −0.000737 | 10/24 | 0 | −0.104907 | −0.080078 | 0.125219 | 0.164753 | −0.056852 | −0.052555 |
| One varied | −0.012938 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.100401 | −0.087463 | 8/24 | 0 | −0.209640 | −0.004366 | −0.063218 | −0.110407 | −0.126741 | −0.010406 |
| Three varied | 0.006152 | 0.019090 | 14/24 | 0 | −0.065471 | 0.162356 | 0.141825 | −0.135223 | 0.120107 | −0.109051 |

### Learning on new arms · slow updates

Carried minus fresh reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.103909 | 0.013461 | 12/24 | 0 | −0.192680 | 0.175301 | −0.070616 | 0.266900 | 0.127039 | −0.225177 |
| One fixed | −0.066932 | 0.050439 | 14/24 | 0 | −0.091000 | 0.156447 | 0.109278 | 0.091376 | −0.004806 | 0.041339 |
| One varied | −0.117370 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.142357 | −0.024987 | 11/24 | 0 | −0.185188 | 0.209475 | −0.049232 | 0.124699 | −0.026688 | −0.222988 |
| Three varied | −0.101034 | 0.016337 | 12/24 | 0 | −0.188968 | 0.270361 | 0.063711 | 0.082121 | −0.037641 | −0.091564 |

### Remembering a paused body · slow updates

Return minus paused reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.133474 | −0.100802 | 8/24 | 0 | −0.111289 | −0.112368 | 0.240805 | −0.322629 | −0.017683 | −0.281648 |
| One fixed | −0.081342 | −0.048670 | 11/24 | 0 | −0.064307 | −0.136356 | 0.185728 | −0.171422 | −0.094479 | −0.011186 |
| One varied | −0.032672 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.117019 | −0.084346 | 10/24 | 0 | −0.146981 | −0.137678 | 0.058902 | −0.176175 | −0.064065 | −0.040081 |
| Three varied | −0.076526 | −0.043854 | 9/24 | 0 | −0.016946 | −0.051395 | 0.187036 | −0.264854 | −0.032182 | −0.084785 |

### Carrying short-term memory · slow updates

Carried minus cleared reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.139154 | −0.100733 | 9/24 | 0 | −0.169641 | −0.252148 | 0.017386 | 0.016587 | −0.052664 | −0.163920 |
| One fixed | −0.025017 | 0.013404 | 15/24 | 0 | −0.031676 | 0.048865 | 0.120236 | 0.079555 | −0.160336 | 0.023781 |
| One varied | −0.038421 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.047938 | −0.009517 | 13/24 | 0 | −0.061327 | 0.074842 | 0.035780 | 0.064700 | −0.175210 | 0.004114 |
| Three varied | 0.031076 | 0.069497 | 12/24 | 0 | 0.112070 | 0.177289 | 0.135808 | −0.043542 | 0.021520 | 0.013838 |

### New arms with experience · slow updates

Early reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.482037 | −0.106912 | 6/24 | 0 | −0.211889 | 0.024272 | −0.105318 | 0.033430 | −0.073021 | −0.308949 |
| One fixed | −0.311838 | 0.063287 | 17/24 | 0 | 0.012012 | 0.130586 | 0.133146 | 0.086724 | 0.053071 | −0.035818 |
| One varied | −0.375124 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.437934 | −0.062810 | 9/24 | 0 | −0.140803 | 0.016469 | −0.008863 | 0.020813 | 0.026866 | −0.291342 |
| Three varied | −0.409947 | −0.034822 | 8/24 | 0 | −0.054272 | 0.121481 | −0.142869 | 0.002555 | 0.033989 | −0.169819 |

### New arms from birth · slow updates

Early reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.378127 | −0.120373 | 4/24 | 0 | −0.019209 | −0.151029 | −0.034702 | −0.233470 | −0.200060 | −0.083772 |
| One fixed | −0.244906 | 0.012848 | 10/24 | 0 | 0.103012 | −0.025861 | 0.023869 | −0.004652 | 0.057877 | −0.077156 |
| One varied | −0.257754 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.295577 | −0.037823 | 9/24 | 0 | 0.044385 | −0.193006 | 0.040369 | −0.103886 | 0.053554 | −0.068353 |
| Three varied | −0.308913 | −0.051159 | 9/24 | 0 | 0.134696 | −0.148881 | −0.206579 | −0.079566 | 0.071630 | −0.078255 |

### Drone crashes · slow updates

Crashes per life. Lower is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 14.666667 | −0.416667 | 4/24 | 10 | −1.250000 | 0.000000 | −0.750000 | −0.500000 | 0.250000 | −0.250000 |
| One fixed | 14.666667 | −0.416667 | 3/24 | 10 | −1.250000 | −0.250000 | −0.500000 | 0.250000 | −0.250000 | −0.500000 |
| One varied | 14.250000 | — | — | — | — | — | — | — | — | — |
| Three fixed | 14.541667 | −0.291667 | 7/24 | 6 | −1.750000 | −0.500000 | −0.500000 | 0.000000 | 0.250000 | 0.750000 |
| Three varied | 14.458333 | −0.208333 | 7/24 | 6 | −0.750000 | −1.000000 | 0.250000 | 0.250000 | 0.500000 | −0.500000 |

### Change in source error · slow updates

Change in prediction RMSE. Lower is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.002095 | 0.000409 | 16/24 | 0 | 0.000457 | 0.000284 | 0.000372 | −0.000228 | 0.000651 | 0.000918 |
| One fixed | 0.002326 | 0.000178 | 16/24 | 0 | 0.000141 | 0.000591 | −0.000148 | 0.000014 | 0.000117 | 0.000349 |
| One varied | 0.002504 | — | — | — | — | — | — | — | — | — |
| Three fixed | 0.002725 | −0.000221 | 12/24 | 0 | 0.000568 | −0.000110 | −0.000788 | 0.000012 | −0.000905 | −0.000104 |
| Three varied | 0.001994 | 0.000510 | 19/24 | 0 | 0.000408 | 0.000975 | 0.000464 | 0.000326 | 0.000254 | 0.000632 |

### Full return visits · slow updates

Reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.184181 | −0.184687 | 4/24 | 0 | −0.269248 | −0.113843 | −0.205176 | −0.183738 | −0.161697 | −0.174417 |
| One fixed | −0.012568 | −0.013074 | 13/24 | 0 | −0.059139 | −0.066830 | 0.038146 | 0.029900 | −0.058546 | 0.038025 |
| One varied | 0.000506 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.059188 | −0.059693 | 6/24 | 0 | −0.138816 | 0.071872 | 0.032944 | −0.120818 | −0.141969 | −0.061373 |
| Three varied | −0.006335 | −0.006841 | 11/24 | 0 | −0.068465 | 0.147721 | 0.081688 | −0.088936 | −0.057436 | −0.055619 |

### Full new visits with experience · slow updates

Reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.255524 | −0.089764 | 6/24 | 0 | 0.001359 | −0.062916 | −0.055475 | −0.128068 | −0.075811 | −0.217672 |
| One fixed | −0.119430 | 0.046330 | 14/24 | 0 | 0.080332 | 0.042685 | 0.068445 | 0.040769 | 0.036667 | 0.009082 |
| One varied | −0.165760 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.288710 | −0.122950 | 6/24 | 0 | −0.130556 | −0.094037 | −0.132820 | −0.057586 | −0.017834 | −0.304865 |
| Three varied | −0.200272 | −0.034512 | 9/24 | 0 | 0.006163 | 0.070367 | −0.059037 | −0.110765 | 0.013134 | −0.126933 |

### Full new visits from birth · slow updates

Reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.219834 | −0.163041 | 2/24 | 0 | −0.112437 | −0.208832 | −0.149776 | −0.203461 | −0.227625 | −0.076113 |
| One fixed | −0.045704 | 0.011089 | 9/24 | 0 | 0.109454 | 0.059451 | 0.004299 | −0.031082 | −0.018011 | −0.057575 |
| One varied | −0.056794 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.098862 | −0.042068 | 9/24 | 0 | −0.011364 | −0.042374 | 0.008261 | −0.130452 | −0.006528 | −0.069951 |
| Three varied | −0.084139 | −0.027345 | 11/24 | 0 | 0.061485 | 0.044343 | −0.098359 | −0.085197 | −0.043647 | −0.042696 |

### Returning bodies · frozen

Early reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.275200 | −0.143873 | 6/24 | 0 | −0.269436 | −0.019838 | −0.167106 | −0.166830 | 0.096558 | −0.336584 |
| One fixed | −0.123394 | 0.007933 | 13/24 | 0 | −0.271211 | 0.125442 | 0.015000 | −0.042917 | 0.288687 | −0.067403 |
| One varied | −0.131327 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.164153 | −0.032826 | 10/24 | 0 | −0.103262 | −0.114571 | −0.053873 | 0.074473 | 0.076289 | −0.076010 |
| Three varied | −0.064108 | 0.067219 | 16/24 | 0 | 0.076669 | 0.063527 | 0.031525 | 0.026035 | 0.313818 | −0.108260 |

### Learning on new arms · frozen

Carried minus fresh reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.082227 | −0.016040 | 11/24 | 0 | −0.035702 | 0.093556 | −0.136878 | 0.008637 | 0.103020 | −0.128872 |
| One fixed | −0.030030 | 0.036156 | 14/24 | 0 | 0.027947 | 0.054281 | 0.043993 | 0.075863 | −0.050026 | 0.064880 |
| One varied | −0.066187 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.004270 | 0.061917 | 17/24 | 0 | 0.073800 | 0.053357 | 0.011285 | 0.090697 | 0.039338 | 0.103027 |
| Three varied | 0.009973 | 0.076160 | 16/24 | 0 | 0.065986 | 0.100499 | −0.009795 | 0.124804 | 0.089306 | 0.086159 |

### Remembering a paused body · frozen

Return minus paused reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.135420 | −0.123787 | 7/24 | 0 | −0.077598 | −0.325165 | 0.039890 | −0.157170 | 0.065376 | −0.288056 |
| One fixed | −0.050578 | −0.038946 | 13/24 | 0 | −0.248035 | −0.273705 | 0.192128 | 0.060288 | 0.112181 | −0.076531 |
| One varied | −0.011632 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.060657 | −0.049025 | 13/24 | 0 | −0.291407 | −0.274713 | 0.044370 | 0.044453 | 0.093281 | 0.089867 |
| Three varied | −0.093138 | −0.081505 | 11/24 | 0 | −0.031175 | −0.265153 | 0.020932 | −0.007700 | −0.070536 | −0.135400 |

### Carrying short-term memory · frozen

Carried minus cleared reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.021421 | −0.000051 | 11/24 | 0 | −0.047569 | −0.175522 | −0.050909 | −0.017660 | 0.474101 | −0.182748 |
| One fixed | −0.046841 | −0.025472 | 11/24 | 0 | −0.053143 | −0.156224 | −0.109601 | −0.144375 | 0.378333 | −0.067820 |
| One varied | −0.021370 | — | — | — | — | — | — | — | — | — |
| Three fixed | 0.044758 | 0.066128 | 15/24 | 0 | −0.079325 | −0.123670 | 0.066129 | 0.047396 | 0.257350 | 0.228887 |
| Three varied | −0.070577 | −0.049208 | 11/24 | 0 | −0.000691 | −0.119307 | −0.119511 | −0.068840 | 0.088762 | −0.075659 |

### New arms with experience · frozen

Early reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.491645 | −0.160552 | 7/24 | 0 | −0.066216 | −0.106956 | −0.216124 | −0.201665 | −0.158446 | −0.213903 |
| One fixed | −0.292278 | 0.038815 | 11/24 | 0 | 0.051316 | −0.001014 | 0.066862 | 0.045748 | 0.025943 | 0.044037 |
| One varied | −0.331093 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.301239 | 0.029854 | 13/24 | 0 | 0.082099 | −0.081362 | 0.040177 | −0.007708 | 0.097843 | 0.048078 |
| Three varied | −0.299142 | 0.031951 | 14/24 | 0 | 0.181168 | −0.042739 | −0.134691 | 0.013502 | 0.108267 | 0.066198 |

### New arms from birth · frozen

Early reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.409418 | −0.144512 | 4/24 | 0 | −0.030515 | −0.200513 | −0.079246 | −0.210302 | −0.261466 | −0.085031 |
| One fixed | −0.262248 | 0.002659 | 12/24 | 0 | 0.023369 | −0.055296 | 0.022869 | −0.030116 | 0.075969 | −0.020843 |
| One varied | −0.264906 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.296969 | −0.032063 | 9/24 | 0 | 0.008299 | −0.134718 | 0.028892 | −0.098406 | 0.058505 | −0.054949 |
| Three varied | −0.309115 | −0.044209 | 8/24 | 0 | 0.115182 | −0.143239 | −0.124896 | −0.111301 | 0.018961 | −0.019961 |

### Drone crashes · frozen

Crashes per life. Lower is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 14.916667 | 0.208333 | 9/24 | 9 | 0.250000 | 0.500000 | 0.000000 | −0.250000 | 0.500000 | 0.250000 |
| One fixed | 14.708333 | 0.416667 | 11/24 | 10 | 1.000000 | 0.250000 | 0.000000 | 0.250000 | 0.250000 | 0.750000 |
| One varied | 15.125000 | — | — | — | — | — | — | — | — | — |
| Three fixed | 14.208333 | 0.916667 | 14/24 | 8 | 1.000000 | 1.500000 | 1.000000 | 0.500000 | 1.250000 | 0.250000 |
| Three varied | 14.416667 | 0.708333 | 12/24 | 9 | 0.750000 | 0.750000 | 0.000000 | 0.500000 | 1.500000 | 0.750000 |

### Change in source error · frozen

Change in prediction RMSE. Lower is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| One fixed | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| One varied | 0.000000 | — | — | — | — | — | — | — | — | — |
| Three fixed | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Three varied | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### Full return visits · frozen

Reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.247692 | −0.143971 | 7/24 | 0 | −0.189054 | −0.081006 | −0.012198 | −0.064460 | −0.156189 | −0.360918 |
| One fixed | −0.073495 | 0.030227 | 14/24 | 0 | −0.134640 | 0.036669 | 0.095383 | −0.006864 | 0.155742 | 0.035070 |
| One varied | −0.103721 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.138659 | −0.034937 | 11/24 | 0 | −0.176308 | −0.022646 | 0.093042 | 0.017162 | −0.016872 | −0.104001 |
| Three varied | −0.112821 | −0.009100 | 13/24 | 0 | −0.254085 | −0.025240 | 0.060834 | 0.019677 | 0.247292 | −0.103077 |

### Full new visits with experience · frozen

Reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.348619 | −0.175029 | 5/24 | 0 | −0.145113 | −0.187736 | −0.244300 | −0.151107 | −0.220159 | −0.101759 |
| One fixed | −0.141713 | 0.031877 | 12/24 | 0 | 0.085225 | 0.039357 | −0.064506 | 0.147340 | −0.040331 | 0.024175 |
| One varied | −0.173590 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.204979 | −0.031389 | 8/24 | 0 | 0.007407 | −0.139886 | −0.079279 | 0.030137 | −0.012937 | 0.006225 |
| Three varied | −0.187773 | −0.014183 | 14/24 | 0 | 0.036259 | −0.031815 | −0.210750 | 0.086027 | 0.012050 | 0.023131 |

### Full new visits from birth · frozen

Reward. Higher is better. The reference is **One varied**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.281833 | −0.157276 | 4/24 | 0 | −0.077440 | −0.248514 | −0.272013 | −0.066176 | −0.197512 | −0.082002 |
| One fixed | −0.117600 | 0.006957 | 13/24 | 0 | 0.019172 | 0.011881 | −0.056801 | 0.071436 | 0.029846 | −0.033795 |
| One varied | −0.124557 | — | — | — | — | — | — | — | — | — |
| Three fixed | −0.192322 | −0.067765 | 8/24 | 0 | 0.039827 | −0.174871 | −0.086843 | −0.064452 | 0.033196 | −0.153449 |
| Three varied | −0.184296 | −0.059739 | 9/24 | 0 | 0.084200 | −0.118940 | −0.200522 | −0.066080 | 0.016571 | −0.073665 |

### Return · fixed timing · slow updates

Early reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.235143 | −0.221468 | 4/24 | 0 | −0.391978 | −0.173466 | −0.117002 | −0.327791 | −0.053239 | −0.265333 |
| One fixed | −0.013675 | — | — | — | — | — | — | — | — | — |
| One varied | −0.012938 | 0.000737 | 14/24 | 0 | 0.104907 | 0.080078 | −0.125219 | −0.164753 | 0.056852 | 0.052555 |
| Three fixed | −0.100401 | −0.086726 | 11/24 | 0 | −0.104733 | 0.075712 | −0.188437 | −0.275160 | −0.069889 | 0.042149 |
| Three varied | 0.006152 | 0.019827 | 13/24 | 0 | 0.039436 | 0.242435 | 0.016606 | −0.299977 | 0.176959 | −0.056497 |

### Return · one switch · slow updates

Early reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.235143 | −0.221468 | 4/24 | 0 | −0.391978 | −0.173466 | −0.117002 | −0.327791 | −0.053239 | −0.265333 |
| One fixed | −0.013675 | — | — | — | — | — | — | — | — | — |
| One varied | −0.012938 | 0.000737 | 14/24 | 0 | 0.104907 | 0.080078 | −0.125219 | −0.164753 | 0.056852 | 0.052555 |
| Three fixed | −0.100401 | −0.086726 | 11/24 | 0 | −0.104733 | 0.075712 | −0.188437 | −0.275160 | −0.069889 | 0.042149 |
| Three varied | 0.006152 | 0.019827 | 13/24 | 0 | 0.039436 | 0.242435 | 0.016606 | −0.299977 | 0.176959 | −0.056497 |

### Return · three switches · slow updates

Early reward. Higher is better. The reference is **Three fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.235143 | −0.134742 | 7/24 | 0 | −0.287244 | −0.249178 | 0.071435 | −0.052631 | 0.016650 | −0.307482 |
| One fixed | −0.013675 | 0.086726 | 13/24 | 0 | 0.104733 | −0.075712 | 0.188437 | 0.275160 | 0.069889 | −0.042149 |
| One varied | −0.012938 | 0.087463 | 16/24 | 0 | 0.209640 | 0.004366 | 0.063218 | 0.110407 | 0.126741 | 0.010406 |
| Three fixed | −0.100401 | — | — | — | — | — | — | — | — | — |
| Three varied | 0.006152 | 0.106553 | 16/24 | 0 | 0.144169 | 0.166723 | 0.205043 | −0.024817 | 0.246848 | −0.098645 |

### Return · vs. intact episodes · slow updates

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.235143 | — | — | — | — | — | — | — | — | — |
| One fixed | −0.013675 | 0.221468 | 20/24 | 0 | 0.391978 | 0.173466 | 0.117002 | 0.327791 | 0.053239 | 0.265333 |
| One varied | −0.012938 | 0.222205 | 19/24 | 0 | 0.496885 | 0.253545 | −0.008217 | 0.163038 | 0.110091 | 0.317888 |
| Three fixed | −0.100401 | 0.134742 | 17/24 | 0 | 0.287244 | 0.249178 | −0.071435 | 0.052631 | −0.016650 | 0.307482 |
| Three varied | 0.006152 | 0.241295 | 21/24 | 0 | 0.431413 | 0.415901 | 0.133608 | 0.027815 | 0.230198 | 0.208836 |

### Return · effect of extra switches · slow updates

Three minus one. Higher is better. The reference is **Fixed timing**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed timing | −0.086726 | — | — | — | — | — | — | — | — | — |
| Varied timing | 0.019090 | 0.105817 | 15/24 | 0 | 0.039262 | 0.086644 | 0.330262 | 0.139937 | 0.189996 | −0.151200 |

### Retention · fixed timing · slow updates

Return minus paused reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.133474 | −0.052132 | 12/24 | 0 | −0.046982 | 0.023988 | 0.055077 | −0.151207 | 0.076796 | −0.270462 |
| One fixed | −0.081342 | — | — | — | — | — | — | — | — | — |
| One varied | −0.032672 | 0.048670 | 13/24 | 0 | 0.064307 | 0.136356 | −0.185728 | 0.171422 | 0.094479 | 0.011186 |
| Three fixed | −0.117019 | −0.035676 | 13/24 | 0 | −0.082674 | −0.001323 | −0.126826 | −0.004752 | 0.030414 | −0.028896 |
| Three varied | −0.076526 | 0.004816 | 13/24 | 0 | 0.047361 | 0.084961 | 0.001308 | −0.093432 | 0.062298 | −0.073599 |

### Retention · one switch · slow updates

Return minus paused reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.133474 | −0.052132 | 12/24 | 0 | −0.046982 | 0.023988 | 0.055077 | −0.151207 | 0.076796 | −0.270462 |
| One fixed | −0.081342 | — | — | — | — | — | — | — | — | — |
| One varied | −0.032672 | 0.048670 | 13/24 | 0 | 0.064307 | 0.136356 | −0.185728 | 0.171422 | 0.094479 | 0.011186 |
| Three fixed | −0.117019 | −0.035676 | 13/24 | 0 | −0.082674 | −0.001323 | −0.126826 | −0.004752 | 0.030414 | −0.028896 |
| Three varied | −0.076526 | 0.004816 | 13/24 | 0 | 0.047361 | 0.084961 | 0.001308 | −0.093432 | 0.062298 | −0.073599 |

### Retention · three switches · slow updates

Return minus paused reward. Higher is better. The reference is **Three fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.133474 | −0.016456 | 10/24 | 0 | 0.035692 | 0.025310 | 0.181903 | −0.146454 | 0.046382 | −0.241566 |
| One fixed | −0.081342 | 0.035676 | 11/24 | 0 | 0.082674 | 0.001323 | 0.126826 | 0.004752 | −0.030414 | 0.028896 |
| One varied | −0.032672 | 0.084346 | 14/24 | 0 | 0.146981 | 0.137678 | −0.058902 | 0.176175 | 0.064065 | 0.040081 |
| Three fixed | −0.117019 | — | — | — | — | — | — | — | — | — |
| Three varied | −0.076526 | 0.040492 | 14/24 | 0 | 0.130035 | 0.086283 | 0.128134 | −0.088680 | 0.031884 | −0.044703 |

### Retention · vs. intact episodes · slow updates

Return minus paused reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.133474 | — | — | — | — | — | — | — | — | — |
| One fixed | −0.081342 | 0.052132 | 12/24 | 0 | 0.046982 | −0.023988 | −0.055077 | 0.151207 | −0.076796 | 0.270462 |
| One varied | −0.032672 | 0.100802 | 16/24 | 0 | 0.111289 | 0.112368 | −0.240805 | 0.322629 | 0.017683 | 0.281648 |
| Three fixed | −0.117019 | 0.016456 | 14/24 | 0 | −0.035692 | −0.025310 | −0.181903 | 0.146454 | −0.046382 | 0.241566 |
| Three varied | −0.076526 | 0.056948 | 12/24 | 0 | 0.094343 | 0.060973 | −0.053769 | 0.057775 | −0.014498 | 0.196863 |

### Retention · effect of extra switches · slow updates

Three minus one. Higher is better. The reference is **Fixed timing**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed timing | −0.035676 | — | — | — | — | — | — | — | — | — |
| Varied timing | −0.043854 | −0.008178 | 12/24 | 0 | 0.065728 | −0.050072 | 0.313862 | −0.260102 | −0.062595 | −0.055889 |

### Return · fixed timing · frozen

Early reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.275200 | −0.151806 | 10/24 | 0 | 0.001776 | −0.145280 | −0.182106 | −0.123913 | −0.192129 | −0.269181 |
| One fixed | −0.123394 | — | — | — | — | — | — | — | — | — |
| One varied | −0.131327 | −0.007933 | 11/24 | 0 | 0.271211 | −0.125442 | −0.015000 | 0.042917 | −0.288687 | 0.067403 |
| Three fixed | −0.164153 | −0.040759 | 10/24 | 0 | 0.167950 | −0.240013 | −0.068873 | 0.117390 | −0.212398 | −0.008607 |
| Three varied | −0.064108 | 0.059286 | 13/24 | 0 | 0.347881 | −0.061915 | 0.016525 | 0.068952 | 0.025131 | −0.040857 |

### Return · one switch · frozen

Early reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.275200 | −0.151806 | 10/24 | 0 | 0.001776 | −0.145280 | −0.182106 | −0.123913 | −0.192129 | −0.269181 |
| One fixed | −0.123394 | — | — | — | — | — | — | — | — | — |
| One varied | −0.131327 | −0.007933 | 11/24 | 0 | 0.271211 | −0.125442 | −0.015000 | 0.042917 | −0.288687 | 0.067403 |
| Three fixed | −0.164153 | −0.040759 | 10/24 | 0 | 0.167950 | −0.240013 | −0.068873 | 0.117390 | −0.212398 | −0.008607 |
| Three varied | −0.064108 | 0.059286 | 13/24 | 0 | 0.347881 | −0.061915 | 0.016525 | 0.068952 | 0.025131 | −0.040857 |

### Return · three switches · frozen

Early reward. Higher is better. The reference is **Three fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.275200 | −0.111047 | 8/24 | 0 | −0.166174 | 0.094733 | −0.113234 | −0.241303 | 0.020269 | −0.260574 |
| One fixed | −0.123394 | 0.040759 | 14/24 | 0 | −0.167950 | 0.240013 | 0.068873 | −0.117390 | 0.212398 | 0.008607 |
| One varied | −0.131327 | 0.032826 | 14/24 | 0 | 0.103262 | 0.114571 | 0.053873 | −0.074473 | −0.076289 | 0.076010 |
| Three fixed | −0.164153 | — | — | — | — | — | — | — | — | — |
| Three varied | −0.064108 | 0.100045 | 16/24 | 0 | 0.179931 | 0.178098 | 0.085398 | −0.048439 | 0.237529 | −0.032250 |

### Return · vs. intact episodes · frozen

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.275200 | — | — | — | — | — | — | — | — | — |
| One fixed | −0.123394 | 0.151806 | 14/24 | 0 | −0.001776 | 0.145280 | 0.182106 | 0.123913 | 0.192129 | 0.269181 |
| One varied | −0.131327 | 0.143873 | 18/24 | 0 | 0.269436 | 0.019838 | 0.167106 | 0.166830 | −0.096558 | 0.336584 |
| Three fixed | −0.164153 | 0.111047 | 16/24 | 0 | 0.166174 | −0.094733 | 0.113234 | 0.241303 | −0.020269 | 0.260574 |
| Three varied | −0.064108 | 0.211092 | 20/24 | 0 | 0.346105 | 0.083365 | 0.198631 | 0.192865 | 0.217260 | 0.228324 |

### Return · effect of extra switches · frozen

Three minus one. Higher is better. The reference is **Fixed timing**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed timing | −0.040759 | — | — | — | — | — | — | — | — | — |
| Varied timing | 0.067219 | 0.107978 | 12/24 | 0 | −0.091280 | 0.303541 | 0.100398 | −0.091356 | 0.526216 | −0.099653 |

### Retention · fixed timing · frozen

Return minus paused reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.135420 | −0.084842 | 8/24 | 0 | 0.170437 | −0.051460 | −0.152238 | −0.217458 | −0.046805 | −0.211525 |
| One fixed | −0.050578 | — | — | — | — | — | — | — | — | — |
| One varied | −0.011632 | 0.038946 | 11/24 | 0 | 0.248035 | 0.273705 | −0.192128 | −0.060288 | −0.112181 | 0.076531 |
| Three fixed | −0.060657 | −0.010079 | 12/24 | 0 | −0.043373 | −0.001009 | −0.147757 | −0.015835 | −0.018900 | 0.166398 |
| Three varied | −0.093138 | −0.042560 | 11/24 | 0 | 0.216860 | 0.008552 | −0.171196 | −0.067988 | −0.182717 | −0.058869 |

### Retention · one switch · frozen

Return minus paused reward. Higher is better. The reference is **One fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.135420 | −0.084842 | 8/24 | 0 | 0.170437 | −0.051460 | −0.152238 | −0.217458 | −0.046805 | −0.211525 |
| One fixed | −0.050578 | — | — | — | — | — | — | — | — | — |
| One varied | −0.011632 | 0.038946 | 11/24 | 0 | 0.248035 | 0.273705 | −0.192128 | −0.060288 | −0.112181 | 0.076531 |
| Three fixed | −0.060657 | −0.010079 | 12/24 | 0 | −0.043373 | −0.001009 | −0.147757 | −0.015835 | −0.018900 | 0.166398 |
| Three varied | −0.093138 | −0.042560 | 11/24 | 0 | 0.216860 | 0.008552 | −0.171196 | −0.067988 | −0.182717 | −0.058869 |

### Retention · three switches · frozen

Return minus paused reward. Higher is better. The reference is **Three fixed**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.135420 | −0.074762 | 12/24 | 0 | 0.213810 | −0.050452 | −0.004480 | −0.201624 | −0.027905 | −0.377923 |
| One fixed | −0.050578 | 0.010079 | 12/24 | 0 | 0.043373 | 0.001009 | 0.147757 | 0.015835 | 0.018900 | −0.166398 |
| One varied | −0.011632 | 0.049025 | 11/24 | 0 | 0.291407 | 0.274713 | −0.044370 | −0.044453 | −0.093281 | −0.089867 |
| Three fixed | −0.060657 | — | — | — | — | — | — | — | — | — |
| Three varied | −0.093138 | −0.032480 | 11/24 | 0 | 0.260232 | 0.009561 | −0.023439 | −0.052154 | −0.163817 | −0.225266 |

### Retention · vs. intact episodes · frozen

Return minus paused reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.135420 | — | — | — | — | — | — | — | — | — |
| One fixed | −0.050578 | 0.084842 | 16/24 | 0 | −0.170437 | 0.051460 | 0.152238 | 0.217458 | 0.046805 | 0.211525 |
| One varied | −0.011632 | 0.123787 | 17/24 | 0 | 0.077598 | 0.325165 | −0.039890 | 0.157170 | −0.065376 | 0.288056 |
| Three fixed | −0.060657 | 0.074762 | 12/24 | 0 | −0.213810 | 0.050452 | 0.004480 | 0.201624 | 0.027905 | 0.377923 |
| Three varied | −0.093138 | 0.042282 | 15/24 | 0 | 0.046422 | 0.060013 | −0.018958 | 0.149470 | −0.135912 | 0.152656 |

### Retention · effect of extra switches · frozen

Three minus one. Higher is better. The reference is **Fixed timing**.

| Method | Mean | Gain | Wins | Ties | 140 | 141 | 142 | 143 | 144 | 145 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed timing | −0.010079 | — | — | — | — | — | — | — | — | — |
| Varied timing | −0.081505 | −0.071426 | 10/24 | 0 | 0.012197 | −0.264144 | 0.168689 | 0.008134 | −0.051636 | −0.301797 |

## How often should the body change?

One possible change beat three fixed changes with slow updates. The original comparison also changed the timing.

The same recurrent model learned from intact episodes, one randomly placed switch or three switches at eight-step intervals. On returns we also ran two frozen copies, carrying or clearing only the recurrent state. See the [design](memory-probe.md) and [raw trials](./data/memory-probe.json).

### Returning bodies · slow updates

Early reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.237795 | −0.214840 | 4/24 | 0 | −0.175734 | −0.310231 | −0.132394 | −0.183527 | −0.188212 | −0.298944 |
| One possible switch | −0.022955 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.172738 | −0.149783 | 8/24 | 0 | −0.452335 | −0.031378 | −0.009203 | −0.157921 | −0.034569 | −0.213295 |

### Learning on new arms · slow updates

Carried minus fresh reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.141513 | 0.012238 | 15/24 | 0 | −0.064703 | 0.226129 | −0.110656 | 0.093920 | 0.053884 | −0.125148 |
| One possible switch | −0.153751 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.165442 | −0.011691 | 13/24 | 0 | −0.109531 | −0.059560 | −0.116220 | 0.062998 | 0.088630 | 0.063539 |

### Remembering a paused body · slow updates

Return minus paused reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.216729 | −0.137045 | 8/24 | 0 | 0.015574 | −0.284288 | −0.234422 | −0.140280 | 0.068592 | −0.247445 |
| One possible switch | −0.079684 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.069837 | 0.009847 | 12/24 | 0 | 0.149369 | 0.147855 | −0.054547 | −0.115008 | −0.093753 | 0.025168 |

### Carrying short-term memory · slow updates

Carried minus cleared reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.166579 | −0.095071 | 12/24 | 0 | −0.038351 | −0.296261 | −0.284723 | −0.174807 | −0.007357 | 0.231072 |
| One possible switch | −0.071508 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.058839 | 0.012669 | 12/24 | 0 | −0.195240 | −0.013842 | 0.016228 | 0.050934 | 0.035653 | 0.182282 |

### New arms with experience · slow updates

Early reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.367912 | −0.024762 | 11/24 | 0 | −0.064014 | 0.036390 | −0.109803 | 0.022623 | 0.022100 | −0.055866 |
| One possible switch | −0.343150 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.443599 | −0.100449 | 8/24 | 0 | −0.201974 | −0.039128 | −0.199193 | −0.026717 | −0.116728 | −0.018952 |

### New arms from birth · slow updates

Early reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.226399 | −0.036999 | 10/24 | 0 | 0.000690 | −0.189740 | 0.000853 | −0.071297 | −0.031784 | 0.069281 |
| One possible switch | −0.189399 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.278157 | −0.088758 | 9/24 | 0 | −0.092443 | 0.020432 | −0.082972 | −0.089715 | −0.205358 | −0.082491 |

### Drone crashes · slow updates

Crashes per life. Lower is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 14.458333 | 0.000000 | 6/24 | 11 | 0.750000 | −0.750000 | −0.250000 | −0.750000 | 0.000000 | 1.000000 |
| One possible switch | 14.458333 | — | — | — | — | — | — | — | — | — |
| Three switches | 14.291667 | 0.166667 | 10/24 | 8 | 0.250000 | −0.500000 | −0.250000 | 0.000000 | 1.000000 | 0.500000 |

### Change in source error · slow updates

Change in prediction RMSE. Lower is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.002335 | 0.000408 | 17/24 | 0 | 0.000654 | 0.000494 | 0.000863 | 0.000764 | 0.000228 | −0.000553 |
| One possible switch | 0.002743 | — | — | — | — | — | — | — | — | — |
| Three switches | 0.002312 | 0.000431 | 18/24 | 0 | 0.001240 | 0.000508 | −0.000189 | 0.000926 | 0.000032 | 0.000069 |

### Full return visits · slow updates

Reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.128772 | −0.198433 | 5/24 | 0 | −0.086252 | −0.249820 | −0.296385 | −0.175311 | −0.125272 | −0.257558 |
| One possible switch | 0.069661 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.089104 | −0.158765 | 8/24 | 0 | −0.359611 | −0.186236 | −0.192417 | −0.139642 | 0.072865 | −0.147550 |

### Full new visits with experience · slow updates

Reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.240249 | −0.072751 | 3/24 | 0 | −0.020028 | −0.015421 | −0.131102 | −0.058764 | −0.103603 | −0.107591 |
| One possible switch | −0.167498 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.301479 | −0.133981 | 6/24 | 0 | −0.149894 | 0.057685 | −0.223459 | −0.057726 | −0.286420 | −0.144070 |

### Full new visits from birth · slow updates

Reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.188454 | −0.119713 | 4/24 | 0 | −0.065988 | −0.127171 | −0.056808 | −0.200177 | −0.105038 | −0.163097 |
| One possible switch | −0.068741 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.127496 | −0.058755 | 6/24 | 0 | 0.027004 | −0.028714 | −0.047309 | −0.092340 | −0.128271 | −0.082899 |

### Recheck the original comparison · slow updates

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.237795 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.022955 | 0.214840 | 20/24 | 0 | 0.175734 | 0.310231 | 0.132394 | 0.183527 | 0.188212 | 0.298944 |
| Three switches | −0.172738 | 0.065057 | 16/24 | 0 | −0.276601 | 0.278853 | 0.123192 | 0.025606 | 0.153643 | 0.085650 |

### Returning bodies · frozen

Early reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.417360 | −0.217113 | 6/24 | 0 | 0.151079 | −0.270299 | −0.140729 | −0.399428 | −0.273758 | −0.369543 |
| One possible switch | −0.200248 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.145470 | 0.054778 | 12/24 | 0 | 0.514806 | −0.125884 | 0.398067 | −0.277439 | 0.042710 | −0.223591 |

### Learning on new arms · frozen

Carried minus fresh reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.112277 | −0.110460 | 4/24 | 0 | −0.121471 | 0.077426 | −0.111446 | −0.103621 | −0.179339 | −0.224311 |
| One possible switch | −0.001816 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.028022 | −0.026205 | 11/24 | 0 | −0.071591 | 0.023815 | 0.058626 | 0.011021 | −0.127588 | −0.051514 |

### Remembering a paused body · frozen

Return minus paused reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.173301 | −0.085864 | 10/24 | 0 | −0.028896 | 0.012728 | −0.256369 | −0.123464 | −0.031335 | −0.087846 |
| One possible switch | −0.087438 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.035273 | 0.052164 | 13/24 | 0 | −0.005882 | 0.039869 | 0.041118 | 0.013757 | 0.164590 | 0.059535 |

### Carrying short-term memory · frozen

Carried minus cleared reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.200380 | −0.151577 | 8/24 | 0 | 0.060888 | −0.033965 | −0.260503 | −0.217666 | −0.270647 | −0.187572 |
| One possible switch | −0.048803 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.052174 | −0.003371 | 11/24 | 0 | 0.148002 | −0.123008 | 0.086515 | 0.004857 | −0.044214 | −0.092380 |

### New arms with experience · frozen

Early reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.367247 | −0.165007 | 3/24 | 0 | −0.132787 | −0.111440 | −0.143663 | −0.219312 | −0.197968 | −0.184875 |
| One possible switch | −0.202240 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.322438 | −0.120198 | 8/24 | 0 | −0.210036 | 0.069779 | −0.154245 | −0.076950 | −0.242152 | −0.107583 |

### New arms from birth · frozen

Early reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.254971 | −0.054547 | 10/24 | 0 | −0.011317 | −0.188866 | −0.032217 | −0.115691 | −0.018629 | 0.039436 |
| One possible switch | −0.200424 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.294416 | −0.093993 | 7/24 | 0 | −0.138444 | 0.045964 | −0.212871 | −0.087971 | −0.114564 | −0.056068 |

### Drone crashes · frozen

Crashes per life. Lower is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 14.958333 | −0.375000 | 4/24 | 11 | −1.750000 | 0.000000 | −0.250000 | 0.000000 | −0.250000 | 0.000000 |
| One possible switch | 14.583333 | — | — | — | — | — | — | — | — | — |
| Three switches | 13.875000 | 0.708333 | 12/24 | 8 | −0.250000 | 0.250000 | 0.750000 | 0.750000 | 1.000000 | 1.750000 |

### Change in source error · frozen

Change in prediction RMSE. Lower is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| One possible switch | 0.000000 | — | — | — | — | — | — | — | — | — |
| Three switches | 0.000000 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### Full return visits · frozen

Reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.291314 | −0.194510 | 5/24 | 0 | 0.024574 | −0.139564 | −0.107947 | −0.441172 | −0.307525 | −0.195424 |
| One possible switch | −0.096804 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.148206 | −0.051402 | 9/24 | 0 | 0.123892 | −0.096835 | 0.223762 | −0.351650 | −0.026472 | −0.181110 |

### Full new visits with experience · frozen

Reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.293455 | −0.135498 | 5/24 | 0 | −0.103164 | −0.045772 | −0.073119 | −0.175495 | −0.201402 | −0.214037 |
| One possible switch | −0.157957 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.222536 | −0.064579 | 7/24 | 0 | −0.045244 | 0.046292 | −0.068524 | −0.071703 | −0.121765 | −0.126530 |

### Full new visits from birth · frozen

Reward. Higher is better. The reference is **One possible switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.267592 | −0.135088 | 7/24 | 0 | −0.027666 | −0.141641 | −0.087347 | −0.430492 | −0.007996 | −0.115385 |
| One possible switch | −0.132504 | — | — | — | — | — | — | — | — | — |
| Three switches | −0.197720 | −0.065215 | 7/24 | 0 | −0.091933 | 0.060188 | −0.126733 | −0.084997 | −0.011505 | −0.136312 |

### Recheck the original comparison · frozen

Early reward. Higher is better. The reference is **No switch**.

| Method | Mean | Gain | Wins | Ties | 80 | 81 | 82 | 83 | 84 | 85 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No switch | −0.417360 | — | — | — | — | — | — | — | — | — |
| One possible switch | −0.200248 | 0.217113 | 18/24 | 0 | −0.151079 | 0.270299 | 0.140729 | 0.399428 | 0.273758 | 0.369543 |
| Three switches | −0.145470 | 0.271891 | 16/24 | 0 | 0.363727 | 0.144414 | 0.538796 | 0.121989 | 0.316468 | 0.145951 |

## Can the model learn to look further ahead?

Four-step training improved control of the delayed arm but hurt the ordinary arm. Longer forecasts were often more accurate.

Each training block contains four recorded commands. The baseline uses measured history. The alternatives use their own forecasts and learn either each change or the cumulative change. The controller still plans two steps ahead. See the [design](multistep.md) and [raw trials](./data/multistep.json).

### Ordinary arm · full visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.167191 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.056638 | −0.110554 | 6/24 | 0 | −0.054891 | −0.020471 | −0.193640 | −0.165441 | 0.015573 | −0.244452 |
| Predict positions | 0.065673 | −0.101519 | 8/24 | 0 | 0.059372 | −0.047648 | −0.075225 | −0.247106 | −0.056191 | −0.242314 |

### Delayed arm · full visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.042199 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.066183 | 0.108381 | 19/24 | 0 | 0.141613 | 0.036209 | 0.060228 | 0.065428 | 0.129867 | 0.216941 |
| Predict positions | 0.093077 | 0.135275 | 21/24 | 0 | 0.266874 | 0.247309 | 0.151683 | 0.028717 | 0.035840 | 0.081229 |

### Planar drone · full visit

Reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.857424 | — | — | — | — | — | — | — | — | — |
| Predict changes | −0.861143 | −0.003718 | 9/24 | 0 | 0.001287 | 0.000605 | 0.000971 | −0.018344 | 0.001877 | −0.008705 |
| Predict positions | −0.862149 | −0.004725 | 10/24 | 0 | −0.013322 | −0.001663 | 0.008933 | −0.030289 | −0.005729 | 0.013718 |

### Ordinary arm · first five seconds

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.012093 | — | — | — | — | — | — | — | — | — |
| Predict changes | −0.050209 | −0.062302 | 10/24 | 0 | −0.174844 | −0.069837 | 0.029687 | −0.151783 | 0.094481 | −0.101514 |
| Predict positions | −0.022837 | −0.034930 | 10/24 | 0 | −0.038564 | 0.073711 | −0.032882 | −0.089727 | 0.109595 | −0.231712 |

### Delayed arm · first five seconds

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.092971 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.017777 | 0.110748 | 17/24 | 0 | 0.122026 | 0.004897 | −0.073108 | 0.006603 | 0.480089 | 0.123982 |
| Predict positions | −0.032602 | 0.060369 | 19/24 | 0 | 0.135267 | 0.040046 | 0.021055 | 0.035327 | 0.169323 | −0.038805 |

### Planar drone · first five seconds

Early reward. Higher is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | −0.833154 | — | — | — | — | — | — | — | — | — |
| Predict changes | −0.828408 | 0.004746 | 12/24 | 0 | −0.009989 | 0.032521 | 0.013140 | −0.012179 | −0.003302 | 0.008283 |
| Predict positions | −0.835845 | −0.002690 | 9/24 | 0 | −0.011794 | 0.017702 | 0.001926 | −0.020717 | −0.010887 | 0.007628 |

### Ordinary arm · action effect

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.058775 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.063493 | −0.004719 | 1/24 | 0 | −0.005056 | −0.004625 | −0.003456 | −0.005849 | −0.003554 | −0.005774 |
| Predict positions | 0.063184 | −0.004410 | 1/24 | 0 | −0.004113 | −0.004507 | −0.003226 | −0.005660 | −0.003410 | −0.005543 |

### Delayed arm · action effect

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.041427 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.051093 | −0.009665 | 0/24 | 0 | −0.009369 | −0.011265 | −0.009610 | −0.010075 | −0.008559 | −0.009114 |
| Predict positions | 0.050706 | −0.009279 | 0/24 | 0 | −0.008476 | −0.010910 | −0.008836 | −0.009807 | −0.008500 | −0.009144 |

### Planar drone · action effect

Action-effect RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.041732 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.043245 | −0.001512 | 8/24 | 0 | −0.003251 | −0.005481 | 0.000776 | 0.004092 | −0.004124 | −0.001087 |
| Predict positions | 0.041600 | 0.000133 | 10/24 | 0 | −0.003288 | −0.002865 | 0.003737 | 0.004906 | −0.002624 | 0.000930 |

### Ordinary arm · motion

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.090213 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.089075 | 0.001138 | 15/24 | 0 | 0.000057 | −0.001101 | 0.001919 | 0.000677 | 0.003277 | 0.002000 |
| Predict positions | 0.088624 | 0.001589 | 17/24 | 0 | 0.000569 | −0.001384 | 0.003383 | 0.001454 | 0.003455 | 0.002055 |

### Delayed arm · motion

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.092919 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.096956 | −0.004037 | 2/24 | 0 | −0.003675 | −0.007310 | −0.003665 | −0.005107 | −0.001633 | −0.002832 |
| Predict positions | 0.096228 | −0.003309 | 4/24 | 0 | −0.003067 | −0.006882 | −0.002073 | −0.004385 | −0.001399 | −0.002050 |

### Planar drone · motion

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.111416 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.112306 | −0.000890 | 7/24 | 0 | −0.001940 | −0.001667 | −0.001526 | −0.000656 | 0.000407 | 0.000040 |
| Predict positions | 0.111188 | 0.000228 | 13/24 | 0 | −0.001365 | −0.001387 | 0.001057 | 0.001412 | 0.000960 | 0.000691 |

### Drone crashes

Crashes in 20 seconds. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 13.416667 | — | — | — | — | — | — | — | — | — |
| Predict changes | 13.500000 | −0.083333 | 7/24 | 8 | 0.750000 | 0.000000 | −0.250000 | −0.250000 | 0.000000 | −0.750000 |
| Predict positions | 13.083333 | 0.333333 | 10/24 | 9 | 0.250000 | 0.500000 | 0.500000 | −0.250000 | 0.750000 | 0.250000 |

### Source prediction

Prediction RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.032608 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.036370 | −0.003763 | 0/6 | 0 | −0.003815 | −0.003715 | −0.004027 | −0.004198 | −0.003275 | −0.003546 |
| Predict positions | 0.036478 | −0.003870 | 0/6 | 0 | −0.003618 | −0.003963 | −0.004472 | −0.004302 | −0.003321 | −0.003546 |

### Ordinary arm · command choice

Extra squared distance. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.072853 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.087787 | −0.014934 | 12/24 | 1 | −0.005744 | −0.026345 | 0.000762 | 0.031620 | −0.010631 | −0.079267 |
| Predict positions | 0.086167 | −0.013314 | 9/24 | 0 | −0.003561 | −0.050328 | 0.006171 | 0.027398 | −0.005246 | −0.054318 |

### Delayed arm · command choice

Extra squared distance. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.041974 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.031881 | 0.010093 | 17/24 | 0 | 0.002320 | 0.012693 | 0.022853 | 0.006909 | 0.001949 | 0.013837 |
| Predict positions | 0.029592 | 0.012383 | 18/24 | 0 | 0.002111 | 0.020234 | 0.025358 | 0.004350 | 0.007209 | 0.015033 |

### Planar drone · command choice

Extra squared distance. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.013923 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.013414 | 0.000509 | 11/24 | 1 | 0.001472 | 0.000930 | 0.002643 | −0.000854 | −0.000186 | −0.000950 |
| Predict positions | 0.012407 | 0.001516 | 12/24 | 0 | 0.001754 | 0.002884 | 0.004906 | −0.000984 | −0.000036 | 0.000576 |

### Generated worlds · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.388314 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.367577 | 0.020738 | 6/6 | 0 | 0.028807 | 0.011048 | 0.026309 | 0.022202 | 0.020775 | 0.015284 |
| Predict positions | 0.373198 | 0.015116 | 6/6 | 0 | 0.025550 | 0.000722 | 0.021411 | 0.017125 | 0.018017 | 0.007874 |

### Ordinary arm · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.339740 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.322658 | 0.017082 | 20/24 | 0 | 0.043231 | −0.018777 | 0.022235 | 0.018574 | 0.012673 | 0.024555 |
| Predict positions | 0.320749 | 0.018991 | 20/24 | 0 | 0.043497 | −0.018851 | 0.024074 | 0.022823 | 0.016862 | 0.025540 |

### Delayed arm · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.348028 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.341449 | 0.006579 | 15/24 | 0 | 0.038475 | −0.032718 | 0.017472 | 0.011326 | 0.000201 | 0.004721 |
| Predict positions | 0.338580 | 0.009448 | 17/24 | 0 | 0.047816 | −0.042680 | 0.028562 | 0.016126 | −0.000619 | 0.007486 |

### Planar drone · 800 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.369242 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.354877 | 0.014365 | 17/24 | 0 | 0.054484 | −0.004271 | 0.000451 | −0.011279 | 0.025668 | 0.021138 |
| Predict positions | 0.353006 | 0.016236 | 18/24 | 0 | 0.047815 | −0.000906 | 0.016443 | −0.008736 | 0.024745 | 0.018054 |

### Generated worlds · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.196113 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.192023 | 0.004090 | 6/6 | 0 | 0.001669 | 0.005793 | 0.003442 | 0.001988 | 0.006388 | 0.005259 |
| Predict positions | 0.194999 | 0.001114 | 5/6 | 0 | 0.001160 | 0.001542 | 0.000272 | −0.002469 | 0.004336 | 0.001841 |

### Ordinary arm · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.218680 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.210253 | 0.008427 | 15/24 | 0 | 0.000734 | −0.006657 | 0.019191 | 0.017791 | 0.000653 | 0.018851 |
| Predict positions | 0.210669 | 0.008012 | 17/24 | 0 | 0.002569 | −0.010089 | 0.016868 | 0.019705 | 0.000946 | 0.018072 |

### Delayed arm · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.225531 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.221855 | 0.003676 | 12/24 | 0 | 0.001268 | −0.006754 | 0.011382 | 0.014166 | 0.001666 | 0.000328 |
| Predict positions | 0.220214 | 0.005318 | 14/24 | 0 | 0.005969 | −0.006454 | 0.014764 | 0.010772 | 0.003140 | 0.003716 |

### Planar drone · 400 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.252999 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.244608 | 0.008391 | 15/24 | 0 | 0.024292 | 0.020515 | −0.015186 | −0.011439 | 0.020106 | 0.012058 |
| Predict positions | 0.242903 | 0.010095 | 16/24 | 0 | 0.022976 | 0.022276 | −0.004666 | −0.003774 | 0.020341 | 0.003419 |

### Generated worlds · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.082265 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.086365 | −0.004100 | 0/6 | 0 | −0.004585 | −0.004084 | −0.006498 | −0.004394 | −0.003016 | −0.002025 |
| Predict positions | 0.087197 | −0.004932 | 0/6 | 0 | −0.004612 | −0.005242 | −0.007824 | −0.005538 | −0.003574 | −0.002801 |

### Ordinary arm · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.146366 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.141258 | 0.005108 | 16/24 | 0 | 0.004666 | −0.004890 | 0.011488 | 0.012077 | −0.001094 | 0.008401 |
| Predict positions | 0.141073 | 0.005294 | 16/24 | 0 | 0.004175 | −0.008783 | 0.012680 | 0.014293 | 0.001105 | 0.008292 |

### Delayed arm · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.145153 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.149822 | −0.004669 | 8/24 | 0 | 0.000298 | −0.005265 | −0.010597 | 0.002250 | −0.012475 | −0.002224 |
| Predict positions | 0.149099 | −0.003946 | 9/24 | 0 | 0.000146 | −0.008513 | −0.007105 | 0.003732 | −0.011966 | 0.000032 |

### Planar drone · 200 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.174454 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.171951 | 0.002504 | 13/24 | 0 | 0.010229 | 0.007111 | −0.013496 | −0.001257 | 0.007010 | 0.005425 |
| Predict positions | 0.170663 | 0.003791 | 14/24 | 0 | 0.010608 | 0.006843 | −0.007539 | 0.002280 | 0.007830 | 0.002727 |

### Generated worlds · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.032366 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.036516 | −0.004150 | 0/6 | 0 | −0.003907 | −0.004980 | −0.005595 | −0.004082 | −0.003745 | −0.002591 |
| Predict positions | 0.036703 | −0.004337 | 0/6 | 0 | −0.003896 | −0.005229 | −0.006236 | −0.004224 | −0.003691 | −0.002745 |

### Ordinary arm · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.086732 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.084301 | 0.002432 | 17/24 | 0 | 0.000573 | −0.002602 | 0.006474 | 0.004715 | −0.000585 | 0.006014 |
| Predict positions | 0.083779 | 0.002953 | 16/24 | 0 | 0.000186 | −0.003602 | 0.008084 | 0.005775 | 0.000066 | 0.007210 |

### Delayed arm · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.087459 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.091951 | −0.004492 | 9/24 | 0 | −0.001655 | −0.008962 | −0.005601 | −0.001988 | −0.007971 | −0.000777 |
| Predict positions | 0.091448 | −0.003989 | 7/24 | 0 | −0.001771 | −0.009808 | −0.003502 | −0.001296 | −0.008039 | 0.000483 |

### Planar drone · 100 ms

Cumulative change RMSE. Lower is better. The reference is **Measured history**.

| Method | Mean | Gain | Wins | Ties | 120 | 121 | 122 | 123 | 124 | 125 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured history | 0.109361 | — | — | — | — | — | — | — | — | — |
| Predict changes | 0.109102 | 0.000259 | 11/24 | 0 | 0.005289 | 0.000702 | −0.008596 | 0.000678 | 0.001231 | 0.002253 |
| Predict positions | 0.107952 | 0.001409 | 13/24 | 0 | 0.005666 | 0.000410 | −0.003562 | 0.002492 | 0.001743 | 0.001705 |

## Can a model generate useful experience?

One-step imagined examples helped the delayed arm more than the ordinary arm. Prediction errors accumulated along longer branches.

A second predictor supplied labels for alternative commands using only the recorded prefix. Compare replay with twice the practice, fresh physical episodes and identical commands run through the simulator. The teacher used another 4,096 updates. See the [design](branches.md) and [raw trials](./data/branches.json).

### Ordinary arm · first five seconds

Early reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.075951 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.102721 | 0.026770 | 16/24 | 0 | 0.048433 | 0.017738 | −0.011779 | 0.070071 | −0.008476 | 0.044630 |
| Learned · 1 step | 0.082368 | 0.006416 | 13/24 | 0 | 0.015411 | 0.080650 | −0.101266 | 0.059574 | −0.026505 | 0.010634 |
| Simulator · 1 step | 0.057912 | −0.018039 | 10/24 | 0 | −0.036139 | 0.046567 | −0.089354 | 0.034816 | −0.062931 | −0.001193 |
| Learned · 4 steps | 0.066481 | −0.009470 | 14/24 | 0 | 0.025472 | 0.019325 | −0.105658 | 0.044626 | −0.043238 | 0.002652 |
| Simulator · 4 steps | 0.085273 | 0.009321 | 11/24 | 0 | 0.018690 | 0.050917 | −0.094973 | 0.104847 | 0.005656 | −0.029207 |
| New bodies | 0.085851 | 0.009900 | 12/24 | 0 | 0.090425 | 0.002789 | −0.115178 | 0.094298 | −0.038244 | 0.025309 |

### Delayed arm · first five seconds

Early reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.162987 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.160160 | 0.002827 | 12/24 | 0 | 0.120687 | −0.108459 | −0.056383 | 0.078921 | −0.025890 | 0.008086 |
| Learned · 1 step | −0.130195 | 0.032792 | 19/24 | 0 | 0.041143 | −0.155113 | 0.059994 | 0.048658 | 0.019275 | 0.182798 |
| Simulator · 1 step | −0.115403 | 0.047585 | 14/24 | 0 | 0.165995 | 0.068606 | −0.057725 | 0.035607 | −0.059741 | 0.132765 |
| Learned · 4 steps | −0.144661 | 0.018326 | 16/24 | 0 | −0.017458 | −0.165986 | −0.013911 | 0.102016 | 0.016330 | 0.188964 |
| Simulator · 4 steps | −0.184829 | −0.021842 | 12/24 | 0 | 0.041138 | −0.166592 | 0.037515 | 0.036954 | −0.032123 | −0.047945 |
| New bodies | −0.129763 | 0.033224 | 17/24 | 0 | 0.136635 | −0.042375 | −0.029313 | 0.073175 | 0.020642 | 0.040579 |

### Planar drone · first five seconds

Early reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.820319 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.818179 | 0.002140 | 14/24 | 0 | 0.020783 | −0.030380 | 0.009311 | 0.046203 | −0.005740 | −0.027337 |
| Learned · 1 step | −0.812417 | 0.007902 | 16/24 | 0 | 0.004661 | −0.000125 | 0.019936 | 0.021064 | 0.023174 | −0.021298 |
| Simulator · 1 step | −0.809385 | 0.010934 | 16/24 | 0 | 0.025078 | 0.008466 | 0.014206 | 0.031211 | 0.015562 | −0.028916 |
| Learned · 4 steps | −0.826587 | −0.006268 | 15/24 | 0 | 0.003601 | −0.025853 | −0.010530 | 0.015798 | −0.000140 | −0.020484 |
| Simulator · 4 steps | −0.819168 | 0.001151 | 15/24 | 0 | 0.002860 | 0.000546 | −0.018753 | 0.024346 | 0.010555 | −0.012644 |
| New bodies | −0.826580 | −0.006261 | 11/24 | 0 | 0.018736 | −0.008734 | −0.028553 | 0.006285 | 0.015276 | −0.040577 |

### Ordinary arm · full visit

Reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.061492 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.129448 | 0.067956 | 18/24 | 0 | 0.170317 | −0.004765 | 0.090969 | 0.033140 | −0.032618 | 0.150694 |
| Learned · 1 step | 0.093630 | 0.032138 | 14/24 | 0 | 0.111628 | 0.091291 | −0.075852 | −0.024916 | −0.004355 | 0.095031 |
| Simulator · 1 step | 0.101200 | 0.039707 | 14/24 | 0 | 0.005143 | 0.009212 | 0.067899 | 0.016075 | −0.051167 | 0.191083 |
| Learned · 4 steps | 0.062879 | 0.001387 | 12/24 | 0 | −0.013486 | 0.036581 | −0.031900 | 0.035874 | −0.044419 | 0.025672 |
| Simulator · 4 steps | 0.121485 | 0.059993 | 16/24 | 0 | 0.029696 | 0.004375 | −0.012906 | 0.092243 | 0.176207 | 0.070345 |
| New bodies | 0.114869 | 0.053377 | 19/24 | 0 | 0.098431 | −0.031542 | 0.039787 | 0.070230 | 0.113407 | 0.029948 |

### Delayed arm · full visit

Reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.066016 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.099756 | −0.033741 | 11/24 | 0 | −0.047653 | −0.026052 | −0.028085 | 0.051489 | −0.177032 | 0.024888 |
| Learned · 1 step | −0.067040 | −0.001025 | 14/24 | 0 | −0.011907 | −0.061266 | −0.057472 | 0.053814 | 0.003911 | 0.066773 |
| Simulator · 1 step | −0.058164 | 0.007851 | 13/24 | 0 | −0.089351 | 0.028691 | 0.036039 | 0.053256 | 0.002115 | 0.016358 |
| Learned · 4 steps | −0.094724 | −0.028708 | 15/24 | 0 | −0.045362 | −0.046872 | −0.005456 | 0.074639 | −0.208464 | 0.059266 |
| Simulator · 4 steps | −0.088572 | −0.022557 | 10/24 | 0 | 0.014783 | −0.084405 | −0.028579 | 0.070381 | −0.100559 | −0.006962 |
| New bodies | −0.055982 | 0.010033 | 12/24 | 0 | 0.026951 | −0.033790 | −0.015385 | 0.058632 | −0.053477 | 0.077269 |

### Planar drone · full visit

Reward. Higher is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.860380 | — | — | — | — | — | — | — | — | — |
| Extra replay | −0.858726 | 0.001654 | 12/24 | 0 | 0.021869 | 0.001050 | −0.001801 | 0.010348 | −0.012409 | −0.009136 |
| Learned · 1 step | −0.858956 | 0.001424 | 13/24 | 0 | −0.005894 | 0.002056 | 0.013235 | 0.000977 | −0.004017 | 0.002186 |
| Simulator · 1 step | −0.858731 | 0.001649 | 13/24 | 0 | 0.019481 | −0.001338 | 0.001533 | 0.000635 | 0.009972 | −0.020391 |
| Learned · 4 steps | −0.863121 | −0.002741 | 13/24 | 0 | 0.002137 | −0.013135 | −0.017626 | 0.013454 | −0.003936 | 0.002660 |
| Simulator · 4 steps | −0.858057 | 0.002323 | 15/24 | 0 | 0.000247 | 0.004418 | −0.004304 | 0.020169 | 0.000911 | −0.007503 |
| New bodies | −0.866401 | −0.006021 | 11/24 | 0 | 0.007071 | −0.011926 | −0.022373 | −0.006336 | 0.004035 | −0.006597 |

### Ordinary arm · action effect

Action-effect RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.058685 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.059340 | −0.000655 | 4/24 | 0 | −0.001232 | −0.000267 | −0.000397 | −0.000366 | −0.000347 | −0.001324 |
| Learned · 1 step | 0.058437 | 0.000248 | 14/24 | 0 | 0.000428 | 0.000065 | −0.000278 | 0.000763 | 0.000802 | −0.000292 |
| Simulator · 1 step | 0.058247 | 0.000438 | 17/24 | 0 | 0.000741 | −0.000334 | 0.000097 | 0.001000 | 0.000938 | 0.000184 |
| Learned · 4 steps | 0.058502 | 0.000183 | 15/24 | 0 | 0.000741 | −0.000153 | −0.000257 | 0.000658 | 0.000246 | −0.000135 |
| Simulator · 4 steps | 0.058322 | 0.000363 | 14/24 | 0 | 0.000971 | −0.000351 | −0.000286 | 0.000517 | 0.001161 | 0.000170 |
| New bodies | 0.057947 | 0.000738 | 20/24 | 0 | 0.000142 | 0.000197 | 0.000772 | 0.001324 | 0.000821 | 0.001169 |

### Delayed arm · action effect

Action-effect RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.042132 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.043394 | −0.001261 | 8/24 | 0 | −0.003558 | −0.002305 | 0.000364 | −0.002047 | 0.000218 | −0.000241 |
| Learned · 1 step | 0.040695 | 0.001437 | 22/24 | 0 | 0.001205 | 0.000382 | 0.002130 | 0.001937 | 0.001800 | 0.001168 |
| Simulator · 1 step | 0.041176 | 0.000957 | 19/24 | 0 | 0.000796 | 0.000009 | 0.000270 | 0.001924 | 0.001668 | 0.001073 |
| Learned · 4 steps | 0.040722 | 0.001410 | 23/24 | 0 | 0.000823 | 0.000707 | 0.002193 | 0.002097 | 0.001592 | 0.001050 |
| Simulator · 4 steps | 0.041258 | 0.000875 | 21/24 | 0 | 0.000596 | −0.000164 | 0.000736 | 0.001014 | 0.002119 | 0.000949 |
| New bodies | 0.041848 | 0.000284 | 15/24 | 0 | 0.000135 | −0.000751 | 0.000549 | −0.000082 | 0.000669 | 0.001185 |

### Planar drone · action effect

Action-effect RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.041527 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.043751 | −0.002224 | 1/24 | 0 | −0.003044 | −0.003418 | −0.001098 | −0.001634 | −0.000700 | −0.003448 |
| Learned · 1 step | 0.039284 | 0.002243 | 22/24 | 0 | 0.000839 | 0.000814 | 0.003456 | 0.004892 | 0.001226 | 0.002230 |
| Simulator · 1 step | 0.039958 | 0.001569 | 21/24 | 0 | 0.000305 | 0.000749 | 0.000004 | 0.004008 | 0.002559 | 0.001786 |
| Learned · 4 steps | 0.038898 | 0.002629 | 24/24 | 0 | 0.001407 | 0.001428 | 0.003515 | 0.005416 | 0.001862 | 0.002144 |
| Simulator · 4 steps | 0.040299 | 0.001228 | 21/24 | 0 | 0.000746 | 0.000072 | 0.000791 | 0.001268 | 0.003184 | 0.001305 |
| New bodies | 0.041244 | 0.000283 | 16/24 | 0 | 0.000005 | −0.000680 | −0.000171 | −0.000269 | 0.001386 | 0.001430 |

### Ordinary arm · motion

Prediction RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.099571 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.097972 | 0.001599 | 21/24 | 0 | 0.001939 | −0.000100 | 0.002235 | 0.002377 | 0.001474 | 0.001667 |
| Learned · 1 step | 0.099452 | 0.000120 | 12/24 | 0 | 0.001207 | −0.000485 | −0.000456 | 0.000270 | 0.000388 | −0.000206 |
| Simulator · 1 step | 0.099391 | 0.000181 | 17/24 | 0 | −0.000337 | 0.000111 | 0.000373 | 0.001054 | −0.000120 | 0.000003 |
| Learned · 4 steps | 0.100068 | −0.000497 | 6/24 | 0 | 0.000586 | −0.000255 | −0.000934 | −0.000669 | −0.000432 | −0.001276 |
| Simulator · 4 steps | 0.099564 | 0.000007 | 10/24 | 0 | −0.000862 | 0.000102 | −0.000163 | 0.001169 | −0.000087 | −0.000115 |
| New bodies | 0.099178 | 0.000393 | 16/24 | 0 | 0.001663 | 0.000127 | 0.000534 | −0.000152 | −0.000617 | 0.000805 |

### Delayed arm · motion

Prediction RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.102530 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.100860 | 0.001671 | 21/24 | 0 | 0.001652 | −0.000122 | 0.001741 | 0.002822 | 0.001625 | 0.002306 |
| Learned · 1 step | 0.102629 | −0.000098 | 10/24 | 0 | 0.000156 | 0.000057 | −0.000605 | 0.000617 | −0.000315 | −0.000499 |
| Simulator · 1 step | 0.102319 | 0.000211 | 12/24 | 0 | −0.000842 | 0.000190 | 0.000152 | 0.001808 | −0.000042 | 0.000000 |
| Learned · 4 steps | 0.103164 | −0.000634 | 7/24 | 0 | −0.000620 | 0.000335 | −0.000829 | −0.000174 | −0.000890 | −0.001625 |
| Simulator · 4 steps | 0.102448 | 0.000083 | 11/24 | 0 | −0.001032 | 0.000326 | −0.000271 | 0.001684 | −0.000192 | −0.000019 |
| New bodies | 0.102229 | 0.000301 | 15/24 | 0 | 0.001538 | 0.000239 | 0.000005 | 0.000178 | −0.000524 | 0.000373 |

### Planar drone · motion

Prediction RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.116166 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.113907 | 0.002259 | 23/24 | 0 | 0.002877 | 0.000118 | 0.002580 | 0.003879 | 0.001650 | 0.002449 |
| Learned · 1 step | 0.115951 | 0.000215 | 14/24 | 0 | 0.000897 | 0.000109 | −0.000923 | 0.001498 | 0.000352 | −0.000644 |
| Simulator · 1 step | 0.115482 | 0.000683 | 19/24 | 0 | −0.001453 | 0.000430 | 0.000994 | 0.002937 | 0.000861 | 0.000330 |
| Learned · 4 steps | 0.116956 | −0.000790 | 6/24 | 0 | −0.000683 | 0.000541 | −0.001637 | −0.000563 | −0.000301 | −0.002098 |
| Simulator · 4 steps | 0.115846 | 0.000320 | 14/24 | 0 | −0.000777 | 0.000074 | −0.000019 | 0.002108 | 0.000387 | 0.000147 |
| New bodies | 0.115915 | 0.000251 | 12/24 | 0 | 0.001932 | 0.000263 | −0.000417 | −0.000585 | −0.000487 | 0.000799 |

### Drone crashes

Crashes in 20 seconds. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 13.500000 | — | — | — | — | — | — | — | — | — |
| Extra replay | 13.541667 | −0.041667 | 7/24 | 9 | 0.250000 | 0.500000 | −0.500000 | 0.000000 | 0.000000 | −0.500000 |
| Learned · 1 step | 13.291667 | 0.208333 | 11/24 | 7 | 0.250000 | 0.500000 | 0.000000 | 0.250000 | −0.250000 | 0.500000 |
| Simulator · 1 step | 13.125000 | 0.375000 | 12/24 | 9 | 0.500000 | 0.750000 | 0.500000 | 0.000000 | 0.750000 | −0.250000 |
| Learned · 4 steps | 13.333333 | 0.166667 | 9/24 | 9 | 0.250000 | 0.500000 | −0.250000 | −0.500000 | 0.500000 | 0.500000 |
| Simulator · 4 steps | 13.250000 | 0.250000 | 10/24 | 6 | −0.250000 | 0.750000 | −0.250000 | 0.250000 | 0.750000 | 0.250000 |
| New bodies | 13.333333 | 0.166667 | 8/24 | 10 | 0.000000 | 0.250000 | −0.500000 | −0.250000 | 1.000000 | 0.500000 |

### Source prediction

Prediction RMSE. Lower is better. The reference is **Replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.032948 | — | — | — | — | — | — | — | — | — |
| Extra replay | 0.032348 | 0.000600 | 6/6 | 0 | 0.000358 | 0.000744 | 0.000664 | 0.000874 | 0.000372 | 0.000586 |
| Learned · 1 step | 0.033076 | −0.000128 | 1/6 | 0 | −0.000417 | −0.000095 | −0.000150 | 0.000232 | −0.000170 | −0.000167 |
| Simulator · 1 step | 0.033014 | −0.000066 | 3/6 | 0 | −0.000438 | −0.000357 | 0.000112 | 0.000599 | −0.000321 | 0.000009 |
| Learned · 4 steps | 0.033191 | −0.000243 | 0/6 | 0 | −0.000592 | −0.000135 | −0.000179 | −0.000017 | −0.000232 | −0.000303 |
| Simulator · 4 steps | 0.032977 | −0.000029 | 3/6 | 0 | −0.000140 | −0.000037 | 0.000218 | 0.000676 | −0.001112 | 0.000220 |
| New bodies | 0.032893 | 0.000055 | 3/6 | 0 | 0.000215 | −0.000205 | 0.000406 | −0.000021 | −0.000240 | 0.000176 |

### Ordinary arm · 1 vs extra replay

Early reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.075951 | −0.026770 | 8/24 | 0 | −0.048433 | −0.017738 | 0.011779 | −0.070071 | 0.008476 | −0.044630 |
| Extra replay | 0.102721 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | 0.082368 | −0.020353 | 7/24 | 0 | −0.033022 | 0.062911 | −0.089487 | −0.010497 | −0.018029 | −0.033997 |
| Simulator · 1 step | 0.057912 | −0.044809 | 4/24 | 0 | −0.084572 | 0.028828 | −0.077575 | −0.035255 | −0.054455 | −0.045823 |
| Learned · 4 steps | 0.066481 | −0.036240 | 10/24 | 0 | −0.022961 | 0.001587 | −0.093879 | −0.025445 | −0.034762 | −0.041978 |
| Simulator · 4 steps | 0.085273 | −0.017448 | 11/24 | 0 | −0.029743 | 0.033178 | −0.083194 | 0.034776 | 0.014132 | −0.073838 |
| New bodies | 0.085851 | −0.016870 | 9/24 | 0 | 0.041992 | −0.014949 | −0.103399 | 0.024227 | −0.029768 | −0.019321 |

### Delayed arm · 1 vs extra replay

Early reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.162987 | −0.002827 | 12/24 | 0 | −0.120687 | 0.108459 | 0.056383 | −0.078921 | 0.025890 | −0.008086 |
| Extra replay | −0.160160 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | −0.130195 | 0.029965 | 14/24 | 0 | −0.079544 | −0.046654 | 0.116376 | −0.030264 | 0.045165 | 0.174712 |
| Simulator · 1 step | −0.115403 | 0.044757 | 13/24 | 0 | 0.045308 | 0.177065 | −0.001342 | −0.043315 | −0.033851 | 0.124679 |
| Learned · 4 steps | −0.144661 | 0.015499 | 15/24 | 0 | −0.138145 | −0.057527 | 0.042471 | 0.023095 | 0.042220 | 0.180877 |
| Simulator · 4 steps | −0.184829 | −0.024669 | 12/24 | 0 | −0.079549 | −0.058133 | 0.093898 | −0.041968 | −0.006233 | −0.056031 |
| New bodies | −0.129763 | 0.030397 | 14/24 | 0 | 0.015948 | 0.066084 | 0.027069 | −0.005747 | 0.046532 | 0.032493 |

### Ordinary arm · 1 vs simulator · 1 step

Early reward. Higher is better. The reference is **Simulator · 1 step**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.075951 | 0.018039 | 14/24 | 0 | 0.036139 | −0.046567 | 0.089354 | −0.034816 | 0.062931 | 0.001193 |
| Extra replay | 0.102721 | 0.044809 | 20/24 | 0 | 0.084572 | −0.028828 | 0.077575 | 0.035255 | 0.054455 | 0.045823 |
| Learned · 1 step | 0.082368 | 0.024455 | 19/24 | 0 | 0.051550 | 0.034083 | −0.011913 | 0.024758 | 0.036427 | 0.011826 |
| Simulator · 1 step | 0.057912 | — | — | — | — | — | — | — | — | — |
| Learned · 4 steps | 0.066481 | 0.008569 | 13/24 | 0 | 0.061611 | −0.027242 | −0.016304 | 0.009810 | 0.019694 | 0.003845 |
| Simulator · 4 steps | 0.085273 | 0.027360 | 12/24 | 0 | 0.054829 | 0.004350 | −0.005619 | 0.070030 | 0.068587 | −0.028015 |
| New bodies | 0.085851 | 0.027939 | 18/24 | 0 | 0.126565 | −0.043778 | −0.025824 | 0.059482 | 0.024687 | 0.026501 |

### Delayed arm · 1 vs simulator · 1 step

Early reward. Higher is better. The reference is **Simulator · 1 step**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.162987 | −0.047585 | 10/24 | 0 | −0.165995 | −0.068606 | 0.057725 | −0.035607 | 0.059741 | −0.132765 |
| Extra replay | −0.160160 | −0.044757 | 11/24 | 0 | −0.045308 | −0.177065 | 0.001342 | 0.043315 | 0.033851 | −0.124679 |
| Learned · 1 step | −0.130195 | −0.014792 | 14/24 | 0 | −0.124852 | −0.223719 | 0.117718 | 0.013051 | 0.079015 | 0.050033 |
| Simulator · 1 step | −0.115403 | — | — | — | — | — | — | — | — | — |
| Learned · 4 steps | −0.144661 | −0.029259 | 14/24 | 0 | −0.183453 | −0.234592 | 0.043814 | 0.066409 | 0.076071 | 0.056199 |
| Simulator · 4 steps | −0.184829 | −0.069427 | 10/24 | 0 | −0.124857 | −0.235198 | 0.095240 | 0.001347 | 0.027617 | −0.180710 |
| New bodies | −0.129763 | −0.014361 | 12/24 | 0 | −0.029360 | −0.110981 | 0.028411 | 0.037568 | 0.080382 | −0.092185 |

### Ordinary arm · 4 vs extra replay

Early reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.075951 | −0.026770 | 8/24 | 0 | −0.048433 | −0.017738 | 0.011779 | −0.070071 | 0.008476 | −0.044630 |
| Extra replay | 0.102721 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | 0.082368 | −0.020353 | 7/24 | 0 | −0.033022 | 0.062911 | −0.089487 | −0.010497 | −0.018029 | −0.033997 |
| Simulator · 1 step | 0.057912 | −0.044809 | 4/24 | 0 | −0.084572 | 0.028828 | −0.077575 | −0.035255 | −0.054455 | −0.045823 |
| Learned · 4 steps | 0.066481 | −0.036240 | 10/24 | 0 | −0.022961 | 0.001587 | −0.093879 | −0.025445 | −0.034762 | −0.041978 |
| Simulator · 4 steps | 0.085273 | −0.017448 | 11/24 | 0 | −0.029743 | 0.033178 | −0.083194 | 0.034776 | 0.014132 | −0.073838 |
| New bodies | 0.085851 | −0.016870 | 9/24 | 0 | 0.041992 | −0.014949 | −0.103399 | 0.024227 | −0.029768 | −0.019321 |

### Delayed arm · 4 vs extra replay

Early reward. Higher is better. The reference is **Extra replay**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.162987 | −0.002827 | 12/24 | 0 | −0.120687 | 0.108459 | 0.056383 | −0.078921 | 0.025890 | −0.008086 |
| Extra replay | −0.160160 | — | — | — | — | — | — | — | — | — |
| Learned · 1 step | −0.130195 | 0.029965 | 14/24 | 0 | −0.079544 | −0.046654 | 0.116376 | −0.030264 | 0.045165 | 0.174712 |
| Simulator · 1 step | −0.115403 | 0.044757 | 13/24 | 0 | 0.045308 | 0.177065 | −0.001342 | −0.043315 | −0.033851 | 0.124679 |
| Learned · 4 steps | −0.144661 | 0.015499 | 15/24 | 0 | −0.138145 | −0.057527 | 0.042471 | 0.023095 | 0.042220 | 0.180877 |
| Simulator · 4 steps | −0.184829 | −0.024669 | 12/24 | 0 | −0.079549 | −0.058133 | 0.093898 | −0.041968 | −0.006233 | −0.056031 |
| New bodies | −0.129763 | 0.030397 | 14/24 | 0 | 0.015948 | 0.066084 | 0.027069 | −0.005747 | 0.046532 | 0.032493 |

### Ordinary arm · 4 vs simulator · 4 steps

Early reward. Higher is better. The reference is **Simulator · 4 steps**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 0.075951 | −0.009321 | 13/24 | 0 | −0.018690 | −0.050917 | 0.094973 | −0.104847 | −0.005656 | 0.029207 |
| Extra replay | 0.102721 | 0.017448 | 13/24 | 0 | 0.029743 | −0.033178 | 0.083194 | −0.034776 | −0.014132 | 0.073838 |
| Learned · 1 step | 0.082368 | −0.002905 | 11/24 | 0 | −0.003278 | 0.029733 | −0.006294 | −0.045273 | −0.032160 | 0.039841 |
| Simulator · 1 step | 0.057912 | −0.027360 | 12/24 | 0 | −0.054829 | −0.004350 | 0.005619 | −0.070030 | −0.068587 | 0.028015 |
| Learned · 4 steps | 0.066481 | −0.018791 | 10/24 | 0 | 0.006782 | −0.031592 | −0.010685 | −0.060220 | −0.048893 | 0.031860 |
| Simulator · 4 steps | 0.085273 | — | — | — | — | — | — | — | — | — |
| New bodies | 0.085851 | 0.000578 | 13/24 | 0 | 0.071736 | −0.048128 | −0.020205 | −0.010549 | −0.043900 | 0.054516 |

### Delayed arm · 4 vs simulator · 4 steps

Early reward. Higher is better. The reference is **Simulator · 4 steps**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | −0.162987 | 0.021842 | 12/24 | 0 | −0.041138 | 0.166592 | −0.037515 | −0.036954 | 0.032123 | 0.047945 |
| Extra replay | −0.160160 | 0.024669 | 12/24 | 0 | 0.079549 | 0.058133 | −0.093898 | 0.041968 | 0.006233 | 0.056031 |
| Learned · 1 step | −0.130195 | 0.054634 | 14/24 | 0 | 0.000005 | 0.011479 | 0.022478 | 0.011704 | 0.051398 | 0.230743 |
| Simulator · 1 step | −0.115403 | 0.069427 | 14/24 | 0 | 0.124857 | 0.235198 | −0.095240 | −0.001347 | −0.027617 | 0.180710 |
| Learned · 4 steps | −0.144661 | 0.040168 | 16/24 | 0 | −0.058595 | 0.000606 | −0.051426 | 0.065062 | 0.048453 | 0.236908 |
| Simulator · 4 steps | −0.184829 | — | — | — | — | — | — | — | — | — |
| New bodies | −0.129763 | 0.055066 | 14/24 | 0 | 0.095497 | 0.124217 | −0.066828 | 0.036221 | 0.052765 | 0.088524 |

### Generator drift · 100 ms

Cumulative change RMSE. Lower is better. The reference is **No movement**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No movement | 0.081419 | — | — | — | — | — | — | — | — | — |
| Learned simulator | 0.031074 | 0.050345 | 6/6 | 0 | 0.053030 | 0.048074 | 0.050148 | 0.051175 | 0.051683 | 0.047960 |

### Generator drift · 200 ms

Cumulative change RMSE. Lower is better. The reference is **No movement**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No movement | 0.158591 | — | — | — | — | — | — | — | — | — |
| Learned simulator | 0.083901 | 0.074691 | 6/6 | 0 | 0.078591 | 0.072617 | 0.071031 | 0.076836 | 0.075266 | 0.073802 |

### Generator drift · 400 ms

Cumulative change RMSE. Lower is better. The reference is **No movement**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No movement | 0.288620 | — | — | — | — | — | — | — | — | — |
| Learned simulator | 0.200841 | 0.087779 | 6/6 | 0 | 0.094086 | 0.086051 | 0.084085 | 0.086690 | 0.082202 | 0.093560 |

### Generator drift · 800 ms

Cumulative change RMSE. Lower is better. The reference is **No movement**.

| Method | Mean | Gain | Wins | Ties | 100 | 101 | 102 | 103 | 104 | 105 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No movement | 0.470056 | — | — | — | — | — | — | — | — | — |
| Learned simulator | 0.401597 | 0.068459 | 6/6 | 0 | 0.069204 | 0.086791 | 0.068743 | 0.040262 | 0.066581 | 0.079173 |

## Which readings predict reward?

Using reward history for signal weights failed on the tracker. Reversing the reward order left every selected action unchanged in a detailed check of one model.

We changed only the evidence used to weight readings. The reversal and motion-size checks alter that evidence on frozen networks. Each simulated comparison averages four physical families within a trial. See the [design](wire-probe.md) and [raw trials](./data/wire-probe.json).

### Smaller extra readings

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.012110 | — | — | — | — | — | — | — | — | — |
| Reward history | 0.015060 | 0.002950 | 12/24 | 0 | 0.047732 | 0.187355 | −0.110710 | −0.030744 | −0.028143 | −0.047790 |
| Reversed rewards | 0.015060 | 0.002950 | 12/24 | 0 | 0.047732 | 0.187355 | −0.110710 | −0.030744 | −0.028143 | −0.047790 |
| Motion size | 0.003810 | −0.008299 | 10/24 | 1 | 0.052819 | −0.028142 | −0.026885 | 0.020594 | −0.048479 | −0.019702 |

### Smaller extra readings · reward order

Reward after goal change. Higher is better. The reference is **Reversed rewards**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.012110 | −0.002950 | 12/24 | 0 | −0.047732 | −0.187355 | 0.110710 | 0.030744 | 0.028143 | 0.047790 |
| Reward history | 0.015060 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Reversed rewards | 0.015060 | — | — | — | — | — | — | — | — | — |
| Motion size | 0.003810 | −0.011249 | 12/24 | 0 | 0.005087 | −0.215497 | 0.083824 | 0.051338 | −0.020336 | 0.028088 |

### Smaller extra readings · motion size

Reward after goal change. Higher is better. The reference is **Motion size**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 0.012110 | 0.008299 | 13/24 | 1 | −0.052819 | 0.028142 | 0.026885 | −0.020594 | 0.048479 | 0.019702 |
| Reward history | 0.015060 | 0.011249 | 12/24 | 0 | −0.005087 | 0.215497 | −0.083824 | −0.051338 | 0.020336 | −0.028088 |
| Reversed rewards | 0.015060 | 0.011249 | 12/24 | 0 | −0.005087 | 0.215497 | −0.083824 | −0.051338 | 0.020336 | −0.028088 |
| Motion size | 0.003810 | — | — | — | — | — | — | — | — | — |

### Original units

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.038365 | — | — | — | — | — | — | — | — | — |
| Reward history | −0.222505 | −0.184140 | 2/24 | 0 | −0.206834 | −0.425663 | −0.095279 | −0.029078 | −0.254612 | −0.093374 |
| Reversed rewards | −0.222505 | −0.184140 | 2/24 | 0 | −0.206834 | −0.425663 | −0.095279 | −0.029078 | −0.254612 | −0.093374 |
| Motion size | −0.276153 | −0.237788 | 2/24 | 0 | −0.307869 | −0.489506 | −0.129377 | −0.099347 | −0.321045 | −0.079584 |

### Original units · reward order

Reward after goal change. Higher is better. The reference is **Reversed rewards**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.038365 | 0.184140 | 22/24 | 0 | 0.206834 | 0.425663 | 0.095279 | 0.029078 | 0.254612 | 0.093374 |
| Reward history | −0.222505 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Reversed rewards | −0.222505 | — | — | — | — | — | — | — | — | — |
| Motion size | −0.276153 | −0.053648 | 7/24 | 0 | −0.101035 | −0.063843 | −0.034098 | −0.070270 | −0.066433 | 0.013791 |

### Original units · motion size

Reward after goal change. Higher is better. The reference is **Motion size**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.038365 | 0.237788 | 22/24 | 0 | 0.307869 | 0.489506 | 0.129377 | 0.099347 | 0.321045 | 0.079584 |
| Reward history | −0.222505 | 0.053648 | 17/24 | 0 | 0.101035 | 0.063843 | 0.034098 | 0.070270 | 0.066433 | −0.013791 |
| Reversed rewards | −0.222505 | 0.053648 | 17/24 | 0 | 0.101035 | 0.063843 | 0.034098 | 0.070270 | 0.066433 | −0.013791 |
| Motion size | −0.276153 | — | — | — | — | — | — | — | — | — |

### Random units

Reward after goal change. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.250252 | — | — | — | — | — | — | — | — | — |
| Reward history | −0.344707 | −0.094456 | 7/24 | 0 | −0.150113 | −0.302322 | −0.050395 | −0.062758 | −0.005690 | 0.004544 |
| Reversed rewards | −0.344707 | −0.094456 | 7/24 | 0 | −0.150113 | −0.302322 | −0.050395 | −0.062758 | −0.005690 | 0.004544 |
| Motion size | −0.371352 | −0.121101 | 7/24 | 0 | −0.102032 | −0.410904 | −0.062588 | −0.108146 | −0.063659 | 0.020725 |

### Random units · reward order

Reward after goal change. Higher is better. The reference is **Reversed rewards**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.250252 | 0.094456 | 17/24 | 0 | 0.150113 | 0.302322 | 0.050395 | 0.062758 | 0.005690 | −0.004544 |
| Reward history | −0.344707 | 0.000000 | 0/24 | 24 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Reversed rewards | −0.344707 | — | — | — | — | — | — | — | — | — |
| Motion size | −0.371352 | −0.026645 | 10/24 | 0 | 0.048081 | −0.108582 | −0.012193 | −0.045388 | −0.057969 | 0.016180 |

### Random units · motion size

Reward after goal change. Higher is better. The reference is **Motion size**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.250252 | 0.121101 | 17/24 | 0 | 0.102032 | 0.410904 | 0.062588 | 0.108146 | 0.063659 | −0.020725 |
| Reward history | −0.344707 | 0.026645 | 14/24 | 0 | −0.048081 | 0.108582 | 0.012193 | 0.045388 | 0.057969 | −0.016180 |
| Reversed rewards | −0.344707 | 0.026645 | 14/24 | 0 | −0.048081 | 0.108582 | 0.012193 | 0.045388 | 0.057969 | −0.016180 |
| Motion size | −0.371352 | — | — | — | — | — | — | — | — | — |

### Robot arm

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.307704 | — | — | — | — | — | — | — | — | — |
| Reward history | −0.424030 | −0.116327 | 5/24 | 0 | 0.107393 | −0.127620 | −0.131020 | −0.213306 | −0.120571 | −0.212837 |
| Reversed rewards | −0.424030 | −0.116327 | 5/24 | 0 | 0.107393 | −0.127620 | −0.131020 | −0.213306 | −0.120571 | −0.212837 |
| Motion size | −0.429213 | −0.121509 | 3/24 | 0 | 0.052375 | −0.163634 | −0.222460 | −0.086830 | −0.134659 | −0.173849 |
| No motor input | −0.774163 | −0.466459 | 2/24 | 0 | −0.144521 | −0.649737 | −0.440365 | −0.543097 | −0.597348 | −0.423686 |

### Tracker

Whole-visit reward. Higher is better. The reference is **Motion**.

| Method | Mean | Gain | Wins | Ties | 90 | 91 | 92 | 93 | 94 | 95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | −0.234108 | — | — | — | — | — | — | — | — | — |
| Reward history | −0.596841 | −0.362733 | 0/24 | 0 | −0.425270 | −0.427016 | −0.341941 | −0.420388 | −0.281919 | −0.279864 |
| Reversed rewards | −0.596841 | −0.362733 | 0/24 | 0 | −0.425270 | −0.427016 | −0.341941 | −0.420388 | −0.281919 | −0.279864 |
| Motion size | −0.625266 | −0.391158 | 0/24 | 0 | −0.539952 | −0.446974 | −0.349783 | −0.368124 | −0.425384 | −0.216728 |
| No motor input | −0.452662 | −0.218554 | 4/24 | 0 | −0.339920 | −0.353599 | −0.187535 | −0.245461 | −0.061001 | −0.123810 |

## Can the starting weights make learning faster?

Training for a bigger benefit from one update left higher prediction error afterward. Carrying experience still hurt on new arms.

Each model saw the same episodes. We updated every starting weight using later predictions after one temporary gradient step. The two rates apply to that step. All deployed models used the same slow learning rule. See the [design](meta-fit.md) and [raw trials](./data/meta-fit.json).

### Returning bodies

Early reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.286946 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.325509 | −0.038563 | 10/24 | 0 | 0.023182 | 0.202450 | −0.039971 | −0.120255 | −0.266040 | −0.030742 |
| Inner rate 0.001 | −0.239593 | 0.047353 | 15/24 | 0 | 0.076606 | 0.206308 | −0.019583 | −0.211074 | 0.073003 | 0.158859 |
| Inner rate 0.01 | −0.286249 | 0.000697 | 13/24 | 0 | 0.043997 | 0.261485 | −0.089805 | −0.226937 | −0.021555 | 0.036998 |

### Learning on new arms

Carried minus fresh reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.246653 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.259014 | −0.012361 | 13/24 | 0 | 0.061777 | 0.006114 | −0.063896 | −0.037228 | −0.103187 | 0.062251 |
| Inner rate 0.001 | −0.237216 | 0.009437 | 10/24 | 0 | 0.027238 | −0.032803 | −0.048227 | −0.029840 | 0.108426 | 0.031829 |
| Inner rate 0.01 | −0.247199 | −0.000546 | 12/24 | 0 | 0.037506 | 0.011580 | 0.039474 | −0.079903 | −0.078275 | 0.066343 |

### Remembering a paused body

Return minus paused reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.079838 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.127200 | −0.047362 | 12/24 | 0 | −0.061995 | 0.078439 | 0.000855 | −0.045738 | −0.121472 | −0.134260 |
| Inner rate 0.001 | 0.006351 | 0.086188 | 16/24 | 0 | 0.030455 | 0.021945 | 0.026068 | 0.038892 | 0.177345 | 0.222425 |
| Inner rate 0.01 | −0.035458 | 0.044380 | 17/24 | 0 | −0.034177 | 0.107877 | 0.011790 | 0.033788 | 0.091743 | 0.055260 |

### New arms with experience

Early reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.489191 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.501175 | −0.011983 | 11/24 | 0 | 0.008696 | 0.000826 | −0.016757 | −0.033756 | −0.088713 | 0.057806 |
| Inner rate 0.001 | −0.477170 | 0.012022 | 11/24 | 0 | 0.001802 | −0.045591 | 0.001840 | −0.047727 | 0.119297 | 0.042509 |
| Inner rate 0.01 | −0.487814 | 0.001377 | 12/24 | 0 | 0.017089 | 0.021243 | 0.068735 | −0.064892 | −0.081040 | 0.047130 |

### New arms from birth

Early reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.242539 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.242160 | 0.000378 | 13/24 | 0 | −0.053082 | −0.005288 | 0.047139 | 0.003472 | 0.014474 | −0.004445 |
| Inner rate 0.001 | −0.239954 | 0.002585 | 11/24 | 0 | −0.025436 | −0.012788 | 0.050067 | −0.017887 | 0.010871 | 0.010680 |
| Inner rate 0.01 | −0.240615 | 0.001923 | 12/24 | 0 | −0.020417 | 0.009663 | 0.029261 | 0.015011 | −0.002765 | −0.019213 |

### Drone crashes

Crashes per life. Lower is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 14.666667 | — | — | — | — | — | — | — | — | — |
| Later steps only | 14.250000 | 0.416667 | 13/24 | 6 | 0.500000 | 1.250000 | 0.250000 | 0.750000 | 0.250000 | −0.500000 |
| Inner rate 0.001 | 14.541667 | 0.125000 | 8/24 | 9 | 0.250000 | 0.750000 | −0.250000 | 0.500000 | 0.500000 | −1.000000 |
| Inner rate 0.01 | 14.291667 | 0.375000 | 9/24 | 12 | 0.250000 | 1.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 |

### Change in source error

Change in prediction RMSE. Lower is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 0.017041 | — | — | — | — | — | — | — | — | — |
| Later steps only | 0.016326 | 0.000715 | 16/24 | 0 | 0.000862 | −0.000434 | 0.001883 | 0.002362 | −0.002362 | 0.001978 |
| Inner rate 0.001 | 0.016298 | 0.000743 | 12/24 | 0 | −0.000725 | 0.000771 | 0.001107 | 0.004393 | −0.002484 | 0.001399 |
| Inner rate 0.01 | 0.016916 | 0.000125 | 13/24 | 0 | 0.000129 | −0.000282 | 0.002202 | 0.001334 | −0.002056 | −0.000576 |

### Full return visits

Reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.221419 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.229892 | −0.008474 | 12/24 | 0 | −0.056839 | 0.061653 | 0.002206 | −0.043573 | −0.067462 | 0.053173 |
| Inner rate 0.001 | −0.254972 | −0.033553 | 10/24 | 0 | 0.003492 | 0.001906 | −0.029749 | −0.156180 | −0.022817 | 0.002028 |
| Inner rate 0.01 | −0.243089 | −0.021670 | 11/24 | 0 | 0.035120 | 0.018364 | −0.050864 | −0.132867 | −0.026404 | 0.026631 |

### Full new visits with experience

Reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.338408 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.338165 | 0.000242 | 11/24 | 0 | −0.013808 | 0.047274 | −0.035575 | −0.003559 | 0.051483 | −0.044360 |
| Inner rate 0.001 | −0.312117 | 0.026291 | 15/24 | 0 | −0.009101 | 0.056749 | 0.008907 | −0.010510 | 0.133548 | −0.021847 |
| Inner rate 0.01 | −0.336108 | 0.002299 | 15/24 | 0 | −0.055046 | 0.057010 | 0.031526 | 0.026971 | 0.019703 | −0.066370 |

### Full new visits from birth

Reward. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.076406 | — | — | — | — | — | — | — | — | — |
| Later steps only | −0.100699 | −0.024292 | 10/24 | 0 | −0.113104 | 0.042210 | −0.022011 | 0.024182 | −0.053011 | −0.024019 |
| Inner rate 0.001 | −0.092872 | −0.016465 | 11/24 | 0 | −0.108471 | 0.043303 | −0.011968 | 0.012231 | −0.029010 | −0.004874 |
| Inner rate 0.01 | −0.104838 | −0.028431 | 8/24 | 0 | −0.100245 | 0.003113 | −0.015720 | −0.013500 | −0.046774 | 0.002538 |

### New arm gain vs. later steps only

Carried minus fresh reward. Higher is better. The reference is **Later steps only**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.246653 | 0.012361 | 11/24 | 0 | −0.061777 | −0.006114 | 0.063896 | 0.037228 | 0.103187 | −0.062251 |
| Later steps only | −0.259014 | — | — | — | — | — | — | — | — | — |
| Inner rate 0.001 | −0.237216 | 0.021799 | 13/24 | 0 | −0.034539 | −0.038917 | 0.015669 | 0.007388 | 0.211613 | −0.030422 |
| Inner rate 0.01 | −0.247199 | 0.011816 | 13/24 | 0 | −0.024271 | 0.005466 | 0.103370 | −0.042675 | 0.024911 | 0.004092 |

### Return reward vs. later steps only

Early reward. Higher is better. The reference is **Later steps only**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | −0.286946 | 0.038563 | 14/24 | 0 | −0.023182 | −0.202450 | 0.039971 | 0.120255 | 0.266040 | 0.030742 |
| Later steps only | −0.325509 | — | — | — | — | — | — | — | — | — |
| Inner rate 0.001 | −0.239593 | 0.085916 | 15/24 | 0 | 0.053424 | 0.003858 | 0.020389 | −0.090818 | 0.339043 | 0.189601 |
| Inner rate 0.01 | −0.286249 | 0.039260 | 14/24 | 0 | 0.020814 | 0.059036 | −0.049833 | −0.106682 | 0.244485 | 0.067740 |

### After adapting · rate 0.001

Prediction loss. Lower is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 0.076149 | — | — | — | — | — | — | — | — | — |
| Later steps only | 0.078104 | −0.001955 | 0/6 | 0 | −0.001896 | −0.000383 | −0.001244 | −0.002055 | −0.002203 | −0.003950 |
| Inner rate 0.001 | 0.078091 | −0.001943 | 0/6 | 0 | −0.001891 | −0.000361 | −0.001208 | −0.002061 | −0.002200 | −0.003935 |
| Inner rate 0.01 | 0.077986 | −0.001837 | 0/6 | 0 | −0.001811 | −0.000237 | −0.000921 | −0.002029 | −0.002166 | −0.003859 |

### Benefit from adapting · rate 0.001

Reduction in loss. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 0.000087 | — | — | — | — | — | — | — | — | — |
| Later steps only | 0.000094 | 0.000008 | 6/6 | 0 | 0.000006 | 0.000006 | 0.000006 | 0.000013 | 0.000008 | 0.000006 |
| Inner rate 0.001 | 0.000095 | 0.000008 | 6/6 | 0 | 0.000007 | 0.000007 | 0.000006 | 0.000014 | 0.000009 | 0.000006 |
| Inner rate 0.01 | 0.000100 | 0.000013 | 6/6 | 0 | 0.000012 | 0.000013 | 0.000009 | 0.000020 | 0.000015 | 0.000011 |

### After adapting · rate 0.01

Prediction loss. Lower is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 0.075387 | — | — | — | — | — | — | — | — | — |
| Later steps only | 0.077275 | −0.001888 | 0/6 | 0 | −0.001843 | −0.000327 | −0.001192 | −0.001938 | −0.002132 | −0.003899 |
| Inner rate 0.001 | 0.077258 | −0.001871 | 0/6 | 0 | −0.001832 | −0.000299 | −0.001154 | −0.001938 | −0.002123 | −0.003879 |
| Inner rate 0.01 | 0.077108 | −0.001721 | 0/6 | 0 | −0.001707 | −0.000122 | −0.000844 | −0.001854 | −0.002038 | −0.003763 |

### Benefit from adapting · rate 0.01

Reduction in loss. Higher is better. The reference is **All steps**.

| Method | Mean | Gain | Wins | Ties | 110 | 111 | 112 | 113 | 114 | 115 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 0.000849 | — | — | — | — | — | — | — | — | — |
| Later steps only | 0.000923 | 0.000074 | 6/6 | 0 | 0.000060 | 0.000063 | 0.000057 | 0.000130 | 0.000080 | 0.000057 |
| Inner rate 0.001 | 0.000929 | 0.000080 | 6/6 | 0 | 0.000065 | 0.000069 | 0.000060 | 0.000137 | 0.000086 | 0.000062 |
| Inner rate 0.01 | 0.000978 | 0.000129 | 6/6 | 0 | 0.000116 | 0.000129 | 0.000085 | 0.000195 | 0.000143 | 0.000107 |

## Does learning the effect of an action help?

Emphasizing the difference between opposite actions had mixed results. The delayed arm cannot respond to a new command immediately.

From each simulated state we tried a command and its opposite on separate copies. Both models saw both outcomes. One put extra weight on predicting the difference. Only the original command advanced the training episode. See the [design](action-effect.md) and [raw trials](./data/action-effect.json).

### Ordinary arm · first five seconds

Early reward. Higher is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | −0.005556 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.005691 | 0.011247 | 16/24 | 0 | −0.029440 | −0.004492 | −0.006106 | −0.035827 | 0.087883 | 0.055465 |

### Delayed arm · first five seconds

Early reward. Higher is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | −0.116311 | — | — | — | — | — | — | — | — | — |
| Effect loss | −0.157710 | −0.041400 | 10/24 | 0 | 0.025165 | 0.146839 | −0.209261 | 0.008944 | −0.005431 | −0.214653 |

### Planar drone · first five seconds

Early reward. Higher is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | −0.854079 | — | — | — | — | — | — | — | — | — |
| Effect loss | −0.862948 | −0.008869 | 10/24 | 0 | −0.026732 | 0.008433 | −0.027111 | 0.000784 | 0.006423 | −0.015009 |

### Ordinary arm · full visit

Reward. Higher is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.031092 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.088502 | 0.057410 | 16/24 | 0 | 0.038025 | 0.070097 | 0.324126 | −0.136539 | 0.018493 | 0.030260 |

### Delayed arm · full visit

Reward. Higher is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | −0.095700 | — | — | — | — | — | — | — | — | — |
| Effect loss | −0.151208 | −0.055508 | 9/24 | 0 | −0.061905 | 0.036666 | −0.143954 | 0.112633 | −0.262739 | −0.013751 |

### Planar drone · full visit

Reward. Higher is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | −0.881505 | — | — | — | — | — | — | — | — | — |
| Effect loss | −0.877584 | 0.003922 | 13/24 | 0 | −0.000527 | 0.013322 | 0.006276 | 0.012568 | −0.004734 | −0.003375 |

### Ordinary arm · action effect

Action-effect RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.058304 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.058249 | 0.000055 | 12/24 | 0 | −0.001041 | 0.000698 | 0.000446 | 0.000849 | 0.000426 | −0.001045 |

### Delayed arm · action effect

Action-effect RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.040038 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.041371 | −0.001333 | 2/24 | 0 | −0.001716 | −0.001089 | −0.000716 | −0.000409 | −0.001024 | −0.003044 |

### Planar drone · action effect

Action-effect RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.039476 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.042550 | −0.003074 | 1/24 | 0 | −0.005520 | −0.003008 | −0.000846 | −0.001539 | −0.001265 | −0.006265 |

### Ordinary arm · motion

Prediction RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.096568 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.096912 | −0.000344 | 8/24 | 0 | −0.000763 | −0.000587 | −0.000445 | 0.000123 | −0.000105 | −0.000287 |

### Delayed arm · motion

Prediction RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.099799 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.101023 | −0.001224 | 1/24 | 0 | −0.001437 | −0.001398 | −0.000994 | −0.001130 | −0.000838 | −0.001549 |

### Planar drone · motion

Prediction RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.116521 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.117765 | −0.001244 | 4/24 | 0 | −0.001518 | −0.000843 | −0.001910 | −0.001678 | 0.000391 | −0.001907 |

### Drone crashes

Crashes in 20 seconds. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 13.375000 | — | — | — | — | — | — | — | — | — |
| Effect loss | 13.291667 | 0.083333 | 8/24 | 9 | 0.000000 | 0.750000 | 0.000000 | −0.250000 | 0.250000 | −0.250000 |

### Source prediction

Prediction RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.033105 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.033455 | −0.000350 | 0/6 | 0 | −0.000086 | −0.000602 | −0.000307 | −0.000506 | −0.000211 | −0.000387 |

### Ordinary arm · two-step effect

Action-effect RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.146400 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.147365 | −0.000965 | 10/24 | 0 | −0.003286 | −0.001104 | 0.002073 | 0.001167 | 0.000699 | −0.005341 |

### Delayed arm · two-step effect

Action-effect RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.116940 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.120504 | −0.003563 | 4/24 | 0 | −0.005294 | −0.005205 | 0.000378 | 0.000355 | −0.001541 | −0.010074 |

### Planar drone · two-step effect

Action-effect RMSE. Lower is better. The reference is **Paired outcomes**.

| Method | Mean | Gain | Wins | Ties | 130 | 131 | 132 | 133 | 134 | 135 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired outcomes | 0.126977 | — | — | — | — | — | — | — | — | — |
| Effect loss | 0.134569 | −0.007592 | 2/24 | 0 | −0.013996 | −0.010441 | 0.000173 | −0.001956 | −0.004673 | −0.014658 |

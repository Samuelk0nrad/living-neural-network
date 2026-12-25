# Transfer to the DeepMind Control Suite

[Independent physics protocol](external-design.md) · [Control Suite paper](https://arxiv.org/abs/1801.00690)

MuJoCo 4.2.0, dm-control 1.0.54. The same controller sees unnamed native readings and the preceding reward. There is no retraining on these tasks. Each visit lasts eight seconds. Native rewards range from zero to one. Each domain has equal weight regardless of the number of tasks.

A gain over Rank can coincide with a loss to doing nothing. Compare every result with the zero and random controls. The original task families contain similar mechanisms, including cartpole. This is a separate simulator test, with no evidence about physical hardware.

## Seven paired contrasts

| Training difference | Mean [95% interval] | Improved blocks | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Physics + practice − Direct + practice | -0.008018 [-0.014018, -0.002043] | 3 | 1.000000 | No |
| Physics + practice − Rank | 0.019416 [0.012804, 0.024104] | 11 | 0.022217 | Yes |
| Physics + practice − Zero command | 0.011409 [0.006055, 0.017142] | 11 | 0.022217 | Yes |
| Changing − Visible | -0.021511 [-0.034456, -0.009731] | 2 | 1.000000 | No |
| Mixed − Visible | -0.011542 [-0.018973, -0.003817] | 3 | 1.000000 | No |
| Changing − Rank | 0.013910 [0.004375, 0.022873] | 10 | 0.077148 | No |
| Mixed − Rank | 0.023879 [0.013285, 0.033705] | 11 | 0.022217 | Yes |

We tested these contrasts after seeing the results on our own simulator. The intervals resample paired training blocks. Overlapping comparisons reuse starts and checkpoints. The separate extensions below are descriptive.

## Main comparisons · 12 blocks

| Policy | Score | Over zero command | 0 ms | 40 ms | Last four seconds | Mean squared command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command | 0.068611 | 0.000000 | 0.068611 | 0.068611 | 0.063280 | 0.000000 |
| Random | 0.040894 | -0.027717 | 0.041027 | 0.040762 | 0.036364 | 0.333631 |
| Rank | 0.060604 | -0.008008 | 0.058386 | 0.062821 | 0.056640 | 0.398272 |
| Rank every 40 ms | 0.065742 | -0.002869 | 0.059289 | 0.072196 | 0.063789 | 0.339462 |
| Direct + practice | 0.088038 | 0.019427 | 0.090975 | 0.085100 | 0.089858 | 0.457960 |
| Physics + practice | 0.080020 | 0.011409 | 0.081142 | 0.078897 | 0.078333 | 0.462786 |
| Goal parent | 0.091116 | 0.022505 | 0.087068 | 0.095164 | 0.092430 | 0.426673 |
| Visible | 0.096025 | 0.027414 | 0.096831 | 0.095219 | 0.101512 | 0.435194 |
| Fixed | 0.067865 | -0.000746 | 0.068898 | 0.066832 | 0.059715 | 0.505522 |
| Changing | 0.074514 | 0.005903 | 0.073697 | 0.075330 | 0.071192 | 0.495484 |
| Mixed | 0.084483 | 0.015872 | 0.087717 | 0.081249 | 0.081785 | 0.470413 |

| Policy | Acrobot | Ball in cup | Cartpole | Finger | Pendulum | Point mass | Reacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command | 0.00151 | 0.05094 | 0.27080 | 0.11458 | 0.00078 | 0.01042 | 0.03125 |
| Random | 0.00164 | 0.03413 | 0.10693 | 0.11271 | 0.00073 | 0.00238 | 0.02775 |
| Rank | 0.00226 | 0.02109 | 0.11265 | 0.10963 | 0.01521 | 0.00445 | 0.15895 |
| Rank every 40 ms | 0.00242 | 0.04561 | 0.11595 | 0.12058 | 0.00301 | 0.00247 | 0.17015 |
| Direct + practice | 0.00247 | 0.07661 | 0.14759 | 0.14610 | 0.01061 | 0.05456 | 0.17831 |
| Physics + practice | 0.00330 | 0.03703 | 0.17841 | 0.14145 | 0.01099 | 0.06874 | 0.12021 |
| Goal parent | 0.00249 | 0.05927 | 0.18893 | 0.16017 | 0.01063 | 0.06260 | 0.15373 |
| Visible | 0.00348 | 0.06570 | 0.18334 | 0.15021 | 0.01103 | 0.08932 | 0.16910 |
| Fixed | 0.00262 | 0.04443 | 0.15694 | 0.13849 | 0.01063 | 0.02597 | 0.09598 |
| Changing | 0.00261 | 0.05973 | 0.15323 | 0.14530 | 0.01064 | 0.03138 | 0.11871 |
| Mixed | 0.00222 | 0.04664 | 0.18876 | 0.15279 | 0.01063 | 0.06173 | 0.12861 |

## Scaling · eight blocks

| Policy | Score | Over zero command | 0 ms | 40 ms | Last four seconds | Mean squared command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command · eight | 0.066861 | 0.000000 | 0.066861 | 0.066861 | 0.061773 | 0.000000 |
| Rank · eight | 0.057368 | -0.009493 | 0.055685 | 0.059052 | 0.055637 | 0.394886 |
| Physics + practice · eight | 0.075371 | 0.008510 | 0.074340 | 0.076401 | 0.074894 | 0.459539 |
| Longer · 4× training | 0.075012 | 0.008150 | 0.072984 | 0.077039 | 0.071919 | 0.504306 |
| Wider · 256 | 0.073236 | 0.006375 | 0.064278 | 0.082194 | 0.068231 | 0.478634 |
| Keep forecasting | 0.071490 | 0.004629 | 0.075983 | 0.066997 | 0.075675 | 0.476415 |
| Wider + longer | 0.089073 | 0.022211 | 0.083869 | 0.094276 | 0.084588 | 0.508141 |

| Policy | Acrobot | Ball in cup | Cartpole | Finger | Pendulum | Point mass | Reacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero command · eight | 0.00090 | 0.06078 | 0.27062 | 0.10417 | 0.00031 | 0.00000 | 0.03125 |
| Rank · eight | 0.00093 | 0.01906 | 0.11053 | 0.11210 | 0.00719 | 0.00032 | 0.15145 |
| Physics + practice · eight | 0.00162 | 0.02666 | 0.17962 | 0.13553 | 0.00086 | 0.07194 | 0.11136 |
| Longer · 4× training | 0.00172 | 0.05475 | 0.20079 | 0.12116 | 0.00105 | 0.08553 | 0.06008 |
| Wider · 256 | 0.00298 | 0.05146 | 0.16506 | 0.13754 | 0.00031 | 0.07229 | 0.08301 |
| Keep forecasting | 0.00171 | 0.04080 | 0.17003 | 0.09076 | 0.00031 | 0.07419 | 0.12264 |
| Wider + longer | 0.00194 | 0.11598 | 0.21297 | 0.15785 | 0.00559 | 0.07183 | 0.05735 |

## Action studies · 12 blocks

| Policy | Score | Over zero command | 0 ms | 40 ms | Last four seconds | Mean squared command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First · Practice | 0.082059 | 0.013448 | 0.084119 | 0.080000 | 0.083823 | 0.476528 |
| First · Early | 0.083682 | 0.015071 | 0.080367 | 0.086996 | 0.087732 | 0.481584 |
| First · Outcome | 0.088563 | 0.019952 | 0.084477 | 0.092649 | 0.094280 | 0.477193 |
| First · Effect | 0.085758 | 0.017147 | 0.080815 | 0.090701 | 0.090336 | 0.470607 |
| First · Sensitive | 0.088821 | 0.020209 | 0.084625 | 0.093016 | 0.092314 | 0.479653 |
| First · Both | 0.084108 | 0.015497 | 0.080829 | 0.087387 | 0.085565 | 0.464477 |
| First · Exchanged | 0.083471 | 0.014860 | 0.082207 | 0.084735 | 0.085835 | 0.462550 |
| First · Amplified | 0.083989 | 0.015378 | 0.084197 | 0.083782 | 0.085842 | 0.463868 |
| Combined · Practice | 0.081971 | 0.013360 | 0.082661 | 0.081281 | 0.084044 | 0.476895 |
| Combined · Steering | 0.088214 | 0.019603 | 0.086364 | 0.090065 | 0.091767 | 0.395078 |
| Combined · Changes | 0.065389 | -0.003222 | 0.065717 | 0.065062 | 0.061046 | 0.535013 |
| Combined · Together | 0.068456 | -0.000156 | 0.068362 | 0.068549 | 0.066331 | 0.390594 |
| Combined · Reader | 0.088996 | 0.020385 | 0.090486 | 0.087506 | 0.096813 | 0.457765 |
| Combined · Paired | 0.069176 | 0.000565 | 0.071620 | 0.066732 | 0.065594 | 0.507988 |
| Scaled · Long changes | 0.072378 | 0.003766 | 0.078828 | 0.065928 | 0.070416 | 0.529011 |
| Scaled · Long together | 0.075420 | 0.006809 | 0.072939 | 0.077900 | 0.074357 | 0.344397 |

| Policy | Acrobot | Ball in cup | Cartpole | Finger | Pendulum | Point mass | Reacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First · Practice | 0.00348 | 0.05177 | 0.17132 | 0.13941 | 0.01057 | 0.06672 | 0.13115 |
| First · Early | 0.00371 | 0.04715 | 0.16434 | 0.14184 | 0.01057 | 0.08913 | 0.12904 |
| First · Outcome | 0.00319 | 0.07184 | 0.16253 | 0.14210 | 0.01057 | 0.09249 | 0.13721 |
| First · Effect | 0.00313 | 0.06999 | 0.16630 | 0.13042 | 0.01059 | 0.09963 | 0.12025 |
| First · Sensitive | 0.00364 | 0.08376 | 0.16579 | 0.14103 | 0.01057 | 0.06802 | 0.14893 |
| First · Both | 0.00329 | 0.07624 | 0.16304 | 0.13488 | 0.01057 | 0.06295 | 0.13779 |
| First · Exchanged | 0.00386 | 0.06182 | 0.16617 | 0.13789 | 0.01057 | 0.07555 | 0.12843 |
| First · Amplified | 0.00337 | 0.05176 | 0.16765 | 0.15423 | 0.00948 | 0.07550 | 0.12593 |
| Combined · Practice | 0.00458 | 0.06512 | 0.15605 | 0.13648 | 0.01074 | 0.08620 | 0.11464 |
| Combined · Steering | 0.00214 | 0.08845 | 0.17742 | 0.14455 | 0.00885 | 0.08135 | 0.11473 |
| Combined · Changes | 0.00361 | 0.04566 | 0.15153 | 0.12506 | 0.00737 | 0.04356 | 0.08093 |
| Combined · Together | 0.00314 | 0.06587 | 0.14046 | 0.12845 | 0.00112 | 0.03953 | 0.10061 |
| Combined · Reader | 0.00357 | 0.05607 | 0.15916 | 0.13749 | 0.01057 | 0.12290 | 0.13321 |
| Combined · Paired | 0.00350 | 0.05221 | 0.15487 | 0.12848 | 0.01141 | 0.04031 | 0.09344 |
| Scaled · Long changes | 0.00350 | 0.04296 | 0.14800 | 0.14187 | 0.00934 | 0.06167 | 0.09932 |
| Scaled · Long together | 0.00243 | 0.07454 | 0.15039 | 0.13232 | 0.00880 | 0.05371 | 0.10574 |

## Scores on all fourteen tasks

Each entry is the mean over the 96 starts and both motor lags. A domain with several tasks is averaged before combining domains.

| Controller | Equal domains | Equal tasks | First four seconds | Last four seconds | Without Reacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero command | 0.068611 | 0.111042 | 0.073942 | 0.063280 | 0.074838 |
| Random | 0.040894 | 0.061561 | 0.045424 | 0.036364 | 0.043086 |
| Rank | 0.060604 | 0.081616 | 0.064567 | 0.056640 | 0.044213 |
| Rank every 40 ms | 0.065742 | 0.087271 | 0.067695 | 0.063789 | 0.048341 |
| Direct + practice | 0.088038 | 0.109431 | 0.086217 | 0.089858 | 0.072992 |
| Physics + practice | 0.080020 | 0.107270 | 0.081707 | 0.078333 | 0.073321 |
| Goal parent | 0.091116 | 0.120083 | 0.089803 | 0.092430 | 0.080680 |
| Visible | 0.096025 | 0.121085 | 0.090538 | 0.101512 | 0.083847 |
| Fixed | 0.067865 | 0.094390 | 0.076014 | 0.059715 | 0.063179 |
| Changing | 0.074514 | 0.099515 | 0.077836 | 0.071192 | 0.067148 |
| Mixed | 0.084483 | 0.113862 | 0.087180 | 0.081785 | 0.077128 |

The original comparison gives the same weight to each domain. An independent review suggested also showing equal task weights and removing Reacher because that domain had an unusually large effect. The sensitivity checks reuse the same data.

| Task | Zero command | Random | Rank | Rank every 40 ms | Direct + practice | Physics + practice | Goal parent | Visible | Fixed | Changing | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Acrobot · Swingup | 0.00261 | 0.00292 | 0.00343 | 0.00360 | 0.00434 | 0.00538 | 0.00402 | 0.00576 | 0.00461 | 0.00441 | 0.00337 |
| Acrobot · Swingup sparse | 0.00042 | 0.00035 | 0.00108 | 0.00124 | 0.00060 | 0.00123 | 0.00096 | 0.00120 | 0.00062 | 0.00081 | 0.00107 |
| Ball in cup · Catch | 0.05094 | 0.03413 | 0.02109 | 0.04561 | 0.07661 | 0.03703 | 0.05927 | 0.06570 | 0.04443 | 0.05973 | 0.04664 |
| Cartpole · Balance | 0.73761 | 0.31341 | 0.33219 | 0.33515 | 0.38516 | 0.51465 | 0.53404 | 0.51757 | 0.41829 | 0.39494 | 0.50384 |
| Cartpole · Balance sparse | 0.34556 | 0.04373 | 0.11256 | 0.11564 | 0.16181 | 0.19699 | 0.21890 | 0.21236 | 0.19477 | 0.18869 | 0.23447 |
| Cartpole · Swingup | 0.00001 | 0.07050 | 0.00584 | 0.01302 | 0.04341 | 0.00200 | 0.00277 | 0.00342 | 0.01471 | 0.02929 | 0.01672 |
| Cartpole · Swingup sparse | 0.00000 | 0.00008 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| Finger · Spin | 0.00000 | 0.00070 | 0.00573 | 0.00458 | 0.00458 | 0.00884 | 0.00686 | 0.00812 | 0.00820 | 0.00924 | 0.01023 |
| Finger · Turn easy | 0.21875 | 0.22760 | 0.22469 | 0.26126 | 0.28384 | 0.26501 | 0.31242 | 0.29372 | 0.27503 | 0.27966 | 0.27340 |
| Finger · Turn hard | 0.12500 | 0.10982 | 0.09846 | 0.09590 | 0.14987 | 0.15048 | 0.16122 | 0.14878 | 0.13225 | 0.14701 | 0.17474 |
| Pendulum · Swingup | 0.00078 | 0.00073 | 0.01521 | 0.00301 | 0.01061 | 0.01099 | 0.01063 | 0.01103 | 0.01063 | 0.01064 | 0.01063 |
| Point mass · Easy | 0.01042 | 0.00238 | 0.00445 | 0.00247 | 0.05456 | 0.06874 | 0.06260 | 0.08932 | 0.02597 | 0.03138 | 0.06173 |
| Reacher · Easy | 0.06250 | 0.04760 | 0.27254 | 0.28398 | 0.28595 | 0.20781 | 0.22559 | 0.26707 | 0.16445 | 0.19451 | 0.20880 |
| Reacher · Hard | 0.00000 | 0.00789 | 0.04535 | 0.05632 | 0.07068 | 0.03262 | 0.08187 | 0.07112 | 0.02750 | 0.04292 | 0.04842 |

## Visits with any positive reward

Fraction of visits in which at least one 40 ms average exceeded zero. On dense tasks, very small positive rewards count. This fraction does not measure success.

| Task | Zero command | Random | Rank | Rank every 40 ms | Direct + practice | Physics + practice | Goal parent | Visible | Fixed | Changing | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Acrobot · Swingup | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Acrobot · Swingup sparse | 0.0104 | 0.0104 | 0.0104 | 0.0104 | 0.0312 | 0.0260 | 0.0104 | 0.0312 | 0.0208 | 0.0312 | 0.0208 |
| Ball in cup · Catch | 0.0521 | 0.0573 | 0.0521 | 0.0625 | 0.1510 | 0.1042 | 0.1198 | 0.0885 | 0.0938 | 0.1302 | 0.0833 |
| Cartpole · Balance | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Cartpole · Balance sparse | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Cartpole · Swingup | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Cartpole · Swingup sparse | 0.0000 | 0.0104 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Finger · Spin | 0.0000 | 0.0938 | 0.5260 | 0.4583 | 0.2760 | 0.4688 | 0.4167 | 0.4740 | 0.4688 | 0.5104 | 0.5469 |
| Finger · Turn easy | 0.2188 | 0.3646 | 0.5104 | 0.5104 | 0.3646 | 0.4010 | 0.4740 | 0.4583 | 0.4010 | 0.4635 | 0.4167 |
| Finger · Turn hard | 0.1250 | 0.2604 | 0.3594 | 0.3958 | 0.2760 | 0.3021 | 0.3333 | 0.2969 | 0.2812 | 0.3177 | 0.3281 |
| Pendulum · Swingup | 0.0208 | 0.0208 | 0.0208 | 0.0208 | 0.0208 | 0.0312 | 0.0208 | 0.0208 | 0.0208 | 0.0208 | 0.0208 |
| Point mass · Easy | 0.7708 | 0.8438 | 0.9740 | 0.9010 | 0.9427 | 0.9062 | 0.9375 | 0.9375 | 0.9219 | 0.9271 | 0.9531 |
| Reacher · Easy | 0.0625 | 0.3542 | 0.6979 | 0.5833 | 0.5729 | 0.3750 | 0.4271 | 0.4115 | 0.3750 | 0.4115 | 0.3385 |
| Reacher · Hard | 0.0000 | 0.1771 | 0.5052 | 0.4010 | 0.2708 | 0.1302 | 0.2344 | 0.1927 | 0.1823 | 0.1823 | 0.1406 |

## Does the choice of feedback units affect control?

[Follow-up protocol](response-design.md). Four new starts per block. Every score uses the original environment's reward. Only the signal reaching the controller changes. The external tasks normally use positive feedback. The project tasks normally use signed feedback.

### Independent tasks

| Method | Positive | Centered | Signed | Muted | Signed − positive [95% interval] | Native − muted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.082651 | 0.074225 | 0.081880 | 0.039331 | -0.000771 [-0.011373, 0.009207] | 0.043319 [0.034169, 0.053975] |
| Physics first | 0.086240 | 0.077749 | 0.078176 | 0.049952 | -0.008064 [-0.024944, 0.006638] | 0.036288 [0.026050, 0.047187] |
| Visible | 0.095507 | 0.077448 | 0.080851 | 0.046248 | -0.014656 [-0.033148, 0.004281] | 0.049258 [0.036226, 0.063232] |
| Changing | 0.064949 | 0.058664 | 0.068088 | 0.042027 | 0.003139 [-0.008139, 0.013608] | 0.022922 [0.013335, 0.033323] |
| Mixed | 0.083687 | 0.071331 | 0.084301 | 0.040306 | 0.000613 [-0.012004, 0.013210] | 0.043382 [0.030654, 0.057487] |
| Affine | 0.076776 | 0.072606 | 0.080135 | 0.039577 | 0.003359 [-0.008441, 0.016102] | 0.037199 [0.024604, 0.051947] |
| Sparse | 0.079396 | 0.069969 | 0.076550 | 0.041988 | -0.002846 [-0.013377, 0.007250] | 0.037408 [0.027233, 0.047746] |
| Varied | 0.079239 | 0.069108 | 0.083736 | 0.046086 | 0.004497 [-0.005974, 0.014636] | 0.033153 [0.024841, 0.041476] |

Change in Physics minus Direct when switching from positive to signed feedback -0.007293 [-0.025921, 0.010932]. Change in Changing minus Visible 0.017795 [0.000036, 0.034042].

### Project bodies

| Method | Positive | Centered | Signed | Muted | Signed − positive [95% interval] | Native − muted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.028090 | 0.040421 | 0.119344 | -0.406307 | 0.091254 [0.068872, 0.110669] | 0.525651 [0.482242, 0.572437] |
| Physics first | 0.195331 | 0.181813 | 0.234069 | -0.076741 | 0.038738 [0.026628, 0.051644] | 0.310810 [0.281709, 0.339648] |
| Visible | 0.215236 | 0.227626 | 0.261558 | -0.061885 | 0.046322 [0.016698, 0.081666] | 0.323443 [0.278566, 0.371642] |
| Changing | 0.172235 | 0.134264 | 0.212420 | -0.355833 | 0.040185 [0.022337, 0.058594] | 0.568254 [0.531873, 0.609212] |
| Mixed | 0.226049 | 0.173695 | 0.258477 | -0.244169 | 0.032429 [0.009070, 0.057504] | 0.502646 [0.465686, 0.546068] |
| Affine | 0.233428 | 0.228299 | 0.254450 | -0.152267 | 0.021021 [0.004337, 0.037761] | 0.406717 [0.372615, 0.441087] |
| Sparse | 0.230139 | 0.207871 | 0.257508 | -0.046872 | 0.027370 [0.011627, 0.042300] | 0.304380 [0.262954, 0.346407] |
| Varied | 0.236462 | 0.243252 | 0.252206 | -0.028943 | 0.015744 [0.007931, 0.023236] | 0.281149 [0.256837, 0.305367] |

Change in Physics minus Direct when switching from positive to signed feedback -0.052517 [-0.077044, -0.026537]. Change in Changing minus Visible -0.006137 [-0.033067, 0.017520].

### Finding the first reward and using it

In the external suite a zero feedback message is identical to the native message until the first positive observation. We check that the very same visits get a positive reward under both conditions. A higher native score here measures the value of the information after that first contact. The two score columns average over every visit, including the ones with no reward.

| Method | Task | Visits with positive reward | Native score | Muted score | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | acrobot / swingup | 96 / 96 | 0.006238 | 0.005185 | 0.001053 |
| Direct | acrobot / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Direct | ball_in_cup / catch | 12 / 96 | 0.036719 | 0.028776 | 0.007943 |
| Direct | cartpole / balance | 96 / 96 | 0.387383 | 0.354613 | 0.032770 |
| Direct | cartpole / balance_sparse | 96 / 96 | 0.163047 | 0.115924 | 0.047122 |
| Direct | cartpole / swingup | 96 / 96 | 0.038662 | 0.026163 | 0.012500 |
| Direct | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Direct | finger / spin | 33 / 96 | 0.005286 | 0.004349 | 0.000938 |
| Direct | finger / turn_easy | 32 / 96 | 0.248073 | 0.176536 | 0.071536 |
| Direct | finger / turn_hard | 25 / 96 | 0.123073 | 0.065781 | 0.057292 |
| Direct | pendulum / swingup | 6 / 96 | 0.001849 | 0.002135 | -0.000286 |
| Direct | point_mass / easy | 88 / 96 | 0.111293 | 0.011447 | 0.099846 |
| Direct | reacher / easy | 50 / 96 | 0.252214 | 0.040104 | 0.212109 |
| Direct | reacher / hard | 26 / 96 | 0.053437 | 0.007839 | 0.045599 |
| Physics first | acrobot / swingup | 96 / 96 | 0.007223 | 0.007504 | -0.000281 |
| Physics first | acrobot / swingup_sparse | 3 / 96 | 0.000352 | 0.000352 | 0.000000 |
| Physics first | ball_in_cup / catch | 18 / 96 | 0.116484 | 0.081589 | 0.034896 |
| Physics first | cartpole / balance | 96 / 96 | 0.538079 | 0.373202 | 0.164877 |
| Physics first | cartpole / balance_sparse | 96 / 96 | 0.200716 | 0.124076 | 0.076641 |
| Physics first | cartpole / swingup | 96 / 96 | 0.001755 | 0.000757 | 0.000997 |
| Physics first | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Physics first | finger / spin | 44 / 96 | 0.009714 | 0.008594 | 0.001120 |
| Physics first | finger / turn_easy | 32 / 96 | 0.173229 | 0.150755 | 0.022474 |
| Physics first | finger / turn_hard | 26 / 96 | 0.115443 | 0.078021 | 0.037422 |
| Physics first | pendulum / swingup | 6 / 96 | 0.002865 | 0.002708 | 0.000156 |
| Physics first | point_mass / easy | 84 / 96 | 0.054406 | 0.018263 | 0.036143 |
| Physics first | reacher / easy | 42 / 96 | 0.235781 | 0.069661 | 0.166120 |
| Physics first | reacher / hard | 20 / 96 | 0.047292 | 0.009427 | 0.037865 |
| Visible | acrobot / swingup | 96 / 96 | 0.005029 | 0.004870 | 0.000160 |
| Visible | acrobot / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Visible | ball_in_cup / catch | 7 / 96 | 0.052917 | 0.040547 | 0.012370 |
| Visible | cartpole / balance | 96 / 96 | 0.513889 | 0.374324 | 0.139565 |
| Visible | cartpole / balance_sparse | 96 / 96 | 0.215065 | 0.124661 | 0.090404 |
| Visible | cartpole / swingup | 96 / 96 | 0.002566 | 0.001416 | 0.001150 |
| Visible | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Visible | finger / spin | 53 / 96 | 0.007786 | 0.007474 | 0.000313 |
| Visible | finger / turn_easy | 29 / 96 | 0.156302 | 0.107344 | 0.048958 |
| Visible | finger / turn_hard | 27 / 96 | 0.112891 | 0.086432 | 0.026458 |
| Visible | pendulum / swingup | 6 / 96 | 0.012214 | 0.015729 | -0.003516 |
| Visible | point_mass / easy | 94 / 96 | 0.125877 | 0.022140 | 0.103737 |
| Visible | reacher / easy | 48 / 96 | 0.334740 | 0.089401 | 0.245339 |
| Visible | reacher / hard | 22 / 96 | 0.064896 | 0.012005 | 0.052891 |
| Changing | acrobot / swingup | 96 / 96 | 0.007794 | 0.007534 | 0.000261 |
| Changing | acrobot / swingup_sparse | 3 / 96 | 0.000234 | 0.000339 | -0.000104 |
| Changing | ball_in_cup / catch | 13 / 96 | 0.039766 | 0.058672 | -0.018906 |
| Changing | cartpole / balance | 96 / 96 | 0.407504 | 0.367153 | 0.040352 |
| Changing | cartpole / balance_sparse | 96 / 96 | 0.178372 | 0.124505 | 0.053867 |
| Changing | cartpole / swingup | 96 / 96 | 0.029486 | 0.009750 | 0.019735 |
| Changing | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Changing | finger / spin | 54 / 96 | 0.009271 | 0.010833 | -0.001562 |
| Changing | finger / turn_easy | 33 / 96 | 0.206042 | 0.164870 | 0.041172 |
| Changing | finger / turn_hard | 26 / 96 | 0.096328 | 0.059089 | 0.037240 |
| Changing | pendulum / swingup | 6 / 96 | 0.003724 | 0.007005 | -0.003281 |
| Changing | point_mass / easy | 90 / 96 | 0.047075 | 0.003509 | 0.043566 |
| Changing | reacher / easy | 42 / 96 | 0.168542 | 0.030677 | 0.137865 |
| Changing | reacher / hard | 18 / 96 | 0.036146 | 0.004219 | 0.031927 |
| Mixed | acrobot / swingup | 96 / 96 | 0.005174 | 0.003626 | 0.001548 |
| Mixed | acrobot / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Mixed | ball_in_cup / catch | 7 / 96 | 0.051667 | 0.033490 | 0.018177 |
| Mixed | cartpole / balance | 96 / 96 | 0.521595 | 0.378503 | 0.143093 |
| Mixed | cartpole / balance_sparse | 96 / 96 | 0.240990 | 0.132578 | 0.108411 |
| Mixed | cartpole / swingup | 96 / 96 | 0.015856 | 0.005720 | 0.010136 |
| Mixed | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Mixed | finger / spin | 44 / 96 | 0.007135 | 0.008542 | -0.001406 |
| Mixed | finger / turn_easy | 33 / 96 | 0.202630 | 0.153385 | 0.049245 |
| Mixed | finger / turn_hard | 24 / 96 | 0.122552 | 0.067135 | 0.055417 |
| Mixed | pendulum / swingup | 6 / 96 | 0.003099 | 0.014167 | -0.011068 |
| Mixed | point_mass / easy | 89 / 96 | 0.057022 | 0.003811 | 0.053211 |
| Mixed | reacher / easy | 40 / 96 | 0.281146 | 0.043255 | 0.237891 |
| Mixed | reacher / hard | 20 / 96 | 0.050964 | 0.003359 | 0.047604 |
| Affine | acrobot / swingup | 96 / 96 | 0.006672 | 0.006019 | 0.000653 |
| Affine | acrobot / swingup_sparse | 1 / 96 | 0.000052 | 0.000052 | 0.000000 |
| Affine | ball_in_cup / catch | 8 / 96 | 0.035964 | 0.031406 | 0.004557 |
| Affine | cartpole / balance | 96 / 96 | 0.513078 | 0.394438 | 0.118639 |
| Affine | cartpole / balance_sparse | 96 / 96 | 0.223164 | 0.139036 | 0.084128 |
| Affine | cartpole / swingup | 96 / 96 | 0.004592 | 0.001099 | 0.003493 |
| Affine | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Affine | finger / spin | 62 / 96 | 0.010911 | 0.009193 | 0.001719 |
| Affine | finger / turn_easy | 35 / 96 | 0.206953 | 0.137292 | 0.069661 |
| Affine | finger / turn_hard | 26 / 96 | 0.116667 | 0.067708 | 0.048958 |
| Affine | pendulum / swingup | 6 / 96 | 0.002526 | 0.007865 | -0.005339 |
| Affine | point_mass / easy | 91 / 96 | 0.090460 | 0.010106 | 0.080354 |
| Affine | reacher / easy | 41 / 96 | 0.182031 | 0.036484 | 0.145547 |
| Affine | reacher / hard | 13 / 96 | 0.034766 | 0.002682 | 0.032083 |
| Sparse | acrobot / swingup | 96 / 96 | 0.005035 | 0.004399 | 0.000636 |
| Sparse | acrobot / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Sparse | ball_in_cup / catch | 11 / 96 | 0.064687 | 0.039323 | 0.025365 |
| Sparse | cartpole / balance | 96 / 96 | 0.476936 | 0.358643 | 0.118293 |
| Sparse | cartpole / balance_sparse | 96 / 96 | 0.202878 | 0.128828 | 0.074049 |
| Sparse | cartpole / swingup | 96 / 96 | 0.006713 | 0.002427 | 0.004286 |
| Sparse | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Sparse | finger / spin | 54 / 96 | 0.008411 | 0.008880 | -0.000469 |
| Sparse | finger / turn_easy | 35 / 96 | 0.177891 | 0.177396 | 0.000495 |
| Sparse | finger / turn_hard | 26 / 96 | 0.107109 | 0.070104 | 0.037005 |
| Sparse | pendulum / swingup | 6 / 96 | 0.012422 | 0.009844 | 0.002578 |
| Sparse | point_mass / easy | 95 / 96 | 0.101894 | 0.020201 | 0.081693 |
| Sparse | reacher / easy | 36 / 96 | 0.191849 | 0.026693 | 0.165156 |
| Sparse | reacher / hard | 9 / 96 | 0.017786 | 0.002135 | 0.015651 |
| Varied | acrobot / swingup | 96 / 96 | 0.005480 | 0.004997 | 0.000482 |
| Varied | acrobot / swingup_sparse | 1 / 96 | 0.000091 | 0.000091 | 0.000000 |
| Varied | ball_in_cup / catch | 13 / 96 | 0.065521 | 0.057161 | 0.008359 |
| Varied | cartpole / balance | 96 / 96 | 0.495049 | 0.397121 | 0.097929 |
| Varied | cartpole / balance_sparse | 96 / 96 | 0.204831 | 0.148438 | 0.056393 |
| Varied | cartpole / swingup | 96 / 96 | 0.005591 | 0.002162 | 0.003429 |
| Varied | cartpole / swingup_sparse | 0 / 96 | 0.000000 | 0.000000 | 0.000000 |
| Varied | finger / spin | 62 / 96 | 0.010339 | 0.013255 | -0.002917 |
| Varied | finger / turn_easy | 36 / 96 | 0.193880 | 0.151771 | 0.042109 |
| Varied | finger / turn_hard | 26 / 96 | 0.086510 | 0.059115 | 0.027396 |
| Varied | pendulum / swingup | 6 / 96 | 0.012266 | 0.013646 | -0.001380 |
| Varied | point_mass / easy | 92 / 96 | 0.113702 | 0.022361 | 0.091340 |
| Varied | reacher / easy | 36 / 96 | 0.152344 | 0.028151 | 0.124193 |
| Varied | reacher / hard | 12 / 96 | 0.021901 | 0.002344 | 0.019557 |

## Matched starts across all trained models

[Crossed design](crossed-design.md) · [Matched training budget](equal-design.md)

All twelve training blocks face the same 48 new starts, both motor delays and 14 tasks. The untrained references only need a single run per start. The primary score weights each of seven domains equally. Weighting tasks equally gives four times the influence to Cartpole as to Pendulum.

| Controller | Domains equally | Tasks equally | First four seconds | Last four seconds | 0 ms | 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No commands | 0.065788 | 0.104186 | 0.071854 | 0.059723 | 0.065788 | 0.065788 |
| Random | 0.036580 | 0.055760 | 0.041153 | 0.032007 | 0.037210 | 0.035949 |
| Rank | 0.061174 | 0.079294 | 0.064043 | 0.058304 | 0.056665 | 0.065682 |
| Rank at 40 ms | 0.064316 | 0.084333 | 0.068721 | 0.059910 | 0.056437 | 0.072194 |
| Direct | 0.078893 | 0.099931 | 0.078666 | 0.079120 | 0.081469 | 0.076317 |
| Physics first | 0.081456 | 0.106572 | 0.083111 | 0.079800 | 0.082366 | 0.080545 |
| Equal | 0.082821 | 0.105439 | 0.084406 | 0.081236 | 0.083274 | 0.082368 |
| Visible | 0.090517 | 0.113932 | 0.087569 | 0.093465 | 0.091796 | 0.089237 |
| Changing | 0.068701 | 0.092415 | 0.073736 | 0.063667 | 0.070682 | 0.066721 |
| Mixed | 0.081558 | 0.108343 | 0.083419 | 0.079697 | 0.083991 | 0.079125 |

| Difference | Mean | Training blocks alone | Starts alone | Both | Positive fits | Positive starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Physics first − Direct | 0.002563 | [-0.004504, 0.009163] | [-0.004282, 0.011060] | [-0.008182, 0.013940] | 7 / 12 | 20 / 48 |
| Physics first − Rank | 0.020282 | [0.013374, 0.026928] | [0.013903, 0.026913] | [0.010415, 0.030175] | 11 / 12 | 42 / 48 |
| Physics first − No commands | 0.015668 | [0.009829, 0.021234] | [0.004205, 0.028568] | [0.002690, 0.029728] | 11 / 12 | 33 / 48 |
| Changing − Visible | -0.021815 | [-0.028319, -0.015950] | [-0.026554, -0.017463] | [-0.030647, -0.013895] | 0 / 12 | 0 / 48 |
| Mixed − Visible | -0.008959 | [-0.015561, -0.002597] | [-0.012915, -0.005207] | [-0.017193, -0.000958] | 4 / 12 | 13 / 48 |
| Changing − Rank | 0.007528 | [0.003664, 0.011089] | [0.001421, 0.013817] | [-0.000244, 0.015288] | 10 / 12 | 33 / 48 |
| Mixed − Rank | 0.020384 | [0.015257, 0.025205] | [0.014149, 0.026767] | [0.011688, 0.028955] | 12 / 12 | 42 / 48 |
| Physics first − Rank at 40 ms | 0.017140 | [0.010700, 0.023096] | [0.007153, 0.027741] | [0.004858, 0.029616] | 11 / 12 | 39 / 48 |
| Equal − Direct | 0.003928 | [-0.003534, 0.011769] | [-0.002303, 0.010971] | [-0.006394, 0.015189] | 7 / 12 | 28 / 48 |
| Physics first − Equal | -0.001365 | [-0.006497, 0.003549] | [-0.005182, 0.002617] | [-0.008386, 0.005605] | 6 / 12 | 23 / 48 |

Each interval covers the middle 95% of 20,000 paired resamples. The three columns vary which rows and columns are drawn. The last three comparisons were added before this test following independent review. This estimates uncertainty for these particular tasks.

| Difference | All domains | Tasks equally | Lowest after omission | Highest after omission |
| --- | ---: | ---: | ---: | ---: |
| Physics first − Direct | 0.002563 | 0.006642 | Cartpole -0.003936 | Reacher 0.015356 |
| Physics first − Rank | 0.020282 | 0.027279 | Cartpole 0.010856 | Reacher 0.033026 |
| Physics first − No commands | 0.015668 | 0.002387 | Finger 0.008528 | Cartpole 0.031740 |
| Changing − Visible | -0.021815 | -0.021518 | Finger -0.025614 | Point mass -0.016501 |
| Mixed − Visible | -0.008959 | -0.005590 | Cartpole -0.010820 | Point mass -0.004881 |
| Changing − Rank | 0.007528 | 0.013121 | Cartpole 0.000487 | Reacher 0.021398 |
| Mixed − Rank | 0.020384 | 0.029049 | Cartpole 0.009705 | Reacher 0.031451 |
| Physics first − Rank at 40 ms | 0.017140 | 0.022240 | Cartpole 0.008281 | Reacher 0.033321 |
| Equal − Direct | 0.003928 | 0.005508 | Point mass -0.001382 | Reacher 0.016963 |
| Physics first − Equal | -0.001365 | 0.001134 | Cartpole -0.003039 | Point mass 0.001145 |

The final two columns identify which single domain was removed and the remaining six-domain mean difference.

| Controller | Acrobot | Ball in cup | Cartpole | Finger | Pendulum | Point mass | Reacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No commands | 0.001810 | 0.061250 | 0.269592 | 0.062500 | 0.002865 | 0.000000 | 0.062500 |
| Random | 0.002223 | 0.025990 | 0.106076 | 0.085660 | 0.003281 | 0.000016 | 0.032813 |
| Rank | 0.001989 | 0.023377 | 0.111987 | 0.089054 | 0.033726 | 0.002243 | 0.165841 |
| Rank at 40 ms | 0.001829 | 0.032016 | 0.118527 | 0.091715 | 0.016365 | 0.000149 | 0.189608 |
| Direct | 0.003368 | 0.063192 | 0.147265 | 0.108882 | 0.008368 | 0.037319 | 0.183855 |
| Physics first | 0.003681 | 0.057860 | 0.188823 | 0.121008 | 0.032476 | 0.056681 | 0.109660 |
| Equal | 0.003804 | 0.062778 | 0.180146 | 0.121291 | 0.029049 | 0.073106 | 0.109571 |
| Visible | 0.002900 | 0.058971 | 0.194235 | 0.116060 | 0.033843 | 0.083896 | 0.143712 |
| Changing | 0.003398 | 0.056517 | 0.161759 | 0.117038 | 0.021858 | 0.030194 | 0.090145 |
| Mixed | 0.003183 | 0.053375 | 0.196445 | 0.116776 | 0.030833 | 0.050468 | 0.119825 |

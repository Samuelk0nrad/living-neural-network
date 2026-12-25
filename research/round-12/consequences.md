# Can the shared network use what it learns about different actions?

[Overview](README.md) · [Decision criteria and recipes](consequence-design.md) · [Motor memory controls](wiring-design.md) · [Development results](order.md) · [More alternatives](breadth.md) · [The best two actions](shortlist.md) · [Evaluating confidence](assessment.md)

Every row in a series uses the same twelve independently initialized parents. The controller acts directly in all native tests. Scores use the full 20 s visits, both motor timings and all seven primary bodies. Practice is a matched continuation with only the motor objective. Sensor, wiring and alternative-action tests never tell the controller what to do.

Mean differences resample whole training blocks. Both tests in a pair use the same physical starts. Within a family, adjusted p accounts for the complete list of contrasts. A positive conclusion requires a positive mean and lower limit, at least ten paired improvements and adjusted p below 0.05. Other intervals are descriptive.

## Learning the effects of commands

Starts from 500000. Each new continuation uses 3,072 updates. Each condition costs the same number of real calls at inference. The cost of the private training queries can differ.

| Method | Reward | 0 ms | 40 ms | Four additional | Practice order | Native order | Gain from top forecast [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.2376 | 0.2454 | 0.2298 | 0.0091 | 0.5150 | 0.5043 | -0.004514 [-0.005099, -0.004027] |
| Practice | 0.2686 | 0.2910 | 0.2462 | 0.0257 | 0.5124 | 0.5155 | -0.004982 [-0.005521, -0.004466] |
| Early | 0.2551 | 0.2787 | 0.2314 | 0.0144 | 0.5162 | 0.5109 | -0.005140 [-0.005748, -0.004590] |
| Outcome | 0.2584 | 0.2827 | 0.2341 | 0.0114 | 0.5864 | 0.5472 | -0.004231 [-0.004587, -0.003878] |
| Effect | 0.2592 | 0.2877 | 0.2307 | 0.0183 | 0.5842 | 0.5350 | -0.004545 [-0.004895, -0.004190] |
| Sensitive | 0.2637 | 0.2837 | 0.2437 | 0.0198 | 0.5816 | 0.5532 | -0.004534 [-0.004849, -0.004220] |
| Both | 0.2624 | 0.2928 | 0.2319 | 0.0105 | 0.5855 | 0.5408 | -0.004694 [-0.005318, -0.004098] |
| Exchanged | 0.2626 | 0.2812 | 0.2440 | 0.0177 | 0.5888 | 0.5365 | -0.004862 [-0.005159, -0.004527] |
| Amplified | 0.2651 | 0.2837 | 0.2465 | 0.0256 | 0.7402 | 0.7184 | -0.001013 [-0.001166, -0.000840] |

The two order columns measure gap-weighted accuracy of 160 ms forecasts on the same Parent histories within each distribution. The last column changes a single command on each network’s **own** histories. It gives the difference in mean reward over 160 ms between the command with the highest forecast and keeping the chosen command. Each method still drives unassisted for the reward column.

### Does it adapt when the goal changes?

The hidden goal reverses after ten seconds. Before and after cover ten seconds each. Early covers just the first two seconds after the switch. The old-feedback copy keeps receiving the old score. Both trajectories are evaluated on the changed goal. The interval measures the paired difference from that copy over the second half.

| Method | Before | Early | After | Old feedback | Effect of current feedback [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.3355 | -0.2358 | 0.1527 | -0.4579 | 0.6107 [0.5605, 0.6688] |
| Practice | 0.4525 | -0.2378 | 0.2562 | -0.5018 | 0.7580 [0.6990, 0.8161] |
| Early | 0.4338 | -0.2217 | 0.2502 | -0.4903 | 0.7404 [0.6866, 0.7931] |
| Outcome | 0.4395 | -0.2397 | 0.2508 | -0.5068 | 0.7576 [0.6956, 0.8117] |
| Effect | 0.4384 | -0.2326 | 0.2532 | -0.4985 | 0.7517 [0.7039, 0.7966] |
| Sensitive | 0.4402 | -0.2388 | 0.2551 | -0.5050 | 0.7602 [0.6995, 0.8251] |
| Both | 0.4380 | -0.2179 | 0.2500 | -0.4907 | 0.7407 [0.6928, 0.7808] |
| Exchanged | 0.4518 | -0.2356 | 0.2453 | -0.5029 | 0.7482 [0.6975, 0.7997] |
| Amplified | 0.4295 | -0.2248 | 0.2286 | -0.4961 | 0.7248 [0.6769, 0.7711] |

### Control comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Early − Practice | -0.01352 [-0.02372, -0.00447] | 3/12 | 1.000000 | no |
| Effect − Outcome | 0.00079 [-0.01106, 0.01431] | 6/12 | 1.000000 | no |
| Sensitive − Outcome | 0.00524 [-0.00664, 0.01632] | 9/12 | 0.510986 | no |
| Both − Effect | 0.00314 [-0.00906, 0.01520] | 7/12 | 1.000000 | no |
| Both − Exchanged | -0.00021 [-0.01403, 0.01368] | 5/12 | 1.000000 | no |
| Amplified − Effect | 0.00589 [-0.00756, 0.02093] | 6/12 | 1.000000 | no |
| Amplified − Practice | -0.00349 [-0.01293, 0.00627] | 4/12 | 1.000000 | no |

### Ordering comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Outcome − Early | 0.03634 [0.02432, 0.04802] | 11/12 | 0.015869 | yes |
| Effect − Outcome | -0.01225 [-0.02742, 0.00352] | 4/12 | 1.000000 | no |
| Sensitive − Outcome | 0.00600 [-0.00505, 0.01867] | 9/12 | 0.291992 | no |
| Both − Effect | 0.00582 [-0.00106, 0.01322] | 8/12 | 0.581543 | no |
| Both − Exchanged | 0.00432 [-0.00673, 0.01559] | 6/12 | 1.000000 | no |
| Amplified − Effect | 0.18339 [0.16829, 0.19762] | 12/12 | 0.001465 | yes |

### Visits by body

| Body | Parent | Practice | Early | Outcome | Effect | Sensitive | Both | Exchanged | Amplified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7526 | 0.7779 | 0.7566 | 0.7704 | 0.7566 | 0.7816 | 0.7581 | 0.7845 | 0.7824 |
| Arm | 0.2934 | 0.3508 | 0.3371 | 0.3250 | 0.3151 | 0.3575 | 0.3045 | 0.3234 | 0.3205 |
| Raw drone | -0.8353 | -0.8382 | -0.8397 | -0.8377 | -0.8428 | -0.8421 | -0.8396 | -0.8405 | -0.8423 |
| Cartpole | 0.4768 | 0.5222 | 0.4895 | 0.5165 | 0.5409 | 0.5266 | 0.5345 | 0.5254 | 0.5293 |
| Tracker | 0.8401 | 0.8604 | 0.8530 | 0.8595 | 0.8594 | 0.8608 | 0.8582 | 0.8495 | 0.8606 |
| Quad | -0.4702 | -0.4695 | -0.4787 | -0.4736 | -0.4829 | -0.4866 | -0.4744 | -0.4697 | -0.4683 |
| Rover | 0.6059 | 0.6767 | 0.6678 | 0.6489 | 0.6682 | 0.6479 | 0.6953 | 0.6655 | 0.6735 |
| Tray | 0.4180 | 0.4477 | 0.4106 | 0.3391 | 0.4023 | 0.4195 | 0.4136 | 0.4210 | 0.4159 |
| Crane | -0.6230 | -0.6436 | -0.6475 | -0.6115 | -0.6303 | -0.6462 | -0.6638 | -0.6606 | -0.6211 |
| Tanks | 0.8022 | 0.8185 | 0.8155 | 0.8226 | 0.8207 | 0.8220 | 0.8156 | 0.8090 | 0.8198 |
| Wheel | -0.5608 | -0.5201 | -0.5209 | -0.5045 | -0.5195 | -0.5159 | -0.5235 | -0.4987 | -0.5124 |

| Failures, 0 / 40 ms | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Parent | 1029 / 1098 | 463 / 458 | 843 / 902 |
| Practice | 1019 / 1108 | 387 / 434 | 837 / 916 |
| Early | 1044 / 1125 | 394 / 493 | 851 / 929 |
| Outcome | 1016 / 1106 | 384 / 458 | 856 / 920 |
| Effect | 1041 / 1129 | 346 / 443 | 853 / 926 |
| Sensitive | 1037 / 1115 | 374 / 448 | 876 / 929 |
| Both | 1028 / 1123 | 350 / 452 | 852 / 917 |
| Exchanged | 1011 / 1107 | 384 / 430 | 847 / 915 |
| Amplified | 1036 / 1124 | 392 / 421 | 843 / 906 |

### Is the forecast sensitive to what a command changes?

The Parent drives the same history and all subsequent responses. Higher order means the network more often predicts which of two commands will do better. Each pair is weighted by its absolute outcome difference. An empty value indicates no unequal pair. Error is the mean absolute error in the original command's advantage over six random commands. Equality always predicts zero advantage.

| Method | Lag | 40 ms | 80 ms | 120 ms | 160 ms | Alternatives only | Small nudges | Error | Equality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.507463 | 0.504621 | 0.500405 | 0.498733 | 0.496346 | 0.508767 | 0.011423 | 0.008262 |
| Parent | 40 | — | 0.528390 | 0.512810 | 0.509868 | 0.506530 | 0.545517 | 0.009833 | 0.006321 |
| Practice | 0 | 0.539714 | 0.524465 | 0.519593 | 0.513057 | 0.511414 | 0.526490 | 0.011984 | 0.008262 |
| Practice | 40 | — | 0.527605 | 0.521268 | 0.517987 | 0.513806 | 0.537074 | 0.010467 | 0.006321 |
| Early | 0 | 0.541883 | 0.525936 | 0.518723 | 0.515089 | 0.510581 | 0.532269 | 0.011202 | 0.008262 |
| Early | 40 | — | 0.516575 | 0.508817 | 0.506666 | 0.502201 | 0.544832 | 0.009636 | 0.006321 |
| Outcome | 0 | 0.570008 | 0.546915 | 0.549998 | 0.548183 | 0.539572 | 0.549161 | 0.011300 | 0.008262 |
| Outcome | 40 | — | 0.564259 | 0.550564 | 0.546255 | 0.537533 | 0.562486 | 0.009951 | 0.006321 |
| Effect | 0 | 0.549644 | 0.534955 | 0.539855 | 0.537464 | 0.525451 | 0.579718 | 0.010247 | 0.008262 |
| Effect | 40 | — | 0.530465 | 0.525033 | 0.532482 | 0.523879 | 0.557257 | 0.008878 | 0.006321 |
| Sensitive | 0 | 0.565020 | 0.554804 | 0.554044 | 0.553124 | 0.545676 | 0.557178 | 0.011251 | 0.008262 |
| Sensitive | 40 | — | 0.575568 | 0.558872 | 0.553318 | 0.545278 | 0.569511 | 0.009812 | 0.006321 |
| Both | 0 | 0.529566 | 0.534523 | 0.541209 | 0.542829 | 0.531685 | 0.573880 | 0.010292 | 0.008262 |
| Both | 40 | — | 0.529677 | 0.529007 | 0.538765 | 0.529512 | 0.565427 | 0.008914 | 0.006321 |
| Exchanged | 0 | 0.545643 | 0.533468 | 0.538285 | 0.537322 | 0.525090 | 0.596223 | 0.010275 | 0.008262 |
| Exchanged | 40 | — | 0.536551 | 0.530711 | 0.535638 | 0.527410 | 0.561288 | 0.008916 | 0.006321 |
| Amplified | 0 | 0.740776 | 0.747152 | 0.733534 | 0.725848 | 0.710664 | 0.651543 | 0.008405 | 0.008262 |
| Amplified | 40 | — | 0.728318 | 0.721936 | 0.710881 | 0.697707 | 0.635816 | 0.007230 | 0.006321 |

### How often does it expect to beat another action?

Compare each model’s probability estimate with the observed frequency of beating a random command over 160 ms on its own trajectories. Ties count as half a win. Lower Brier scores mean smaller squared probability errors. The body baseline estimates the win frequency from the other starts for that body, delay and training block. Parent and Early were taught a shorter horizon. Return-only practice adds no probability targets.

| Method | Lag | Predicted | Observed | Brier | Body baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.59246 | 0.62295 | 0.20868 | 0.20724 |
| Parent | 40 | 0.57143 | 0.62244 | 0.20798 | 0.20540 |
| Practice | 0 | 0.59359 | 0.64555 | 0.20283 | 0.19907 |
| Practice | 40 | 0.57380 | 0.62382 | 0.20709 | 0.20167 |
| Early | 0 | 0.60917 | 0.63247 | 0.20369 | 0.20198 |
| Early | 40 | 0.58253 | 0.62669 | 0.20716 | 0.20200 |
| Outcome | 0 | 0.67472 | 0.64140 | 0.20215 | 0.20148 |
| Outcome | 40 | 0.66882 | 0.62598 | 0.20543 | 0.20390 |
| Effect | 0 | 0.67363 | 0.63380 | 0.20400 | 0.20207 |
| Effect | 40 | 0.66817 | 0.62509 | 0.20559 | 0.20273 |
| Sensitive | 0 | 0.67480 | 0.63766 | 0.20303 | 0.20147 |
| Sensitive | 40 | 0.66872 | 0.62981 | 0.20099 | 0.19996 |
| Both | 0 | 0.67369 | 0.64194 | 0.20142 | 0.19917 |
| Both | 40 | 0.66801 | 0.62192 | 0.20662 | 0.20398 |
| Exchanged | 0 | 0.67495 | 0.63799 | 0.20214 | 0.20057 |
| Exchanged | 40 | 0.66908 | 0.62618 | 0.20352 | 0.20196 |
| Amplified | 0 | 0.67266 | 0.63836 | 0.20139 | 0.20052 |
| Amplified | 40 | 0.66723 | 0.62692 | 0.20252 | 0.20050 |

### Does the prediction help a decision?

Order here uses each model's own histories. Possible is the gain from knowing the best of seven outcomes before acting. The next columns compare the top forecast on the parent's history with the parent and with random choice. Substitution instead replaces the next unavailable sensor packet with a prediction. Its reference keeps the previous readings. Sensor and static report their respective mean absolute errors.

| Method | Lag | Own order | Own gain | Possible | Over parent | Over random | Substitution | Sensor | Static |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.498733 | -0.005110 | 0.006129 | -0.005110 | -0.000538 | -0.002317 | 0.035103 | 0.028323 |
| Parent | 40 | 0.509868 | -0.003917 | 0.004512 | -0.003917 | -0.000354 | -0.001387 | 0.033142 | 0.026838 |
| Practice | 0 | 0.502230 | -0.006034 | 0.005287 | -0.004970 | -0.000398 | -0.003856 | 0.042042 | 0.028323 |
| Practice | 40 | 0.518444 | -0.003930 | 0.004396 | -0.003904 | -0.000341 | -0.002086 | 0.039848 | 0.026838 |
| Early | 0 | 0.503830 | -0.006045 | 0.005174 | -0.004869 | -0.000297 | -0.002097 | 0.035340 | 0.028323 |
| Early | 40 | 0.500503 | -0.004234 | 0.004599 | -0.004047 | -0.000485 | -0.001296 | 0.033167 | 0.026838 |
| Outcome | 0 | 0.549057 | -0.005230 | 0.004694 | -0.003804 | 0.000769 | -0.002170 | 0.035342 | 0.028323 |
| Outcome | 40 | 0.531936 | -0.003232 | 0.004600 | -0.003359 | 0.000204 | -0.001303 | 0.033332 | 0.026838 |
| Effect | 0 | 0.542673 | -0.005068 | 0.005029 | -0.004260 | 0.000313 | -0.002107 | 0.034872 | 0.028323 |
| Effect | 40 | 0.520998 | -0.004021 | 0.003993 | -0.003557 | 0.000006 | -0.001220 | 0.032703 | 0.026838 |
| Sensitive | 0 | 0.547972 | -0.005140 | 0.004904 | -0.003666 | 0.000906 | -0.001781 | 0.032908 | 0.028323 |
| Sensitive | 40 | 0.529647 | -0.003928 | 0.004170 | -0.003321 | 0.000242 | -0.001141 | 0.030528 | 0.026838 |
| Both | 0 | 0.530599 | -0.005369 | 0.004937 | -0.004128 | 0.000445 | -0.001818 | 0.032379 | 0.028323 |
| Both | 40 | 0.516550 | -0.004019 | 0.004346 | -0.003327 | 0.000236 | -0.001102 | 0.030319 | 0.026838 |
| Exchanged | 0 | 0.530970 | -0.005661 | 0.005112 | -0.004219 | 0.000353 | -0.001969 | 0.033374 | 0.028323 |
| Exchanged | 40 | 0.519462 | -0.004062 | 0.004212 | -0.003565 | -0.000003 | -0.001235 | 0.031258 | 0.026838 |
| Amplified | 0 | 0.719511 | -0.001066 | 0.004937 | -0.000171 | 0.004402 | -0.002058 | 0.034714 | 0.028323 |
| Amplified | 40 | 0.682118 | -0.000961 | 0.004324 | -0.000340 | 0.003223 | -0.001288 | 0.032755 | 0.026838 |

### Can the model recognize when its own action can be improved?

Fifteen of the 21 possible pairs compare two random commands. These columns restrict the test to the six comparisons against the action actually sent. Each pair is weighted by the absolute difference in realized reward. Keep always predicts a win for the sent action. Upside is the share of the available improvement identified when the alternative really wins. Downside measures recognition of harm. A forecast tie gets half credit. One switch draws just one challenger uniformly and follows the forecast. All measures use each policy’s own histories at 160 ms.

| Method | Lag | Weighted | Keep | Upside | Downside | One switch gain | One switch possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.504248 | 0.770284 | 0.515077 | 0.500069 | -0.002613 | 0.002260 |
| Parent | 40 | 0.517683 | 0.772114 | 0.529205 | 0.515710 | -0.001942 | 0.001710 |
| Practice | 0 | 0.501152 | 0.809981 | 0.498885 | 0.502378 | -0.003148 | 0.001951 |
| Practice | 40 | 0.538076 | 0.769017 | 0.530303 | 0.539541 | -0.001793 | 0.001788 |
| Early | 0 | 0.510064 | 0.797831 | 0.520680 | 0.506022 | -0.002899 | 0.002021 |
| Early | 40 | 0.514431 | 0.773761 | 0.550337 | 0.502645 | -0.002122 | 0.001844 |
| Outcome | 0 | 0.572402 | 0.823394 | 0.461637 | 0.594328 | -0.002528 | 0.001756 |
| Outcome | 40 | 0.558166 | 0.761355 | 0.477961 | 0.580484 | -0.001569 | 0.001843 |
| Effect | 0 | 0.580950 | 0.814604 | 0.499459 | 0.600547 | -0.002328 | 0.001826 |
| Effect | 40 | 0.543384 | 0.796121 | 0.445789 | 0.569365 | -0.001949 | 0.001593 |
| Sensitive | 0 | 0.571355 | 0.818937 | 0.466671 | 0.593488 | -0.002500 | 0.001847 |
| Sensitive | 40 | 0.550129 | 0.781426 | 0.453699 | 0.578677 | -0.001786 | 0.001688 |
| Both | 0 | 0.559492 | 0.824174 | 0.473957 | 0.577277 | -0.002702 | 0.001760 |
| Both | 40 | 0.543901 | 0.774906 | 0.428879 | 0.578236 | -0.001823 | 0.001756 |
| Exchanged | 0 | 0.556606 | 0.816736 | 0.479689 | 0.572963 | -0.002660 | 0.001861 |
| Exchanged | 40 | 0.545549 | 0.785269 | 0.452646 | 0.571792 | -0.001871 | 0.001679 |
| Amplified | 0 | 0.772980 | 0.811530 | 0.299040 | 0.882908 | -0.000377 | 0.001847 |
| Amplified | 40 | 0.740469 | 0.788987 | 0.262587 | 0.870154 | -0.000390 | 0.001708 |

With six challengers, the gap to the best possible result has three parts. Overlooked counts improvement lost by nominating the wrong challenger. Declined counts improvements the prediction would reject even after nominating a good alternative. Harm measures the cost of replacing a better sent command. The first three columns sum to missed reward. Accepted minus harm gives the actual gain from following the top forecast. Ties split probability evenly.

| Method | Lag | Overlooked | Declined | Harm | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.003602 | 0.000273 | 0.007364 | 0.002253 |
| Parent | 40 | 0.002659 | 0.000207 | 0.005562 | 0.001645 |
| Practice | 0 | 0.003210 | 0.000226 | 0.007886 | 0.001851 |
| Practice | 40 | 0.002588 | 0.000171 | 0.005567 | 0.001637 |
| Early | 0 | 0.002985 | 0.000278 | 0.007956 | 0.001911 |
| Early | 40 | 0.002568 | 0.000193 | 0.006072 | 0.001838 |
| Outcome | 0 | 0.002818 | 0.000254 | 0.006851 | 0.001621 |
| Outcome | 40 | 0.002540 | 0.000295 | 0.004997 | 0.001765 |
| Effect | 0 | 0.003278 | 0.000161 | 0.006658 | 0.001590 |
| Effect | 40 | 0.002495 | 0.000179 | 0.005340 | 0.001319 |
| Sensitive | 0 | 0.002984 | 0.000287 | 0.006774 | 0.001634 |
| Sensitive | 40 | 0.002450 | 0.000253 | 0.005395 | 0.001467 |
| Both | 0 | 0.003023 | 0.000218 | 0.007065 | 0.001696 |
| Both | 40 | 0.002571 | 0.000298 | 0.005495 | 0.001477 |
| Exchanged | 0 | 0.003270 | 0.000178 | 0.007325 | 0.001664 |
| Exchanged | 40 | 0.002601 | 0.000248 | 0.005426 | 0.001364 |
| Amplified | 0 | 0.003085 | 0.000548 | 0.002370 | 0.001304 |
| Amplified | 40 | 0.002793 | 0.000469 | 0.002021 | 0.001061 |

### Did it use its motor history?

The two physical histories match exactly under opposite wiring. A copy receives the other wiring's memory while keeping the current input. Memory is the advantage of matching memory over exchanging it. Coast follows the first command with zeros. Closed lets the network correct itself. In both tests the difference covers 160 ms. Neither the unprobed nor the all-zero history can convey a wiring advantage. The data checks enforce both.

| Method | Memory with new readings [95% interval] | 0 ms | 40 ms | Coast 0 ms | Coast 40 ms | Order 0 ms | Order 40 ms | First 40 ms order, no lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.029974 [0.025705, 0.034112] | 0.038355 | 0.021594 | 0.036650 | 0.022542 | 0.527324 | 0.538652 | 0.5511 |
| Practice | 0.029645 [0.026042, 0.032984] | 0.038772 | 0.020518 | 0.036448 | 0.021805 | 0.521468 | 0.505898 | 0.5473 |
| Early | 0.029314 [0.025674, 0.032801] | 0.038321 | 0.020307 | 0.036666 | 0.021857 | 0.521676 | 0.528606 | 0.5515 |
| Outcome | 0.029694 [0.025726, 0.033491] | 0.038608 | 0.020780 | 0.036375 | 0.021788 | 0.704168 | 0.649959 | 0.6980 |
| Effect | 0.030196 [0.026490, 0.033747] | 0.039309 | 0.021083 | 0.037555 | 0.022450 | 0.710602 | 0.673545 | 0.7382 |
| Sensitive | 0.029891 [0.026107, 0.033421] | 0.039143 | 0.020639 | 0.037183 | 0.021782 | 0.638533 | 0.662544 | 0.6781 |
| Both | 0.030162 [0.026092, 0.034086] | 0.039175 | 0.021149 | 0.037153 | 0.022381 | 0.652824 | 0.702278 | 0.7147 |
| Exchanged | 0.029881 [0.025791, 0.033798] | 0.038567 | 0.021194 | 0.036758 | 0.022694 | 0.672186 | 0.681252 | 0.7106 |
| Amplified | 0.029942 [0.025988, 0.033979] | 0.038810 | 0.021074 | 0.037182 | 0.022292 | 0.838504 | 0.805576 | 0.8611 |

The final three columns use the true order of opposite command pulses. The two 160 ms columns use the closed controller. The last uses the immediate physical outcome on an undelayed motor. Early and Parent train for that shorter horizon. The motor-only continuation has inherited forecast outputs without further supervision.

### Which output knows the direction?

Compare the explicit forecast with a proximity test. Which pulse is closer to the motor command that the controller chose? We measure this relationship afterward from the recorded pulses. It never determines a movement.

| Method | Lag | Coast forecast | Coast proximity | Closed forecast | Closed equal weight | Closed proximity | Both signs right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.51065 | 0.87903 | 0.52732 | 0.54585 | 0.87034 | 0.28888 |
| Parent | 40 | 0.52569 | 0.87606 | 0.53865 | 0.53350 | 0.86676 | 0.26264 |
| Practice | 0 | 0.51782 | 0.88663 | 0.52147 | 0.50703 | 0.88945 | 0.19421 |
| Practice | 40 | 0.48501 | 0.86642 | 0.50590 | 0.51442 | 0.85767 | 0.19559 |
| Early | 0 | 0.51659 | 0.86390 | 0.52168 | 0.52566 | 0.85185 | 0.24515 |
| Early | 40 | 0.51287 | 0.85547 | 0.52861 | 0.52531 | 0.83575 | 0.25204 |
| Outcome | 0 | 0.68861 | 0.88040 | 0.70417 | 0.59940 | 0.87044 | 0.35602 |
| Outcome | 40 | 0.64353 | 0.84684 | 0.64996 | 0.59559 | 0.83366 | 0.33973 |
| Effect | 0 | 0.68102 | 0.87386 | 0.71060 | 0.61084 | 0.86008 | 0.38329 |
| Effect | 40 | 0.68278 | 0.87333 | 0.67354 | 0.58634 | 0.86038 | 0.34222 |
| Sensitive | 0 | 0.62459 | 0.88160 | 0.63853 | 0.60412 | 0.87548 | 0.34039 |
| Sensitive | 40 | 0.62764 | 0.85928 | 0.66254 | 0.58830 | 0.84906 | 0.31906 |
| Both | 0 | 0.64342 | 0.87474 | 0.65282 | 0.60100 | 0.86203 | 0.37906 |
| Both | 40 | 0.68969 | 0.87213 | 0.70228 | 0.58690 | 0.86538 | 0.35007 |
| Exchanged | 0 | 0.64566 | 0.87261 | 0.67219 | 0.60928 | 0.85724 | 0.37149 |
| Exchanged | 40 | 0.66997 | 0.88045 | 0.68125 | 0.57797 | 0.86669 | 0.32899 |
| Amplified | 0 | 0.83571 | 0.87128 | 0.83850 | 0.71106 | 0.85748 | 0.56893 |
| Amplified | 40 | 0.83116 | 0.87797 | 0.80558 | 0.68170 | 0.87330 | 0.52812 |

## Teaching action effects and hidden goals together

Starts from 540000. Each new continuation uses 3,072 updates. Each condition costs the same number of real calls at inference. The cost of the private training queries can differ.

| Method | Reward | 0 ms | 40 ms | Four additional | Practice order | Native order | Gain from top forecast [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.2514 | 0.2624 | 0.2403 | -0.0173 | 0.5170 | 0.4998 | -0.004795 [-0.005157, -0.004419] |
| Practice | 0.2584 | 0.2866 | 0.2301 | -0.0063 | 0.5088 | 0.4966 | -0.005206 [-0.005890, -0.004488] |
| Steering | 0.2574 | 0.2771 | 0.2376 | -0.0295 | 0.7273 | 0.7145 | -0.000845 [-0.001026, -0.000676] |
| Changes | 0.2009 | 0.2372 | 0.1645 | -0.0988 | 0.5152 | 0.5032 | -0.004574 [-0.005116, -0.004067] |
| Together | 0.1799 | 0.2116 | 0.1482 | -0.1490 | 0.6735 | 0.6515 | -0.001463 [-0.001814, -0.001142] |
| Reader | 0.2631 | 0.2894 | 0.2367 | 0.0078 | 0.7687 | 0.7578 | -0.000025 [-0.000257, 0.000203] |
| Paired | 0.2141 | 0.2541 | 0.1742 | -0.1096 | 0.7246 | 0.7091 | -0.000514 [-0.000739, -0.000285] |

The two order columns measure gap-weighted accuracy of 160 ms forecasts on the same Parent histories within each distribution. The last column changes a single command on each network’s **own** histories. It gives the difference in mean reward over 160 ms between the command with the highest forecast and keeping the chosen command. Each method still drives unassisted for the reward column.

### Does it adapt when the goal changes?

The hidden goal reverses after ten seconds. Before and after cover ten seconds each. Early covers just the first two seconds after the switch. The old-feedback copy keeps receiving the old score. Both trajectories are evaluated on the changed goal. The interval measures the paired difference from that copy over the second half.

| Method | Before | Early | After | Old feedback | Effect of current feedback [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.2751 | -0.1875 | 0.1772 | -0.4303 | 0.6075 [0.5391, 0.6817] |
| Practice | 0.3893 | -0.1811 | 0.3067 | -0.4684 | 0.7750 [0.7205, 0.8301] |
| Steering | 0.3719 | -0.1697 | 0.2737 | -0.4621 | 0.7359 [0.6962, 0.7734] |
| Changes | 0.6349 | 0.1059 | 0.5745 | -0.5466 | 1.1211 [1.0845, 1.1567] |
| Together | 0.5891 | 0.0931 | 0.5397 | -0.5355 | 1.0752 [1.0459, 1.1054] |
| Reader | 0.4060 | -0.1659 | 0.3101 | -0.4663 | 0.7764 [0.7090, 0.8443] |
| Paired | 0.6372 | 0.1240 | 0.5929 | -0.5497 | 1.1426 [1.0992, 1.1855] |

### Control comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Steering − Practice | -0.00101 [-0.01503, 0.01224] | 5/12 | 1.000000 | no |
| Together − Changes | -0.02094 [-0.03560, -0.00764] | 4/12 | 1.000000 | no |
| Changes − Practice | -0.05750 [-0.06758, -0.04756] | 0/12 | 1.000000 | no |
| Together − Steering | -0.07743 [-0.09544, -0.06059] | 0/12 | 1.000000 | no |
| Reader − Practice | 0.00470 [-0.01041, 0.01691] | 8/12 | 1.000000 | no |
| Paired − Changes | 0.01326 [-0.00009, 0.02754] | 7/12 | 1.000000 | no |
| Paired − Together | 0.03420 [0.02131, 0.04786] | 11/12 | 0.022217 | yes |

### Ordering comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Steering − Practice | 0.21798 [0.19817, 0.23735] | 12/12 | 0.001221 | yes |
| Together − Changes | 0.14821 [0.13338, 0.16381] | 12/12 | 0.001221 | yes |
| Together − Steering | -0.06309 [-0.07365, -0.05197] | 0/12 | 1.000000 | no |
| Reader − Steering | 0.04326 [0.02867, 0.05876] | 12/12 | 0.001221 | yes |
| Paired − Together | 0.05764 [0.04629, 0.07040] | 12/12 | 0.001221 | yes |

### Reward after reversal comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Changes − Practice | 0.26783 [0.21123, 0.32599] | 12/12 | 0.001221 | yes |
| Together − Steering | 0.26597 [0.22350, 0.30693] | 12/12 | 0.001221 | yes |
| Together − Changes | -0.03481 [-0.06084, -0.00787] | 3/12 | 0.980713 | no |
| Paired − Reader | 0.28275 [0.21921, 0.34611] | 12/12 | 0.001221 | yes |
| Paired − Changes | 0.01840 [-0.01120, 0.04524] | 8/12 | 0.387695 | no |

### Visits by body

| Body | Parent | Practice | Steering | Changes | Together | Reader | Paired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7541 | 0.7504 | 0.7563 | 0.6963 | 0.6625 | 0.7691 | 0.7159 |
| Arm | 0.3189 | 0.3058 | 0.3331 | 0.3110 | 0.2729 | 0.3190 | 0.3172 |
| Raw drone | -0.8329 | -0.8320 | -0.8339 | -0.8407 | -0.8462 | -0.8324 | -0.8374 |
| Cartpole | 0.5007 | 0.5203 | 0.5027 | 0.3356 | 0.3547 | 0.5245 | 0.4099 |
| Tracker | 0.8469 | 0.8673 | 0.8486 | 0.8290 | 0.7979 | 0.8605 | 0.8315 |
| Quad | -0.4750 | -0.4725 | -0.4607 | -0.4695 | -0.4666 | -0.4818 | -0.4733 |
| Rover | 0.6469 | 0.6693 | 0.6553 | 0.5443 | 0.4842 | 0.6825 | 0.5351 |
| Tray | 0.3771 | 0.3842 | 0.3767 | 0.0931 | -0.1494 | 0.4654 | 0.0717 |
| Crane | -0.7233 | -0.7245 | -0.7588 | -0.7209 | -0.6732 | -0.7416 | -0.7433 |
| Tanks | 0.8086 | 0.8122 | 0.7900 | 0.7881 | 0.7673 | 0.8085 | 0.7878 |
| Wheel | -0.5315 | -0.4972 | -0.5257 | -0.5556 | -0.5409 | -0.5008 | -0.5545 |

| Failures, 0 / 40 ms | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Parent | 1023 / 1095 | 436 / 433 | 845 / 912 |
| Practice | 1020 / 1105 | 369 / 461 | 851 / 909 |
| Steering | 1009 / 1103 | 414 / 450 | 836 / 893 |
| Changes | 1026 / 1110 | 547 / 639 | 828 / 902 |
| Together | 1000 / 1109 | 515 / 630 | 827 / 888 |
| Reader | 1010 / 1103 | 368 / 442 | 858 / 917 |
| Paired | 1032 / 1123 | 480 / 568 | 847 / 906 |

### Is the forecast sensitive to what a command changes?

The Parent drives the same history and all subsequent responses. Higher order means the network more often predicts which of two commands will do better. Each pair is weighted by its absolute outcome difference. An empty value indicates no unequal pair. Error is the mean absolute error in the original command's advantage over six random commands. Equality always predicts zero advantage.

| Method | Lag | 40 ms | 80 ms | 120 ms | 160 ms | Alternatives only | Small nudges | Error | Equality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.503332 | 0.503354 | 0.503249 | 0.505171 | 0.505152 | 0.526523 | 0.011738 | 0.008650 |
| Parent | 40 | — | 0.487346 | 0.498431 | 0.494480 | 0.488838 | 0.541464 | 0.010061 | 0.006623 |
| Practice | 0 | 0.509591 | 0.505176 | 0.504936 | 0.504802 | 0.504012 | 0.513228 | 0.012276 | 0.008650 |
| Practice | 40 | — | 0.488218 | 0.493716 | 0.488338 | 0.487846 | 0.532142 | 0.010742 | 0.006623 |
| Steering | 0 | 0.721810 | 0.728294 | 0.729578 | 0.726136 | 0.711683 | 0.653426 | 0.008685 | 0.008650 |
| Steering | 40 | — | 0.718767 | 0.716573 | 0.702961 | 0.689060 | 0.651553 | 0.007434 | 0.006623 |
| Changes | 0 | 0.505229 | 0.499034 | 0.505299 | 0.504664 | 0.500902 | 0.499139 | 0.012433 | 0.008650 |
| Changes | 40 | — | 0.493226 | 0.503624 | 0.501834 | 0.496183 | 0.540081 | 0.010758 | 0.006623 |
| Together | 0 | 0.647089 | 0.653664 | 0.661920 | 0.661398 | 0.648884 | 0.592082 | 0.009014 | 0.008650 |
| Together | 40 | — | 0.638497 | 0.642501 | 0.641515 | 0.630032 | 0.595519 | 0.007479 | 0.006623 |
| Reader | 0 | 0.755594 | 0.766121 | 0.762709 | 0.760549 | 0.744723 | 0.620694 | 0.016886 | 0.008650 |
| Reader | 40 | — | 0.754581 | 0.764109 | 0.755074 | 0.740620 | 0.664032 | 0.016904 | 0.006623 |
| Paired | 0 | 0.698916 | 0.715454 | 0.713676 | 0.714231 | 0.698996 | 0.597949 | 0.012877 | 0.008650 |
| Paired | 40 | — | 0.702918 | 0.710531 | 0.703961 | 0.688336 | 0.633422 | 0.012366 | 0.006623 |

### How often does it expect to beat another action?

Compare each model’s probability estimate with the observed frequency of beating a random command over 160 ms on its own trajectories. Ties count as half a win. Lower Brier scores mean smaller squared probability errors. The body baseline estimates the win frequency from the other starts for that body, delay and training block. Parent and Early were taught a shorter horizon. Return-only practice adds no probability targets.

| Method | Lag | Predicted | Observed | Brier | Body baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.59166 | 0.62867 | 0.20786 | 0.20425 |
| Parent | 40 | 0.57162 | 0.62709 | 0.20677 | 0.20310 |
| Practice | 0 | 0.58544 | 0.63997 | 0.20642 | 0.19969 |
| Practice | 40 | 0.56521 | 0.63168 | 0.20875 | 0.20120 |
| Steering | 0 | 0.67416 | 0.63320 | 0.20588 | 0.20134 |
| Steering | 40 | 0.67026 | 0.62764 | 0.20490 | 0.20114 |
| Changes | 0 | 0.59620 | 0.61758 | 0.20898 | 0.20834 |
| Changes | 40 | 0.58066 | 0.60370 | 0.21071 | 0.20788 |
| Together | 0 | 0.62124 | 0.60956 | 0.21078 | 0.21059 |
| Together | 40 | 0.62052 | 0.60093 | 0.21013 | 0.20737 |
| Reader | 0 | 0.67605 | 0.64276 | 0.20132 | 0.20083 |
| Reader | 40 | 0.67001 | 0.62866 | 0.20399 | 0.20208 |
| Paired | 0 | 0.62797 | 0.62498 | 0.20643 | 0.20576 |
| Paired | 40 | 0.62427 | 0.60559 | 0.21022 | 0.20911 |

### Does the prediction help a decision?

Order here uses each model's own histories. Possible is the gain from knowing the best of seven outcomes before acting. The next columns compare the top forecast on the parent's history with the parent and with random choice. Substitution instead replaces the next unavailable sensor packet with a prediction. Its reference keeps the previous readings. Sensor and static report their respective mean absolute errors.

| Method | Lag | Own order | Own gain | Possible | Over parent | Over random | Substitution | Sensor | Static |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.505171 | -0.005433 | 0.006365 | -0.005433 | -0.000406 | -0.002891 | 0.035215 | 0.028583 |
| Parent | 40 | 0.494480 | -0.004157 | 0.004874 | -0.004157 | -0.000461 | -0.001523 | 0.033003 | 0.026766 |
| Practice | 0 | 0.509595 | -0.005835 | 0.005325 | -0.005628 | -0.000601 | -0.004766 | 0.043578 | 0.028583 |
| Practice | 40 | 0.503611 | -0.004578 | 0.003963 | -0.004372 | -0.000676 | -0.002472 | 0.040944 | 0.026766 |
| Steering | 0 | 0.693552 | -0.000833 | 0.006268 | -0.000019 | 0.005008 | -0.002840 | 0.035018 | 0.028583 |
| Steering | 40 | 0.689360 | -0.000856 | 0.004298 | -0.000466 | 0.003230 | -0.001740 | 0.032525 | 0.026766 |
| Changes | 0 | 0.518318 | -0.005440 | 0.006615 | -0.005801 | -0.000774 | -0.004884 | 0.047882 | 0.028583 |
| Changes | 40 | 0.522097 | -0.003708 | 0.005594 | -0.004177 | -0.000481 | -0.002617 | 0.044240 | 0.026766 |
| Together | 0 | 0.655188 | -0.001244 | 0.007369 | -0.002066 | 0.002961 | -0.003196 | 0.035290 | 0.028583 |
| Together | 40 | 0.613630 | -0.001681 | 0.005448 | -0.001721 | 0.001975 | -0.002042 | 0.033140 | 0.026766 |
| Reader | 0 | 0.755290 | -0.000303 | 0.005196 | 0.000790 | 0.005818 | -0.002967 | 0.035375 | 0.028583 |
| Reader | 40 | 0.749332 | 0.000252 | 0.004326 | 0.000570 | 0.004266 | -0.001536 | 0.033716 | 0.026766 |
| Paired | 0 | 0.719298 | -0.000751 | 0.006102 | -0.000283 | 0.004744 | -0.003371 | 0.036414 | 0.028583 |
| Paired | 40 | 0.676899 | -0.000277 | 0.005381 | -0.000204 | 0.003492 | -0.001890 | 0.034318 | 0.026766 |

### Can the model recognize when its own action can be improved?

Fifteen of the 21 possible pairs compare two random commands. These columns restrict the test to the six comparisons against the action actually sent. Each pair is weighted by the absolute difference in realized reward. Keep always predicts a win for the sent action. Upside is the share of the available improvement identified when the alternative really wins. Downside measures recognition of harm. A forecast tie gets half credit. One switch draws just one challenger uniformly and follows the forecast. All measures use each policy’s own histories at 160 ms.

| Method | Lag | Weighted | Keep | Upside | Downside | One switch gain | One switch possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.505064 | 0.780478 | 0.525742 | 0.498889 | -0.002877 | 0.002310 |
| Parent | 40 | 0.507866 | 0.769548 | 0.486541 | 0.512707 | -0.002084 | 0.001839 |
| Practice | 0 | 0.524553 | 0.799520 | 0.566569 | 0.513981 | -0.002893 | 0.002102 |
| Practice | 40 | 0.512412 | 0.796283 | 0.518343 | 0.512953 | -0.002197 | 0.001558 |
| Steering | 0 | 0.753110 | 0.787158 | 0.239051 | 0.893760 | -0.000330 | 0.002107 |
| Steering | 40 | 0.743450 | 0.791156 | 0.260233 | 0.870793 | -0.000357 | 0.001567 |
| Changes | 0 | 0.532977 | 0.767214 | 0.501267 | 0.542112 | -0.002601 | 0.002574 |
| Changes | 40 | 0.537420 | 0.740125 | 0.550789 | 0.529255 | -0.001750 | 0.002264 |
| Together | 0 | 0.698777 | 0.757207 | 0.332633 | 0.817736 | -0.000584 | 0.002490 |
| Together | 40 | 0.650889 | 0.744268 | 0.312597 | 0.768805 | -0.000721 | 0.001984 |
| Reader | 0 | 0.797891 | 0.810163 | 0.194749 | 0.940959 | -0.000129 | 0.001964 |
| Reader | 40 | 0.793523 | 0.785238 | 0.263487 | 0.936792 | 0.000068 | 0.001683 |
| Paired | 0 | 0.766371 | 0.793403 | 0.289952 | 0.890124 | -0.000291 | 0.002208 |
| Paired | 40 | 0.710104 | 0.731827 | 0.252509 | 0.876860 | -0.000175 | 0.002236 |

With six challengers, the gap to the best possible result has three parts. Overlooked counts improvement lost by nominating the wrong challenger. Declined counts improvements the prediction would reject even after nominating a good alternative. Harm measures the cost of replacing a better sent command. The first three columns sum to missed reward. Accepted minus harm gives the actual gain from following the top forecast. Ties split probability evenly.

| Method | Lag | Overlooked | Declined | Harm | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.003706 | 0.000205 | 0.007887 | 0.002454 |
| Parent | 40 | 0.003067 | 0.000222 | 0.005741 | 0.001584 |
| Practice | 0 | 0.002987 | 0.000216 | 0.007957 | 0.002122 |
| Practice | 40 | 0.002402 | 0.000173 | 0.005965 | 0.001387 |
| Steering | 0 | 0.004268 | 0.000593 | 0.002239 | 0.001407 |
| Steering | 40 | 0.002826 | 0.000396 | 0.001933 | 0.001076 |
| Changes | 0 | 0.003941 | 0.000311 | 0.007803 | 0.002363 |
| Changes | 40 | 0.003115 | 0.000234 | 0.005953 | 0.002245 |
| Together | 0 | 0.004632 | 0.000569 | 0.003413 | 0.002168 |
| Together | 40 | 0.003539 | 0.000410 | 0.003180 | 0.001499 |
| Reader | 0 | 0.003339 | 0.000944 | 0.001216 | 0.000913 |
| Reader | 40 | 0.002597 | 0.000591 | 0.000886 | 0.001138 |
| Paired | 0 | 0.003792 | 0.000787 | 0.002275 | 0.001524 |
| Paired | 40 | 0.003307 | 0.000736 | 0.001615 | 0.001338 |

### Did it use its motor history?

The two physical histories match exactly under opposite wiring. A copy receives the other wiring's memory while keeping the current input. Memory is the advantage of matching memory over exchanging it. Coast follows the first command with zeros. Closed lets the network correct itself. In both tests the difference covers 160 ms. Neither the unprobed nor the all-zero history can convey a wiring advantage. The data checks enforce both.

| Method | Memory with new readings [95% interval] | 0 ms | 40 ms | Coast 0 ms | Coast 40 ms | Order 0 ms | Order 40 ms | First 40 ms order, no lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.030260 [0.025393, 0.034601] | 0.037222 | 0.023297 | 0.038940 | 0.023972 | 0.583718 | 0.619881 | 0.5609 |
| Practice | 0.030242 [0.025504, 0.034503] | 0.037836 | 0.022648 | 0.039227 | 0.023419 | 0.541911 | 0.619768 | 0.5696 |
| Steering | 0.030964 [0.025880, 0.035671] | 0.039141 | 0.022787 | 0.040650 | 0.023644 | 0.844076 | 0.856395 | 0.8826 |
| Changes | 0.031246 [0.026090, 0.035943] | 0.039172 | 0.023320 | 0.041340 | 0.024038 | 0.574539 | 0.593089 | 0.5797 |
| Together | 0.030523 [0.025860, 0.034795] | 0.038703 | 0.022344 | 0.040281 | 0.023334 | 0.848689 | 0.815286 | 0.8490 |
| Reader | 0.030004 [0.025385, 0.034112] | 0.037663 | 0.022346 | 0.039939 | 0.023371 | 0.848574 | 0.830315 | 0.8826 |
| Paired | 0.031778 [0.026808, 0.036281] | 0.039909 | 0.023647 | 0.040978 | 0.024467 | 0.847254 | 0.830346 | 0.8739 |

The final three columns use the true order of opposite command pulses. The two 160 ms columns use the closed controller. The last uses the immediate physical outcome on an undelayed motor. Early and Parent train for that shorter horizon. The motor-only continuation has inherited forecast outputs without further supervision.

### Which output knows the direction?

Compare the explicit forecast with a proximity test. Which pulse is closer to the motor command that the controller chose? We measure this relationship afterward from the recorded pulses. It never determines a movement.

| Method | Lag | Coast forecast | Coast proximity | Closed forecast | Closed equal weight | Closed proximity | Both signs right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.61389 | 0.85749 | 0.58372 | 0.54955 | 0.82143 | 0.26924 |
| Parent | 40 | 0.60108 | 0.86542 | 0.61988 | 0.54383 | 0.83240 | 0.25349 |
| Practice | 0 | 0.55198 | 0.87710 | 0.54191 | 0.52350 | 0.84701 | 0.23990 |
| Practice | 40 | 0.59312 | 0.87018 | 0.61977 | 0.55344 | 0.84032 | 0.25612 |
| Steering | 0 | 0.87532 | 0.88471 | 0.84408 | 0.69108 | 0.85217 | 0.55812 |
| Steering | 40 | 0.87801 | 0.87157 | 0.85640 | 0.68697 | 0.84923 | 0.51500 |
| Changes | 0 | 0.60538 | 0.87961 | 0.57454 | 0.53148 | 0.85001 | 0.25117 |
| Changes | 40 | 0.57049 | 0.87909 | 0.59309 | 0.55611 | 0.85288 | 0.27410 |
| Together | 0 | 0.85488 | 0.88380 | 0.84869 | 0.67876 | 0.86624 | 0.51106 |
| Together | 40 | 0.84669 | 0.86753 | 0.81529 | 0.67069 | 0.83735 | 0.48621 |
| Reader | 0 | 0.88509 | 0.86906 | 0.84857 | 0.67508 | 0.82977 | 0.54693 |
| Reader | 40 | 0.86015 | 0.86692 | 0.83032 | 0.65548 | 0.83851 | 0.50486 |
| Paired | 0 | 0.87960 | 0.87824 | 0.84725 | 0.68604 | 0.84093 | 0.56123 |
| Paired | 40 | 0.86199 | 0.87596 | 0.83035 | 0.68424 | 0.84637 | 0.53707 |

### How well do simultaneous commands interact?

Common histories use the broad four-corner changes. Zero is the error of predicting no interaction. Masked withholds the other motors’ proposed values within each candidate on the second private call. Own nudge uses fresh starts centered on the reader's own command.

| Method | Lag | Error | Zero | Masked | Both preferences correct | Own nudge order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.009383 | 0.009383 | — | 0.000000 | 0.547330 |
| Parent | 40 | 0.005519 | 0.005519 | — | 0.000000 | 0.504429 |
| Practice | 0 | 0.009383 | 0.009383 | — | 0.000000 | 0.524478 |
| Practice | 40 | 0.005519 | 0.005519 | — | 0.000000 | 0.548499 |
| Steering | 0 | 0.009383 | 0.009383 | — | 0.000000 | 0.576617 |
| Steering | 40 | 0.005519 | 0.005519 | — | 0.000000 | 0.568191 |
| Changes | 0 | 0.009383 | 0.009383 | — | 0.000000 | 0.541967 |
| Changes | 40 | 0.005519 | 0.005519 | — | 0.000000 | 0.513899 |
| Together | 0 | 0.009383 | 0.009383 | — | 0.000000 | 0.558796 |
| Together | 40 | 0.005519 | 0.005519 | — | 0.000000 | 0.527521 |
| Reader | 0 | 0.011995 | 0.009383 | 0.009383 | 0.068952 | 0.601855 |
| Reader | 40 | 0.008449 | 0.005519 | 0.005519 | 0.079207 | 0.577273 |
| Paired | 0 | 0.011456 | 0.009383 | 0.009383 | 0.082220 | 0.602478 |
| Paired | 40 | 0.007963 | 0.005519 | 0.005519 | 0.061342 | 0.571684 |

### What if the model could choose a small correction?

On each controller’s own histories compare the sent command and the two nearby changes. Report the hypothetical gain from the highest prediction and from the best measured outcome. Upside and downside describe the share of the improvement and harm respectively that were recognized in each of the two comparisons to the original action.

| Method | Lag | Forecast gain | Possible | Upside | Downside |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.000055 | 0.001090 | 0.568494 | 0.532859 |
| Parent | 40 | -0.000049 | 0.000908 | 0.483860 | 0.535851 |
| Practice | 0 | -0.000089 | 0.000894 | 0.514231 | 0.529724 |
| Practice | 40 | 0.000008 | 0.000748 | 0.563359 | 0.530661 |
| Steering | 0 | 0.000006 | 0.000946 | 0.502092 | 0.653443 |
| Steering | 40 | 0.000050 | 0.000788 | 0.496930 | 0.642302 |
| Changes | 0 | -0.000052 | 0.001056 | 0.533639 | 0.525409 |
| Changes | 40 | -0.000101 | 0.000838 | 0.484813 | 0.535668 |
| Together | 0 | 0.000107 | 0.001224 | 0.551224 | 0.597412 |
| Together | 40 | 0.000029 | 0.000982 | 0.476568 | 0.584546 |
| Reader | 0 | 0.000092 | 0.000907 | 0.467042 | 0.736517 |
| Reader | 40 | 0.000019 | 0.000732 | 0.466397 | 0.693205 |
| Paired | 0 | 0.000120 | 0.001043 | 0.533579 | 0.659289 |
| Paired | 40 | 0.000069 | 0.000834 | 0.506096 | 0.648723 |

## Four times as many updates

Starts from 570000. Each new continuation uses 12,288 updates. Each condition costs the same number of real calls at inference. The cost of the private training queries can differ. Changes and Together reuse the exact 3,072-update files from the previous series.

| Method | Reward | 0 ms | 40 ms | Four additional | Practice order | Native order | Gain from top forecast [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.2557 | 0.2718 | 0.2395 | 0.0124 | 0.5240 | 0.5013 | -0.004944 [-0.005630, -0.004308] |
| Changes | 0.2118 | 0.2531 | 0.1706 | -0.0657 | 0.5111 | 0.5080 | -0.004448 [-0.004890, -0.003987] |
| Together | 0.1828 | 0.2112 | 0.1544 | -0.1383 | 0.6679 | 0.6358 | -0.001430 [-0.001839, -0.001076] |
| Long changes | 0.2280 | 0.2694 | 0.1865 | -0.0286 | 0.5140 | 0.5176 | -0.004556 [-0.005206, -0.003872] |
| Long together | 0.1807 | 0.2112 | 0.1502 | -0.1430 | 0.6891 | 0.6587 | -0.000920 [-0.001185, -0.000621] |

The two order columns measure gap-weighted accuracy of 160 ms forecasts on the same Parent histories within each distribution. The last column changes a single command on each network’s **own** histories. It gives the difference in mean reward over 160 ms between the command with the highest forecast and keeping the chosen command. Each method still drives unassisted for the reward column.

### Does it adapt when the goal changes?

The hidden goal reverses after ten seconds. Before and after cover ten seconds each. Early covers just the first two seconds after the switch. The old-feedback copy keeps receiving the old score. Both trajectories are evaluated on the changed goal. The interval measures the paired difference from that copy over the second half.

| Method | Before | Early | After | Old feedback | Effect of current feedback [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.2567 | -0.1685 | 0.1812 | -0.4104 | 0.5917 [0.5088, 0.6762] |
| Changes | 0.6025 | 0.1078 | 0.5827 | -0.5428 | 1.1255 [1.0903, 1.1553] |
| Together | 0.5382 | 0.0894 | 0.5566 | -0.5220 | 1.0786 [1.0371, 1.1159] |
| Long changes | 0.6901 | 0.2267 | 0.6895 | -0.5741 | 1.2636 [1.2386, 1.2876] |
| Long together | 0.6150 | 0.1777 | 0.6257 | -0.5502 | 1.1759 [1.1462, 1.2070] |

### Control comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Long together − Together | -0.00207 [-0.01932, 0.01269] | 7/12 | 0.774414 | no |
| Long changes − Changes | 0.01613 [0.01071, 0.02114] | 11/12 | 0.009521 | yes |
| Long together − Long changes | -0.04725 [-0.06148, -0.03312] | 1/12 | 0.999756 | no |

### Ordering comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Long together − Together | 0.02286 [0.00079, 0.04496] | 9/12 | 0.145996 | no |
| Long changes − Changes | 0.00952 [-0.01356, 0.03506] | 8/12 | 0.193848 | no |
| Long together − Long changes | 0.14111 [0.11870, 0.16329] | 12/12 | 0.000732 | yes |

### Reward after reversal comparisons

| Method difference | Mean [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Long together − Together | 0.06908 [0.04015, 0.10198] | 11/12 | 0.006348 | yes |
| Long changes − Changes | 0.10684 [0.08760, 0.12731] | 12/12 | 0.000732 | yes |
| Long together − Long changes | -0.06387 [-0.09492, -0.03405] | 1/12 | 0.999756 | no |

### Visits by body

| Body | Parent | Changes | Together | Long changes | Long together |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7465 | 0.7178 | 0.6784 | 0.7464 | 0.6579 |
| Arm | 0.3469 | 0.3269 | 0.2419 | 0.3527 | 0.2766 |
| Raw drone | -0.8221 | -0.8306 | -0.8396 | -0.8319 | -0.8387 |
| Cartpole | 0.4775 | 0.3288 | 0.3339 | 0.4165 | 0.3380 |
| Tracker | 0.8488 | 0.8320 | 0.8082 | 0.8533 | 0.8007 |
| Quad | -0.4716 | -0.4620 | -0.4627 | -0.4682 | -0.4719 |
| Rover | 0.6635 | 0.5698 | 0.5194 | 0.5269 | 0.5024 |
| Tray | 0.3915 | 0.0973 | -0.1387 | 0.1803 | -0.1560 |
| Crane | -0.6358 | -0.6110 | -0.6572 | -0.5974 | -0.6674 |
| Tanks | 0.8074 | 0.7933 | 0.7722 | 0.8043 | 0.7644 |
| Wheel | -0.5135 | -0.5424 | -0.5295 | -0.5014 | -0.5131 |

| Failures, 0 / 40 ms | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Parent | 1005 / 1074 | 443 / 469 | 855 / 911 |
| Changes | 1001 / 1119 | 512 / 683 | 837 / 896 |
| Together | 1016 / 1123 | 557 / 625 | 837 / 898 |
| Long changes | 1039 / 1141 | 450 / 578 | 844 / 918 |
| Long together | 1033 / 1134 | 524 / 653 | 866 / 916 |

### Is the forecast sensitive to what a command changes?

The Parent drives the same history and all subsequent responses. Higher order means the network more often predicts which of two commands will do better. Each pair is weighted by its absolute outcome difference. An empty value indicates no unequal pair. Error is the mean absolute error in the original command's advantage over six random commands. Equality always predicts zero advantage.

| Method | Lag | 40 ms | 80 ms | 120 ms | 160 ms | Alternatives only | Small nudges | Error | Equality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.510105 | 0.506418 | 0.501374 | 0.497551 | 0.493846 | 0.533213 | 0.012094 | 0.008897 |
| Parent | 40 | — | 0.506191 | 0.504359 | 0.505087 | 0.506706 | 0.501816 | 0.010196 | 0.006668 |
| Changes | 0 | 0.496460 | 0.507758 | 0.507957 | 0.509632 | 0.508742 | 0.526085 | 0.012775 | 0.008897 |
| Changes | 40 | — | 0.507495 | 0.508475 | 0.506463 | 0.506478 | 0.532707 | 0.011057 | 0.006668 |
| Together | 0 | 0.641524 | 0.640154 | 0.644094 | 0.644508 | 0.632038 | 0.582565 | 0.009286 | 0.008897 |
| Together | 40 | — | 0.623026 | 0.623883 | 0.627130 | 0.616910 | 0.602769 | 0.007669 | 0.006668 |
| Long changes | 0 | 0.499739 | 0.510876 | 0.511650 | 0.512593 | 0.513430 | 0.548110 | 0.013718 | 0.008897 |
| Long changes | 40 | — | 0.537591 | 0.520776 | 0.522549 | 0.520922 | 0.541756 | 0.011941 | 0.006668 |
| Long together | 0 | 0.673410 | 0.668856 | 0.673896 | 0.672187 | 0.659467 | 0.614520 | 0.008757 | 0.008897 |
| Long together | 40 | — | 0.627196 | 0.634742 | 0.645165 | 0.632655 | 0.573881 | 0.007124 | 0.006668 |

### How often does it expect to beat another action?

Compare each model’s probability estimate with the observed frequency of beating a random command over 160 ms on its own trajectories. Ties count as half a win. Lower Brier scores mean smaller squared probability errors. The body baseline estimates the win frequency from the other starts for that body, delay and training block. Parent and Early were taught a shorter horizon. Return-only practice adds no probability targets.

| Method | Lag | Predicted | Observed | Brier | Body baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.59066 | 0.62911 | 0.20859 | 0.20599 |
| Parent | 40 | 0.57122 | 0.62227 | 0.20654 | 0.20376 |
| Changes | 0 | 0.59514 | 0.61789 | 0.20878 | 0.20831 |
| Changes | 40 | 0.57966 | 0.60055 | 0.20974 | 0.20756 |
| Together | 0 | 0.62115 | 0.60592 | 0.20933 | 0.21102 |
| Together | 40 | 0.61973 | 0.60133 | 0.20892 | 0.20759 |
| Long changes | 0 | 0.59347 | 0.62382 | 0.20930 | 0.20803 |
| Long changes | 40 | 0.57652 | 0.61517 | 0.20880 | 0.20617 |
| Long together | 0 | 0.63329 | 0.60855 | 0.20946 | 0.20949 |
| Long together | 40 | 0.63321 | 0.59953 | 0.20860 | 0.20792 |

### Does the prediction help a decision?

Order here uses each model's own histories. Possible is the gain from knowing the best of seven outcomes before acting. The next columns compare the top forecast on the parent's history with the parent and with random choice. Substitution instead replaces the next unavailable sensor packet with a prediction. Its reference keeps the previous readings. Sensor and static report their respective mean absolute errors.

| Method | Lag | Own order | Own gain | Possible | Over parent | Over random | Substitution | Sensor | Static |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.497551 | -0.005958 | 0.006150 | -0.005958 | -0.000733 | -0.002209 | 0.034890 | 0.028463 |
| Parent | 40 | 0.505087 | -0.003930 | 0.004829 | -0.003930 | -0.000287 | -0.001534 | 0.032827 | 0.026615 |
| Changes | 0 | 0.508529 | -0.005485 | 0.006413 | -0.005642 | -0.000417 | -0.004596 | 0.047041 | 0.028463 |
| Changes | 40 | 0.524929 | -0.003410 | 0.005659 | -0.004095 | -0.000452 | -0.002692 | 0.043740 | 0.026615 |
| Together | 0 | 0.646260 | -0.001264 | 0.007831 | -0.002617 | 0.002607 | -0.002847 | 0.034962 | 0.028463 |
| Together | 40 | 0.603399 | -0.001596 | 0.005845 | -0.001960 | 0.001683 | -0.001844 | 0.032808 | 0.026615 |
| Long changes | 0 | 0.527511 | -0.005230 | 0.006436 | -0.005569 | -0.000345 | -0.005631 | 0.057183 | 0.028463 |
| Long changes | 40 | 0.518139 | -0.003882 | 0.005174 | -0.003853 | -0.000210 | -0.003137 | 0.054595 | 0.026615 |
| Long together | 0 | 0.673496 | -0.001002 | 0.007323 | -0.001982 | 0.003242 | -0.002705 | 0.032805 | 0.028463 |
| Long together | 40 | 0.645386 | -0.000837 | 0.005648 | -0.001636 | 0.002007 | -0.001708 | 0.030270 | 0.026615 |

### Can the model recognize when its own action can be improved?

Fifteen of the 21 possible pairs compare two random commands. These columns restrict the test to the six comparisons against the action actually sent. Each pair is weighted by the absolute difference in realized reward. Keep always predicts a win for the sent action. Upside is the share of the available improvement identified when the alternative really wins. Downside measures recognition of harm. A forecast tie gets half credit. One switch draws just one challenger uniformly and follows the forecast. All measures use each policy’s own histories at 160 ms.

| Method | Lag | Weighted | Keep | Upside | Downside | One switch gain | One switch possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.506369 | 0.788067 | 0.500635 | 0.510319 | -0.002971 | 0.002250 |
| Parent | 40 | 0.501450 | 0.765894 | 0.515237 | 0.499800 | -0.002120 | 0.001880 |
| Changes | 0 | 0.519812 | 0.777522 | 0.506475 | 0.522576 | -0.002796 | 0.002424 |
| Changes | 40 | 0.538022 | 0.731323 | 0.515062 | 0.548551 | -0.001688 | 0.002342 |
| Together | 0 | 0.686717 | 0.749040 | 0.345297 | 0.801208 | -0.000673 | 0.002648 |
| Together | 40 | 0.642707 | 0.732140 | 0.272771 | 0.778683 | -0.000700 | 0.002094 |
| Long changes | 0 | 0.549226 | 0.779299 | 0.598457 | 0.533514 | -0.002491 | 0.002407 |
| Long changes | 40 | 0.531043 | 0.758827 | 0.508306 | 0.540945 | -0.001998 | 0.002094 |
| Long together | 0 | 0.712657 | 0.756677 | 0.289914 | 0.848161 | -0.000439 | 0.002453 |
| Long together | 40 | 0.680682 | 0.733757 | 0.279382 | 0.826134 | -0.000401 | 0.002024 |

With six challengers, the gap to the best possible result has three parts. Overlooked counts improvement lost by nominating the wrong challenger. Declined counts improvements the prediction would reject even after nominating a good alternative. Harm measures the cost of replacing a better sent command. The first three columns sum to missed reward. Accepted minus harm gives the actual gain from following the top forecast. Ties split probability evenly.

| Method | Lag | Overlooked | Declined | Harm | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.003706 | 0.000328 | 0.008074 | 0.002116 |
| Parent | 40 | 0.002834 | 0.000207 | 0.005719 | 0.001789 |
| Changes | 0 | 0.003703 | 0.000344 | 0.007851 | 0.002366 |
| Changes | 40 | 0.003173 | 0.000259 | 0.005637 | 0.002226 |
| Together | 0 | 0.004917 | 0.000503 | 0.003675 | 0.002411 |
| Together | 40 | 0.003949 | 0.000426 | 0.003066 | 0.001470 |
| Long changes | 0 | 0.003539 | 0.000282 | 0.007845 | 0.002615 |
| Long changes | 40 | 0.002953 | 0.000263 | 0.005840 | 0.001958 |
| Long together | 0 | 0.004832 | 0.000539 | 0.002954 | 0.001952 |
| Long together | 40 | 0.003567 | 0.000472 | 0.002446 | 0.001608 |

### Did it use its motor history?

The two physical histories match exactly under opposite wiring. A copy receives the other wiring's memory while keeping the current input. Memory is the advantage of matching memory over exchanging it. Coast follows the first command with zeros. Closed lets the network correct itself. In both tests the difference covers 160 ms. Neither the unprobed nor the all-zero history can convey a wiring advantage. The data checks enforce both.

| Method | Memory with new readings [95% interval] | 0 ms | 40 ms | Coast 0 ms | Coast 40 ms | Order 0 ms | Order 40 ms | First 40 ms order, no lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.025808 [0.022398, 0.029401] | 0.033557 | 0.018060 | 0.036347 | 0.018001 | 0.525905 | 0.517700 | 0.5308 |
| Changes | 0.027226 [0.024047, 0.030681] | 0.035809 | 0.018642 | 0.037381 | 0.018935 | 0.543007 | 0.503734 | 0.5493 |
| Together | 0.027292 [0.023748, 0.031153] | 0.035759 | 0.018824 | 0.036915 | 0.019256 | 0.787738 | 0.771598 | 0.8141 |
| Long changes | 0.028629 [0.025251, 0.032145] | 0.038261 | 0.018997 | 0.039142 | 0.019090 | 0.516403 | 0.490467 | 0.5396 |
| Long together | 0.026654 [0.023741, 0.029751] | 0.035176 | 0.018132 | 0.035837 | 0.018454 | 0.805360 | 0.802530 | 0.8393 |

The final three columns use the true order of opposite command pulses. The two 160 ms columns use the closed controller. The last uses the immediate physical outcome on an undelayed motor. Early and Parent train for that shorter horizon. The motor-only continuation has inherited forecast outputs without further supervision.

### Which output knows the direction?

Compare the explicit forecast with a proximity test. Which pulse is closer to the motor command that the controller chose? We measure this relationship afterward from the recorded pulses. It never determines a movement.

| Method | Lag | Coast forecast | Coast proximity | Closed forecast | Closed equal weight | Closed proximity | Both signs right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.54366 | 0.88791 | 0.52591 | 0.53250 | 0.87413 | 0.25667 |
| Parent | 40 | 0.52764 | 0.84906 | 0.51770 | 0.52354 | 0.84334 | 0.22946 |
| Changes | 0 | 0.52818 | 0.85954 | 0.54301 | 0.53367 | 0.84379 | 0.23505 |
| Changes | 40 | 0.49094 | 0.82789 | 0.50373 | 0.52826 | 0.82580 | 0.22432 |
| Together | 0 | 0.78880 | 0.90915 | 0.78774 | 0.66322 | 0.89771 | 0.50243 |
| Together | 40 | 0.75942 | 0.88422 | 0.77160 | 0.67194 | 0.87491 | 0.48470 |
| Long changes | 0 | 0.52263 | 0.88309 | 0.51640 | 0.53181 | 0.86539 | 0.20638 |
| Long changes | 40 | 0.50831 | 0.84860 | 0.49047 | 0.54797 | 0.83114 | 0.21619 |
| Long together | 0 | 0.81499 | 0.89140 | 0.80536 | 0.70619 | 0.86477 | 0.56465 |
| Long together | 40 | 0.81193 | 0.86295 | 0.80253 | 0.68743 | 0.84916 | 0.52275 |

### How well do simultaneous commands interact?

Common histories use the broad four-corner changes. Zero is the error of predicting no interaction. Masked withholds the other motors’ proposed values within each candidate on the second private call. Own nudge uses fresh starts centered on the reader's own command.

| Method | Lag | Error | Zero | Masked | Both preferences correct | Own nudge order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0.009468 | 0.009468 | — | 0.000000 | 0.539958 |
| Parent | 40 | 0.005713 | 0.005713 | — | 0.000000 | 0.528129 |
| Changes | 0 | 0.009468 | 0.009468 | — | 0.000000 | 0.533969 |
| Changes | 40 | 0.005713 | 0.005713 | — | 0.000000 | 0.538106 |
| Together | 0 | 0.009468 | 0.009468 | — | 0.000000 | 0.576645 |
| Together | 40 | 0.005713 | 0.005713 | — | 0.000000 | 0.572773 |
| Long changes | 0 | 0.009468 | 0.009468 | — | 0.000000 | 0.509016 |
| Long changes | 40 | 0.005713 | 0.005713 | — | 0.000000 | 0.518168 |
| Long together | 0 | 0.009468 | 0.009468 | — | 0.000000 | 0.607004 |
| Long together | 40 | 0.005713 | 0.005713 | — | 0.000000 | 0.588082 |

### What if the model could choose a small correction?

On each controller’s own histories compare the sent command and the two nearby changes. Report the hypothetical gain from the highest prediction and from the best measured outcome. Upside and downside describe the share of the improvement and harm respectively that were recognized in each of the two comparisons to the original action.

| Method | Lag | Forecast gain | Possible | Upside | Downside |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | -0.000005 | 0.001086 | 0.551385 | 0.530411 |
| Parent | 40 | -0.000108 | 0.000788 | 0.538827 | 0.515931 |
| Changes | 0 | -0.000054 | 0.001053 | 0.514955 | 0.554144 |
| Changes | 40 | -0.000038 | 0.000830 | 0.502429 | 0.551267 |
| Together | 0 | 0.000119 | 0.001235 | 0.576393 | 0.580814 |
| Together | 40 | 0.000028 | 0.000848 | 0.526210 | 0.598595 |
| Long changes | 0 | -0.000106 | 0.001019 | 0.478504 | 0.527396 |
| Long changes | 40 | -0.000046 | 0.000807 | 0.513087 | 0.526710 |
| Long together | 0 | 0.000246 | 0.001275 | 0.580562 | 0.634899 |
| Long together | 40 | 0.000129 | 0.000935 | 0.558370 | 0.611813 |

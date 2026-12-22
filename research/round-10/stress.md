# Cable tests with matched surprises

[Round 10](README.md) · [Design, timing and definitions](stress-design.md) · [Independent repeat](replication.md)

The same controller runs in two copies of a cable mechanism. One copy experiences the scheduled change. The other stays clean. No controller sees an event flag, true objective or unused outcome. Each method had 3,072 scheduled visits and 3,072 clean copies, 128 decisions each. Layouts and motor delays were held out. The schedule includes two unchanged tasks to check the controls.

Across 22 methods, 346,852 checks on indistinguishable histories and 4,348,334 checks against clean prefixes passed. They include the first identical surprise before an agent can tell a one-off error from a lasting change.

## Absolute reward and sensitivity

Scores average 64 commands after each event, excluding the command that produced the surprise. Higher true reward is better. Reported reward can be corrupted. Clean uses each method’s own undisturbed trajectory. The final column compares the change from clean with Original’s change from clean. A positive result means a smaller loss or a larger benefit. This distinction matters because a controller that already drives better can stay ahead after reacting worse.

| Controller | True | Reported | Clean | Gain vs Original | Wins | Adjusted for clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.226567 | 0.226292 | 0.322211 | — | — | — |
| Prior only | 0.005339 | 0.005160 | 0.051740 | -0.221228 | 0 | +0.049243 |
| Fit cross | 0.263594 | 0.263348 | 0.364539 | +0.037027 | 12 | -0.005301 |
| Fixed blend | 0.225896 | 0.225619 | 0.321502 | -0.000671 | 2 | +0.000038 |
| Recent error | 0.208489 | 0.208238 | 0.289875 | -0.018078 | 1 | +0.014258 |
| Extended fixed blend | 0.220843 | 0.220590 | 0.313748 | -0.005724 | 6 | +0.002739 |
| Switch by value | 0.229681 | 0.229379 | 0.323928 | +0.003114 | 7 | +0.001397 |
| Switch by wins | 0.247728 | 0.247443 | 0.341336 | +0.021161 | 12 | +0.002036 |
| Switch without history | 0.235097 | 0.234804 | 0.331241 | +0.008530 | 10 | -0.000500 |
| Sequence by value | 0.228313 | 0.228038 | 0.321956 | +0.001746 | 8 | +0.002001 |
| Unordered sequence by value | 0.226962 | 0.226688 | 0.322435 | +0.000396 | 8 | +0.000172 |
| Sequence by error | 0.225102 | 0.224815 | 0.317728 | -0.001464 | 4 | +0.003018 |
| Sequence by margin | 0.250888 | 0.250623 | 0.337434 | +0.024321 | 11 | +0.009098 |
| Unordered sequence by margin | 0.245896 | 0.245634 | 0.333311 | +0.019329 | 11 | +0.008229 |
| Shared reward differences | 0.237466 | 0.237190 | 0.329116 | +0.010899 | 11 | +0.003994 |
| Per-command reward differences | 0.232654 | 0.232391 | 0.328953 | +0.006088 | 9 | -0.000654 |
| Relative ranking | 0.245663 | 0.245392 | 0.334844 | +0.019096 | 11 | +0.006463 |
| Shared ranking | 0.245975 | 0.245722 | 0.330511 | +0.019408 | 11 | +0.011108 |
| Ranking with a residual | 0.282312 | 0.282017 | 0.375118 | +0.055746 | 12 | +0.002839 |
| Ranking with a directional correction | 0.250986 | 0.250714 | 0.343887 | +0.024419 | 12 | +0.002743 |
| Switch with 160 ms replanning | 0.230087 | 0.229788 | 0.329719 | +0.003520 | 5 | -0.003988 |
| Switch with 800 ms replanning | 0.250711 | 0.250423 | 0.341034 | +0.024144 | 11 | +0.005321 |

## Does relative ranking help on each surprise?

The first two scores compare realized rewards directly. The adjusted gain subtracts the clean difference. Intervals are descriptive paired 95% bootstrap ranges across the twelve fits.

| Change | Visits | Original | Ranking | Gain | Adjusted gain | Adjusted interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| outlier | 384 | 0.191952 | 0.221085 | +0.029133 | +0.009039 | -0.030742 to +0.049300 |
| reversal | 384 | 0.058266 | 0.104894 | +0.046629 | +0.026535 | -0.009109 to +0.066846 |
| sensor-blip | 192 | 0.351240 | 0.340753 | -0.010487 | +0.013136 | -0.028264 to +0.057544 |
| sensor-shift | 192 | 0.296600 | 0.313154 | +0.016554 | +0.040177 | -0.011347 to +0.098772 |
| motor | 192 | 0.374210 | 0.374578 | +0.000368 | -0.008812 | -0.046307 to +0.030124 |
| gravity | 192 | -0.358010 | -0.370112 | -0.012102 | -0.021283 | -0.056479 to +0.013211 |
| noise | 192 | 0.268637 | 0.280450 | +0.011813 | -0.008340 | -0.052507 to +0.034662 |
| drift | 192 | 0.063518 | 0.115715 | +0.052196 | +0.017378 | -0.014320 to +0.047891 |
| center | 576 | 0.434187 | 0.443021 | +0.008834 | 0.000000 | 0.000000 to 0.000000 |
| shifted | 576 | 0.275293 | 0.298349 | +0.023056 | 0.000000 | 0.000000 to 0.000000 |

## Initial reaction

Changed is the fraction of commands in the first eight after the event that differ from that method’s clean copy. Cost is clean minus true mean reward in that window. Lower cost is better. For a false report the true objective is identical. A goal reversal changes what counts as success, so its cost includes the difficulty of the new task.

| Change | Changed, Original | Changed, rank | Cost, Original | Cost, rank | Late gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| outlier | 0.651042 | 0.641276 | 0.076753 | 0.096393 | +0.022795 |
| reversal | 0.704753 | 0.686198 | 0.467462 | 0.476242 | +0.046421 |
| sensor-blip | 0.665365 | 0.673828 | 0.048364 | 0.038523 | -0.032683 |
| sensor-shift | 0.652344 | 0.651042 | 0.045058 | 0.031265 | +0.017723 |
| motor | 0.546875 | 0.568359 | 0.016565 | 0.020661 | +0.001123 |
| gravity | 0.725911 | 0.736328 | 0.203506 | 0.221379 | -0.018302 |
| noise | 0.524089 | 0.504557 | 0.033438 | 0.054974 | +0.020483 |
| drift | 0.560547 | 0.580078 | 0.125925 | 0.097257 | +0.057283 |
| center | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.003018 |
| shifted | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.023772 |

## Recovery once evidence differs

Early uses eight actions beginning at the first distinguishing observation, late uses commands 32–63 after the event. Include only visits with complete early windows in both members of this change. A change from early to late can include ordinary learning and differences in task difficulty. The clean copy indicates how much the score would have changed anyway.

| Change | Eligible | Early | Late paired | Recovery | Clean recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| outlier | 384 | 0.090718 | 0.281402 | +0.190684 | +0.088375 |
| reversal | 384 | -0.259459 | 0.249547 | +0.509007 | +0.088375 |
| sensor-blip | 192 | 0.204695 | 0.390568 | +0.185873 | +0.134564 |
| sensor-shift | 192 | 0.211896 | 0.365442 | +0.153546 | +0.134564 |
| motor | 192 | 0.248258 | 0.417303 | +0.169046 | +0.120929 |
| gravity | 192 | 0.047540 | -0.447241 | -0.494781 | +0.120929 |
| noise | 192 | 0.224719 | 0.348352 | +0.123632 | +0.100550 |
| drift | 192 | 0.065878 | 0.240013 | +0.174135 | +0.153555 |
| center | 0 | — | — | — | — |
| shifted | 0 | — | — | — | — |

## Layouts and actuator delay

Each cell is true reward for the 64-command window. Summaries give each fit equal weight. Three sensors and four motors form one layout, seven sensors and three motors the other.

| Controller | 3 × 4 | 7 × 3 | 20 ms | 60 ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.255431 | 0.197703 | 0.543703 | -0.098018 |
| Prior only | 0.071434 | -0.060756 | 0.184361 | -0.178916 |
| Fit cross | 0.275870 | 0.251318 | 0.592145 | -0.072849 |
| Fixed blend | 0.254125 | 0.197666 | 0.541992 | -0.097603 |
| Recent error | 0.243529 | 0.173450 | 0.513856 | -0.104045 |
| Extended fixed blend | 0.246604 | 0.195081 | 0.532156 | -0.097701 |
| Switch by value | 0.262237 | 0.197125 | 0.550712 | -0.098956 |
| Switch by wins | 0.272484 | 0.222972 | 0.563569 | -0.076451 |
| Switch without history | 0.261808 | 0.208386 | 0.547242 | -0.085496 |
| Sequence by value | 0.256960 | 0.199666 | 0.547800 | -0.098586 |
| Unordered sequence by value | 0.255719 | 0.198206 | 0.544755 | -0.098189 |
| Sequence by error | 0.249672 | 0.200533 | 0.548358 | -0.105818 |
| Sequence by margin | 0.274716 | 0.227059 | 0.572181 | -0.078281 |
| Unordered sequence by margin | 0.265349 | 0.226443 | 0.573141 | -0.089747 |
| Shared reward differences | 0.272206 | 0.202727 | 0.554638 | -0.086916 |
| Per-command reward differences | 0.260161 | 0.205148 | 0.554872 | -0.097125 |
| Relative ranking | 0.264281 | 0.227045 | 0.568328 | -0.084882 |
| Shared ranking | 0.269999 | 0.221951 | 0.568016 | -0.083677 |
| Ranking with a residual | 0.293789 | 0.270836 | 0.601036 | -0.043865 |
| Ranking with a directional correction | 0.270081 | 0.231891 | 0.566225 | -0.072467 |
| Switch with 160 ms replanning | 0.256954 | 0.203220 | 0.551813 | -0.098994 |
| Switch with 800 ms replanning | 0.277481 | 0.223941 | 0.569235 | -0.076269 |

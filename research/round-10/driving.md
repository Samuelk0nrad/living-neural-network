# Full visits and changes in goals

[Round 10](README.md) · [Decision cost](decisions.md) · [Paired surprises](stress.md) · [Replication](replication.md)

Each method drives its own body. Higher mean reward is better. Repeated starts share the initial state and sequence of offered commands. Actual observations depend on previous actions. Each controller receives the same 96 starts for each body and timing, in 12 matched blocks. Each visit takes 20 simulated seconds, with 250 decisions and 5,000 proposals. Numbers in parentheses count positive blocks out of 12.

## Reward

Ordinary and 40 ms use the seven main mechanisms. Reversal is the final 10 seconds after the hidden objective flips halfway through a 20-second visit. Ring and moving targets test other goals. The goal tests are distinct from the ordinary seven bodies.

| Controller | Ordinary | 40 ms | Reversal | Ring | Moving |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.070227 | 0.003696 | 0.450555 | 0.613846 | 0.424199 |
| Prior only | 0.029260 (1) | 0.014745 (8) | -0.043116 (0) | 0.016060 | 0.211913 |
| Fit cross | 0.065512 (8) | -0.007817 (6) | 0.506654 (12) | 0.739357 | 0.463390 |
| Fixed blend | 0.072048 (3) | 0.003104 (0) | 0.445710 (1) | 0.614947 | 0.421996 |
| Recent error | 0.079990 (10) | 0.018512 (11) | 0.425807 (3) | 0.574239 | 0.435872 |
| Extended fixed blend | 0.056199 (5) | -0.012439 (3) | 0.436470 (5) | 0.589897 | 0.394651 |
| Switch by value | 0.070665 (9) | -0.000366 (6) | 0.489754 (11) | 0.620524 | 0.441132 |
| Switch by wins | 0.078773 (9) | 0.008071 (7) | 0.520090 (12) | 0.637543 | 0.442675 |
| Switch without history | 0.061963 (3) | -0.004428 (2) | 0.467427 (7) | 0.623431 | 0.422832 |
| Sequence by value | 0.069161 (4) | 0.005423 (3) | 0.459418 (6) | 0.617653 | 0.420781 |
| Unordered sequence by value | 0.069487 (4) | 0.003385 (2) | 0.452173 (5) | 0.614238 | 0.423454 |
| Sequence by error | 0.068553 (5) | 0.003314 (4) | 0.468761 (9) | 0.615924 | 0.450510 |
| Sequence by margin | 0.078613 (10) | 0.015688 (9) | 0.512695 (12) | 0.687955 | 0.459114 |
| Unordered sequence by margin | 0.079520 (9) | 0.014461 (9) | 0.502814 (11) | 0.682479 | 0.457943 |
| Shared reward differences | 0.077260 (8) | 0.008988 (9) | 0.492678 (11) | 0.621192 | 0.433222 |
| Per-command reward differences | 0.081557 (10) | 0.011645 (9) | 0.492042 (11) | 0.629911 | 0.446334 |
| Relative ranking | 0.075913 (6) | 0.008577 (7) | 0.517870 (12) | 0.659976 | 0.459730 |
| Shared ranking | 0.078820 (8) | 0.010418 (8) | 0.502705 (11) | 0.658196 | 0.460339 |
| Ranking with a residual | 0.074071 (6) | 0.012208 (9) | 0.528190 (11) | 0.685737 | 0.461436 |
| Ranking with a directional correction | 0.078598 (8) | 0.011559 (10) | 0.521889 (12) | 0.678948 | 0.465099 |
| Switch with 160 ms replanning | 0.067883 (5) | 0.000936 (5) | 0.493036 (10) | 0.636573 | 0.440567 |
| Switch with 800 ms replanning | 0.067997 (4) | 0.005485 (8) | 0.515243 (11) | 0.669107 | 0.435962 |

## Paired differences for the three primary methods

The difference is candidate minus Original. Each interval comes from 20,000 paired bootstrap resamples of whole training fits. A pooled positive effect can still fail one or both timing checks.

| Method | Measure | Change | 95% interval | Positive | Negative |
| --- | --- | ---: | ---: | ---: | ---: |
| Switch by value | main | +0.000437 | -0.006133 to +0.006679 | 9 | 3 |
| Switch by value | delayed | -0.004062 | -0.013116 to +0.003947 | 6 | 6 |
| Switch by value | both | -0.001813 | -0.006988 to +0.003318 | 5 | 7 |
| Switch by value | reversal | +0.039199 | +0.020233 to +0.059272 | 11 | 1 |
| Switch by value | ring | +0.006678 | -0.008252 to +0.021789 | 7 | 5 |
| Switch by value | feedback | +0.005400 | -0.009631 to +0.021396 | 5 | 7 |
| Switch by value | moving | +0.016933 | -0.005295 to +0.039923 | 8 | 4 |
| Switch by value | late | +0.001438 | -0.020285 to +0.023344 | 6 | 6 |
| Switch by value | tanks_after | -0.006338 | -0.022372 to +0.008458 | 5 | 7 |
| Sequence by value | main | -0.001067 | -0.004511 to +0.002130 | 4 | 5 |
| Sequence by value | delayed | +0.001726 | -0.000753 to +0.004865 | 3 | 3 |
| Sequence by value | both | +0.000330 | -0.001253 to +0.002821 | 3 | 7 |
| Sequence by value | reversal | +0.008862 | +0.001052 to +0.019253 | 6 | 3 |
| Sequence by value | ring | +0.003807 | +0.000004 to +0.010366 | 5 | 3 |
| Sequence by value | feedback | +0.003744 | -0.000401 to +0.010498 | 6 | 6 |
| Sequence by value | moving | -0.003418 | -0.008323 to +0.000892 | 1 | 4 |
| Sequence by value | late | -0.002806 | -0.007668 to +0.000172 | 1 | 6 |
| Sequence by value | tanks_after | +0.000371 | -0.000551 to +0.001466 | 3 | 1 |
| Relative ranking | main | +0.005686 | +0.000580 to +0.010949 | 6 | 6 |
| Relative ranking | delayed | +0.004881 | -0.003460 to +0.013110 | 7 | 5 |
| Relative ranking | both | +0.005283 | +0.001322 to +0.008626 | 11 | 1 |
| Relative ranking | reversal | +0.067315 | +0.049047 to +0.084135 | 12 | 0 |
| Relative ranking | ring | +0.046130 | +0.030652 to +0.063121 | 12 | 0 |
| Relative ranking | feedback | +0.045736 | +0.026963 to +0.067286 | 11 | 1 |
| Relative ranking | moving | +0.035531 | +0.015059 to +0.057790 | 10 | 2 |
| Relative ranking | late | -0.000716 | -0.019354 to +0.017608 | 7 | 5 |
| Relative ranking | tanks_after | -0.015139 | -0.032484 to +0.003305 | 4 | 8 |

## Reliability

The three counts are ordinary drone crashes, pole falls and quad crashes over 96 visits apiece. Each visit can include multiple resets. The decision requires a positive mean and at least ten paired wins at both ordinary timing and 40 ms. A consistent loss on a protected measure or any increase in these three counts vetoes it. A pass would still require a direct test against the installed default.

| Controller | Drone | Pole | Quad | Consistent losses | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1170 | 1006 | 989 | — | Reference |
| Prior only | 1196 | 1126 | 896 | arm, cartpole, ring, feedback, reversal, moving, moving benefit, late | No |
| Fit cross | 1190 | 1009 | 983 | tray, crane | No |
| Fixed blend | 1175 | 997 | 989 | — | No |
| Recent error | 1184 | 1002 | 942 | arm, feedback | No |
| Extended fixed blend | 1172 | 1023 | 984 | tray, ring, feedback | No |
| Switch by value | 1184 | 1022 | 975 | — | No |
| Switch by wins | 1159 | 993 | 911 | — | No |
| Switch without history | 1173 | 1053 | 977 | cartpole | No |
| Sequence by value | 1169 | 1009 | 988 | — | No |
| Unordered sequence by value | 1170 | 1012 | 989 | — | No |
| Sequence by error | 1168 | 1017 | 985 | — | No |
| Sequence by margin | 1164 | 1018 | 970 | — | No |
| Unordered sequence by margin | 1170 | 1001 | 963 | — | No |
| Shared reward differences | 1180 | 985 | 972 | — | No |
| Per-command reward differences | 1174 | 967 | 970 | — | No |
| Relative ranking | 1181 | 1009 | 964 | — | No |
| Shared ranking | 1182 | 979 | 966 | — | No |
| Ranking with a residual | 1169 | 985 | 962 | — | No |
| Ranking with a directional correction | 1163 | 977 | 924 | tray | No |
| Switch with 160 ms replanning | 1173 | 1036 | 979 | — | No |
| Switch with 800 ms replanning | 1170 | 1037 | 959 | — | No |

## All bodies

Each cell shows ordinary reward followed by reward at 40 ms. See the [complete compressed results](data/results.json.gz) for all variants and the individual fit differences.

| Body | Original | Prior only | Fit cross | Switch by value | Sequence by value | Relative ranking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| polar | 0.653153 / 0.406901 | 0.731320 / 0.506207 | 0.637381 / 0.396613 | 0.657356 / 0.412333 | 0.653906 / 0.407715 | 0.661261 / 0.412670 |
| arm | 0.152959 / 0.143245 | -0.227672 / -0.013012 | 0.211365 / 0.178891 | 0.146325 / 0.099042 | 0.145563 / 0.145090 | 0.175703 / 0.141282 |
| raw_drone | -0.859003 / -0.855394 | -0.862720 / -0.857815 | -0.860218 / -0.855626 | -0.858102 / -0.854371 | -0.858642 / -0.855394 | -0.860053 / -0.853302 |
| cartpole | -0.080609 / -0.200208 | -0.206641 / -0.164241 | -0.084317 / -0.227943 | -0.089191 / -0.210386 | -0.083636 / -0.191164 | -0.078851 / -0.147591 |
| tracker | 0.662168 / 0.620522 | 0.705790 / 0.647159 | 0.661738 / 0.624601 | 0.666286 / 0.620405 | 0.662596 / 0.620825 | 0.665784 / 0.617102 |
| quad | -0.526568 / -0.523779 | -0.472197 / -0.494008 | -0.510133 / -0.529985 | -0.515813 / -0.524786 | -0.524797 / -0.524077 | -0.517501 / -0.522476 |
| rover | 0.489492 / 0.434589 | 0.536938 / 0.478928 | 0.402765 / 0.358727 | 0.487791 / 0.455202 | 0.489135 / 0.434964 | 0.485050 / 0.412355 |
| tray | -0.724528 / -0.830767 | -0.661345 / -0.740746 | -0.832578 / -0.872824 | -0.718664 / -0.809233 | -0.721264 / -0.830624 | -0.724066 / -0.828894 |
| crane | -0.781659 / -0.792186 | -0.765635 / -0.824043 | -0.854874 / -0.862257 | -0.788934 / -0.809855 | -0.780864 / -0.793366 | -0.792603 / -0.797545 |
| tanks | 0.681633 / 0.663536 | 0.728079 / 0.708010 | 0.676505 / 0.664615 | 0.680750 / 0.667444 | 0.681818 / 0.663236 | 0.674632 / 0.671914 |
| wheel | -0.613319 / -0.605720 | -0.517219 / -0.563567 | -0.581491 / -0.619013 | -0.582620 / -0.586641 | -0.615618 / -0.605645 | -0.601249 / -0.582890 |

## Additional delays and recovery

Long delay is 60 ms from the beginning. New delay is mean reward over the second half after adding 60 ms at ten seconds. Early and late are intervention windows in the motor-switch tests. Tanks after measures the connected tanks after their goal changes.

| Method | Long delay | New delay | Early | Late | Tanks after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | -0.109271 | -0.039164 | 0.278009 | 0.482517 | 0.580129 |
| Prior only | -0.092014 | -0.023335 | 0.246116 | 0.395026 | 0.618579 |
| Fit cross | -0.118786 | -0.047486 | 0.277708 | 0.476766 | 0.567806 |
| Fixed blend | -0.110741 | -0.037228 | 0.284666 | 0.486258 | 0.577614 |
| Recent error | -0.097866 | -0.014887 | 0.279918 | 0.473737 | 0.589346 |
| Extended fixed blend | -0.122562 | -0.049553 | 0.259158 | 0.447988 | 0.573881 |
| Switch by value | -0.107992 | -0.034736 | 0.287596 | 0.483955 | 0.573791 |
| Switch by wins | -0.096041 | -0.028498 | 0.279176 | 0.479928 | 0.586419 |
| Switch without history | -0.115286 | -0.035582 | 0.288785 | 0.482577 | 0.586096 |
| Sequence by value | -0.109302 | -0.040163 | 0.275828 | 0.479710 | 0.580500 |
| Unordered sequence by value | -0.109747 | -0.039197 | 0.278496 | 0.482244 | 0.579918 |
| Sequence by error | -0.107063 | -0.037946 | 0.275232 | 0.480089 | 0.572369 |
| Sequence by margin | -0.093558 | -0.030304 | 0.284736 | 0.480990 | 0.588160 |
| Unordered sequence by margin | -0.097110 | -0.019936 | 0.277043 | 0.490537 | 0.570140 |
| Shared reward differences | -0.103041 | -0.030005 | 0.286069 | 0.485215 | 0.582370 |
| Per-command reward differences | -0.101917 | -0.025642 | 0.297672 | 0.488410 | 0.582689 |
| Relative ranking | -0.094559 | -0.022635 | 0.285410 | 0.481801 | 0.564990 |
| Shared ranking | -0.101564 | -0.031312 | 0.292530 | 0.480920 | 0.582171 |
| Ranking with a residual | -0.108037 | -0.026894 | 0.260869 | 0.469964 | 0.592333 |
| Ranking with a directional correction | -0.106281 | -0.021151 | 0.269151 | 0.476995 | 0.562387 |
| Switch with 160 ms replanning | -0.113098 | -0.033435 | 0.270647 | 0.485420 | 0.577933 |
| Switch with 800 ms replanning | -0.095599 | -0.032575 | 0.288004 | 0.478770 | 0.586359 |

## Failures under delays

Counts are drone, pole and quad in that order. Each cell covers the same 96 starts per mechanism. Only ordinary counts enter the predefined failure veto.

| Method | 40 ms | 60 ms | New 60 ms |
| --- | ---: | ---: | ---: |
| Original | 1178 / 1118 / 997 | 1188 / 1144 / 999 | 1174 / 1032 / 987 |
| Prior only | 1183 / 1091 / 933 | 1200 / 1120 / 945 | 1198 / 1080 / 919 |
| Fit cross | 1190 / 1153 / 999 | 1208 / 1172 / 1012 | 1208 / 1032 / 982 |
| Fixed blend | 1174 / 1118 / 998 | 1188 / 1147 / 1000 | 1175 / 1019 / 988 |
| Recent error | 1186 / 1062 / 976 | 1178 / 1095 / 977 | 1194 / 1017 / 953 |
| Extended fixed blend | 1177 / 1122 / 1003 | 1187 / 1143 / 1002 | 1195 / 1022 / 992 |
| Switch by value | 1172 / 1135 / 996 | 1179 / 1142 / 1011 | 1194 / 1025 / 985 |
| Switch by wins | 1173 / 1053 / 965 | 1193 / 1114 / 973 | 1174 / 980 / 932 |
| Switch without history | 1190 / 1136 / 1004 | 1177 / 1170 / 1013 | 1181 / 1057 / 981 |
| Sequence by value | 1179 / 1110 / 1000 | 1189 / 1141 / 998 | 1173 / 1029 / 988 |
| Unordered sequence by value | 1179 / 1120 / 997 | 1188 / 1144 / 1000 | 1173 / 1031 / 987 |
| Sequence by error | 1175 / 1114 / 1007 | 1190 / 1149 / 1008 | 1179 / 1036 / 986 |
| Sequence by margin | 1178 / 1086 / 999 | 1184 / 1131 / 1010 | 1177 / 1012 / 972 |
| Unordered sequence by margin | 1177 / 1080 / 1005 | 1182 / 1092 / 1011 | 1184 / 1027 / 969 |
| Shared reward differences | 1177 / 1078 / 1003 | 1198 / 1111 / 1004 | 1183 / 991 / 980 |
| Per-command reward differences | 1170 / 1063 / 1004 | 1193 / 1098 / 1004 | 1187 / 997 / 972 |
| Relative ranking | 1172 / 1076 / 986 | 1185 / 1091 / 991 | 1188 / 988 / 973 |
| Shared ranking | 1168 / 1065 / 1000 | 1192 / 1106 / 994 | 1189 / 995 / 970 |
| Ranking with a residual | 1169 / 1092 / 979 | 1181 / 1127 / 996 | 1185 / 995 / 968 |
| Ranking with a directional correction | 1164 / 1061 / 960 | 1191 / 1092 / 963 | 1172 / 971 / 936 |
| Switch with 160 ms replanning | 1181 / 1132 / 1005 | 1187 / 1142 / 1006 | 1180 / 1045 / 980 |
| Switch with 800 ms replanning | 1179 / 1075 / 990 | 1185 / 1132 / 986 | 1183 / 1042 / 970 |

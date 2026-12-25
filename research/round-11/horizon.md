# Do longer consequences or more flexible scores help in driving?

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

[Follow-up plan](horizon-plan.md) · [Selector test](selection.md) · [Raw measurements](data/followup.npz)

**Measuring what happens after a command ends gave the strongest improvement.** Release beat the original training target in 11 of 12 blocks for Direct and all 12 for Hybrid. The largest gains came with delayed motors. Both methods remained behind Rank on average. The residual scorer gave no reliable gain over any original method.

Holding the same command for the whole training measurement also helped. Direct improved in ten blocks and Hybrid in nine against their original short targets. Both used near-limit proposals less often than Release yet scored lower on average. The results leave room for a mechanism beyond simply reducing motor strength.

This exploratory test uses the same frozen backbones with 96 new starts per body (230000–230095). Each of the 12 policies drives independently for 20 seconds on all 11 bodies under 0 and 40 ms delay. These are separate runs from the primary study. A win here cannot change the original test.

## What changed in training?

Hold and Release train the same generators on 640 ms outcomes. The first 160 ms, all commands, feedback histories and label values for those first two intervals were verified against all 25,559,040 original alternatives. Hold repeats the command for six more intervals. Release applies zero over those six. The residual variant uses a single 817-weight scorer in place of the ordinary 801-weight blend, trained on regular menus. For refinement and hybrid this also changes the initial probe scores.

## Driving for 20 seconds

The first comparison uses Rank on the same new starts. The second compares the modification with the corresponding original method on those starts. All intervals are paired across 12 fits. The many comparisons are exploratory.

| Method | Score | vs Rank | 95% interval | Wins | vs original method | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.034826 | +0.000000 | [+0.000000, +0.000000] | 0/12 | — | — | — |
| Direct | −0.001965 | −0.036791 | [−0.047284, −0.026017] | 1/12 | — | — | — |
| Refinement | 0.034271 | −0.000555 | [−0.007390, +0.005249] | 8/12 | — | — | — |
| Hybrid | 0.006412 | −0.028414 | [−0.035329, −0.022726] | 0/12 | — | — | — |
| Rank + residual | 0.030887 | −0.003939 | [−0.009966, +0.002091] | 5/12 | −0.003939 | [−0.009966, +0.002091] | 5/12 |
| Direct + residual | −0.006568 | −0.041394 | [−0.056402, −0.028195] | 0/12 | −0.004603 | [−0.012488, +0.002714] | 6/12 |
| Refinement + residual | 0.028631 | −0.006195 | [−0.012580, −0.000198] | 4/12 | −0.005639 | [−0.012109, −0.000246] | 3/12 |
| Hybrid + residual | 0.007168 | −0.027658 | [−0.036183, −0.019230] | 0/12 | +0.000756 | [−0.004881, +0.006365] | 6/12 |
| Direct + hold | 0.013004 | −0.021822 | [−0.032996, −0.011167] | 2/12 | +0.014969 | [+0.002800, +0.027059] | 10/12 |
| Hybrid + hold | 0.027498 | −0.007328 | [−0.017317, +0.002189] | 5/12 | +0.021086 | [+0.012448, +0.028674] | 9/12 |
| Direct + release | 0.023117 | −0.011709 | [−0.020154, −0.003282] | 4/12 | +0.025082 | [+0.013149, +0.035884] | 11/12 |
| Hybrid + release | 0.030928 | −0.003899 | [−0.011401, +0.003588] | 4/12 | +0.024515 | [+0.017620, +0.031157] | 12/12 |

## Did the same change help at both delays?

These differences compare each new version with its corresponding short-target method using the original Rank scorer. Training Direct on repeated commands reduced average reward with ordinary motors. The gain at 40 ms was large enough to lift its combined score.

| Method | 0 ms | 95% interval | Wins | 40 ms | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank + residual | −0.009106 | [−0.017506, −0.000316] | 2/12 | +0.001227 | [−0.007426, +0.009932] | 7/12 |
| Direct + residual | −0.004787 | [−0.014021, +0.003223] | 5/12 | −0.004419 | [−0.019227, +0.007914] | 7/12 |
| Refinement + residual | −0.008455 | [−0.015049, −0.001800] | 3/12 | −0.002824 | [−0.015319, +0.008575] | 5/12 |
| Hybrid + residual | −0.000997 | [−0.006192, +0.004458] | 5/12 | +0.002509 | [−0.005424, +0.010521] | 6/12 |
| Direct + hold | −0.005602 | [−0.020073, +0.008373] | 5/12 | +0.035540 | [+0.019229, +0.052096] | 10/12 |
| Hybrid + hold | +0.003169 | [−0.007158, +0.012830] | 7/12 | +0.039003 | [+0.030190, +0.047247] | 12/12 |
| Direct + release | +0.002445 | [−0.012417, +0.017929] | 6/12 | +0.047719 | [+0.032876, +0.060378] | 11/12 |
| Hybrid + release | +0.009167 | [+0.000068, +0.018129] | 8/12 | +0.039864 | [+0.030922, +0.047466] | 12/12 |

## Do proposed and issued commands change?

Limit is the share of additional coordinates within 1% of the motor limit. Extra counts winners outside the nine initial probes. Power is the mean square of the issued coordinates. These average the main bodies and both timings. The last three columns are changes from Rank.

| Method | Limit | Extra | Power | 0 ms | 40 ms | Transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.5% | 57.0% | 0.3820 | +0.000000 | +0.000000 | +0.000000 |
| Direct | 64.9% | 64.2% | 0.6534 | −0.022004 | −0.051579 | −0.000040 |
| Refinement | 2.0% | 78.2% | 0.4820 | −0.002135 | +0.001024 | −0.001266 |
| Hybrid | 60.3% | 59.8% | 0.6057 | −0.016280 | −0.040548 | +0.011414 |
| Rank + residual | 0.5% | 57.1% | 0.3813 | −0.009106 | +0.001227 | −0.006714 |
| Direct + residual | 64.9% | 64.2% | 0.6531 | −0.026791 | −0.055998 | +0.003770 |
| Refinement + residual | 2.0% | 77.8% | 0.4802 | −0.010590 | −0.001800 | −0.002070 |
| Hybrid + residual | 60.1% | 58.8% | 0.5985 | −0.017277 | −0.038039 | +0.001801 |
| Direct + hold | 10.5% | 38.3% | 0.4437 | −0.027605 | −0.016039 | −0.003530 |
| Hybrid + hold | 13.8% | 46.5% | 0.4534 | −0.013111 | −0.001545 | +0.000437 |
| Direct + release | 24.5% | 48.1% | 0.5014 | −0.019559 | −0.003859 | −0.005534 |
| Hybrid + release | 25.0% | 53.5% | 0.5025 | −0.007113 | −0.000684 | −0.003031 |

## Ordinary failures over 96 starts

| Method | Drone | Pole | Quad |
| --- | ---: | ---: | ---: |
| Rank | 1176 | 1006 | 947 |
| Direct | 1235 | 1013 | 1024 |
| Refinement | 1211 | 999 | 973 |
| Hybrid | 1218 | 971 | 1004 |
| Rank + residual | 1171 | 1012 | 955 |
| Direct + residual | 1248 | 1013 | 1038 |
| Refinement + residual | 1200 | 1010 | 976 |
| Hybrid + residual | 1223 | 979 | 1004 |
| Direct + hold | 1211 | 1030 | 994 |
| Hybrid + hold | 1209 | 1015 | 991 |
| Direct + release | 1217 | 1033 | 1010 |
| Hybrid + release | 1225 | 990 | 997 |

## Changes from each method’s original version

Column order within residual is Rank, Direct, Refinement and Hybrid. Each longer-target pair is Direct then Hybrid. Changes average both delays.

| Body | Residual R | Residual D | Residual F | Residual H | Hold D | Hold H | Release D | Release H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | −0.016335 | −0.009672 | −0.005334 | −0.008647 | +0.109807 | +0.091723 | +0.094547 | +0.085187 |
| Reaching arm | +0.004824 | −0.001930 | +0.010681 | +0.001763 | −0.003442 | +0.045881 | +0.031073 | +0.040599 |
| Drone | −0.000185 | −0.000974 | −0.001659 | +0.001720 | +0.001193 | +0.004990 | +0.001879 | +0.002402 |
| Cart and pole | −0.015925 | −0.011706 | −0.018465 | −0.008249 | +0.010459 | −0.011968 | +0.020339 | +0.007799 |
| Tracker | −0.009482 | +0.004253 | −0.008767 | +0.003342 | −0.011758 | +0.001131 | −0.003530 | +0.006245 |
| Quadcopter | −0.002619 | −0.008719 | −0.000345 | +0.000403 | +0.010808 | +0.004072 | +0.001435 | +0.007072 |
| Rover | +0.012146 | −0.003476 | −0.015586 | +0.014957 | −0.012282 | +0.011773 | +0.029830 | +0.022304 |
| Tilting tray | −0.008038 | −0.015097 | −0.020212 | −0.018295 | −0.002228 | −0.007996 | +0.004867 | −0.016090 |
| Overhead crane | −0.003423 | +0.026369 | +0.016607 | +0.006060 | +0.000751 | +0.005829 | +0.005478 | +0.002225 |
| Connected tanks | −0.002350 | −0.006575 | −0.001477 | +0.003003 | +0.003208 | +0.001752 | −0.000906 | −0.000167 |
| Wheel | −0.013044 | +0.010542 | +0.001864 | −0.029218 | −0.015693 | −0.043494 | −0.031416 | −0.043746 |

## How much did the two arms matter?

We checked this after seeing the large changes on the telescoping arm. Each column removes one arm and compares the modified method with its original version on the remaining six main bodies. Removing the telescoping arm erases the average gain for Direct with Hold. Both Release variants retain positive average changes after removing either arm.

| Method | Without telescoping arm | 95% interval | Wins | Without reaching arm | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank + residual | −0.001873 | [−0.009297, +0.005844] | 5/12 | −0.005400 | [−0.011724, +0.001111] | 4/12 |
| Direct + residual | −0.003759 | [−0.012032, +0.004036] | 5/12 | −0.005049 | [−0.011656, +0.001364] | 5/12 |
| Refinement + residual | −0.005690 | [−0.013709, +0.000985] | 5/12 | −0.008359 | [−0.013014, −0.004393] | 1/12 |
| Hybrid + residual | +0.002323 | [−0.003137, +0.007799] | 6/12 | +0.000588 | [−0.006874, +0.007900] | 7/12 |
| Direct + hold | −0.000837 | [−0.013469, +0.010831] | 5/12 | +0.018038 | [+0.006849, +0.028886] | 9/12 |
| Hybrid + hold | +0.009313 | [+0.000183, +0.017750] | 8/12 | +0.016954 | [+0.008470, +0.025020] | 10/12 |
| Direct + release | +0.013504 | [+0.003238, +0.023722] | 7/12 | +0.024083 | [+0.012247, +0.035092] | 11/12 |
| Hybrid + release | +0.014404 | [+0.007977, +0.020828] | 10/12 | +0.021835 | [+0.013564, +0.028894] | 10/12 |

All controllers still estimate two-step consequences and act again after 80 ms. A longer label does not give the model a longer live planning horizon. Changes in motor usage and return are measured together. This does not isolate a causal effect of motor strength. [Watch the four longer targets against their short versions](live.md).

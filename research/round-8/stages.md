# Learn physics first or learn everything together?

**Physics first did not pass the comparison with Restart.**
This is the [separately specified test](stages-protocol.md) using
the same small attention network and All pairs training
as the [fresh study](fresh.md). No model was selected on these starts.

Physics first and Restart both take 8,192 updates. In both, we
save the first 4,096 updates, reload the learned parameters and
start a new optimizer. Only Physics first withholds absolute
positions and rewards during the first half. All parameters can
learn in the second half. Each phase predicts 80 and 160 ms ahead.

Joint uses the full loss throughout with no restart. Cold gets only
the second half from scratch. Physics then zero reloads the same
motion checkpoint but compares the alternatives against zero drive.
All four follow the same order of batches in the second half.

Equal update counts took different amounts of GPU time. The median
training time across twelve seeds was 11.00 seconds for Physics first,
12.41 for Restart and 6.21 for Cold. Each duration includes
all updates in that schedule. Data generation, setup, saving and
evaluation are excluded. Timing plays no part in selection.

## Gains from physics first

Each row subtracts one reference from Physics first. Fits ahead
counts training seeds out of twelve. Failure changes are ordinary
planar crashes, cart falls and quad crashes. A positive count is worse.
The first row is the primary comparison. Other rows are descriptive.

| Reference | Ordinary | Fits ahead | 40 ms | Fits ahead | Extra failures | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Restart | -0.00453 | 4 | -0.01108 | 4 | -13 / -58 / -12 | No |
| Joint | -0.00560 | 6 | -0.00810 | 4 | -4 / -44 / -7 | No |
| Cold | +0.00332 | 5 | +0.03396 | 11 | -9 / -34 / 8 | No |
| Physics then zero | +0.00303 | 6 | +0.00226 | 7 | 5 / -16 / -1 | No |
| Same menus vs zero | -0.00516 | 7 | -0.00702 | 4 | -11 / -55 / 5 | No |
| Original training | -0.00864 | 4 | -0.02041 | 3 | 23 / -47 / -18 | No |
| Adaptive 8/16 (CPU) | +0.01037 | 10 | +0.07234 | 12 | 12 / -27 / 1 | No |
| Fixed 8 (CPU) | +0.02188 | 10 | +0.07377 | 12 | -16 / -38 / 10 | No |

The decision below concerns the comparison with Restart only.
The experiment does not authorize replacing any deployed model.

## How much does each body contribute?

This descriptive check compares with Cold at 40 ms.
We added it after seeing the differences across bodies.
Each row omits one body and recomputes the mean reward change
on the other six. Intervals resample the twelve training pairs.
The decision still uses all seven bodies.

| Omitted body | Change on this body | Mean on the other six | 95% interval | Fits ahead |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.18742 | +0.00838 | [-0.00355, +0.02011] | 8 |
| Reaching arm | -0.00214 | +0.03998 | [+0.02815, +0.05151] | 12 |
| Planar drone | -0.00111 | +0.03981 | [+0.02641, +0.05405] | 11 |
| Cart and pole | +0.00922 | +0.03808 | [+0.02521, +0.05144] | 11 |
| Tracker | +0.03230 | +0.03424 | [+0.02114, +0.04837] | 11 |
| Quadcopter | -0.00491 | +0.04044 | [+0.02705, +0.05422] | 11 |
| Rover | +0.01694 | +0.03680 | [+0.02713, +0.04697] | 12 |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — Telescoping arm, Tracker, Ring, Ring feedback benefit, Motor reversal, last 10 s
- Increased ordinary failures — none
- Pass against Restart — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Physics first | +0.0675 | -0.7254 | -0.8107 | +0.6621 | -0.5477 | 1186 | 948 | 974 |
| Ordinary | Restart | +0.0721 | -0.7442 | -0.8333 | +0.6772 | -0.6008 | 1199 | 1006 | 986 |
| Ordinary | Joint | +0.0731 | -0.7405 | -0.8304 | +0.6714 | -0.5984 | 1190 | 992 | 981 |
| Ordinary | Cold | +0.0642 | -0.7837 | -0.8407 | +0.6744 | -0.5462 | 1195 | 982 | 966 |
| Ordinary | Physics then zero | +0.0645 | -0.7263 | -0.8211 | +0.6743 | -0.5855 | 1181 | 964 | 975 |
| Ordinary | Same menus vs zero | +0.0727 | -0.7586 | -0.8432 | +0.6751 | -0.5702 | 1197 | 1003 | 969 |
| Ordinary | Original training | +0.0762 | -0.7243 | -0.8323 | +0.6777 | -0.6190 | 1163 | 995 | 992 |
| Ordinary | Adaptive 8/16 (CPU) | +0.0572 | -0.8304 | -0.7904 | +0.6750 | -0.5670 | 1174 | 975 | 973 |
| Ordinary | Fixed 8 (CPU) | +0.0457 | -0.8285 | -0.7915 | +0.6672 | -0.5556 | 1202 | 986 | 964 |
| Ordinary | No drive | -0.5574 | -0.7706 | -0.7909 | -0.1905 | -0.6166 | 864 | 1024 | 672 |
| 40 ms delay | Physics first | -0.0230 | -0.8189 | -0.7839 | +0.6462 | -0.6145 | 1198 | 1116 | 995 |
| 40 ms delay | Restart | -0.0119 | -0.8428 | -0.8299 | +0.6557 | -0.5947 | 1193 | 1117 | 1001 |
| 40 ms delay | Joint | -0.0149 | -0.8385 | -0.8131 | +0.6567 | -0.5923 | 1175 | 1122 | 994 |
| 40 ms delay | Cold | -0.0569 | -0.8561 | -0.7800 | +0.6550 | -0.5794 | 1168 | 1121 | 991 |
| 40 ms delay | Physics then zero | -0.0252 | -0.8309 | -0.8154 | +0.6575 | -0.5879 | 1190 | 1112 | 1007 |
| 40 ms delay | Same menus vs zero | -0.0160 | -0.8299 | -0.8060 | +0.6633 | -0.5788 | 1191 | 1126 | 1003 |
| 40 ms delay | Original training | -0.0026 | -0.8369 | -0.8308 | +0.6722 | -0.5962 | 1192 | 1127 | 1015 |
| 40 ms delay | Adaptive 8/16 (CPU) | -0.0953 | -0.8847 | -0.6766 | +0.6355 | -0.6067 | 1176 | 1102 | 1009 |
| 40 ms delay | Fixed 8 (CPU) | -0.0967 | -0.8872 | -0.6879 | +0.6314 | -0.5842 | 1183 | 1081 | 1000 |
| 60 ms delay | Physics first | -0.1236 | -0.8862 | -0.7136 | +0.6275 | -0.6702 | 1206 | 1139 | 1011 |
| 60 ms delay | Restart | -0.1360 | -0.8965 | -0.7261 | +0.6383 | -0.6602 | 1201 | 1171 | 1005 |
| 60 ms delay | Joint | -0.1301 | -0.8969 | -0.7269 | +0.6396 | -0.6494 | 1195 | 1168 | 1010 |
| 60 ms delay | Cold | -0.1819 | -0.9157 | -0.6395 | +0.6259 | -0.6705 | 1196 | 1151 | 1002 |
| 60 ms delay | Physics then zero | -0.1351 | -0.8887 | -0.7081 | +0.6426 | -0.6668 | 1193 | 1152 | 1012 |
| 60 ms delay | Same menus vs zero | -0.1376 | -0.9033 | -0.7257 | +0.6288 | -0.6651 | 1208 | 1173 | 1003 |
| 60 ms delay | Original training | -0.1244 | -0.9062 | -0.7584 | +0.6491 | -0.6589 | 1189 | 1159 | 1027 |
| 60 ms delay | Adaptive 8/16 (CPU) | -0.2092 | -0.9355 | -0.5803 | +0.5991 | -0.6424 | 1179 | 1145 | 1027 |
| 60 ms delay | Fixed 8 (CPU) | -0.2207 | -0.9289 | -0.5703 | +0.5989 | -0.6186 | 1187 | 1143 | 1003 |
| 60 ms begins halfway | Physics first | -0.0609 | -0.8014 | -0.7442 | +0.5103 | -0.9117 | 1203 | 979 | 981 |
| 60 ms begins halfway | Restart | -0.0433 | -0.8179 | -0.7429 | +0.5355 | -0.9332 | 1190 | 1016 | 981 |
| 60 ms begins halfway | Joint | -0.0475 | -0.8333 | -0.7519 | +0.5212 | -0.9502 | 1195 | 1024 | 987 |
| 60 ms begins halfway | Cold | -0.0802 | -0.8711 | -0.6902 | +0.5141 | -0.9204 | 1194 | 1001 | 979 |
| 60 ms begins halfway | Physics then zero | -0.0517 | -0.8046 | -0.7377 | +0.5338 | -0.9459 | 1206 | 996 | 981 |
| 60 ms begins halfway | Same menus vs zero | -0.0503 | -0.8432 | -0.7428 | +0.5358 | -0.9300 | 1201 | 1009 | 967 |
| 60 ms begins halfway | Original training | -0.0355 | -0.8145 | -0.7499 | +0.5373 | -0.9547 | 1175 | 1020 | 995 |
| 60 ms begins halfway | Adaptive 8/16 (CPU) | -0.1367 | -0.9186 | -0.6104 | +0.5102 | -0.9190 | 1184 | 1017 | 970 |
| 60 ms begins halfway | Fixed 8 (CPU) | -0.1345 | -0.9186 | -0.5929 | +0.5090 | -0.8943 | 1190 | 1010 | 985 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Physics first against restart

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0721 | -0.0045 | [-0.0142, +0.0046] | 309/672 | 4/12 |
| Telescoping arm | +0.6122 | +0.6364 | -0.0242 | [-0.0438, +0.0000] | 41/96 | 1/12 |
| Reaching arm | +0.1084 | +0.1473 | -0.0389 | [-0.0801, +0.0015] | 34/96 | 4/12 |
| Planar drone | -0.8572 | -0.8561 | -0.0011 | [-0.0044, +0.0024] | 48/96 | 5/12 |
| Cart and pole | -0.0166 | -0.0824 | +0.0658 | [+0.0141, +0.1176] | 61/96 | 9/12 |
| Tracker | +0.6346 | +0.6657 | -0.0311 | [-0.0395, -0.0227] | 28/96 | 0/12 |
| Quadcopter | -0.5130 | -0.5210 | +0.0080 | [-0.0057, +0.0201] | 53/96 | 9/12 |
| Rover | +0.5044 | +0.5146 | -0.0102 | [-0.0521, +0.0301] | 44/96 | 7/12 |
| Tilting tray | -0.7254 | -0.7442 | +0.0188 | [-0.0037, +0.0417] | 58/96 | 8/12 |
| Overhead crane | -0.8107 | -0.8333 | +0.0226 | [+0.0027, +0.0450] | 58/96 | 9/12 |
| Connected tanks | +0.6621 | +0.6772 | -0.0151 | [-0.0264, -0.0046] | 37/96 | 3/12 |
| Reaction wheel | -0.5477 | -0.6008 | +0.0531 | [+0.0096, +0.0905] | 66/96 | 10/12 |
| Center | +0.8218 | +0.8412 | -0.0195 | [-0.0363, -0.0060] | 148/384 | 2/12 |
| Ring | +0.5163 | +0.5731 | -0.0568 | [-0.0691, -0.0437] | 124/384 | 0/12 |
| After reversal | +0.2913 | +0.3292 | -0.0379 | [-0.0689, -0.0049] | 165/384 | 3/12 |
| Ring feedback benefit | +0.8557 | +0.9311 | -0.0754 | [-0.0936, -0.0580] | 122/384 | 0/12 |
| Moving goal | +0.3870 | +0.3971 | -0.0101 | [-0.0380, +0.0163] | 46/96 | 5/12 |
| Moving feedback benefit | +0.1167 | +0.1253 | -0.0086 | [-0.0351, +0.0158] | 44/96 | 6/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2818 | -0.0303 | [-0.0612, -0.0045] | 131/288 | 5/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4846 | -0.0249 | [-0.0465, -0.0048] | 122/288 | 2/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4782 | -0.0313 | [-0.0616, -0.0022] | 117/288 | 4/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5377 | -0.0314 | [-0.0508, -0.0100] | 126/288 | 3/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1963 | +0.0010 | [-0.0266, +0.0290] | 137/288 | 7/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0530 | +0.0065 | [-0.0159, +0.0284] | 148/288 | 8/12 |
| Telescoping arm, 40 ms delay | +0.3798 | +0.3933 | -0.0136 | [-0.0395, +0.0099] | 41/96 | 6/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.1017 | -0.0422 | [-0.0754, -0.0132] | 37/96 | 2/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8538 | +0.0017 | [-0.0024, +0.0056] | 52/96 | 7/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.1864 | -0.0053 | [-0.0259, +0.0134] | 48/96 | 7/12 |
| Tracker, 40 ms delay | +0.5505 | +0.5820 | -0.0315 | [-0.0433, -0.0206] | 28/96 | 0/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5184 | -0.0136 | [-0.0251, +0.0001] | 40/96 | 2/12 |
| Rover, 40 ms delay | +0.4251 | +0.3982 | +0.0269 | [-0.0201, +0.0725] | 57/96 | 8/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8428 | +0.0239 | [+0.0106, +0.0374] | 60/96 | 10/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.8299 | +0.0461 | [+0.0184, +0.0738] | 60/96 | 9/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6557 | -0.0095 | [-0.0197, +0.0010] | 43/96 | 5/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5947 | -0.0198 | [-0.0452, +0.0042] | 48/96 | 3/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0119 | -0.0111 | [-0.0217, -0.0020] | 303/672 | 4/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.2600 | +0.0352 | [-0.0377, +0.1108] | 55/96 | 7/12 |
| Reaching arm, 60 ms delay | +0.0144 | -0.0217 | +0.0362 | [-0.0079, +0.0763] | 51/96 | 9/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8551 | -0.0022 | [-0.0070, +0.0025] | 47/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2494 | +0.0369 | [+0.0145, +0.0584] | 61/96 | 10/12 |
| Tracker, 60 ms delay | +0.5453 | +0.5497 | -0.0043 | [-0.0160, +0.0086] | 44/96 | 4/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5233 | -0.0068 | [-0.0157, +0.0024] | 42/96 | 4/12 |
| Rover, 60 ms delay | +0.3997 | +0.4078 | -0.0081 | [-0.0716, +0.0483] | 51/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.8965 | +0.0103 | [-0.0023, +0.0224] | 56/96 | 9/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.7261 | +0.0125 | [-0.0183, +0.0425] | 43/96 | 8/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.6383 | -0.0108 | [-0.0232, +0.0002] | 39/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6602 | -0.0100 | [-0.0324, +0.0097] | 48/96 | 7/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.1360 | +0.0124 | [-0.0043, +0.0298] | 351/672 | 9/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | +0.0232 | -0.0328 | [-0.1087, +0.0425] | 51/96 | 6/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | +0.0408 | -0.0531 | [-0.1004, -0.0021] | 33/96 | 4/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8361 | -0.0014 | [-0.0090, +0.0064] | 40/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.2983 | -0.0025 | [-0.0393, +0.0328] | 42/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.5572 | -0.0235 | [-0.0483, -0.0005] | 42/96 | 4/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5705 | +0.0071 | [-0.0087, +0.0226] | 54/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7804 | -0.0168 | [-0.0559, +0.0173] | 41/96 | 4/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.8179 | +0.0165 | [-0.0109, +0.0467] | 51/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.7429 | -0.0013 | [-0.0517, +0.0451] | 50/96 | 7/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5355 | -0.0252 | [-0.0421, -0.0089] | 35/96 | 2/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9332 | +0.0215 | [-0.0084, +0.0480] | 58/96 | 8/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.0433 | -0.0176 | [-0.0307, -0.0038] | 303/672 | 3/12 |
| Equal average, ordinary and 40 ms | +0.0223 | +0.0301 | -0.0078 | [-0.0140, -0.0012] | 294/672 | 3/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.1422 | -0.0108 | [-0.0264, +0.0042] | 341/672 | 5/12 |
| Tanks after target swap | +0.5442 | +0.5693 | -0.0251 | [-0.0453, -0.0057] | 36/96 | 3/12 |

## Physics first against joint

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0731 | -0.0056 | [-0.0158, +0.0040] | 306/672 | 6/12 |
| Telescoping arm | +0.6122 | +0.6317 | -0.0195 | [-0.0426, +0.0062] | 35/96 | 3/12 |
| Reaching arm | +0.1084 | +0.1547 | -0.0463 | [-0.0827, -0.0155] | 36/96 | 2/12 |
| Planar drone | -0.8572 | -0.8560 | -0.0012 | [-0.0035, +0.0010] | 47/96 | 5/12 |
| Cart and pole | -0.0166 | -0.0701 | +0.0535 | [-0.0053, +0.1066] | 62/96 | 9/12 |
| Tracker | +0.6346 | +0.6619 | -0.0273 | [-0.0360, -0.0168] | 25/96 | 1/12 |
| Quadcopter | -0.5130 | -0.5224 | +0.0093 | [-0.0001, +0.0211] | 54/96 | 7/12 |
| Rover | +0.5044 | +0.5123 | -0.0078 | [-0.0496, +0.0321] | 47/96 | 6/12 |
| Tilting tray | -0.7254 | -0.7405 | +0.0151 | [-0.0103, +0.0404] | 49/96 | 8/12 |
| Overhead crane | -0.8107 | -0.8304 | +0.0197 | [+0.0044, +0.0359] | 56/96 | 8/12 |
| Connected tanks | +0.6621 | +0.6714 | -0.0093 | [-0.0196, +0.0008] | 39/96 | 5/12 |
| Reaction wheel | -0.5477 | -0.5984 | +0.0506 | [+0.0107, +0.0849] | 58/96 | 9/12 |
| Center | +0.8218 | +0.8416 | -0.0198 | [-0.0374, -0.0059] | 163/384 | 3/12 |
| Ring | +0.5163 | +0.5565 | -0.0402 | [-0.0577, -0.0227] | 146/384 | 2/12 |
| After reversal | +0.2913 | +0.3315 | -0.0402 | [-0.0702, -0.0114] | 166/384 | 3/12 |
| Ring feedback benefit | +0.8557 | +0.9180 | -0.0623 | [-0.0821, -0.0443] | 146/384 | 0/12 |
| Moving goal | +0.3870 | +0.4114 | -0.0244 | [-0.0512, -0.0015] | 40/96 | 3/12 |
| Moving feedback benefit | +0.1167 | +0.1461 | -0.0294 | [-0.0557, -0.0076] | 36/96 | 2/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2768 | -0.0253 | [-0.0551, +0.0077] | 128/288 | 2/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4830 | -0.0233 | [-0.0486, -0.0007] | 112/288 | 2/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4796 | -0.0328 | [-0.0511, -0.0127] | 128/288 | 2/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5325 | -0.0263 | [-0.0423, -0.0121] | 117/288 | 2/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.2028 | +0.0075 | [-0.0232, +0.0387] | 136/288 | 7/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0495 | +0.0030 | [-0.0277, +0.0267] | 141/288 | 8/12 |
| Telescoping arm, 40 ms delay | +0.3798 | +0.4066 | -0.0269 | [-0.0626, +0.0080] | 37/96 | 4/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.0773 | -0.0178 | [-0.0376, +0.0036] | 36/96 | 2/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8518 | -0.0003 | [-0.0036, +0.0031] | 48/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.1947 | +0.0030 | [-0.0276, +0.0335] | 51/96 | 6/12 |
| Tracker, 40 ms delay | +0.5505 | +0.5889 | -0.0383 | [-0.0524, -0.0240] | 18/96 | 1/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5203 | -0.0117 | [-0.0240, +0.0004] | 38/96 | 5/12 |
| Rover, 40 ms delay | +0.4251 | +0.3898 | +0.0353 | [-0.0236, +0.1048] | 53/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8385 | +0.0196 | [+0.0034, +0.0355] | 58/96 | 9/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.8131 | +0.0292 | [+0.0020, +0.0546] | 62/96 | 9/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6567 | -0.0105 | [-0.0183, -0.0021] | 37/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5923 | -0.0221 | [-0.0485, +0.0013] | 46/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0149 | -0.0081 | [-0.0210, +0.0056] | 281/672 | 4/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.2390 | +0.0142 | [-0.0570, +0.0869] | 46/96 | 5/12 |
| Reaching arm, 60 ms delay | +0.0144 | -0.0291 | +0.0435 | [+0.0174, +0.0678] | 53/96 | 11/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8513 | -0.0059 | [-0.0101, -0.0028] | 39/96 | 1/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2506 | +0.0381 | [+0.0179, +0.0592] | 60/96 | 10/12 |
| Tracker, 60 ms delay | +0.5453 | +0.5415 | +0.0038 | [-0.0092, +0.0178] | 49/96 | 6/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5247 | -0.0055 | [-0.0163, +0.0053] | 45/96 | 5/12 |
| Rover, 60 ms delay | +0.3997 | +0.4423 | -0.0426 | [-0.1082, +0.0155] | 46/96 | 3/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.8969 | +0.0107 | [-0.0059, +0.0272] | 57/96 | 9/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.7269 | +0.0133 | [-0.0172, +0.0438] | 35/96 | 8/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.6396 | -0.0121 | [-0.0219, -0.0020] | 42/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6494 | -0.0208 | [-0.0423, -0.0021] | 43/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.1301 | +0.0065 | [-0.0070, +0.0198] | 338/672 | 7/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | +0.0118 | -0.0214 | [-0.1053, +0.0500] | 48/96 | 7/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | +0.0397 | -0.0520 | [-0.1032, -0.0053] | 33/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8368 | -0.0007 | [-0.0062, +0.0050] | 40/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.3224 | +0.0216 | [-0.0056, +0.0478] | 50/96 | 8/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.5615 | -0.0278 | [-0.0446, -0.0106] | 40/96 | 2/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5768 | +0.0133 | [-0.0011, +0.0284] | 54/96 | 7/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7901 | -0.0264 | [-0.0575, +0.0004] | 39/96 | 5/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.8333 | +0.0319 | [+0.0001, +0.0636] | 53/96 | 9/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.7519 | +0.0077 | [-0.0442, +0.0649] | 50/96 | 6/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5212 | -0.0109 | [-0.0321, +0.0113] | 44/96 | 4/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9502 | +0.0385 | [+0.0165, +0.0591] | 58/96 | 10/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.0475 | -0.0133 | [-0.0266, +0.0001] | 304/672 | 4/12 |
| Equal average, ordinary and 40 ms | +0.0223 | +0.0291 | -0.0068 | [-0.0173, +0.0035] | 285/672 | 4/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.1467 | -0.0062 | [-0.0208, +0.0075] | 323/672 | 4/12 |
| Tanks after target swap | +0.5442 | +0.5586 | -0.0144 | [-0.0322, +0.0036] | 40/96 | 5/12 |

## Physics first against cold

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0642 | +0.0033 | [-0.0102, +0.0180] | 327/672 | 5/12 |
| Telescoping arm | +0.6122 | +0.5933 | +0.0189 | [-0.0081, +0.0470] | 56/96 | 7/12 |
| Reaching arm | +0.1084 | +0.1101 | -0.0017 | [-0.0528, +0.0532] | 40/96 | 5/12 |
| Planar drone | -0.8572 | -0.8578 | +0.0006 | [-0.0034, +0.0049] | 46/96 | 5/12 |
| Cart and pole | -0.0166 | -0.0576 | +0.0410 | [-0.0098, +0.0893] | 53/96 | 8/12 |
| Tracker | +0.6346 | +0.6558 | -0.0212 | [-0.0349, -0.0085] | 36/96 | 2/12 |
| Quadcopter | -0.5130 | -0.5153 | +0.0022 | [-0.0110, +0.0162] | 46/96 | 5/12 |
| Rover | +0.5044 | +0.5211 | -0.0167 | [-0.0725, +0.0336] | 50/96 | 6/12 |
| Tilting tray | -0.7254 | -0.7837 | +0.0583 | [+0.0415, +0.0823] | 72/96 | 12/12 |
| Overhead crane | -0.8107 | -0.8407 | +0.0300 | [+0.0045, +0.0564] | 52/96 | 8/12 |
| Connected tanks | +0.6621 | +0.6744 | -0.0123 | [-0.0269, -0.0000] | 40/96 | 3/12 |
| Reaction wheel | -0.5477 | -0.5462 | -0.0015 | [-0.0411, +0.0369] | 49/96 | 7/12 |
| Center | +0.8218 | +0.8149 | +0.0069 | [-0.0054, +0.0206] | 210/384 | 8/12 |
| Ring | +0.5163 | +0.5026 | +0.0137 | [-0.0021, +0.0300] | 202/384 | 9/12 |
| After reversal | +0.2913 | +0.2833 | +0.0080 | [-0.0107, +0.0267] | 212/384 | 6/12 |
| Ring feedback benefit | +0.8557 | +0.8363 | +0.0194 | [-0.0025, +0.0435] | 207/384 | 8/12 |
| Moving goal | +0.3870 | +0.3887 | -0.0018 | [-0.0195, +0.0174] | 50/96 | 6/12 |
| Moving feedback benefit | +0.1167 | +0.1238 | -0.0071 | [-0.0230, +0.0113] | 50/96 | 4/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2766 | -0.0250 | [-0.0616, +0.0089] | 132/288 | 4/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4702 | -0.0105 | [-0.0368, +0.0156] | 141/288 | 5/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4636 | -0.0168 | [-0.0478, +0.0171] | 137/288 | 2/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5189 | -0.0127 | [-0.0379, +0.0152] | 130/288 | 4/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1871 | -0.0082 | [-0.0324, +0.0144] | 130/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0487 | +0.0021 | [-0.0182, +0.0213] | 135/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.3798 | +0.1923 | +0.1874 | [+0.1467, +0.2222] | 76/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.0616 | -0.0021 | [-0.0322, +0.0333] | 50/96 | 5/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8509 | -0.0011 | [-0.0037, +0.0016] | 47/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.2009 | +0.0092 | [-0.0115, +0.0264] | 48/96 | 9/12 |
| Tracker, 40 ms delay | +0.5505 | +0.5182 | +0.0323 | [+0.0165, +0.0491] | 67/96 | 10/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5271 | -0.0049 | [-0.0145, +0.0050] | 46/96 | 5/12 |
| Rover, 40 ms delay | +0.4251 | +0.4082 | +0.0169 | [-0.0386, +0.0639] | 53/96 | 9/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8561 | +0.0372 | [+0.0235, +0.0504] | 61/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.7800 | -0.0039 | [-0.0503, +0.0401] | 44/96 | 6/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6550 | -0.0087 | [-0.0194, +0.0022] | 42/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5794 | -0.0351 | [-0.0696, -0.0001] | 39/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0569 | +0.0340 | [+0.0225, +0.0460] | 387/672 | 11/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.4758 | +0.2510 | [+0.1638, +0.3392] | 81/96 | 11/12 |
| Reaching arm, 60 ms delay | +0.0144 | -0.0375 | +0.0519 | [+0.0214, +0.0814] | 59/96 | 9/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8529 | -0.0044 | [-0.0092, +0.0002] | 42/96 | 3/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2256 | +0.0131 | [-0.0096, +0.0325] | 52/96 | 9/12 |
| Tracker, 60 ms delay | +0.5453 | +0.5017 | +0.0436 | [+0.0260, +0.0619] | 65/96 | 11/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5327 | +0.0026 | [-0.0097, +0.0145] | 47/96 | 7/12 |
| Rover, 60 ms delay | +0.3997 | +0.3493 | +0.0504 | [+0.0022, +0.1060] | 55/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.9157 | +0.0295 | [+0.0125, +0.0468] | 68/96 | 10/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.6395 | -0.0741 | [-0.1291, -0.0192] | 30/96 | 4/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.6259 | +0.0015 | [-0.0127, +0.0142] | 49/96 | 7/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6705 | +0.0003 | [-0.0189, +0.0194] | 55/96 | 6/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.1819 | +0.0583 | [+0.0457, +0.0711] | 401/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | -0.1646 | +0.1550 | [+0.0514, +0.2455] | 69/96 | 9/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | +0.0169 | -0.0292 | [-0.0651, +0.0065] | 36/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8344 | -0.0031 | [-0.0130, +0.0065] | 43/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.3015 | +0.0007 | [-0.0331, +0.0340] | 48/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.5071 | +0.0266 | [-0.0042, +0.0618] | 55/96 | 8/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5682 | +0.0048 | [-0.0169, +0.0275] | 55/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7832 | -0.0196 | [-0.0514, +0.0062] | 39/96 | 5/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.8711 | +0.0697 | [+0.0432, +0.1034] | 72/96 | 12/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.6902 | -0.0540 | [-0.1112, +0.0080] | 31/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5141 | -0.0038 | [-0.0251, +0.0176] | 42/96 | 5/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9204 | +0.0087 | [-0.0166, +0.0338] | 56/96 | 6/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.0802 | +0.0193 | [+0.0034, +0.0346] | 345/672 | 9/12 |
| Equal average, ordinary and 40 ms | +0.0223 | +0.0036 | +0.0186 | [+0.0090, +0.0290] | 377/672 | 11/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.1700 | +0.0170 | [-0.0032, +0.0348] | 350/672 | 9/12 |
| Tanks after target swap | +0.5442 | +0.5638 | -0.0195 | [-0.0446, +0.0020] | 38/96 | 2/12 |

## Physics first against physics then zero

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0645 | +0.0030 | [-0.0093, +0.0151] | 316/672 | 6/12 |
| Telescoping arm | +0.6122 | +0.6103 | +0.0019 | [-0.0246, +0.0242] | 44/96 | 7/12 |
| Reaching arm | +0.1084 | +0.1277 | -0.0193 | [-0.0584, +0.0202] | 40/96 | 6/12 |
| Planar drone | -0.8572 | -0.8511 | -0.0061 | [-0.0110, -0.0015] | 40/96 | 2/12 |
| Cart and pole | -0.0166 | -0.0336 | +0.0170 | [-0.0450, +0.0746] | 45/96 | 7/12 |
| Tracker | +0.6346 | +0.6557 | -0.0211 | [-0.0288, -0.0134] | 36/96 | 1/12 |
| Quadcopter | -0.5130 | -0.5237 | +0.0107 | [-0.0027, +0.0235] | 58/96 | 7/12 |
| Rover | +0.5044 | +0.4663 | +0.0381 | [+0.0127, +0.0643] | 53/96 | 11/12 |
| Tilting tray | -0.7254 | -0.7263 | +0.0008 | [-0.0210, +0.0221] | 48/96 | 6/12 |
| Overhead crane | -0.8107 | -0.8211 | +0.0104 | [-0.0125, +0.0350] | 51/96 | 7/12 |
| Connected tanks | +0.6621 | +0.6743 | -0.0121 | [-0.0219, -0.0033] | 36/96 | 3/12 |
| Reaction wheel | -0.5477 | -0.5855 | +0.0378 | [-0.0065, +0.0794] | 50/96 | 9/12 |
| Center | +0.8218 | +0.8375 | -0.0157 | [-0.0270, -0.0059] | 178/384 | 2/12 |
| Ring | +0.5163 | +0.5271 | -0.0108 | [-0.0272, +0.0060] | 179/384 | 4/12 |
| After reversal | +0.2913 | +0.2943 | -0.0031 | [-0.0212, +0.0158] | 195/384 | 5/12 |
| Ring feedback benefit | +0.8557 | +0.8847 | -0.0291 | [-0.0511, -0.0081] | 164/384 | 4/12 |
| Moving goal | +0.3870 | +0.3926 | -0.0056 | [-0.0256, +0.0177] | 46/96 | 3/12 |
| Moving feedback benefit | +0.1167 | +0.1259 | -0.0092 | [-0.0320, +0.0151] | 42/96 | 3/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2720 | -0.0204 | [-0.0600, +0.0150] | 142/288 | 5/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4766 | -0.0169 | [-0.0367, +0.0016] | 139/288 | 5/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4521 | -0.0053 | [-0.0305, +0.0195] | 133/288 | 6/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5223 | -0.0160 | [-0.0385, +0.0074] | 130/288 | 3/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1802 | -0.0151 | [-0.0470, +0.0155] | 143/288 | 6/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0457 | -0.0009 | [-0.0356, +0.0316] | 145/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.3798 | +0.3608 | +0.0189 | [-0.0159, +0.0568] | 53/96 | 7/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.0726 | -0.0131 | [-0.0345, +0.0085] | 41/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8536 | +0.0016 | [-0.0052, +0.0077] | 54/96 | 9/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.1871 | -0.0046 | [-0.0272, +0.0160] | 49/96 | 6/12 |
| Tracker, 40 ms delay | +0.5505 | +0.5615 | -0.0110 | [-0.0274, +0.0049] | 49/96 | 5/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5222 | -0.0099 | [-0.0211, +0.0021] | 43/96 | 3/12 |
| Rover, 40 ms delay | +0.4251 | +0.3913 | +0.0338 | [-0.0037, +0.0761] | 51/96 | 8/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8309 | +0.0120 | [+0.0026, +0.0226] | 53/96 | 9/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.8154 | +0.0315 | [+0.0054, +0.0594] | 53/96 | 8/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6575 | -0.0112 | [-0.0209, -0.0019] | 40/96 | 5/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5879 | -0.0266 | [-0.0482, -0.0064] | 34/96 | 2/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0252 | +0.0023 | [-0.0099, +0.0162] | 340/672 | 7/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.3016 | +0.0768 | [-0.0012, +0.1551] | 61/96 | 8/12 |
| Reaching arm, 60 ms delay | +0.0144 | -0.0030 | +0.0174 | [-0.0255, +0.0655] | 47/96 | 6/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8535 | -0.0037 | [-0.0074, -0.0002] | 41/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2278 | +0.0153 | [-0.0095, +0.0402] | 61/96 | 8/12 |
| Tracker, 60 ms delay | +0.5453 | +0.5524 | -0.0071 | [-0.0189, +0.0037] | 41/96 | 3/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5311 | +0.0010 | [-0.0113, +0.0128] | 44/96 | 7/12 |
| Rover, 60 ms delay | +0.3997 | +0.4192 | -0.0195 | [-0.0392, -0.0009] | 46/96 | 3/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.8887 | +0.0025 | [-0.0101, +0.0150] | 48/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.7081 | -0.0055 | [-0.0453, +0.0327] | 37/96 | 5/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.6426 | -0.0151 | [-0.0259, -0.0056] | 39/96 | 2/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6668 | -0.0034 | [-0.0241, +0.0161] | 49/96 | 5/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.1351 | +0.0115 | [+0.0007, +0.0232] | 341/672 | 8/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | +0.0209 | -0.0305 | [-0.1023, +0.0482] | 43/96 | 5/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | +0.0239 | -0.0361 | [-0.0681, -0.0057] | 40/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8364 | -0.0011 | [-0.0100, +0.0080] | 39/96 | 4/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.3057 | +0.0049 | [-0.0314, +0.0406] | 48/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.5421 | -0.0084 | [-0.0391, +0.0206] | 44/96 | 5/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5728 | +0.0094 | [-0.0097, +0.0264] | 52/96 | 8/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7663 | -0.0027 | [-0.0232, +0.0171] | 45/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.8046 | +0.0032 | [-0.0243, +0.0260] | 47/96 | 9/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.7377 | -0.0065 | [-0.0551, +0.0494] | 46/96 | 5/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5338 | -0.0235 | [-0.0371, -0.0112] | 39/96 | 1/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9459 | +0.0342 | [+0.0081, +0.0622] | 57/96 | 9/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.0517 | -0.0092 | [-0.0272, +0.0082] | 311/672 | 5/12 |
| Equal average, ordinary and 40 ms | +0.0223 | +0.0196 | +0.0026 | [-0.0079, +0.0135] | 326/672 | 6/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.1505 | -0.0025 | [-0.0244, +0.0189] | 323/672 | 5/12 |
| Tanks after target swap | +0.5442 | +0.5634 | -0.0192 | [-0.0365, -0.0032] | 34/96 | 5/12 |

## Physics first against same menus vs zero

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0727 | -0.0052 | [-0.0156, +0.0041] | 280/672 | 7/12 |
| Telescoping arm | +0.6122 | +0.6442 | -0.0319 | [-0.0539, -0.0097] | 33/96 | 2/12 |
| Reaching arm | +0.1084 | +0.1348 | -0.0264 | [-0.0712, +0.0154] | 31/96 | 4/12 |
| Planar drone | -0.8572 | -0.8520 | -0.0052 | [-0.0117, +0.0014] | 41/96 | 4/12 |
| Cart and pole | -0.0166 | -0.0760 | +0.0594 | [+0.0084, +0.1099] | 53/96 | 10/12 |
| Tracker | +0.6346 | +0.6644 | -0.0298 | [-0.0386, -0.0216] | 30/96 | 0/12 |
| Quadcopter | -0.5130 | -0.5078 | -0.0052 | [-0.0203, +0.0083] | 47/96 | 4/12 |
| Rover | +0.5044 | +0.5013 | +0.0031 | [-0.0211, +0.0249] | 45/96 | 7/12 |
| Tilting tray | -0.7254 | -0.7586 | +0.0332 | [+0.0111, +0.0557] | 58/96 | 9/12 |
| Overhead crane | -0.8107 | -0.8432 | +0.0325 | [+0.0042, +0.0651] | 53/96 | 8/12 |
| Connected tanks | +0.6621 | +0.6751 | -0.0129 | [-0.0248, -0.0011] | 37/96 | 4/12 |
| Reaction wheel | -0.5477 | -0.5702 | +0.0225 | [-0.0246, +0.0668] | 55/96 | 7/12 |
| Center | +0.8218 | +0.8380 | -0.0163 | [-0.0349, -0.0014] | 156/384 | 4/12 |
| Ring | +0.5163 | +0.5715 | -0.0552 | [-0.0759, -0.0348] | 124/384 | 0/12 |
| After reversal | +0.2913 | +0.3259 | -0.0346 | [-0.0605, -0.0095] | 150/384 | 2/12 |
| Ring feedback benefit | +0.8557 | +0.9298 | -0.0741 | [-0.0990, -0.0492] | 125/384 | 0/12 |
| Moving goal | +0.3870 | +0.4068 | -0.0199 | [-0.0468, +0.0071] | 42/96 | 4/12 |
| Moving feedback benefit | +0.1167 | +0.1384 | -0.0217 | [-0.0489, +0.0049] | 39/96 | 4/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2888 | -0.0373 | [-0.0705, -0.0068] | 136/288 | 3/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4895 | -0.0298 | [-0.0600, +0.0010] | 124/288 | 5/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4705 | -0.0237 | [-0.0539, +0.0063] | 127/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5377 | -0.0314 | [-0.0541, -0.0106] | 110/288 | 4/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1817 | -0.0136 | [-0.0430, +0.0165] | 140/288 | 6/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0482 | +0.0016 | [-0.0286, +0.0296] | 140/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.3798 | +0.3604 | +0.0194 | [-0.0073, +0.0471] | 48/96 | 7/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.0952 | -0.0357 | [-0.0532, -0.0167] | 33/96 | 1/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8499 | -0.0022 | [-0.0061, +0.0016] | 42/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.2024 | +0.0108 | [-0.0136, +0.0323] | 52/96 | 9/12 |
| Tracker, 40 ms delay | +0.5505 | +0.5943 | -0.0438 | [-0.0578, -0.0296] | 16/96 | 1/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5249 | -0.0072 | [-0.0190, +0.0051] | 39/96 | 4/12 |
| Rover, 40 ms delay | +0.4251 | +0.4156 | +0.0095 | [-0.0546, +0.0782] | 50/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8299 | +0.0110 | [-0.0039, +0.0272] | 46/96 | 7/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.8060 | +0.0221 | [-0.0137, +0.0606] | 50/96 | 5/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6633 | -0.0171 | [-0.0299, -0.0049] | 38/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5788 | -0.0357 | [-0.0639, -0.0083] | 37/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0160 | -0.0070 | [-0.0171, +0.0031] | 280/672 | 4/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.3148 | +0.0900 | [+0.0120, +0.1744] | 59/96 | 9/12 |
| Reaching arm, 60 ms delay | +0.0144 | +0.0228 | -0.0084 | [-0.0423, +0.0217] | 47/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8552 | -0.0021 | [-0.0058, +0.0017] | 43/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2451 | +0.0326 | [+0.0018, +0.0636] | 59/96 | 9/12 |
| Tracker, 60 ms delay | +0.5453 | +0.5522 | -0.0069 | [-0.0201, +0.0048] | 37/96 | 5/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5285 | -0.0017 | [-0.0118, +0.0081] | 47/96 | 7/12 |
| Rover, 60 ms delay | +0.3997 | +0.4054 | -0.0057 | [-0.0602, +0.0514] | 52/96 | 5/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.9033 | +0.0171 | [+0.0035, +0.0325] | 54/96 | 9/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.7257 | +0.0121 | [-0.0145, +0.0391] | 38/96 | 6/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.6288 | -0.0013 | [-0.0101, +0.0080] | 49/96 | 6/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6651 | -0.0052 | [-0.0210, +0.0116] | 48/96 | 5/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.1376 | +0.0140 | [+0.0034, +0.0248] | 344/672 | 8/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | -0.0497 | +0.0401 | [-0.0524, +0.1300] | 50/96 | 9/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | +0.0374 | -0.0497 | [-0.1000, +0.0037] | 32/96 | 3/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8364 | -0.0011 | [-0.0074, +0.0053] | 44/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.2960 | -0.0048 | [-0.0496, +0.0433] | 47/96 | 5/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.5584 | -0.0247 | [-0.0414, -0.0064] | 36/96 | 2/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5552 | -0.0083 | [-0.0265, +0.0109] | 47/96 | 4/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7890 | -0.0254 | [-0.0532, +0.0016] | 37/96 | 3/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.8432 | +0.0418 | [+0.0179, +0.0649] | 62/96 | 10/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.7428 | -0.0013 | [-0.0691, +0.0628] | 48/96 | 7/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5358 | -0.0255 | [-0.0443, -0.0080] | 33/96 | 2/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9300 | +0.0183 | [-0.0069, +0.0440] | 55/96 | 8/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.0503 | -0.0105 | [-0.0230, +0.0028] | 293/672 | 4/12 |
| Equal average, ordinary and 40 ms | +0.0223 | +0.0284 | -0.0061 | [-0.0141, +0.0014] | 288/672 | 4/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.1529 | -0.0001 | [-0.0151, +0.0163] | 333/672 | 6/12 |
| Tanks after target swap | +0.5442 | +0.5644 | -0.0202 | [-0.0422, +0.0024] | 40/96 | 4/12 |

## Physics first against original training

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0762 | -0.0086 | [-0.0202, +0.0030] | 276/672 | 4/12 |
| Telescoping arm | +0.6122 | +0.6502 | -0.0380 | [-0.0655, -0.0073] | 31/96 | 2/12 |
| Reaching arm | +0.1084 | +0.1412 | -0.0329 | [-0.0716, +0.0123] | 33/96 | 1/12 |
| Planar drone | -0.8572 | -0.8538 | -0.0033 | [-0.0078, +0.0015] | 44/96 | 4/12 |
| Cart and pole | -0.0166 | -0.0640 | +0.0474 | [-0.0019, +0.0978] | 51/96 | 8/12 |
| Tracker | +0.6346 | +0.6682 | -0.0336 | [-0.0422, -0.0253] | 23/96 | 0/12 |
| Quadcopter | -0.5130 | -0.5201 | +0.0070 | [-0.0075, +0.0210] | 52/96 | 7/12 |
| Rover | +0.5044 | +0.5115 | -0.0071 | [-0.0647, +0.0509] | 42/96 | 6/12 |
| Tilting tray | -0.7254 | -0.7243 | -0.0011 | [-0.0243, +0.0213] | 47/96 | 5/12 |
| Overhead crane | -0.8107 | -0.8323 | +0.0216 | [+0.0048, +0.0402] | 50/96 | 9/12 |
| Connected tanks | +0.6621 | +0.6777 | -0.0156 | [-0.0279, -0.0036] | 42/96 | 3/12 |
| Reaction wheel | -0.5477 | -0.6190 | +0.0713 | [+0.0370, +0.1094] | 62/96 | 11/12 |
| Center | +0.8218 | +0.8495 | -0.0278 | [-0.0486, -0.0145] | 129/384 | 0/12 |
| Ring | +0.5163 | +0.6006 | -0.0843 | [-0.1040, -0.0639] | 104/384 | 0/12 |
| After reversal | +0.2913 | +0.3746 | -0.0833 | [-0.1081, -0.0552] | 128/384 | 1/12 |
| Ring feedback benefit | +0.8557 | +0.9749 | -0.1192 | [-0.1494, -0.0906] | 103/384 | 0/12 |
| Moving goal | +0.3870 | +0.4229 | -0.0359 | [-0.0769, -0.0010] | 44/96 | 4/12 |
| Moving feedback benefit | +0.1167 | +0.1502 | -0.0335 | [-0.0684, -0.0018] | 42/96 | 3/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2864 | -0.0348 | [-0.0840, +0.0101] | 126/288 | 5/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4881 | -0.0284 | [-0.0519, -0.0053] | 118/288 | 3/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4805 | -0.0336 | [-0.0722, +0.0009] | 115/288 | 4/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5423 | -0.0361 | [-0.0567, -0.0142] | 107/288 | 2/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1941 | -0.0012 | [-0.0405, +0.0388] | 144/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0542 | +0.0076 | [-0.0154, +0.0322] | 150/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.3798 | +0.4289 | -0.0492 | [-0.0848, -0.0097] | 27/96 | 3/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.1258 | -0.0663 | [-0.1091, -0.0246] | 29/96 | 1/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8559 | +0.0039 | [-0.0000, +0.0074] | 59/96 | 9/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.1995 | +0.0079 | [-0.0177, +0.0316] | 50/96 | 6/12 |
| Tracker, 40 ms delay | +0.5505 | +0.6088 | -0.0583 | [-0.0738, -0.0421] | 18/96 | 1/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5348 | +0.0027 | [-0.0104, +0.0145] | 48/96 | 8/12 |
| Rover, 40 ms delay | +0.4251 | +0.4087 | +0.0164 | [-0.0596, +0.0818] | 50/96 | 8/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8369 | +0.0180 | [+0.0000, +0.0346] | 53/96 | 9/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.8308 | +0.0470 | [+0.0033, +0.0877] | 48/96 | 9/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6722 | -0.0260 | [-0.0363, -0.0158] | 27/96 | 1/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5962 | -0.0183 | [-0.0560, +0.0231] | 40/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0026 | -0.0204 | [-0.0357, -0.0046] | 281/672 | 3/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.2326 | +0.0079 | [-0.0947, +0.1254] | 43/96 | 3/12 |
| Reaching arm, 60 ms delay | +0.0144 | +0.0164 | -0.0019 | [-0.0379, +0.0364] | 47/96 | 5/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8533 | -0.0040 | [-0.0083, +0.0006] | 43/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2373 | +0.0248 | [-0.0016, +0.0485] | 61/96 | 8/12 |
| Tracker, 60 ms delay | +0.5453 | +0.5698 | -0.0244 | [-0.0360, -0.0128] | 32/96 | 1/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5350 | +0.0049 | [-0.0065, +0.0163] | 52/96 | 6/12 |
| Rover, 60 ms delay | +0.3997 | +0.4012 | -0.0014 | [-0.0857, +0.0749] | 49/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.9062 | +0.0200 | [+0.0069, +0.0328] | 60/96 | 10/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.7584 | +0.0448 | [-0.0087, +0.1018] | 47/96 | 10/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.6491 | -0.0216 | [-0.0364, -0.0059] | 32/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6589 | -0.0113 | [-0.0344, +0.0133] | 46/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.1244 | +0.0008 | [-0.0235, +0.0268] | 327/672 | 5/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | +0.0913 | -0.1009 | [-0.1964, +0.0063] | 36/96 | 3/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | +0.0342 | -0.0465 | [-0.0910, +0.0024] | 35/96 | 2/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8348 | -0.0027 | [-0.0096, +0.0044] | 46/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.3229 | +0.0221 | [-0.0287, +0.0663] | 50/96 | 9/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.5769 | -0.0432 | [-0.0670, -0.0183] | 34/96 | 2/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5658 | +0.0023 | [-0.0234, +0.0264] | 55/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7723 | -0.0087 | [-0.0476, +0.0263] | 41/96 | 6/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.8145 | +0.0131 | [-0.0185, +0.0461] | 49/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.7499 | +0.0057 | [-0.0379, +0.0546] | 42/96 | 6/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5373 | -0.0270 | [-0.0489, -0.0068] | 36/96 | 3/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9547 | +0.0430 | [+0.0254, +0.0627] | 63/96 | 10/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.0355 | -0.0254 | [-0.0456, -0.0068] | 297/672 | 2/12 |
| Equal average, ordinary and 40 ms | +0.0223 | +0.0368 | -0.0145 | [-0.0261, -0.0029] | 272/672 | 3/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.1438 | -0.0092 | [-0.0245, +0.0068] | 334/672 | 5/12 |
| Tanks after target swap | +0.5442 | +0.5657 | -0.0215 | [-0.0441, -0.0006] | 42/96 | 4/12 |

## Physics first against adaptive 8/16 (cpu)

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0572 | +0.0104 | [+0.0029, +0.0179] | 334/672 | 10/12 |
| Telescoping arm | +0.6122 | +0.5565 | +0.0557 | [+0.0218, +0.0876] | 70/96 | 10/12 |
| Reaching arm | +0.1084 | +0.1187 | -0.0103 | [-0.0608, +0.0451] | 35/96 | 4/12 |
| Planar drone | -0.8572 | -0.8490 | -0.0082 | [-0.0128, -0.0038] | 40/96 | 2/12 |
| Cart and pole | -0.0166 | -0.0534 | +0.0368 | [-0.0143, +0.0890] | 52/96 | 8/12 |
| Tracker | +0.6346 | +0.6437 | -0.0091 | [-0.0213, +0.0029] | 41/96 | 5/12 |
| Quadcopter | -0.5130 | -0.5144 | +0.0014 | [-0.0110, +0.0147] | 46/96 | 5/12 |
| Rover | +0.5044 | +0.4982 | +0.0063 | [-0.0356, +0.0483] | 50/96 | 6/12 |
| Tilting tray | -0.7254 | -0.8304 | +0.1050 | [+0.0671, +0.1424] | 73/96 | 11/12 |
| Overhead crane | -0.8107 | -0.7904 | -0.0203 | [-0.0753, +0.0348] | 51/96 | 5/12 |
| Connected tanks | +0.6621 | +0.6750 | -0.0129 | [-0.0250, -0.0014] | 45/96 | 3/12 |
| Reaction wheel | -0.5477 | -0.5670 | +0.0193 | [-0.0402, +0.0773] | 51/96 | 7/12 |
| Center | +0.8218 | +0.7863 | +0.0355 | [+0.0165, +0.0536] | 266/384 | 10/12 |
| Ring | +0.5163 | +0.5168 | -0.0005 | [-0.0195, +0.0216] | 184/384 | 5/12 |
| After reversal | +0.2913 | +0.2742 | +0.0171 | [-0.0061, +0.0419] | 214/384 | 7/12 |
| Ring feedback benefit | +0.8557 | +0.8179 | +0.0378 | [+0.0061, +0.0712] | 208/384 | 9/12 |
| Moving goal | +0.3870 | +0.3306 | +0.0564 | [+0.0126, +0.1028] | 58/96 | 8/12 |
| Moving feedback benefit | +0.1167 | +0.0837 | +0.0330 | [-0.0115, +0.0788] | 56/96 | 8/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2538 | -0.0023 | [-0.0433, +0.0452] | 144/288 | 4/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4681 | -0.0084 | [-0.0318, +0.0167] | 137/288 | 4/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4504 | -0.0036 | [-0.0337, +0.0294] | 133/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5139 | -0.0077 | [-0.0359, +0.0189] | 126/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1966 | +0.0013 | [-0.0293, +0.0320] | 141/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0459 | -0.0007 | [-0.0262, +0.0240] | 143/288 | 7/12 |
| Telescoping arm, 40 ms delay | +0.3798 | -0.1017 | +0.4814 | [+0.4101, +0.5462] | 92/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.0606 | -0.0011 | [-0.0432, +0.0360] | 48/96 | 8/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8518 | -0.0003 | [-0.0039, +0.0032] | 55/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.1786 | -0.0130 | [-0.0483, +0.0201] | 44/96 | 7/12 |
| Tracker, 40 ms delay | +0.5505 | +0.5081 | +0.0425 | [+0.0273, +0.0578] | 75/96 | 11/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5350 | +0.0029 | [-0.0084, +0.0125] | 50/96 | 8/12 |
| Rover, 40 ms delay | +0.4251 | +0.4312 | -0.0061 | [-0.0648, +0.0567] | 51/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8847 | +0.0658 | [+0.0408, +0.0910] | 73/96 | 11/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.6766 | -0.1073 | [-0.1843, -0.0260] | 38/96 | 3/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6355 | +0.0108 | [-0.0010, +0.0230] | 53/96 | 7/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.6067 | -0.0078 | [-0.0417, +0.0252] | 47/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0953 | +0.0723 | [+0.0525, +0.0910] | 415/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.6625 | +0.4377 | [+0.3289, +0.5455] | 88/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0144 | +0.0059 | +0.0085 | [-0.0259, +0.0403] | 49/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8518 | -0.0055 | [-0.0097, -0.0016] | 43/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2238 | +0.0113 | [-0.0148, +0.0375] | 52/96 | 6/12 |
| Tracker, 60 ms delay | +0.5453 | +0.4391 | +0.1062 | [+0.0891, +0.1254] | 84/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5435 | +0.0133 | [+0.0029, +0.0228] | 59/96 | 9/12 |
| Rover, 60 ms delay | +0.3997 | +0.3722 | +0.0275 | [-0.0353, +0.0876] | 53/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.9355 | +0.0493 | [+0.0346, +0.0657] | 74/96 | 12/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.5803 | -0.1333 | [-0.1907, -0.0779] | 34/96 | 1/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.5991 | +0.0284 | [+0.0114, +0.0450] | 60/96 | 9/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6424 | -0.0278 | [-0.0560, +0.0006] | 43/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.2092 | +0.0856 | [+0.0689, +0.1032] | 428/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | -0.4377 | +0.4281 | [+0.3465, +0.5007] | 87/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | -0.0131 | +0.0008 | [-0.0426, +0.0478] | 48/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8348 | -0.0027 | [-0.0098, +0.0032] | 40/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.3147 | +0.0139 | [-0.0090, +0.0376] | 50/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.4481 | +0.0857 | [+0.0630, +0.1111] | 71/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5680 | +0.0046 | [-0.0102, +0.0192] | 53/96 | 8/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7630 | +0.0007 | [-0.0387, +0.0360] | 48/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.9186 | +0.1172 | [+0.0809, +0.1510] | 80/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.6104 | -0.1338 | [-0.2083, -0.0541] | 30/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5102 | +0.0001 | [-0.0173, +0.0167] | 46/96 | 6/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.9190 | +0.0073 | [-0.0191, +0.0352] | 53/96 | 7/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.1367 | +0.0759 | [+0.0632, +0.0887] | 397/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0223 | -0.0191 | +0.0414 | [+0.0301, +0.0520] | 381/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.2260 | +0.0730 | [+0.0537, +0.0932] | 419/672 | 12/12 |
| Tanks after target swap | +0.5442 | +0.5718 | -0.0276 | [-0.0435, -0.0118] | 37/96 | 2/12 |

## Physics first against fixed 8 (cpu)

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | +0.0457 | +0.0219 | [+0.0112, +0.0333] | 403/672 | 10/12 |
| Telescoping arm | +0.6122 | +0.5270 | +0.0852 | [+0.0566, +0.1145] | 80/96 | 12/12 |
| Reaching arm | +0.1084 | +0.1051 | +0.0033 | [-0.0270, +0.0346] | 54/96 | 6/12 |
| Planar drone | -0.8572 | -0.8563 | -0.0009 | [-0.0067, +0.0046] | 54/96 | 6/12 |
| Cart and pole | -0.0166 | -0.0570 | +0.0404 | [-0.0067, +0.0892] | 59/96 | 8/12 |
| Tracker | +0.6346 | +0.6303 | +0.0043 | [-0.0051, +0.0141] | 53/96 | 7/12 |
| Quadcopter | -0.5130 | -0.5185 | +0.0055 | [-0.0153, +0.0239] | 50/96 | 9/12 |
| Rover | +0.5044 | +0.4891 | +0.0153 | [-0.0376, +0.0659] | 53/96 | 7/12 |
| Tilting tray | -0.7254 | -0.8285 | +0.1030 | [+0.0571, +0.1459] | 74/96 | 11/12 |
| Overhead crane | -0.8107 | -0.7915 | -0.0192 | [-0.0777, +0.0390] | 54/96 | 5/12 |
| Connected tanks | +0.6621 | +0.6672 | -0.0051 | [-0.0196, +0.0096] | 47/96 | 5/12 |
| Reaction wheel | -0.5477 | -0.5556 | +0.0079 | [-0.0505, +0.0620] | 53/96 | 8/12 |
| Center | +0.8218 | +0.7352 | +0.0866 | [+0.0665, +0.1080] | 298/384 | 12/12 |
| Ring | +0.5163 | +0.4109 | +0.1054 | [+0.0882, +0.1227] | 283/384 | 12/12 |
| After reversal | +0.2913 | +0.1860 | +0.1053 | [+0.0856, +0.1283] | 280/384 | 12/12 |
| Ring feedback benefit | +0.8557 | +0.6548 | +0.2009 | [+0.1667, +0.2350] | 323/384 | 12/12 |
| Moving goal | +0.3870 | +0.3570 | +0.0300 | [+0.0022, +0.0588] | 57/96 | 7/12 |
| Moving feedback benefit | +0.1167 | +0.1272 | -0.0105 | [-0.0428, +0.0200] | 52/96 | 5/12 |
| Motor reversal, first 2 s | +0.2515 | +0.2546 | -0.0030 | [-0.0445, +0.0374] | 143/288 | 7/12 |
| Motor reversal, last 10 s | +0.4597 | +0.4647 | -0.0050 | [-0.0272, +0.0153] | 143/288 | 6/12 |
| Unchanged motors, same 2 s | +0.4468 | +0.4316 | +0.0152 | [-0.0187, +0.0453] | 151/288 | 8/12 |
| Unchanged motors, same 10 s | +0.5062 | +0.5051 | +0.0012 | [-0.0204, +0.0215] | 152/288 | 7/12 |
| Effect of motor reversal, first 2 s | -0.1953 | -0.1771 | -0.0182 | [-0.0494, +0.0147] | 142/288 | 4/12 |
| Effect of motor reversal, last 10 s | -0.0465 | -0.0403 | -0.0062 | [-0.0346, +0.0173] | 142/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.3798 | -0.0956 | +0.4754 | [+0.4233, +0.5287] | 92/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0595 | +0.0482 | +0.0113 | [-0.0241, +0.0438] | 59/96 | 8/12 |
| Planar drone, 40 ms delay | -0.8521 | -0.8534 | +0.0014 | [-0.0025, +0.0048] | 55/96 | 8/12 |
| Cart and pole, 40 ms delay | -0.1916 | -0.1584 | -0.0332 | [-0.0720, +0.0029] | 40/96 | 5/12 |
| Tracker, 40 ms delay | +0.5505 | +0.4914 | +0.0592 | [+0.0431, +0.0762] | 79/96 | 12/12 |
| Quadcopter, 40 ms delay | -0.5320 | -0.5251 | -0.0069 | [-0.0167, +0.0028] | 43/96 | 4/12 |
| Rover, 40 ms delay | +0.4251 | +0.4158 | +0.0093 | [-0.0538, +0.0719] | 54/96 | 7/12 |
| Tilting tray, 40 ms delay | -0.8189 | -0.8872 | +0.0683 | [+0.0432, +0.0951] | 69/96 | 12/12 |
| Overhead crane, 40 ms delay | -0.7839 | -0.6879 | -0.0960 | [-0.1694, -0.0188] | 42/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6314 | +0.0148 | [+0.0021, +0.0274] | 61/96 | 9/12 |
| Reaction wheel, 40 ms delay | -0.6145 | -0.5842 | -0.0303 | [-0.0683, +0.0062] | 41/96 | 3/12 |
| Seven bodies with 40 ms delay | -0.0230 | -0.0967 | +0.0738 | [+0.0596, +0.0871] | 422/672 | 12/12 |
| Telescoping arm, 60 ms delay | -0.2248 | -0.7114 | +0.4866 | [+0.3910, +0.5778] | 94/96 | 12/12 |
| Reaching arm, 60 ms delay | +0.0144 | -0.0337 | +0.0482 | [+0.0165, +0.0743] | 62/96 | 11/12 |
| Planar drone, 60 ms delay | -0.8573 | -0.8539 | -0.0033 | [-0.0060, -0.0007] | 38/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2125 | -0.2100 | -0.0025 | [-0.0279, +0.0210] | 52/96 | 6/12 |
| Tracker, 60 ms delay | +0.5453 | +0.4268 | +0.1185 | [+0.0976, +0.1368] | 88/96 | 12/12 |
| Quadcopter, 60 ms delay | -0.5302 | -0.5270 | -0.0031 | [-0.0147, +0.0079] | 46/96 | 6/12 |
| Rover, 60 ms delay | +0.3997 | +0.3644 | +0.0353 | [-0.0196, +0.0915] | 50/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8862 | -0.9289 | +0.0427 | [+0.0264, +0.0598] | 75/96 | 12/12 |
| Overhead crane, 60 ms delay | -0.7136 | -0.5703 | -0.1433 | [-0.1986, -0.0849] | 33/96 | 2/12 |
| Connected tanks, 60 ms delay | +0.6275 | +0.5989 | +0.0286 | [+0.0116, +0.0468] | 60/96 | 8/12 |
| Reaction wheel, 60 ms delay | -0.6702 | -0.6186 | -0.0516 | [-0.0860, -0.0173] | 34/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.1236 | -0.2207 | +0.0971 | [+0.0823, +0.1107] | 430/672 | 12/12 |
| Telescoping arm, 60 ms begins halfway | -0.0096 | -0.4290 | +0.4194 | [+0.3160, +0.5119] | 89/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | -0.0122 | -0.0241 | +0.0118 | [-0.0204, +0.0445] | 55/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8375 | -0.8336 | -0.0039 | [-0.0139, +0.0050] | 43/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3008 | -0.2822 | -0.0186 | [-0.0576, +0.0195] | 42/96 | 5/12 |
| Tracker, 60 ms begins halfway | +0.5338 | +0.4613 | +0.0725 | [+0.0497, +0.0970] | 76/96 | 12/12 |
| Quadcopter, 60 ms begins halfway | -0.5634 | -0.5818 | +0.0183 | [-0.0049, +0.0387] | 54/96 | 9/12 |
| Rover, 60 ms begins halfway | +0.7636 | +0.7480 | +0.0156 | [-0.0229, +0.0472] | 61/96 | 9/12 |
| Tilting tray, 60 ms begins halfway | -0.8014 | -0.9186 | +0.1172 | [+0.0718, +0.1610] | 79/96 | 11/12 |
| Overhead crane, 60 ms begins halfway | -0.7442 | -0.5929 | -0.1512 | [-0.2196, -0.0819] | 29/96 | 1/12 |
| Connected tanks, 60 ms begins halfway | +0.5103 | +0.5090 | +0.0013 | [-0.0169, +0.0233] | 48/96 | 4/12 |
| Reaction wheel, 60 ms begins halfway | -0.9117 | -0.8943 | -0.0174 | [-0.0492, +0.0152] | 43/96 | 6/12 |
| New 60 ms delay, final 10 s | -0.0609 | -0.1345 | +0.0736 | [+0.0621, +0.0853] | 420/672 | 12/12 |
| Equal average, ordinary and 40 ms | +0.0223 | -0.0255 | +0.0478 | [+0.0377, +0.0578] | 418/672 | 12/12 |
| Effect of new delay, final 10 s | -0.1530 | -0.2134 | +0.0604 | [+0.0427, +0.0776] | 383/672 | 12/12 |
| Tanks after target swap | +0.5442 | +0.5673 | -0.0231 | [-0.0431, -0.0037] | 37/96 | 2/12 |

## Physics first against no drive

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0675 | -0.5574 | +0.6249 | [+0.6079, +0.6414] | 454/672 | 12/12 |
| Telescoping arm | +0.6122 | -0.6512 | +1.2634 | [+1.1661, +1.3567] | 95/96 | 12/12 |
| Reaching arm | +0.1084 | -0.7722 | +0.8806 | [+0.8247, +0.9327] | 95/96 | 12/12 |
| Planar drone | -0.8572 | -0.8133 | -0.0439 | [-0.0534, -0.0348] | 17/96 | 0/12 |
| Cart and pole | -0.0166 | -0.0982 | +0.0816 | [+0.0384, +0.1307] | 55/96 | 11/12 |
| Tracker | +0.6346 | -0.3974 | +1.0320 | [+1.0086, +1.0550] | 96/96 | 12/12 |
| Quadcopter | -0.5130 | -0.2741 | -0.2390 | [-0.2554, -0.2243] | 0/96 | 0/12 |
| Rover | +0.5044 | -0.8955 | +1.3999 | [+1.3582, +1.4367] | 96/96 | 12/12 |
| Tilting tray | -0.7254 | -0.7706 | +0.0451 | [+0.0217, +0.0709] | 63/96 | 11/12 |
| Overhead crane | -0.8107 | -0.7909 | -0.0199 | [-0.0570, +0.0184] | 32/96 | 4/12 |
| Connected tanks | +0.6621 | -0.1905 | +0.8526 | [+0.8360, +0.8688] | 96/96 | 12/12 |
| Reaction wheel | -0.5477 | -0.6166 | +0.0689 | [+0.0280, +0.1125] | 63/96 | 8/12 |
| Tanks after target swap | +0.5442 | -0.1989 | +0.7431 | [+0.7268, +0.7594] | 96/96 | 12/12 |

[New training examples](reuse.md) · [Movement and decision checks](stages-decisions.md) · [Additional runs](data/stages.json) · [Reproduction](reproduce.md)

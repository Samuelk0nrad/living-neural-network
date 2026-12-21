# Can one 80 ms choice make a difference a second later?

**Keep the current targets for now.**
This diagnostic combines real choices by the 80 ms controller with
experiments on simulator copies. We ask how much difference one
command can make if the model reacts to the result. The choices
with perfect knowledge of future rewards are available only in the
simulator. None of these scores represents a new trained controller.

The [rule](replanning-protocol.md) was fixed at `aa0cd36` before
scoring the alternatives. All 176 original visits reproduced the
[development records](file-choice.md). We froze fit 460, sampled
eight states from each visit and completed the visit first.

## Three ways of choosing the first command

- **Live** uses the actual command chosen by fit 460.
- **Short** uses the best measured 160 ms score when repeating
  each command twice, the forecast target used in pretraining.
- **Long** picks a first command, then lets fit 460 make fresh
  decisions on that branch. It chooses the best total reward
  across the whole horizon on the original sequence of menus.

For evaluation we enforce only the first command. All branches
then see new menus, with the same options for every branch at
each subsequent decision. We repeat with a different model
taking over after the first command. The first reward must match
in every version. Replanning the live action on the original menus
must reproduce all fifteen recorded rewards exactly.

## How to read the tables

All changes use mean reward per decision. Source is the advantage
over live measured on the same menus used to find the long winner.
It is optimistic. The next columns score long minus live and long
minus short on independent menus, using fit 460 and then fit 341.
Wins and losses compare long against live. Ties are omitted from
both counts. The two means include every state on each body.

## 15 decisions over 1.20 seconds

| Body | States | Source | 460 vs live | 460 vs short | W / L | 341 vs live | 341 vs short | W / L |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Seven-body mean | 896 | +0.10613 | +0.03723 | +0.02175 | 506 / 275 | +0.02011 | +0.00346 | 455 / 319 |
| Telescoping arm | 128 | +0.16821 | +0.04728 | -0.00436 | 66 / 51 | +0.02085 | -0.00957 | 63 / 54 |
| Reaching arm | 128 | +0.10069 | +0.03211 | +0.00735 | 74 / 43 | +0.00457 | -0.01308 | 62 / 55 |
| Planar drone | 128 | +0.06879 | +0.00357 | +0.00236 | 71 / 41 | +0.01626 | +0.01092 | 68 / 37 |
| Cart and pole | 128 | +0.18516 | +0.09621 | +0.08060 | 84 / 13 | +0.05730 | +0.02231 | 74 / 25 |
| Tracker | 128 | +0.06887 | +0.01782 | +0.01206 | 60 / 49 | +0.00078 | -0.01258 | 54 / 55 |
| Quadcopter | 128 | +0.08831 | +0.03955 | +0.03052 | 76 / 38 | +0.02778 | +0.02015 | 71 / 41 |
| Rover | 128 | +0.06288 | +0.02403 | +0.02371 | 75 / 40 | +0.01321 | +0.00607 | 63 / 52 |
| Generated mean | 512 | +0.06273 | +0.01882 | -0.00542 | 258 / 184 | +0.00717 | -0.00858 | 244 / 198 |
| Sliding body | 128 | +0.05178 | +0.02811 | -0.00107 | 66 / 44 | +0.00871 | -0.00951 | 60 / 50 |
| Spring joints | 128 | +0.03749 | +0.01276 | -0.00761 | 67 / 42 | -0.00117 | -0.00799 | 57 / 52 |
| Paired rotors | 128 | +0.11324 | +0.01169 | -0.01139 | 61 / 50 | +0.01752 | +0.00220 | 65 / 46 |
| Colliding discs | 128 | +0.04841 | +0.02271 | -0.00160 | 64 / 48 | +0.00363 | -0.01901 | 62 / 50 |

## 12 decisions over 0.96 seconds

| Body | States | Source | 460 vs live | 460 vs short | W / L | 341 vs live | 341 vs short | W / L |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Seven-body mean | 896 | +0.09265 | +0.03881 | +0.02204 | 521 / 242 | +0.02324 | +0.00564 | 454 / 300 |
| Telescoping arm | 128 | +0.14536 | +0.04800 | -0.00491 | 73 / 41 | +0.01969 | -0.01027 | 59 / 55 |
| Reaching arm | 128 | +0.09747 | +0.02955 | +0.00682 | 80 / 40 | +0.01280 | -0.00782 | 64 / 56 |
| Planar drone | 128 | +0.05893 | +0.01426 | +0.01038 | 72 / 34 | +0.01961 | +0.01129 | 64 / 36 |
| Cart and pole | 128 | +0.16174 | +0.09852 | +0.07273 | 76 / 13 | +0.06526 | +0.02659 | 67 / 20 |
| Tracker | 128 | +0.07030 | +0.02531 | +0.01673 | 68 / 44 | +0.00675 | -0.00817 | 63 / 49 |
| Quadcopter | 128 | +0.06061 | +0.03712 | +0.03250 | 77 / 31 | +0.02467 | +0.01952 | 74 / 33 |
| Rover | 128 | +0.05411 | +0.01889 | +0.02000 | 75 / 39 | +0.01393 | +0.00834 | 63 / 51 |
| Generated mean | 512 | +0.05805 | +0.01874 | -0.00517 | 262 / 184 | +0.01211 | -0.00725 | 241 / 205 |
| Sliding body | 128 | +0.04998 | +0.02850 | -0.00022 | 68 / 43 | +0.01867 | -0.00273 | 63 / 48 |
| Spring joints | 128 | +0.03643 | +0.01545 | -0.00541 | 67 / 42 | +0.00159 | -0.00668 | 56 / 53 |
| Paired rotors | 128 | +0.09801 | +0.00913 | -0.01490 | 64 / 50 | +0.01800 | -0.00596 | 63 / 51 |
| Colliding discs | 128 | +0.04779 | +0.02186 | -0.00015 | 63 / 49 | +0.01017 | -0.01362 | 59 / 53 |

## Crashes and falls over 1.20 seconds

The reward columns compare long with live only at states outside
a reset countdown. Event changes count **all** sampled windows,
including those that begin in a reset. Negative is fewer events.

| Body | Active states | 460 reward | 341 reward | 460 events | 341 events |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planar drone | 45 | +0.01347 | +0.00714 | +9 | -5 |
| Cart and pole | 68 | +0.14847 | +0.11635 | -8 | -3 |
| Quadcopter | 57 | +0.08946 | +0.04242 | -4 | -7 |

The four generated families use center feedback. The seven lab
bodies have their ordinary objectives. All use immediate motors.
These states share trajectories and initial conditions. Selecting
an action on a simulator copy is expensive.

With either model replanning, the longer choice improved on the
short choice on the cart and quadcopter. On the four families
we actually train on, the short choice still won on average.
The [next test](averaged-protocol.md) checks whether the long
choice depended on getting lucky with the next menus.

[Recorded comparisons](./data/replanning.json) · [Simulator](../../lab/continual/replanning_audit.py) ·
[Analysis](../../lab/continual/replanning_results.py) · [Reproduce](reproduce.md)

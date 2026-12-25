# Does command generation transfer to independent motors?

[Design](protocol.md) · [Paired motor fan](refine.md) · [Simulator and evaluation](../../lab/continual/proposals/axes.py) · [Tests](../../lab/tests/test_proposals_axes.py)

## Design recorded before running the new simulator

22 December 2026. **Exploratory follow-up.** The motor fan test increased the number of input wires while the commands still combined into two physical force coordinates. Here each motor drives its own slider. The number of independent mechanical dimensions grows with the number of anonymous motor wires. This world is held out of training. We chose the design after seeing the pilot fan comparison and will not tune any controller from these outcomes.

### Mechanics

Use 2, 4, 8 and 16 sliders. Each starts at rest at zero on a track from −1.5 to +1.5. Every 20 ms, update velocity as v ← v + 0.02 × (drive − damping × v), then update position as x ← x + 0.02 × v. Each axis has an independent acceleration scale uniform in [7, 13] and a damping coefficient uniform in [2, 5]. A collision clamps position to the rail and sets velocity to zero. A hidden random permutation and independent signs connect motor wires to physical sliders. Gains and damping stay fixed within each visit. The acceleration uses either the current command throughout or the previous command during the first two ticks and the current command during the next two. The initial pending command is zero.

Targets have independent random signs and magnitudes uniform in [0.4, 0.8]. Every slider matters equally. At each tick the reward is 2 / (1 + mean squared position error / 0.6²) − 1. Each decision returns the mean of four tick rewards. The network observes only the anonymous vector of target minus position and the last reward, initially zero. It receives no velocity, wiring map, gain, damping, true target, delay or change flag. The fixed goal and reversed goal visits have identical histories through the first 50 commands. In the reversal visit we negate all targets immediately **after** the network chooses the 51st command, before its movement. The controller first sees the change at the end of command 51 as new position errors and reward. This is a visible sensor change, distinct from a hidden reversal communicated only through reward.

### Paired runs and readout

Use all twelve archived fits 1020–1031 with two fresh starts per fit, numbered 230000–230023. Each start is shared across widths, delays, targets and algorithms. Sample the full sixteen channels once and take prefixes of their physical parameters, target signs, magnitudes and motor signs, with the motor permutation given by ranking the first M sampled keys. The first M physical axes therefore agree across widths. The action streams and the active controllers' observations can diverge.

Compare Rank with the existing squared-radius menu, Direct, Slope, Hybrid, uniform replacement, corner replacement and Solo. Also include a passive reference issuing only zero, with no neural prediction. Every active rule runs through the ordinary agent interface and drives itself for 100 decisions or eight simulated seconds. Alternate 19 and 21 options for exactly 2,000 command predictions per active visit. Never branch into the simulator to decide which action to take. Only real completed outcomes enter the next decision. Keep all runs and all collisions. There are 12 × 2 × 4 × 2 × 2 = 384 visits per rule, 3,072 total including passive.

Report the final four seconds for each width and goal, including the delay split. Keep the two 40 ms conditions separate from ordinary control. Compare the first ten and last ten commands after reversal. Record command effort and contacts. Show paired differences from Rank and passive with 95% descriptive intervals from 20,000 resamples of twelve complete fit blocks, seed 11182. The two starts, all widths, timings and goal pairs within one fit always travel together. These intervals describe the diagnostic, with no promotion rule or multiplicity-adjusted inference. A positive change from Rank can still leave a method behind zero motion.

## Interpretation of the preplanned comparison

**Four independent axes transferred well with a fixed goal. Eight and sixteen exposed a recovery problem.** Slope earned 0.99034 and 0.97789 on the fixed four-axis goal at 0 and 40 ms. At eight axes, Rank and Slope still beat doing nothing in all twelve fit blocks when we averaged both goals and delays. Every active rule fell below the unmoving reference at sixteen axes on that combined endpoint. Even Slope, the highest mean at sixteen axes, trailed the reference by 0.10021. Its pooled advantage over Rank across all widths was 0.02200, with an interval spanning zero and seven wins in twelve fits.

The fixed and reversed goals show why this distinction matters. On sixteen fixed targets Slope still earned 0.30647 at 0 ms and 0.07026 at 40 ms. When the targets reversed it fell to −0.46015 and −0.41731 respectively. In the last ten decisions after a reversal, all seven active rules still averaged less than the unmoving reference at both eight and sixteen axes. The learned Direct proposal and its Solo variant also struggled at sixteen axes with fixed goals.

Increasing the number of axes also increases the number of sensor channels. The same 100 decisions now cover a larger number of hidden connections. This experiment cannot isolate sensory scaling, discovery of the actuator mapping, control quality or the short time to reach new targets. The two starts per fit give limited coverage. Comparisons among widths and all interval estimates here are exploratory.

### Why add a coasting comparison?

A controller that reaches the first target can start *farther* from the second target than one that never moves. After seeing the results, we added a [separate replay](data/axes-coast.npz) to distinguish that disadvantage from the effect of subsequent actions. For each of the 1,536 reversed visits, reproduce the first 51 commands and their resulting rewards exactly. From that same position, velocity and pending motor state issue only zero from decision 52 onward. The replay has no further forecasts. It cannot change what the active controller did or what it saw. All preplanned comparisons remain unchanged.

At eight axes, every rule improved on coasting, with average gains from 0.10639 to 0.21305 over decisions 52–100. At sixteen, Slope improved by 0.05367 and Uniform by 0.05171, each with ten positive fit blocks. Solo worsened the outcome by 0.06154. The other intervals crossed zero. The recovery problem takes two forms. Some controllers help from the position they reached, yet fail to recover enough within the remaining time. Solo can make things worse even from the same state. These gains compare each controller with coasting from its own history. They cannot establish which controller would recover best from one common starting state.

## Reproduction and evidence

Use the repository root and the NumPy environment. No training runtime is required. The [archive](data/axes.npz) contains fit and start identities, controller fingerprints, all 100 rewards per visit, prediction counts, contact totals and mean command effort. It stores cryptographic digests of the first 51 commands and of the complete command sequence. The independent physical random stream is 11181. Each method restarts its controller and menu generator at the same seed. The two goal conditions for each method and delay must match through the 51st **choice** and 50th **reward**.

The primary experiment took 5 minutes 18 seconds and the extra replay took 56 seconds using three low-priority CPU workers on a shared machine. The primary evidence covers 268,800 active choices and 5,376,000 candidate forecasts. Check the saved results, verify the tables and replay one complete group of 32 visits and 16 coasting follow-ups at sixteen axes using the archived models.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.proposals.axes --check
.venv/bin/python -W error -m lab.continual.proposals.axes --replay 1020 230000 16
.venv/bin/python -W error -m unittest -q lab.tests.test_proposals_axes
```

A full run writes 96 local files. Omit `--resume` to recompute every case. Use `--coast` to recompute and replace the extra replay, then `--publish` to validate both experiments and replace the primary archive and tables.

```sh
nice -n 10 .venv/bin/python -W error -m lab.continual.proposals.axes --run --resume --jobs 3
nice -n 10 .venv/bin/python -W error -m lab.continual.proposals.axes --coast --jobs 3
.venv/bin/python -W error -m lab.continual.proposals.axes --publish
```

## Results of independent control

### Final four seconds over all conditions

Positive differences favor the named method. Brackets give paired 95% intervals. Wins count complete training fits out of twelve. Higher reward is better. Zero reward corresponds to a root mean squared error of 0.6 on a single tick.

| Controller | Mean | vs Rank | Wins | vs passive | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank | +0.25445 | — | — | +0.26003 [+0.24002, +0.27834] | 12 |
| Direct | +0.13982 | -0.11463 [-0.16313, -0.06459] | 1 | +0.14540 [+0.10292, +0.18823] | 12 |
| Slope | +0.27645 | +0.02200 [-0.00378, +0.04843] | 7 | +0.28203 [+0.26041, +0.30360] | 12 |
| Hybrid | +0.17864 | -0.07581 [-0.11098, -0.04053] | 1 | +0.18422 [+0.14474, +0.22348] | 12 |
| Uniform | +0.26202 | +0.00756 [-0.01963, +0.03673] | 6 | +0.26759 [+0.23987, +0.29754] | 12 |
| Corners | +0.17610 | -0.07836 [-0.11807, -0.03576] | 2 | +0.18167 [+0.14993, +0.22088] | 12 |
| Solo | +0.08475 | -0.16970 [-0.22747, -0.11903] | 0 | +0.09033 [+0.03338, +0.13543] | 11 |
| Passive | -0.00558 | -0.26003 [-0.27834, -0.24002] | 0 | — | — |

### Does the result hold with more independent axes?

Each row averages both delays and both target conditions. Only the two-axis case falls within the motor counts seen during generation training. All four use a new mechanical implementation.

| Axes | Rank | Direct | Slope | Hybrid | Uniform | Corners | Solo | Passive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | +0.58950 | +0.57550 | +0.60138 | +0.57644 | +0.62606 | +0.60130 | +0.62981 | +0.00751 |
| 4 | +0.37349 | +0.40547 | +0.43981 | +0.39067 | +0.39752 | +0.41710 | +0.34133 | +0.01232 |
| 8 | +0.19661 | -0.03307 | +0.18981 | +0.02532 | +0.16082 | +0.00506 | -0.15811 | -0.01716 |
| 16 | -0.14178 | -0.38861 | -0.12518 | -0.27786 | -0.13634 | -0.31907 | -0.47401 | -0.02497 |

### Is acting better than remaining still?

Each difference compares an active method with the same unmoving starts. A win means a positive difference for the whole fit block at this width, averaged over both starts, delays and goals.

| Axes | Controller | vs passive | Wins |
| --- | ---: | ---: | ---: |
| 2 | Rank | +0.58199 [+0.53678, +0.63714] | 12 |
| 2 | Direct | +0.56800 [+0.47104, +0.65561] | 12 |
| 2 | Slope | +0.59387 [+0.54967, +0.63398] | 12 |
| 2 | Hybrid | +0.56894 [+0.49565, +0.63776] | 12 |
| 2 | Uniform | +0.61855 [+0.55374, +0.68713] | 12 |
| 2 | Corners | +0.59379 [+0.54899, +0.64027] | 12 |
| 2 | Solo | +0.62230 [+0.53897, +0.68803] | 12 |
| 4 | Rank | +0.36117 [+0.31975, +0.39628] | 12 |
| 4 | Direct | +0.39316 [+0.32800, +0.46888] | 12 |
| 4 | Slope | +0.42749 [+0.38417, +0.47084] | 12 |
| 4 | Hybrid | +0.37836 [+0.32684, +0.43540] | 12 |
| 4 | Uniform | +0.38520 [+0.33489, +0.43674] | 12 |
| 4 | Corners | +0.40479 [+0.34031, +0.47785] | 12 |
| 4 | Solo | +0.32901 [+0.27142, +0.38173] | 12 |
| 8 | Rank | +0.21377 [+0.17284, +0.24897] | 12 |
| 8 | Direct | -0.01591 [-0.07463, +0.03971] | 6 |
| 8 | Slope | +0.20697 [+0.17232, +0.24202] | 12 |
| 8 | Hybrid | +0.04248 [-0.02576, +0.11435] | 7 |
| 8 | Uniform | +0.17798 [+0.14860, +0.20698] | 12 |
| 8 | Corners | +0.02222 [-0.02891, +0.09078] | 7 |
| 8 | Solo | -0.14095 [-0.21075, -0.08094] | 1 |
| 16 | Rank | -0.11681 [-0.15809, -0.07847] | 0 |
| 16 | Direct | -0.36364 [-0.40914, -0.31328] | 0 |
| 16 | Slope | -0.10021 [-0.14168, -0.05777] | 2 |
| 16 | Hybrid | -0.25289 [-0.28675, -0.21666] | 0 |
| 16 | Uniform | -0.11137 [-0.15857, -0.06675] | 1 |
| 16 | Corners | -0.29411 [-0.33125, -0.25611] | 0 |
| 16 | Solo | -0.44904 [-0.51860, -0.37229] | 0 |

### Motor delay and changed goals

Mean over the final 50 commands for each combination of 24 starts. Delay is measured in milliseconds. Paired starts share their nominal goal and all 50 pre-intervention commands within each method.

| Axes | Delay | Goal | Rank | Direct | Slope | Hybrid | Uniform | Corners | Solo | Passive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | Fixed | +0.99756 | +0.99402 | +0.99775 | +0.99496 | +0.99719 | +0.99388 | +0.98372 | +0.00751 |
| 2 | 0 | Reverse | +0.16982 | +0.23701 | +0.25842 | +0.25879 | +0.34072 | +0.15622 | +0.23556 | +0.00751 |
| 2 | 40 | Fixed | +0.99555 | +0.99014 | +0.99607 | +0.98932 | +0.99572 | +0.98734 | +0.97609 | +0.00751 |
| 2 | 40 | Reverse | +0.19506 | +0.08085 | +0.15328 | +0.06270 | +0.17060 | +0.26776 | +0.32386 | +0.00751 |
| 4 | 0 | Fixed | +0.96830 | +0.94436 | +0.99034 | +0.93058 | +0.96339 | +0.94171 | +0.88411 | +0.01232 |
| 4 | 0 | Reverse | -0.17163 | +0.04992 | -0.03993 | -0.13150 | -0.07682 | -0.00189 | -0.13320 | +0.01232 |
| 4 | 40 | Fixed | +0.95756 | +0.87026 | +0.97789 | +0.84969 | +0.95176 | +0.86000 | +0.79838 | +0.01232 |
| 4 | 40 | Reverse | -0.26028 | -0.24265 | -0.16907 | -0.08609 | -0.24825 | -0.13141 | -0.18400 | +0.01232 |
| 8 | 0 | Fixed | +0.83408 | +0.57270 | +0.86073 | +0.62373 | +0.80543 | +0.64510 | +0.21109 | -0.01716 |
| 8 | 0 | Reverse | -0.40410 | -0.45178 | -0.40565 | -0.46134 | -0.43107 | -0.33274 | -0.37852 | -0.01716 |
| 8 | 40 | Fixed | +0.80204 | +0.21982 | +0.76046 | +0.35222 | +0.71970 | +0.12625 | +0.04572 | -0.01716 |
| 8 | 40 | Reverse | -0.44559 | -0.47303 | -0.45630 | -0.41334 | -0.45077 | -0.41836 | -0.51073 | -0.01716 |
| 16 | 0 | Fixed | +0.29850 | -0.18150 | +0.30647 | -0.00573 | +0.28962 | -0.03135 | -0.35322 | -0.02497 |
| 16 | 0 | Reverse | -0.46832 | -0.50796 | -0.46015 | -0.47671 | -0.42110 | -0.47268 | -0.56194 | -0.02497 |
| 16 | 40 | Fixed | +0.04971 | -0.35090 | +0.07026 | -0.13174 | +0.03567 | -0.26339 | -0.38624 | -0.02497 |
| 16 | 40 | Reverse | -0.44699 | -0.51406 | -0.41731 | -0.49725 | -0.44954 | -0.50887 | -0.59463 | -0.02497 |

### Recovery and actuator use

The first three measurements use only reversed visits. Before covers the first 50 decisions, early covers 51–60 and late covers 91–100. The last two measurements use all visits over all decisions. Effort is the mean squared motor command. Contact is the fraction of all axis-ticks clipped at a rail. Continued pushing at a rail counts repeatedly.

| Controller | Before | Early | Late | Effort | Contact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank | +0.47089 | -0.56652 | +0.18396 | 0.31533 | 0.321% |
| Direct | +0.35454 | -0.55378 | +0.11904 | 0.63152 | 1.105% |
| Slope | +0.47902 | -0.55853 | +0.22050 | 0.36125 | 0.348% |
| Hybrid | +0.39063 | -0.58382 | +0.19609 | 0.60081 | 0.910% |
| Uniform | +0.46953 | -0.55542 | +0.21709 | 0.33718 | 0.283% |
| Corners | +0.34367 | -0.54674 | +0.20666 | 0.73841 | 0.679% |
| Solo | +0.29558 | -0.52349 | +0.07520 | 0.71820 | 2.206% |
| Passive | -0.00558 | -0.00558 | -0.00558 | 0.00000 | 0.000% |

The same late window, commands 91–100 after a target reversal, split by width. Each entry averages both delays.

| Axes | Rank | Direct | Slope | Hybrid | Uniform | Corners | Solo | Passive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | +0.89752 | +0.75534 | +0.91626 | +0.89662 | +0.96249 | +0.87891 | +0.85941 | +0.00751 |
| 4 | +0.39077 | +0.41049 | +0.50340 | +0.48233 | +0.46172 | +0.44699 | +0.30291 | +0.01232 |
| 8 | -0.17193 | -0.22920 | -0.16794 | -0.20640 | -0.20115 | -0.08269 | -0.28213 | -0.01716 |
| 16 | -0.38052 | -0.46046 | -0.36972 | -0.38818 | -0.35468 | -0.41655 | -0.57937 | -0.02497 |

### Post hoc control for the starting position at reversal

Each controller sees the reversed target after its 51st action. Compare its subsequent rewards over decisions 52–100 with a replay that switches its motors to zero for those decisions. The replay still carries momentum and any delayed force. Positive values mean that continued action helped from the actual position reached. Wins count complete fit blocks out of twelve.

| Axes | Controller | Gain over coasting | Wins |
| --- | ---: | ---: | ---: |
| 2 | Rank | +0.78490 [+0.67438, +0.90307] | 12 |
| 2 | Direct | +0.75051 [+0.58461, +0.89919] | 12 |
| 2 | Slope | +0.80545 [+0.72963, +0.88299] | 12 |
| 2 | Hybrid | +0.73351 [+0.61188, +0.84754] | 12 |
| 2 | Uniform | +0.86867 [+0.76389, +0.97163] | 12 |
| 2 | Corners | +0.81053 [+0.68924, +0.92983] | 12 |
| 2 | Solo | +0.86489 [+0.72777, +0.97103] | 12 |
| 4 | Rank | +0.35400 [+0.26149, +0.43336] | 12 |
| 4 | Direct | +0.48279 [+0.35808, +0.61658] | 12 |
| 4 | Slope | +0.49273 [+0.40214, +0.58832] | 12 |
| 4 | Hybrid | +0.45903 [+0.38557, +0.54266] | 12 |
| 4 | Uniform | +0.41706 [+0.30672, +0.53894] | 12 |
| 4 | Corners | +0.52324 [+0.41566, +0.63646] | 12 |
| 4 | Solo | +0.36880 [+0.27703, +0.45549] | 12 |
| 8 | Rank | +0.15341 [+0.08992, +0.21570] | 11 |
| 8 | Direct | +0.13137 [+0.07562, +0.18758] | 11 |
| 8 | Slope | +0.14273 [+0.09363, +0.19522] | 12 |
| 8 | Hybrid | +0.16599 [+0.08830, +0.24099] | 11 |
| 8 | Uniform | +0.13227 [+0.09113, +0.17692] | 12 |
| 8 | Corners | +0.21305 [+0.16194, +0.27716] | 12 |
| 8 | Solo | +0.10639 [+0.06007, +0.15202] | 11 |
| 16 | Rank | +0.03586 [-0.00460, +0.07205] | 9 |
| 16 | Direct | +0.01046 [-0.06214, +0.06376] | 9 |
| 16 | Slope | +0.05367 [+0.03107, +0.07641] | 10 |
| 16 | Hybrid | +0.03380 [-0.03532, +0.08429] | 10 |
| 16 | Uniform | +0.05171 [+0.01080, +0.08338] | 10 |
| 16 | Corners | +0.01196 [-0.06681, +0.06869] | 9 |
| 16 | Solo | -0.06154 [-0.12715, -0.00914] | 3 |

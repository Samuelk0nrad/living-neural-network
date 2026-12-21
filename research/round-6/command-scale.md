# When do smaller commands help?

**A learned penalty reduced crashes on both drones across all three fits. The average reward gain disappeared when every fit ran on every development case.** Keep it as a research comparison. The present model remains unchanged.

The leading rule uses the same 25 proposals and two forecast steps as greedy control. It becomes more cautious when recent experience has exposed errors in both its motion and reward forecasts. A single coefficient learned from generated worlds applies to every body, with no simulator state or task-specific conditions.

## Results that survived a broader comparison

In the first development screen, the learned rule `relJoint-5` beat greedy by **+0.01972** mean reward, with 47 wins in 84 paired visits. It improved five of seven body means and all three four-seed blocks. Each fit originally ran on a different block. Crossing all three fits with every seed changed the picture.

| Body | Greedy reward | Learned reward | Change | Crashes or falls, greedy → learned |
|---|---:|---:|---:|---:|
| Polar arm | 0.4703 | 0.4463 | −0.0240 | 0 → 0 |
| Arm | 0.0188 | −0.0424 | −0.0611 | 0 → 0 |
| Planar drone | −0.8581 | −0.8465 | +0.0116 | 452 → 412 |
| Cart and pole | −0.1346 | −0.1330 | +0.0016 | 398 → 398 |
| Tracker | 0.6085 | 0.5839 | −0.0246 | 0 → 0 |
| Quadcopter | −0.5224 | −0.4353 | +0.0871 | 364 → 305 |
| Rover | 0.4736 | 0.4841 | +0.0105 | 0 → 0 |
| **All 252 visits** | **0.00800** | **0.00815** | **+0.00015** | **1,214 → 1,115** |

The per-fit reward changes were −0.01335, −0.00299 and +0.01679. Every fit reduced crashes on each drone. All 99 fewer events came from flight, and the total cart falls were unchanged. Giving the controller less authority can reduce crashes even when it fails to make useful progress. In the initial screen the zero-command reference outscored greedy on **all three bodies with failures** and beat the learned rule on all three too. Doing nothing was extremely poor overall at −0.5751. A zero command is the all-zero motor vector, which can still produce motion on a physical body.

**Recommendation.** Keep the immediate greedy controller as the reference. In future comparisons require gains against zero on the two drones and cart before claiming robust control. Check improvements against multiple independent fits on identical cases, and measure progress toward the goal separately from time spent recovering. This study used only development instances for comparisons. It establishes no unseen-task result.

## The learned rule

Let `Q(a)` be the predicted mean reward over two steps holding command `a`. Let `P(a)` be the mean squared motor command across wires. Define `s` as the population standard deviation of `Q` over the current menu. The two running errors `X` and `Y` start at zero.

- `X` is the cumulative average squared error of the chosen command's first predicted change in sensor readings, averaged over anonymous sensors.
- `Y` is the cumulative average squared error of that same command's first predicted reward.
- For `relJoint-5`, maximize `Q(a) − Q(0) − λ s X Y P(a)`. Ties use the first menu index. The learned coefficient was `1778.2794100389228`. The factors multiply small quantities. Its magnitude alone does not give the effective penalty.
- Update the two means only after observing the chosen command's actual outcome. The initial decision has no penalty. Reuse the first prediction already computed during the two-step plan. The running errors are local to the 200-decision visit. Neural weights never change during control.

The forecasts in the [runner](../../lab/continual/command_scale.py) use the ordinary centered motion network, the `2-zero-1.0` development snapshots and `selection.configure(net, "p0.001")`. Each decision starts from the same anonymous sensor and reward history available to the controller. No body identity, failure flag, branch outcome or future observation enters the live ranking. Every active rule scores 25 proposed vectors, zero plus 12 seeded draws and their exact negatives. Each uses one 4,058-parameter model and two batched network steps, or 50 forecast endpoints per decision. The new scalar rule adds simple reductions, arithmetic and two running error values. Inference time was not benchmarked.

## What was learned and how

Only generated-world outcomes determine calibration weights. Each original calibration pass uses 16 independent worlds for each of four shapes, four training families and three fits. That gives 768 worlds. Half follow greedy control while the rest use random commands with a per-trajectory amplitude sampled uniformly in log space between 1/16 and 1. At 0, 2, 8 and 16 completed steps the generator clones the state, tries each command twice and appends three neutral commands. The learner sees the history before these branches. They supply 3,072 matched menus, 76,800 sequences and 384,000 simulated branch decisions plus 12,288 prefix decisions. All fits contribute to a single calibration for each rule. Repeated original calibration passes use the same generator stream, so their examples are duplicates.

The number after the last dash of a learned rule is the length of the target return, averaged without discount. At inference every rule retains the two-step forecast. For single-coefficient rules, choose λ maximizing observed generated return of the command selected on each menu, averaged across all menus. Include zero in every grid and break ties toward the lowest λ. The three regression variants instead use ridge regression on each nonzero proposal's measured return difference from zero. Each column is divided by its root mean square before fitting, with a penalty of 0.01 relative to the number of examples. No outcomes on the seven evaluation bodies enter these fits. The decision to explore additional rule families followed earlier development results.

A second generator stream with four times as many new worlds provided 12,288 menus and 1,536,000 branch decisions. Repeating the five-step relative joint fit selected the **same λ**. The two-step fit moved from 3.1623 to 56.234, showing substantial sensitivity at shorter horizons. Repeating calibration checks fit stability. The evaluation still reused the same 12 development seeds.

## Interpreting the full sweep

Each primary rule covers four simulation seeds for each fit 330–332, in consecutive blocks from 43000 to 43011. Seven bodies, 12 seeds and 200 decisions each give 16,800 decisions per row. All decisions plan from the start with no random replacements. The 54 main rows, six crossed rows and four recalibration rows give 1,075,200 evaluation decisions in total, including repeated controls. They are dependent comparisons. There are also duplicate policies when distinct targets choose identical weights. The primary sweep includes many alternatives, so its best local score is optimistic.

- `zero` bypasses planning. `greedy` uses the original full-range menu. `half` through `tiny` multiply all commands by 1/2, 1/4, 1/8, 1/16 and 1/32. `mixed` uses four pairs at each of 1, 1/4 and 1/16. `small-mix` uses 1/4, 1/16 and 1/64. Only these seven scale variants change the proposed vectors. Counts never change.
- `l2-k` subtracts a fixed `10^(-k) P(a)`. The learned `global` and `relative` subtract `λ P(a)` and `λ s P(a)`. Their grids use 25 log-spaced positive values from 10⁻⁶ to 1 and from 10⁻³ to 10 respectively.
- `ridge` fits predicted gain and effort. `history` adds effort interactions with menu spread, mean and standard deviation of recent observed rewards, root mean square normalized sensor change and mean squared past actions. `paired` adds the average predicted gain over opposite actions and the motor-wise mean product with the last action. The full coefficient vectors are saved in the result JSON.
- `motion2` multiplies effort by the mean square normalized sensor change from the original eight-step history. `motion4` squares that multiplier. `innovation` uses the mean square difference of successive normalized changes. `variation` uses variance of the valid observed rewards. Their grids use 33 log-spaced positive values from 10⁻⁶ to 10².
- `sensor2`, `sensor4`, `reward2`, `reward4` and `joint` multiply effort by `X`, `X²`, `Y`, `Y²` and `XY` respectively. Each grid has 49 positive values from 10⁻⁶ to 10⁶. `relSensor`, `relReward` and `relJoint` use `s X`, `s Y` and `s X Y` with 49 positive values from 10⁻³ to 10⁹. All positive grids are geometric.
- Each body entry is mean reward over 12 visits. Where shown, the second number counts crashes or falls. Events sums those counts, power is mean squared motor command, and zero % counts the steps with an all-zero command. Coefficients in the tables are rounded.

### Untrained controls and changes to command size

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero` | – | -0.5751 | 318 | 0.0000 | 100.0 | -0.6822 | -0.7054 | -0.8320 / 108 | -0.0857 / 126 | -0.4985 | -0.2990 / 84 | -0.9227 |
| `greedy` | – | -0.0045 | 412 | 0.4364 | 4.0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| `half` | – | -0.0907 | 379 | 0.1338 | 0.6 | 0.2978 | -0.1104 | -0.8426 / 136 | -0.0923 / 127 | 0.5104 | -0.4894 / 116 | 0.0917 |
| `quarter` | – | -0.3724 | 348 | 0.0370 | 0.1 | -0.5825 | -0.2535 | -0.8316 / 116 | -0.0620 / 124 | -0.0159 | -0.4668 / 108 | -0.3945 |
| `eighth` | – | -0.5165 | 328 | 0.0096 | 0.0 | -0.6380 | -0.4727 | -0.8343 / 110 | -0.0447 / 121 | -0.4969 | -0.4165 / 97 | -0.7126 |
| `sixteenth` | – | -0.5630 | 327 | 0.0024 | 0.0 | -0.6010 | -0.6027 | -0.8353 / 108 | -0.0909 / 127 | -0.5277 | -0.3710 / 92 | -0.9122 |
| `tiny` | – | -0.5613 | 316 | 0.0006 | 0.0 | -0.5310 | -0.6881 | -0.8301 / 108 | -0.0776 / 127 | -0.5572 | -0.3218 / 81 | -0.9232 |
| `mixed` | – | -0.0162 | 403 | 0.3459 | 0.1 | 0.4493 | 0.0242 | -0.8577 / 148 | -0.1303 / 131 | 0.5528 | -0.5259 / 124 | 0.3741 |
| `small-mix` | – | -0.4007 | 350 | 0.0293 | 0.0 | -0.5004 | -0.2921 | -0.8367 / 116 | -0.1103 / 130 | -0.1572 | -0.4381 / 104 | -0.4699 |
| `l2-5` | 1e-05 | 0.0052 | 407 | 0.4255 | 4.4 | 0.4653 | 0.0417 | -0.8567 / 152 | -0.1604 / 136 | 0.6236 | -0.5143 / 119 | 0.4375 |
| `l2-4` | 0.0001 | -0.0001 | 403 | 0.4143 | 6.2 | 0.4573 | 0.0143 | -0.8609 / 150 | -0.1735 / 137 | 0.6021 | -0.4920 / 116 | 0.4517 |
| `l2-3` | 0.001 | -0.0678 | 396 | 0.3366 | 16.0 | 0.3220 | -0.1545 | -0.8560 / 150 | -0.1455 / 134 | 0.5959 | -0.4691 / 112 | 0.2326 |
| `l2-2` | 0.01 | -0.3595 | 382 | 0.1492 | 51.0 | 0.0338 | -0.6741 | -0.8502 / 132 | -0.2620 / 148 | 0.4487 | -0.4442 / 102 | -0.7688 |
| `l2-1` | 0.1 | -0.5969 | 336 | 0.0189 | 90.2 | -0.6820 | -0.7054 | -0.8320 / 108 | -0.1637 / 137 | -0.4808 | -0.3917 / 91 | -0.9228 |

### Global and regression fits

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `global-2` | 0.001 | -0.0678 | 396 | 0.3366 | 16.0 | 0.3220 | -0.1545 | -0.8560 / 150 | -0.1455 / 134 | 0.5959 | -0.4691 / 112 | 0.2326 |
| `global-5` | 0.0056234 | -0.2320 | 389 | 0.2039 | 39.3 | 0.1973 | -0.5739 | -0.8506 / 138 | -0.2158 / 144 | 0.5727 | -0.4443 / 107 | -0.3096 |
| `relative-2` | 0.014678 | -0.0043 | 416 | 0.4313 | 4.2 | 0.4463 | 0.0249 | -0.8519 / 151 | -0.1878 / 138 | 0.6212 | -0.5384 / 127 | 0.4556 |
| `relative-5` | 1 | -0.0248 | 406 | 0.2828 | 8.0 | 0.4135 | 0.0384 | -0.8468 / 144 | -0.1839 / 140 | 0.5550 | -0.5223 / 122 | 0.3729 |
| `ridge-2` | fit | -0.2361 | 382 | 0.1978 | 39.6 | 0.2213 | -0.5812 | -0.8439 / 133 | -0.2484 / 147 | 0.5411 | -0.4359 / 102 | -0.3059 |
| `ridge-5` | fit | -0.5746 | 344 | 0.0488 | 79.8 | -0.6735 | -0.6930 | -0.8335 / 110 | -0.1973 / 139 | -0.2787 | -0.4194 / 95 | -0.9269 |
| `history-2` | fit | -0.0534 | 423 | 0.2986 | 36.3 | 0.3764 | 0.0696 | -0.8542 / 151 | -0.3142 / 152 | 0.3800 | -0.5024 / 120 | 0.4712 |
| `history-5` | fit | -0.1526 | 436 | 0.2506 | 46.3 | 0.2819 | -0.1269 | -0.8617 / 158 | -0.3483 / 159 | 0.1862 | -0.5093 / 119 | 0.3102 |
| `paired-2` | fit | -0.1507 | 423 | 0.3217 | 30.4 | 0.3385 | -0.1840 | -0.8635 / 150 | -0.3080 / 155 | 0.3229 | -0.5056 / 118 | 0.1445 |
| `paired-5` | fit | -0.2275 | 415 | 0.2777 | 42.1 | 0.0654 | -0.2168 | -0.8522 / 146 | -0.3164 / 154 | 0.2137 | -0.4835 / 115 | -0.0030 |

### Recent sensor and reward variation

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motion2-2` | 0 | -0.0045 | 412 | 0.4364 | 4.0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| `motion2-5` | 0.017783 | -0.0763 | 403 | 0.2297 | 23.2 | 0.3092 | -0.2242 | -0.8460 / 144 | -0.1752 / 137 | 0.4847 | -0.5269 / 122 | 0.4440 |
| `motion4-2` | 0 | -0.0045 | 412 | 0.4364 | 4.0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| `motion4-5` | 0.0056234 | -0.0559 | 407 | 0.2938 | 16.2 | 0.4016 | -0.2239 | -0.8555 / 145 | -0.2072 / 141 | 0.5487 | -0.5005 / 121 | 0.4454 |
| `innovation-2` | 0 | -0.0045 | 412 | 0.4364 | 4.0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| `innovation-5` | 0.017783 | -0.1384 | 401 | 0.2073 | 29.1 | 0.0775 | -0.3253 | -0.8526 / 135 | -0.2568 / 146 | 0.4040 | -0.5303 / 120 | 0.5146 |
| `variation-2` | 0 | -0.0045 | 412 | 0.4364 | 4.0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| `variation-5` | 0.56234 | -0.0277 | 403 | 0.2885 | 19.2 | 0.3891 | -0.0639 | -0.8552 / 150 | -0.1333 / 130 | 0.5797 | -0.5173 / 123 | 0.4068 |

### Past prediction errors

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sensor2-2` | 0 | -0.0045 | 412 | 0.4364 | 4.0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| `sensor2-5` | 0.056234 | -0.0135 | 391 | 0.3565 | 11.5 | 0.4713 | -0.1305 | -0.8542 / 148 | -0.1523 / 135 | 0.5976 | -0.4637 / 108 | 0.4369 |
| `sensor4-2` | 1 | -0.0243 | 401 | 0.3704 | 10.7 | 0.4373 | -0.1056 | -0.8568 / 147 | -0.2054 / 140 | 0.6200 | -0.4950 / 114 | 0.4355 |
| `sensor4-5` | 1 | -0.0243 | 401 | 0.3704 | 10.7 | 0.4373 | -0.1056 | -0.8568 / 147 | -0.2054 / 140 | 0.6200 | -0.4950 / 114 | 0.4355 |
| `reward2-2` | 0.001 | 0.0044 | 399 | 0.4094 | 6.1 | 0.4575 | 0.0172 | -0.8614 / 151 | -0.1581 / 135 | 0.6284 | -0.4909 / 113 | 0.4380 |
| `reward2-5` | 0.056234 | -0.0209 | 389 | 0.2584 | 23.6 | 0.4507 | -0.2191 | -0.8583 / 148 | -0.1725 / 138 | 0.5565 | -0.4380 / 103 | 0.5342 |
| `reward4-2` | 0.01 | -0.0021 | 402 | 0.3875 | 7.4 | 0.4627 | -0.0098 | -0.8520 / 151 | -0.2050 / 139 | 0.6293 | -0.4735 / 112 | 0.4336 |
| `reward4-5` | 0.1 | -0.0097 | 399 | 0.3174 | 16.4 | 0.4491 | -0.0600 | -0.8599 / 151 | -0.1695 / 137 | 0.6173 | -0.4538 / 111 | 0.4091 |
| `joint-2` | 0.017783 | 0.0082 | 402 | 0.4138 | 6.0 | 0.4641 | 0.0140 | -0.8529 / 150 | -0.1595 / 136 | 0.6279 | -0.4718 / 116 | 0.4355 |
| `joint-5` | 56.234 | -0.0889 | 341 | 0.1314 | 56.1 | 0.4474 | -0.4914 | -0.8411 / 122 | -0.1220 / 132 | 0.3041 | -0.3614 / 87 | 0.4423 |

### Intermediate targets and relative penalties

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `joint-3` | 3.1623 | -0.0301 | 383 | 0.2646 | 26.1 | 0.4617 | -0.2821 | -0.8465 / 145 | -0.1718 / 137 | 0.6163 | -0.4247 / 101 | 0.4366 |
| `joint-4` | 3.1623 | -0.0301 | 383 | 0.2646 | 26.1 | 0.4617 | -0.2821 | -0.8465 / 145 | -0.1718 / 137 | 0.6163 | -0.4247 / 101 | 0.4366 |
| `reward2-3` | 0.0056234 | -0.0051 | 395 | 0.3750 | 8.3 | 0.4316 | -0.0126 | -0.8561 / 151 | -0.1526 / 133 | 0.5996 | -0.4782 / 111 | 0.4329 |
| `reward2-4` | 0.0056234 | -0.0051 | 395 | 0.3750 | 8.3 | 0.4316 | -0.0126 | -0.8561 / 151 | -0.1526 / 133 | 0.5996 | -0.4782 / 111 | 0.4329 |
| `reward4-3` | 0.031623 | -0.0022 | 400 | 0.3542 | 10.1 | 0.4614 | -0.0296 | -0.8651 / 152 | -0.1758 / 137 | 0.6285 | -0.4764 / 111 | 0.4413 |
| `reward4-4` | 0.1 | -0.0097 | 399 | 0.3174 | 16.4 | 0.4491 | -0.0600 | -0.8599 / 151 | -0.1695 / 137 | 0.6173 | -0.4538 / 111 | 0.4091 |
| `relSensor-2` | 0.1 | -0.0118 | 416 | 0.4362 | 4.1 | 0.4640 | -0.0265 | -0.8516 / 151 | -0.1984 / 140 | 0.6280 | -0.5334 / 125 | 0.4355 |
| `relSensor-5` | 100 | -0.0161 | 397 | 0.2132 | 9.7 | 0.4097 | 0.0078 | -0.8445 / 133 | -0.2289 / 143 | 0.5901 | -0.5223 / 121 | 0.4755 |
| `relReward-2` | 0.031623 | -0.0034 | 411 | 0.4345 | 3.9 | 0.4637 | 0.0074 | -0.8539 / 150 | -0.1594 / 136 | 0.6152 | -0.5334 / 125 | 0.4364 |
| `relReward-5` | 17.783 | 0.0046 | 392 | 0.2195 | 13.4 | 0.4477 | -0.0255 | -0.8505 / 143 | -0.1268 / 131 | 0.5726 | -0.5132 / 118 | 0.5280 |
| `relJoint-2` | 3.1623 | 0.0075 | 406 | 0.4291 | 4.2 | 0.4637 | 0.0265 | -0.8561 / 150 | -0.0970 / 128 | 0.6170 | -0.5368 / 128 | 0.4355 |
| `relJoint-5` | 1778.3 | 0.0153 | 368 | 0.1946 | 23.6 | 0.4742 | -0.0434 | -0.8440 / 138 | -0.1141 / 131 | 0.5912 | -0.4029 / 99 | 0.4458 |

### Every fit on all 12 development seeds

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `greedy` 330 | – | 0.0210 | 396 | 0.4265 | 3.9 | 0.4401 | 0.0239 | -0.8571 / 151 | -0.0850 / 127 | 0.6056 | -0.4833 / 118 | 0.5026 |
| `greedy` 331 | – | 0.0314 | 409 | 0.4363 | 3.2 | 0.5277 | 0.0323 | -0.8579 / 153 | -0.1342 / 133 | 0.6492 | -0.5332 / 123 | 0.5355 |
| `greedy` 332 | – | -0.0283 | 409 | 0.4449 | 3.5 | 0.4430 | 0.0001 | -0.8593 / 148 | -0.1845 / 138 | 0.5707 | -0.5508 / 123 | 0.3826 |
| `relJoint-5` 330 | 1778.3 | 0.0076 | 361 | 0.1895 | 24.2 | 0.4066 | -0.0718 | -0.8478 / 136 | -0.1301 / 132 | 0.5844 | -0.3846 / 93 | 0.4966 |
| `relJoint-5` 331 | 1778.3 | 0.0284 | 378 | 0.1923 | 21.5 | 0.5020 | -0.0138 | -0.8441 / 136 | -0.1341 / 133 | 0.6030 | -0.4658 / 109 | 0.5512 |
| `relJoint-5` 332 | 1778.3 | -0.0115 | 376 | 0.2034 | 22.8 | 0.4302 | -0.0415 | -0.8477 / 140 | -0.1349 / 133 | 0.5642 | -0.4556 / 103 | 0.4045 |

### Four times as many new generated worlds

| Rule | λ | Mean | Events | Power | Zero % | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `relJoint-2` | 56.234 | -0.0133 | 410 | 0.3837 | 4.2 | 0.4587 | -0.0160 | -0.8476 / 147 | -0.2043 / 139 | 0.6097 | -0.5290 / 124 | 0.4356 |
| `relJoint-3` | 562.34 | 0.0063 | 395 | 0.2552 | 9.2 | 0.4828 | 0.0167 | -0.8451 / 142 | -0.1341 / 134 | 0.5974 | -0.5085 / 119 | 0.4351 |
| `relJoint-4` | 562.34 | 0.0063 | 395 | 0.2552 | 9.2 | 0.4828 | 0.0167 | -0.8451 / 142 | -0.1341 / 134 | 0.5974 | -0.5085 / 119 | 0.4351 |
| `relJoint-5` | 1778.3 | 0.0153 | 368 | 0.1946 | 23.6 | 0.4742 | -0.0434 | -0.8440 / 138 | -0.1141 / 131 | 0.5912 | -0.4029 / 99 | 0.4458 |


## Reproduction

Run from the repository root with the development weights in `lab/.cache/r6/delayed`. The optional first block recreates any missing snapshots with the original generator. The runner recalibrates the reward correction after loading. It writes one JSON file per stage with all per-visit measurements, including power, zero counts, crashes, early and late scores. Calibration stages also store the coefficient vectors.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - <<'PY'
from lab.continual import command_scale as cs, delayed_effect, demo, screen

for i in screen.INITS:
    path = cs.CACHE / f"2-zero-1.0-{i}.npz"
    if not path.exists():
        base, _ = delayed_effect.fit(i, 2, "zero", 1.0)
        demo.save(base, path)
PY
.venv/bin/python -W error -m unittest lab.tests.test_command_scale
folder=lab/.cache/r6/scale
.venv/bin/python -m lab.continual.command_scale --jobs 5 --output "$folder/grid.json"
for stage in learned adaptive surprise middle cross replicate
do
  .venv/bin/python -m lab.continual.command_scale --jobs 5 --output "$folder/$stage.json" "--$stage"
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from lab.continual import command_scale as cs

folder = Path("lab/.cache/r6/scale")
stages = ("grid", "learned", "adaptive", "surprise", "middle", "cross", "replicate")
data = {s: json.loads((folder / f"{s}.json").read_text()) for s in stages}
summary = {s: list(cs.summarize(payload["runs"])) for s, payload in data.items()}
(folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
PY
```

To reproduce just one shortlisted visit without the full sweep, run the following with the three original development weights available.

```python
from lab.continual import command_scale as cs, screen

rule = "relJoint-5"
calibration = cs.fit(rules=(rule,))[rule]
seed = 43000
print(cs.visit(cs.load(330), screen.body("quad", seed), seed, rule, calibration))
```

The [tests](../../lab/tests/test_command_scale.py) cover fixed proposal budgets, unchanged greedy and zero references, two network calls per decision, observed-only error updates, generated fork isolation, ranking calibration, invalid inputs and separation of fixed-fit controls. Recomputing all 40 original generated calibration vectors with the final code reproduced the fitted coefficients. The matching cells of the crossed experiment reproduced every primary visit summary exactly.

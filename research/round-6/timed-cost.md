# Can an error penalty preserve the gains from faster control?

**At 80 ms, the existing penalty reduced crashes and falls from 402 to 372 across 84 visits. Average reward fell from 0.03625 to 0.02531.** Relearning the coefficient on 80 ms generated worlds brought the count down to 364 with a mean reward of 0.02053. Every tested scalar cost scored below greedy control at the faster rate.

The original penalty kept about 73% of the 0.04071 reward gain from moving from 100 ms greedy control to 80 ms greedy control. The refitted five-step penalty kept about 61%. Both protected the drones while degrading the mean reward of the other five bodies. Keep the 80 ms greedy policy as the reference for a shared controller. A lower total event count can hide weaker balance control.

For a comparison with an already penalized controller, the 80 ms refit edged out the original 100 ms cost by 0.00527 reward and four fewer failures. It won 48 of 84 paired visits. The changes in reward by fit were +0.02085, −0.00703 and +0.00199. That small aggregate gain depends heavily on the first fit.

## The paired comparison

Each row covers the same 84 twenty-second visits. Changes and wins compare the penalized policy with greedy control at its own rate. A win is strictly higher whole-visit reward on the same fit, body and simulation seed. Events count crashes or falls, which can occur more than once in a visit. The horizon in each calibration name gives the length of the generated target. Every live decision still forecasts two steps.

| Interval | Calibration | λ | Reward | Change | Wins | Crashes or falls | Fit 330 Δ | Fit 331 Δ | Fit 332 Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 ms | Greedy | 0 | 0.03625 | – | – | 402 | – | – | – |
| 80 ms | Original five-step | 1778.28 | 0.02531 | −0.01094 | 45 | 372 | −0.0045 | −0.0169 | −0.0114 |
| 80 ms | 80 ms two-step | 177.83 | 0.01049 | −0.02576 | 38 | 402 | −0.0354 | −0.0147 | −0.0272 |
| 80 ms | 80 ms three- or four-step | 1000 | 0.01521 | −0.02104 | 37 | 384 | −0.0116 | −0.0157 | −0.0358 |
| 80 ms | 80 ms five-step | 3162.28 | 0.02053 | −0.01571 | 41 | 364 | +0.0102 | −0.0232 | −0.0342 |
| 80 ms | Original with shrinkage | 1778.28 | 0.02761 | −0.00863 | 47 | 380 | −0.0057 | −0.0137 | −0.0065 |
| 100 ms | Greedy | 0 | −0.00446 | – | – | 412 | – | – | – |
| 100 ms | Original five-step | 1778.28 | 0.01526 | +0.01972 | 47 | 368 | +0.0362 | +0.0149 | +0.0082 |
| 100 ms | 80 ms two-step | 177.83 | 0.00575 | +0.01021 | 41 | 410 | +0.0100 | +0.0037 | +0.0169 |
| 100 ms | 80 ms three- or four-step | 1000 | 0.00391 | +0.00837 | 38 | 385 | +0.0309 | +0.0304 | −0.0362 |
| 100 ms | 80 ms five-step | 3162.28 | −0.01611 | −0.01165 | 41 | 357 | −0.0106 | −0.0049 | −0.0195 |
| 100 ms | Original with shrinkage | 1778.28 | −0.00255 | +0.00191 | 50 | 371 | +0.0035 | +0.0008 | +0.0014 |

The 100 ms control reproduces the [earlier study](command-scale.md) on the same four seeds per fit. In that study the apparent 100 ms reward gain almost disappeared when each fit was evaluated on every development seed. This follow-up stays within the assigned four seeds per fit. Three fitted networks and disjoint seed blocks leave training variation and case variation entangled.

## Where the score changes at 80 ms

Each row averages 12 visits. Both penalties here use a five-step generated target.

| Body | Greedy | Original λ | Change | Refit λ | Change | Events, greedy → original → refit |
|---|---:|---:|---:|---:|---:|---:|
| Polar arm | 0.5104 | 0.4771 | −0.0334 | 0.4620 | −0.0484 | 0 → 0 → 0 |
| Arm | 0.1043 | 0.0417 | −0.0626 | 0.0332 | −0.0711 | 0 → 0 → 0 |
| Planar drone | −0.8619 | −0.8466 | +0.0153 | −0.8425 | +0.0194 | 155 → 136 → 135 |
| Cart and pole | −0.0428 | −0.1023 | −0.0595 | −0.1198 | −0.0771 | 122 → 129 → 129 |
| Tracker | 0.6791 | 0.6612 | −0.0179 | 0.6247 | −0.0545 | 0 → 0 → 0 |
| Quadcopter | −0.5396 | −0.4503 | +0.0893 | −0.4131 | +0.1265 | 125 → 107 → 100 |
| Rover | 0.4041 | 0.3965 | −0.0076 | 0.3993 | −0.0048 | 0 → 0 → 0 |

With the original coefficient the drones won 23 of 24 visits by reward, with 37 fewer crashes. Seven additional cart falls brought the net improvement to 30. The refit prevented 45 drone crashes with the same seven extra cart falls. Fewer failures alone do not measure progress toward the goal. The [earlier zero-command reference](command-scale.md) also cautions that simply reducing motion can help on the flight cases.

The original cost had a particularly large effect early. Across bodies, the reward change was −0.10127 in the first five seconds and +0.00475 in the last ten seconds. On the cart those figures were −0.62536 and +0.11883. Early cart reward fell in all 12 visits. The arm had a different pattern, losing 0.00301 early and 0.12245 late. At 80 ms the five-second boundary splits a decision. These windows weight its reward by the number of overlapping physics ticks.

## Does the penalty react too strongly to sparse evidence?

The early cart losses prompted one extra diagnostic. Shrink the two error estimates toward zero by adding `k` error-free observations to each running mean. After `n` observed actions the effective penalty is multiplied by `(n / (n + k))²` when `k` is positive. Keep the original and refitted five-step coefficients fixed. Select `k` from 0, 1, 2, 4, 8, 16, 32 or 64 using the same generated five-step returns as before, with ties going to the smallest value.

Generated outcomes chose one extra observation with the original coefficient and zero with the refit. At 80 ms, shrinkage recovered 0.00230 reward relative to the original cost but added eight failures. The cart still lost 0.64604 reward in the first five seconds relative to greedy control. This adjustment did little to explain or solve the early loss. The calibration sees prefixes of at most 16 steps, much shorter than a full visit. A useful next experiment would compare the actual downstream returns of different command magnitudes on longer generated histories with repeated recovery and replanning. That would give the shared model direct evidence about when stronger commands help.

## Method and training budget

- Train [the interval model](../../lab/continual/interval_training.py) separately with `fit(init, (4,))` and `fit(init, (5,))`. Each fit uses 4,096 generated episodes, 8,192 updates and 4,058 model parameters. Use `p0.001` throughout. Each of the three 100 ms fits reproduced the stored 100 ms development weights exactly.
- Use only `screen.INITS` 330–332 and their assigned simulation seeds 43000–43003, 43004–43007 and 43008–43011. Compare policies on all seven development bodies. Calibration sees generated-world returns only. This exploratory comparison has no independent test set.
- Call [`command_interval.visit`](../../lab/continual/command_interval.py) directly for the unpenalized baselines. All policies plan from the first decision without random action overrides. At 80 ms, alternate menus of 19 and 21 vectors for 250 decisions. At 100 ms, use 25 for 200 decisions. Each menu starts with zero and includes both signs of each random direction. Each visit uses exactly 1,000 simulator ticks, 5,000 proposals and 10,000 forecast endpoints. Faster control makes more calls and history updates, so the matched proposal count does not guarantee equal wall time.
- The [shared scoring rule](../../lab/continual/command_scale.py) maximizes `Q(a) − Q(0) − λ s X Y mean(a²)`. Here `Q` is the mean reward forecast, `s` its population standard deviation across proposals, and `X` and `Y` the cumulative mean squared errors of the chosen command’s first sensor-change and reward predictions. Both start at zero. Update them only after the outcome is observed. No body name, failure indicator, simulator state or diagnostic branch enters control. Neural weights remain frozen.
- Take only the previously calibrated vector from [the original coefficient archive](./data/scale-selection.json). Refit one shared λ for each return length on 80 ms generated worlds. Per fit and pair of sensor layout and world family, draw two independent batches of eight worlds with opposite menu phases. All measured prefix lengths are even, so alternating starting phase gives equal numbers of 19- and 21-vector menus. Half of each batch follows greedy commands and half follows scaled random commands.
- The three fits, four layouts and four families produce 768 generated worlds. Fork after 0, 2, 8 and 16 decisions. Hold each proposed command twice and append three zeros. This yields 3,072 menus, 61,440 sequences and 307,200 branch decisions plus 12,288 prefix decisions. Score each candidate coefficient using the actual first two, three, four or five rewards of the chosen branch. Pool menus equally. Search zero and 49 geometrically spaced values from 10⁻³ to 10⁹, breaking ties toward the smaller cost. The three- and four-step calibrations chose the same coefficient and share a single evaluation.

## Reproduction

The [runner](../../lab/continual/timed_cost.py), [tests](../../lab/tests/test_timed_cost.py) and [raw paired outcomes](./data/timed-cost.json) contain the full comparison. Run from the repository root with the recorded NumPy version 2.5.5.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.timed_cost --jobs 4 --check
.venv/bin/python -W error -m unittest lab.tests.test_timed_cost lab.tests.test_command_scale
```

The archive covers 1,008 visits across 12 distinct combinations of model timing and scoring rule. The check retrains all six networks and compares the complete encoded result with the archive byte for byte. It also checks each unpenalized trial block against [80 ms](./data/interval-training.json) and [100 ms](./data/command-interval.json) development records byte for byte. For the [older 100 ms penalty](./data/scale-middle.json) every body, seed, whole-visit mean and failure count agrees exactly. The older code averaged partial windows per decision while this runner averages repeated rewards per tick. The largest window difference is 3.34 × 10⁻¹⁶ or less.

An independent rerun reproduced all 161,525 bytes, with SHA-256 `845d42b841c21f679b5ab82f2b305d2243b7962115df1118b1ae37018bedb2e8`. All 15 targeted tests passed.

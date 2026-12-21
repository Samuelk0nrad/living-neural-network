# Does disagreement identify risky commands?

**A three-model ensemble did not earn its extra compute.** The strongest penalty curbed falls and crashes but sometimes stopped the controller from learning anything about its motors. With no forced exploration and a penalty of two standard deviations, every rover and polar-arm visit chose zero for all 200 steps. Restoring just the first eight exploratory commands eliminated that failure. It still left a large tradeoff between avoiding crashes and reaching goals.

The best ensemble used **0.25 standard deviations relative to zero, with planning from the first decision**. It raised mean reward from −0.0045 for the original single-model comparison to +0.0204. It won 48 of 84 paired visits and 9 of 12 seed averages. Most of the gain came from the rover and polar arm. Cart reward barely changed and quadcopter reward slipped. When each model ran independently on every case, two of the three single models matched or exceeded that reward. No deployed model or planner changed.

## Design

The [planner](../../lab/continual/ensemble_planning.py) uses the frozen `2-zero-1.0` fits 330, 331 and 332 with `selection.configure(net, "p0.001")`. Each member starts with the same empty eight-step memory and sees just the actual history of anonymous readings, commands and rewards. The three models make separate two-step forecasts from that history. No simulator state or task identifier enters a choice.

- **Single** uses fit 330 for seeds 43000–43003, 331 for 43004–43007, and 332 for 43008–43011. The ensemble uses the same three models on all 12 seeds. These are three blocks of test cases for one ensemble, not three independently trained ensembles.
- **Mean** maximizes the average of all three predicted rewards. Every score uses the mean across two steps with the proposed command repeated.
- **Zero** computes each member's predicted gain over that same member's zero-command forecast. The score is mean gain minus `k` times its population standard deviation. Zero itself always scores exactly zero. Subtracting before measuring dispersion removes member-specific reward offsets.
- **Regret** compares each command against every possible rival, including itself. For every pair take the same mean advantage minus `k` times its standard deviation. Select the command with the best worst pairwise score. This lets any proposal set the most demanding comparison. It adds 25 × 25 comparisons without further neural forecasts.

This experiment borrows the idea of measuring disagreement from [deep ensembles](https://papers.nips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). [Sun and colleagues](https://proceedings.mlr.press/v202/sun23q.html) motivate examining disagreement about values relevant to decisions. Our two rules are empirical rankings. Three point predictions from the same architecture can share errors and provide no calibrated confidence interval.

## Budget and interpretation

Each case covers 7 bodies × 12 seeds × 200 decisions, or 16,800 real decisions. Thirty cases cover 504,000 decisions. Every decision has the same 25 proposals by seed and step, consisting of zero, 12 random vectors and their negatives. The random command draws also stay fixed. Different choices naturally lead to different future states.

| Exploration | Plans across 84 visits | Unplanned random actions | Ensemble forecast endpoints |
|---|---:|---:|---:|
| Eight random, then 15% probability | 13,972 | 2,828 | 2,095,800 |
| Plan immediately | 16,800 | 0 | 2,520,000 |
| Only the first eight random | 16,128 | 672 | 2,419,200 |

Each plan scores 25 × 2 endpoints per network. One model stores 4,058 parameters and used 8,192 training updates. The ensemble stores 12,174 and used 24,576 across three fits. All runs reuse those existing weights. They apply no further training. The original sweep compared single, mean and zero penalties 0.5, 1 and 2, with scheduled exploration or none. Zero 0.25, the regret comparisons and the initial-only schedule followed after seeing inactivity. Results are exploratory. Candidate selection and confirmation cases played no role here.

## Paired observations

- Turning off random actions on the single model already raised mean reward from −0.0636 to −0.0045, with 429 versus 412 crashes and falls. Compare planners under the same exploration schedule to isolate their effects.
- Using zero 0.25 without forced exploration, the gains over single by four-seed block were −0.0013, +0.0078 and +0.0683. Averaging the three models without a penalty scored −0.0179. Zero 0.25 changed 2,451 of 16,800 choices relative to the plain mean evaluated on the penalized planner's own histories.
- With no forced exploration, zero 0.5, 1 and 2 yielded 5, 17 and 24 completely stationary visits respectively on the rover and polar arm. Both bodies can begin at rest. A zero command can leave them there, providing no fresh evidence about their anonymous motors. With the strongest penalty, quadcopter crashes fell from 124 to 89 and cart falls from 138 to 127. Those benefits came with a drop in overall reward to −0.4126.
- Keeping the first eight random actions with zero 2 allowed both bodies to move. Against a single model with the same initial actions, the ensemble won 11 of 12 quadcopter visits, 10 of 12 planar drone visits and 10 of 12 cart visits. Crashes and falls declined from 432 to 367. All four other bodies lost mean reward.
- Regret 1 without forced exploration was more competitive on balance. It lifted cart reward from −0.1847 to −0.0903 and reduced falls from 138 to 127. Quadcopter crashes increased from 124 to 130. The aggregate improved by +0.0232 over single but only 42 of 84 individual visits won.

## Checking all three single models on identical cases

The original single-model comparison assigns each fit only four simulation seeds. As an additional control, we ran each fit separately on all 12 seeds and seven bodies with no forced exploration. These three controls add 50,400 decisions, including 84 repeated visits whose summary statistics match the original run exactly. Each entry gives mean reward and, where applicable, the total number of crashes or falls.

| Model | Mean | Events | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single 330 | 0.0210 | 396 | 0.4401 | 0.0239 | -0.8571 / 151 | -0.0850 / 127 | 0.6056 | -0.4833 / 118 | 0.5026 |
| Single 331 | 0.0314 | 409 | 0.5277 | 0.0323 | -0.8579 / 153 | -0.1342 / 133 | 0.6492 | -0.5332 / 123 | 0.5355 |
| Single 332 | -0.0283 | 409 | 0.4430 | 0.0001 | -0.8593 / 148 | -0.1845 / 138 | 0.5707 | -0.5508 / 123 | 0.3826 |
| Zero 0.25 | 0.0204 | 408 | 0.5048 | 0.0359 | -0.8471 / 147 | -0.1834 / 138 | 0.6335 | -0.5345 / 123 | 0.5339 |

The average of the three single-model means was +0.0080 with 404.7 events. The best ensemble beat the three models on 38, 45 and 60 of 84 paired visits respectively. Fit 330 had both slightly higher reward and fewer events. The controls show how much results depend on the fit. Picking one fit after looking at development outcomes would also need independent validation.

## Complete development results

Each body entry shows mean reward over its 12 visits. For the two drones and cart the second number counts crashes or falls. The total is the sum of those events, which may recur in a visit. Zero share counts only planned decisions. All planned zeros counts visits choosing zero on every planned decision. An exploratory action may still have occurred in those visits.

### Original exploration schedule

| Planner | Mean | Events | Zero share | All planned zeros | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single | -0.0636 | 429 | 2.9% | 0 | 0.3605 | -0.0415 | -0.8537 / 151 | -0.3550 / 159 | 0.5395 | -0.5059 / 119 | 0.4112 |
| Mean | -0.0446 | 429 | 3.5% | 0 | 0.4589 | -0.0654 | -0.8569 / 154 | -0.2734 / 148 | 0.5428 | -0.5490 / 127 | 0.4310 |
| Zero 0.25 | -0.0509 | 435 | 6.0% | 0 | 0.4107 | -0.0287 | -0.8567 / 154 | -0.3148 / 156 | 0.5154 | -0.5249 / 125 | 0.4427 |
| Zero 0.5 | -0.0457 | 434 | 9.1% | 0 | 0.4039 | -0.0157 | -0.8559 / 153 | -0.3405 / 158 | 0.5548 | -0.5264 / 123 | 0.4601 |
| Zero 1 | -0.0496 | 426 | 20.9% | 0 | 0.3934 | -0.0480 | -0.8467 / 152 | -0.2903 / 151 | 0.5501 | -0.5074 / 123 | 0.4014 |
| Zero 2 | -0.0583 | 387 | 43.0% | 0 | 0.4213 | -0.2042 | -0.8468 / 141 | -0.1807 / 138 | 0.5182 | -0.4738 / 108 | 0.3582 |
| Regret 0.25 | -0.0467 | 436 | 3.6% | 0 | 0.4546 | -0.0504 | -0.8572 / 150 | -0.3373 / 158 | 0.5461 | -0.5459 / 128 | 0.4631 |
| Regret 0.5 | -0.0410 | 435 | 3.5% | 0 | 0.4450 | -0.0338 | -0.8629 / 154 | -0.3241 / 155 | 0.5591 | -0.5454 / 126 | 0.4752 |
| Regret 1 | -0.0496 | 435 | 3.7% | 0 | 0.4259 | -0.0112 | -0.8500 / 150 | -0.3792 / 161 | 0.5600 | -0.5278 / 124 | 0.4350 |
| Regret 2 | -0.0526 | 425 | 4.3% | 0 | 0.4001 | -0.0488 | -0.8619 / 151 | -0.2984 / 153 | 0.5542 | -0.5186 / 121 | 0.4053 |

### Planning from the first decision

| Planner | Mean | Events | Zero share | All planned zeros | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single | -0.0045 | 412 | 4.0% | 0 | 0.4610 | 0.0140 | -0.8532 / 150 | -0.1847 / 138 | 0.6279 | -0.5317 / 124 | 0.4355 |
| Mean | -0.0179 | 418 | 3.8% | 0 | 0.5092 | -0.0685 | -0.8629 / 153 | -0.1888 / 140 | 0.5988 | -0.5310 / 125 | 0.4181 |
| Zero 0.25 | 0.0204 | 408 | 6.6% | 0 | 0.5048 | 0.0359 | -0.8471 / 147 | -0.1834 / 138 | 0.6335 | -0.5345 / 123 | 0.5339 |
| Zero 0.5 | -0.0782 | 415 | 16.5% | 5 | 0.3011 | -0.0018 | -0.8641 / 152 | -0.1717 / 137 | 0.6347 | -0.5520 / 126 | 0.1064 |
| Zero 1 | -0.2912 | 409 | 39.4% | 17 | -0.4254 | -0.1442 | -0.8551 / 143 | -0.2428 / 145 | 0.5623 | -0.5102 / 121 | -0.4231 |
| Zero 2 | -0.4126 | 351 | 69.4% | 24 | -0.6822 | -0.4048 | -0.8419 / 135 | -0.0943 / 127 | 0.4361 | -0.3786 / 89 | -0.9227 |
| Regret 0.25 | -0.0033 | 419 | 3.7% | 0 | 0.4885 | -0.0111 | -0.8607 / 155 | -0.1713 / 138 | 0.6286 | -0.5330 / 126 | 0.4360 |
| Regret 0.5 | 0.0009 | 415 | 4.1% | 0 | 0.5261 | -0.0375 | -0.8588 / 150 | -0.1663 / 137 | 0.6285 | -0.5225 / 128 | 0.4367 |
| Regret 1 | 0.0187 | 405 | 4.1% | 0 | 0.5040 | 0.0526 | -0.8535 / 148 | -0.0903 / 127 | 0.6201 | -0.5631 / 130 | 0.4614 |
| Regret 2 | 0.0052 | 401 | 4.9% | 0 | 0.5156 | 0.0253 | -0.8536 / 149 | -0.1325 / 133 | 0.6020 | -0.5085 / 119 | 0.3883 |

### Only eight initial random commands

| Planner | Mean | Events | Zero share | All planned zeros | Polar | Arm | Planar | Cart | Tracker | Quad | Rover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single | -0.0413 | 432 | 3.4% | 0 | 0.4904 | -0.0153 | -0.8608 / 157 | -0.2826 / 150 | 0.5856 | -0.5388 / 125 | 0.3327 |
| Mean | -0.0475 | 440 | 3.6% | 0 | 0.4416 | -0.0561 | -0.8566 / 152 | -0.3763 / 162 | 0.5652 | -0.5264 / 126 | 0.4760 |
| Zero 0.25 | -0.0306 | 435 | 6.2% | 0 | 0.5148 | -0.0709 | -0.8498 / 150 | -0.3452 / 158 | 0.6008 | -0.5391 / 127 | 0.4752 |
| Zero 0.5 | -0.0240 | 431 | 9.8% | 0 | 0.5084 | -0.0403 | -0.8481 / 151 | -0.3253 / 154 | 0.5820 | -0.5325 / 126 | 0.4879 |
| Zero 1 | -0.0479 | 433 | 21.4% | 0 | 0.4868 | -0.0852 | -0.8605 / 157 | -0.3086 / 153 | 0.5658 | -0.5234 / 123 | 0.3902 |
| Zero 2 | -0.0654 | 367 | 49.2% | 0 | 0.4407 | -0.2062 | -0.8430 / 137 | -0.1628 / 133 | 0.4917 | -0.4157 / 97 | 0.2374 |
| Regret 0.25 | -0.0329 | 433 | 3.6% | 0 | 0.4626 | -0.0610 | -0.8551 / 152 | -0.3192 / 157 | 0.5960 | -0.5319 / 124 | 0.4783 |
| Regret 0.5 | -0.0405 | 444 | 3.7% | 0 | 0.4486 | 0.0290 | -0.8579 / 153 | -0.3813 / 163 | 0.5440 | -0.5486 / 128 | 0.4827 |
| Regret 1 | -0.0461 | 435 | 3.9% | 0 | 0.5050 | -0.0438 | -0.8547 / 148 | -0.3534 / 161 | 0.5943 | -0.5414 / 126 | 0.3714 |
| Regret 2 | -0.0384 | 435 | 4.6% | 0 | 0.4689 | -0.0132 | -0.8512 / 150 | -0.3415 / 158 | 0.5843 | -0.5387 / 127 | 0.4226 |

## Recommendation

Keep the current model unchanged. The more promising, cheaper comparison on fresh cases is a single model planning from the start versus the same model with scheduled random actions. The strongly penalized runs offer a separate learning clue. On generated worlds, measure whether model disagreement really forecasts an adverse *relative* consequence, including commands that reveal an unknown motor mapping. Train the existing model on the outcomes of those uncertain decisions and then retest with one network. The observed inactivity makes a fixed penalty a poor substitute for learning the consequences of inaction.

## Reproduction

The commands use only the three development snapshots. To regenerate missing weights, call `delayed_effect.fit(i, 2, "zero", 1.0)` for each `i` in `screen.INITS` and save the base model with `demo.save` at `screen.ROOT / "delayed" / f"2-zero-1.0-{i}.npz"`. Calibration is applied when loading. For other local storage, pass `--from-cache`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m unittest lab.tests.test_ensemble_planning
folder=lab/.cache/r6/ensemble
.venv/bin/python -m lab.continual.ensemble_planning --jobs 5 --output "$folder/initial.json"
.venv/bin/python -m lab.continual.ensemble_planning --jobs 5 --output "$folder/regret.json" --follow-up
.venv/bin/python -m lab.continual.ensemble_planning --jobs 5 --output "$folder/prefix.json" --initial-only
.venv/bin/python -m lab.continual.ensemble_planning --jobs 5 --output "$folder/prefix-regret.json" --initial-only --follow-up
.venv/bin/python -m lab.continual.ensemble_planning --jobs 5 --output "$folder/singles.json" --singles
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from lab.continual import ensemble_planning as ep

folder = Path("lab/.cache/r6/ensemble")
files = ("initial", "regret", "prefix", "prefix-regret", "singles")
runs = [r for f in files for r in json.loads((folder / f"{f}.json").read_text())["runs"]]
print(json.dumps(list(ep.summarize(runs)), indent=2))
PY
```

The [tests](../../lab/tests/test_ensemble_planning.py) check equivalence to the single controller, independence from member-specific reward offsets, explicit worst-rival comparisons, identical random menus, frozen weights, the shared transition history, and aggregation.

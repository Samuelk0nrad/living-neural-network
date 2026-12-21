# Which command magnitudes should the planner consider?

**Mixing small, original and large commands was the only change that raised both mean rewards.** It gained 0.00771 with ordinary motors and 0.01985 with 40 ms delay across six selection fits. It reduced total crashes and falls from 1,607 to 1,591 across both conditions. Ordinary cart falls rose by one.

**Giving smaller vectors more chances helped most under delay.** Preserving direction and squaring the largest motor magnitude (`radius-square`) raised delayed reward by 0.03839 in six of six fits. It produced the best mean when weighting ordinary and delayed trials equally. Ordinary reward fell by 0.00230 and delayed quadcopter crashes increased by two.

These are results from existing selection cases. They suggest testing the mixture for balanced performance and `radius-square` for delayed control. No sampler raised both mean rewards while keeping every failure count at or below uniform. The study leaves the live planner unchanged.

## Paired rewards

Each row uses the same fixed weights for each fit, the same physics, and the same underlying random draws. Changes compare each sampler with the uniform menu for that delay. Fits count strictly positive changes out of six.

| Sampler | Ordinary | Δ | Fits | 40 ms delay | Δ | Fits | Equal mean | Δ | Fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 0.05370 | – | – | −0.12946 | – | – | −0.03788 | – | – |
| `square` | 0.04859 | −0.00512 | 2 | −0.09779 | +0.03167 | 4 | −0.02460 | +0.01328 | 4 |
| `root` | 0.04265 | −0.01106 | 3 | −0.11874 | +0.01071 | 3 | −0.03805 | −0.00017 | 2 |
| `radius-square` | 0.05141 | −0.00230 | 3 | −0.09107 | +0.03839 | 6 | −0.01983 | +0.01805 | 5 |
| `radius-root` | 0.04608 | −0.00763 | 1 | −0.11859 | +0.01087 | 4 | −0.03625 | +0.00162 | 3 |
| `flat-radius` | 0.04836 | −0.00534 | 1 | −0.09991 | +0.02955 | 6 | −0.02577 | +0.01210 | 4 |
| `mixture` | 0.06141 | +0.00771 | 5 | −0.10960 | +0.01985 | 4 | −0.02410 | +0.01378 | 4 |

Removing any one fit left the mixture’s ordinary gain between 0.00610 and 0.00925, and its delayed gain between 0.01084 and 0.02638. The `radius-square` delayed gain ranged from 0.02742 to 0.04412 by the same check. Its ordinary change ranged from −0.00868 to +0.00281. Each column below shows one fit’s change averaged equally across the two conditions.

| Sampler | 340 | 341 | 342 | 343 | 344 | 345 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `square` | +0.0481 | +0.0215 | −0.0229 | +0.0343 | −0.0286 | +0.0272 |
| `root` | +0.0439 | +0.0365 | −0.0353 | −0.0093 | −0.0314 | −0.0054 |
| `radius-square` | +0.0545 | +0.0248 | +0.0013 | +0.0145 | −0.0039 | +0.0171 |
| `radius-root` | +0.0365 | +0.0016 | −0.0191 | +0.0113 | −0.0152 | −0.0054 |
| `flat-radius` | +0.0376 | +0.0062 | +0.0176 | −0.0017 | −0.0030 | +0.0160 |
| `mixture` | +0.0372 | +0.0189 | −0.0055 | +0.0250 | −0.0045 | +0.0116 |

## Failures and control effort

Wins count individual paired visits out of 168 per condition. Failure totals cover 24 visits per body, each lasting 20 seconds. Power measures mean squared motor requests. Physical energy use was not measured.

| Sampler | Delay | Wins | Planar crashes | Cart falls | Quad crashes | Power | Zero % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 0 ms | – | 302 | 242 | 243 | 0.4440 | 2.94 |
| `uniform` | 40 ms | – | 294 | 277 | 249 | 0.4704 | 2.14 |
| `square` | 0 ms | 85 | 296 | 235 | 238 | 0.3529 | 0.78 |
| `square` | 40 ms | 95 | 288 | 261 | 248 | 0.3672 | 0.66 |
| `root` | 0 ms | 79 | 300 | 255 | 248 | 0.5466 | 6.30 |
| `root` | 40 ms | 80 | 308 | 278 | 255 | 0.5773 | 4.90 |
| `radius-square` | 0 ms | 86 | 294 | 235 | 240 | 0.3832 | 0.78 |
| `radius-square` | 40 ms | 88 | 291 | 261 | 251 | 0.4001 | 0.64 |
| `radius-root` | 0 ms | 85 | 305 | 255 | 239 | 0.5036 | 5.83 |
| `radius-root` | 40 ms | 95 | 298 | 278 | 251 | 0.5302 | 4.63 |
| `flat-radius` | 0 ms | 78 | 294 | 242 | 237 | 0.3850 | 1.24 |
| `flat-radius` | 40 ms | 76 | 291 | 277 | 244 | 0.4055 | 0.86 |
| `mixture` | 0 ms | 90 | 301 | 243 | 240 | 0.4542 | 2.08 |
| `mixture` | 40 ms | 92 | 292 | 267 | 248 | 0.4763 | 1.60 |

The mixture used slightly larger commands on average and chose zero less often. Squaring each motor value independently reduced all six failure totals. That variant lost ordinary reward in four fits, including weaker control of the telescoping arm and rover. Expanding each coordinate toward its limits (`root`) incurred 37 more failures across the two conditions.

## Variation across bodies

The two uniform rows give the actual reward. Other rows give the change relative to the matching uniform row.

| Sampler | Delay | Polar arm | Arm | Planar | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 0 ms | 0.4732 | 0.1920 | −0.8360 | −0.0401 | 0.6508 | −0.5299 | 0.4659 |
| `uniform` | 40 ms | −0.3297 | 0.0862 | −0.8280 | −0.1932 | 0.5146 | −0.5358 | 0.3798 |
| `square` | 0 ms | −0.0455 | −0.0011 | +0.0095 | +0.0307 | −0.0040 | +0.0120 | −0.0375 |
| `square` | 40 ms | +0.1697 | +0.0174 | +0.0012 | +0.0671 | −0.0292 | +0.0094 | −0.0140 |
| `root` | 0 ms | +0.0106 | −0.0477 | −0.0031 | −0.0440 | −0.0214 | +0.0073 | +0.0209 |
| `root` | 40 ms | +0.0448 | +0.0122 | −0.0105 | +0.0013 | +0.0279 | +0.0103 | −0.0111 |
| `radius-square` | 0 ms | −0.0032 | +0.0041 | +0.0017 | +0.0307 | −0.0077 | +0.0037 | −0.0453 |
| `radius-square` | 40 ms | +0.1674 | +0.0262 | +0.0115 | +0.0671 | −0.0213 | +0.0031 | +0.0146 |
| `radius-root` | 0 ms | +0.0430 | −0.0534 | −0.0045 | −0.0440 | −0.0110 | +0.0285 | −0.0120 |
| `radius-root` | 40 ms | +0.0014 | +0.0146 | −0.0004 | +0.0013 | +0.0318 | +0.0082 | +0.0191 |
| `flat-radius` | 0 ms | −0.0032 | +0.0041 | +0.0017 | 0.0000 | −0.0077 | +0.0131 | −0.0453 |
| `flat-radius` | 40 ms | +0.1674 | +0.0262 | +0.0115 | 0.0000 | −0.0213 | +0.0084 | +0.0146 |
| `mixture` | 0 ms | +0.0045 | +0.0071 | +0.0086 | −0.0029 | +0.0014 | +0.0130 | +0.0223 |
| `mixture` | 40 ms | +0.0479 | −0.0038 | +0.0049 | +0.0466 | +0.0315 | −0.0010 | +0.0129 |

The `radius-square` delayed gain was concentrated on the polar arm and cart. Removing those two from the average left +0.00685 over the other five bodies. Delayed tracker reward fell by 0.0213 and ordinary rover reward by 0.0453. The mixture improved six of seven ordinary body means and five delayed means. These averages still include many crashes. A small positive change from a poor starting point does not establish reliable flight or balance.

## What changed in the planner

Use exactly the [six selection checkpoints](../../lab/continual/latency_selection.py) trained at 80 ms with the `ends` recipe. Half the generated episodes had immediate motors and half had a hidden 40 ms delay. No further training or optimization took place. All cases use the 4,058-parameter model, the `p0.001` reward correction and the same two forecasts. The planner ranks the menu from the first decision without exploration overrides.

Start with zero, followed by nine or ten uniformly drawn command vectors and their exact negatives. Use the same draws for each distribution and transform the two signs together. For a random vector `u` let `r = max(abs(u))` be its largest motor magnitude, and let `d` count motor wires. A zero vector stays zero in every map.

| Menu | Positive half of the menu before adding the opposite signs | Purpose |
|---|---|---|
| `uniform` | `u` | Original uniform cube |
| `square` | `u × abs(u)` element by element | Prefer small individual motor values |
| `root` | `sign(u) × sqrt(abs(u))` element by element | Prefer individual motor values near their limits |
| `radius-square` | `u × r` | Keep direction and square the largest magnitude |
| `radius-root` | `u / sqrt(r)` | Keep direction and expand toward the boundary |
| `flat-radius` | `u × r^(d−1)` | Make the largest magnitude uniform on [0, 1] |
| `mixture` | Cycle through `uniform`, `radius-square` and `radius-root` | Cover small and large magnitudes within one menu |

The first two changes can rotate a command in motor space. The last four preserve directions. For the original cube, the probability of every magnitude being at most `r` is `r^d`. This gives fewer small vectors as the number of motors rises. The `flat-radius` map corrects that imbalance. It is the original menu in one dimension and `radius-square` in two. In the mixture, the tenth pair, when present, stays uniform. All transformations are deterministic. None reads a mechanism label, latency, reward, internal simulator state or predicted outcome.

## Measurement and controls

- Each condition covers selection initializations 340–345. Each fit gets four seeds starting at `44000 + 4 × (init − 340)`, paired across all seven bodies and both latency conditions. The last seed is 44023. Every visit starts with fresh context and frozen weights. The 40 ms condition queues motor requests for two physics ticks, initially sending zeros. The model sees only its requested command and subsequent observations and rewards.
- An [80 ms decision](../../lab/continual/command_interval.py) covers four physics ticks. Alternate 19 and 21 options for 250 decisions per 20-second visit. Each visit scores 5,000 vectors and 10,000 forecast endpoints. Across the 14 conditions this gives 2,352 visits and 588,000 decisions. Wall time was not matched.
- All 336 uniform trials agree byte for byte with the [existing selection record](./data/latency-selection.json), including seeds, score windows, failures, decisions and proposals. For each alternative, a win requires strictly higher whole-visit mean reward than uniform at the same fit, seed, body and latency. Each fit contributes 28 trials per latency, each body 24. Crashes or falls can repeat during one visit. Power is the average squared requested value per motor wire. Zero counts whole command vectors that were zero.
- An independent replay of fit 340 applied the two leading maps to the full menus and ran the controller directly. All 112 whole-visit rewards and failure counts for `mixture` and `radius-square` matched exactly across the two conditions.
- No new holdout was evaluated. This screen reuses the weights and cases that helped select the timing recipe. Its 168 trials per condition share six fits. The average across ordinary and delayed conditions gives each equal weight for comparison. Operational delay frequencies are unknown.

## Reproduction

The [runner](../../lab/continual/proposal_sampling.py), [tests](../../lab/tests/test_proposal_sampling.py) and [raw measurements](./data/proposal-sampling.json) preserve the comparison. With the existing `lab/.cache/r6/latency-selection/ends-4-{340..345}.npz` weights and NumPy 2.5.5, run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.proposal_sampling --jobs 4 --check
.venv/bin/python -W error -m unittest lab.tests.test_proposal_sampling
```

If the local weight cache is empty, the following training-only step regenerates exactly those six selection weights without evaluating any new cases.

```sh
.venv/bin/python - <<'PY'
from lab.continual import demo, latency_training, proposal_sampling, selection
for init in selection.INITS:
    net, updates = latency_training.fit(init, "ends", ticks=4)
    assert updates == 8192
    demo.save(net, proposal_sampling.ARCHIVES / f"ends-4-{init}.npz")
PY
```

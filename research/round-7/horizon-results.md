# Does a 128-step motion history improve control?

**Neither 128-step model qualified for independent testing.**
Against its own eight-step control, attention won
0/6 ordinary and 0/6 delayed pairs. Signed matching won
0/6 ordinary and 0/6 delayed pairs. Each comparison needed
at least four wins at each timing.

The tradeoff was clearest on the cart and the rover. Compared with
the eight-step models, ordinary cart falls changed by
-50 for attention and -65 for signed matching over 24 visits.
Mean ordinary rover reward changed by -0.879 and -0.854 respectively.

The [protocol](horizon-protocol.md) was fixed at `83ee152` before training.
The six development seeds and 24 starts have informed earlier decisions.
These results cannot establish performance on new starts or a new body.

## What changed when only the motion history grew?

The seven new settings used the same 512 visits of 256 commands per fit.
Half the training examples had at least 128 real transitions available.
The longest model could read the last 10.24 seconds of movement.
All six retrieval models started from identical parameters within
each seed. Each predicted two future outcomes and used the latest
eight measured rewards. Longer motion histories changed neither window.

Positive reward changes favor the first model. Wins count improved
fits out of six at ordinary and delayed timing. Minimum shows the
worst combined mean change when leaving one body out. Failures count
planar crashes, cart falls and quad crashes, in order. A positive
failure change is worse. A consistent loss requires a lower mean
and at least five losing fits on a body or goal check.

| Model minus control | Ordinary | 40 ms | Wins | Minimum | Failures | With delay | Consistent losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Attention 128 − Attention 8 | -0.17704 | -0.26728 | 0 / 0 | -0.29307 | -24 / -50 / -6 | -13 / -57 / +1 | Telescoping arm, Reaching arm, Rover |
| Attention 128 − Attention 32 | -0.11321 | -0.10483 | 0 / 0 | -0.15768 | -15 / -45 / -11 | -4 / -48 / -8 | Telescoping arm, Reaching arm, Rover |
| Signed 128 − Signed 8 | -0.12505 | -0.24205 | 0 / 0 | -0.25119 | -26 / -65 / -7 | -12 / -53 / +3 | Telescoping arm, Reaching arm, Rover |
| Signed 128 − Signed 32 | -0.02272 | -0.10600 | 2 / 1 | -0.10311 | -9 / -57 / -4 | +2 / -31 / +6 | Telescoping arm |

The [earlier command audit](motion-command.md) found that longer history
could improve short-term choices on generated states while hurting
sustained control. This study measures sustained control. We trained
each history length separately, so a change can come from the weights
learned during training, the older evidence available during control,
or both. Masking that evidence in a frozen model would separate these
effects more directly.

## What changed on individual bodies?

Each cell gives ordinary / 40 ms reward changes. The longer window
reads 128 transitions. Subtract the indicated shorter window using the
same matching rule and training visits. These per-body differences
describe the tradeoffs. The controller always uses one global rule.

| Body | Attention vs 8 | Attention vs 32 | Signed vs 8 | Signed vs 32 |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | -0.3774 / -0.4858 | -0.2922 / -0.2404 | -0.2419 / -0.6215 | -0.1667 / -0.2326 |
| Reaching arm | -0.2016 / -0.1674 | -0.0961 / -0.0443 | -0.0448 / -0.1543 | +0.0039 / -0.0797 |
| Planar drone | +0.0001 / +0.0151 | -0.0028 / +0.0022 | +0.0004 / +0.0040 | -0.0013 / -0.0046 |
| Cart and pole | +0.1975 / +0.2091 | +0.1794 / +0.1865 | +0.2431 / +0.2015 | +0.2154 / +0.1208 |
| Tracker | +0.0035 / -0.4161 | +0.0612 / -0.1719 | +0.0058 / -0.3462 | +0.0566 / -0.2152 |
| Quadcopter | +0.0179 / -0.0009 | +0.0093 / -0.0053 | +0.0160 / -0.0053 | +0.0026 / +0.0010 |
| Rover | -0.8792 / -1.0252 | -0.6510 / -0.4607 | -0.8539 / -0.7725 | -0.2695 / -0.3316 |

## Did the models beat the existing controllers?

The first two rows use 4,096 shorter visits of 32 commands in
training. Dense 8 keeps the original architecture on the new long
visits. This changes how many worlds the model sees and which goals
the training path reaches. Each primary mean gives equal weight
to seven bodies with four starts per fit. Failures cover 24 visits
per body with multiple restarts possible.

| Model | Ordinary | 40 ms | Ring benefit | Reversal | Moving | Failures | With delay |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Fixed 8 | +0.05141 | -0.09107 | +0.69261 | +0.26288 | +0.41456 | 294 / 235 / 240 | 291 / 261 / 251 |
| Adaptive 8/16 | +0.05919 | -0.07408 | +0.85979 | +0.39925 | +0.37103 | 300 / 237 / 243 | 292 / 258 / 255 |
| Dense 8 | +0.04034 | -0.12044 | +0.68935 | +0.26531 | +0.39138 | 292 / 253 / 238 | 299 / 272 / 248 |
| Attention 8 | +0.01653 | -0.05878 | +0.76437 | +0.26979 | +0.41058 | 301 / 260 / 243 | 304 / 277 / 248 |
| Attention 32 | -0.04730 | -0.22123 | +0.85165 | +0.36282 | +0.40047 | 292 / 255 / 248 | 295 / 268 / 257 |
| Attention 128 | -0.16051 | -0.32607 | +0.89854 | +0.36785 | +0.45857 | 277 / 210 / 237 | 291 / 220 / 249 |
| Signed 8 | +0.03534 | -0.05181 | +0.75488 | +0.27316 | +0.43493 | 304 / 257 / 242 | 301 / 282 / 248 |
| Signed 32 | -0.06698 | -0.18786 | +0.83267 | +0.35685 | +0.44856 | 287 / 249 / 239 | 287 / 260 / 245 |
| Signed 128 | -0.08971 | -0.29387 | +0.86311 | +0.35009 | +0.48064 | 278 / 192 / 235 | 289 / 229 / 251 |

### Paired changes from Fixed 8

| Model minus control | Ordinary | 40 ms | Wins | Minimum | Failures | With delay | Consistent losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Dense 8 − Fixed 8 | -0.01107 | -0.02938 | 2 / 2 | -0.02459 | -2 / +18 / -2 | +8 / +11 / -3 | None |
| Attention 8 − Fixed 8 | -0.03488 | +0.03228 | 1 / 4 | -0.02797 | +7 / +25 / +3 | +13 / +16 / -3 | Reaching arm, Rover |
| Attention 32 − Fixed 8 | -0.09871 | -0.13017 | 0 / 0 | -0.13353 | -2 / +20 / +8 | +4 / +7 / +6 | Reaching arm, Cart and pole, Tracker, Rover |
| Attention 128 − Fixed 8 | -0.21192 | -0.23500 | 0 / 0 | -0.28136 | -17 / -25 / -3 | +0 / -41 / -2 | Telescoping arm, Reaching arm, Rover |
| Signed 8 − Fixed 8 | -0.01607 | +0.03925 | 1 / 5 | -0.03106 | +10 / +22 / +2 | +10 / +21 / -3 | Reaching arm, Tracker |
| Signed 32 − Fixed 8 | -0.11839 | -0.09679 | 0 / 1 | -0.13143 | -7 / +14 / -1 | -4 / -1 / -6 | Reaching arm, Cart and pole, Tracker, Rover |
| Signed 128 − Fixed 8 | -0.14112 | -0.20280 | 0 / 0 | -0.22457 | -16 / -43 / -5 | -2 / -32 / +0 | Telescoping arm, Reaching arm, Rover |

### Paired changes from Adaptive 8/16

| Model minus control | Ordinary | 40 ms | Wins | Minimum | Failures | With delay | Consistent losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Dense 8 − Adaptive 8/16 | -0.01885 | -0.04636 | 1 / 1 | -0.03987 | -8 / +16 / -5 | +7 / +14 / -7 | Reaching arm, Planar drone, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Attention 8 − Adaptive 8/16 | -0.04266 | +0.01530 | 0 / 4 | -0.03511 | +1 / +23 / +0 | +12 / +19 / -7 | Reaching arm, Rover, Ring, Ring feedback benefit, After reversal |
| Attention 32 − Adaptive 8/16 | -0.10649 | -0.14715 | 0 / 0 | -0.14889 | -8 / +18 / +5 | +3 / +10 / +2 | Reaching arm, Tracker, Rover, Ring |
| Attention 128 − Adaptive 8/16 | -0.21969 | -0.25199 | 0 / 0 | -0.29564 | -23 / -27 / -6 | -1 / -38 / -6 | Telescoping arm, Reaching arm, Rover, Ring |
| Signed 8 − Adaptive 8/16 | -0.02385 | +0.02227 | 2 / 5 | -0.03820 | +4 / +20 / -1 | +9 / +24 / -7 | Reaching arm, Tracker, Ring, Ring feedback benefit, After reversal |
| Signed 32 − Adaptive 8/16 | -0.12617 | -0.11378 | 0 / 0 | -0.14211 | -13 / +12 / -4 | -5 / +2 / -10 | Reaching arm, Tracker, Rover, Ring, After reversal |
| Signed 128 − Adaptive 8/16 | -0.14889 | -0.21978 | 0 / 0 | -0.23885 | -22 / -45 / -8 | -3 / -29 / -4 | Telescoping arm, Reaching arm, Tracker, Rover, Ring, After reversal |

## How much CPU time did this take?

Each fit used 229,376 simulated commands including forks, 32,768
matched pairs and 8,192 parameter updates. Training includes generation,
packing, saving and reloading the model. Assessment includes the full
primary and goal visits. Times cover six single-threaded jobs per
setting, with up to nine workers in parallel. CPU placement and
other jobs affect the measurements. The arithmetic costs can differ
even at equal parameter counts.

| Model | Weights | Median fit CPU s | Fit range | Median assessment CPU s |
| --- | ---: | ---: | ---: | ---: |
| Dense 8 | 4,058 | 30.2 | 27.8–76.1 | 18.0 |
| Attention 8 | 4,073 | 39.0 | 33.1–98.9 | 28.2 |
| Attention 32 | 4,073 | 40.6 | 37.1–80.3 | 25.8 |
| Attention 128 | 4,073 | 61.0 | 49.3–108.2 | 39.6 |
| Signed 8 | 4,073 | 36.6 | 33.7–68.5 | 26.0 |
| Signed 32 | 4,073 | 49.2 | 42.2–87.4 | 36.7 |
| Signed 128 | 4,073 | 54.9 | 51.8–109.6 | 39.7 |

## Reproduce the comparison

Check the [saved visits and timings](./data/horizon.json) against the
[short-visit references](./data/memory.json) without retraining.

```sh
.venv/bin/python -m lab.continual.attention.horizon_results --check
```

To regenerate all 42 fits in a separate directory, run the commands below
from the project root. Compare hashes and trial records separately from
the machine-dependent timings.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=$(mktemp -d)
nice -n 10 .venv/bin/python -m lab.continual.attention.horizon --jobs 9 \
  --folder "$dir" --output "$dir/horizon.json"
.venv/bin/python -m lab.continual.attention.horizon_results --compare "$dir/horizon.json" --verify "$dir"
```

# Can the model learn to correct its own motion forecasts?

**Remembering the recent prediction error helped most on the cart.**
The strongest average came from adding a small offset to each predicted
sensor change. This gained 0.0274 in the seven-body mean. Fit 332 supplied
most of that gain. Planar crashes increased from 150 to 151.

When the model estimated the useful fraction of the offset separately on
each wire, the gain was smaller (+0.0184) and positive in all three fits.
Planar crashes, cart falls and quad crashes each declined. The telescoping
arm lost 0.097 reward and the tracker lost 0.034. Neither form of the
correction is ready to replace the current model.

## What changed

The [experiment](../../lab/continual/motion_calibration.py) keeps the
4,058 frozen weights from [reach-zero](choice.md), the same temporary
reward fit with penalty 0.001 and the same two-step planner. Both the
reference and all candidates plan immediately from the first observation.
There are no forced random actions. Every decision scores the same 25
proposals and sends one of them.

For the constant correction (`bias-1.0`), save one number per sensor
after every actual command.

```text
error = clip((measured change − pretrained prediction) / 0.1, −4, 4)
offset = 0.1 × sum(last n errors) / (n + 0.3)
```

Here `n` is the available count up to eight. Each prediction uses the
history as it stood **before** its command. The first decision uses the
unaltered model. The same offset then applies to every proposal and both
steps. Adding the same movement to every candidate can still change its
ranking because the reward function is nonlinear and the second prediction
uses the corrected first step. The imagined moves never update the fit.

For `bias-wire`, omit each past error in turn and predict it from the
others in the current window. For a wire with predicted errors `p` and
observed errors `e`, multiply its offset by
`clip(sum(p × e) / (sum(p²) + 0.01), 0, 1)`. The estimate uses only
already observed outcomes. The rows overlap in time, so this check
can overestimate how useful a correction will be on the next step.

The corrections cost one extra single-command prediction per observed
transition plus a local ridge fit before each plan. We store up to eight
extra rows, whose original predictions already summarize earlier actions.
The eight most recent rows can therefore contain information from more
than eight decisions ago. No body name, reset flag, privileged state or
extra simulator step enters the controller.

## Three development fits

We tried 58 variants on fit 330, then extended 14 promising cases across
331 and 332 in successive rounds. Each fit used its four original
[development seeds](protocol.md) for all seven bodies. Each visit ran
200 decisions. Wins count strictly higher reward than immediate planning
over the 84 paired visits. The three fit columns are paired differences.
The failure counts cover 12 visits per unstable body. These comparisons
reuse the search data and provide no independent confirmation.

| Variant | Mean | Gain | Wins | 330 | 331 | 332 | Planar crashes | Cart falls | Quad crashes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `immediate` | -0.0045 | — | — | — | — | — | 150 | 138 | 124 |
| `zero` | -0.5751 | -0.5706 | 33 | -0.5587 | -0.6584 | -0.4947 | 108 | 126 | 84 |
| `bias-1.0` | +0.0229 | +0.0274 | 50 | +0.0105 | -0.0014 | +0.0730 | 151 | 124 | 117 |
| `recent-6` | +0.0192 | +0.0237 | 48 | +0.0224 | -0.0073 | +0.0560 | 152 | 123 | 112 |
| `hybrid-pooled` | +0.0169 | +0.0214 | 47 | +0.0192 | -0.0062 | +0.0511 | 151 | 127 | 117 |
| `bias-wire` | +0.0139 | +0.0184 | 45 | +0.0170 | +0.0138 | +0.0243 | 149 | 122 | 121 |
| `acceleration-0.5` | +0.0094 | +0.0139 | 46 | +0.0225 | -0.0417 | +0.0608 | 150 | 138 | 125 |
| `hybrid-wire` | +0.0074 | +0.0118 | 43 | +0.0012 | -0.0028 | +0.0371 | 148 | 134 | 120 |
| `hidden-1.0` | +0.0045 | +0.0089 | 42 | +0.0069 | +0.0143 | +0.0055 | 154 | 136 | 121 |
| `residual-0.5` | +0.0030 | +0.0074 | 42 | +0.0172 | -0.0020 | +0.0071 | 154 | 142 | 125 |
| `bias-pooled` | +0.0030 | +0.0074 | 43 | +0.0002 | -0.0029 | +0.0250 | 154 | 134 | 115 |
| `median-8` | +0.0012 | +0.0057 | 44 | +0.0118 | -0.0047 | +0.0100 | 153 | 133 | 116 |
| `hybrid-p0.3` | -0.0004 | +0.0040 | 41 | +0.0072 | +0.0021 | +0.0028 | 157 | 130 | 115 |
| `drift-3.0` | -0.0097 | -0.0052 | 40 | +0.0055 | -0.0405 | +0.0194 | 153 | 127 | 116 |
| `hybrid-p3.0` | -0.0100 | -0.0055 | 47 | +0.0110 | -0.0299 | +0.0023 | 153 | 134 | 119 |
| `bias-0.15` | -0.0212 | -0.0168 | 35 | +0.0108 | -0.0341 | -0.0270 | 152 | 130 | 126 |

### Mean reward per body

| Body | Zero | Immediate | `bias-1.0` | `bias-wire` | `recent-6` | `hybrid-pooled` |
|---|---:|---:|---:|---:|---:|---:|
| Telescoping arm | -0.6822 | +0.4610 | +0.4562 | +0.3645 | +0.4534 | +0.4801 |
| Reaching arm | -0.7054 | +0.0140 | +0.0509 | +0.0592 | +0.0223 | +0.0209 |
| Planar drone | -0.8320 | -0.8532 | -0.8554 | -0.8516 | -0.8531 | -0.8595 |
| Cart and pole | -0.0857 | -0.1847 | -0.0661 | -0.0582 | -0.0513 | -0.0993 |
| Tracker | -0.4985 | +0.6279 | +0.5869 | +0.5942 | +0.6061 | +0.6222 |
| Quadcopter | -0.2990 | -0.5317 | -0.4924 | -0.4960 | -0.4925 | -0.4922 |
| Rover | -0.9227 | +0.4355 | +0.4800 | +0.4853 | +0.4495 | +0.4462 |

The wire-specific estimate beat immediate planning on 10 of 12 cart
visits and zero commands on 7 of 12. It recorded 122 falls across 12
visits, versus 138 with immediate planning and 126 with zero commands.
That still means about ten falls per 20 seconds. Both drones scored
worse on average than zero commands. The telescoping arm and tracker
each lost reward in all three fits with the wire-specific correction.

## Did the forecasts actually improve?

**One-step prediction error increased on all seven bodies with the
constant offset.** With the wire-specific correction only the rover
improved. A gain in reward alone cannot establish that the model
learned more accurate physics.

To check prediction on identical data, the original immediate controller
chose each command. Five separate estimators predicted the sensor changes
for that command **before** execution. All received the same measured
outcome afterwards. The table shows mean absolute error in raw sensor
units, averaged over sensors, decisions and visits. Compare within each
row since the sensors have different scales. This measures a single
action on the reference path. It leaves open whether the ordering of
alternative actions or the second predicted step improved.

| Body | Immediate | `bias-1.0` | `bias-wire` | `recent-6` | `hybrid-pooled` | `acceleration-0.5` |
|---|---:|---:|---:|---:|---:|---:|
| Telescoping arm | 0.06766 | 0.07248 | 0.06889 | 0.07449 | 0.06829 | 0.06877 |
| Reaching arm | 0.10342 | 0.10698 | 0.10401 | 0.10861 | 0.10062 | 0.11434 |
| Planar drone | 0.12674 | 0.13009 | 0.12944 | 0.12859 | 0.12794 | 0.12744 |
| Cart and pole | 0.10661 | 0.11219 | 0.11010 | 0.11069 | 0.10811 | 0.10691 |
| Tracker | 0.05784 | 0.06186 | 0.05857 | 0.06306 | 0.05732 | 0.06854 |
| Quadcopter | 0.12085 | 0.12815 | 0.12471 | 0.12769 | 0.12204 | 0.13020 |
| Rover | 0.01065 | 0.01091 | 0.01055 | 0.01104 | 0.01031 | 0.00877 |

## Variants and reproducibility

The [raw results](./data/motion-calibration.json) include every pilot
and follow-up visit. Each entry under `cases` gives the input rule,
blend, ridge penalty and optional window length. The 14 rules under
`expanded` ran on all three fits. The other rules ran only on fit 330.
The `mae` values belong to the `immediate` rows. All 92 combinations
of fit and rule reproduced the initial screening scores exactly. The
two controls also match the [previous screen](./data/soft-base.json).

- The first grid used blends of 0.15, 0.5 and 1 with ridge penalty 0.3.
  `bias` estimates a constant offset. `control` adds the current motor
  commands, `residual` also uses the last sensor changes and `lag` adds
  the preceding commands. `rescale` uses each sensor's own neural
  forecast and `hidden` uses its last hidden features.
- `linear` fits movement itself from the same features as `residual`.
  `acceleration` fits the difference from the preceding clipped movement
  using the commands and an intercept. They blend these local predictions
  with the pretrained prediction. All targets use the same scale and clip
  as the constant correction.
- `drift` changes the penalty on a constant offset. `recent` shortens its
  window. `median` uses a median scaled by `n / (n + 0.3)`. `hybrid` and
  `affine` add an intercept to `hidden` and `rescale`, respectively.
  Suffixes beginning with `p` give the ridge penalty.
- `wire` and `pooled` estimate the blend from leave-one-out predictions
  separately per sensor or jointly across sensors. `forward` and
  `forward-all` instead predict each past error from earlier errors
  inside the window, individually and jointly, respectively.

Use the existing development archives or recreate them following the
[soft planning instructions](soft-planning.md#reproduce). The command
below recreates the whole search in a single results file.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.motion_calibration --jobs 5 \
  --output lab/.cache/r6/motion/motion-calibration.json
.venv/bin/python -m unittest lab.tests.test_motion_calibration
```

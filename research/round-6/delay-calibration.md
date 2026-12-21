# Can reward calibration remove the extra crashes?

**Only in ordinary conditions.** Full slope with a 0.01 ridge penalty
gave the highest mean reward in both conditions. All six selection fits
beat the clean 100 ms control with no delay (+0.0828) and with 40 ms
delay (+0.0863). With no delay there were as many planar drone crashes,
42 fewer cart falls and two fewer quadcopter crashes.
With delay, the quadcopter crashed six more times. **Every calibration
tested increased delayed quadcopter crashes** against that control.

## What changed

The [80 ms delay experiment](latency-protocol.md) trains the same 4,058
weights on equal numbers of episodes with zero or 40 ms of motor delay.
Here we reload six saved models and change only how they interpret the
last eight measured rewards. No weights are retrained. Every body gets the
same setting, and the controller receives no delay or body identifier.

The [existing calibration](context-learning.md) fits a temporary reward
correction in the model's learned feature space. The number in each setting
is its ridge penalty. Larger penalties damp the correction. We try 0.001,
the current choice, 0.003, an intermediate setting, and 0.01, the penalty
used during pretraining. The [earlier selection](choice.md) found that
stronger regularization could improve ordinary control at the expense of
adaptation to changed goals.

For each penalty we compare two ways to reduce the temporary correction
when the pretrained estimate already tracks recent rewards. With centered
predictions `a` and centered observed rewards `b`, compute
`s = dot(a, b) / (dot(a, a) + 0.001)`. Full slope retains
`clip(1 − s, 0, 1)` of the correction's variation. Half slope retains
`clip(1 − 0.5 × s, 0, 1)`. Both preserve its mean and use the original
correction with fewer than two observations. The separate 0.001 in this
slope calculation stays fixed throughout.

## Paired selection visits

Each setting uses fits 340–345, four starts per fit (44000–44023),
seven bodies and two motor conditions. Each 20 s visit has 250 decisions
of 80 ms, immediate planning, a two-command horizon and 5,000 total
proposals. Delay holds the previous command for the first 40 ms of every
decision, initially zero. The same seeds fix the wiring, starting state and
proposal menus across calibrations.

**Clean 100 ms** and **Clean 80 ms** are controls trained without added
delay from the [original selection data](./data/latency-selection.json).
They use the same 5,000-proposal budget. The 100 ms model makes 200
decisions and predicts 200 ms ahead. The 80 ms model makes 250 and
predicts 160 ms ahead. Comparing against **full-0.001** isolates inference
calibration on identical weights. Its 336 visits reproduced the stored
record exactly, including rewards, early and late scores, failures and
decision counts.

Higher reward is better. Each fit averages its 28 visits equally. Fits
and visits count strictly positive paired differences against the indicated
control. The final three columns count planar drone crashes, cart falls
and quadcopter crashes over 24 visits per body. A single visit can have
multiple resets.

### No added delay

| Setting | Reward | Δ vs 100 ms | Fits | Visits | Δ vs current | Fits | Visits | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean 100 ms | -0.0013 | — | — | — | -0.0550 | 0/6 | 60/168 | 298 | 283 | 250 |
| Clean 80 ms | +0.0468 | +0.0482 | 6/6 | 104/168 | -0.0069 | 1/6 | 74/168 | 293 | 237 | 250 |
| full-0.001 | +0.0537 | +0.0550 | 6/6 | 108/168 | — | — | — | 302 | 242 | 243 |
| full-0.003 | +0.0530 | +0.0543 | 5/6 | 106/168 | -0.0007 | 3/6 | 87/168 | 298 | 254 | 246 |
| full-0.01 | +0.0815 | +0.0828 | 6/6 | 116/168 | +0.0278 | 6/6 | 98/168 | 298 | 241 | 248 |
| half-0.001 | +0.0519 | +0.0532 | 5/6 | 104/168 | -0.0018 | 2/6 | 77/168 | 301 | 234 | 244 |
| half-0.003 | +0.0436 | +0.0449 | 5/6 | 101/168 | -0.0101 | 3/6 | 76/168 | 308 | 248 | 247 |
| half-0.01 | +0.0689 | +0.0703 | 6/6 | 108/168 | +0.0152 | 5/6 | 98/168 | 299 | 233 | 244 |

### 40 ms of motor delay

| Setting | Reward | Δ vs 100 ms | Fits | Visits | Δ vs current | Fits | Visits | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean 100 ms | -0.1829 | — | — | — | -0.0535 | 0/6 | 58/168 | 297 | 292 | 247 |
| Clean 80 ms | -0.2244 | -0.0414 | 2/6 | 69/168 | -0.0949 | 0/6 | 45/168 | 303 | 299 | 250 |
| full-0.001 | -0.1295 | +0.0535 | 6/6 | 110/168 | — | — | — | 294 | 277 | 249 |
| full-0.003 | -0.1152 | +0.0678 | 6/6 | 108/168 | +0.0143 | 3/6 | 92/168 | 299 | 275 | 250 |
| full-0.01 | -0.0966 | +0.0863 | 6/6 | 110/168 | +0.0329 | 5/6 | 82/168 | 295 | 269 | 253 |
| half-0.001 | -0.1165 | +0.0665 | 6/6 | 108/168 | +0.0130 | 3/6 | 79/168 | 300 | 269 | 251 |
| half-0.003 | -0.1222 | +0.0607 | 6/6 | 110/168 | +0.0073 | 4/6 | 82/168 | 300 | 263 | 253 |
| half-0.01 | -0.1057 | +0.0772 | 6/6 | 104/168 | +0.0237 | 4/6 | 88/168 | 295 | 264 | 253 |

### full-0.01 by body

Each mean covers 24 visits. The two differences after each mean use the same delay.

| Body | No delay | Δ vs 100 ms | Δ vs current | 40 ms | Δ vs 100 ms | Δ vs current |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| polar | +0.5287 | +0.1449 | +0.0556 | -0.2022 | +0.1384 | +0.1275 |
| arm | +0.1780 | +0.0738 | -0.0141 | +0.0633 | +0.0410 | -0.0229 |
| raw_drone | -0.8349 | -0.0012 | +0.0011 | -0.8282 | +0.0019 | -0.0002 |
| cartpole | -0.0423 | +0.1680 | -0.0022 | -0.1517 | +0.0996 | +0.0416 |
| tracker | +0.6832 | +0.0736 | +0.0324 | +0.5444 | +0.2869 | +0.0298 |
| quad | -0.5199 | +0.0184 | +0.0100 | -0.5555 | -0.0206 | -0.0196 |
| rover | +0.5780 | +0.1024 | +0.1121 | +0.4537 | +0.0571 | +0.0739 |

## What stronger regularization changed

The equally weighted mean across delay conditions rose from −0.0379 to
−0.0075 on the same weights. The largest gains over the current calibration
came from the rover without delay and the polar arm with delay. The other
arm lost reward in both conditions. The delayed mean rose in five fits,
yet only 82 of 168 paired visits improved. The median change was −0.0011.
The size of the wins matters here.

The delayed quadcopter lost reward in all six fits relative to the current
calibration. Its extra crashes relative to clean 100 ms appeared in five
fits, with one tie. The current calibration had the fewest quadcopter
crashes of the six settings in both conditions. Half slope at 0.01 had
the fewest ordinary cart falls, and half slope at 0.003 had the fewest
delayed cart falls.

Against clean 80 ms, full slope at 0.01 improved mean reward by 0.0347
without delay (five of six fits) and 0.1278 with delay (six of six).
It also recorded five extra planar crashes and four extra cart falls
without delay. That comparison changes both training and calibration.

These are exploratory results on the same starts used to select the
training distribution. This check covers neither new bodies nor changed
goals. The live controller and the locked study remain unchanged.

## Reproduce

The [runner](../../lab/continual/delay_calibration.py) loads
`ends-4-{340..345}.npz` from `lab/.cache/r6/latency-selection/` by
default. Pass `--archives` for another directory of these same checkpoints.
It fails if a checkpoint is missing. To validate the paired records and
print the tables directly from the [saved visits](./data/delay-calibration.json),
add `--report-only` to the runner command. The JSON field `calibration`
identifies the reference recipe. Each run's `case` selects its own slope
and ridge penalty from `cases`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.delay_calibration --jobs 4 --output research/round-6/data/delay-calibration.json
.venv/bin/python -W error -m unittest lab.tests.test_delay_calibration
```

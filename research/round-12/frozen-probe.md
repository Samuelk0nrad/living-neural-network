# Can a fresh sensor row recover motor response?

[Physics budgets](pretrain-scale.md) · [Original forecasts](pretrain-probe.md) · [Fit records](local-study/frozen/)

Only partly. After goal training, a fresh row beat simple rescaling in all six checkpoints. Even after refitting, every goal and online checkpoint scored below its own physics parent. Longer physics practice helped the refitted online forecast in two of three pairs.

## Held-out single-motor skill

Each pair shows short / long physics practice (2,048 / 8,192 updates), followed by 6,144 goal and 3,072 online updates. Skill is one minus squared error divided by squared target magnitude. Zero matches predicting no response. We pool readings within each fit, then average the three fits equally. The last column gives fresh-row differences, long minus short, for fits 1240, 1241 and 1242.

| Stage | Original | Rescaled | Fresh row | Paired differences |
|---|---:|---:|---:|---:|
| Physics | 0.577 / 0.658 | 0.586 / 0.679 | 0.622 / 0.706 | +0.093 / +0.094 / +0.064 |
| Goals | -1.501 / -2.497 | 0.029 / 0.038 | 0.095 / 0.114 | +0.035 / +0.075 / -0.054 |
| Online | 0.042 / 0.072 | 0.045 / 0.079 | 0.078 / 0.122 | +0.055 / +0.122 / -0.043 |

The archived sensor row kept nearly the same direction during goal training (minimum cosine 0.999999999995). Its average length fell to 0.95379 of its original length. Cosines between the goal and online rows ranged from 0.871 to 0.956.

## Where the fresh row still misses

Gain divides predicted RMS by actual RMS. Direction weights sign agreement by absolute response and gives ties half credit. Large arm and base responses dominate pooled skill. The much smaller 3D thrust response was overestimated even after physics practice.

| Family | Physics skill | Goal skill | Goal gain | Goal direction | Online skill |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.622 / 0.706 | 0.095 / 0.114 | 0.352 / 0.368 | 0.832 / 0.844 | 0.078 / 0.122 |
| Base | 0.718 / 0.805 | 0.096 / 0.125 | 0.275 / 0.285 | 0.785 / 0.802 | 0.082 / 0.133 |
| Mechanism | -0.375 / 0.206 | -1.540 / -1.328 | 1.442 / 1.408 | 0.690 / 0.691 | -2.031 / -2.032 |
| Arm | 0.604 / 0.682 | 0.134 / 0.146 | 0.237 / 0.250 | 0.896 / 0.899 | 0.120 / 0.169 |
| Flight | 0.559 / 0.668 | 0.122 / 0.160 | 0.602 / 0.636 | 0.835 / 0.850 | 0.114 / 0.154 |
| Thrust | -1.082 / -1.596 | -2.996 / -3.177 | 2.043 / 2.127 | 0.765 / 0.796 | -3.155 / -3.702 |

## Controls and shifts

The first three controls roll whole lives one place within each family and batch. They shift training labels before fitting, test predictions before scoring, or history state before querying while keeping the current packet fixed. The last two columns test the same fresh row on changed port counts and on histories holding each command for four packets. The layout test omits planar flight and changes the relative weight of each family.

| Stage | Shift labels | Shift predictions | Shift memory | Changed layout | Held commands |
|---|---:|---:|---:|---:|---:|
| Physics | -0.024 / -0.023 | -0.698 / -0.782 | -0.739 / -0.794 | 0.651 / 0.771 | 0.279 / 0.442 |
| Goals | -0.006 / -0.008 | -0.126 / -0.134 | -0.164 / -0.151 | 0.105 / 0.118 | -0.020 / 0.009 |
| Online | -0.009 / -0.009 | -0.114 / -0.153 | -0.181 / -0.176 | 0.079 / 0.134 | -0.002 / 0.024 |

## What was measured

After 16 forced commands, a ±0.7 pulse on one motor branches the same simulated world for 40 ms. The target is the difference in the two next sensor readings. Before observing either outcome we capture the two private query states, average over the motor axis, subtract and divide by five. The original row must recover the normal forecast within 0.000002 sensor units. Bias cancels.

For each frozen checkpoint we fit one 128-coefficient row by least squares across all sensors, motors and families. The scalar control fits a single multiplier on the same data. The first three physics-budget pairs use seed blocks starting at 2384000, 2384010 and 2384020. Offsets 0–2 fit on 720 lives and 18,720 responses. Offsets 3–4 test 480 fresh lives and 12,480 responses. Offsets 5 and 6 test 192 layout and 240 held-command lives. All six checkpoints per fit share the same simulated problems.

These exploratory results measure linear recovery from a particular state summary on imposed histories. They leave open what other summaries, nonlinear readouts, more fitting data or controller-chosen histories could recover. They do not establish information loss throughout the network or a causal effect on reward.

## Reproduction

From the repository root the first command verifies the archive and prints this report with NumPy alone. The second recomputes every field on CPU using Python 3.13, NumPy 2.5.5 and PyTorch 2.13.0. Numerical libraries can affect exact replay. To write new records, replace `--replay` with `--measure --out fresh-directory`.

```sh
python -m lab.continual.loop.frozen_probe --report
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m lab.continual.loop.frozen_probe --replay
```

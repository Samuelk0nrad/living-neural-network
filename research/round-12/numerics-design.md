# Why can four identical motor inputs produce different commands?

[Paired measurements](numerics.md) · [Random input study](motor-noise-design.md) · [Runner](../../lab/continual/loop/numerics.py)

In the random input study, both motors of every two-motor body stayed together when given identical inputs. The quad sometimes issued very different commands under the same restriction. This follow-up tests whether floating-point arithmetic can supply the initial distinction. It leaves the trained files, ordinary evaluator and live policy unchanged.

## Finding the first difference

I traced the [recurrent cell](../../lab/continual/loop/policy.py) on a separate quad start, 739000, with Physics fit 1240, no delay and a single life in the batch. Shared repeats one draw across all four motors. On packet zero the hidden state, sensor and motor pools and all 392 entries of the packed input were identical across motors for each of the 38 sensors.

The first difference appeared in the input matrix product **before adding bias**. The ordinary calculation flattens sensor and motor into 152 rows. At sensor 19 and output 255, counting from zero, the four dot products were `[1.1833918, 1.1833918, 1.1833917, 1.1833917]`. Those two values are adjacent FP32 numbers. In total 84 sensor and output pairs differed, all at sensor indices 1, 4, 7 and so on through 34.

| First packet stage | Largest range across the four motors |
| --- | ---: |
| Packed input | 0 |
| Matrix product | 1.1920929 × 10⁻⁷ |
| After bias | 5.9604645 × 10⁻⁸ |
| Candidate after tanh | 2.9802322 × 10⁻⁸ |
| Gate exponential | 1.1920929 × 10⁻⁷ |
| Updated recurrent state | 1.4901161 × 10⁻⁸ |
| Readout before sensor pooling | 2.9802322 × 10⁻⁸ |
| Issued command | 0 |

All four first commands were 0.7753545. The first unequal commands arrived at 160 ms, with a range of 2.682209 × 10⁻⁷. The range exceeded 0.1 at packet 86 and reached 1.8882174 within 500 readings. With Zero, the first unequal matrix product appeared on packet 1, the first unequal commands at 120 ms and the peak range reached 1.8645203. In both traces motors 0 and 1 remained identical to each other, as did 2 and 3. Recurrent feedback can amplify a rounding difference even when the initial command hides it.

## A small example without a checkpoint

The example repeats one input row and keeps the corresponding four nonzero terms of the dot product. The output width and number of rows matter. Run in the single-threaded [NumPy environment](reproduce.md).

```python
import numpy as np

x = np.zeros((152, 392), np.float32)
w = np.zeros((256, 392), np.float32)
j = [384, 387, 390, 391]
x[:, j] = [0.4666035771369934, -0.20698969066143036, 1, 0.25]
w[255, j] = [1.1725635528564453, -0.061082229018211365, 0.5976253747940063, 0.10400259494781494]
y = (x @ w.T)[:, 255]
p = x.reshape(1, 38, 4, 392)
z = (p.swapaxes(1, 2) @ w.T).swapaxes(1, 2)
print(y[:12])
print(np.ptp(y.reshape(38, 4), axis=1).max(), np.ptp(z, axis=2).max())
print(x[0].astype(float) @ w[255].astype(float))
```

On this x86 machine with NumPy 2.5.5 and OpenBLAS 0.3.34.237.2, the first six rows gave 1.1833918 and the next six gave 1.1833917. A boundary at six rows can divide a group of four into two pairs while leaving adjacent two-motor groups intact. The FP64 dot product was 1.1833917634036297. Rounding can depend on row position, matrix shape, processor and math library. Another build can give identical values throughout this example.

The second calculation gives each motor a separate 38-row matrix. The same sensor now has the same row offset in each matrix. It uses the original FP32 values and weights and restores the original axis order before adding bias. It neither copies a command between motors nor averages their outputs. In the two off-study visits above, this one change kept both state and command ranges exactly zero for all 500 readings. The test records the actual ranges on each platform.

## What the paired study measures

We reuse the [original measurements](motor-noise.md), including the eight starts per training block from 730000 through 730095, 0 and 40 ms motor delays, 40 ms readings, price 0.25 and 20 s visits. Direct and Physics use fits 1240–1251. Mixed uses 201260–201271 in that order. Each comparison uses the same checkpoint and random draws on both sides.

* **Ordinary control** uses independent inputs per motor every 80 ms on all eleven bodies. This measures sensitivity when the motors already have a source of distinction. We report the seven main bodies, four additional bodies and each body separately.
* **Symmetry controls** repeat Shared and Zero on the quad. We measure the mean and peak simultaneous command range per life. In the alternate calculation we also record the largest range for any single sensor and hidden coordinate over all 500 readings. The original archive records command ranges only.
* **Effect on behavior** includes mean reward change with a paired [training-block interval](confirmation.md), mean absolute change per matched life and total failure events. Opposite shifts in individual visits can cancel in the mean. A changed digest identifies a batch of eight with at least one changed command or reward bit. It cannot say how many lives changed or whether any change mattered.

The numerical comparison is exploratory and follows the unexpected quad result. One diverted trajectory says little about average performance. Even a reproducible difference in the two symmetry controls would only establish sensitivity to this calculation on these machines and starts. There is no selection criterion or change to the default arithmetic.

## Reproduce

From the repository root, verify the baseline first. The second replay compares all per-life measurements, trace digests and state peaks exactly. Each file in `research/round-12/numerics/trials` binds the projection, checkpoint, protocol and digest of its original measurement file.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m unittest lab.tests.test_loop_numerics
.venv/bin/python -W error -m lab.continual.loop.motor_noise --replay --jobs 6
.venv/bin/python -W error -m lab.continual.loop.numerics --replay --jobs 6
```

For a new archive, replace `--replay` with `--evaluate --resume` in the same order. Select one model and block with `--cases physics --fits 1240`. Exact replay depends on the numerical environment.

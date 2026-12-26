# How quickly does a motor forecast recover after a reversal?

[Physics budgets](pretrain-scale.md) · [Unchanged forecasts](pretrain-probe.md) · [Paired records](local-study/response/paired.npz)

After eight new commands (320 ms), arm forecast skill on the reversed motor was **-0.411 / 0.328** for short and long physics training. Subtracting the advantage on unchanged twins left +0.646 in favor of the longer schedule, positive in 8/8 pairs. After goal training that net gain was +0.0458 [-0.1281, +0.2074], with both reversed forecasts below zero. At the final online checkpoints it was -0.102, positive in 2/8. The final controllers earned similar rewards when they chose their own actions.

## What the controller saw

For each fit from 1240 to 1247 we generated 48 arms (9 readings, 3 motors) and 48 planar flight rigs (8 readings, 2 motors). Short and long used 2,048 and 8,192 physics updates. Both then received 6,144 goal and 3,072 online updates. We tested the frozen weights after each stage. The longer schedule changes the amount of data, number of optimizer steps and learning rate decay together.

After 16 commands we secretly reversed one random port on one copy of each body. Its twin retained the original wiring. The change applied to newly issued commands. The queue, mechanical state and recurrent memory continued. We disabled unrelated arm wiring changes and flight target jumps, keeping the ordinary delays, collisions and relaunches. Every packet took 40 ms.

## Forecasts with identical commands

Both twins received the same random command sequence across all budgets and stages. Their readings and rewards could diverge after the reversal. At each listed time we queried only the affected port, using +0.7 and −0.7 with other commands zero. Queries branched from the current state without advancing it. We compared the forecast difference to the next sensor difference from two physical branches. At packet zero the controller has seen no changed response. Its forecasts must match across twins while the true responses have opposite signs.

Pairs show **short / long**. Skill is one minus squared error divided by squared physical response. Zero matches forecasting no effect. Direction weights sign agreement by absolute response, with half credit for ties. We pool readings within each fit, then average the fits equally. Rig crashes and delays can produce a zero immediate response. Errors on those rows still count toward squared error.

The net gain is (long − short on reversed bodies) − (long − short on unchanged bodies). It compares disruption at a given time. The larger initial error of a stronger model can give it more room to recover. Intervals are pointwise 95% percentiles from 20,000 resamples of the eight paired fits. Wins count strictly positive net differences. These exploratory comparisons share training fits with earlier studies and cover multiple times and outcomes.

### Arm

| Stage | Packets | Reversed skill | Unchanged skill | Net skill gain [95% interval] | Wins | Reversed direction | Unchanged direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Physics | 0 | -2.163 / -2.702 | 0.834 / 0.939 | -0.6438 [-0.7299, -0.5595] | 0/8 | 0.014 / 0.010 | 0.986 / 0.990 |
| Physics | 4 | -1.175 / -0.688 | 0.856 / 0.950 | +0.3927 [+0.2967, +0.4878] | 8/8 | 0.034 / 0.221 | 0.986 / 0.990 |
| Physics | 8 | -0.411 / 0.328 | 0.867 / 0.959 | +0.6465 [+0.5355, +0.7726] | 8/8 | 0.304 / 0.788 | 0.986 / 0.990 |
| Physics | 16 | 0.422 / 0.862 | 0.876 / 0.966 | +0.3501 [+0.2687, +0.4244] | 8/8 | 0.899 / 0.976 | 0.988 / 0.990 |
| Physics | 32 | 0.832 / 0.954 | 0.888 / 0.965 | +0.0446 [+0.0241, +0.0656] | 8/8 | 0.983 / 0.988 | 0.988 / 0.989 |
| Goals | 0 | -0.736 / -1.280 | -0.226 / -0.386 | -0.3834 [-0.9511, +0.1231] | 3/8 | 0.233 / 0.174 | 0.767 / 0.826 |
| Goals | 4 | -0.368 / -0.661 | -0.214 / -0.384 | -0.1226 [-0.3971, +0.1135] | 5/8 | 0.573 / 0.547 | 0.784 / 0.811 |
| Goals | 8 | -0.274 / -0.398 | -0.213 / -0.384 | +0.0458 [-0.1281, +0.2074] | 5/8 | 0.653 / 0.712 | 0.764 / 0.818 |
| Goals | 16 | -0.191 / -0.335 | -0.216 / -0.390 | +0.0300 [-0.0932, +0.1448] | 5/8 | 0.799 / 0.796 | 0.811 / 0.833 |
| Goals | 32 | -0.201 / -0.335 | -0.220 / -0.372 | +0.0177 [-0.0556, +0.0918] | 4/8 | 0.774 / 0.824 | 0.775 / 0.824 |
| Online | 0 | -0.147 / -0.302 | 0.092 / 0.176 | -0.2379 [-0.4392, -0.0531] | 2/8 | 0.085 / 0.076 | 0.915 / 0.924 |
| Online | 4 | -0.002 / -0.056 | 0.094 / 0.182 | -0.1415 [-0.2720, -0.0285] | 2/8 | 0.617 / 0.511 | 0.881 / 0.920 |
| Online | 8 | 0.054 / 0.032 | 0.104 / 0.185 | -0.1020 [-0.2149, -0.0057] | 2/8 | 0.814 / 0.744 | 0.905 / 0.939 |
| Online | 16 | 0.083 / 0.115 | 0.099 / 0.180 | -0.0498 [-0.1110, +0.0046] | 3/8 | 0.874 / 0.874 | 0.916 / 0.940 |
| Online | 32 | 0.098 / 0.156 | 0.098 / 0.199 | -0.0430 [-0.0763, -0.0150] | 1/8 | 0.916 / 0.911 | 0.917 / 0.955 |

### Planar flight

| Stage | Packets | Reversed skill | Unchanged skill | Net skill gain [95% interval] | Wins | Reversed direction | Unchanged direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Physics | 0 | -2.880 / -3.090 | 0.453 / 0.490 | -0.2475 [-0.4548, -0.0608] | 2/8 | 0.044 / 0.034 | 0.956 / 0.966 |
| Physics | 4 | -0.870 / -0.097 | 0.290 / 0.478 | +0.5850 [+0.3794, +0.7596] | 8/8 | 0.328 / 0.639 | 0.955 / 0.960 |
| Physics | 8 | -0.029 / 0.241 | 0.257 / 0.370 | +0.1559 [-0.0109, +0.3235] | 5/8 | 0.733 / 0.868 | 0.945 / 0.957 |
| Physics | 16 | -0.107 / 0.081 | 0.233 / 0.224 | +0.1965 [-0.0011, +0.3910] | 5/8 | 0.769 / 0.872 | 0.920 / 0.902 |
| Physics | 32 | 0.196 / 0.343 | 0.378 / 0.342 | +0.1828 [+0.0756, +0.2765] | 7/8 | 0.777 / 0.836 | 0.900 / 0.873 |
| Goals | 0 | -4.544 / -8.869 | -3.120 / -6.537 | -0.9079 [-3.2016, +1.0813] | 3/8 | 0.325 / 0.251 | 0.675 / 0.749 |
| Goals | 4 | -4.178 / -7.402 | -4.195 / -7.739 | +0.3192 [-0.3513, +0.9946] | 4/8 | 0.525 / 0.478 | 0.708 / 0.721 |
| Goals | 8 | -5.389 / -8.787 | -5.294 / -8.937 | +0.2450 [-0.3236, +0.8283] | 5/8 | 0.560 / 0.611 | 0.689 / 0.689 |
| Goals | 16 | -6.978 / -10.943 | -5.547 / -8.694 | -0.8185 [-2.3087, +0.5101] | 4/8 | 0.618 / 0.741 | 0.673 / 0.614 |
| Goals | 32 | -2.955 / -5.275 | -2.867 / -5.458 | +0.2705 [-0.4437, +1.1263] | 4/8 | 0.620 / 0.655 | 0.676 / 0.697 |
| Online | 0 | -0.511 / -0.817 | 0.079 / 0.036 | -0.2627 [-0.5268, -0.0037] | 3/8 | 0.211 / 0.185 | 0.789 / 0.815 |
| Online | 4 | -0.206 / -0.429 | 0.008 / -0.074 | -0.1410 [-0.3298, +0.0432] | 2/8 | 0.486 / 0.447 | 0.802 / 0.796 |
| Online | 8 | -0.201 / -0.409 | -0.044 / -0.126 | -0.1269 [-0.2831, +0.0013] | 1/8 | 0.624 / 0.570 | 0.773 / 0.801 |
| Online | 16 | -0.277 / -0.301 | -0.092 / -0.249 | +0.1330 [-0.0090, +0.3359] | 6/8 | 0.661 / 0.691 | 0.759 / 0.735 |
| Online | 32 | -0.074 / -0.160 | -0.024 / -0.097 | -0.0130 [-0.1380, +0.1021] | 4/8 | 0.664 / 0.645 | 0.718 / 0.764 |

## What happened when the final controllers acted?

We restarted the same worlds with fresh memory and let each final controller act every 40 ms. The reversed and unchanged twins received identical actions up to and including the first changed command. A third branch replayed the unchanged twin’s complete commands through the reversed wiring. We verified that the tape reproduces the unchanged twin exactly on intact wiring. All lives count, including time spent grounded.

Entries show mean physical reward, **short / long**. Each window counts transitions after the reversal. The last row per body includes all 32 transitions (1.28 seconds). The net gain subtracts the long advantage on unchanged twins from its advantage on reversed twins.

| Body | Packets | Reversed | Unchanged | Reversed with replay | Reversed gain [95% interval] | Net gain [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Arm | 1–4 | 0.658 / 0.657 | 0.669 / 0.669 | 0.660 / 0.658 | -0.0012 [-0.0222, +0.0232] | -0.0008 [-0.0082, +0.0057] |
| Arm | 5–8 | 0.645 / 0.643 | 0.724 / 0.716 | 0.659 / 0.647 | -0.0024 [-0.0364, +0.0282] | +0.0056 [-0.0288, +0.0406] |
| Arm | 9–16 | 0.648 / 0.658 | 0.772 / 0.773 | 0.573 / 0.584 | +0.0099 [-0.0386, +0.0460] | +0.0084 [-0.0405, +0.0541] |
| Arm | 17–32 | 0.766 / 0.768 | 0.826 / 0.837 | 0.423 / 0.507 | +0.0027 [-0.0401, +0.0437] | -0.0085 [-0.0386, +0.0255] |
| Arm | 1–32 | 0.708 / 0.711 | 0.780 / 0.785 | 0.519 / 0.563 | +0.0034 [-0.0333, +0.0354] | -0.0016 [-0.0322, +0.0281] |
| Planar flight | 1–4 | -0.788 / -0.780 | -0.781 / -0.775 | -0.788 / -0.780 | +0.0081 [-0.0302, +0.0520] | +0.0024 [-0.0067, +0.0096] |
| Planar flight | 5–8 | -0.861 / -0.853 | -0.827 / -0.828 | -0.859 / -0.850 | +0.0080 [-0.0217, +0.0365] | +0.0091 [-0.0037, +0.0239] |
| Planar flight | 9–16 | -0.907 / -0.902 | -0.849 / -0.860 | -0.907 / -0.906 | +0.0052 [-0.0231, +0.0338] | +0.0171 [-0.0064, +0.0398] |
| Planar flight | 17–32 | -0.845 / -0.838 | -0.806 / -0.808 | -0.843 / -0.870 | +0.0061 [-0.0179, +0.0303] | +0.0079 [-0.0049, +0.0200] |
| Planar flight | 1–32 | -0.855 / -0.849 | -0.816 / -0.819 | -0.854 / -0.865 | +0.0064 [-0.0111, +0.0220] | +0.0097 [-0.0004, +0.0200] |

Over packets 17–32, the long-minus-short difference in the benefit of live control over replay was -0.0819 [-0.1106, -0.0471] on arms and +0.0332 [+0.0219, +0.0454] in flight. The long controller’s replay alone did better on arms and worse in flight. A large advantage over its own replay can reflect a poor tape. This control measures the value of continuing to respond relative to that fallback. It cannot establish that the controller identified the wiring or used its sensor forecast to steer.

The forced and closed-loop visits follow different trajectories. The imposed histories show how the existing forecast output changes with experience. They cannot establish why the training stages differ, how much information other readouts could recover, or a causal effect on control.

## Reproduction

For fit index i starting at zero, seed 5013600 + 2i draws the arm batch and the next seed draws the rig batch. Resampling uses NumPy default_rng(5013620). The record includes all 48 checkpoint digests, history and label fingerprints, pooled sensor totals and per-life interval rewards.

The first command validates the archive and prints this page with NumPy alone. The second runs the measurements on CPU and checks every field. For a fresh archive use `--write --out fresh-directory` in place of `--replay`. Exact replay can depend on numerical libraries.

```sh
python -m lab.continual.loop.pretrain_response --report
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m lab.continual.loop.pretrain_response --replay
```

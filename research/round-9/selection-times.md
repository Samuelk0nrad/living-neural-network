# How much time does sensor weighting take?

One logical CPU (6) on Intel(R) Core(TM) i7-14700K,
with Python 3.13.13 and NumPy 2.5.5. One math thread.
All controllers use training seed 960. Each starts with 128 recorded
actions, then takes 50 warm-up decisions. Each layout contributes
1,000 timed decisions, including proposal generation, forecasting,
reward adaptation, selection and observing the result. Simulator time,
rendering, networking and loading the weights are excluded.

Cells show the 99th percentile in milliseconds per decision. Max gives
the single slowest cycle across all four layouts. Misses count all
cycles over 80 ms. These timings describe one machine and run.

| Model | Rover · 2 | Arm · 8 | Quad · 38 | Generated · 30 | Max | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.747 | 1.111 | 2.955 | 2.463 | 4.016 | 0 |
| Self | 0.999 | 1.518 | 4.195 | 3.612 | 5.929 | 0 |
| Uniform | 1.048 | 2.701 | 6.061 | 3.721 | 6.902 | 0 |
| Select | 1.277 | 1.851 | 5.776 | 4.707 | 6.004 | 0 |
| Prior · Self | 0.992 | 1.619 | 5.979 | 4.526 | 6.762 | 0 |
| Prior · Uniform | 1.058 | 1.567 | 4.356 | 3.730 | 4.683 | 0 |
| Prior · Select | 1.224 | 1.957 | 5.732 | 5.109 | 6.884 | 0 |
| Fit · Self | 0.992 | 1.521 | 6.020 | 4.356 | 6.927 | 0 |
| Fit · Uniform | 1.050 | 1.581 | 4.409 | 3.742 | 4.647 | 0 |
| Fit · Select | 1.248 | 1.880 | 6.100 | 4.728 | 6.981 | 0 |

Column numbers give sensor counts. The learned weighting compares
all pairs. The fixed controls can use the single value or a simple
mean at inference. The GPU training controls use the same matrix
operations as learned weighting.

[Selection experiment](selection.md) · [Raw times in nanoseconds](data/selection-times.json.gz)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)

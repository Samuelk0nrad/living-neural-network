# Timing follow-up

All training runs vary the physical coefficients. Only the transport delay distribution
changes between immediate and varied training. One step is 100 ms. Higher reward is better.
See the [design](protocol.md#follow-up-decided-after-seeing-the-pilot), [raw trials](timing.json)
and [interpretation](README.md).

## Jointed arm

| Training delay | Steps | Weights | First 5 s | All 20 s | Last 10 s | Crashes | Source RMSE before → after |
|---|---:|---|---:|---:|---:|---:|---:|
| Immediate | 1 | online | +0.177 | +0.283 | +0.274 | 0.00 | 0.0299 → 0.0534 |
| Immediate | 1 | frozen | +0.134 | +0.240 | +0.242 | 0.00 | 0.0299 → 0.0299 |
| Immediate | 2 | online | +0.136 | +0.271 | +0.269 | 0.00 | 0.0299 → 0.0542 |
| Immediate | 2 | frozen | +0.145 | +0.258 | +0.265 | 0.00 | 0.0299 → 0.0299 |
| Varied | 1 | online | +0.001 | +0.187 | +0.181 | 0.00 | 0.0419 → 0.0686 |
| Varied | 1 | frozen | -0.179 | -0.055 | -0.048 | 0.00 | 0.0419 → 0.0419 |
| Varied | 2 | online | +0.039 | +0.167 | +0.108 | 0.00 | 0.0419 → 0.0659 |
| Varied | 2 | frozen | -0.062 | -0.011 | -0.032 | 0.00 | 0.0419 → 0.0419 |

Effect of varying training delay with two-step planning and online updates

- First 5 s averaged -0.097 with gains in 5/24 trials. Changes by training seed were -0.063, -0.066, -0.163.
- Last 10 s averaged -0.161 with gains in 7/24 trials. Changes by training seed were -0.026, -0.412, -0.045.

## Arm with 100 ms delay

| Training delay | Steps | Weights | First 5 s | All 20 s | Last 10 s | Crashes | Source RMSE before → after |
|---|---:|---|---:|---:|---:|---:|---:|
| Immediate | 1 | online | -0.589 | -0.654 | -0.688 | 0.00 | 0.0299 → 0.0638 |
| Immediate | 1 | frozen | -0.502 | -0.514 | -0.547 | 0.00 | 0.0299 → 0.0299 |
| Immediate | 2 | online | -0.516 | -0.514 | -0.583 | 0.00 | 0.0299 → 0.0627 |
| Immediate | 2 | frozen | -0.380 | -0.328 | -0.313 | 0.00 | 0.0299 → 0.0299 |
| Varied | 1 | online | -0.514 | -0.653 | -0.719 | 0.00 | 0.0419 → 0.0656 |
| Varied | 1 | frozen | -0.443 | -0.455 | -0.503 | 0.00 | 0.0419 → 0.0419 |
| Varied | 2 | online | -0.360 | -0.214 | -0.173 | 0.00 | 0.0419 → 0.0651 |
| Varied | 2 | frozen | -0.260 | -0.133 | -0.127 | 0.00 | 0.0419 → 0.0419 |

Effect of varying training delay with two-step planning and online updates

- First 5 s averaged +0.156 with gains in 15/24 trials. Changes by training seed were +0.035, +0.319, +0.115.
- Last 10 s averaged +0.410 with gains in 21/24 trials. Changes by training seed were +0.489, +0.302, +0.440.

## Raw two-rotor drone

| Training delay | Steps | Weights | First 5 s | All 20 s | Last 10 s | Crashes | Source RMSE before → after |
|---|---:|---|---:|---:|---:|---:|---:|
| Immediate | 1 | online | -0.854 | -0.875 | -0.889 | 13.79 | 0.0299 → 0.0616 |
| Immediate | 1 | frozen | -0.869 | -0.874 | -0.877 | 13.79 | 0.0299 → 0.0299 |
| Immediate | 2 | online | -0.870 | -0.882 | -0.890 | 13.88 | 0.0299 → 0.0624 |
| Immediate | 2 | frozen | -0.859 | -0.874 | -0.887 | 13.58 | 0.0299 → 0.0299 |
| Varied | 1 | online | -0.866 | -0.881 | -0.897 | 14.04 | 0.0419 → 0.0678 |
| Varied | 1 | frozen | -0.875 | -0.883 | -0.892 | 13.88 | 0.0419 → 0.0419 |
| Varied | 2 | online | -0.866 | -0.874 | -0.879 | 13.96 | 0.0419 → 0.0703 |
| Varied | 2 | frozen | -0.866 | -0.878 | -0.880 | 14.17 | 0.0419 → 0.0419 |

Effect of varying training delay with two-step planning and online updates

- First 5 s averaged +0.004 with gains in 15/24 trials. Changes by training seed were +0.008, -0.003, +0.007.
- Last 10 s averaged +0.012 with gains in 12/24 trials. Changes by training seed were +0.029, +0.005, +0.002.

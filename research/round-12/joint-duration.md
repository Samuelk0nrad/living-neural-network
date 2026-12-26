# Does asking for both durations improve steering?

Joint had higher mean steering reward than 40/40 in 3 of four lessons and higher than 320/320 in 0 of four. For keep, the changes were -0.0021 (2/3) and -0.0607 (0/3), respectively.

These 9 public development screens and 36 displacement checks reuse the same three parent and fit pairs across lessons. All runs used 640 physics and 1,024 goal updates. Fixed rows give physics / refresh durations in ms. Joint weights both durations equally for the same history and commands, using private codes 0 and −0.75 for one and eight 40 ms ticks. Fixed models give one forecast for both labels. All use one readout pass. Joint changes both the training labels and the input, with extra query work.

Plain, light and keep share physics weights and use goal refresh weights 0, 0.01 and 0.1. Motion uses 0.1 and omits the reward forecast loss. Before means after physics, before goal practice. Changes subtract the fixed reference from Joint within fits A, B and C. Parentheses count positive changes.

## Closed-loop reward

The controller acts every 40 ms without private queries. Mean physical reward covers 64 decisions and 32 matched starts in each of five families, then averages the three fits. Zero commands averaged -0.1781. The last five columns of the first table show Joint by family. The steering arm has nine sensors and three motors.

| Lesson | 40/40 | 320/320 | Joint | Base | Mechanism | Arm | Planar | Four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | -0.0545 | 0.0040 | -0.0307 | -0.0893 | 0.4512 | 0.5121 | -0.7431 | -0.2841 |
| light | -0.0257 | 0.0377 | -0.0069 | -0.0547 | 0.4854 | 0.5568 | -0.7343 | -0.2876 |
| keep | -0.0247 | 0.0340 | -0.0267 | -0.0800 | 0.4398 | 0.5313 | -0.7415 | -0.2833 |
| motion | -0.0359 | 0.0096 | 0.0014 | -0.0422 | 0.5082 | 0.5646 | -0.7512 | -0.2726 |

| Reference | Lesson | Δ A / B / C | Mean Δ | Base | Mechanism | Arm | Planar | Four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40/40 | plain | +0.0196 / +0.0178 / +0.0341 | +0.0238 (3/3) | +0.0522 (3/3) | +0.0273 (3/3) | +0.0418 (3/3) | -0.0062 (1/3) | +0.0040 (2/3) |
| 40/40 | light | -0.0065 / +0.0765 / -0.0134 | +0.0189 (1/3) | +0.0298 (1/3) | +0.0370 (2/3) | +0.0448 (1/3) | -0.0086 (1/3) | -0.0087 (0/3) |
| 40/40 | keep | +0.0005 / +0.0131 / -0.0197 | -0.0021 (2/3) | +0.0033 (2/3) | +0.0047 (2/3) | -0.0093 (1/3) | -0.0009 (2/3) | -0.0081 (1/3) |
| 40/40 | motion | -0.0033 / +0.0594 / +0.0558 | +0.0373 (2/3) | +0.0669 (3/3) | +0.0566 (2/3) | +0.0658 (2/3) | -0.0085 (1/3) | +0.0057 (2/3) |
| 320/320 | plain | -0.0723 / -0.0116 / -0.0202 | -0.0347 (0/3) | -0.0336 (2/3) | -0.0547 (0/3) | -0.0667 (0/3) | -0.0122 (1/3) | -0.0062 (0/3) |
| 320/320 | light | -0.0734 / +0.0072 / -0.0675 | -0.0446 (1/3) | -0.0853 (1/3) | -0.0830 (0/3) | -0.0421 (1/3) | +0.0042 (2/3) | -0.0166 (0/3) |
| 320/320 | keep | -0.0390 / -0.0506 / -0.0927 | -0.0607 (0/3) | -0.0689 (0/3) | -0.1557 (0/3) | -0.0631 (1/3) | -0.0075 (1/3) | -0.0086 (1/3) |
| 320/320 | motion | -0.0819 / +0.0416 / +0.0157 | -0.0082 (2/3) | -0.0199 (2/3) | -0.0222 (1/3) | +0.0054 (2/3) | -0.0111 (0/3) | +0.0068 (2/3) |

## Held-command forecasts

After 16 random commands, the scorer compares +0.7 with −0.7 on each motor separately. The three layouts are arm 8/4, planar 8/2 and four-rotor 14/4 in sensors/motors, each with 64 histories. Only the scorer knows the target channels. The separate five-family pulse screen has 32 histories per family and lacks a 320 ms test for 40/40. It contributes no rows here.

Triples give direction / skill / gain. Direction weights signs by absolute effect with half credit for ties. Skill is 1 − squared error / squared effect, including zero-effect pairs. Gain is predicted RMS / actual RMS. Pool sums within fit before averaging ratios across fits. The last three columns give target skill. Compare rows on the same physical label.

After goals, Joint keep had target skill -13.45 at 40 ms and 0.0334 at 320 ms. Its corresponding gains were 3.94 and 0.092. Negative skill means more squared error than predicting no effect.

### 40 ms labels

| Training ms | Lesson | All sensors | Targets | Arm skill | Planar skill | Four-rotor skill |
| --- | --- | --- | --- | --- | --- | --- |
| 40/40 | keep before | 0.958 / 0.851 / 0.779 | 0.807 / 0.0127 / 0.827 | 0.436 | -12.2 | -4.56 |
| 40/40 | motion before | 0.958 / 0.854 / 0.781 | 0.807 / 0.0374 / 0.772 | 0.412 | -10.5 | -4.22 |
| 40/40 | plain | 0.748 / -1.96 / 1.51 | 0.519 / -571 / 22.2 | -240 | -5.38e+03 | -7.08e+03 |
| 40/40 | light | 0.872 / 0.551 / 0.553 | 0.537 / -10.1 / 3.18 | -2.23 | -270 | -76.4 |
| 40/40 | keep | 0.889 / 0.654 / 0.597 | 0.586 / -2.78 / 1.75 | -0.455 | -69.1 | -28.6 |
| 40/40 | motion | 0.882 / 0.667 / 0.608 | 0.567 / -3.86 / 2.04 | -0.834 | -89.4 | -37.9 |
| 320/320 | keep before | 0.959 / -9.16 / 3.56 | 0.874 / -494 / 22.8 | -279 | -3.81e+03 | -4.59e+03 |
| 320/320 | motion before | 0.964 / -9.9 / 3.66 | 0.887 / -607 / 25.3 | -372 | -4.56e+03 | -4.89e+03 |
| 320/320 | plain | 0.854 / -3.34 / 2.16 | 0.643 / -501 / 22 | -152 | -9.62e+03 | -4.89e+03 |
| 320/320 | light | 0.947 / -5.15 / 2.78 | 0.814 / -320 / 18.2 | -137 | -4.23e+03 | -3.16e+03 |
| 320/320 | keep | 0.957 / -7.67 / 3.27 | 0.858 / -411 / 20.8 | -240 | -3.13e+03 | -3.61e+03 |
| 320/320 | motion | 0.960 / -7 / 3.16 | 0.865 / -358 / 19.4 | -207 | -2.9e+03 | -3.12e+03 |
| Joint | keep before | 0.963 / 0.455 / 1.26 | 0.852 / -8.9 / 3.55 | -3.08 | -155 | -85.8 |
| Joint | motion before | 0.964 / 0.382 / 1.3 | 0.864 / -15.8 / 4.6 | -8.06 | -241 | -99.5 |
| Joint | plain | 0.805 / -2.15 / 1.83 | 0.515 / -557 / 23.6 | -160 | -1.27e+04 | -4.47e+03 |
| Joint | light | 0.908 / 0.477 / 0.879 | 0.614 / -21.3 / 4.66 | -5.38 | -495 | -187 |
| Joint | keep | 0.927 / 0.556 / 0.894 | 0.724 / -13.4 / 3.94 | -3.55 | -308 | -116 |
| Joint | motion | 0.939 / 0.452 / 0.997 | 0.738 / -13 / 3.91 | -4.14 | -263 | -115 |

### 320 ms labels

| Training ms | Lesson | All sensors | Targets | Arm skill | Planar skill | Four-rotor skill |
| --- | --- | --- | --- | --- | --- | --- |
| 40/40 | keep before | 0.746 / 0.117 / 0.125 | 0.649 / 0.00774 / 0.0148 | 0.0148 | 0.00344 | -0.00071 |
| 40/40 | motion before | 0.745 / 0.117 / 0.125 | 0.657 / 0.00741 / 0.0139 | 0.0134 | 0.00533 | -2.67e-05 |
| 40/40 | plain | 0.575 / -0.00236 / 0.242 | 0.512 / -0.18 / 0.398 | -0.142 | -0.705 | -0.173 |
| 40/40 | light | 0.629 / 0.067 / 0.0887 | 0.519 / 0.000142 / 0.057 | 0.00453 | -0.0376 | -0.00144 |
| 40/40 | keep | 0.631 / 0.0773 / 0.0957 | 0.528 / 0.00188 / 0.0314 | 0.00589 | -0.00403 | -0.0026 |
| 40/40 | motion | 0.635 / 0.0811 / 0.0975 | 0.529 / 0.00179 / 0.0366 | 0.00708 | -0.0242 | -0.00218 |
| 320/320 | keep before | 0.847 / 0.417 / 0.571 | 0.755 / 0.232 / 0.409 | 0.438 | -0.292 | 0.0256 |
| 320/320 | motion before | 0.853 / 0.432 / 0.588 | 0.766 / 0.27 / 0.453 | 0.506 | -0.412 | 0.0436 |
| 320/320 | plain | 0.708 / 0.164 / 0.347 | 0.600 / -0.0381 / 0.394 | 0.0735 | -1.31 | -0.045 |
| 320/320 | light | 0.816 / 0.338 / 0.447 | 0.708 / 0.131 / 0.326 | 0.26 | -0.368 | 0.0195 |
| 320/320 | keep | 0.834 / 0.367 / 0.524 | 0.737 / 0.201 / 0.373 | 0.38 | -0.23 | 0.0191 |
| 320/320 | motion | 0.842 / 0.376 / 0.508 | 0.749 / 0.211 / 0.349 | 0.381 | -0.265 | 0.0456 |
| Joint | keep before | 0.823 / 0.218 / 0.203 | 0.718 / 0.0509 / 0.0655 | 0.0845 | 0.0127 | 0.0124 |
| Joint | motion before | 0.835 / 0.243 / 0.22 | 0.735 / 0.0787 / 0.0935 | 0.131 | 0.00177 | 0.0207 |
| Joint | plain | 0.619 / 0.0748 / 0.294 | 0.516 / -0.15 / 0.425 | -0.0495 | -1.95 | -0.0877 |
| Joint | light | 0.723 / 0.133 / 0.142 | 0.585 / 0.0165 / 0.0842 | 0.0287 | -0.0511 | 0.00813 |
| Joint | keep | 0.761 / 0.163 / 0.161 | 0.637 / 0.0334 / 0.0917 | 0.0634 | -0.0599 | 0.00518 |
| Joint | motion | 0.792 / 0.208 / 0.201 | 0.671 / 0.0591 / 0.122 | 0.103 | -0.0475 | 0.0152 |

### Paired skill changes after goals

| Reference | Lesson | 40 ms all | 40 ms target | 320 ms all | 320 ms target |
| --- | --- | --- | --- | --- | --- |
| 40/40 | plain | -0.1838 (1/3) | +14.0303 (1/3) | +0.0772 (3/3) | +0.0297 (1/3) |
| 40/40 | light | -0.0740 (1/3) | -11.2075 (1/3) | +0.0665 (3/3) | +0.0163 (3/3) |
| 40/40 | keep | -0.0981 (0/3) | -10.6705 (0/3) | +0.0855 (3/3) | +0.0315 (3/3) |
| 40/40 | motion | -0.2157 (0/3) | -9.1872 (0/3) | +0.1267 (3/3) | +0.0573 (3/3) |
| 320/320 | plain | +1.1999 (2/3) | -55.3446 (1/3) | -0.0895 (0/3) | -0.1123 (0/3) |
| 320/320 | light | +5.6300 (3/3) | +298.9257 (3/3) | -0.2047 (0/3) | -0.1146 (0/3) |
| 320/320 | keep | +8.2294 (3/3) | +397.2271 (3/3) | -0.2044 (0/3) | -0.1673 (0/3) |
| 320/320 | motion | +7.4558 (3/3) | +344.8921 (3/3) | -0.1682 (0/3) | -0.1518 (0/3) |

These screens cannot isolate the effect of the duration code or establish that forecast skill caused the reward changes.

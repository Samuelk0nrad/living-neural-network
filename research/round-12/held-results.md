# Does a longer private motor forecast improve steering?

**Mean reward rose for all four lessons in each of three paired fits.** Switching from 40/40 to 320/320 ms raised the five-family mean by +0.0455 to +0.0634 across lessons. Most of the gain came from base, mechanism and arm. Both flight families had mixed results across fits. The same three fits recur across lessons. Plain gained +0.0585 even with no refresh loss during goals.

These 8 development screens and 32 displacement checks compare fixed private forecasts. Training ms lists the physics horizon first and the goal refresh horizon second. The model receives no duration input. The scorer holds a command for one or eight ticks. The controller still chooses a new command every 40 ms.

Fits A, B and C pair seeds 2400111, 2401111 and 2402111 with parents 1240, 1241 and 1242 after 8,192 updates. Each width-128 fit used 640 more physics updates and 1,024 goal updates of 16 lives × 24 steps. Plain uses reward alone during goals. Light and keep add forecast loss with weights 0.01 and 0.1. Motion uses 0.1 and omits the reward forecast loss in both phases.

## Self-chosen actions over 64 steps

Each return is the mean physical reward over 64 decisions and 32 starts per family, then over fits. The five families have equal weight. The zero-command reference shares the starts and external draws at seed 2320001. Steering uses arm 9/3, planar flight 8/2 and four-rotor flight 14/4 (sensors/motors), alongside base 7/3 and mechanism 5/2.

| Training ms | Lesson | Overall | Base | Mechanism | Arm | Planar | Four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | Zero command | -0.1781 | -0.1551 | 0.2317 | 0.0714 | -0.7450 | -0.2936 |
| 40/40 | plain | -0.0545 | -0.1415 | 0.4239 | 0.4703 | -0.7369 | -0.2881 |
| 40/40 | light | -0.0257 | -0.0845 | 0.4485 | 0.5121 | -0.7257 | -0.2789 |
| 40/40 | keep | -0.0247 | -0.0832 | 0.4351 | 0.5407 | -0.7406 | -0.2752 |
| 40/40 | motion | -0.0359 | -0.1091 | 0.4516 | 0.4988 | -0.7427 | -0.2783 |
| 320/320 | plain | 0.0040 | -0.0557 | 0.5059 | 0.5787 | -0.7309 | -0.2779 |
| 320/320 | light | 0.0377 | 0.0306 | 0.5685 | 0.5990 | -0.7384 | -0.2710 |
| 320/320 | keep | 0.0340 | -0.0111 | 0.5955 | 0.5944 | -0.7341 | -0.2747 |
| 320/320 | motion | 0.0096 | -0.0223 | 0.5304 | 0.5592 | -0.7401 | -0.2794 |

Subtract 40/40 from 320/320 within each fit. Parentheses give the number of positive changes out of three. The first column of changes shows each fit separately.

| Lesson | Overall A / B / C | Mean | Base | Mechanism | Arm | Planar | Four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | +0.0919 / +0.0293 / +0.0543 | +0.0585 (3/3) | +0.0858 (3/3) | +0.0821 (3/3) | +0.1084 (3/3) | +0.0060 (2/3) | +0.0102 (3/3) |
| light | +0.0669 / +0.0694 / +0.0540 | +0.0634 (3/3) | +0.1151 (3/3) | +0.1200 (3/3) | +0.0869 (3/3) | -0.0127 (1/3) | +0.0079 (3/3) |
| keep | +0.0394 / +0.0637 / +0.0730 | +0.0587 (3/3) | +0.0721 (3/3) | +0.1604 (3/3) | +0.0538 (3/3) | +0.0065 (2/3) | +0.0005 (2/3) |
| motion | +0.0785 / +0.0178 / +0.0401 | +0.0455 (3/3) | +0.0868 (3/3) | +0.0788 (3/3) | +0.0604 (3/3) | +0.0026 (1/3) | -0.0011 (2/3) |

## One prediction scored against two common labels

After 16 random commands, the scorer compares +0.7 and −0.7 on one motor at a time. For each endpoint the same forecast is scored against 40 ms and 320 ms effects. The displacement test uses four batches of 16 histories for arm 8/4, planar 8/2 and four-rotor 14/4, starting at seeds 2406100, 2406200 and 2406300. Only the scorer knows the target channels.

Triples give direction / skill / gain (D / S / G). D weights signs by absolute observed effect with half credit for ties. S = 1 − squared error / squared effect, so zero means matching a zero-effect forecast. G = predicted RMS / actual RMS. Each fit pools scalar sums before computing ratios. Fits then carry equal weight.

**Pooled direction changes its family weights with the label.** The arm supplies 79.7% of target direction weight at 40 ms and 47.6% at 320 ms. Compare training rows on the same label. Zero-effect pairs count toward squared error and contribute no direction weight. Within-body shares measure the target portion of all sensors. Pool shares measure each body's contribution across bodies.

| Label | Body | Zero target pairs | Within D | Within energy | All D pool | Target D pool | Target energy pool |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40ms | Arm | 0/256 | 7.73% | 0.135% | 45.2% | 79.7% | 94.7% |
| 40ms | Planar | 60/128 | 0.82% | 0.007% | 36.7% | 6.9% | 2.0% |
| 40ms | Four-rotor | 60/256 | 3.25% | 0.225% | 18.1% | 13.4% | 3.3% |
| 320ms | Arm | 0/256 | 33.23% | 16.192% | 26.1% | 47.6% | 53.5% |
| 320ms | Planar | 34/128 | 5.69% | 0.850% | 25.1% | 7.8% | 4.5% |
| 320ms | Four-rotor | 0/256 | 16.69% | 10.780% | 48.8% | 44.6% | 42.1% |

Before means after physics and before goals. Plain and light share keep’s physics weights. Rows without a stage show the endpoint after goals, except for the initial parent. All sensors and Targets pool the three displacement bodies separately.

### Common 40 ms labels

| Training ms | Lesson | All sensors | Targets | Arm target | Planar target | Four-rotor target |
| --- | --- | --- | --- | --- | --- | --- |
| — | Parent | 0.952 / 0.736 / 0.922 | 0.772 / -2.66 / 2.02 | 0.817 / -0.0195 / 1.2 | 0.634 / -60.5 / 7.88 | 0.574 / -42.6 / 6.64 |
| 40/40 | keep before | 0.958 / 0.851 / 0.779 | 0.807 / 0.0127 / 0.827 | 0.859 / 0.436 / 0.509 | 0.653 / -12.2 / 3.66 | 0.577 / -4.56 / 2.24 |
| 40/40 | motion before | 0.958 / 0.854 / 0.781 | 0.807 / 0.0374 / 0.772 | 0.858 / 0.412 / 0.463 | 0.658 / -10.5 / 3.41 | 0.583 / -4.22 / 2.18 |
| 40/40 | plain | 0.748 / -1.96 / 1.51 | 0.519 / -571 / 22.2 | 0.524 / -240 / 13.6 | 0.477 / -5.38e+03 / 73.2 | 0.511 / -7.08e+03 / 74 |
| 40/40 | light | 0.872 / 0.551 / 0.553 | 0.537 / -10.1 / 3.18 | 0.539 / -2.23 / 1.57 | 0.532 / -270 / 16.1 | 0.525 / -76.4 / 8.67 |
| 40/40 | keep | 0.889 / 0.654 / 0.597 | 0.586 / -2.78 / 1.75 | 0.600 / -0.455 / 0.867 | 0.548 / -69.1 / 8.35 | 0.526 / -28.6 / 5.29 |
| 40/40 | motion | 0.882 / 0.667 / 0.608 | 0.567 / -3.86 / 2.04 | 0.577 / -0.834 / 1.08 | 0.517 / -89.4 / 9.4 | 0.536 / -37.9 / 6.12 |
| 320/320 | keep before | 0.959 / -9.16 / 3.56 | 0.874 / -494 / 22.8 | 0.909 / -279 / 17.4 | 0.742 / -3.81e+03 / 62.1 | 0.729 / -4.59e+03 / 67.8 |
| 320/320 | motion before | 0.964 / -9.9 / 3.66 | 0.887 / -607 / 25.3 | 0.914 / -372 / 20.1 | 0.769 / -4.56e+03 / 67.9 | 0.788 / -4.89e+03 / 70.2 |
| 320/320 | plain | 0.854 / -3.34 / 2.16 | 0.643 / -501 / 22 | 0.659 / -152 / 12.3 | 0.543 / -9.62e+03 / 94.7 | 0.600 / -4.89e+03 / 68.6 |
| 320/320 | light | 0.947 / -5.15 / 2.78 | 0.814 / -320 / 18.2 | 0.845 / -137 / 12.2 | 0.684 / -4.23e+03 / 64.1 | 0.699 / -3.16e+03 / 56.3 |
| 320/320 | keep | 0.957 / -7.67 / 3.27 | 0.858 / -411 / 20.8 | 0.896 / -240 / 16.1 | 0.679 / -3.13e+03 / 56.2 | 0.725 / -3.61e+03 / 60.3 |
| 320/320 | motion | 0.960 / -7 / 3.16 | 0.865 / -358 / 19.4 | 0.897 / -207 / 15 | 0.719 / -2.9e+03 / 54 | 0.751 / -3.12e+03 / 56.1 |

### Common 320 ms labels

| Training ms | Lesson | All sensors | Targets | Arm target | Planar target | Four-rotor target |
| --- | --- | --- | --- | --- | --- | --- |
| — | Parent | 0.761 / 0.141 / 0.148 | 0.643 / 0.0165 / 0.0363 | 0.776 / 0.0306 / 0.0286 | 0.527 / 0.000574 / 0.0955 | 0.522 / 0.000254 / 0.0334 |
| 40/40 | keep before | 0.746 / 0.117 / 0.125 | 0.649 / 0.00774 / 0.0148 | 0.808 / 0.0148 / 0.0121 | 0.571 / 0.00344 / 0.0443 | 0.493 / -0.00071 / 0.0113 |
| 40/40 | motion before | 0.745 / 0.117 / 0.125 | 0.657 / 0.00741 / 0.0139 | 0.808 / 0.0134 / 0.0111 | 0.567 / 0.00533 / 0.0413 | 0.511 / -2.67e-05 / 0.011 |
| 40/40 | plain | 0.575 / -0.00236 / 0.242 | 0.512 / -0.18 / 0.398 | 0.522 / -0.142 / 0.325 | 0.512 / -0.705 / 0.886 | 0.502 / -0.173 / 0.373 |
| 40/40 | light | 0.629 / 0.067 / 0.0887 | 0.519 / 0.000142 / 0.057 | 0.525 / 0.00453 / 0.0374 | 0.533 / -0.0376 / 0.195 | 0.510 / -0.00144 / 0.0437 |
| 40/40 | keep | 0.631 / 0.0773 / 0.0957 | 0.528 / 0.00188 / 0.0314 | 0.576 / 0.00589 / 0.0207 | 0.506 / -0.00403 / 0.101 | 0.481 / -0.0026 / 0.0266 |
| 40/40 | motion | 0.635 / 0.0811 / 0.0975 | 0.529 / 0.00179 / 0.0366 | 0.561 / 0.00708 / 0.0258 | 0.477 / -0.0242 / 0.114 | 0.504 / -0.00218 / 0.0308 |
| 320/320 | keep before | 0.847 / 0.417 / 0.571 | 0.755 / 0.232 / 0.409 | 0.886 / 0.438 / 0.416 | 0.643 / -0.292 / 0.752 | 0.634 / 0.0256 / 0.342 |
| 320/320 | motion before | 0.853 / 0.432 / 0.588 | 0.766 / 0.27 / 0.453 | 0.891 / 0.506 / 0.479 | 0.650 / -0.412 / 0.822 | 0.653 / 0.0436 / 0.354 |
| 320/320 | plain | 0.708 / 0.164 / 0.347 | 0.600 / -0.0381 / 0.394 | 0.653 / 0.0735 / 0.293 | 0.519 / -1.31 / 1.15 | 0.557 / -0.045 / 0.345 |
| 320/320 | light | 0.816 / 0.338 / 0.447 | 0.708 / 0.131 / 0.326 | 0.822 / 0.26 / 0.292 | 0.612 / -0.368 / 0.776 | 0.604 / 0.0195 / 0.284 |
| 320/320 | keep | 0.834 / 0.367 / 0.524 | 0.737 / 0.201 / 0.373 | 0.874 / 0.38 / 0.385 | 0.595 / -0.23 / 0.681 | 0.616 / 0.0191 / 0.304 |
| 320/320 | motion | 0.842 / 0.376 / 0.508 | 0.749 / 0.211 / 0.349 | 0.875 / 0.381 / 0.359 | 0.584 / -0.265 / 0.654 | 0.643 / 0.0456 / 0.282 |

On the same 320 ms labels, keep’s pooled target direction changed during goal practice by -0.121 for 40/40 training and -0.017 for 320/320. Both changes subtract the physics score from the score after goals.

After 320/320 training, keep’s pooled target D was 0.858 at 40 ms, yet its gain was 20.8 and skill was -410.7. At 320 ms its target skill was 0.380 on the arm, -0.230 on planar flight and 0.019 on four rotors. Correct signs can coexist with large magnitude errors. The steering comparison alone cannot establish that forecasting caused the gains.

### Paired changes after goals

Each row subtracts 40/40 from 320/320 on the indicated label. Parentheses count positive changes. A larger gain can mean greater overshoot.

| Label | Lesson | All ΔD | All ΔS | All ΔG | Target ΔD | Target ΔS | Target ΔG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40ms | plain | +0.1058 (3/3) | -1.3837 (1/3) | +0.6552 (3/3) | +0.1237 (3/3) | +69.3749 (1/3) | -0.2063 (2/3) |
| 40ms | light | +0.0745 (3/3) | -5.7040 (0/3) | +2.2304 (3/3) | +0.2778 (3/3) | -310.1332 (0/3) | +15.0116 (3/3) |
| 40ms | keep | +0.0684 (3/3) | -8.3275 (0/3) | +2.6715 (3/3) | +0.2720 (3/3) | -407.8976 (0/3) | +19.0188 (3/3) |
| 40ms | motion | +0.0786 (3/3) | -7.6716 (0/3) | +2.5566 (3/3) | +0.2980 (3/3) | -354.0793 (0/3) | +17.3847 (3/3) |
| 320ms | plain | +0.1326 (3/3) | +0.1667 (3/3) | +0.1051 (3/3) | +0.0874 (3/3) | +0.1420 (3/3) | -0.0037 (2/3) |
| 320ms | light | +0.1869 (3/3) | +0.2712 (3/3) | +0.3578 (3/3) | +0.1889 (3/3) | +0.1309 (3/3) | +0.2694 (3/3) |
| 320ms | keep | +0.2027 (3/3) | +0.2899 (3/3) | +0.4286 (3/3) | +0.2092 (3/3) | +0.1988 (3/3) | +0.3413 (3/3) |
| 320ms | motion | +0.2072 (3/3) | +0.2949 (3/3) | +0.4102 (3/3) | +0.2199 (3/3) | +0.2091 (3/3) | +0.3119 (3/3) |

### Separate five-family pulse test

The original single-motor screen uses the five steering layouts, 32 histories each and seed 2320000. It pools all sensors. The 40/40 screen has no 320 ms pulse measurement. Both labels above come from the separate three-body displacement test.

| Lesson | 40/40 on 40 ms | 320/320 on 40 ms | 320/320 on 320 ms |
| --- | --- | --- | --- |
| plain | 0.802 / -1.03 / 1.27 | 0.824 / -1.9 / 1.76 | 0.701 / 0.166 / 0.357 |
| light | 0.895 / 0.598 / 0.564 | 0.922 / -3.09 / 2.31 | 0.810 / 0.359 / 0.468 |
| keep | 0.913 / 0.72 / 0.679 | 0.932 / -4.41 / 2.66 | 0.830 / 0.393 / 0.538 |
| motion | 0.911 / 0.731 / 0.684 | 0.938 / -4.08 / 2.6 | 0.835 / 0.401 / 0.526 |

## Single-fit 2 × 2 controls

Only fit A has both crossed conditions. These tables reuse its diagonal runs. Changing one label at a time separates physics from refresh for this fit. Plain has no refresh loss and gives identical weights and returns across refresh settings at each physics horizon.

| Training ms | Lesson | Overall | Base | Mechanism | Arm | Planar | Four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | Zero command | -0.1781 | -0.1551 | 0.2317 | 0.0714 | -0.7450 | -0.2936 |
| 40/40 | plain | -0.0511 | -0.1564 | 0.4310 | 0.4824 | -0.7336 | -0.2789 |
| 40/40 | light | -0.0238 | -0.0897 | 0.4589 | 0.5248 | -0.7388 | -0.2740 |
| 40/40 | keep | -0.0302 | -0.1309 | 0.4242 | 0.5374 | -0.7225 | -0.2593 |
| 40/40 | motion | -0.0329 | -0.1279 | 0.4473 | 0.5180 | -0.7456 | -0.2565 |
| 40/320 | plain | -0.0511 | -0.1564 | 0.4310 | 0.4824 | -0.7336 | -0.2789 |
| 40/320 | light | -0.0041 | -0.0231 | 0.4450 | 0.5515 | -0.7148 | -0.2793 |
| 40/320 | keep | -0.0299 | -0.0906 | 0.4226 | 0.5303 | -0.7298 | -0.2823 |
| 40/320 | motion | -0.0175 | -0.0659 | 0.4517 | 0.5291 | -0.7269 | -0.2755 |
| 320/40 | plain | 0.0408 | 0.0389 | 0.5628 | 0.6061 | -0.7362 | -0.2676 |
| 320/40 | light | -0.0080 | -0.0414 | 0.5233 | 0.5101 | -0.7636 | -0.2683 |
| 320/40 | keep | -0.0355 | -0.1286 | 0.4321 | 0.5151 | -0.7393 | -0.2566 |
| 320/40 | motion | -0.0441 | -0.1054 | 0.4163 | 0.5051 | -0.7585 | -0.2780 |
| 320/320 | plain | 0.0408 | 0.0389 | 0.5628 | 0.6061 | -0.7362 | -0.2676 |
| 320/320 | light | 0.0432 | 0.0803 | 0.5347 | 0.6022 | -0.7293 | -0.2721 |
| 320/320 | keep | 0.0092 | -0.0439 | 0.5115 | 0.5880 | -0.7255 | -0.2842 |
| 320/320 | motion | 0.0456 | 0.0684 | 0.5775 | 0.5939 | -0.7302 | -0.2816 |

Overall return changes when one label moves from 40 to 320 ms. Column headings specify the other label, held fixed.

| Lesson | Physics at refresh 40 | Physics at refresh 320 | Refresh at physics 40 | Refresh at physics 320 |
| --- | --- | --- | --- | --- |
| plain | +0.09189 | +0.09189 | +0.00000 | +0.00000 |
| light | +0.01579 | +0.04732 | +0.01962 | +0.05116 |
| keep | -0.00525 | +0.03913 | +0.00028 | +0.04465 |
| motion | -0.01117 | +0.06310 | +0.01543 | +0.08971 |

With keep, increasing the refresh horizon changed fit A’s return by +0.00028 with 40 ms physics labels and +0.04465 with 320 ms physics labels. The other two fits cannot separate those effects.

### Fit A after goals on 40 ms labels

| Training ms | Lesson | All sensors | Targets | Arm target | Planar target | Four-rotor target |
| --- | --- | --- | --- | --- | --- | --- |
| 40/40 | plain | 0.708 / -1.02 / 1.25 | 0.533 / -287 / 17 | 0.534 / -85.9 / 9.32 | 0.568 / -6.44e+03 / 80.3 | 0.508 / -2.25e+03 / 47.4 |
| 40/40 | light | 0.872 / 0.542 / 0.563 | 0.525 / -10.8 / 3.36 | 0.525 / -2.61 / 1.75 | 0.577 / -259 / 16.2 | 0.497 / -93.7 / 9.67 |
| 40/40 | keep | 0.884 / 0.636 / 0.579 | 0.600 / -3.11 / 1.88 | 0.614 / -0.574 / 0.987 | 0.573 / -68.3 / 8.43 | 0.531 / -35.6 / 5.98 |
| 40/40 | motion | 0.871 / 0.665 / 0.606 | 0.601 / -4.2 / 2.16 | 0.618 / -0.949 / 1.21 | 0.520 / -109 / 10.4 | 0.542 / -33.1 / 5.77 |
| 40/320 | plain | 0.708 / -1.02 / 1.25 | 0.533 / -287 / 17 | 0.534 / -85.9 / 9.32 | 0.568 / -6.44e+03 / 80.3 | 0.508 / -2.25e+03 / 47.4 |
| 40/320 | light | 0.940 / -2.3 / 2.15 | 0.736 / -164 / 13.1 | 0.763 / -55.8 / 7.91 | 0.660 / -2.3e+03 / 48.2 | 0.618 / -1.96e+03 / 44.5 |
| 40/320 | keep | 0.948 / -3.15 / 2.39 | 0.784 / -130 / 11.8 | 0.809 / -56.7 / 8.11 | 0.678 / -1.9e+03 / 43.9 | 0.694 / -1.14e+03 / 34.1 |
| 40/320 | motion | 0.949 / -2.85 / 2.3 | 0.797 / -122 / 11.5 | 0.835 / -54.7 / 8.03 | 0.645 / -1.31e+03 / 36.5 | 0.646 / -1.31e+03 / 36.4 |
| 320/40 | plain | 0.819 / -4.97 / 2.53 | 0.673 / -733 / 27.3 | 0.686 / -248 / 16.1 | 0.573 / -1.25e+04 / 112 | 0.653 / -7.39e+03 / 86.1 |
| 320/40 | light | 0.878 / 0.349 / 0.444 | 0.604 / -10.7 / 3.4 | 0.621 / -2.62 / 1.85 | 0.546 / -254 / 16 | 0.535 / -93.3 / 9.77 |
| 320/40 | keep | 0.886 / 0.526 / 0.541 | 0.613 / -3.29 / 2 | 0.627 / -0.526 / 1.11 | 0.563 / -81.4 / 9.05 | 0.558 / -34.3 / 5.93 |
| 320/40 | motion | 0.899 / 0.428 / 0.525 | 0.618 / -8.33 / 3.01 | 0.639 / -1.21 / 1.38 | 0.524 / -231 / 15.3 | 0.546 / -74.9 / 8.71 |
| 320/320 | plain | 0.819 / -4.97 / 2.53 | 0.673 / -733 / 27.3 | 0.686 / -248 / 16.1 | 0.573 / -1.25e+04 / 112 | 0.653 / -7.39e+03 / 86.1 |
| 320/320 | light | 0.946 / -5.25 / 2.79 | 0.800 / -316 / 18.2 | 0.821 / -136 / 12.2 | 0.741 / -3.88e+03 / 62.6 | 0.702 / -3.27e+03 / 57.5 |
| 320/320 | keep | 0.952 / -8.03 / 3.29 | 0.844 / -461 / 22 | 0.881 / -272 / 17.1 | 0.663 / -3.06e+03 / 55.7 | 0.719 / -4.27e+03 / 65.7 |
| 320/320 | motion | 0.957 / -7.38 / 3.23 | 0.862 / -330 / 18.7 | 0.893 / -195 / 14.6 | 0.711 / -2.44e+03 / 49.8 | 0.750 / -2.91e+03 / 54.3 |

### Fit A after goals on 320 ms labels

| Training ms | Lesson | All sensors | Targets | Arm target | Planar target | Four-rotor target |
| --- | --- | --- | --- | --- | --- | --- |
| 40/40 | plain | 0.566 / 0.0238 / 0.2 | 0.512 / -0.0748 / 0.304 | 0.516 / -0.0371 / 0.223 | 0.559 / -0.762 / 0.973 | 0.498 / -0.0499 / 0.239 |
| 40/40 | light | 0.626 / 0.0698 / 0.0903 | 0.500 / 0.000128 / 0.0603 | 0.493 / 0.00601 / 0.0418 | 0.564 / -0.0361 / 0.196 | 0.495 / -0.0035 / 0.0487 |
| 40/40 | keep | 0.627 / 0.0743 / 0.0929 | 0.535 / 0.00316 / 0.0338 | 0.589 / 0.00718 / 0.0236 | 0.548 / 0.0244 / 0.102 | 0.475 / -0.00421 / 0.0301 |
| 40/40 | motion | 0.621 / 0.0775 / 0.0972 | 0.538 / 0.00296 / 0.0388 | 0.578 / 0.00979 / 0.0288 | 0.488 / -0.0268 / 0.126 | 0.504 / -0.00257 / 0.0291 |
| 40/320 | plain | 0.566 / 0.0238 / 0.2 | 0.512 / -0.0748 / 0.304 | 0.516 / -0.0371 / 0.223 | 0.559 / -0.762 / 0.973 | 0.498 / -0.0499 / 0.239 |
| 40/320 | light | 0.768 / 0.27 / 0.344 | 0.627 / 0.0494 / 0.235 | 0.734 / 0.12 / 0.189 | 0.597 / -0.124 / 0.583 | 0.518 / -0.0214 / 0.224 |
| 40/320 | keep | 0.808 / 0.298 / 0.383 | 0.686 / 0.0943 / 0.212 | 0.787 / 0.182 / 0.194 | 0.595 / -0.1 / 0.532 | 0.593 / 0.0036 / 0.172 |
| 40/320 | motion | 0.806 / 0.305 / 0.369 | 0.700 / 0.123 / 0.206 | 0.829 / 0.21 / 0.192 | 0.592 / -0.0263 / 0.442 | 0.583 / 0.0279 / 0.183 |
| 320/40 | plain | 0.714 / 0.184 / 0.406 | 0.623 / -0.0508 / 0.489 | 0.673 / 0.0796 / 0.383 | 0.560 / -1.4 / 1.35 | 0.582 / -0.0732 / 0.434 |
| 320/40 | light | 0.680 / 0.0586 / 0.0712 | 0.540 / 0.00557 / 0.0611 | 0.599 / 0.0153 / 0.0442 | 0.506 / -0.048 / 0.193 | 0.483 / -0.00112 / 0.0492 |
| 320/40 | keep | 0.683 / 0.0748 / 0.0869 | 0.554 / 0.007 / 0.0359 | 0.613 / 0.0159 / 0.0265 | 0.543 / -0.00574 / 0.11 | 0.492 / -0.00301 / 0.0299 |
| 320/40 | motion | 0.697 / 0.0737 / 0.0843 | 0.544 / 0.00348 / 0.0541 | 0.612 / 0.0152 / 0.0331 | 0.520 / -0.0263 / 0.185 | 0.474 / -0.00823 / 0.0439 |
| 320/320 | plain | 0.714 / 0.184 / 0.406 | 0.623 / -0.0508 / 0.489 | 0.673 / 0.0796 / 0.383 | 0.560 / -1.4 / 1.35 | 0.582 / -0.0732 / 0.434 |
| 320/320 | light | 0.820 / 0.327 / 0.447 | 0.695 / 0.123 / 0.326 | 0.805 / 0.235 / 0.291 | 0.611 / -0.324 / 0.758 | 0.592 / 0.028 / 0.29 |
| 320/320 | keep | 0.830 / 0.347 / 0.528 | 0.723 / 0.182 / 0.394 | 0.857 / 0.367 / 0.409 | 0.607 / -0.0917 / 0.675 | 0.602 / -0.0249 / 0.331 |
| 320/320 | motion | 0.842 / 0.368 / 0.518 | 0.745 / 0.206 / 0.336 | 0.870 / 0.362 / 0.349 | 0.595 / -0.119 / 0.603 | 0.637 / 0.0428 / 0.273 |

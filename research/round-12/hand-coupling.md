# How much hand motion depends on motor interactions?

All three frozen readers share 32 public starts on each simulated arm, 16 random commands per history and identical noise. Sensor and motor permutations and signs are unknown to the reader. From each moving state we hold zero, each port alone at ±0.7, and every simultaneous sign combination at that amplitude. Only the scorer decodes target minus fingertip. Every 40 ms positive-minus-negative singleton contrast exactly matches the archive for both forecasts and physics.

## Physical effects relative to coasting

F is the hand offset under a simultaneous command minus the offset under zero command. R subtracts the sum of the corresponding single-port effects from F. Z removes the mean and individual sign terms from F separately per start and coordinate, isolating interactions of order two and higher. Percentages divide the root mean square (RMS) of R or Z by the RMS of F.

| Joints | ms | R RMS % | Z RMS % |
| --- | ---: | ---: | ---: |
| 3 | 40 | 1.51 | 1.51 |
| 3 | 80 | 4.42 | 4.41 |
| 3 | 160 | 12.64 | 12.48 |
| 3 | 320 | 33.36 | 30.71 |
| 5 | 40 | 2.14 | 2.14 |
| 5 | 80 | 6.25 | 6.24 |
| 5 | 160 | 17.92 | 17.50 |
| 5 | 320 | 47.89 | 40.90 |

## One private forecast at 40 ms

At a fixed history the reader pools the old state before inserting one command in each motor column. Averaging the columns makes the forecast additive in exact arithmetic. Max |R| gives the largest absolute forecast residual in arm lengths. Tiny interactions can reflect float32 rounding.

Direction weights sign agreement by absolute physical F and gives ties half credit. Skill against zero is one minus total squared error divided by total squared physical effect. Full and Sum compare predicted F and the sum of predicted singleton effects with physical F. R and Z each compare like terms in forecasts and physics. Z gain divides predicted Z RMS by physical Z RMS.

| Checkpoint | Joints | ms | Direction % | Full skill | Sum skill | R skill | Z skill [95%] | Z gain | Max abs R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| long_run | 3 | 40 | 71.91 | +0.0264 | +0.0264 | +0.00000 | +0.00000 [-0.00000, +0.00000] | 4.63023e-06 | 2.235e-08 |
| long_run | 5 | 40 | 66.03 | +0.0371 | +0.0371 | +0.00000 | +0.00000 [-0.00000, +0.00000] | 3.49244e-06 | 3.725e-08 |
| course-broad-a-rattle | 3 | 40 | 72.12 | -0.1371 | -0.1371 | +0.00000 | +0.00000 [-0.00000, +0.00000] | 7.34952e-06 | 2.608e-08 |
| course-broad-a-rattle | 5 | 40 | 67.87 | -0.0726 | -0.0726 | -0.00000 | -0.00000 [-0.00000, +0.00000] | 5.97062e-06 | 1.043e-07 |
| course-flight-a-rattle | 3 | 40 | 64.86 | -0.0219 | -0.0219 | +0.00000 | +0.00000 [-0.00000, +0.00000] | 7.03267e-06 | 2.98e-08 |
| course-flight-a-rattle | 5 | 40 | 61.70 | -0.0930 | -0.0930 | -0.00000 | -0.00000 [-0.00000, +0.00000] | 6.02014e-06 | 4.47e-08 |

## Held commands with synthetic feedback at 80–320 ms

Every 40 ms a private copy receives its predicted sensor increments and reward, with a new noise draw every 80 ms. No future measurements enter the recursion. Z cosine measures alignment between forecast and physical interactions. A dash means the prediction has zero norm.

| Checkpoint | Joints | ms | Direction % | Full skill | Sum skill | R skill | Z skill [95%] | Z gain | Z cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| long_run | 3 | 80 | 73.30 | +0.0463 | +0.0299 | -9.30332 | -3.70495 [-6.11645, -1.87017] | 1.90978 | -0.0151 |
| long_run | 3 | 160 | 72.83 | -0.1695 | -0.2503 | -7.50635 | -2.54635 [-3.55287, -1.65168] | 1.61574 | +0.0199 |
| long_run | 3 | 320 | 68.57 | -0.5818 | -0.8791 | -5.52154 | -1.66434 [-2.26502, -1.10963] | 1.32028 | +0.0298 |
| long_run | 5 | 80 | 67.61 | +0.0529 | +0.0366 | -2.60674 | -1.07485 [-1.57494, -0.68847] | 1.02973 | -0.0070 |
| long_run | 5 | 160 | 68.46 | -0.1324 | -0.3723 | -6.27215 | -1.00813 [-1.37182, -0.70224] | 0.991225 | -0.0129 |
| long_run | 5 | 320 | 64.01 | -0.7955 | -3.2709 | -7.98648 | -0.81419 [-1.07344, -0.58344] | 0.897402 | -0.0049 |
| course-broad-a-rattle | 3 | 80 | 75.03 | -0.1868 | -0.2067 | -11.28376 | -6.08153 [-8.40546, -4.00241] | 2.40439 | -0.0625 |
| course-broad-a-rattle | 3 | 160 | 74.69 | -0.2169 | -0.4161 | -10.57819 | -2.97495 [-4.21723, -1.88574] | 1.70662 | -0.0183 |
| course-broad-a-rattle | 3 | 320 | 67.78 | -0.1979 | -0.4491 | -2.82413 | -0.65633 [-1.03297, -0.33040] | 0.924862 | +0.1076 |
| course-broad-a-rattle | 5 | 80 | 70.35 | -0.0548 | -0.0650 | -3.21745 | -1.28516 [-1.77084, -0.86784] | 1.09637 | -0.0379 |
| course-broad-a-rattle | 5 | 160 | 71.73 | -0.1177 | -0.1639 | -2.49315 | -1.18202 [-1.56163, -0.83056] | 1.00113 | -0.0898 |
| course-broad-a-rattle | 5 | 320 | 63.31 | -0.1598 | -0.2472 | -1.03851 | -0.46212 [-0.61373, -0.31267] | 0.601543 | -0.0833 |
| course-flight-a-rattle | 3 | 80 | 68.86 | +0.0132 | -0.0085 | -5.63445 | -3.45168 [-5.68059, -1.74338] | 1.79406 | -0.0649 |
| course-flight-a-rattle | 3 | 160 | 66.49 | -0.1416 | -0.1707 | -5.50266 | -1.88901 [-3.73847, -0.61173] | 1.33583 | -0.0391 |
| course-flight-a-rattle | 3 | 320 | 64.01 | -0.3787 | -0.4949 | -2.80130 | -0.63210 [-1.10894, -0.24681] | 0.766941 | -0.0286 |
| course-flight-a-rattle | 5 | 80 | 63.83 | -0.0108 | -0.0267 | -1.16509 | -0.42492 [-0.59094, -0.27098] | 0.630755 | -0.0215 |
| course-flight-a-rattle | 5 | 160 | 61.45 | -0.0348 | -0.1600 | -1.88496 | -0.43056 [-0.77602, -0.14285] | 0.630495 | -0.0262 |
| course-flight-a-rattle | 5 | 320 | 56.25 | -0.1816 | -0.5397 | -0.81555 | -0.17269 [-0.32539, -0.04487] | 0.411334 | -0.0042 |

Pointwise 95% percentile intervals use 4,096 paired resamples of whole targets (seed 6019699). All commands, arms, horizons and readers stay together. The intervals exclude training variation and have no multiplicity correction. This probe of one lineage, amplitude and history type leaves native closed-loop control, other readouts and transfer to new arms open.

Hand response SHA-256 `a572cc77fce23fc96bb6e253f2af4922972cecca69705eb3f8596672d1241703`. Measurement SHA-256 `8e0e0bbd0997f17bde6a406a8e8a3234e88c5ed0763e76a570d7e4fe8ca64f6e`.

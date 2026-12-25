# Can arithmetic make identical motors behave differently?

[Protocol and reproducer](numerics-design.md) · [Random input study](motor-noise.md) · [Overview](README.md)

The same weights receive the same input schedule in both runs. Only the arrangement of rows in one FP32 matrix multiplication changes. Every visit lasts 20 seconds. Paired intervals resample twelve training blocks. They describe sensitivity to this calculation on these machines and starts.

## Four motors with identical inputs

Shared broadcasts one random value to all four quad motors. Zero removes that value. A split is any visit with unequal simultaneous commands at least once. Ranges give maximum minus minimum across motors. The mean pools all readings, the peak is the largest split over the entire experiment. State peak is the largest difference across motors for the same sensor and recurrent coordinate in the alternate calculation. Each pair shows usual arithmetic first and the motor-batched calculation second.

| Model | Input | Visits | Splits | Mean range | Peak range | State peak by motor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | Shared | 192 | 192 → 0 | 0.7271046 → 0 | 1.999726 → 0 | 0 |
| Direct | Zero | 192 | 192 → 0 | 0.7348188 → 0 | 1.999835 → 0 | 0 |
| Physics first | Shared | 192 | 192 → 0 | 0.5663051 → 0 | 1.999387 → 0 | 0 |
| Physics first | Zero | 192 | 192 → 0 | 0.5838692 → 0 | 1.999509 → 0 | 0 |
| Mixed | Shared | 192 | 192 → 0 | 0.6612257 → 0 | 1.999377 → 0 | 0 |
| Mixed | Zero | 192 | 192 → 0 | 0.6586953 → 0 | 1.999793 → 0 | 0 |

## Does the numerical change affect actual control?

Change subtracts usual arithmetic from the calculation grouped by motor. Mean absolute change takes the absolute difference in reward inside each paired visit before averaging. A changed batch has at least one unequal command or reward in a group of eight visits on the same body, delay and training block. Failures count events across all visits.

The seven main bodies, four additional bodies and individual body rows use ordinary random inputs. The last two rows repeat the symmetry controls on the quad. Those two rows do not enter either aggregate.

### Direct

| Group | Usual arithmetic | By motor | Change [95% interval] | Mean absolute change | Failures before → after | Changed batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main seven | 0.133365 | 0.132601 | -0.000764 [-0.004256, 0.002281] | 0.0215444 | 5453 → 5446 | 96 / 168 |
| Additional four | -0.085587 | -0.088169 | -0.002582 [-0.006408, 0.000731] | 0.0163978 | 0 → 0 | 48 / 96 |
| Polar | 0.555732 | 0.555732 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Arm | 0.297287 | 0.297144 | -0.000143 [-0.014315, 0.016991] | 0.0671982 | 0 → 0 | 24 / 24 |
| Raw drone | -0.845747 | -0.846344 | -0.000597 [-0.003101, 0.002206] | 0.0155832 | 2302 → 2273 | 24 / 24 |
| Cartpole | 0.254566 | 0.254566 | 0.000000 [0.000000, 0.000000] | 0 | 1352 → 1352 | 0 / 24 |
| Tracker | 0.774192 | 0.774192 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Quad | -0.472542 | -0.475871 | -0.003329 [-0.007132, 0.000328] | 0.0330632 | 1799 → 1821 | 24 / 24 |
| Rover | 0.370067 | 0.368785 | -0.001282 [-0.018217, 0.012226] | 0.0349661 | 0 → 0 | 24 / 24 |
| Tray | 0.049610 | 0.043542 | -0.006068 [-0.021218, 0.007709] | 0.0503249 | 0 → 0 | 24 / 24 |
| Crane | -0.664746 | -0.664746 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Tanks | 0.753533 | 0.749274 | -0.004258 [-0.007009, -0.001483] | 0.0152662 | 0 → 0 | 24 / 24 |
| Wheel | -0.480745 | -0.480745 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Quad · shared | -0.402069 | -0.361877 | 0.040193 [0.020494, 0.059444] | 0.0910314 | 1565 → 1467 | 24 / 24 |
| Quad · zero | -0.401192 | -0.370284 | 0.030909 [0.011855, 0.051320] | 0.0916455 | 1567 → 1482 | 24 / 24 |

### Physics first

| Group | Usual arithmetic | By motor | Change [95% interval] | Mean absolute change | Failures before → after | Changed batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main seven | 0.252746 | 0.250968 | -0.001777 [-0.004895, 0.001233] | 0.0184498 | 4776 → 4761 | 96 / 168 |
| Additional four | 0.042574 | 0.044121 | 0.001547 [-0.001594, 0.005011] | 0.00984862 | 0 → 0 | 48 / 96 |
| Polar | 0.723638 | 0.723638 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Arm | 0.396656 | 0.385983 | -0.010673 [-0.026414, 0.003205] | 0.0329726 | 0 → 0 | 24 / 24 |
| Raw drone | -0.824017 | -0.824793 | -0.000776 [-0.006670, 0.004761] | 0.0266395 | 2108 → 2110 | 24 / 24 |
| Cartpole | 0.476713 | 0.476713 | 0.000000 [0.000000, 0.000000] | 0 | 919 → 919 | 0 / 24 |
| Tracker | 0.848353 | 0.848353 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Quad | -0.466763 | -0.465927 | 0.000836 [-0.005463, 0.006820] | 0.039388 | 1749 → 1732 | 24 / 24 |
| Rover | 0.614639 | 0.612811 | -0.001829 [-0.016246, 0.009831] | 0.0301488 | 0 → 0 | 24 / 24 |
| Tray | 0.493482 | 0.497571 | 0.004089 [-0.006502, 0.015769] | 0.0333651 | 0 → 0 | 24 / 24 |
| Crane | -0.621598 | -0.621598 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Tanks | 0.802544 | 0.804643 | 0.002100 [-0.001686, 0.008771] | 0.0060294 | 0 → 0 | 24 / 24 |
| Wheel | -0.504133 | -0.504133 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Quad · shared | -0.369257 | -0.337708 | 0.031549 [0.011805, 0.050378] | 0.0876092 | 1441 → 1355 | 24 / 24 |
| Quad · zero | -0.376103 | -0.341442 | 0.034661 [0.016074, 0.055658] | 0.0884301 | 1455 → 1363 | 24 / 24 |

### Mixed

| Group | Usual arithmetic | By motor | Change [95% interval] | Mean absolute change | Failures before → after | Changed batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main seven | 0.261567 | 0.261734 | 0.000167 [-0.003197, 0.003348] | 0.0194768 | 4817 → 4793 | 96 / 168 |
| Additional four | 0.036732 | 0.038985 | 0.002253 [0.000225, 0.004587] | 0.00979166 | 0 → 0 | 48 / 96 |
| Polar | 0.751358 | 0.751358 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Arm | 0.392087 | 0.393447 | 0.001360 [-0.015071, 0.018126] | 0.0375835 | 0 → 0 | 24 / 24 |
| Raw drone | -0.823103 | -0.825608 | -0.002504 [-0.008338, 0.003223] | 0.0249953 | 2156 → 2145 | 24 / 24 |
| Cartpole | 0.479341 | 0.479341 | 0.000000 [0.000000, 0.000000] | 0 | 911 → 911 | 0 / 24 |
| Tracker | 0.859614 | 0.859614 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Quad | -0.466895 | -0.461277 | 0.005618 [-0.000573, 0.011661] | 0.0388847 | 1750 → 1737 | 24 / 24 |
| Rover | 0.638566 | 0.635263 | -0.003303 [-0.011746, 0.005001] | 0.034874 | 0 → 0 | 24 / 24 |
| Tray | 0.508310 | 0.517513 | 0.009203 [0.002096, 0.017710] | 0.0369861 | 0 → 0 | 24 / 24 |
| Crane | -0.669812 | -0.669812 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Tanks | 0.813394 | 0.813201 | -0.000193 [-0.001599, 0.001203] | 0.00218058 | 0 → 0 | 24 / 24 |
| Wheel | -0.504963 | -0.504963 | 0.000000 [0.000000, 0.000000] | 0 | 0 → 0 | 0 / 24 |
| Quad · shared | -0.375542 | -0.347258 | 0.028283 [0.004319, 0.052561] | 0.0868151 | 1460 → 1386 | 24 / 24 |
| Quad · zero | -0.383863 | -0.344497 | 0.039366 [0.019081, 0.061125] | 0.098936 | 1477 → 1382 | 24 / 24 |

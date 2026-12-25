# Transferring a longer training history to a second simulator

[Protocol](duration-transfer-design.md) · [Project bodies](duration.md) · [Overview](README.md)

We kept the same controller weights across both suites. Each task had 96 paired starts at each delay. Scores average the native reward over eight seconds and weight each domain equally within its suite. Intervals resample twelve training blocks. The interaction subtracts the Mixed advantage over Visible after short training from the same advantage after long training. All differences are descriptive.

## Fourteen original tasks

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.084280 | 0.112614 | 0.085180 | 0.083381 | 0.086586 | 0.081975 | 0.456683 |
| Long | 0.085827 | 0.108455 | 0.084454 | 0.087201 | 0.086972 | 0.084683 | 0.511903 |
| Short visible | 0.090423 | 0.116699 | 0.088728 | 0.092119 | 0.088486 | 0.092361 | 0.454731 |
| Short mixed | 0.088289 | 0.114867 | 0.087800 | 0.088777 | 0.087630 | 0.088947 | 0.479605 |
| Long visible | 0.096016 | 0.119343 | 0.090698 | 0.101334 | 0.090923 | 0.101109 | 0.502355 |
| Long mixed | 0.084139 | 0.109078 | 0.087121 | 0.081157 | 0.086296 | 0.081981 | 0.529991 |

| Comparison | Mean difference [95% interval] | Improved blocks |
| --- | ---: | ---: |
| Long mixed − Short mixed | -0.004150 [-0.015442, 0.007099] | 5 / 12 |
| Long mixed − Long visible | -0.011877 [-0.022963, -0.001694] | 2 / 12 |
| Long mixed − Long | -0.001689 [-0.008746, 0.005761] | 5 / 12 |
| Short mixed − Short visible | -0.002135 [-0.010521, 0.005183] | 8 / 12 |
| Long − Short | 0.001547 [-0.007748, 0.011129] | 6 / 12 |
| Long visible − Short visible | 0.005593 [-0.006953, 0.016174] | 9 / 12 |
| Interaction | -0.009742 [-0.023557, 0.006586] | 2 / 12 |

| Method | Acrobot | Ball in cup | Cartpole | Finger | Pendulum | Point mass | Reacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.002707 | 0.054401 | 0.184428 | 0.161962 | 0.023711 | 0.056041 | 0.106712 |
| Long | 0.001607 | 0.090143 | 0.210145 | 0.106293 | 0.031250 | 0.088396 | 0.072956 |
| Short visible | 0.002439 | 0.078880 | 0.196189 | 0.143576 | 0.023854 | 0.065361 | 0.122663 |
| Short mixed | 0.002031 | 0.086263 | 0.191149 | 0.161749 | 0.028867 | 0.056821 | 0.091139 |
| Long visible | 0.001873 | 0.082188 | 0.229783 | 0.102526 | 0.031341 | 0.121979 | 0.102422 |
| Long mixed | 0.001971 | 0.083841 | 0.209542 | 0.104605 | 0.031445 | 0.059246 | 0.098320 |

## Six tasks with larger bodies

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.055721 | 0.065635 | 0.054425 | 0.057017 | 0.056040 | 0.055402 | 0.560084 |
| Long | 0.057149 | 0.066577 | 0.055064 | 0.059234 | 0.055814 | 0.058484 | 0.630848 |
| Short visible | 0.055482 | 0.065315 | 0.054108 | 0.056857 | 0.055730 | 0.055235 | 0.579329 |
| Short mixed | 0.056823 | 0.067073 | 0.056720 | 0.056927 | 0.055883 | 0.057764 | 0.585675 |
| Long visible | 0.057279 | 0.066616 | 0.054671 | 0.059887 | 0.056637 | 0.057922 | 0.630794 |
| Long mixed | 0.056886 | 0.067245 | 0.054334 | 0.059438 | 0.056023 | 0.057749 | 0.632382 |

| Comparison | Mean difference [95% interval] | Improved blocks |
| --- | ---: | ---: |
| Long mixed − Short mixed | 0.000063 [-0.004056, 0.004056] | 6 / 12 |
| Long mixed − Long visible | -0.000393 [-0.002179, 0.001734] | 4 / 12 |
| Long mixed − Long | -0.000263 [-0.002074, 0.001668] | 5 / 12 |
| Short mixed − Short visible | 0.001341 [0.000003, 0.002717] | 9 / 12 |
| Long − Short | 0.001428 [-0.002703, 0.005517] | 7 / 12 |
| Long visible − Short visible | 0.001797 [-0.002374, 0.006079] | 6 / 12 |
| Interaction | -0.001734 [-0.003587, 0.000401] | 3 / 12 |

| Method | Cheetah | Fish | Hopper | Manipulator |
| --- | ---: | ---: | ---: | ---: |
| Short | 0.051806 | 0.167907 | 0.003020 | 0.000151 |
| Long | 0.057555 | 0.167663 | 0.003205 | 0.000172 |
| Short visible | 0.051843 | 0.166948 | 0.003012 | 0.000126 |
| Short mixed | 0.051994 | 0.172219 | 0.002928 | 0.000152 |
| Long visible | 0.058364 | 0.167431 | 0.003147 | 0.000174 |
| Long mixed | 0.051446 | 0.172599 | 0.003328 | 0.000171 |

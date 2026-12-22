# What was trained and what it cost

[Round 10](README.md) · [Methods](protocol.md) · [Decisions](decisions.md) · [CPU timing](timing.md)

The common network learns motion and reward together. In this experiment we freeze it and train how its predictions are used for decisions. During a visit it updates its motion history and fits a temporary reward correction. The trained weights stay fixed. Restarting a visit clears this temporary experience.

## Two stages in this study

1. Refit the 4,073-parameter Original on each seed with the existing joint objective. Also train the 4,649-parameter Fit cross on the same examples and minibatch order. Fit cross lets sensor features interact in the temporary reward fit. The earlier reference describes [what changes](../round-9/README.md).
2. Collect new data with Original frozen. Train 16 scoring variants per fit, including both replanning horizons. Two more variants search a grid on separate tuning data. Original, prior, recent error and Fit cross need no post-training here. Each additional scorer is a competing method. The system never runs all 16 together or uses a body-specific switch.

The first study used 24 base networks, 192 learned scoring fits and 24 constant searches. The [replication](replication.md) trained 12 more base networks and 60 learned scoring fits. The [report quality study](reliability.md) trained 12 additional controls with noisy reports and no extra record. These counts exclude exploratory pilots. The command menus use only 19 or 21 options, even on higher dimensional bodies.

## Cost of fitting a single model

Device NVIDIA GeForce RTX 4080 SUPER, PyTorch 2.13.0+cu130, CUDA 13.0. The recorded times are wall seconds under concurrent load. Timing excludes pretraining data generation, setup, post-training example generation and full evaluation. Midpoints are medians over the 12 seeds. Minibatch size was 256.

| Base | Parameters | Updates | Median train seconds | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| Original | 4073 | 8192 | 8.10 | 167.3 |
| Fit cross | 4649 | 8192 | 8.34 | 174.0 |

Active numbers count the new fitted scalars, including a single tuned constant where applicable. Stored numbers also count frozen normalization statistics. The last column is median post-training or grid-search time in seconds. Some methods allocate weights on features that remain zero by design.

| Controller | Code | Active | Stored | Updates | Seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | original | 0 | 0 | 0 | — |
| Prior only | prior | 0 | 0 | 0 | — |
| Fit cross | fit-cross | 0 | 0 | 0 | — |
| Fixed blend | fixed | 1 | 1 | 0 | 0.28 |
| Recent error | recent | 0 | 0 | 0 | — |
| Extended fixed blend | extended | 1 | 1 | 0 | 1.59 |
| Switch by value | switch-value | 1205 | 1298 | 2048 | 2.30 |
| Switch by wins | switch-win | 1205 | 1298 | 2048 | 2.35 |
| Switch without history | switch-nohistory | 1205 | 1298 | 2048 | 2.47 |
| Sequence by value | sequence-value | 493 | 507 | 2048 | 5.79 |
| Unordered sequence by value | sequence-pool | 493 | 507 | 2048 | 3.75 |
| Sequence by error | sequence-error | 493 | 507 | 2048 | 5.00 |
| Sequence by margin | sequence-margin | 493 | 507 | 2048 | 5.24 |
| Unordered sequence by margin | sequence-margin-pool | 493 | 507 | 2048 | 3.65 |
| Shared reward differences | relative-shared | 801 | 855 | 2048 | 4.11 |
| Per-command reward differences | relative-action | 801 | 855 | 2048 | 4.01 |
| Relative ranking | relative-regret | 801 | 855 | 2048 | 4.07 |
| Shared ranking | relative-regret-shared | 801 | 855 | 2048 | 3.64 |
| Ranking with a residual | relative-residual | 817 | 871 | 2048 | 4.89 |
| Ranking with a directional correction | relative-direction | 817 | 871 | 2048 | 4.16 |
| Switch with 160 ms replanning | switch-replan2 | 1205 | 1298 | 2048 | 2.37 |
| Switch with 800 ms replanning | switch-replan10 | 1205 | 1298 | 2048 | 2.04 |

## Training examples and tuning

Each base generated 65,536 menus for training and 16,384 separate menus for tuning. Eight checkpoints share each 32-step visit. The learning schedule makes eight passes over the training set. The stored fingerprints cover training arrays, weights, complete epoch permutations and both replanning targets.

| Fit | Post seconds | Tuning data seconds | Replan seconds | Fixed | Extended |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1000 | 6.45 | 2.13 | 40.76 | 1.00 | 1.49 |
| 1001 | 6.26 | 2.11 | 41.11 | 1.00 | 1.24 |
| 1002 | 6.17 | 2.11 | 40.92 | 1.00 | 1.01 |
| 1003 | 6.28 | 4.34 | 43.97 | 1.00 | 1.89 |
| 1004 | 6.81 | 2.09 | 41.77 | 1.00 | 1.27 |
| 1005 | 6.17 | 2.12 | 44.98 | 1.00 | 1.27 |
| 1006 | 6.26 | 2.10 | 45.65 | 0.99 | 0.99 |
| 1007 | 6.21 | 2.10 | 42.98 | 0.99 | 1.18 |
| 1008 | 6.96 | 2.09 | 42.85 | 1.00 | 1.20 |
| 1009 | 6.70 | 2.13 | 46.42 | 0.98 | 1.26 |
| 1010 | 6.53 | 2.10 | 44.02 | 1.00 | 1.16 |
| 1011 | 6.49 | 2.27 | 45.81 | 1.00 | 1.29 |

The fixed blend searches from 0 to 1 in steps of 0.01. The extended control searches from −1 to 2. A weight of 0 always uses the prior and 1 always takes the ordinary correction. Higher weights amplify the correction. Neither search sees benchmark outcomes.

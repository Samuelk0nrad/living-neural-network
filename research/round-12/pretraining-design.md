# Follow-up experiment · What does physics pretraining buy?

Recorded 22 December 2026 after the J and T pilots, before running the additional physics fits or looking at any scores on the 410000 series. The [first family of comparisons](confirmation.md) stays closed. This follow-up tests the **training procedure** and cannot promote an installed model.

Use the same twelve initializations and generated experience streams as the first base stage, 1240–1251. Keep the 101,640 parameters, optimizer, trajectory length, batch size, sampling schedule and learning rate fixed. The first 2,048 optional updates use uniformly random commands to predict motion, change in feedback and expected absolute feedback error. Every weight remains available for post-training. Start a fresh optimizer and reset the post-training experience stream. Different learned actions will cause different trajectories even with matched physical draws.

| Condition | Prediction updates | Goal updates | Total |
| --- | ---: | ---: | ---: |
| Direct | 0 | 6,144 | 6,144 |
| Pretrained at equal update count | 2,048 | 4,096 | 6,144 |
| Pretrained at equal goal practice | 2,048 | 6,144 | 8,192 |

Save both measurements from the same pretrained run. All goal schedules use a 6,144-update cosine decay, including the early snapshot. Equal update counts do not give equal wall time or floating point operations. The physics objective invokes the cell once more per transition. The middle condition sees the same number of generated lives as Direct. The last condition adds 524,288 lives per fit.

Evaluate 20-second visits at 0 and 40 ms motor delay, seeds 410000 + 8 × block through 410007 + 8 × block. Match simulator starts exactly and report the seven principal and four supplementary bodies separately. Use the same paired 12-block bootstrap, sign tests and criteria as the first study. The two comparisons are each pretrained condition minus Direct, jointly Holm-adjusted. Report every block, both timings and failure counts even if prediction practice reduces performance. The same seeds and base files keep initialization controlled. Only the simulator starts are independent of the first study.

Also compare the ability to predict the effect of commands **before and after** optimizing for goals. This is diagnostic. Even a control benefit from pretraining would not establish preservation of the ability to predict, useful self-assessment or planning.

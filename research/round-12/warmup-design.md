# Can a short motor warm-up preserve what physics training taught?

Recorded on 24 December before training the new schedules. We knew the [eight comparisons of continued prediction](capacity-design.md), [goals and online practice](online-design.md), observed outcome of the [Long Mixed file](duration-fixed.md) and first pass on the [Long Changing file](frequency-fixed-design.md). An independent reviewer measured the first eight archived controls on the original cable histories, including step 512. We chose the duration in light of this evidence. We use fresh control starts and new cable histories. No new method can become a deployment default from this experiment.

## Why this test

The problem can arise in several places. Control training can damage a representation, the motor readout can fail to exploit a useful representation, and a good short prediction can point away from a longer-term goal. Losing accuracy on a prediction test does not identify which information the controller uses.

[CoLA-World](https://proceedings.mlr.press/v306/wang26kz.html) aligns a latent action model with a pretrained video model, then trains them together. During warm-up, gradients pass through the frozen pretrained weights to update latent action and conditioning parameters ([method and ablations](https://arxiv.org/html/2510.26433v1)). Here the commands are already observed. The network has no latent action encoder and the simulation supplies a control objective. We borrow the order of optimization. [Kumar and colleagues](https://arxiv.org/abs/2202.10054) found benefits from fitting a readout before fine-tuning a feature extractor under some distribution shifts. Our recurrent closed loop changes the inputs it will see next, so their classification results cannot settle this comparison.

On the first eight original 128-wide fits, random-command displacement error on the [existing cable test](capacity-design.md) averaged 0.0334 after physics. After 512 goal updates it was 0.2322 under sequential training and 0.0744 with immediate joint training. After online practice it was 0.0681 and 0.0615 respectively. That recovery is why we measure **after unfreezing** and again **after online practice**. An early preservation benefit alone would be a consequence of the freeze.

## Change only the training schedule

All twelve blocks start at their original 2,048-update physics checkpoint. Use the same recurrent weights across sensors, motors and time. The 101,640 parameters still form the same two affine maps. A single row and bias, 129 parameters in total, directly generate motor scores. Attention also affects the recurrent dynamics and stays with the protected part of the network.

| Name | First 512 goal updates | Remaining goal updates | Forced-command practice after update 512 |
| --- | --- | --- | --- |
| Sequential | Steering | Steering | None |
| Immediate joint | Steering and local forecasts | Same | None |
| Motor warm-up | Motor row only | Joint | None |
| Gradual release | Motor row at full rate, rest on a ramp | Ramp ends at update 1,024, then joint at full rate | None |
| Warm-up + rehearsal | Motor row only | Joint | Yes |
| Joint + rehearsal | Immediate joint | Joint | Yes |

- All methods receive 6,144 goal optimizer steps, 256 lives of 48 steps per batch, the same layouts, 80 ms command interval, random streams, cosine schedule and original clipping limit. All then receive the **same 3,072 steps of online practice** with a fresh optimizer, both action opportunities and the usual prediction targets. The architecture and inference clock stay unchanged.
- The archived Sequential and first eight Immediate joint runs supply actual controls. Verify their earlier files against the final histories and full-file hashes before reuse. Recreate Immediate joint on the other four seeds. All new runs start with a fresh optimizer at the goal boundary. A saved array of weights alone cannot resume a running optimizer.
- For Motor warm-up, only the output row for motor scores can change in the first 512 steps. Retain the derivatives through every recurrent update, simulator step and the attention calculation. The active row learns from physical returns. The command argument of the local forecast loss is detached. Gradients for the frozen parameters, Adam moments and weight decay are all withheld. The motor optimizer continues across unfreezing. Adam state for newly active parameters starts at their first update.
- Gradual release multiplies the actual step size of the protected weights by the zero-based update number divided by 1,023, saturated at one. With the common cosine decay, the cumulative learning rates for hard and gradual release are close. Scaling the raw gradient would interact differently with Adam's normalization. Clip the active gradients together before stepping.
- In both rehearsal arms, after update 512 add 0.065 times the original physics objective to the joint loss. Reuse 64 of each batch's 256 worlds and their already-drawn random commands for full 48-step trajectories. The first quarter is a uniform sample because lives are independently generated. Rehearsal has no access to subsequent test states. It uses no extra optimizer steps or random worlds and costs extra computation. It adds 17,301,504 simulated transitions per run. It changes the weighting of supervision as well as exposure to off-policy trajectories, so it cannot isolate those two explanations. The first 512 updates must match the corresponding arm without rehearsal exactly.

The two rehearsal comparisons have the same exposure. A contrast between the warm-up arm and immediate joint training tests the **net** effect of protecting the core for part of a fixed budget. It also gives the core fewer active updates. It cannot isolate better initialization from fewer such updates.

## Evidence required

See the [measurement protocol](warm-measurements.md) and [second simulator](warm-transfer-design.md). Use one paired analysis per independently trained seed. Aggregate the same seven primary bodies equally over both delays. Test the final full-rate reward of Motor warm-up against Immediate joint, and Warm-up + rehearsal against Joint + rehearsal. Treat these as a two-test family, using the existing paired 95% resampling intervals, at least ten positive blocks and one-sided sign tests with Holm-adjusted p below 0.05. Describe all other contrasts, including the interaction, with uncertainty. Keep short-run forecast, end-of-training reward, transfer, changes in failures and private computation separate. A model can score higher on one and worse on another.

[Measured outcomes](warmup.md) · [Transfer](warm-transfer.md) · [Training implementation](../../lab/continual/loop/warmup.py) · [Reproduction](reproduce.md)

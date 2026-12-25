# Follow-up on longer consequences

22 December 2026. Recorded after the 210000 main candidates finished and the 220000 fixed-state selection test. This is exploratory. The [primary decision](protocol.md) remains unchanged.

## Why test it?

The generators trained on 160 ms often produced commands at the motor limits. Real control deteriorated when the same model acted again and received delayed feedback. A larger training reward after two intervals can conceal overshoot. Is the simulation target too short, and can the existing model use longer labels without extra inference?

## Training

Reconstruct the original 32,768 generated states at each of the 12 main fits. Retain the same 65 commands, trajectories, random seeds, frozen predictors, optimizer schedule, architecture and four physics ticks per interval. Verify the original two-command reward and all proposed actions against the earlier dataset. Branch after the two common commands. Compare three alternative supervision targets.

- **Short**, the main study, holds a command twice and averages both 80 ms intervals.
- **Hold** repeats it six more times, averaging all eight intervals (640 ms).
- **Release** uses zero after the two common commands, averaging those two intervals and the six subsequent intervals (640 ms total).

Hold exposes the effect of repeatedly acting the same way. Release measures the later momentum and delay without repeating the command. Neither is a rollout of the actual future policy. The controller still chooses every 80 ms. The two longer labels cost more simulated ticks during training. Neither changes the number of predictions during driving. Refit the direct and hybrid generators with both longer targets using their own original losses, including the same two-step forecast proxy for how Rank will choose. No rule enforces a motor preference.

## Autonomous comparison

Run 12 cases at each fit on eight new starts per body (230000–230095), at 0 and 40 ms on all 11 native bodies, 250 steps. Keep the four original choices (Rank sampler, Direct, Refinement, Hybrid) paired with a version of each that uses the shared residual ranker trained on ordinary menus in the [selector follow-up](selection-plan.md). That was the strongest scorer on average in the fixed-state diagnostic. The same residual scorer is used for probe scoring and selection so there is still only one ranker at inference. The other four cases use the new Hold and Release generators with the original Rank.

Report all cases, changes in the fraction of proposals near the limits, strength of the issued commands, means and failures. Compare the longer-horizon generators to the matching short model and to Rank. Compare the four residual cases to the four original cases. Retain the seven-body, two-delay average and paired intervals across fits. These are fresh simulator starts with previously studied predictors. Keep this study separate from the primary nomination, adoption and any claim about unseen training runs.

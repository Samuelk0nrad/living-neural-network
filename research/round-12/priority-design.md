# Which examples should get a larger training signal?

[Training data](trajectory-replay.md) · [Flight and change measures](course-results.md)

On public practice flights the same policy has more trouble with delayed commands. This comparison asks whether spending more gradient on those failures helps without adding a cue to the controller. An alternative needs only the observed reward. Every row still sees the same scheduled lives. Policies act for themselves, so the trajectories may diverge.

## Before the first fit

We fixed the incoming weights to `follow-mixed-a-practice`. Each panel uses training seed 2491000 with eight lives, 48 decisions per window, width 128, 3,584 goal updates and a peak rate of 0.0002. Repeat a 14-window cycle across 12- and 38-reading spatial flight, planar flight and the arm in a 4/4/4/2 ratio. The fresh panel uses the reward alone. The review panel adds the same recorded-visit loss at 0.5 in every lane, with 512 starts per shape and the earlier `long_run-1241` file as the second source.

| Lane | Weight before division by the batch mean |
| --- | --- |
| plain | One everywhere |
| delay | One plus twice the mean motor delay divided by the largest delay in this batch |
| lagged | The same delay weights moved by one life |
| hard | One plus twice the gap to the best mean reward, divided by the batch range |
| rolled | The same reward weights moved by one life |

No delay information or a constant reward gives uniform weights for that comparison. The delay variant uses privileged training labels. The reward variant stops gradients through the weights. We adjust the existing per-life gradient bounds by the same factor. Logs still report the unweighted reward. A matched shifted lane keeps the spread of the weights and changes which life receives them. Weights are computed per training window, so they can change between consecutive windows of one visit. No sampler, input, evaluation threshold or policy parameter was added.

Read each treatment against both plain and its shifted control, separately within a panel. Look first at time in stable flight before first contact, split by delay and sensor count. Check that improvements carry to the two arm layouts and unchanged flight. A single training draw can motivate replication. It cannot establish the preferred method.

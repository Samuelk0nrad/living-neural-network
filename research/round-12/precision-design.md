# Can we keep small motor effects while learning to steer?

December 26 extension to the [physics screens](physics-sprint-design.md). The first three matched training runs raised a concern. A high score across all sensors can come from predicting the drive or spin while getting the displacement of the target wrong. Getting the direction right can also coexist with a large error in magnitude. The experiment below changes training only. It cannot change the candidate or analysis chosen for the [sealed panel](blind-design.md).

## Predictions on a common scale

Take the existing physics endpoints of Longer runs 1240–1242. Run `local_study` with `--panel precision --pre 0 --initial` followed by the corresponding checkpoint path. For each endpoint train eight independent copies on the same generated worlds, 1,024 optimizer updates, batch 16 and 24 decisions per life. The rate starts at 0.0014 and follows the ordinary cosine schedule. Use 40 ms intervals. Compare the same starts to the previous uncompressed exercise. These are development results. Reports must say which models have the same parent.

Every four decisions the network predicts what two motor commands would do from the same world and memory. One proposal is the current action and one is random. Neither fork can write to the controller's live state. The physics objective cannot train through the chosen commands, rewards or observations. It can normally change the same recurrent weights through its own copy of the input history.

| Name | What changes during goal practice |
| --- | --- |
| relative | Reward alone. The reference keeps the name of its physics objective. |
| keep_motion | Reward plus 0.1 times the sensor prediction and paired difference loss. |
| small and finer | Same, applying asinh(8x)/8 or asinh(32x)/8 separately to the predicted and true differences. |
| finer_shuffled | Keep the transformation and exchange differences across lives. The individual sensor targets are still correct. |
| read and read_finer | Let the uncompressed or finer exercise adjust only the existing forecast outputs. |
| weak_motion | Use 0.01 for the uncompressed exercise. |

The monotone transform is applied to the difference in the original fivefold training units. We compute the usual energy weight after the transform. Small changes get more influence relative to large ones. No physical role, port identity, change time or training label enters a control packet. At deployment the numbers come out on the original scale. The readout controls isolate the gradient before clipping. Gradient clipping still uses the total norm per fit, so auxiliary gradients can indirectly change the step.

Measure sensor prediction, single-motor skill, gain, direction and actual closed-loop reward. Check small displacements separately with simulator labels used **only for scoring**. Compare with the physics-only parent. If the readout control suffices, the original recurrent state may still contain useful information. If only joint updates work, that supports a role for changing the shared representation. Check both forecasting and steering before drawing either conclusion. Compression also changes loss scale, so a difference alone cannot identify its cause.

## Hidden changes

Train on physical twins. One copy experiences a hidden change to a sensor or motor. The other has the same initial conditions without that extra change. Both twins retain all ordinary physical changes already generated for that life, including any motor reversals. Steady means no additional intervention. Use a matched steady pair with identical random draws to check the cost of repeating lives. Measure both the loss against the unchanged twin and the absolute reward in the changed world. A weak controller that always fails can have a tiny change penalty.

Compare the first ten decisions, the following twenty and the remaining decisions. Include unchanged lives, other types of changes and different port counts. Never clear memory at a known event or add a new observation to tell the controller what happened.

## Fair comparison

The small experiments are for eliminating weak ideas. Run full closed-loop comparisons with independently trained parents and fresh starts before claiming transfer. A later repeat of promising procedures must specify its own starts, treatment and comparison before looking at outcomes. Report the limits of each simulation separately, especially for planar flight and four-rotor flight.

## How fast should goal learning begin?

An eight-update development check after the first design suggested that small displacements were sensitive even to a step in the opposite direction. Add a comparison of the three schedules below. This changes every parameter together. The earlier [motor warm-up](warmup.md) gave selected parameters a head start and answers a different question.

Use the same three physics parents and data streams. For speed, restrict these comparisons to relative, keep_motion, finer and weak_motion. Run the full 1,024-step cosine with initial rate 0.0014, one tenth of that rate, or a multiplier increasing linearly from 0.1 at update 1 to 1 at update 64 and fixed at 1 thereafter. Inspect both update 64 and update 1,024. To measure a prefix, run just 64 updates of the 1,024-step schedule with the same initial conditions.

The main question is whether any early advantage in displacement direction survives goal practice without lowering held-out steering reward. Compare the rate ramp with **both** controls and with the initial physics forecast. Similar preservation with a tenth of the rate could simply reflect less movement in weight space. These screens reuse development parents and do not enter any confirmatory test.

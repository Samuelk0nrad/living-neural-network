# Can extra computation help the next decision?

Written on 23 December after the [individual request test](request-design.md), before training these continuations. The original controller gained much more from another measurement than it did from repeating an update. A previous single-path variant, AZ, also lost to disabling its extra steps. AZ processed simulated or latent time between **irregular** packets and learned when to request work. It was never given the same exposure to every amount of computation. These tests hold the motor and observation schedule fixed and train from the best direct physics controller used as the development parent.

## Give the same network time to work on its memory

Every 40 ms the same recurrent cell receives the current observation, feedback and last issued command. It sends its next command immediately. The body then moves. Before the next measurement the cell can update its memory again. Each such call receives the last real measurement and reward, zero changes, the command actually sent, the same random input and price, and zero elapsed **observation** time. The internal state is the only thing carried forward from these extra calls. No motor is revised. Nothing can postpone or replace the next measurement. A 40 ms motor lag, when present, still applies.

The question here is whether the next action can benefit from more computation under this constraint. The experimental clock supplies the opportunities. There is no estimate of which situation requires more work in this trial. A gain would establish useful recurrent computation. It would take additional evidence to establish simulation of alternative futures or planning.

## Learning comparisons

Use the same W weights, bodies, random streams, 3,072 updates, 48 lives of 64 events, physical duration and optimizer schedule as [the return control](credit-design.md) CM and [the joint comparison](coupling-design.md) CE. The actual motor and physical draws agree until a controller changes what it does. Generate the computation tape from the otherwise unused request uniforms in these full-rate continuations. Every extra opportunity revisits the same inputs using exactly the original 101,640 parameters.

| Training exposure | Goal return only | Goal return and action effects |
| --- | --- | --- |
| No silent updates | CM | CE |
| Draw zero, one or two independently at each interval | Vary | Vary + effects |
| Draw zero, one or two once per life | Hold | Hold + effects |

In both drawing conditions the three choices are equally probable. The network never sees the count, the next reading or the consequences of alternatives. It must remain useful if the next real observation arrives after any number of steps. Goal gradients pass through all the updates the controller actually uses.

The effects objective uses the two-call version of the same recurrent computation. The second silent state can receive information about the proposed values of other motors. It is trained to predict movement and relative consequences over 160 ms. Six training-only copies all follow the actual future computation tape and use their own issued commands. The corresponding selected-action branch must reproduce the real training sequence. The optional target cannot change which command reaches the motor at inference.

## Development tests

Use 16 starts beginning at 360000 on each of the eleven ordinary bodies, 20 s each, at 0 and 40 ms lag. Keep the primary seven separate from the extra four. For every checkpoint force zero, one, two or four private updates after each command. Also measure independently varying zero to two opportunities, sharing a tape across controllers. All runs receive 500 real packets and issue exactly 500 real commands. Four private calls exceed the trained range. More depth can be slower or less accurate. Report the comparisons with both no extra calls on the *same* weights and training with no extra calls at all. The second check prevents mistaking dependence on a step for improved capability.

Test whether the information about the action matters. On eight preselected intervals of the two-update visits, perturb the issued command by ±0.1 in a shared random direction and clip to the motor range. Each direction has its own real trajectory. For each, the silent writes receive either the command actually issued or the opposite perturbation. In a third copy skip those two writes. The real world, delayed queue and following real packet retain the true action in all three. Later decisions use the two-update schedule again. Check equality of immediate reward before a new decision can affect the body, including one more interval with lag. Report the mean outcome over four 40 ms intervals and the change in the next command. This tests the content of an internal update. A command-dependent update can still be a learned state estimator.

All results in this screen share one initialization. No pilot qualifies a change in deployment.

## Reproduction

Run from the root with the [Round 12 environment](reproduce.md). The reference models CM and CE and the parent W are in the development archive. Use an unused `between` directory to retrain. All four training schedules are derived from the exact recipes for CM and CE.

```sh
"$gpu" -u -m "$r.between" --train --resume
"$py" -u -m "$r.between" --evaluate --jobs 8 --resume
"$py" -u -m "$r.between" --replay --jobs 8
```

[Measured results](between.md)

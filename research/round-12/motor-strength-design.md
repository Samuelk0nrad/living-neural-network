# Do the commands help the body stay under control?

Defined on 25 December after measuring the [first eight rounds](endurance-design.md) and before testing these interventions. In the first pass, every raw drone and quad visit with each of the seven frozen files included a crash within 20 seconds. Mean reward across all seven bodies conceals this failure. The following comparisons diagnose those same starts. They are exploratory and cannot qualify a file for deployment.

## Two questions

1. Does a command sequence fit the body and situation where it was generated? Compare each network with using a different visit's commands and with zero motor inputs.
2. Does weaker motor response help? Apply one constant gain to **every** actuator, independent of body, observation and time. The network still chooses the commands at its normal rate. It receives fresh measurements of the changed motion and no information about the gain.

## Keep the same physical test

Use the first 20 seconds of the 96 starts from the [eight-round comparison](endurance-design.md), in the same twelve blocks of eight. Include all seven main bodies, both original motor delays, and three installed files. Joint performed relatively well on the two flying bodies. Long Mixed and Long Changing start from the same parent and represent the two latest practice schedules. This selection followed inspection of the original results.

| Intervention | What reaches the body |
| --- | --- |
| Original | The network's actual commands at 40 ms intervals |
| Half | Half of each new command, throughout a fresh visit |
| Quarter | One quarter of each new command |
| Exchange | All original commands from the paired start, on the same body and delay |
| Zero | A zero on every wire for the whole visit |

The first three keep the network in the loop. It remembers its issued command. Only the simulator changes how strongly the motor responds. Exchange replays a complete command tape in open loop. Pair adjacent starts within each block, swapping in both directions. The collection of tapes, their timing and their total squared command magnitude are exactly preserved. Different starts can differ in wiring, targets and initial conditions, so this measures matching to a particular visit. It cannot isolate the value of feedback alone. Zero is a common reference. A zero command can still produce thrust, and gravity still acts on the body.

Require exact agreement with every original first-round score and event frame. Replaying a visit's own tape in open loop must match it exactly too. Include the two initial zero ticks at 40 ms delay and leave the last pending command unapplied. Archive the command and outcome fingerprints, event counts and first-failure times. Verify each block by repeating the simulation.

## Read the results

Report reward over all seven bodies and by body. Count the number of 20-second visits without an event and the mean time through the first failing 80 ms frame, capped at 20 seconds, on raw drone, quad and cart and pole. Estimate differences from Original on matched blocks with descriptive 95% block bootstrap intervals. The two delays and all starts have equal weight. Display outcomes by body even if the overall result has the opposite sign.

No treatment changes trained weights or chooses a gain for a particular body. If smaller responses help only some bodies, the learning problem is how to infer the response scale from interaction. There is no gain adjustment in the viewer.

# Where the shared controller loses flight

**The raw planar drone has enough lift and rotation authority. The learned controller can track its target, but often loses control at launch or after a target change.** The same weights failed to reach even one target on the four-rotor quad. The strongest evidence points to sensitivity to hidden motor signs and trouble producing the right differences between rotor commands. These tests do not establish a unique cause.

This exploratory check uses project simulators only. [The probe](../../lab/continual/loop/drone_probe.py) uses eight paired development starts, 2203000–2203007, each for 20 seconds at zero and 40 ms of added motor delay. Each row represents frozen weights from one training seed, 1240, or a diagnostic control. Long Changing is the shared parent. Flight Long is the installed 16,384-update continuation. Persistent is the [16,384-update pilot](demo-design.md) selected for longer practice, separate from the final demonstration runs. All three use the same 101,640-parameter architecture. The study leaves the viewer default and model selection unchanged.

The simulator runs at 50 Hz. The controller reads and acts every 40 ms using both opportunities in each 80 ms pair. Repeated starts keep the target generator, sensor cable, motor permutation and network random stream fixed. Every crash and the following second of forced recovery count in the score. Scores have different meanings across bodies.

## A calibrated hover and a moving target

Each entry gives **mean reward / clear visits out of eight / total crashes**. Zero sends zero to every wire. Trim sends the physical steady hover setting through the inverse cable. The expert is the simulator's existing privileged controller running every 40 ms with the same delay.

| Controller | Planar, 0 ms | Planar, 40 ms | Quad, 0 ms | Quad, 40 ms |
| --- | --- | --- | --- | --- |
| Zero | −0.771 / 0 / 72 | −0.771 / 0 / 72 | −0.296 / 0 / 56 | −0.296 / 0 / 56 |
| Trim | −0.476 / 8 / 0 | −0.506 / 8 / 0 | −0.198 / 0 / 32 | −0.198 / 0 / 32 |
| Long Changing | −0.772 / 0 / 82 | −0.778 / 0 / 89 | −0.481 / 0 / 70 | −0.461 / 0 / 73 |
| Flight Long | +0.400 / 2 / 13 | +0.346 / 3 / 14 | −0.478 / 0 / 73 | −0.425 / 0 / 67 |
| Persistent | +0.241 / 2 / 19 | +0.281 / 2 / 16 | −0.367 / 0 / 54 | −0.387 / 0 / 59 |
| Expert | +0.811 / 8 / 0 | +0.812 / 8 / 0 | +0.292 / 8 / 0 | +0.271 / 6 / 2 |

On the planar body, Long Changing crashed within two seconds of launch in all 16 visits. For Flight Long, **8 first crashes** occurred within two seconds of launch, **3** in the two seconds beginning at the first target change, and **5 visits** stayed clear. For Persistent the counts were 4 at launch, 6 after the first change, 2 elsewhere and 4 clear. The first jump came 9.72–13.82 seconds after launch. These are descriptive windows chosen during inspection. Both delays repeat the same eight starts. Timing alone cannot distinguish a difficult maneuver from accumulated state errors.

## What each wire does

- [Raw drone](../../lab/worlds/drone.py) is the planar body with two direct rotors. The separate default constructor with `raw=False` takes a tilt stick and throttle, includes a stabilizer and hovers at stick `[0, 0.375]`. That interface never enters these visits.
- Physical raw commands are clipped to ±1. With mean command `c` and half-difference `d = (left − right) / 2`, upright vertical acceleration at rest is `7.848 (1 + c) − 9.81` m/s². Angular acceleration at rest is `78.48 d` rad/s². Zero commands yield −1.962 m/s², trim is +0.25 per rotor, and maximum level thrust is 1.6 times weight. After 40 ms from launch, zero gives −0.0781 m/s vertically, full power gives +0.2342 m/s, and the full left/right split gives +3.112 rad/s of spin.
- The eight planar measurements are sine and cosine of tilt, spin divided by 5, two velocities divided by 3, two target offsets divided by 2, and height divided by 3. At rest the cosine reads 1 and height reads 0.5 before scrambling. The split above gives a spin reading of +0.622. The [public adapter](../../lab/continual/wired.py) and [cable](../../lab/life.py) permute scalar channels and invert vector signs. The signed motor map was recovered on a cable copy and checked against actual commands. No cable faults occurred.
- The [quad](../../lab/worlds/quad.py) uses four rotors, three torque axes, obstacle collisions, and a 60 ms first-order thrust response in addition to the queue. Maximum thrust is 2.4 times weight. Zero commands eventually produce 1.2 times weight. Trim is −1/6 on each rotor. Starting with stopped rotors, even full power leaves vertical velocity at **−0.109 m/s after 40 ms**. Steady trim alone cannot cancel the initial descent. Its 38 readings comprise angular rates divided by 4, body-frame up, velocity divided by 2, target displacement divided by 4 with norm capped at 2, and 26 proximity readings over 4 m. The 24 image rays retain their signs before the outer permutation. The native expert reached 33 targets at each delay in the mixed room.

## Separate average thrust from rotor differences

In these diagnostics only, the probe replaces part of Persistent's command after it leaves the network and before the queue. The network remembers its own proposal and sees the resulting physical observations and reward. The expert supplies values on the current trajectory. Each entry gives **reward / crashes**, with **quad targets reached** as the final number for the quad.

| Physical intervention | Planar, 0 ms | Planar, 40 ms | Quad, 0 ms | Quad, 40 ms |
| --- | --- | --- | --- | --- |
| Keep the mean, set rotor differences to zero | −0.353 / 4 | −0.315 / 2 | −0.039 / 9 / 0 | −0.041 / 9 / 0 |
| Use the expert mean, keep learned differences | +0.482 / 8 | +0.223 / 16 | −0.347 / 51 / 0 | −0.321 / 50 / 0 |
| Keep the learned mean, use expert differences | +0.603 / 7 | +0.515 / 10 | +0.104 / 18 / 9 | +0.035 / 31 / 7 |

Without any rotor differences the initial attitude stays level, which removes lateral steering. This reduces crashes while leaving the quad unable to reach a target. In the first 400 ms at zero added delay, the average within-command standard deviation across physical rotors was 0.694 for Persistent and 0.281 for the quad expert. Expert differences improved tracking on both bodies. With those differences every remaining planar crash was a floor strike, so altitude control still matters.

Swapping components can exceed the motor bounds. The probe clips those packets. With expert differences that happened on 1.45% / 3.375% of planar and 3.5% / 20.15% of quad packets at 0 / 40 ms. With the expert mean it happened on 4.1% / 10.35% of planar and 51.9% / 52.8% of quad packets. The latter comparison cannot isolate collective thrust cleanly. The quad expert also uses privileged navigation. None of these substitutions is a proposed deployment policy.

## Change only the motor signs

For every planar start and delay, Persistent ran with the original cable, the first anonymous motor inverted, the second inverted, and both inverted from launch. Signs below describe the physical left and right response to an all-positive input after both permutations. Every column uses the same eight starts. The median range is computed within each start before pooling.

| Delay | ++ | +− | −+ | −− | Median best minus worst reward |
| --- | --- | --- | --- | --- | --- |
| 0 ms | +0.651 | +0.488 | +0.105 | +0.313 | 0.913 |
| 40 ms | +0.515 | +0.360 | +0.264 | +0.135 | 0.595 |

The same physical task can therefore be much harder under a different mapping. Six of the eight original cables had opposite signs. The mean advantage of equal over opposite signs across all four assignments fell from 0.185 to 0.013 with added delay. Choosing a fixed sign rule from this sample would be unjustified.

## What to train next

[Physical practice](../../lab/continual/loop/rigs.py) already covers the planar gravity, thrust ratio, turning gain, damping, sensor scales and both queue delays. It randomizes sensor gains between 0.6 and 1.5 with signs and shuffling. It integrates in 10 ms substeps versus 5 ms in deployment. Its four 64-command windows span 10.24 seconds and gradients stop at window boundaries. [Practice](../../lab/continual/loop/online.py) samples whether to request a second reading with 80% availability, while this evaluation always provides it. The flight rig has two motors and eight sensors. These continuation schedules use at most three motors in the other worlds. They never train four continuously lagged rotors with three torques and 38 inputs.

**First test balanced motor signs across all training mechanisms.** Keep the same network, reward, optimizer, update count, batch of 80, physical and ordinary mix, and four-window lifetimes. Draw 20 worlds with four copies each. In the control, draw four independent cable sign assignments per world. In the treatment, use all four assignments for two motors, two copies of each sign for one motor, and independently shuffle two positive and two negative entries in each column for larger motor counts. Share each world's sensor calibration, disturbances, goals, delay and motor noise across copies. Keep later reversal events matched. Average the ordinary return over the same number of examples. Include the original 80-independent-world recipe as a diversity control. Evaluate sign sensitivity, crash-free tracking, reward after goal changes and retention on other bodies across fresh fits. This intervention tests whether more consistent exposure to opposing effects improves learning. The benefit is unmeasured.

Separately vary actuator count, force directions, lever arms and continuous response times in generated mechanics while retaining the same shared cell. That tests the much larger quad experience gap. Neither proposal puts wiring labels, expert actions, world state or a special flight controller into the model.

## Reproduce

The [raw results](probes/drone.jsonl) cover 44 conditions. Time near the target excludes the crash step and subsequent downtime. From the repository root, the first command writes one JSON record per condition to standard output. Each row includes the original motor map, target-change tick, crash ticks and first 400 ms of command statistics. The [tests](../../lab/tests/test_loop_drone_probe.py) check wiring, launch dynamics, delay, event accounting, component substitution and agreement with native rollouts.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m lab.continual.loop.drone_probe
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -v lab.tests.test_loop_drone_probe
```

# Can broader practice teach recovery from hidden motor changes?

[Current gap](reversal-age.md) · [Practice course](practice.md) · [Why change the history?](history-switch.md)

The strongest single-reversal result started from a 12-reading specialist. In a separate generated launch test it rarely flew through 20 seconds with 38 readings, even without any motor changes. Here we start all four continuations from the broader `follow-mixed-a-practice` controller. Only the simulated training experiences change.

## Matched treatment

Before measuring the new models we chose practice seed 2495000, batch 16 in two twin halves, 48 decisions per window, 3,584 updates, peak rate 0.0002, the usual 64-update ramp and width 128. Each 14-window cycle consists of four windows each for 12-reading and 38-reading spatial flight and planar flight, then two windows for an arm. The body and memory continue within those visits. Each visit contains eight matched pairs, one unchanged and one assigned a persistent event in the middle half of the visit. The unchanged treatment has a sham event. Both twins retain their own memory and the commands they actually issued.

| Training row | Experience in the assigned twin |
| --- | --- |
| steady | Unchanged wiring |
| single | Reverse one port, as in the earlier training |
| several | Reverse a random subset of ports |
| varied | Choose equally between reversal, weakening and an additional packet of motor delay on a random subset |

Choose the size uniformly from one to one less than the number of motors. Given the size, choose the subset uniformly. For a single motor choose that port. Weakening multiplies the affected commands by a common random factor between 0.25 and 0.75. An extra delay uses the preceding issued command. Pending physical commands still arrive. Sampling consumes the same number of draws as the existing single reversal. The network gets no event bit, mask, new sensor, controller, replay label or parameter update during evaluation.

## Checks

Use 128 starts, seed 2641000, on both spatial flight sensor layouts, with a hidden change three seconds after launch. Unchanged, one reversal and two simultaneous reversals share the same prefix. Compare all-start stable time before first contact during the five seconds after onset. Split by the native delay and report final-second holds, recovery among prior holders who lost their hold and first-contact failures. A loss before the change gets zero later credit. The two-second window is a separate early diagnostic. Compare several versus single on double reversals. Compare varied against those two and steady, including ordinary flight and arm holds. These tests are in public generated worlds. They establish neither adaptation to every possible motor fault nor physical flight readiness.

The changed simulator is a training distribution. The deployment path must remain the same for every comparison. Capturing more stable time on unchanged flights alone cannot establish that the controller identified changed wiring. The memory swaps and wrong-port controls remain important.

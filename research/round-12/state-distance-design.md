# Do different command histories still affect the state after the evidence agrees?

[Reward after a motor change](motor-memory-design.md) · [State erasure](wiring-reset-design.md) · [Training worlds](coverage-design.md)

Our collaborator proposed a separate test of state persistence. They selected this measure after examining training runs 1240–1246. Their earlier measure of opposite proposed command signs was inconclusive. The comparison below was fixed before they measured the last five runs. We verified the three files against their supplied SHA-256 digests and implemented the test independently using the ordinary packet recorder. The recorded starts are known development starts. Only the five training runs are new for this prediction.

| Supplied reference | SHA-256 |
|---|---|
| Written definition | `3dd1b06566a12c7e06a80e1450e0529ca4a9b801ad0930b32386aedbb4a1aa1f` |
| Ratio calculation | `445375986f8d831bb4664e7946f6680843cb9aa567bb2653e75c0b223dba2db5` |
| Recording and paired history comparison | `74e356472db73e9b1415cea9d72aae08dba15ded8da5281f225db2c8be761130` |

## Recorded evidence

The Long Changing parent drives the tracker and telescoping arm on starts 1280000 to 1280007 at zero added delay. Collect every packet for 16 seconds with computation price .25 and reverse both motor effects from 10 seconds. Each trained continuation and the parent consume that same recording in two copies with separate neural state. Both see the original observations, feedback, time, price and noise. The first is told the recorded commands. The second hears the opposite of every command issued before 10 seconds. Discard all proposals during replay.

Packet numbering starts at zero. The first packet has no command history. Packet 250 follows the simulated change and still carries the command issued at packet 249, with opposite signs in the two copies. All external inputs agree from **packet 251** onward. This resolves an ambiguity in the written description using its explicit boundary example and reference implementation. Repeat with identical histories and require zero difference.

## Locked prediction

After each update, compute the root mean square distance between the two states across the sensor and motor dimensions and 128 units. Average across the eight starts. Use the reference calculation, which rounds each packet's mean to five decimals before averaging packets. Divide the mean at packets 350–399 by the mean at 225–249. Also report the full-precision sensitivity. This is a relative distance. Rotations or amplification can keep it high. It may exceed one. It is not a fraction of information retained.

On the tracker, predict a larger ratio for Continuous than Clear in all five runs 1247–1251. Require five strictly positive differences. With no ties the one-sided exact sign probability of five out of five is 1/32. All other outcomes are descriptive. Keep performance on autonomous visits separate. These copies observe a trajectory they did not cause, so their proposed commands never earn a reward.

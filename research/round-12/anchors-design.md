# How much does active control help?

Pair every controller visit with a fresh visit using zero commands on the same body, starting seed and motor delay. Where the simulator already supplies a scripted expert, also run that expert on its own copy. These controls are only for evaluation. Training receives none of their commands, states or rewards.

| Body | Zero | Existing expert | Recorded event |
| --- | --- | --- | --- |
| Polar arm | Yes | — | — |
| Arm | Yes | Yes | — |
| Raw two-rotor drone | Yes | Yes | Crash |
| Cart and pole | Yes | Yes | Fall |
| Tracker | Yes | Yes | — |
| Quadcopter | Yes | Yes | Crash |
| Rover | Yes | — | — |

Use the [streaming simulator](../../lab/continual/loop/streaming.py) body factory and the same scrambled wires. The expert sees the true state. Convert its physical actions back to the public wire order and signs, then apply them through the ordinary cable. Issue a new command every 40 ms and hold it for two 20 ms ticks. Apply it immediately or one command late. Delayed visits begin with a zero command and leave the last command pending. The visit continues through every crash, fall and recovery for 20 seconds.

The [reference runner](../../lab/continual/loop/anchors.py) returns one row per input start. Report the mean reward over the entire visit, total events and time through the first failing 40 ms interval, capped at 20 seconds. An event in the last interval and an event-free visit both give 20 seconds. Count event-free visits using the event total only on the three bodies with event counters. Keep the two motor delays separate in the results. A zero input still supplies thrust on both aircraft.

Use paired reward differences from zero in native units and show the expert beside them. A script has privileged information and can also make mistakes, particularly with delayed motors. Dividing by the expert’s gain over zero can amplify noise or reverse the apparent ranking when the gain is small or negative. Do not equate any fixed fraction of this gap with safe control or with transfer to new bodies.

The [tests](../../lab/tests/test_loop_anchors.py) compare all five experts with physical commands applied directly to independent worlds at both delays. They also verify zero commands against the viewer and a zero-output network against the streaming evaluator.

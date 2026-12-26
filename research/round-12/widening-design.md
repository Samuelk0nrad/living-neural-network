# Can extra capacity preserve multiple skills?

[Starting student](practice.md) · [Transformation](../../lab/continual/loop/widen.py) · [Tests](../../lab/tests/test_loop_widen.py)

The 128-feature controller trained with alternating sensor counts became good at staying airborne while losing arm control. An earlier [scaling comparison](scaling.md) trained networks separately. Here we start the networks with the same learned behavior, including the same mistakes. This separates adding capacity during further practice from learning the starting skill from scratch.

## Transformation

The idea of a function-preserving expansion follows [Net2Net](https://arxiv.org/abs/1511.05641). Our recurrent implementation duplicates each feature and its update gate together. For each of the three recurrent input blocks and each readout, split each outgoing weight unevenly between copies. The two coefficients sum to the original coefficient. Candidate and gate rows receive the same incoming features as before. Each copy therefore computes the same update before training, up to arithmetic precision. The operation also preserves the scalar attention logits. Randomly giving the larger coefficient to one copy or the other lets their gradients diverge. There is no new runtime module or body identifier.

Use the [alternating student](local-study/students/follow-mixed-a-practice.npz). On CPU, call `widen_checkpoint(initial, destination, 256, seed=173, spread=0.5)`. The 75/25 split gives a 399,880-parameter network in place of the 101,640-parameter network. The new checkpoint has a fresh optimizer clock and records the originating digest, width and split. Long closed-loop trajectories can diverge from small floating point changes. Verify agreement on common inputs and also score the untrained expansion before interpreting any improvements.

## Planned comparison

All four runs use seed 2483000 and 6,144 updates of 16 lives × 48 decisions, reward alone, a fresh optimizer and a 64-step warmup. Repeat windows of four for 3D flight with 12 sensors, four for 3D with 38, four for planar flight and two for arms. Only the two factors below change.

| Starting width | Peak learning rate 0.0002 | Peak learning rate 0.0001 |
|---|---|---|
| 128 | grow-base-a | grow-half-a |
| 256 | grow-high-a | grow-mid-a |

The half rate is motivated by a one-update diagnostic. Doubling a replicated representation can make its outgoing updates add together. The same-rate comparisons test width directly. The rate sweep checks sensitivity to optimizer settings. A separate four-lesson packed run, `return-many-a`, has the same narrow plain schedule and is a consistency check. It cannot provide an additional independent fit.

Compare mean stable seconds and continuous holds on both 3D sensor counts, 106 arm holds, planar and arm rewards and single-motor action effects. Report loss of any skill, wall time and memory as well as improvements. These pilots can support further replication. They cannot establish a scaling law or real-world performance.

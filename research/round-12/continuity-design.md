# Separate physical practice from recurrent memory

Defined on 25 December after inspecting long trajectories of the original control models and an initial memory intervention, **before** fitting the five conditions in this comparison. The [original lifetime study](lifetime-design.md) keeps its four planned contrasts. This companion study shares two of its controls and the test worlds. It is not an independent replication.

## Why make this distinction?

In a simulation the learner can carry two kinds of history. Its actions can leave a body far from its starting position. They can also change the network's recurrent state. Lengthening practice affects both. When a model is asked to act far beyond the duration seen during training, either kind of experience might help.

[Buitrago Ruiz and Gu, section 4.4](https://arxiv.org/pdf/2507.02782#page=8) address length generalization by initializing a sequence with state reached in another sequence. They study sequence models. Here we ask whether that idea survives closed-loop control with dynamics, motor delays and feedback. We also test carrying the state of the same body.

## Training comparison

Use the [same eight checkpoints and exact budgets](lifetime-design.md), each with 240 additional updates on 15,728,640 simulated ticks. Within a 4,096-tick stream, apply the following training conditions at each 64-tick boundary. Every condition cuts all derivatives at those boundaries. All start the first block with a fresh body and zero recurrent tensor.

| Training | Physical and packet history | Recurrent tensor |
| --- | --- | --- |
| Short | Restart | Clear |
| Carry memory | Restart | Keep this body's previous state |
| Carry body | Continue | Clear |
| Long | Continue | Keep this body's previous state |
| Exchange memory | Restart | Take another body's previous state |

“Physical and packet history” includes position, velocity, actuator drive and angle, pending motor command, previous measurement and feedback, most recent command and elapsed time. The background keeps the same wiring, event tape, prices, target and exogenous reversals throughout. Restarting physical history also changes which sensor differences the cell sees next. Carrying it across a memory clear preserves information outside the recurrent tensor.

The exchange uses one fresh, uniformly sampled permutation with no fixed points at every internal boundary. A separate CPU generator uses the common draw seed plus 70000. All 16 rows share a layout. Every row receives exactly one previous tensor and each donor is used once. Older information may return to a previous row after multiple exchanges. None of the motor commands, world variables or feedback values are exchanged. The paper randomly zeroed about 10% of starting states. We zero the first of 64 blocks to match the long controls and avoid an extra difference in exposure.

## Predefined comparisons

Each finished checkpoint always starts from zero and runs uninterrupted for [655.36 seconds](lifetime-design.md) at evaluation. The interventions are training data choices only. No duration signal, scheduled reset, new gate, teacher or memory bank is present at inference. Use the same paired starts, physical draws, exact 20-second prefix check, full replay, seven main bodies, four additional bodies, motor delays and independent simulator transfer as for the original study.

The primary outcome is mean reward over the entire visit on the seven main bodies. Compute each difference **within** a fit before comparing the eight blocks.

1. Does practicing with carried memory help? Average (Carry memory − Short) and (Long − Carry body).
2. Does practicing with continuing physical and packet history help? Average (Carry body − Short) and (Long − Carry memory).
3. Does practicing with exchanged memory help? Compare Exchange memory − Short.

Require positive mean, lower endpoint above zero in the paired 95% bootstrap interval with 20,000 draws and seed 12009, and one-sided exact sign p below 0.05 after Holm correction across these three tests. Report all four simple effects, the interaction (Long − Carry body) − (Carry memory − Short), and Exchange memory − Carry memory descriptively. A small or imprecise difference does not establish equivalence. If signs differ strongly between contexts the main effect alone can mislead.

The comparison identifies the effects of changing training conditions. It cannot prove a particular mechanism inside the network. The treatments can visit different states and learn different responses despite matched exogenous draws. This is separate from changing [one copy of a running controller](history-design.md).

[Research](research.md) · [Review](review.md) · [Training implementation](../../lab/continual/loop/lifetime_training.py) · [Reproduction](reproduce.md)

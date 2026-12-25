# Teach the cost and benefit of a private update using its measured effect

Recorded before training the new schedules on 23 December. We had seen all twelve [gradient audits](depth-audit-design.md), two whole-visit [timing blocks](private-timing-design.md), and the [short fixed-history checks](silent-value-design.md). The sampled training gradient for the second request had almost zero cosine with a derivative based on actual outcomes. The measured sign was hard to improve on by simply preferring fewer calls. This motivates a different gradient estimator. It does not show that changing the estimator will improve control.

## Change one training signal

A regular 40 ms packet produces a command immediately. While the command is in effect the network can write to memory zero, one or two times. Every write uses the same cell. The next measurement arrives and the next action is issued on schedule, regardless of computation. No new sensor, reward, simulated alternative or instruction to continue reaches a private update. During evaluation the actual requests choose which rows receive additional computation.

Use the same twelve physics-trained parents, training stream, initial worlds, random request draws, elapsed time, cost, optimizer and 3,072 training updates as [Metered](private-timing-design.md). Match the full 64 packets per life, 48 lives per update. Keep the 101,640 parameters, gating and state update unchanged. The change concerns how the model learns to request private updates. The first forward pass is identical. Once the weights change, actions and physical histories can diverge.

* **Metered** uses the earlier approximation. The derivative of the subsequent loss at the sampled state values the differences between possible memory states.
* **Measured** uses the consequences of trying all three available depths from one shared history. Credit for actual commands and memory follows the sampled path as before.
* **Reassigned** computes the same three outcomes but gives each life the measured *differences* for another life at the same age and with the same layout. This preserves general trends in the usefulness of extra updates and breaks the match to that particular situation. The local cost is still the correct price for each life. The donor's subsequent prices and reactions travel with its outcomes. The comparison tests information specific to that life, including prices.

## How to measure without adding a predictor

Let p denote the probability of making at least one update and q the probability of making a second given the first. The three depths have probabilities 1 − p, p(1 − q) and pq. After sending a real command and fixing its first physical consequence, copy the simulation into three branches. Force only the number of ensuing writes. From the next packet onwards each branch reacts to its own genuine readings with the same noise and request draws as the main rollout. Let G₀, G₁ and G₂ be the sums of all **later** rewards minus all later fees through the end of the training life. The training code differentiates the following contribution with G held fixed.

    p (G₁ − G₀) + pq (G₂ − G₁)

We keep the derivative of the immediate expected charge, 0.01 × price × (p + pq), at every packet. Counting it inside G would charge twice. The sum is zero for a request after the final command. Each life samples one position uniformly among all 64 packets using the previously unused fifth alternative draw. Adjacent pairs use the same position for the reassignment control. Sampling one position uniformly cancels the 1/64 factor in the mean-reward objective. Using the average of the remaining rewards instead of their sum would favor short suffixes.

The local derivatives are exact for the three observed outcomes with the later draws fixed. Future movements and requests can diverge. One realization can therefore be a noisy guide to the expected value of a decision. The existing gradient clamps also remain active. This is a training experiment and has no access to the true expected future of an individual test life.

## Decision criteria

Evaluate on new physical starts 1050000 + 8b through 1050007 + 8b for paired training block b starting at zero. Use every one of the eleven project bodies, both delays and the same twenty-second visits and reward units as [the original private update comparison](private-timing-design.md). The primary score subtracts 0.0025 per extra update per real packet. Report raw physical reward, calls, and all four additional bodies separately.

For each trained controller, replay the full set of intervened schedules from the original protocol, including three [matched exchanges](spare-exchange-design.md) with the base seed 121103. Reproduce the original choices from recorded counts and independently verify fixed schedules. Practice and Parent get no silent calls. They must be identical across the three evaluations.

Keep the following seven primary comparisons in a single family. Compare Measured's net reward against Metered, Reassigned, Practice and the same Measured weights under no calls, one call, two calls, and matched exchanges. Use the same twelve paired blocks, descriptive 95% resampling intervals and Holm-adjusted sign tests as the [action comparison](consequence-design.md). A better request gradient should beat Metered and Reassigned. A useful computation strategy must also beat skipping and each fixed depth, matched exchanges and equally trained Practice. Inspect transfer separately, and check that suppressing computation does not expose a collapsed first response. A large gain versus a damaged first response is inadequate. No live default changes follow from this test.

[Results](depth-return.md) · [Request gradient](../../lab/continual/loop/depth_learning.py) · [Measurements](../../lab/continual/loop/depth_return.py)

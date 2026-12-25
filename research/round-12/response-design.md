# Does the meaning of zero transfer?

Recorded 23 December after the first twelve-block [external measurements](external-design.md) for physics-first and direct training, and five blocks on changed preferences. Replaying the reference models was still under way. In the first twelve blocks Physics scored +0.0800 in MuJoCo, whereas Direct scored +0.0880. In our simulator the same comparison favored Physics. Many things differ between those settings. This follow-up isolates one difference, the range of the scalar reward supplied to the controller.

## Change the message and preserve the score

Use the same neural checkpoints for four visits to each physical start. The model always receives a new measurement every 40 ms and sends a command on every packet. Only the feedback passed to the controller changes. The score for the visit is always the actual reward in the original environment's units. The first packet contains zero for the reward because there has been no action.

Write z for the real reward in a range from zero to one. In the external suite it is the original reward. In the project simulator it is (reward + 1) / 2. Compare four versions of what reaches the network.

| Name | What the network receives | What it tests |
| --- | --- | --- |
| Positive | z | The external suite’s original range |
| Centered | z − 0.5 | Shift the origin with the same scale |
| Signed | 2z − 1 | The project simulator’s original range |
| Muted | 0 | Does receiving the signal help at all? |

Positive, Centered and Signed preserve the ordering of every possible visit with the same duration. They can still change every later action because the model sees the feedback. None of these interventions changes the public benchmark or the live controller. They are diagnostic manipulations, separate from policy selection.

## Paired measurements

Use four new starts per block at 830000 + 4 × block in all fourteen external tasks and at 831000 + 4 × block on the original seven primary bodies. Use both motor delays, the same conventions as the original eight-second external visits and the twenty-second project tests, and all twelve training blocks. Direct and Physics use the original parents. Visible, Changing and Mixed use the independently retrained preference controllers. Hold command noise, packet order, world starts and command delay fixed across the four versions of a visit. Check that the first actions coincide. Verify that native feedback reproduces the original controller in both simulators.

Measure Signed minus Positive separately in each simulator and the change in the Physics minus Direct comparison caused by that intervention. Also compare Changing with Visible. Hold training block as the unit for descriptive intervals. Use equal weight per domain and per body within a suite. Never subtract rewards from one simulator from rewards in the other. The diagnostic is exploratory. A controller can be sensitive to changed feedback without that sensitivity explaining the generalization problem.

## Reproduction

Use the optional [external simulator environment](external-design.md). Run `"$bench" -m lab.continual.loop.response_scale --replay --jobs 6`. Use `--fits 1240 --cases physics` for one run or use `--evaluate --resume` in place of replay to populate a new archive. The arrays store actual scores. The fingerprints cover initial decisions and the sequence of all issued commands and real 40 ms rewards.

[Results on both simulators](external.md)

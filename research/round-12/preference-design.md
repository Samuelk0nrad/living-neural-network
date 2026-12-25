# When the preferred outcome changes

We added this exploratory test after seeing four of twelve independent post-training blocks. The controller coped relatively well with inverted motor directions, yet struggled when the preferred position reversed without a corresponding sensor change. The two interventions ask different questions. Adapting the mapping from commands to movement can leave a policy pursuing the wrong objective.

We keep the original comparison intact. These pilots are a response to that observation. They cannot qualify as an independent confirmation of the original result.

## Change only the training examples

Start from W at 3,072 updates. Hold the network, optimizer reset, stream 1710, 3,072 additional updates, randomized dynamics and online learning schedule fixed. Each update uses 64 lives of 80 physical events. All three continuations draw the same two independent 2D displacements, eligibility mask and switch time. The reward depends on distance from a preferred point. Sensors still show their original readings. The model never sees the displacement, eligibility or time of change.

| Continuation | Preference relative to the visible goal |
| --- | --- |
| BC | Zero, including on eligible lives |
| BD | On 60% of lives, a fixed displacement sampled uniformly on each axis from −0.8 to 0.8 |
| BE | As in BD, with an independent replacement 25–68% of the way through that life |

The rest of the physics, dynamics shifts, feedback outages and moving targets remain active. A fixed sequence of motor commands must produce identical physical states and observations across the treatments. A unit test checks this as well as equality of the random stream and the original BC rewards.

## What counts as evidence?

* Run the existing seven physical bodies with both motor delays at the ordinary development starts. Look for regressions in full-rate control.
* Use four generated families and 16 new starts beginning at 318000. Repeat the historical center, ring, center scored on ring and unannounced sign reversal at ten seconds. Compare full-rate W and each continuation against the same frozen Rank 1020. Record all scores, including unchanged objectives.
* Separately, use 256 held-out cable worlds with five sensors and three motors. At ten seconds independently redraw a continuous target on the first two sensor coordinates. Give the controller either the correct reward or the score of its current position under the old goal, keeping all other inputs and noise matched up to that intervention. Both runs are evaluated against the current true goal. Report the first two seconds and the full ten after the change. The first affected command can only differ once feedback actually arrives.

A stronger absolute score can come from a safer default position. A larger advantage with truthful feedback tests whether the policy uses evidence. We want both, with acceptable ordinary control. Compare BD against BC to isolate hidden preferences, BE against BD to isolate changes within one life, and all three against the original W to detect the effect of continuation. One training seed makes all differences exploratory.

## Matched reversal control added during review

The independent reviewer pointed out that even a controller struggling to recover might use truthful feedback. We added an exact reversal control to all five policies before the comparison was collected. The original task still reverses the preferred position at ten seconds. One copy keeps reporting the score under the old goal, while both are evaluated on the changed goal. The intervention cannot affect movement during the already-issued command. We require identical initial traces through that command and exact equality between the truthful ten-second score and the original evaluation routine. This is separate from changing the target to an independent draw on a cable.

## Development result

The hidden goal treatment transferred. On the four-family reversal test the final ten seconds averaged +0.0368 for W, +0.1263 after an equal continuation with visible preferences, +0.4069 with fixed hidden preferences and +0.4952 with changing hidden preferences. Rank 1020 averaged +0.4289. With stale feedback instead, the last three continuations scored −0.4702, −0.6137 and −0.5923. The changing treatment also recovered better during the first two seconds after the switch than the fixed one.

On an independent redraw on the cable, the changing treatment scored +0.8211 over ten seconds with correct feedback and −0.0058 with stale feedback. The corresponding W values were +0.4710 and +0.0516. That supports the idea that the earlier training data made the visible goal too reliable.

There is a tradeoff. Ordinary full-rate control at the two motor timings averaged +0.2602 for W, +0.2831 for BC, +0.2156 for BD and +0.2452 for BE. This prompted the [new independent experiment](utility-design.md). The same pilot was used repeatedly and may overstate the improvement.

# What changed and why

[Overview](README.md) · [Measurements and recipes](measurements.md) · [Research](research.md) · [Reproduction](reproduce.md)

We used one pilot initialization to find design constraints. Every letter below refers to an experiment, not a component being assembled into the final controller. The first score in each comparison comes from simulated visits using the network's own commands. Higher reward is better. The four independent studies have [their own results](results.md). Their training seeds and evaluation starts differ from these pilots.

## 1. Start with one network

Round 11 could offer good commands and still choose poor ones. A larger list could make selection harder. We removed the list from live control. One recurrent computation now produces the continuous command and also trains on its consequences. That introduces a real risk. When the motor output is bad, a different system cannot rescue it by looking through many options.

The early pilots illustrate why the first result was a poor guide to the architecture.

* **A–G.** A small direct policy learned basic planar tasks and scored −0.3134 on the seven evaluation bodies. More variability in B led to −0.6105. G used the same schedule with bounded gradients through the hidden trajectory and motors, improving to −0.2119. A longer run D reached −0.1174. C added width and prediction practice without fixing the unstable optimization. E and F included prediction training and gradient bounds. Neither generalized well. The gradient bound changes how the weights learn. It has no role in selecting a live command.
* **A shortcut in the observation stream.** E was very good on its own training distribution. On a common harder set it scored −0.3547. Making velocity directly available moved this to −0.2601. We had made two visible offsets and two velocity measurements unusually reliable during training. We changed which observations were present, their units, geometry and timing, and how controllable the body was. We did not add velocity identification to the agent.
* **H–K, M and O.** H mixed layouts. I compressed differences so that very large movements no longer dominated the input. J added width and learned pooling. K tested longer training. M mixed unstable physics and variable motor counts from the beginning. O instead continued J on a broader distribution and reached +0.0785 at the nominated step and +0.0965 at the end. Rank scored +0.0506 on those development starts. We kept the earlier checkpoint in [the first study](confirmation.md). This progression changed multiple factors. B versus G is a cleaner comparison than A versus O.

## 2. Can more time improve the decision?

**L and N** spent extra calls on unchanged readings before issuing a command. L could use another pass, but its schedule did not beat shuffled requests. N learned from giving and withholding a call, charging 20 ms of movement under the last command while the network worked. It almost always skipped the extra computation. Neither established useful selective thought.

**R** changed when an action becomes available. The first update now sends a command immediately. The world moves for 40 ms, and a requested second update can consume fresh evidence. R scored +0.1794 with learned requests. Shuffling when the same calls took place scored +0.1861. With stale measurements and the same schedule it scored −0.0050. Erasing state during those updates reduced the score to −0.6992. Useful new readings and the ability to preserve state were clear leads. Better allocation still needed a separate test.

**AE, AQ and AR** use paired outcomes over four cycles. AE let the timing loss change earlier motor decisions. The independent review found a gradient path through past actions. AQ replays the immediate packet with the previous state detached. AR also changes the regression loss to a gain-weighted sign loss. AQ warranted [a separate confirmation](allocation-design.md) on the same twelve physics initializations with fresh starts. The pilot gains for AR over shuffled timing were inconclusive. BF and BG test whether seeing two prices from the same history teaches sensitivity to cost.

## 3. Remember a goal through other activity

**P and Q** tried partial occlusion and additional prediction practice. The short-term reward gave little incentive to remember an absent goal under a common motor history. **S** trained on brief target cues, missing evidence and temporarily overridden commands. Its advantage from retaining the correct state over receiving the opposite cue's state was +0.2578 after four blank intervals and +0.0610 after sixteen. The release packet, last issued command, feedback, changes and random inputs match by construction. In the separate test with a physical shove and eight blank intervals it scored +0.4124 steering freely, −0.1251 with an opposite cue and +0.3617 receiving commands from an undisturbed twin.

S also scored −0.1056 on ordinary control. The narrow training distribution had a cost. **U and V** mix experience across distributions within one checkpoint. U reached +0.1596 on the direct test, V +0.2064 with the online clock. These are one-seed leads. We test the nominated models independently on [the same memory and interruption questions](diagnostics.md).

## 4. Separate useful initialization from retaining a world model

**T** gave the entire shared recurrence 2,048 updates predicting consequences of random commands before J's goal schedule. It reached +0.1547. J reached +0.0138. **W** then trained T to act as new readings arrived. It reached +0.2602 at full rate. This motivated [the pretraining comparison](pretraining-design.md) and [the joint comparison](online-design.md).

T's motion forecasts on the held-out cable were poor after optimizing actions. **AC** kept teaching predictions during goal practice. The absolute motion error fell from 0.2921 for T to 0.0659, but AC scored +0.0832 on control. **AI** continued AC with the W protocol. This distinction matters. A pretraining benefit can survive a loss of predictive accuracy. A good controller is insufficient evidence of an accurate simulator inside it.

**AJ, AK and AL** continued W with more data. AJ used the existing training distribution. AK interleaved generated systems with multiple coordinates, coupled dynamics, trim, shocks and more wires. AL used the same draws while disabling cross-coordinate coupling. The new data did not improve the average in this pilot. They remain a general option for widening the curriculum. There is no learned data generator trained on external scenes.

## 5. Separate scale from experience

The small scaling test independently trains three seeds at widths 32, 64 and 128, plus a width-64 condition reusing a fixed set of 128 batches. Measure each at 1,024, 2,048 and 4,096 updates on new starts. Early scores need not predict the final ordering.

For the larger architecture, hold the optimizer and layouts fixed. T and AA have 2,048 prediction and 6,144 goal updates. AB and BH have twice as many of each. T and AB have 101,640 parameters, AA and BH 399,880. W, AW, AX and BI continue these four checkpoints with the same 3,072 online practice updates. This crosses width and duration in a single pilot seed. Both the number of draws and optimizer steps increase in the longer runs. The comparison cannot identify a scaling law or exclude a different learning rate at greater width.

## 6. Do multiple paths and later predictions earn their cost?

**X and Y** create alternatives inside a single state by giving copies different random inputs. All use the same recurrent weights. The network can spend extra passes and combine evidence through learned pooling. For X, on the first 16 starts with 20 ms charged per extra round, the requested schedule looked better than the controls. On 48 fresh starts it scored +0.0976 versus +0.1125 shuffled, +0.1229 evenly spaced and +0.1247 for three paths with no extra pass. This is why a good-looking first screen cannot qualify a method.

**Z, AD, AF, AG and AH** advance internal forecasts. We tried a learnable indicator of private computation, anchoring each path to the command actually sent, work after both real commands, and isolating prediction gradients. AG improved memory of an isolated cue by 0.0041 when projections were enabled, yet lost 0.0258 while moving through a disturbance and 0.0332 in recovery. Those experiments use the same weights on both sides.

**AM–AP, AS–AV and AY–BB** test three possible design mistakes. We may have stopped before an action could change the delayed outcome. Measuring only one interval may have hidden most differences between actions. Feeding guessed sensations back into the state may have interfered with ongoing control. The [prediction protocol](prediction-design.md) gives the timing, causal interventions and comparators. A training loss measured with private simulator forks never qualifies as evidence of live planning. The controller would need to make better choices after seeing accurate evidence about the alternatives.

## 7. Check what reward can reveal

Changing motor direction and changing the preferred outcome are different kinds of surprise. A network can learn to stabilize a visible target while ignoring reward information about a hidden preference. **BC, BD and BE** start from W and alter what goal is rewarded, holding the underlying physical draws fixed. [The preference test](preference-design.md) uses truthful and outdated feedback on the same initial world. This is a response to an observed weakness, so it remains exploratory.

## 8. Separate ranking a set from improving one command

A query about a command uses a private copy of the active state. A rejected action has a real trajectory only in a training or evaluation copy. We ran six continuations for each teaching example. The network gets credit for its real return, and its predictions face a second test on how well they distinguish those interventions. See the [outcome and difference objectives](effect-design.md).

A common problem was motor delay. If the command takes 40 ms to arrive, two actions can never differ over the first 40 ms. We therefore also supervise and measure the average of four successive events. Future actions can react to observations along each trajectory. A short physical prediction, an estimate of a longer reward, and actually steering well remain separate measurements.

The [interference test](interference.md) found a very small gradient on the relative action objective. We increased that weight, tested derivatives with respect to the motor itself and sent a separate learning signal through the acting output. See [motor teaching](slope-design.md). Counting how often the top estimate would beat the action taken exposed a second problem. Knowing which random commands are very bad can mask trouble identifying improvements to an already good choice. We added tests of [two nearby motor changes](correction-design.md) with the actual issued action always available.

## 9. Find the constraints introduced by earlier designs

The order of operations imposed an accidental limit on one forecast. A motor could only see its own proposed command before the forecast was reduced across wires. It could not express a switch in the sign of one command’s benefit depending on what another motor did. We gave the very same weights a [second private update](coupling-design.md). A matched control removes only the exchange of updated information across motors. A test of [four joint commands](interaction-design.md) distinguishes a mathematical limitation from failure to learn an interaction that can be represented.

The original forecast objective could train how to read a memory but had no gradient into earlier writes. We added the option to replay the same history through the shared recurrence while treating all observations and actions as fixed. This permits credit for what is remembered without inviting the policy to take actions that make prediction easier. See the [memory experiment](credit-design.md) and [loss comparison](order-design.md).

We also used [opposite motor histories](wiring-design.md) that produce exactly the same motion and end with zero commands. These isolate how memory of earlier actions can influence the next command. Performance in this controlled test can differ from unrestricted twenty-second visits.

The second exchange made some previously impossible predictions attainable. It left major errors in their size. CE's forecasts ordered 75.3% of pairs correctly, weighted by the size of the actual difference on W's histories. Following its highest forecast for one decision would have gained about 0.0003 over W. On CE's **own** histories the same rule would have lost 0.00086 without motor lag and 0.00041 with it. Its interaction error also exceeded predicting no interaction at either lag. We kept the direct neural action. The [four-corner trials](interactions.md) and [correction study](correction-design.md) test why the forecast can be informative yet still mislead a good controller.

## 10. Ask whether knowledge survives a change in what matters

The goal tests prompted two revisions to the training distribution. The first varied how often apparent and rewarded positions differed. The second matched the average number of changes but made the interval between them uncertain. See [hidden goals](utility-design.md) and [timing of changes](volatility-design.md). The learner never receives a goal-switch signal. The [3D viewer](live.md) exposes the true goal to the human watching and keeps it hidden from the network.

The [file comparison](installed-design.md) checks the first candidate from each relevant training variant against the actual installed controllers. The [independent training blocks](consequence-design.md) answer a different question about repeatability. We retain controls that lost. A winning average alone cannot demonstrate learned planning, prove safety or show that a model can continue learning through its entire lifetime.

## 11. Separate thinking from getting another chance to act

The [one-request intervention](request-design.md) kept the first action fixed and compared granting an update with and without a reading. The model learned some of the relative value of making a request. Granting it without a fresh reading lost reward after charging for the update. A private pass could change the motor before another real packet arrived. It was still unclear what a change to memory alone could do.

The [next experiment](between-design.md) fixes the motor through the entire interval, always processes the next real packet, and varies only internal work. Giving two extra writes to a network that never encountered them during this stage of training was damaging. CM fell from +0.2224 to −0.5014 and CE from +0.2422 to −0.5176. The test of learning uses the same experience while varying the availability of the internal writes during practice. Each learned model also has to compete with its original no-write control.

## 12. Check what crosses the simulator boundary

We had repeatedly inspected the same families while developing the controller. Even a fresh start can be familiar in that sense. In the [independent physics test](external-design.md) we use the original observations, goals, rewards and dynamics from a separate suite. The script presents the same flat wire interface to every controller. Task-specific input adapters could make this easier. Leaving them out exposes more of the assumptions that the controller learned in our own training worlds.

## 13. Ask what the model should do with more alternatives

The [order pilots](order-design.md) compared increasing the forecast weight with directly teaching which action wins. These results use one parent. On the common native histories, CZ (stronger squared loss, credit through memory, two private calls) ordered 74.9% of pairs correctly when weighted by the size of the difference. Its complete visits scored +0.2584, below +0.2831 for return-only practice. The best forecast changed its own next 160 ms of reward by just +0.000043. The gain appeared on eight of sixteen starts. Excluding one start at a time moved the estimate between −0.000290 and +0.000409. This is weak evidence even before trying another training seed.

CX (the corresponding pairwise objective) scored +0.2860 and ordered 74.4% of pairs. On new practice lives it gained +0.000205 from following the best forecast. On the independent simulator families the estimate was −0.000132. Exactly seven of the forty [practice readers](order.md) gained on their own practice histories. Those comparisons use novel lives on familiar training mechanics, and they include comparison and negative-control methods.

These results prompted an audit of [how many commands to examine](breadth-design.md). With CX the expected gain from comparing against one uniform command was +0.000018. With all six challengers, the **predicted** gain reached +0.002410 but the **measured** gain turned negative. An evaluator that already knew the outcomes could have gained +0.005241 on those same questions. A larger search has room to improve, but even fairly accurate pairwise judgments can select costly mistakes. The controller still issues its own command.

## 14. Check what paid private time actually buys

Metered learned to spend 0.624 extra calls per reading on the main bodies, compared with 1.319 for a separately trained unpriced model. Within the Metered checkpoint, changing the quote from zero to one changed usage only from 0.634 to 0.603. That is a much smaller effect. Each of these quotes remained fixed for an entire visit.

On the same seven bodies Metered earned +0.2965 with its own requests and +0.2635 when all private requests were denied. Its gain against [reassigned calls preserving both timing and each visit's spending](spare-exchange-design.md) was +0.0180. On the four other bodies it earned +0.0340 with requests and +0.2322 when denied. The strict exchange comparison there was −0.0041. These are exploratory measurements. We selected this case for [independent replication](private-timing-design.md), including direct practice with the same number of optimizer updates. Working better than a poor rearrangement of the same extra calls would be insufficient evidence for spending more time.

## 15. What did the corrections teach?

In the [first correction comparison](correction-design.md), each of the twelve new continuations lost reward when we followed its highest forecast among seven broad alternatives on its own trajectories. Losses ranged from 0.000999 to 0.007019 over the next 160 ms. This includes recipes trained on much smaller changes. Restricting the choice to the issued action and two small changes helped some files. For example, DE gained 0.000118 on those questions. Teaching the motors with the actual measured improvements in DF increased driving reward from +0.3126 to +0.3218 on this sample, yet following DF’s forecasts on small changes lost 0.000055. The network received the actual improvements only in training.

That difference matters for the [separate selection](consequence-design.md). DF also steered best on the new 32 starts, while CX was the strongest eligible reader. CX learns pairwise ordering with memory and motor interactions. By predicting on one parent's history, all models face the same decisions. Even for CX the gain on one question was only 0.000376. G tests these two recipes in a larger study. The acting computation stays the same.

## 16. Does a price change the request or the outcome?

Changing only the price on the same recorded histories barely moved AQ’s mean request probability, from 53.2% at zero to 53.1% at one. BK [varied the price each cycle during training](allocation-design.md) and learned from the difference between paired outcomes. Its probability changed from 58.6% to 42.7%. Its cost-adjusted reward at the usual price was +0.2381 against +0.1904 for the same calls shuffled and +0.2234 when always granted. Yet BL, which had access to every requested packet during training, reached +0.2461 with almost no price response. These pilots distinguish learning to notice a cost from making a useful trade. They share the development parent.

## 17. Distinguish anonymous motors and check numerical effects

On 12 independent Physics training runs, the seven-body reward with [ordinary random input](motor-noise-design.md) was +0.2527. Refreshing the input every 40 ms instead of every 80 ms gave +0.2478. Keeping one draw per wire throughout a visit gave +0.2471. Giving every motor the same draw reduced reward to −0.2363. The last condition preserves the distribution seen by each motor in isolation. One interpretation is that it is useful for the model to tell its otherwise identical motors apart. This test does not determine whether the best solution is an independent initial state, a stable identifier or continued random input.

An [arithmetic check](numerics-design.md) explains why that last condition can still give different commands on a quad. Rounding broke the symmetry in all 192 visits with a shared draw on Physics. The same dot product grouped by motor kept all four commands equal on all 192. On ordinary visits the mean seven-body reward moved from +0.2527 to +0.2510, but the mean absolute change per visit was 0.01845. The original implementation remains the reference for the study. A bitwise replay here tests reproducibility on this machine. It cannot guarantee the same trajectory on different hardware.

## 18. Remove fresh readings during training

The [seven private update pilots](private-design.md) test a different operation from silent memory writes. The first command is already moving the body. A second call at 40 ms can change both memory and the next command, with no new measurement. We removed all midpoint readings in BQ's training and retained the paired grant-versus-deny objective. In testing, all seven pilots had to go without those readings.

BQ earned +0.16987 after costs with its own requests. Denying every request gave +0.15654. Granting every opportunity gave +0.15252. But moving BQ’s exact call budget to shuffled or evenly spaced moments gave +0.18591 and +0.18709. Shuffling beat the original policy with either motor delay. Reassigning calls while preserving both the lifetime totals and the population timing pattern gave +0.17650. Multiplying the request logit by five reduced the request fraction from 44.1% to 29.6%. Even with that change, a shuffled allocation of the new budget still did better.

Across 4,928 paired interventions, BQ estimated a mean benefit after costs of −0.004881 over four cycles. The measured mean was −0.000248. Its ranking of which opportunities were more valuable was 50.6% when weighted by the size of the difference. None of the seven pilots beat all three matched controls and no extra calls. The experiment distinguishes **a useful extra computation** from **a good estimate of when to spend it**. It has only one training parent.

## 19. Separate four explanations for the gap between predicting and acting

The [next set of papers](research.md#what-if-a-model-gets-the-easy-comparisons-right) suggested more specific tests. Each uses the existing recurrent model.

* **Easy comparisons can obscure mistakes near the top.** For the same seven physical outcomes, [compare the two best actual commands](shortlist-design.md) and separate errors in making the shortlist from errors choosing within it. A correct answer about two poor commands can improve the overall score without changing the action.
* **Good knowledge could offer useful directions for learning.** The [first gradient test](interference.md) compared a forecasting loss and a control loss. Both can improve independently even when the forecast would teach the controller to make a useful adjustment. [Differentiate the same motor decision](actor-design.md) once with the true simulator and once with the prediction, then measure both updates on new practice worlds.
* **The mixture of prediction exercises might matter.** Let steering on fresh generated worlds set [three training multipliers](teaching-design.md) for movement, relative action effects and the remaining questions. Compare the learned sequence with its own mean and a matched permutation. This keeps the questions fixed while changing their influence. A further step would be to discover the questions themselves.
* **The previous transfer test changed too much at once.** [Vary only the reward formula](purposes-design.md) on the same initial conditions. Several different responses could still arise from local feedback. A general understanding of a task would need additional evidence.

The [new timing intervention](silent-value-design.md) uses the same idea of paired worlds to ask about computation. Here the initial command is immutable. Further internal work can affect only subsequent decisions. The network receives neither the unchosen outcomes nor a rule for when to think.

## 20. Does a single intermediate set of weights keep both abilities?

One [physical practice](coverage-design.md) screen used Long Changing 1240 and the Lag and Focus endpoints from that parent. Test starts were the 24 development starts 1280000–1280023. We made a new set of weights once for each row by taking (1 − fraction) × parent + fraction × final for all four weight and bias arrays in single precision. No branch or mixture exists in the network at execution. Each visit uses the full clock for 20 seconds. Earlier skills average the immediate and delayed conditions.

| End file | Fraction | Clear at 0 ms | Clear at 40 ms | Flight 0 ms | Flight 40 ms | Polar | Arm | Tray |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 0 | 0 | −.854 | −.855 | .853 | .329 | .672 |
| Focus | .25 | 0 | 0 | −.818 | −.840 | .860 | .274 | .629 |
| Focus | .50 | 1 | 0 | −.578 | −.745 | .840 | .225 | .514 |
| Focus | .75 | 3 | 0 | −.248 | −.547 | .676 | .093 | .401 |
| Focus | 1 | 10 | 4 | −.044 | −.349 | .485 | −.109 | −.036 |
| Lag | .25 | 0 | 0 | −.842 | −.833 | .861 | .292 | .638 |
| Lag | .50 | 0 | 0 | −.731 | −.806 | .802 | .305 | .552 |
| Lag | .75 | 1 | 0 | −.681 | −.784 | .774 | .344 | .410 |
| Lag | 1 | 1 | 0 | −.568 | −.746 | .704 | .287 | .349 |

The parent values matched exactly for both calculations. Intermediate Focus weights recover some earlier skills but lose most clear flights. None of the interior points completed a delayed flight without crashing. The weights tested here came from a common initialization. Mixing independently trained networks would change the experiment. No interpolation entered the live or sealed panel.

## 21. When does flight begin to improve?

The same 24 starts exposed a different tradeoff over time. Extending Lag to 4,096 updates with a lower initial rate brought planar reward from −.625 and −.773 at update 1,024 to −.327 and −.552 at the end. Clear flights went from one and zero to four and two. Polar, arm and tray scored .748, .317 and .453 at the end. The parent scored .853, .329 and .672. The learning rate changed throughout, and the number of clear flights sometimes decreased even while mean reward improved.

The [rehearsal comparison](refinement-design.md) changes the training loss to retain familiar commands. We use the scheduled end of every method regardless of how its intermediate values look. The [reproduction guide](reproduce.md) explains how to replay the intermediate controllers. All repeated checks here are exploratory.

At 4,096 updates on these same starts, Preserve scored −.415 and −.536 on planar flight and completed two and one clear visits. It crashed 81 and 117 times. The three earlier skills scored .749, .341 and .403. Rehearsal helped the arm slightly and hurt the tray relative to Extended. It left Polar almost unchanged. A drop in crashes and a rise in average reward also need not produce more visits without a crash. With the delay, Preserve had seven fewer crashes and slightly higher reward than Extended but one fewer clear visit. We kept both scheduled endpoints and the original candidate for the fixed-file comparison.

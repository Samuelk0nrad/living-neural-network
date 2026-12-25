# Round 12 · One recurrent network

**[Does this objective teach general physical intelligence?](objective.md)** A high training score still allows shortcuts. The assessment separates gaps in what we reward from missing experience, learning difficulties and limits of the network.

**The main control, goal, scaling and duration comparisons are complete.** Follow-up tests are still running. [Watch the controller](live.md) · [Study design](protocol.md) · [Research](research.md) · [Independent review](review.md)

We replaced the earlier procedure for generating, scoring and selecting commands with one [recurrent network](architecture.md). It updates a memory shared across the body and sends a continuous action on its first call. A new measurement can change its action 40 ms later, while the first command is still taking effect. Physics, steering and the optional requests for computation all use the same trainable weights.

[Step through a goal reversal](http://127.0.0.1:8770/dashboard.html#model?memory=loop&packet=251&motor=1) to see how a single change in feedback reaches each motor. The dashboard replays an actual trial with a second copy of the same network that still receives the old goal's feedback.

## Does it control a body better?

In the [physics and live practice comparison](online-design.md) we trained twelve networks from scratch for each method. Each result uses the same eight physical starts per block, seven primary bodies, two motor delays and 20 seconds of driving. The four additional bodies are scored separately. Higher reward is better. The rows use identical simulator budgets. Rank can act every 80 ms. Full rate can act every 40 ms.

| Training and schedule | No delay | 40 ms lag | Both | Four additional bodies |
| --- | ---: | ---: | ---: | ---: |
| Rank | +0.0755 | +0.0034 | +0.0395 | −0.3636 |
| Goals and live practice, full rate | +0.1664 | +0.1130 | +0.1397 | −0.0928 |
| Physics replacing 2,048 goal updates, full rate | +0.2634 | +0.2333 | +0.2484 | +0.0085 |
| Physics, goals and live practice, learned requests | +0.2687 | +0.2303 | +0.2495 | +0.0327 |
| Physics, goals and live practice, full rate | +0.2691 | +0.2449 | +0.2570 | +0.0194 |

Physics followed by goals and live practice beat Rank in every training block. The mean advantage was **+0.2175**, with a 95% paired bootstrap interval of **+0.2021 to +0.2334**. At the same full rate, including prediction practice before goal training beat starting straight with goals by +0.1173, again in twelve of twelve. This comparison adds 2,048 prediction updates. It does not isolate a fixed computational budget.

**The gain survived [matching the number of updates](equal-design.md).** At 9,216 updates, using the first 2,048 for physics increased reward in all twelve runs. The mean advantage was +0.1087 (95% interval +0.0506 to +0.1767). Three runs supplied 68% of the total gain. The median gain was +0.0585. Restoring those 2,048 goal updates as extra training added +0.0086 on average, with an interval spanning zero. Prediction costs more per update and the matched run starts live practice from an earlier point in the learning-rate schedule.

On the [same 48 starts per task in a second simulator](crossed-design.md), matched pretraining gained only +0.0039 over direct training. Resampling both runs and starts gave an interval of −0.0064 to +0.0152. The advantage on our original bodies has yet to generalize reliably to these different tasks.

**The most important failure** was an unannounced reversal of a hidden goal. The same full-rate controller lost to Rank in every block by an average of 0.2934 during the following ten seconds. Earlier practice made the visible goal overwhelmingly reliable.

Failure counts also matter. Over 96 ordinary starts per body the physics-first controller recorded 424 cart-and-pole failures, 867 quad failures and 1,010 raw-drone failures. Rank recorded 986, 973 and 1,171 respectively. Fewer failures still leave frequent losses of control. A single life can contain several failures. These are simulated tasks. Fit 460 remains the installed default.

## What improves with more experience?

We stretched each stage of the [training schedule](capacity-design.md) by four. Each model saw four times as many generated lives and received four times as many optimizer updates. We also tested a larger network and continued prediction practice. The eight paired runs use a fresh set of starts, so the baseline here differs from the twelve-run average above.

| What changed | Parameters | Seven main bodies | Difference from original [95% interval] | Runs up |
| --- | ---: | ---: | ---: | ---: |
| Original | 101,640 | +0.2325 | — | — |
| Four times as much experience | 101,640 | +0.2854 | +0.0528 [+0.0342, +0.0750] | 8/8 |
| Doubled width | 399,880 | +0.2295 | −0.0030 [−0.0210, +0.0154] | 5/8 |
| Keep practicing prediction during goal training | 101,640 | +0.2266 | −0.0059 [−0.0271, +0.0146] | 4/8 |

Longer training also raised the mean over the four additional project bodies from −0.0204 to +0.0330. In [a second simulator](external-design.md) its average changed from +0.07537 to +0.07501 on matched tasks and starts. The difference was −0.00036 [−0.00884, +0.00884], with four of eight runs up. These tests support spending more training time on the existing controller for the project bodies. Transfer still depends on what that practice covers.

### Why did a wider network struggle?

We also gave the wider model four times the practice. With a reading every 40 ms it earned [0.2047 against 0.2854](scaling.md) for the smaller model on the same long schedule. Its motion forecasts after pretraining were more accurate. This is a real example of better prediction and worse control in the same model.

One earlier choice made the gap larger. We forced a second reading even when the network had learned to skip it. On [fresh paired starts](cadence.md), letting each controller request readings narrowed the width gap by 0.04150 [0.02601, 0.05957] in eight of eight runs. The wider model still trailed by 0.03157. Reassigning its requests while matching the budgets barely changed its score. This supports an effect of reading frequency. We have little evidence it identified especially useful instants.

In 3,840 [generated practice worlds](practice-length-design.md), the larger controller **won all eight blocks over the first 2.56 seconds**, the length of a training life. Its reward averaged 0.4719 against 0.4538. By the last ten seconds of a 20-second visit, it lost seven of eight, 0.3849 against 0.4261. The pattern survived removing continuously drifting targets. The first six blocks motivated this check.

[Changing the reading schedule after 2.56 seconds](later-readings.md) took the wider model's late reward from 0.3849 to 0.3011 when every optional call was forced, and to 0.4027 when all were suppressed. A call changes what the network sees, what it remembers and when it can revise an action. This test measures their joint effect. Our follow-ups vary [training rate and delivery](refit-design.md), [duration and gradient credit](exposure-design.md) and [time in a continuous world](lifetime-design.md) without adding a controller component.

### Is older memory part of the problem?

We [copied the body and its pending commands](history.md) at four different ages. The only change at the fork was to the network's recurrent state. After 327.68 seconds the wider model averaged **0.1211** over the next 20 seconds. Rebuilding its memory from the most recent 2.56 seconds of actual inputs and actions raised this to **0.2135**, a gain of 0.0924 [0.0608, 0.1141] in seven of eight training runs. Clearing the state once gave 0.2192. The smaller model also benefited from rebuilding, by 0.0147.

The sign depends on age and body. Clearing the wider model's state at 2.56 seconds hurt on both sets of bodies. At 20 seconds it helped by 0.0365 on the seven main bodies and hurt by 0.0707 on the other four. These exploratory results implicate accumulated neural state in some late failures. A scheduled reset could discard useful information. We kept the controller unchanged and [separated physical continuity from memory during training](continuity-design.md).

## Can training repair a failure without a new component?

We gave [twelve new training runs](utility-design.md) the same physics, goal and online practice. From each parent we trained four continuations on matched experience. We changed how often the position that earns reward differs from the apparent goal and whether it can change mid-visit. The controller never receives a goal-change flag. [Watch the same network with current and stale feedback](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-changing&reference=previous&seed=460000&stop=1).

| Training | Ordinary control | Four additional bodies | First 10 s after reversal | Same reversal with old feedback |
| --- | ---: | ---: | ---: | ---: |
| Rank | +0.0465 | −0.3797 | +0.4892 | −0.5348 |
| Parent | +0.2510 | −0.0117 | +0.1892 | −0.4410 |
| Visible | +0.2756 | +0.0271 | +0.2392 | −0.4744 |
| Fixed hidden offset in 60% of lives | +0.2254 | −0.0838 | +0.4685 | −0.5968 |
| Changing hidden offset in 60% of lives | +0.2276 | −0.0414 | +0.5900 | −0.5446 |
| Mixed, changing offset in 20% of lives | +0.2703 | +0.0152 | +0.4735 | −0.5247 |

**Changing beat Rank after reversal by +0.1008** across twelve of twelve blocks. The paired 95% interval was +0.0659 to +0.1360. It also beat Fixed by +0.1214. In the last column the simulator scores the real changed goal but sends the old score to the network. The large drop shows that feedback drives the recovery. The weights stay fixed throughout the visit.

**Mixed kept more of the ordinary steering skill.** Its ordinary difference from Visible was −0.0053 with a paired interval of −0.0152 to +0.0037, while Changing lost 0.0480 on average. Mixed still trailed Rank on mean reward after reversal. Fixed, Changing and Mixed passed the historical checks against Rank across fits. The separate file test below uses other starts.

**Transfer limits the conclusion.** In [the independent physics engine](external-design.md) Visible earned 0.0960, Mixed 0.0845 and Changing 0.0745 on 14 tasks. In [a second comparison](crossed-design.md) where every fit encountered the same starts, Changing trailed Visible in every training block. Those scores measure different tasks on their own reward scale. These results establish rapid adaptation to some changes in reward, with a cost elsewhere.

**A more varied schedule did not reliably help.** In a [separate comparison](volatility.md), one set of training lives contained exactly one redraw of the hidden target. The other had the same expected number, sometimes none and sometimes several. On an unchanged target, the second schedule gained 0.0075 with an interval spanning zero. After a second change it lost 0.0223 and won four of twelve blocks. Both schedules reused the original architecture. A larger variety of changes alone did not teach the network to retain and discard information at the right times.

## What if only the goal changes?

We gave frozen controllers the [same starting bodies, wiring and physical conditions](purposes-design.md), changing only the feedback for eight seconds. They saw neither a goal label nor a target coordinate. The first movement was identical across feedback conditions. The next movements were free to change. Every trajectory received all five scores for analysis.

| What the body should do | Mixed with matching feedback | Mixed with no feedback | Mixed with feedback for approach | Random movement |
| --- | ---: | ---: | ---: | ---: |
| Move away from a point | 0.6267 | 0.1333 | −0.5147 | 0.5145 |
| Stay at distance 0.75 | 0.8914 | 0.6850 | 0.2506 | 0.0329 |
| Approach one point and avoid its reflection | 0.4661 | −0.0164 | 0.4865 | −0.0267 |

These three formulas were new. Compare within each row. Matching feedback for avoidance and distance improved on random movement, muted feedback and the approach signal in all twelve runs. Avoidance also increased time against a wall to 8.3%. Local responses to reward could explain these results without a reusable physical model.

The last row illustrates why we checked actual movement. The more complex signal **reduced** mean reward by 0.0204. Yet Mixed spent 36.2% of its time satisfying both distance limits at once, up from 32.9% with the simpler signal. It kept further away from the second point and spent less time near the first. Both measurements matter. Approaching one point already moves the body away from its reflection, so we cannot infer a general ability to combine goals. [Per-body results and paired uncertainty](purposes.md)

## Does longer training preserve the ability to change course?

Across [twelve paired training runs](duration.md), the model that practiced with occasional hidden goal changes benefited from longer training. Ordinary reward rose from 0.2481 to 0.2860, a difference of +0.0380 [0.0233, 0.0532] with eleven runs up. After reversal it scored 0.4754 against 0.4620 with shorter training. That difference was uncertain. Against a model with the same long schedule and only visible goals, the reversal gain was +0.2819 in twelve of twelve runs.

Long Mixed passed the outcome checks against Rank across the twelve fits. Its [individual viewer file](duration-fixed.md) failed one of those checks on new starts. These results answer different questions. One estimates a training method across a range of initial weights. The other tests one file that a person can actually run.

In the [independent simulator](duration-transfer.md), longer training with occasional hidden goals scored 0.0841 on the fourteen-task suite compared with 0.0960 for long visible-goal training. Only two of twelve runs improved. We still pay a transfer cost for the skill of reacting when a visible target becomes misleading.

### How often should the goal change?

We [repeated the comparison across twelve training runs](frequency.md). Each pair started from the same longer-trained parent. We changed how often the hidden objective changed during the final practice stage, keeping the number of updates and architecture fixed.

| Controller | Ordinary reward | First 2 s after reversal | Full 10 s after reversal | Fourteen external tasks |
| --- | ---: | ---: | ---: | ---: |
| Rank | 0.0404 | −0.1430 | 0.4591 | — |
| Long | 0.2800 | −0.2909 | 0.1265 | 0.0815 |
| Long Mixed · 20% | 0.2831 | −0.1546 | 0.4331 | 0.0830 |
| Long Changing · 60% | 0.2571 | 0.0608 | 0.5932 | 0.0725 |

Long Changing beat Rank on both ordinary control and reversal in all twelve blocks. It passed all four planned comparisons and the 21 protected outcomes against Rank. Compared with Long Mixed, its **reversal reward rose by 0.1601** [0.1221, 0.1986]. Its ordinary reward fell by 0.0260 [−0.0379, −0.0130]. Withholding new feedback from Long Changing took its reversal reward from 0.5932 to −0.5642. These copies had the same weights.

There is a [transfer cost](frequency-transfer.md). Across fourteen tasks in the second simulator, Long Changing trailed Long Mixed by 0.0105 [−0.0226, −0.0004]. On six larger tasks their estimated difference was only +0.0008 [−0.0013, +0.0025]. We treat these comparisons as descriptive. For now Long Changing is the strongest of these choices when goals can become misleading. Long Mixed retains more ordinary control.

## Which live files are worth trying?

The [fixed-file test](installed.md) uses 96 other starts. Each row represents one trained model, with the same weights across all visits. Fixed, Changing and Mixed cleared the prespecified checks against both Fit 460 and Rank. The full replay reproduced the scores and command fingerprints.

| What to try | Ordinary tasks across both delays | After a hidden goal reversal |
| --- | ---: | ---: |
| [Mixed vs Rank on the cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-mixed&reference=r10-rank&seed=680000&stop=1) | +0.2629 | +0.4699 |
| [Changing vs its own old-feedback copy](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-changing&reference=previous&seed=680000&stop=1) | +0.2395 | +0.5958 |
| Rank | +0.0361 | +0.4985 |
| Fit 460 | −0.0737 | +0.2828 |

Mixed trains with a hidden, changing offset in 20% of lives and Changing in 60%. On these files, Mixed achieved the best ordinary reward. Its mean after reversal was still below Rank. The checks reject losses that repeat across ten or more groups of starts. A pass cannot guarantee equal performance on every task.

On [96 new starts](duration-fixed.md), the [longer-trained Mixed controller](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-long-mixed&reference=previous&seed=1090000&stop=1) improved ordinary reward from +0.2743 to +0.3014. It beat the earlier Mixed file in every group, but these two files also differ in training seed. After a hidden goal reversal it scored +0.4772 against Rank's +0.5191, losing in ten groups. That disqualifies this file. We kept the original results and set up [a separate test](frequency-design.md) of longer training with 60% changing goals.

On [96 further starts](frequency-fixed.md), **Long Changing passed all 21 checks** against both Rank and Fit 460. It scored +0.2854 on ordinary control and +0.6284 after reversal. Its [20% and 60% comparison](http://127.0.0.1:8770/live.html?body=hidden-contact&model=r12-long-changing&reference=r12-long-mixed&seed=1120005&stop=1) holds the starting weights and number of updates fixed. Increasing the fraction of lives with changing goals cost 0.0142 on ordinary control and gained 0.1508 after reversal. Long Mixed passed on this second set of starts. Its first failure still stands. These are results for particular files. Variation across training runs is a separate measurement.

The [failure audit](stability.md) corrected a body and controller mix-up in an exploratory calculation. On the first eight starts the Short, Long and Long Mixed controllers recorded 379, 371 and 390 events. Long Mixed had about 5% more events than Long on those starts and about 1.2% more over the 96 matched starts. The larger comparison is consistent with either a small increase or a small decrease. The failure counts alone cannot diagnose catastrophic forgetting.

The [warm-up experiment](warmup-design.md) tests whether delaying changes to the recurrent weights can protect what the network learned in pretraining. All variants use the same network at deployment. We measure prediction, control, goal changes and transfer separately because improvements in one can coincide with losses in another.

### Where do these files still fail?

We left [seven viewer files running for eight rounds](endurance.md). The simulator and controller kept their state across score resets. In 9,408 uninterrupted visits, the average rewards of the longer-trained controllers held up. For Long Changing the first 20 seconds averaged +0.2747 and seconds 80–160 averaged +0.2732. Over that late window it beat Rank by +0.1881 [0.1807, 0.1958] and trailed Long Mixed by 0.0273 [0.0189, 0.0355].

The averages conceal a complete failure on two bodies. **Every controller crashed both aircraft in the first 20 seconds of every visit.** That is 192 failed visits per file on each aircraft across both motor delays. Long Changing lasted on average 0.70 seconds before the first planar crash. On the quadcopter it scored −0.4669 in the first 20 seconds. Sending [zero commands](motor-strength.md) scored −0.2713. Zero input still produces thrust in both simulations.

Halving physical motor response reduced crashes but dropped Long Changing's overall reward from +0.2747 to +0.2010. Transmitting another visit's commands with matched power reduced it to −0.6716. The controller does use feedback about its present situation, but a universal change in motor strength did not repair flight.

An independent pilot suggested a more useful direction. We are testing [practice where rotation redirects thrust](coverage-design.md), [target tracking during flight](flight-design.md) and [two hidden test bodies](blind-design.md). The planar aircraft shares a physical mechanism and sensor types with the new practice. Success there would show a learned skill. Generalization has to be measured elsewhere.

The [next comparison](refinement-design.md) varies the dynamics while keeping the same sensors and drive interface. It also checks whether extra practice, gentler updates or rehearsing earlier actions can reduce losses on older tasks. The parent supplies training targets on familiar practice histories. The deployed file still contains one recurrent model.

On 24 development starts, moving from 4,096 to 16,384 updates improved planar flight reward in every paired comparison after averaging motor delays. Only 14 of the 48 longer-trained flights lasted 20 seconds without a crash. We [registered an independent test](flight-budget-design.md) on eight other networks and 64 fresh starts. It keeps behavior on the other ten bodies, surprise motor reversals and hidden goal changes visible alongside the flight score. These extra files cannot enter the sealed or fixed-file comparisons.

## What did the earlier comparisons establish?

- [Control without separate modules](confirmation.md) worked. A single direct update every 80 ms scored +0.1594 against +0.0376 for Rank on those starts. Learned optional updates reached +0.1774 and every available update reached +0.1899. Erasing the state reduced performance to −0.7027.
- [Pretraining on physical consequences](pretraining-design.md) followed by 6,144 goal updates earned +0.1353 before live practice. Starting directly with 6,144 goal updates earned +0.0376. Replacing the first 2,048 goal updates with prediction gave +0.0997 at equal update count. The latter won nine of twelve comparisons and missed the prespecified threshold. Prediction and goal updates have different computational costs.
- The original physics-first model used about 1.92 calls out of two per 80 ms. Shuffling when the calls happened gave +0.2556, compared with +0.2495 for the learned schedule. This led to the separate experiment below.
- [Explicit forecasts of several futures](prediction-design.md) can be inspected on a copy of the memory while the world keeps moving. The first prototypes failed to improve reliably in fresh comparisons. The [private update test](private-design.md) separates thinking from receiving an extra sensor packet.

## Does it know when to ask for another measurement?

In the [fourth comparison](allocation-design.md) the training simulator granted and denied the same request in copies of the world. The network learned to estimate the difference in reward. It requested 1.51 calls per 80 ms on average, including the first call. Its score of +0.2089 beat shuffling those calls by +0.0152 in 12 of 12 blocks and spacing them evenly by +0.0120 in 11 of 12. Each control kept each visit’s exact call count.

The network asked much more often in the first few moments. A stronger control also kept the number of calls made at each instant across visits to the same body. The advantage shrank to +0.0049 with a 95% interval from −0.0011 to +0.0101. This leaves open how well it recognizes a moment when a particular body needs help. The earlier physics model earned +0.2265 on the new model’s exact schedule. The best timing lesson and the best steering still live in different checkpoints.

The [individual decision test](request-design.md) isolates a smaller question. At the same instant, on the same kind of body, does the model ask more often in situations that stand to benefit? Permuting its probabilities between lives would have cost +0.00117 in expected net reward per sampled decision over the following four cycles. The advantage was positive in every training block. It ordered pairs of lives correctly 59.2% of the time when weighted by the difference in benefit. Its estimates of the *size* of that benefit remained poor. Predicting zero gave lower mean absolute error, while the learned estimate gave slightly lower mean squared error.

An extra call with a measurement was worth +0.00927 on average over those four cycles after charging for computation. An extra call without new evidence was worth −0.00323. The sampled decisions overlap and favor early moments in a visit. These local effects cannot be added up to predict a whole visit.

## How should the network learn to spend more time?

The strongest test gives the same weights the same sensory history and changes only the number of private updates. A better result with an extra sensor reading can come from the new evidence alone. In the [single-decision test](silent-value.md) we kept the issued command fixed and changed only how much the controller updated its memory before the next packet.

With [a cost per private update](private-timing.md), the controller requested 0.58 extra updates per packet on average. Its net reward of +0.2575 beat always taking one or two steps. The advantage over taking none cleared neither the planned win count nor the adjusted sign test. On four additional bodies, using those requests scored +0.0646 against +0.1281 with the requests disabled. Disabling them won all twelve comparisons there. Extra work can change behavior and still harm transfer.

We also [checked the training signal](depth-audit.md) at 1,920 decisions across twelve runs. For the second private update, it pointed in the direction favored by the measured outcomes 51.2% of the time, weighted by how much the decision mattered. Always requesting less computation scored 57.1%. The interval for the difference includes zero. This helped motivate [teaching the request from alternative outcomes](depth-return-design.md). The simulator can provide those comparisons during training, while the deployed network still has to make the decision itself.

The [twelve-run test of that idea](depth-return.md) did not establish that the controller learned when to think longer. Reassigning the same amount of work to different moments changed net reward by only 0.00022, with six wins each. The new training method scored +0.2385 on the seven main bodies, compared with +0.2631 for ordinary practice. On the four additional bodies the same weights scored −0.0117 with their requested updates and +0.1001 with those updates disabled. Disabling them won all twelve comparisons. Always using two updates was the only alternative the new method beat under the registered rule.

## Can the network learn what is worth predicting?

We let steering on a fresh batch of worlds [change the weight given to three prediction losses](teaching.md). The same recurrent controller scored +0.2605 with learned weights and +0.2470 with equal weights. Keeping the average learned weights fixed after the first step gave +0.2589. The difference between adapting and using those averages was +0.0016 with a 95% interval from −0.0112 to +0.0132. On the four additional bodies, the learned version lost 0.0295 relative to its starting checkpoint.

We next let later steering [change how far ahead to predict](temporal.md). The optimizer learned a distribution over 32 durations. Steering scored +0.2555, compared with +0.2540 for the fixed average, +0.2635 for uniform weighting and +0.2590 for steering alone. No planned contrast passed. We have tested a shared training schedule. Learning a different question for each decision remains open.

## Does knowing which action is better help the model act?

We tested eight training methods on each of twelve independent starting networks. A separate [evaluator](consequence-design.md) compared the network’s command with six alternatives from the same state. The live controller chose its command before those comparisons.

* **Ranking improved.** [Strengthening the signal](slope-design.md) for differences in outcomes raised the reward-weighted fraction of correctly ordered action pairs from 53.5% to 71.8% on common histories. Amplified beat Effect in all twelve blocks. On Amplified's own histories the result was 70.1% over all pairs and 59.1% for the two best actual actions.
* **Choosing remained difficult.** Replacing the motor command with the highest prediction reduced average 160 ms reward by 0.00101 on the seven main bodies. The best actual choice could have gained 0.00463. Over entire visits, training with stronger supervision scored +0.2651 versus +0.2686 for equally long control practice. None of the seven planned steering comparisons cleared its criteria.
* **The scoring interval mattered.** On [those same bodies](lasting.md), choosing the actual 160 ms winner gained only 0.00131 when judged over 1.28 seconds. Choosing the actual 1.28 s winner could have gained 0.03855. In [generated practice worlds](time-credit.md) the short winner lost 0.00811 at that longer interval. The available gain is an evaluator's upper bound for these seven choices. It requires outcomes the network cannot see when it acts.

### What if we use the best forecasting method during practice with changing goals?

We [chose two methods before training](consequence-design.md) on twelve independent runs. One taught the shared motor output from the measured returns of alternative actions. The other taught the same network to predict differences between actions, with gradients flowing back through its history. Both sent their own continuous commands in the simulator.

With hidden changes in 60% of practice lives, the prediction method (Paired) earned 0.2141 on ordinary control against 0.1799 for the motor teaching method (Together). Its advantage was +0.0342 [0.0213, 0.0479], with eleven of twelve runs up and adjusted p = 0.0222. **The simpler training control remains competitive.** Compared with just practicing on the same changing goals, Paired gained 0.0133 [−0.0001, 0.0275] on ordinary control and 0.0184 [−0.0112, 0.0452] after reversal. Neither comparison cleared its criteria.

On visible goals, the forecast method (Reader) ordered 75.2% of action pairs correctly by reward-weighted accuracy on its own visits. This fell to 59.1% for the two best actual actions. Following the highest forecast once was essentially even with its own issued command (−0.000025 over 160 ms). The evidence supports training the shared state with action comparisons more strongly than deploying a separate selector.

### Does scaling up make the action lessons worthwhile?

We quadrupled the final practice stage from 3,072 to 12,288 updates and stretched the learning rate schedule to match. The [four-way test](consequences.md) used twelve independent parents. The longer runs start from those same parents. This experiment changes the length of the final stage only. The differently named [Long Changing](frequency-design.md) experiment instead extended earlier training stages.

| Training during the final stage | Ordinary control | After hidden reversal |
| --- | ---: | ---: |
| Changes, 3,072 updates | +0.2118 | +0.5827 |
| Changes, 12,288 updates | +0.2280 | +0.6895 |
| Together, 3,072 updates | +0.1828 | +0.5566 |
| Together, 12,288 updates | +0.1807 | +0.6257 |

With the real return alone, the longer schedule improved ordinary control by +0.0161 [0.0107, 0.0211] and recovery after reversal by +0.1068 [0.0876, 0.1273]. Eleven of twelve runs improved on ordinary control and all twelve improved after reversal. With the extra steering lessons, recovery also improved by +0.0691. The ordinary change was −0.0021 [−0.0193, +0.0127].

At 12,288 updates, Together beat Changes at ordering pairs of commands by **14.1 percentage points** [11.9, 16.3] across the same histories, weighting pairs by their reward differences. But it scored 0.0473 lower on ordinary control and 0.0639 lower after reversal. The simple return-only method won eleven of the twelve pairs on each outcome. The registered tests asked whether Together was better, so the reverse comparisons are descriptive. Neither live controller chose from a menu.

## What needs to improve?

[An audit of the learning signals](interference.md) found the gradient teaching differences between commands was tiny compared with the steering gradient. We are testing whether the network can [recognize and learn from improvements to its own command](correction-design.md).

The controller learns from feedback in its recurrent state, which is cleared on restart. The weights remain fixed throughout a visit. Lifelong weight adaptation, unconstrained planning and transfer to real hardware remain open.

[How to reproduce the measurements](reproduce.md) · [Training decisions and failed pilots](development.md) · [Independent action tests](consequence-design.md) · [Scaling tests](capacity-design.md) · [Test of the exact live files](installed-design.md)

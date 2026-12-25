# Can another pass help with no new evidence?

This additional test follows the failed [irregular sensor repeat](prediction-design.md). In that experiment a real measurement always issues a command. Private steps in between can affect future readings of the situation, but they cannot change the motor before another real packet arrives. In the successful direct controller most extra calls also obtained new measurements. It is possible that the training environment taught the network to expect a new measurement almost every time it worked harder.

We remove that expectation during training. We keep the original recurrent weights, interface, reading and clock design. One command is already moving the body. After 40 ms a requested pass can use the current state, the already issued command, the last real measurement and the same random input to compute a new state and a revised command. No intermediate sensor or reward reaches the network on that pass. The body keeps moving throughout. After 80 ms the next real packet contains the actual state and the mean of both rewards.

## What changes during learning?

All seven pilots use the same T checkpoint, architecture, stream of generated worlds, 3,072 goal updates and cost input. The table gives the probability that a requested pass also buys a reading **during training**. The fee is the coefficient multiplying the price input. W and BT train requests through the trajectory with a straight-through gradient. The others regress the incremental net gain over four cycles as in the [allocation study](allocation-design.md). Neither approach introduces a separate controller or a special output for this test.

| Pilot | Fresh packet | Fee | Request training |
| --- | ---: | ---: | --- |
| W | 80% | 0.02 | Through trajectory |
| BT | 0% | 0.02 | Through trajectory |
| BL | 100% | 0.02 | Paired outcomes |
| AQ | 80% | 0.02 | Paired outcomes |
| BR | 20% | 0.02 | Paired outcomes |
| BQ | 0% | 0.02 | Paired outcomes |
| BS | 0% | 0 | Paired outcomes |

## Measurements fixed before training the zero-availability pilots

Evaluate each model with **no** midpoint readings, price 0.25, 16 new starts beginning at 326000, seven original bodies, and 0 and 40 ms motor lag. Give all interventions the same 20 seconds. Record the actions' effects through the actual physics. Replay the requested call counts shuffled within each visit, evenly spaced, and exchanged within body and lag while keeping both each visit's total and the number of calls at each time. Use three exchange tapes. Also force every opportunity or none. Subtract 0.005 per extra call per cycle as a common accounting price for all models, including BS.

To distinguish two possible uses, repeat the actual request schedule twice. In one copy erase the update to recurrent memory while still applying the new command. In the other keep the updated memory while continuing the first command. Both record the command actually sent. Erasing both effects must reproduce the trajectory with every private update disabled. Retaining both effects but receiving a fresh packet on the same schedule measures a separate question.

Look first at BQ. A useful allocation should beat the matched shuffled, even and exchange controls, and pay for its own cost against no calls. A helpful fixed extra step should beat no calls after cost. Check both motor timings separately. This is a one-initialization development screen. A positive result could reflect learned motor sequencing or useful state processing. It would not by itself demonstrate a plan, explicit simulation of alternative futures, or learned long-term reasoning. Multistep confirmation would require new training runs.

## Diagnostics added after the seventh review

These checks were specified before training BQ through BT. The seven pilots and the comparisons above stay fixed.

**What does a reading add?** Replay the private request schedule with a stale packet at every requested midpoint. Reuse the last real measurement and feedback, report 40 ms elapsed and deliver only the second half's reward at the next real packet. Fresh uses the same clock and feedback rule with the actual midpoint measurement and reward. Their difference measures the joint contribution of the new observation and feedback. A private pass receives no packet, signals zero elapsed time to the cell and keeps the full cycle's reward for the next observation. Comparing stale with private therefore also changes the timing and feedback convention.

**Can the model identify useful opportunities?** At each of the [22 assessment cycles](../../lab/continual/loop/opportunities.py) from 0 through 246, record the request probability and sampled decision on the ordinary private trajectory. Verify that every decision matches the actual call schedule. Copy the history after the first command and the first 40 ms of motion. Grant one private call in one copy and deny it in the other. Each copy chooses its own later commands and requests with matched random draws and no midpoint packets. At 40 ms motor lag the revised command can first act in the next cycle, so the current reward difference must be exactly zero.

Measure grant minus denial over four cycles including the current one. Record total physical reward, additional calls and net gain after charging 0.005 for each additional call, including any change in later requests. Each pilot has 4,928 paired measurements. Within each body, motor lag and exact assessment cycle, split the 16 starts into halves by request probability, dividing ties at the median fractionally. Compare their mean net gains. Also count how often the higher probability in a pair of starts goes with the larger net gain. Exclude equal gains, award half credit for equal probabilities and show the result weighted by absolute gain difference as well. These comparisons describe the pilot's own histories. Repeated checks within one life share observations.

**How accurate is the gain estimate?** Replay the same history at the original price to recover the request logit before rounding its probability. Check that the probability and first command agree. For pilots trained on paired outcomes, compare 0.025 times that logit with the measured four-cycle gain. Use each training fee for this calibration check, so BS predicts gross reward and the other four predict net reward. Report signed bias as estimate minus outcome and mean absolute error. W and BT have no trained conversion from logit to reward. The whole-visit performance comparison still charges all seven pilots the same fee.

**Does the sampling slope matter?** A call with zero physical benefit and exactly one additional fee has value −0.005. A perfect estimate gives a logit of −0.2 and a request probability of 45.0166%. As a separate diagnostic, multiply only BQ's request logit by five before sampling. The same example then gives 26.8941%. Use an in-memory copy, identical starts and random streams, and rebuild the timing controls with this copy's own budget. With calls forced every time or never, all physical measurements must match unmodified BQ exactly. Sharpening preserves the ordering on a fixed history but can change the number of calls, visited states and later decisions. Its scores cannot substitute for the original BQ comparison.

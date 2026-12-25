# Follow-up · Can one network learn when another observation will help?

Recorded on 22 December 2026 after the AQ pilot, before training this objective on any of the twelve independent blocks or evaluating the 450000 starts. This is a fourth, separate comparison. We keep the original three studies and the installed default unchanged.

## Why this test

AQ used the existing request coordinate in the joint readout. The network predicts the measured benefit of accepting an optional update. The label includes four 80 ms cycles of real training physics. The granted and denied branches share their starting state, future packet opportunities and random draws, then each follows the network's own commands. A new measurement may change both the motor command and all subsequent requests. We detach the history and replay the current observation for this loss. The shared weights still learn from the error. This prevents a gradient through earlier actions that could make the question itself easier to answer.

On 32 development starts at a price of 0.25, AQ scored 0.2251 requesting updates versus 0.2096 for shuffled requests and 0.2108 for even spacing. On 16 additional development starts it scored 0.2434 versus 0.2169 and 0.2206. It barely changed the mean request probability under a price intervention. The apparent timing effect deserves replication. There is little evidence for reliable price sensitivity. These were two tests of one model selected after several attempts.

## Freeze the comparison

* Start from the 8,192-update physics checkpoint in each of the twelve training blocks. Use the same stream and 3,072-update schedule as the physics continuation in [the third study](online-design.md). Change only its timing objective to AQ. Predict total net benefit in units of 0.025 reward, train on each fourth opportunity and sample requests from the sigmoid. The continuous motor output stays available after the first real update.
* Use 16 fresh starts per block at 450000 + 16 × block through 450015 + 16 × block. Match observations, motor order, initial conditions, latency, clock and physical time before any divergence. Every visit lasts 20 seconds. Score the same seven primary bodies at zero and 40 ms motor lag, equally weighted. Report the other four bodies, both timings and failure counts separately.
* Compare natural requests with two exact count controls per life. One permutes the actual request schedule and the other spaces the same number of updates evenly. Both have offline knowledge of the final budget. The maximum is two calls per 80 ms cycle. The price is 0.25. The primary metric is raw physical reward. Equal call counts make the price cancel in both paired comparisons. Use the same paired intervals, sign tests and two-comparison Holm correction as [the timing protocol](confirmation.md). Claim a learned timing benefit only if **both** comparisons pass.
* Show the same checkpoint using fixed one- and two-call rates, stale packets, repeat-only private processing and erasing recurrent state. Compare the earlier physics continuation at full rate, with its own requests and forced to use AQ's exact schedule. These secondary controls are descriptive. A gain in choosing times to receive evidence cannot establish better private reasoning. Matching calls in one network cannot establish wall-clock parity with Rank.
* The original physics weights and seeds are shared across studies. Only starts are entirely fresh relative to the preceding studies. These comparisons do not screen a replacement for the installed controller.

## Can the same controller learn to care about cost?

This is a later one-seed development question. At fixed histories AQ averaged 0.53198 request probability with a zero fee and 0.53057 at the highest price. AR, which learned a gain-weighted sign, changed from 0.47401 to 0.47421. The measured mean net value of another call changed sign. This suggests that predicting how useful a reading is and pricing it correctly remain distinct challenges.

For BF and BG take the exact AQ training schedule and initial checkpoint. On each supervised opportunity also replay the identical previous state and packet at the complementary price, 1 − p. Recompute the initial command and both possible futures under that price using the same physics and random draws. Only the original price controls the real training trajectory. This gives two observed net benefits per history. BF averages the two regression losses. BG also gives eight times the same squared-error weight to their within-history difference. The factor eight is an exploratory loss weight. We never prescribe a probability, comparison threshold, monotonic relationship or response at deployment.

Repeat the ordinary development and fixed-history price tests. Report the resulting change in request probability, reward at unchanged compute, raw and cost-adjusted scores, and the number of calls. Changing behavior across prices alone cannot establish that the changes helped. These pilots do not change the nominated twelve-run study.

## Does the policy do more than work harder near the beginning?

Added 22 December 2026 after the independent reviewer identified a possible explanation using AQ development schedules. The collection of block 1240 had started. We had not read any 450000-series outcomes when adding this diagnostic. The original two comparisons and their success criteria stay unchanged.

A policy can beat random and even spacing simply by spending more time shortly after reset. To test selectivity beyond that effect, trade optional calls between pairs of lives in the same training block, body and lag. On intervals on which the pair disagrees, randomly reassign who receives the call while preserving how many each received. Repeat across randomly paired lives for 64 rounds. Every life keeps exactly its original budget. At every interval exactly the original number of lives receive a reading. We repeat the intervention with three independent random tapes and compare each measured trajectory with AQ's original schedule.

This is an offline intervention. We are deliberately giving a control the population timing pattern and each life's final budget. The difference measures the benefit of the specific arrangement of calls beyond those two properties. An effect may still reflect spacing, recency or clustered bursts within an individual schedule. It cannot alone identify what the model inferred about the physical state. Report the changed fraction of per-life decisions and the same paired intervals on seven bodies, with this question kept separate from the primary family.

## Three additional tests motivated by review

These exploratory comparisons retain the shared cell and all-in-one training objective.

* **BJ** doubles the length of a generated life from 64 to 128 events and halves the batch from 80 to 40. It keeps AQ's total events and optimizer updates. This also reduces the number of independent worlds per update. It asks whether later measurements are undervalued because the model rarely experiences long histories.
* **BK** uses BG's paired difference loss but draws an independent quote each cycle. Only the current quote changes across replays. Both grant and denial use the same later price tape. The controller never receives a later quote early. This separates the immediate price change from a changed cost for all future decisions. Changing a quote may still change the first motor command.
* **BL** uses AQ with fresh evidence available at every requested opportunity during training. This matches the nominal evaluation clock. Other schedules deliberately train with 80% availability.

We inspect all three against the same whole-life controls and fixed-history price tests. Report the estimated gain beside the measured gain before and beyond 32 cycles. Only models trained to regress absolute net benefit have a logit in reward units. For sign and straight-through training that conversion is undefined.

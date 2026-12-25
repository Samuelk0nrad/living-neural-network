# Independent architecture review

A separate Codex reviewer read the design discussion and reviewed the implementation in the shared checkout. These are engineering reviews and independent probes, not external peer review.

## First pass

| Finding | Resolution |
| --- | --- |
| A larger matrix multiplication across independent lives changed two crash counts on 24 matched visits. | Retain the life dimension in the NumPy matrix multiply. Regression tests compare groups with single lives. Chaotic balance remains sensitive to arithmetic and platform. |
| A single synchronous step concealed when a command was available and excluded new readings during extra work. | Split receiving, issuing, revising and accepting intermediate packets. Record actual motor history separately. The test clock advances during the first command. |
| Prediction supervision changed gradients of earlier actions even when the immediate action was detached. | Compare detached replay and local detached input windows. Use the latter in the Stream study. No gradient from an easier-to-predict simulated past can improve that particular loss. The shared weights can still change action generation during learning. |
| Varying the feedback law also changed the evaluation score. | Use the same physical endpoint distance in every shift intervention. |
| A permanently visible target could just be read again. | Test opposite one-packet cues with matched motion, feedback, last command, differences and private draws. Separately test freely steering bodies under an impulse. |

## Second pass

The reviewer found that removing readout coordinates 1–3, 5 and 6 changed a forecast by up to 0.872 while preserving all recorded summary fields and call schedules in four ordinary pilot visits to the rover. The test used V at 3,072 and X at 2,048, seeds 311301 and 311302. These readouts are **diagnostic** for those controllers. Their training losses can improve the representation. Explicit predictions do not participate in inference there.

The first Paths implementation reuses the latest observation and devotes equal depth to every proposal. Stream accepts a fresh reading partway through a real cycle, separately. Neither experiment demonstrates selective investigation of predicted future trajectories. This motivated the experiment combining predicted readings, per-path requests and actual sensor updates. Its effect on behavior needs a new intervention test. Explicit uncertainty remains a diagnostic in this version.

A training-only gradient test found a norm of 0.004695 on the motor row from the Paths forecast objective by itself. Detaching the candidate where it enters the hypothetical forecast reduced the direct motor-row gradient to zero, with the same forward loss. The X and Y runs compare this specific change, retaining differentiation of actual control. Fork diagnostics now include the initial pooled command, its revision, dispersion of path commands and realized scores. The attention readout pools motor features before the final nonlinearity. It does not choose a winning path.

The free steering test permits the first cue to affect the physical trajectory. It measures sensitivity and recovery. Only the clamped probe isolates retention of the hidden cue. The cue occupies one interval, followed by a gap of blank readings. The first blank also carries a change from the previous cue. At gap four the final measurement occurs five 80 ms intervals after the cue, including 320 ms of intervening calls.

The early native metric follows the existing convention of repeating 80 ms interval means across the first 250 physics ticks. This approximates the half-interval at the five-second boundary. The original training delay tops out at one interval, so a 40 ms training tick provides no direct exposure to longer lag.

## Independent follow-up after the restart

A second Codex reviewer read the original discussion and inspected the controller and measurements. The verdict was that the architecture meets the shared-controller goal. The reviewer found no programmed reflex or privileged simulator input in ordinary control. They challenged claims of planning, successful timing and lasting adaptation. Those require separate evidence.

| Finding | Action and evidence |
| --- | --- |
| In the predictive pilots, lives that had stopped thinking consumed more random draws whenever another life continued. | The reviewer compared four 70-cycle rover lives with Z, starts 300100–300103. Their schedules differed on 56, 36, 40 and 45 cycles. In one case the score moved from −0.311 alone to −0.953 in the group. Requests now consume draws per participating life. Added a group-versus-solo regression. Discarded the affected measurements and ran the interventions again. A separate, differently batched run of Z and AD exactly reproduced both the corrected normal and blanked forecasts, budgets and private probes. |
| The controller lists inherited a calibration label from an older model. | Removed the label for all eight Loop examples, added an assertion and rechecked the actual server. Paired timing is treated as online in the memory and disturbance tests too. |
| Real behavior can push projected readings away from accurate forecasts. | The reviewer measured control-only gradient norms 0.250 and 0.021 on the motion and feedback rows in the anchored variant. Detaching their inputs to the imagined transition removed both direct gradients and preserved the forward decisions. Forecast supervision still trained both rows. AH tests this one change. Gradients through other features remain possible. |
| Hypothetical paths could disagree about a motor command already issued. | In AF and AG all paths start with the sent command and the same measured history. Their next forecasts still come from a simultaneous per-path readout. The reviewer varied the other paths' current random draws and changed the pooled command by 0.010–0.018 on average without changing path zero's immediate forecast. A shared physical prefix does not by itself give each path knowledge of the pooled output. |
| Protected outcomes needed an additional check. | The reviewer matched 192 no-switch comparisons for the first block within 4 × 10⁻¹⁵. The analysis now checks all such late scores against the ordinary simulator measurements. |
| Swapping an entire forecast cannot isolate use of a later consequence. | Added an evaluator that keeps the commanded first movement, readings, state and time fixed. It changes only relative predictions of the next reward, compares a sham with swapped forecasts and scores the resulting actions on private copies. It distinguishes naturally used calls from forcing every path to continue. |

The reviewers had access to the code and pilot results. They did not select seeds, train the candidates, or change the evaluation rules. This engineering review cannot establish a scientific result independently of the experiments.

## Fourth pass · What would justify calling this planning?

A further independent Codex review checked both the user's design brief and the working model. The review found no hand-written movement strategies, separate learned planner or ordinary access to privileged simulator state. It identified four limits on the conclusions.

- The reviewer replayed 896 later-forecast interventions for AF. Only 28 allowed an actual comparison at the chosen depth. Among the 25 with different winning alternatives, correct relative outcomes in place of crossed outcomes changed mean reward by −0.0000083. Forcing all paths through two updates gave −0.0000084 on 775 such states. We now compare **sets** of tied winners. Overlap gives no direction and disjoint ties use mean commands. This altered the direction statistic for a tie, with unchanged eligibility counts and rewards. Tests reverse the path ordering and include an empty set.
- The paired timing pilot AE tended to request extra updates on more valuable examples. Even so, raising the price from zero to one on the same 4,928 packets lifted mean request probability slightly, from 0.52391 to 0.52423. Ordering opportunities and responding to a price are separate tests.
- The original paired training loss sent gradients through 56 of 64 earlier commands in a small check. Replaying a detached state and packet brought that count to zero with the timing loss 0.076722 and request-row gradient norm 0.007507 unchanged. The AQ and AR pilots evaluate this repair in actual control.
- On the first three ordinary fits, much of the apparent self-assessment gain over one constant was explained by body differences. We added two comparisons. One estimates a separate constant for each body from the other training fits. The other computes the exact expected Brier increase if predictions were shuffled only across starts with the same fit, body, delay and check time. The evaluator alone uses these labels.

A separate reviewer traced the sibling-noise limitation to a measurable but small effect. Negating the other two paths' fresh random draws left path zero's immediate forecast unchanged on all 896 ordinary cases, despite changing all pooled actions. The mean immediate physical reward difference was 0.000236 against a total mean forecast error of 0.133389. This observation does not by itself explain the much larger miss. The review led us to measure longer physical consequences before expanding the network.

## Reproduction checks

An independent replay identified an early diagnostic of the training worlds still using the old matrix multiplication across lives. Reinstating that multiplication on a private copy exactly reproduced all 86,016 original scalars. The current per-life calculation produced slightly different early states and occasionally a different trajectory. Two runs of the current code, one from the portable export, agreed exactly. We replaced the four-checkpoint training-world diagnostic with the reproducible version. Its largest change in an average over 512 lives was 0.00833. The result about access to velocities was unchanged. This check concerned `shift-metric.npz` in the development study.

The 40 ms interruption study also exposed a difference between two questions. Swapping the recurrent state alone reproduced every opposite-cue release action under a common external motor history. With the full control loop enabled, additional projections reduced performance through a disturbance and into recovery. We report the isolated cue and the free-control outcomes side by side. A separate set of tests checks that only actual observation channels are repeated in the stale-packet intervention when there are three paths.

## Fifth review · What would explain the timing result?

A Codex reviewer rechecked the new timing objective, hidden preference data, measurements and architecture. The live controller remained one shared recurrence with no new decision module or privileged input. The reviewer challenged three interpretations. These were independent CPU checks on development files, before the twelve-block timing result.

1. **When to look.** On AQ's 32 development starts the policy used about 64% of the earliest four opportunities but 49% of the last 186. A clock that simply spends more early could beat random or even spacing. The reviewer preserved both the number of requests in each life and the number at each instant. Two independent trades scored 0.2357 and 0.2199 against AQ's 0.2251, changing about 47% of decisions. These exploratory trades used 24 rounds of pairing. We added an independent [exchange diagnostic](allocation-design.md) using 64 rounds and three tapes for every block. The ordinary timing comparisons retain their original definitions.
2. **How much a reading is worth.** At price 0.25, grouping AQ observations within body, motor lag and exact assessment time still separated high- and low-value opportunities. Yet after 32 cycles, the length of a training life, the average estimated net gain was −0.00071 against a measured +0.00596. Replaying a single tape with training's 80% availability instead of certain fresh readings reduced the measured figure to +0.00377. We test longer contexts and higher availability separately. Repricing a whole four-cycle future can also change the motor command and every later request. The changing-price experiment holds all later fees fixed. On 3,840 paired training examples at the original AQ weights, the reviewer's slope of gain change against price change was −0.0192. The nominal fee is 0.020. This checks the labels, not learning of that response.
3. **Goal changes.** W averaged 0.3497 before a hidden reversal, −0.2002 over the next two seconds and 0.0368 over the next ten. Continuing to report the old goal yielded −0.4387 on the true goal. It was learning from feedback even with poor absolute recovery. We added both levels and the paired intervention. Eight independent Rank and W spot checks reproduced the original truthful scores exactly and showed no effect before feedback arrived.

The reviewer also caught ambiguity in the description of private randomness. The motor draw is renewed each ordinary cycle and reused for its midpoint update. We clarified this, distinguished full-rate and requested schedules in the self-estimation tables and added the net scores after observation costs.

## Sixth review · What changes with time or a hidden goal?

The reviewer checked the [effect targets](effect-design.md) and [goal comparison](utility-design.md) before the new training runs. The first proposed online stream for the new group, 1460, coincided with the stream used by pilots X and Y. The training tasks differ, so repeated trajectories were not established. We moved all new training streams to a separate range. The reviewer checked that the 36 initial goal, online and continuation stream identifiers are disjoint from one another and the 66 pilot recipes examined. The 208 new evaluation start identifiers were also distinct.

On one CPU with W weights and the BO objective, the eight observation windows sampled in a batch reproduced the actual four-event trajectory within 0.00000024. Dropping the forecast loss left every earlier motor-command gradient and physical summary unchanged. The shared parameter gradients can still change. The new evaluation matched ordinary full-rate rewards on 24 development visits. The reviewer independently calculated all six planned paired comparisons on synthetic data. They agreed within 0.00000000000001 and an unmatched pre-reversal history failed validation.

Three findings changed the reporting.

* The agents visit different states. We added an exact common-history comparison on W's actions and observations. Within a pilot the earlier observations remain available to that same controller, yet its own later policy may differ from W's. The matched comparison tests transfer to a common continuation.
* In an old quad sample 282 of 483 unequal outcome gaps at 40 ms were smaller than 0.00001. We retain the planned ordering score and add the count of tiny gaps and an ordering score weighted by the magnitude of the gap. We keep the query's estimate of absolute error and the actual error against the same three-reference target.
* BE beat BC on all four reversal-family means in development, but its ordinary control cost was concentrated on delayed motors. It also had fewer counted failures on all three ordinary bodies. Mean reward, failure counts, lag and goal changes remain separate in the report.

The reviewer found no new decision module, reflex, privileged input or deployment search procedure. This review assessed the training and measurement logic before the new outcomes were available.

## Archive format check

An earlier replay compared every recorded field, but accepted additional fields supplied by newer code. The later exact field-set check caught four early development tables, Z and AD each with and without a fresh reading. We verified all original arrays against separate reruns with exact equality, including every saved budget. We then added only the two missing provenance fields, the checkpoint digest and the number of projection windows per cycle, computed from the checkpoint and measured tape. Both matched the independent files. All replays now check field sets, shapes and numeric types as well as values. Stored path strings can differ in prefix length when the same model moves into the portable archive.

## Seventh review · What can a private call change?

The reviewer checked W and AQ on cartpole and rover, at 0 and 40 ms lag, with four interventions retaining both, either or neither of the state and command changes. Across starts 300100–300103 and 23 cycles each, all 2,944 life-cycles matched `streaming.rollout` exactly for pre-call recurrent states, remembered commands, incoming feedback, request schedules and applied motor commands.

On 18 generated lives over four cycles with AQ and zero packet availability, a separate replay computed every revised motor command before each physics step. The grant-minus-deny value agreed with `online.measured_value` within 2.8 × 10⁻⁹. With zero weights the physical outcomes matched and the mean target was −0.00499999. A perfect estimate would still request 45.0166% of the calls. This led to [separate checks of opportunity ranking, gain calibration and sampling](private-design.md), alongside the original whole-visit comparisons.

## Eighth review · Can the score ever express the right answer?

A new independent Codex reviewer inspected the action losses, simulator timing, gradient paths, pairing and scale study. They found no future information entering the live controller. Their main objection changes the research direction.

**One hypothetical update cannot express some joint outcomes.** The motor summary sees the previous history. The new proposal enters one column per motor before the final linear average. That makes the return estimate additive in the candidate's motor coordinates. See the [derivation](coupling-design.md). The reviewer tried four combinations of two motor values on six multi-motor bodies, eight unused starts 869100–869107, both lags and four times. In 52 of 384 checks at 160 ms, at least one motor’s preferred sign reversed with the other motor, with both gaps above 0.00001. The largest measured mixed difference was 0.309. The largest predicted one was about 0.00000012. These were reviewer spot checks, separate from the archived [interaction test](interaction-design.md).

Reusing the same cell for one more exchange makes nonzero interactions possible. A second diagnostic confirmed this in double precision using a derivative with respect to two distinct motors. The original and preparation controls gave zero. The joint query gave a maximum absolute mixed derivative of 0.0173 on those six generated histories. Tests also compare PyTorch and NumPy, permuted motor order, query cost and unchanged motor state. None establishes that an interaction is accurate or helps real decisions.

The reviewer identified five further limits.

1. Giving the command twice can change each motor's own computation. We added a [Local control](coupling-design.md) that retains each motor’s new contribution and withholds the others. We also test trained Joint weights under this intervention.
2. W's history differs from the states visited by a derivative-trained model. Measure small perturbations about each model's own commands, with a second set of starts. A finite change still need not equal a derivative.
3. Half the assessment times begin beyond the 2.56 s online training life. Report early and later costs separately. Scaling the number of lives leaves the length of each one fixed.
4. Absolute gap weighting can put most of the emphasis on a few bodies. In a separate reviewer check, removing the arm changed an overall 47.94% to 52.20%. Preserve the pooled endpoint and show leave-one-body-out sensitivity, clipping, separation and ties.
5. The first provenance checks recorded hashes but could accept another valid parent for some pilots. Require the exact W digest, training stream, step, layout and full recipe, allowing only the declared objective to change.

The two diagnostic workers canceled by the server restart were replaced after checking their partial files. One finished the [private-call study](private-design.md). The other checked the [effect of local gradients](interference.md) and independently replayed the fixed training tapes. All 90 development tables then present were reproduced after the archive corrections above.

## Ninth review · Does the prediction teach the controller anything?

Two further independent Codex agents checked the interpretation of the planning and goal studies. They first reviewed the design without changes. They then implemented the evaluation instruments in the [motor memory study](wiring-design.md) and [goal frequency study](volatility-design.md), each with separate tests. The training changes and the integration were handled outside that review.

* **Enough practice to explain a gain.** Every original effect pilot had more driving experience than W. Add a full-rate continuation with the same physical and random tape, including unused alternatives, and no forecast loss. [CM and Practice](credit-design.md) have no gradients on the forecast rows and use no simulated alternatives. Their motor training is unchanged.
* **A forecast cannot teach earlier memory writes.** The short history was deliberate. It prevented forecast gradients from changing the body’s actual behavior to make it easier to predict. It also severed the path to earlier memory writes. We now replay the same detached packets in training while retaining recurrent credit for the full sequence. The tests verify equal states, commands, losses and random draws, and a gradient to earlier replay states without a path to the physical commands.
* **The wrong teaching comparison.** The original exchanged slope (CB) used a single forecast call. To test whether the two-call teaching signal helps, [CT and CS](credit-design.md) exchange it with the same amount of private computation as their corresponding controls.
* **The forecast might miss information the motor already uses.** In the [wiring test](wiring-design.md), real physical trajectories, input noise, last motor command and all sensors are identical at release. The diagnostic compares normal and exchanged histories. Independent scalar simulations reproduced the paired branches. After the first spot checks, we added an offline question using only the proximity of the two opposite pulses to the actual motor command. The reader receives no answer.
* **A memory can help on stable goals and hurt after a change.** A reviewer probe on five generated families found that erasing the fixed-goal model’s memory helped after a late change. Its memory helped when the goal remained stable. A training distribution with only one change can also teach when a second change is impossible. The [matched volatility study](volatility-design.md) holds the marginal rate at every event fixed and allows different numbers of changes. Memory erasure is confined to the comparison. A reset would destroy information about the mechanics as well.

The reviewers’ spot checks used separate starts. Official pilot scores and repeated training measurements are recorded independently. Better predictions do not demonstrate learned planning. A later closed-loop advantage at equal information and cost still needs to be measured.

## Tenth review · what the action comparison rewards

A separate Codex reviewer examined the 160 ms motor teaching pilot. Fifteen of the 21 possible pairwise comparisons were between two random commands. High accuracy on that mixture need not indicate an ability to improve on the action the controller sent. Even with one challenger, BY lost to always keeping its own action. The review also found that a large fraction of a small positive result on W’s histories came from postponing a single cart-and-pole failure.

We added a [diagnostic](correction-design.md) for gain and harm, with a baseline that always keeps the command and an exact identity linking the difference in weighted accuracy to realized reward. Another check splits the loss into missing a good alternative, declining a good replacement and accepting a harmful one. Ties and real zero gains are covered by tests. These measures were selected after the motor teaching pilot and before the independent action study.

The reviewer warned that introducing nearby alternatives would silently change the target for the estimated probability of beating a random command. DE through DP all use the same three independent uniform reference actions for that target. The two dedicated challengers are never included in the denominator. The comparisons use the existing motor output throughout actual driving.

## Live and file checks

An independent agent implemented and tested the four hidden-goal worlds in the viewer. Hidden trials pass the endpoint reward to the model while scoring every simulated tick. Confusing the two would change what the controller does. Five development pairings reproduced the commands and the tick scores. A separate service check verified the five new live examples and eighteen existing examples.

A second agent verified the [fixed files protocol](installed-design.md) against the original native clock, proposal sampling and identity of the installed Rank controller. Both reference files support the historical guards. The twelve groups of starts in this experiment share the same weights throughout, so they cannot measure variation from retraining.

## Eleventh review · independent statistics and readiness for larger runs

A new Codex reviewer recomputed all thirteen planned original comparisons from the recorded arrays. The block differences, bootstrap limits, exact sign tests and Holm adjustments agreed. They checked the chronology of feedback and found that the same recurrent weights produce the deployed commands. They also flagged that the strongest controller always gets the second reading. Its performance does not establish that it has learned to schedule computation, or that its explicit forecasts explain its motor behavior.

Three issues were resolved before the affected training started.

- The motor-only control could pass one development check with a wrong parent or stream. Its recipe and parent now undergo the same checks as forecast training. The test deliberately inserts both kinds of mismatch.
- We aligned the two training configuration checks so the combined schedule can actually use visible or changing utility with full-rate causal teaching. The reviewer enumerated 4,176 valid configurations for the candidate short and long schedules and checked 1,440 unique visit IDs. The longer runs stretch the cosine decay. Their comparison measures a training budget, which includes this change of learning-rate schedule.
- The development nomination of a forecaster now uses one fixed actor and continuation. A weaker actor would otherwise have more room to improve on its own decisions. We keep the original measure for diagnosis. We report the paired effect of truthful feedback with a confidence interval in addition to absolute reward after reversal.

The reviewer also checked 810 archived utility visits, covering the first three complete sets of learned files and all twelve sets of Rank files at review time. This was an integrity check on the available arrays. The independent replays are a separate step.

## Twelfth review · the value of a call

A Codex reviewer independently recomputed the [individual request](request-design.md) contrasts on the saved measurements, including granting or denying a call outright. The values for the benefit-trained model agree to six decimals. A well-placed computation can still cost more than it earns. Both contrasts are now part of the report. The reviewer also identified AZ as a useful precedent. With regular arrivals it earned +0.06561 when requesting private updates, +0.14265 with none, and +0.02898 when forced to take every opportunity. A single latent path alone did not solve this.

The [new comparison](between-design.md) changes training and preserves the actual command across *every* silent call. The old revision method would condition a second call on a new proposal that never reached the motor. The new memory operation cannot revise a motor. It only changes the recurrent state. A matched training branch also has to do the same work with its own issued command before the following measurement. Tests replay the branch from real training inputs with and without motor delay and compare its issued actions, recurrent memory and rewards. The next measurement arrives on time even when the network gets no private computation.

This review happened before the four new training runs. Neither using silent computation nor detecting a benefit from the correct motor record would by itself show that the model explores alternative futures.

## Transfer and training budgets

A separate Codex reviewer rebuilt 28 MuJoCo visits without the suite's controller or timing adapter. They used the saved weights directly, independently computed the sensor order, action order, motor noise, delayed queue and native steps, and covered every domain at both delays. The two files were Physics 1240 on 820007 and Direct 1249 on 820077. All command and reward fingerprints and all four statistics matched. Elapsed simulator time was eight seconds within 10⁻¹⁰ s. The independently calculated domain averages agreed within 10⁻¹⁴. The crossed bootstrap matched explicit duplicated-row and duplicated-column calculations within 1.4 × 10⁻¹⁷ on a synthetic comparison.

The review identified four qualifications.

* On the original draws, Physics exceeded zero commands by 0.01141 when weighting the seven domains equally. Equal weight per task reversed the difference to −0.00377. Excluding Reacher also reversed it, to −0.00152. Physics earned no positive reward in 192 sparse cartpole swing-up visits. Its first-half score was 0.08171 and its second-half score was 0.07833. Absolute performance and these alternative averages now accompany the headline difference.
* Physics beat Rank by 0.01942 but acted twice as often. Compared with Rank acting every 40 ms, Physics still gained 0.01428. We added that comparison to the [crossed test](crossed-design.md) before starting it. We also corrected the command-line handling of untrained references when asking for one training block.
* Physics had 2,048 additional optimizer updates. We added an [equal-count comparison](equal-design.md) using the existing earlier snapshot and the same final practice.
* Native and muted feedback reach the same positive reward for the first time, because the two signals are identical before then. All 2,688 pairs checked for Physics and Direct agreed on whether there was a hit. The archive validator now requires agreement for every method. On Reacher easy, Physics found reward in 42 of 96 visits with either signal. With feedback it earned 0.23578 on average. Muting the feedback reduced the score to 0.06966. This identifies a benefit **after** the first contact.

The additional interventions and contrasts are exploratory and keep the original benchmark intact.

## Action effects before independent training

A fresh Codex reviewer checked the selection, intervention clocks and gradient signs before training the first, combined and scaled action series. The reviewer exercised 80 training graphs on CPU from the first physics parent using off-study seed 899621. All arms in a given goal distribution issued identical commands at the same frozen weights, reported the same physical return and power, and finished with the same random state. The visible and changing versions consumed identical random draws. All gradients were finite. This checks equal exposure at a common checkpoint. Learned actions will diverge as training proceeds.

The reviewer independently reconstructed the 40 ms events from the weight matrix and simulator, bypassing our stream, clock and continuation routines. The first physics parent drove and CE read its state. Across four off-study starts 899622–899625, four bodies, both delays and six decision times, 336 forecasts and 1,344 counterfactual reward samples matched exactly. Mean physical rewards agreed within 10⁻¹². These are review checks, separate from the formal samples.

We clarified why Prepare stays in the [locked selection](consequence-design.md), corrected a misleading label about communication between motor columns of one command, added model and body-reference probability errors to the [action tables](consequences.md), and now require the exact same trajectories for the two short checkpoints reused in the [additional computation tests](followthrough-design.md). The reviewer agreed that an improvement in the direct controller would support the training objective. Explicit use of its own forecasts at decision time remains a separate claim.

## Private updates and elapsed time

An independent reviewer found that the original schedule controls matched either per-life spending or the number of updates used at each packet. Metered changed spending by an average of 30.6 calls per main-body life when preserving the population's timing. We added a [conditional exchange](spare-exchange-design.md) preserving both full count distributions. The reviewer also identified a redundancy in the [timing flag](spare-design.md). A new unit test shows the smaller affine map can absorb that flag after startup at a fixed 40 ms cadence.

## Scaling, exposure and measurement windows

An independent Codex reviewer compared the training computations for [Baseline and Retain](capacity-design.md) on three layouts, eight lives and 48 events per layout. With frozen starting weights the 1,152 issued commands and real rewards agreed. Retain made 288 extra training queries. Both conditions ended at the same random state. The original, wider and longer files for training seed 1240 also had identical pretraining returns, late returns and command power over the first 2,048 updates, when all used random commands.

A separate NumPy matrix calculation and physical command queue reproduced 672 forecasts exactly and 24 full visits on the cart and pole and arm to within 3.7 × 10⁻¹⁵ in mean reward. The reviewer noticed a [measurement detail](protocol.md) in the early reward column. Estimating the final 40 ms of the first five seconds from an 80 ms average changed that column by as much as 0.0002344 in the sample. We marked the column as approximate and preserved the original arrays. The reviewer also caught a label reused from the earlier goal-budget study. The scaling tables now use their own labels and distinguish longer training from equal goal practice.

The reviewer verified all 24 [combined schedules](capacity-design.md) and independently reproduced 96 comparisons on synthetic blocks with ties, including the paired interaction, 20,000-resample intervals and the two separate Holm adjustments. This follow-up was chosen after seeing one initial training block. It cannot retroactively change the three original tests.

Prediction retention here means that the forecast readout remains usable on a replay of random commands on unfamiliar cables. A larger error can reflect a changed readout, different hidden states, or information lost from the network itself. This test cannot separate those causes.

## Can low confidence identify a useful decision?

A further independent Codex review checked both private operations and real motor queues. A NumPy reconstruction of Metered on four new starts, three bodies, both delays and 500 packets reproduced all 12,000 depth counts and rewards, including 6,468 private calls. Another implementation replayed W, DF and CX on the arm and four-motor drone, starts 339000–339002 and both lags. The 288 probability estimates, 3,360 private forecasts and 8,064 rewards across 2,016 command forks matched exactly. The 36 full visit means differed by at most 5 × 10⁻¹⁵. Both checks reused the simulator and saved weights.

The reviewer identified four interpretation problems before training the independent action continuations.

1. With DF on the development screen, allocating searches to the least confident half of starts improved the next decision by 0.000049 over assigning them at random, but still lost 0.000660 against keeping the direct command. CX gained 0.000292 over random and lost 0.000002 against the direct command. [Search measurements](breadth.md) now give both references and count the unsearched half. Allocation can change at each probe time.
2. DF's probability error was 0.20434 versus 0.19783 for a constant estimated from the other starts of the same body. Reassigning its estimates between starts of the same age still increased error by 0.00119. There is useful local information despite poor calibration. We added [probability and forecast error tests](assessment-design.md) at the horizons each method learned, including matched reassignment and a separate body baseline.
3. The arm and tracker accounted for 32.0% and 23.0% of absolute reward differences in the common development histories. The four-motor drone supplied just 0.4%. CX scored 74.93% under the original weighting and 70.11% with equal weight per body. We retained the original endpoint and added both the weights and the sensitivity check to [the report](assessment.md).
4. The practice simulator uses a fixed sensor clock but draws its motor delay separately for each life. The [search protocol](breadth-design.md) now distinguishes these pooled delays from the two fixed conditions in the evaluation simulator.

These findings are from the development screen and independent code checks. The new comparisons are descriptive. No training schedule, nomination, measurement on disk or adoption rule changed.

## Can next-batch steering guide training?

An independent Codex review checked whether the earlier gradient program could reproduce the controller's actual experience before we used it for the [teaching experiment](teaching-design.md). With frozen parent 1240, batches of 24 lives and 64 events, the reviewer compared three objectives across layouts 4 × 2, 6 × 3 and 5 × 1. In all nine cases the reward and random generator state matched the original online training path exactly. The largest relative gradient error was 2.28 × 10⁻⁷.

The review changed the implementation and comparisons in five ways.

1. The earlier helper's total includes the explicit gap once. Subtract it before applying the 64-fold multiplier. The squared level error also teaches action differences. The three terms overlap in what they can teach.
2. All three checks found 129 coordinates with zero gradients. Differentiating a square root at zero can produce undefined derivatives even when the forward denominator includes an offset. We mask zero second moments before taking the square root. [Independent tests](../../lab/tests/test_loop_teaching.py) compare the forward step with clipped AdamW and the derivative with central differences, including unused coordinates.
3. Preserve the first neutral update and save the weights actually applied. There are 255 next-batch measurements in 256 steps. Replaying a saved sequence must reproduce every parameter. A separate retraining command repeats the optimizer and checks complete files.
4. Add a constant mean comparison. Shuffle the remaining weights only among the same layout slots so that changing the physical layout cannot explain a schedule difference by itself. Shuffling still changes the learning rate at which a weight appears.
5. The training sampler uses five challengers. Evaluation supplies six. Keep the last three independent references for the centered four-event target, assign half credit to ties and report common and own trajectories separately. Real control and held-out bodies decide whether a better prediction helped.

## Do predictions teach the same motor update as the simulator?

A separate Codex reviewer traced how to test the [local motor derivative](actor-design.md). An update through the entire branch would also alter the forecast or the continuation. We differentiate only the present command, leaving the original outgoing state and all subsequent parameters intact. Each query follows the stored one- or two-pass convention. The reviewer also recommended excluding the old 40 ms question, recording the gradient magnitudes and using a fresh batch for measuring the result.

The reviewer independently checked Amplified 1240, CX and DF in double precision on one off-study batch of 24 lives, layout 4 × 2, seed 98781139 and packet 24. Across the three files both physical and predicted derivatives matched symmetric numerical measurements at radius 10⁻⁶ within 1.46 × 10⁻¹¹. The ratio of predicted to true gradient length ranged from 0.224 to 2.295 on that batch. The [tests](../../lab/tests/test_loop_actor_credit.py) repeat the numerical check on a smaller network with both query patterns. These checks establish what the diagnostic measures. They do not tell us how well the prediction transfers.

## Can a short win be a long loss?

A separate reviewer simulated each of the seven opening actions for 32 events in two frozen Amplified models. The true 160 ms winner gained reward over the first four commands in both samples but lost reward on average over 1.28 s in those generated worlds. That motivated an [independent repeat in twelve training blocks](time-credit-design.md), [longer observations of the project-body interventions](lasting-design.md), and a [new training objective](temporal-design.md). An error at the original 160 ms horizon remains a forecast error whatever happens later.

## How should private computation get credit?

One reviewer proposed a direct [falsification test](depth-audit.md) for the derivative currently teaching when to spend a private update. Averaging over the possible sampled depths did little to resolve disagreement with measured outcomes. We retained the original experiment and added a [training comparison](depth-return-design.md) that changes only the way the model learns to make a depth decision.

An independent reviewer tested the implementation against three complete forced trajectories for every one of the first Metered model's 192 audit histories. The first implementation batched the three interventions as one large matrix product. A change in the reduction order of floating-point operations could grow to a motor discrepancy of 0.03047 on the 6 × 3 layout. We now run the branches separately with the original batch geometry and accumulate their sums in double precision before subtracting.

* With the fix, the reviewer reproduced all 15,264 later commands, rewards and update counts exactly on CPU. Over 384 local derivatives the largest error was 4.13 × 10⁻⁷, with no sign discrepancies.
* On four fresh training batches on the GPU with the same model, every one of 15,264 later commands, rewards, memory states and update counts matched a separate forced trajectory exactly. Run `"$gpu" -m lab.tests.test_loop_depth_learning` on CUDA to repeat this check. This tests the forward computation on the stated batches. A complete optimizer replay on another device could differ.
* Adjacent paired lives share the sampled time. Reassigned gives the recipient its donor's later charges as well as future rewards. The derivative of the current fee remains local. A gain over Reassigned can reflect skill at responding to prices.
* The temporal objective also uses separate physical continuations for all six candidate commands. Its training code checks the full unchanged branch against real rewards. A numerical test traces the influence of a duration weight through the next optimizer step to steering on an independent batch.

## Does longer training preserve adaptation?

Two independent contributors checked the [fixed files](duration-fixed-design.md) and [transfer to a second simulator](duration-transfer-design.md). The fixed-file test uses the same protected outcomes as the earlier viewer comparison. Serial and parallel checks agreed on all 110 off-study visits and guard inputs. Refactoring the shared comparison left the original archives and reports byte-identical. The transfer check replayed 384 off-study visits on the original schedule and 192 on the follow-up with earlier weights. Its protocol now states the sign-test convention used by the code. These checks cover protocol and implementation. They do not measure performance of the new weights.

The actual Long Mixed file failed the reversal test on ten of twelve groups. The [follow-up](frequency-design.md) records that result as a reason to test more frequent changes. We kept the first schedule, its disqualification and its replay separate from the new comparison, which uses fresh starts. The installed-file result measures uncertainty across starts only. The training comparisons vary both fitted weights and starts.

## What did control training change?

An independent audit of [failure events](stability-design.md) found a transposition in an exploratory analysis. The rows for three bodies had been interpreted as three controllers. Summing the simulator counts by named controller gives 379 for Short (Joint in the viewer), 371 for Long and 390 for Long Mixed on the first eight starts. The earlier claim of a 2.32-fold rise came from comparing different bodies. On 96 matched starts Long Mixed had 53 additional events relative to Long, or 0.092 per relevant visit with a paired interval of −0.075 to +0.260. The audit checks the raw body and delay totals. These archives can test event counts and average reward. They cannot establish time to first failure or the mechanism of forgetting.

An independent reviewer suggested comparing a brief freeze against both joint training and gradual release. An initial saturation check on 184,320 scalar outputs across eight fits found none above 0.95 in magnitude. The motor output still has room to change. The [warm-up design](warmup-design.md) records the data that informed the schedule, including the early loss of accuracy and its partial recovery during online practice.

The accelerator test replayed three 512-step prefixes. A full update matched the original joint checkpoint exactly. In the hard freeze all 101,511 protected values stayed identical to the physics checkpoint. Only the 129 motor weights and bias entries could change. Starting physics practice at step 513 preserved that identical prefix. The optimizer tests check clipping, moment initialization, release and interrupted training. The [project evaluator](warm-measurements.md) reproduced a temporary collection across different worker counts. A [second evaluator](warm-transfer-design.md) replayed two off-study tasks with two controllers and both motor delays exactly. These checks cover isolation of the training change and repeatability of measurement. They provide no evidence by themselves of a lasting benefit.

## Did the larger controllers get the same opportunities?

The independent reviewer ran one complete six-layout training cycle on CPU for fit 1244 with all five [rate and delivery conditions](refit-design.md). All 41 generated world tensors, prices and random draws for requests and arrivals matched per batch. The four wide variants began with identical weights and their updates diverged. This checks the CPU training design. It does not independently replay GPU optimization.

The reviewer checked the source hashes and call counts for the first 30 archived [reading schedules](cadence-design.md). A separate CPU loop used just the recurrent update, motor readout and physical step. Over eight off-study starts of 250 intervals for the shorter-width cartpole at zero delay and the wider wheel at 40 ms, all calls matched across six schedules. The largest discrepancy in eight measurements was 3.11 × 10⁻¹⁵. No weights changed. One genuine reporting error affected the mean count of failures over three traded schedules. Converting it to an integer dropped fractional expected counts. We now retain the fraction and test it. Rewards and all comparisons based on them were unaffected.

In the first six matched fits, the last 3,072 training updates improved the wider model's average training reward in every fit. A fresh CPU replay comparing steps 9,216 and 12,288 also found gains in all six fits at both widths. These checks argue against declaring training saturated. The reviewer noticed a decline in midpoint requests during longer visits and found a corresponding reversal in the width comparison inside the original simulator. The [continuation diagnostic](practice-length-design.md) preserves those six pairs and adds the two remaining pairs and the three changes to online training. It compares all original rewards and requests on a short and a continued run. The independent replay and the implementation in the repository agreed exactly on the first pair checked, fit 1244.

## Do longer visits and longer gradients test different things?

An independent reviewer tested the [cut treatment](exposure-design.md) on the frozen wide checkpoint 1244. Six layouts with 20 off-study worlds each ran for 256 physical steps, using seeds 61379200–61379205. Hashes of the physical states, network inputs and outputs, commands, rewards and requests matched exactly between the cut and full treatments. The reviewer differentiated the next eight rewards with respect to the previous hidden state, two commands, two rewards and a position. All 108 connections across the 18 boundaries were present in the full treatment and absent after the cut. In separate checks, stopping only paths through the physical world and stopping only paths through recurrent memory each changed the gradient substantially. Credit across time includes both the body and the network.

Before clipping, the median parameter gradient norm in this small probe was 1.71 with full credit and 0.624 with cuts. All six full batches and four cut batches exceeded 0.5. We added measurement of the actual per-update scale and frequency of global clipping to all three new training runs. A CPU check reproduces the weights through an interrupted and restarted run with this measurement enabled. All three continuations use a new training stream. The original two checkpoints remain untouched. This avoids repeating the original model's earliest batches in the short condition. The [full comparison](exposure.md) describes the effect under the existing clipping and request estimator. It cannot isolate neural memory as the cause.

A second check used the full training code, network width, batch sizes and all six layouts for six updates from parent 1244. It used the separate CPU stream 61751244. Both long schedules drew identical worlds, quotes, requests and delivery opportunities. The first forward measurements matched. Parameters then diverged. The short control received the same starting weights with its own physical draws. Resuming the cut treatment after three updates reproduced the uninterrupted final checkpoint byte for byte. The short and continued [diagnostic replays](practice-length-design.md) also reproduced the original twelve available files after introducing the shared continuation code.

## Can changing the length of practice accidentally change the problem?

An independent Codex review identified three important risks before the [lifetime study](lifetime-design.md).

1. Drawing a fresh body at every restart gives short visits 64 times as many distinct bodies as the longest visits. We now hold each body and its wiring fixed over 4,096 ticks. The reviewer also pointed out that resampling the initial angle changes the effective motor map even on bodies without rotation. Each restart restores that body's original angle. The position and internal controller state still reset together. A positive result could reflect recovery from new physical situations as well as recurrent memory.
2. A single initial drift over an entire long visit moves some targets outside the arena. On 9,216 independent diagnostic rows the reviewer found 12.23% of ticks outside the position bounds. Refreshing events every 64 ticks reduced this to 0.045%. Reflecting a drift component before it would cross the boundary changed 0.062% of row-blocks and eliminated observed overshoots. Every treatment uses the same exogenous path. This bounds positions without certifying physical reachability.
3. Scaling each short loss before backward changes the local derivative limit. Across three layouts and four consecutive blocks, the resulting gradients differed from a single trajectory with matching derivative cuts by 39–206% in relative norm. Accumulating each gradient at its normal scale and averaging at the end reduced relative error below four parts in ten million. Every reward and request agreed. The implementation uses this latter procedure.

The reviewer tested all twelve carried or reset fields, including force, pending commands, last delivered feedback and elapsed time. The battery included stale buffers filled with nonfinite values, reversals, reflected drift, independently propagated goals, unchanged random state and a check of the mean parameter gradient against a separate sum. We reran all five schedules after fixing orientation. A full-size [GPU check](../../lab/continual/loop/lifetime_check.py) then matched the ordinary PyTorch calculation exactly on the same off-study draws, including the final state and every parameter gradient across two layouts and a return to the first. A three-update interruption and recovery produced byte-identical exported weights and history.

The [tests](../../lab/tests/test_loop_lifetime.py) also cover schedule balance, separate random streams, interrupted fits, date-independent checkpoint identity, long-visit prefixes, command fingerprints and the training-run unit of analysis. A random controller first completed full-length visits under both delays on all eleven bodies using independent starts. Each 20-second prefix reproduced a separate visit. The [full evaluation](../../lab/continual/loop/lifetime_eval.py) repeats that check for every measured checkpoint.

## Does the older-memory test really start from the same world?

An independent reviewer tested the [history intervention](history-design.md) on 88 short examples spanning eleven bodies, both widths, both delays and two ages. Clearing the previous measurement, command and feedback as well as recurrent state changed the reconstructed state in all 44 later examples. We preserve those inputs and the elapsed interval. Using a forced request schedule would also advance the random generator differently. Each test copy instead inherits the original controller at the fork, including both random streams, then receives the chosen recurrent tensor. This leaves decisions free to change after the intervention.

The reviewer independently recorded and replayed the actual input tape for a delayed cart-and-pole visit with the wide network and an immediate arm visit with the smaller one. All 24 continuations across ages and memory conditions reproduced every reported score, incremental crash count, request rate and digest of actions and outcomes. Flipping one bit in the stored request schedule was detected. The implementation and 120 independent aggregation checks agreed. These off-study examples verify the calculation. Actual recent commands can reflect events older than 2.56 seconds, so the intervention isolates only one path by which old information can matter.

## Does carrying memory change the distribution of bodies?

The [companion design](continuity-design.md) crosses continuing the physical and packet history with retaining the recurrent tensor. An independent reviewer recommended three prespecified comparisons, the two main effects and exchanging state relative to short visits. All estimates use within-run differences. The review also identified two limits. Retaining the previous measurement can carry information across a memory clear. Exchanging state with another row at every boundary still allows information from an earlier block to return to the same body later.

The [tests](../../lab/tests/test_loop_continuity.py) check every carried field at three boundaries, verify the permutation has no self-donors and uses each donor once, and fill obsolete buffers with nonfinite values before the first block. The five conditions began with identical reward, call, statistic and gradient arrays. All subsequent assignments use the same preceding state buffers, before any recipient can write to them.

## Do eight rounds really match the live viewer?

An independent reviewer rebuilt the [endurance](endurance-design.md) scores from the viewer's `Experiment` object using previously recorded starts. All seven files matched on 4,000 controller frames across two consecutive rounds on four pairs. These covered delayed raw drone and cart and pole, with ordinary quad and arm. The reviewer recovered every frame's failure count, all five score fields and each trace digest. Fit 460 and Rank produced identical menus from independent pilots on all 500 frames checked. The design now states that the values match.

An independent calculation on test arrays also matched the block differences, quantiles, adjusted probabilities, restricted times to first failure and repeated-event counts. We clarified the sample size in the dashboard. Each comparison uses 1,344 paired visits across twelve groups of starts. All seven files together account for 9,408 visits. The test measures simulated behavior across eight rounds. It cannot separate physical state from memory, estimate retraining variation or establish inference speed.

## Does improving physical coverage require changing the network?

An independent reviewer tested the [new training experience](coverage-design.md) before the full runs. A separate numerical integrator on 25 off-study rows matched all five lags within 2.22 × 10⁻¹⁶ in double precision. Numerical motor derivatives at the current and following step matched within 1.14 × 10⁻¹¹. With a full interval of delay, the two commands receive the same immediate consequence label. Later rewards still give the earlier command a learning signal. That distinction matters for this training objective.

At fixed weights, carrying the state through four short windows exactly matched one 256-step trajectory with and without lag. The reviewer also compared paired draws across two groups and resumed shortened Lag and Focus jobs from disk. Both resumed checkpoints matched their uninterrupted equivalents byte for byte. Fresh versus Familiar changes a family of physical and measurement conditions, including visibility and what happens after contact. It cannot identify torque alone as the cause.

Additional independent checks covered the [reference policies](anchors-design.md), two development starts with Rank and Long Changing on all eleven bodies and the protected tests, and zero commands on synthetic small and large outside-simulator interfaces. Real study starts remained unused during these checks.

A split-run check also found that changing CPU thread count during resumption can change weights slightly. Coverage fixes the count at four, records it in the parent and training metadata of each continuation, and checks it on resumption. All 43 tests covering the new training schedule, native and external interfaces, references and adjacent duration and lifetime code passed before the registered jobs began.

## Does staying airborne imply good control?

An independent collaborator reproduced the latency failure in the pilot on two further groups of starts. A privileged reference aimed only at launch stayed airborne while missing the moving goal. That prompted [additional tests](flight-design.md) before the registered flights and a separate [blinded panel](blind-design.md). The task designer and the person implementing that evaluation used separate interfaces. The designer is withholding both test implementations until the model identities are frozen.

We matched the first 20 seconds and the full 60 seconds of the flight runner against the independent streaming runner at both delays on two development starts. Independent tests verified the hover script against constant launch thrust, counted failures and excluded exact recovery ticks. They also compared wire signs against measured torque. The blind scorer produced the same 4,000 applied motor vectors as the existing Rank and Fit 460 implementations on two public bodies and both delays. Reward differed by less than 2 × 10⁻¹⁵ from grouping the 20 ms samples. The shared controllers matched exactly. No sealed test was used for this software check.

## Do mechanism controls or behavior rehearsal add new runtime components?

Two independent implementation and test passes covered the [mechanical controls and retention term](refinement-design.md). The physical controls match draws for four windows, preserve signs and sensor order, and pass finite-difference motor checks across all five lags. The hanging-load equations also pass checks on momentum and work. A separate 80-row test recorded finite gradients through four windows including contact and relaunch. Twin changes the fall condition as well as the coupling. Swing has no separate payload collision.

The retention tests compared every input packet, the sampled call schedule, frozen and moving gradients, optimizer continuation, and the next random draw. The parent is copied before resuming the student. A full trainer restart in the middle of the varied curriculum gave byte-identical exported weights and history on a reduced example. A reference identical to the student leaves the gradient unchanged. Once they diverge the penalty can also affect earlier student physics and requests. Histories that the student never sees remain unprotected. The exported weights contain only the original four arrays and the recipe and history.

Two further checks compared the extended scorers against the original code on synthetic inputs. Both native and flight archives were byte-identical. All 24 synthetic transfer records reproduced their manifest, summary and rendered report digests exactly. A synthetic controller and zero commands matched at both delays through the 20-second prefix of 60-second flights. On separate development starts, 16 Acrobot and Cheetah visits plus exact replays agreed on initial readings, actions and results. The combined suite covered 63 tests including the sealed panel on a dummy interface, with no visibility into the new tasks.

The paired analysis tests caught two mistakes before the follow-up ran. The panel total initially omitted the new safety-only reference from its count. The implementation and commitment include all 19 entries. Selecting several bodies and the reward column in the same NumPy indexing operation also moved the body axis before the fit axis. The test rejected the resulting block shape. Selecting along an explicit axis now keeps the independent fit first. There is a dedicated check that a large average gain cannot hide a single previous body crossing the retention margin.

## Does the held-out comparison preserve the identity of every controller?

An independent review found two gaps before opening the test bodies. Verifying Fit 460’s parameters alone left its calibration, policy type and other settings mutable. The evaluator now locks those settings and rejects each tested mutation. The reviewer compared a stateful dummy with the public reference and matched the full 1,000 applied simulation ticks at each delay for both older controller paths. The review also found that the follow-up needed zero-command measurements on the four extra native bodies. They are now included in the eleven-body follow-up. The original seven-body control remains unchanged. Every hidden visit also checks its sensor and motor sizes. The flight table separates the seconds exposed to failure from those used to measure target distance.

The combined study suite passed 71 tests. Seven navigation and display checks passed using a temporary dummy input separate from the evidence directory. Real scores are published only after the full experiments.

## Do flight updates erase ordinary skills?

One reviewer implemented a [branch test](practice-order.md). The reference trajectory matched the original training code on small independent draws. Each fork carries the weights, optimizer moments and schedule position. Both orders see the same training draws and share an evaluation panel outside those draws. All six tests passed with the training environment. The full four-parent archive then reproduced exactly.

Of the nine branch points where four ordinary updates improved ordinary reward, six lost the entire gain after four flight updates. In the other direction, ordinary practice erased one of the seven observed flight gains. Selecting the branches because they had just improved makes these counts vulnerable to regression to the mean. Our first interpretation gave them too much weight.

The independent collaborator suggested inspecting each optimizer position. We recomputed the changes from the original archive. Starting with flight, ordinary reward dropped .04530 at step zero. Starting with ordinary practice, it dropped .02578. The corresponding changes averaged +.00060 and +.00053 over the three later positions. Flight following ordinary updates still averaged −.00533 at those positions, with a descriptive standard deviation of .01191. These observations identify an unusually large change at the start. They do not establish which part of restarting training caused it.

## Can a fall teach the network anything?

A second reviewer traced the command derivative through the observations that persist between impact and relaunch. The [recovery design](recovery-design.md) separates that smooth path from jumps in the time of impact. The reviewer implemented six audit tests, including a complete replay of 320 off-study trajectories. All passed. Validation and reporting also work in the environment without Torch. The official audit includes the local derivative, the reward from a larger change to the command and the effect of holding the contact sequence fixed. The last of those checks is a diagnostic only.

## Do the practice schedules see the same worlds?

An independent reviewer replayed the schedules at small width. With fixed weights the prescribed trajectories matched. The relative gradient difference for the matched calculation was about 1.1 × 10⁻⁷. The reviewer also checked the eight adjusted tests, including a tie and a case that missed the flight margin at just one delay.

The full-width check uncovered a complication. At fixed weights we split 80 rows into two groups of 40. The generated examples, initial weights and first commands matched. In single precision, 17 of 81,920 active contact checks differed. That changed 11 of 40,960 fall indicators across five of 160 lives. The largest relative difference in the sum of the flight and ordinary gradients over eight pairs was 22.8%. The mean reward difference was only +.000210. Repeating the dynamics in double precision with the original single-precision draws removed all the contact differences. The maximum relative gradient difference fell to 1.65 × 10⁻⁷. A separate fixed-weight comparison of Split and Blended at the same batch dimensions reproduced all 81,920 issued command intervals across the two practice types.

These are checks of one machine, draw stream and checkpoint. The large change in one gradient is a reason to include [Split](batching-design.md) before testing Blended. It does not show how much a trained policy will change. The [numerical audit](../../lab/continual/loop/batch_precision.py) can be rerun without fitting a model.

## Did the motor check change the drive?

A second implementation replayed a width-128 network on eight development starts, with both delays and all 500 commands. At the two delays the packet recorder, the ordinary stream and an independent reconstruction agreed on all the parent's commands and all the continuation's commands. The [rover tests](../../lab/tests/test_loop_rover_history.py) also cover wraparound in heading, the exact .95 threshold, and the final command still waiting for the motors. The passive counter used for all eleven bodies matched the separate rover implementation on reward, saturation and power. Thirteen focused tests passed.

## Did the adaptation test change what the controller can see?

An independent reviewer tested the six [training changes](changing-design.md) before the runs. The added reversals preserve the original impulses and queued commands. A new offset changes the reward calculation and leaves the observation map unchanged. The fixed and changing offsets gave the same trajectories before the redraw. No seeds collided among the twelve streams of 1,024 positions in the additional generator.

At fixed weights on a separate synthetic draw, Quiet and Lag gave identical packets, commands, rewards, state and random draws. Removing the flight auxiliary objective changed the flight gradient while the gradients on the ordinary window matched. This disables several kinds of supervision at once. The result cannot isolate a single prediction target. The reviewer independently checked the registered sign test and its block boundaries, all 162 reset contrasts and the rover decomposition on artificial inputs. We clarified the offset seeding convention and included all six rover metrics by delay.

## Can we change the training hardware and still compare the results?

The [device amendment](device-design.md) separates the earlier physical training from the GPU follow-ups. An independent implementation review checked the source identity in the ordinary, flight, extra adaptation and second simulator paths. It found no routes from the device or training data into the deployed controller. The collaborator also reviewed the captured world generation, continuity, paired updates and the random tapes.

A reviewer recommended checking the optimizer saved in each continuation. We now reject a different execution setting, missing parameters, incompatible moment shapes, nonfinite moments or a saved AdamW step inconsistent with the inference snapshot. The GPU tests compare eager and captured objectives, gradients, optimizer moments, parent penalties, split batches and paired schedules. With the actual Lag schedule and width, the first 16 updates matched eager training exactly. Resuming at 16 reproduced the uninterrupted file at update 64 byte for byte.

For the repeated historical tests, several independently seeded visits can share a controller call while retaining a separate physical state, clock, noise and motor queue. We also batch the existing generated world operations. Every element of all five stored arrays matched the original serial execution byte for byte on the eight starts for the original parent in block 1240 and the eight for CPU Lag in block 1247. The main and transfer simulators did not change.

The full eight-start archive for block 1240 also replayed exactly across all seven original methods. The second reviewer checked the fixed-weight group comparisons, GPU control pairing, and record of clipping limits. We retained the original equal-rate comparisons and added two rate controls and 24-start adaptation checks before training the wider batches. Tests verify the learning-rate ratios, paired budgets, first-eight sensitivity, separate tracker and goal windows, source-file matches and clipping history across a restart. The gradient tests cover resampling whole groups, including the case where a group is drawn twice.

## Keeping repeated measurements tractable

We checked [NVIDIA's process sharing](https://docs.nvidia.com/deploy/mps/latest/quick-start.html) on the same GPU using a private pipe directory. This is a way of scheduling independent jobs on one machine. Each still owns its model, optimizer and random state. Under concurrent work, a development test on one 4×2 layout took about 60 seconds with one client and 96 seconds with two completing the same work apiece. The three updates had identical digests for all three clients. In a separate check at the actual training dimensions, the first 128 GPU Lag updates and the first 12 short lifetime updates at fit 1240 produced byte-identical checkpoint files with and without process sharing. These are spot checks. They do not guarantee identical results on other hardware.

We also tried hoisting actions' independent inputs out of the simulation loop. The trial matched 95 fields per update, including gradients, physical and neural state, parameters and optimizer moments. It saved about 5–8% on this layout. A separate attempt at reusing temporary CPU arrays varied from essentially unchanged to about 5% faster across the two widths. Neither experimental rewrite is used to generate the published controls.

A further review found that a resumed run could silently lose the individual clipping measurements from an earlier segment. Continuation now checks each file against the original step count, limit and logged averages before updating any weight. We checked all eight existing Lag segments and 32 Extended segments for fit 1240. The comparison now averages both delays within each start before pairing and reports both successive doublings along the 16,384-update trajectory. Tests also reject an invalid resampling group size and check duplicated group draws.

## Do more consistent gradients improve an action?

A collaborator tested the Long Changing parent, fit 1240. On one draw stream, shortening the gradient path from 64 ticks to eight increased the estimated fraction of gradient energy shared across different groups from **2.74% to 14.16%**. That is a more consistent signal. On fresh simulated groups it gave a much less useful direction. The [separate gradient study](gradient-share.md) uses other slots and a different stream.

The collaborator supplied four [directions](lookback/dirs-look.npz) and [signed trial results](lookback/fd-look-001.npz). We [replayed](../../lab/continual/loop/lookback.py) all 64 parent windows and 512 perturbed windows with our own simulator. Every raw parent reward and every paired change matched bit for bit. These are **one-step probes at a single set of weights**. We checked the rewards, not the original gradient fitting process or their extra fall counter.

| Gradient path | Forward change | Reverse change | Half-difference | Half-sum |
| --- | ---: | ---: | ---: | ---: |
| 64 ticks | −0.00592 ± 0.00467 | −0.06172 ± 0.00265 | +0.02790 ± 0.00229 | −0.03382 ± 0.00303 |
| 16 ticks | −0.00264 ± 0.00379 | −0.04714 ± 0.00308 | +0.02225 ± 0.00146 | −0.02489 ± 0.00313 |
| 8 ticks | −0.02068 ± 0.00373 | −0.03111 ± 0.00255 | +0.00522 ± 0.00156 | −0.02590 ± 0.00279 |
| 64 ticks, decay 0.964 per tick | −0.00204 ± 0.00432 | −0.05766 ± 0.00272 | +0.02781 ± 0.00234 | −0.02985 ± 0.00274 |

Values are changes in raw reward with standard errors across 16 independent groups. Average the four consecutive windows within each group first. Both signs can lose reward. The half-difference measures the benefit of choosing one sign over the other, divided by two. Adding the half-sum gives the actual forward change. All four forward estimates are negative at this step size. The 64-tick half-difference exceeds the eight-tick one by 0.02268 ± 0.00154. The 64-tick decay variant changes it by only −0.00009 ± 0.00121.

For the directions, use Lag settings, 80 rows, 8 sensors, 2 motors, no auxiliary loss, and control plus reading cost. The collaborator used windows 16n through 16n+3 for n from 0 to 23 in stream 7700005. Divide each parameter's window gradients by its root mean square across windows plus 1e−8, average them, and normalize that vector to unit root mean square. These are raw locally bounded gradients before global clipping. There is no momentum, weight decay or Adam bias correction. The replay stream is 7700009 with n from 0 to 15. Each sign starts from the same parent with a root mean square change of 0.001 per parameter. Forward subtracts the loss direction. Each copy carries its own state over four windows on identical external draws. Subtract the baseline per life before averaging. A change to the actual training rate need not give the same result.

The collaborator also reported that adding an estimate of missed crash gradients did not improve this directional measure at the parent, and that averaging the last two, four or eight Lag snapshots gave no clear improvement on 24 development starts. We verified the supplied archive fingerprints for these follow-ups. We did not independently repeat those studies or use them to change a controller. The practical consequence was to retain the full 64-tick gradient and compare the [same lower learning rate across three batch sizes](device-design.md).

## Can independent training runs share a GPU batch?

The [lifetime comparison](lifetime-design.md) trains across 64 successive windows in each update. We packed independent worlds only after drawing their events, kept every matrix multiply at its original shape, and measured the loss separately for each network. Taking one average over networks before backpropagation would change which gradients reach the local bounds. The [grouped trainer](../../lab/continual/loop/lifetime_group.py) instead passes a derivative of one for each loss and clips each model independently.

A four-controller pilot at width 256 on a four-sensor, two-motor layout matched the serial computations byte for byte for two updates of 64 windows. Checks included the draws, physical and neural states, reading requests, gradients, weights and optimizer moments. One warmed update took about 61 ms per fit per window together, compared with about 161 ms separately. This **2.66-fold throughput estimate** includes sampling and trace recording, excludes validation and the optimizer step, and comes from a single timed update on that layout.

In the production code, a trial with an artificially small memory allowance stopped when allocating the optimizer. We raised the test allowance and compared the first twelve updates of three independent short-life runs, covering all four layouts. All three saved files matched the original serial checkpoints byte for byte. A separate four-update test deliberately interrupted two Exchange fits at different points. Every saved file and the final optimizer states matched serial training. The [checks](reproduce.md) run in temporary directories. They test these configurations on this machine and do not establish numerical equivalence across devices.

A [second implementation](../../lab/continual/loop/coverage_group.py) groups independent physical continuations. A three-model pilot matched the original GPU Lag procedure at 80 lives per controller over a complete cycle of 16 updates, including the sampled tensors, physical trajectories, requests, gradients, clipping, carried state, weights and optimizer moments. The final weights and moments also matched after 16 additional timed updates. The mean per fit and update fell from 134 ms to 63 ms on this short trial, including sampling and the optimizer. As a separate check, two production runs matched the first 128 saved Lag updates for fits 1240 and 1241, including the per-update clipping record for fit 1240. The lifetime runner also matched the first twelve updates of the 10.24-second treatment for all three reference fits after the two trainers started sharing checkpoint code.

One small CPU test showed why similar scores alone are insufficient. With eight lives and width eight, 12 of 512 raw gradient values differed by up to 2.91 × 10⁻¹¹ on the first update despite identical reported scores. The grouped physical path rejects batch sizes that are not multiples of 16. The tests compared 16 and 80 lives at reduced width. The actual training schedule uses 80. These checks cover specific combinations of operations, sizes and hardware.

We also profiled a faster CPU multiplication for the wide quadcopter controller. Combining lives in one large multiplication changed 544 of 1,216 synthetic rows. A more complex version that reused parts of each multiplication reduced the time of a synthetic controller update by about 12% while preserving the tested bits, but relied on how one installation of the matrix library groups its additions. We kept the original per-life calculation for all official visits.

During a Preserve restart check two frozen references were evaluated in separate captured computations. This exhausted device memory while other studies were running. No study files were written. We kept each student paired with its own frozen parent, grouped their calls, reduced the retention penalty separately per controller and released completed captures before recovery. The corrected test trained three independent reference files through step 32. We interrupted one copy after 16 updates, let the other two catch up separately and then resumed all three together. Both sets of checkpoints and the final optimizer states matched the three uninterrupted runs exactly.

## Do the two flight schedules share the right starting point?

An independent reviewer followed the [flight replication](flight-budget-design.md) from the parent hashes to the test statistic. Both continuations start at the same parent within each pair. The longer run has a different rate at a given update as well as more experience. The 4,096th update on the longer schedule is a useful diagnostic but cannot isolate the rate effect throughout training. Fresh measurements arrive every 40 ms during testing. The reviewer asked for crash and survival counts separately by motor delay, which we added. The original observation came from one training seed and is excluded from all eight independent differences.

The other study recomputed the 24 development comparisons, confirmed the direction in all 24, and corrected its expectation that further practice would make the rover deteriorate again. It suggested [a separate test of changing motor effects during long runs](long-wiring-design.md). This is a question about the distribution of practice. Both controller files use the same recurrent weights across sensors, motors and time within a run.

## Did the motor reversal change the pair before ten seconds?

The [long pilot](long-wiring-design.md) uses the same continuing schedule as the 16,384-update file. A reviewer checked the draws, optimizer, decay, matched parent and timing of the intervention. A delayed command already in the cable when the signs change is reversed as it reaches the motors. Later commands are kept in the queue in their original coordinates. The controller receives no announcement. An independent test matched unswitched flight rewards and the full 1,000-tick crash history against the standard flight collector at both delays.

The review identified a weakness in checking only 80 ms average rewards before the switch. Different 40 ms receipts can have equal means. During measurement and replay we now also require the two raw receipts per cycle to match in the two histories. We check the pre-switch command digest independently against the streaming controller. A synthetic test caught a reduction that put bodies on the first axis when selecting the ten previous bodies. The corrected calculation pairs within each start before sampling. Separate tests now vary each start and the effects by delay, and reject duplicate archive fields.

## Can we accelerate the full-length check without changing a trajectory?

On the 399,880-parameter network, many matrix inputs share a sensor average or a motor average. The [optional CPU evaluator](../../lab/continual/loop/fast_projection.py) reuses the partial sums only where those input bits coincide within a life. It never pools across lives. The order of the original floating-point operations matters. We matched the local matrix kernel's vector lanes, split accumulators and reduction boundaries. This implementation applies to the specific host. The original, independently runnable NumPy path remains the default.

A short paired pilot across all eleven bodies and eight synthetic lives with a 40 ms motor delay reduced summed CPU time per interval from 117.12 to 81.72 ms, about 1.43 times the throughput. The zero-delay check was shorter on the quadcopter. The stress check compared raw and biased outputs for 14,745,600 scalar positions across all seven layouts, batch sizes one through eight and four input distributions, including signed zeros. Independent tests also matched commands, calls, scores and hashes on both delays. A wrong product stops before a visit starts. This evidence is specific to the tests. Each use rechecks the actual file and the independently replayed prefix.

## What happened when the training device filled up?

A serial worker completed its eight schedules for 1241 and four schedules for 1242 while sharing the card with five other workers. It then ran out of device memory during the first capture for Gentle in 1242. We reloaded and validated all four finished 1242 files. Gentle had no saved training step. Extended, Preserve and Varied had not started for that run.

The serial trainers now use the same end-of-run cleanup as the grouped workers. We finish pending work, collect references to unused computations and release cached device allocations between independent fits. The optimization path and checkpoints are unchanged. We also leave more space for the desktop and other applications. A group of 53 CPU tests covering training, grouped execution and restoration passed after this change.

## Can the offline scorer do less bookkeeping without changing decisions?

For fixed schedules, the [offline clock](../../lab/continual/loop/rhythm.py) can draw one block of motor noise from each life's original generator. It skips two unused display summaries of the readout and avoids copying the full recurrent tensor when all lives get fresh readings. The live clock is unchanged. Tests check identical motor samples, generator states, issued actions, full neural state, calls and feedback under full, mixed and requested schedules.

The [grouped guards](../../lab/continual/loop/guard_groups.py) advance several experimental conditions in the same call. Each starts its own copy of the world and network state. The truthful reversal is still simulated independently in both places where the comparison needs it. On the already recorded Lag checkpoint for 1240, we reran all stress conditions, eleven native bodies, both delays and both 60-second flights per start. All 49,952 stored values, including each flight crash flag, matched byte for byte. The check used about 80 CPU seconds on the study machine.

An independent reviewer also found a second place where the [additional starts](../../lab/continual/loop/change_starts.py) could use the existing grouped simulator. Measurement groups eight hidden-goal histories per family. Replay still recreates every world one at a time and compares the digest over all 1,000 scores. The Tracker forks remain separate. The first off-study checks compared full commands and sensor records on the outside rows of an unsorted eight-life batch. The reviewer stopped further probes at the CPU temperature limit.

For the long visits, the first two networks trained for 1240 were measured with ordinary NumPy. Their entire 655.36-second visits replayed exactly with the checked projection on both delays and all eleven bodies. We checked every stored prefix, every requested reading and each digest over commands and rewards. The longer runs keep the NumPy prefix test and a separate complete replay. A computer without this acceleration can reproduce every outcome using the [reference commands](reproduce.md).

## Do full visits survive device arithmetic?

The large observation layout makes the single 776 to 512 projection dominate parts of the long test. An independent prototype implemented the original order of additions and fused multiplications on the study GPU. A synthetic check across eight batch sizes and four input families matched all 11,206,656 output values before and after the bias. With eight active lives the median projection time including both transfers fell from 17.52 to 3.19 ms in a short comparison. Whole visits also include body physics, readings and control. Those timings are specific to concurrent work on this machine.

A second reviewer checked output coverage, both accumulation orders, single-process ownership and cleanup. The reviewer pointed out that replaying twice through an identical backend could preserve an error. We therefore also reran both 655.36-second Quad visits of the 64-tick 1240 continuation against the archive originally measured in ordinary NumPy. Both delays matched bit for bit at all seven prefixes, across the full reading schedules and on the complete command and reward digests. This is a check on those files. Every accelerated model still has to pass its own weight and batch checks and a fresh 20-second NumPy visit. Each device worker starts in a fresh process. The default [replay commands](reproduce.md) keep using the reference implementation.

## Can selection demonstrate a single learned controller?

An independent reviewer inspected the grouped and continuous training windows, motor signs, motor delays and layout counts. Both continuations leave the inference code alone. A boundary preserves the queued **raw command** and applies the new sign when that command arrives. The ordinary controller keeps its temporary state without receiving a flag. Because ordinary layouts move between update seeds, the comparison preserves their multiplicities but can change the particular worlds. Offsets in neighboring windows share one eligibility draw. A partial reversal changes the marginal number of flips per motor. These limits are now explicit in the [selection rules](demo-design.md).

The reviewer found that missing action timestamps could have passed validation alongside differing true scores. The audit now rejects any score change in a window before a differing motor command. The reviewer retested this using previously seen starts and also confirmed the checks for unselected rehearsal files and an incorrect Git revision. Freezing requires the actual commit and unchanged training and measurement inputs. The receipt specifies the price, packet cadence, noise, elapsed time and feedback. The rate is fixed to show the controller's response to feedback, leaving learned computation timing as a separate question.

An independent implementation compared the two feedback histories against the existing hidden-goal evaluator and the live controller. It checked the full 500 commands, 1,000 tick scores, first differing observations, repeated truthful copies and restart. Two separate GPU tests compared captured and eager training across a report boundary, including per-motor signs. Small training fixtures and full endpoint replay check different claims. Neither establishes identical retraining on different hardware.

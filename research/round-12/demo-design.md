# Which single controller could we show someone?

[Goal practice](frequency-fixed.md) · [Flight replication](flight-budget-design.md) · [Reversing motors](long-wiring-design.md) · [Hidden bodies](blind-design.md)

Our immediate goal is a demonstration of **one network** moving different bodies and changing its actions when the reward changes. Long Changing, fit 1240, has already passed its own fixed-file check. It is the reference and the fallback. A separate well trained pilot can make an interesting flight example, but that does not make the goal controller a good pilot. The live default, previous studies, their thresholds and their candidates remain unchanged.

This is a product choice, made after seeing the favorably scored Long Changing file and early results from longer flight practice. It is not a new test of which training method is generally best. The following rules were written before training the additional pilots and before using the fresh demonstration starts.

## A bounded training decision

The original 16,384-update treatment teaches both types of motor changes. Flight experience persists for four windows, while ordinary worlds, bodies and memories restart after 64 steps (2.56 simulated seconds). An outside collaborator suggested testing what happens when those other histories can also get old. A periodic memory wipe restored some rover behavior and broke flight in their development probes. We will not put one in the controller.

1. Use the existing [Both changes pilot](long-wiring-design.md) and two additional continuations of the same Long Changing file. All three have the same number of updates, batch size, loss, optimizer, rate schedule and controller. Alternate four flight windows and four ordinary windows. In both new continuations visit each of the eight original ordinary layouts four times in succession, preserving multiplicities over 64 updates. One continuation only changes the order. The other also keeps each ordinary life for the four windows. This extra control addresses the possibility that consecutive practice on a layout matters on its own.
2. In the persistent condition keep the same body, commands in flight, sensors, motor orientation, recurrent state, price and evolving goal. Use fresh disturbances and internal event times. Continue the hidden reward offset until its next change. Draw its 60% eligibility once per life to avoid raising the prevalence with age. Changes are therefore correlated across windows. Reflect outward drift if needed to keep the target in range. Cut gradient history at each 64-step boundary. This changes experience and the number of distinct bodies, without extending the gradient horizon. The flight schedule is unchanged.
3. Choose one of these three treatments on development starts only, using the rule below. Run the chosen recipe for 65,536 updates starting from each of the first **four** Long Changing parents, 1240–1243. Stretch the cosine once from 0.0004. Do not initialize from a selected pilot, choose an intermediate file, or change width. The earlier parent training already ran from random initialization. These runs test spending more compute on physical practice.
4. Keep every endpoint. Resume a failed process from its last complete optimizer record and verify the source, seed, settings and step. If a hardware limit prevents completion, publish the effective budget and mark the comparison incomplete. No substitution of another training seed.

## How to choose the file

Use only the 24 familiar development starts **1280000–1280023**. Give each controller and its controls identical initial conditions. Use the ordinary live recurrent policy, issuing a motor vector every 40 ms. Measure all eleven native bodies at 0 and 40 ms motor delay, plus four hidden goal changes with current and previous feedback and the unseen tracker motor reversal, both at their original zero added delay. Keep every failure. Each score is a mean over starts, and over the two delays when both apply.

Use the same criteria for all three pilots and the four longer continuations. Compare with the **same fixed** Long Changing 1240 reference throughout. In each category below take the smallest difference from a requested floor, so a good average cannot cover a specific failure.

- **Other bodies.** On each of rover, tracker, polar and tanks, retain the reference's full 20-second reward within 0.05. Also retain its mean over the ten non-planar-flight bodies within 0.05.
- **Feedback.** Retain mean last-ten-second reward on the four changed goals within 0.05 of the reference. On the slider alone reach at least +0.50 with current feedback and beat stale feedback by at least 0.50.
- **Tracker.** In the first two seconds after the reversal, reach at least 80% of the unchanged tracker's reward during those two seconds. Require the latter to be at least +0.50. This measures early recovery, not the exact time at which it occurred.
- **Flight.** For each delay separately reach mean reward of +0.50 and at least 50% crash-free flights over the full 20 seconds.

Select the training recipe by maximizing the **worst** of these four margins, including flight. Break exact ties by mean flight reward, then by listed order (original, reordered, persistent). This is an offline decision about how to use the training budget. It never selects actions.

For the demonstration, admit only pilot and longer files satisfying the other-body and feedback floors. Rank those files by the same rule, with ties going to earlier entries (pilots as above, then increasing training seed). If none qualify, retain Long Changing 1240. Lock **one** file by SHA-256, with its exact runtime settings, the selection scores and the software revision, before scoring it on fresh starts or opening the independently designed bodies. No switching after that lock. Report the two extra capabilities, tracker recovery and flight, separately. Neither can compensate for losing the core demonstration.

## An honest rehearsal

Use **1510000–1510095** for the locked file and the fixed reference. Restore the initial state for each visit and replay the measurements independently. Report the scores above, event counts, both motor delays, and the number of starts where current feedback actually beats stale feedback after the change. Use paired resampling of the 96 starts for uncertainty on the reward difference, with 20,000 draws and NumPy default_rng seeded at 1510096. This interval describes one file. It cannot measure variation over training runs.

To call the core demonstration ready, require the other-body and feedback floors again, a positive lower 95% limit for the slider advantage, at least 72 of 96 paired wins on the slider, and positive 20-second reward on at least 72 of 96 starts at **each** motor delay on each of rover and polar. Verify matching histories up to the intervention and check the timing of the first changed feedback and command. A truthful twin and a restart should reproduce the same actions. If the file misses a requirement, label it a research preview and name the failure. Show weak results too. Example seeds do not determine the selection.

Evaluate this fixed file on the same starts as the [two hidden tasks](blind-design.md), separately from the original 19-entry panel. Use a distinct receipt committed before opening them, identical controls and the same replay rules. This is exploratory. The original four comparisons, choice of Lag and error control stay intact. The hidden tasks cannot select the demonstration or rescue a failed check.

No body names, timing flags for changes, hand-coded reflexes, forced forgetting, model switching or privileged simulator state enter the network. A positive result would show that feedback and temporary state can change behavior with frozen weights. It would leave lifelong learning, general planning and real robots open.

## Amendment before scoring or training the pilots

At 20:21 UTC on December 25 the independent reviewer identified a missing skill. The tracker can recover from a reversal even when the network has lost that ability on other bodies. We checked their observation using the Python simulator on the first eight familiar starts, at zero added delay. We reversed only the first motor at 10 seconds. These were previously trained files from the flight budget experiment. No pilot from the selection above had been trained or scored.

| Body and starting network | Earlier file after one reversal | After 16,384 flight updates, unchanged | After 16,384 flight updates, one reversed |
| --- | ---: | ---: | ---: |
| Polar 1240 | +0.852 | +0.718 | −0.184 |
| Tanks 1240 | +0.442 | +0.792 | −0.141 |
| Tracker 1240 | +0.902 | +0.892 | +0.789 |
| Polar 1241 | +0.920 | +0.966 | −0.062 |
| Tanks 1241 | +0.714 | +0.782 | −0.502 |
| Tracker 1241 | +0.883 | +0.919 | +0.641 |

Each number is mean reward over seconds 10–20. The original controller can struggle too. These are development observations with eight starts. They motivated the following **additional checks** before our first new pilot, without changing any registered research panel.

- For polar, tanks and rover, repeat each development and rehearsal visit twice more at zero delay. After ten seconds reverse one motor, once for each of the two motor wires. Compare the final ten seconds averaged across both possibilities and all starts. Preserve each body's score within 0.10 of the fixed reference under the same change. Add all three differences to the other-body floor used in selecting the training recipe, admitting files and grading the rehearsal. Also show the two wire results separately. The motor mapping is hidden from the controller.
- Only if all three pilots miss at least one of these single-motor floors, make one adjustment in the 65,536-update runs. At every motor reversal in the chosen training recipe, reverse all motors with probability one half. Otherwise reverse one motor chosen uniformly. Keep the event times and rates, any existing disturbances and queue, and the original architecture. A one-motor body has the same reversal under either draw. The scope of the change is set in the training data. No intervention occurs when running the model. Report this decision explicitly, since any subsequent improvement would combine more updates and different experience.
- Use only the development observations to apply that rule. A failure during the fresh rehearsal cannot lead to a new run or different selection. This is the last change to the choice criteria.

## Reading the result

The reordering control preserves the number of examples of every layout. Because a world is drawn from its update seed and layout, a layout moved to a new update can receive a different individual world. The reordered and persistent schedules use the same ordering. A mixed reversal would also reduce each individual motor's chance of changing during an event from 100% to 75% for two motors or about 67% for three. These are limits on attributing a gain to a single cause.

The demonstration fixes the reading rate. It does not test the network's ability to decide how much computation to spend. The simulator adds no hint about which wire was changed. When the hidden target moves, only the feedback delivered to the comparison copy refers to the previous goal. We check the intervening packets independently, including a restart where both copies receive the actual feedback. The simulation timestamps are separate from computer execution time.

### When the best overall pilot misses a motor floor

Before scoring the first pilot, the reviewer pointed out that another pilot could clear all three single-motor floors while the chosen recipe misses one. In this case the registered rule keeps full reversals. The conditional adjustment tests a shortcoming shared by every training schedule. It introduces a new distribution of sign changes whose benefit we have not established. We kept the conservative trigger. This could leave the longer runs with a weak starting recipe for individual reversals. The separate admission rule still excludes any longer file that fails a single-motor floor. We report all three margins for every pilot so the reader can see whether the distinction mattered.

### Can an ineligible pilot win the training budget?

Yes. The reviewer raised this case at 20:58 UTC, after the original pilot had missed the floors and before scoring either alternative. We kept both registered rules. A pilot that already preserves the core skills remains available for final selection even if a different schedule gets the four long runs. The budget explores which schedule comes closest across all four skills. This can spend training on a schedule that never recovers the core skills and leave a promising one unscaled. We cannot infer how that other schedule would have improved with more practice. We will report which pilots were eligible alongside the recipe choice.

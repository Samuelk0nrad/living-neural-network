# Which changes in experience teach the same network to adapt?

[Motivation](motor-memory-design.md) · [Earlier training](coverage-design.md) · [Research](research.md) · [Intervention](wiring-reset-design.md)

Our collaborator found a large loss in the first two seconds after reversing both tracker motors on six previous training runs. We reproduced the paired differences. Hidden goal changes also looked harder after carrying memory through longer physical practice. A new 60 ms delay showed a different pattern. One possibility is that the network learned that the hidden properties of a body remain constant for a long time. A competing possibility is interference from the loss for predicting what happens next. We will test the training experience and that loss separately.

Before this design the collaborator proposed the motor changes and forecast comparison and began pilots using one fit and previously used starts. We added two matched training distributions for hidden goals. These new trials use fresh evaluation starts, with the same twelve training parents and the same underlying practice draws as Lag. The same people have observed earlier experiments. This is a focused follow-up, separate from the sealed study.

## Six continuations from Long Changing

Use the full Lag schedule. Keep the 101,640 parameters, the initial weights in each fit, 1,024 optimizer updates, batch size 80, 64 intervals per update, every optimizer setting, the streams of world draws, the goal changes visible to the sensors and the ordinary practice layouts. Continue for four windows with the same recurrent and physical state on the flight rigs. Practice on ordinary generated worlds on the other four updates in each cycle. No method receives a change flag. The learner uses the ordinary packet of observations, prior commands, time, feedback and random draws. All changes below affect only training.

| Method | Change relative to Lag |
|---|---|
| Rewire | At each of the three internal flight window boundaries independently reverse both motor signs in 15% of rows. Apply the new sign even to a queued raw command. Multiple reversals can cancel. |
| Flips | In ordinary worlds without an existing reversal, add one with probability .255. Draw its time uniformly between 25% and 70% of the window, rounding down to an interval. Keep all original impulses and add none. |
| Both changes | Apply both treatments with exactly their individual random draws. |
| Quiet | Give the entire auxiliary loss zero weight in the flight windows only. Keep the original loss on ordinary worlds. This removes supervision of alternatives, uncertainty and win targets along with the forecasts. It cannot isolate any one of them. |
| Fixed offset | For 60% of the flight lives, privately offset the rewarded location relative to the measured target. Draw each component uniformly within ±25% of the corresponding half-extent. Keep that offset for all four windows. |
| New offset | Begin with the same offsets as Fixed offset. For the selected lives, draw a new independent offset at one uniformly chosen internal boundary. The marginal distribution stays the same in each window. |

Ordinary worlds already reverse with probability .12 × .5 = .06 and give a simultaneous velocity impulse. The Flips recipe raises the total probability to .2997. A first pilot in the other study also changed the impulses. We identified that confound before training these files. Each added event now has zero impulse. On the rigs the chance of at least one reversal is 1 − .85³, about .386. The two hidden-offset methods preserve the original readings. Since the visible target lies within 62% of each half-extent, even the most extreme shifted target stays inside the walls. The offset can be inferred only from the history of scalar rewards and behavior. It never changes the contact rules.

Use an independent CPU random stream with seed 919000000 + 100000 × (training stream − 1290000) + zero-based window number. For the offsets use the index of the first window of the four-window life, rounding the current index down to a multiple of four. Paired treatments share the draws for their common change. Offset pairs use identical random tapes including the unused second offset and change time in Fixed offset. Let the controller discover how to respond. No hard-coded recalibration, erasing memory, special subnetwork or extra computation enters evaluation.

## Eight planned comparisons

Use the original twelve fits numbered 1240–1251. Assign each fit eight of 96 fresh starts from 1450000–1450095, disjoint from the previous panels. Average the eight starts within fit. Also evaluate Rank, the parent and Lag on these starts. Each comparison favors higher reward. Use one family of eight one-sided paired sign tests with Holm correction at .05. Require at least ten positive blocks, a positive mean and a paired 95% resampling interval above zero as in the main physical study.

1. Rewire versus Lag on tracker reward in the first two seconds after both motor signs reverse.
2. Flips versus Lag on the same endpoint.
3. Both changes versus Lag on the same endpoint.
4. Both changes versus Lag on the ten seconds following a hidden goal reversal.
5. New offset versus Fixed offset on the hidden goal endpoint.
6. New offset versus Fixed offset on the tracker endpoint.
7. Quiet versus Lag on average reward over the ten previous bodies, excluding planar flight.
8. Quiet versus Lag on the hidden goal endpoint.

Choose actual switched reward so worsening unchanged performance alone cannot count as learning to adapt. Also show steady reward, the steady minus switched cost, goal reward before and after the change, delay cost, rover reward, and the difference in differences for the two motor treatments. These remain descriptive. The hidden goal endpoint averages four families with truthful feedback. The previous ten use both physical delays.

A gain counts as keeping flight only if the lower end of the paired difference from the named comparison file exceeds −.05 at **each** motor delay on 20-second planar flight. For a claim of useful transfer also require both flight margins against Lag and a lower bound above −.05 against Lag for the steady tracker and the ten-body average. Show retention checks against Long Changing, the existing 21 checks against Rank, and uninterrupted flights at 20 and 60 seconds. Use identical checkpoints throughout. No model in this study is a new viewer default or an entry in the sealed comparison.

## Amendment before fitting any of these six schedules

The previous physical panel showed large variation in motor reversal scores from one start to another. Our collaborator suggested more starts, and reversing just one motor to check generalization. These decisions precede the six official training schedules and their evaluations. We have seen the first seven blocks of the earlier experiment, including the negative first replication. Its registered analysis remains unchanged.

For each of the eight learned entries, expand the tracker and hidden-goal endpoints to **32 starts per fit**. Include the eight original starts above and add 24 consecutive starts per fit from 1460000 through 1460287. The first fit gets the first 24, and so on. Use the same starts for every entry. Verify the original eight against the native arrays. The additional 24 use the same simulator, feedback, timing and full-rate controller. Only the four families with truthful feedback enter the expanded hidden-goal score.

Use the 32-start means for the registered tracker and goal comparisons, the steady tracker margin against Lag, and the associated changes and interactions. Preserve eight starts for all other outcomes including the ten-body average, Rank, the original safeguards and the flight comparisons. Give the first eight means and counts as a nested sensitivity check without a second significance test. The number of independent training blocks stays twelve. The family of eight tests stays fixed. Rejecting a hypothesis still requires the original count, interval and adjusted significance criteria.

On all 32 tracker starts also reverse each external motor individually, leaving the other unchanged. Hold the earlier input history fixed up to the intervention. Report the two single-motor outcomes, their average and paired differences from Lag at seconds 10–12 and 10–20. Success only when both signs reverse would give little evidence for adapting to a different wiring change. As another secondary expectation, Rewire may improve the unchanged rover over Lag because the effect of its motors rotates with its heading. Neither diagnostic adds a pass criterion.

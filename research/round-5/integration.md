# Follow-ups after confirmation

The [confirmation plan](confirmation.md) is complete. These **development
checks** use the original generated and public bodies only. No more cable
measurements will select settings. A future confirmation needs another family.
Keep all seeds and conditions, including any negative results. No result from
these checks changes the existing weights or dashboard defaults.

## Does changing experience help the anonymous interface?

The recurrent network learned from changing contexts in A. Transfer the
same training idea to B without adding another network. Pretrain the
4,010-weight model that predicts reward from readings and motion on C's
original four families and layouts. Keep model initialization, examples,
absolute readings, commands, targets, minibatches and eight passes paired.
For the comparison replace part of the preceding history with another
episode's history at a cut between decisions 8 and 24. Permute only among
episodes with the same shape, allowing changes of physical family and wiring.
Use the real delta across each individual command. A change of body never
counts as the physical result of a command. No switch flag enters the model.

Compare frozen weights, slow updates and decaying temporary weights.
Use six fresh training seeds 30–35 and four lives each. Test two routes
in the usual six-visit order. All interfaces hide target identity.

- Seeds 10000–10023 visit a full arm, raw drone and tracker. The first
  two interfaces share a size, the tracker has fewer readings.
- Seeds 10100–10123 visit slide, contact and rotors, each with five
  readings and three motors. This tests a constant shape absent from
  pretraining. Use body offsets of 100,000 and 200,000 on each route.

Use the same 200 decisions per visit, 25 proposals, two-step planning
and exploration as the B study. Compare the mean first-five-second return
reward in each route with and without switches for each update rule.
Report the individual returned bodies, first visits, gaps to the paused
copy and crashes. Improvements on the gated network need not carry over
to a fixed history of eight transitions.

## What makes a goal change difficult?

The cable test changed both sensor and motor counts. A difference between
2/2 and 5/3 alone cannot tell us which change mattered. Cross those two
factors on **slide** and **contact**. Use 2/2, 5/2, 2/3 and 5/3 in the same
reversal test, with the same hidden target for every layout on a seed.
Only the number of motors changes the available physical actions. At
equal motor count, preserve initial states, physics, the two task signals,
all proposals and random actions. Verify this with a replay. Extra
observations are available to the learner without indices or labels.

Use the absolute readout with and without the temporary fit. Both train
on the same varied objectives as the reversal confirmation. Keep slow
weight updates. Six training seeds 30–35 with four trials each, seeds
10200–10223. Score the last ten seconds after reversal. Report the paired
memory advantage in each cell, then compare this advantage within each
matched seed at fixed motor and sensor counts. Use each training seed
as the replication unit. The selected extras are a mixture of speed,
position and actuator response. A deficit would motivate a new study of
relevance and units, without identifying a mechanism by itself.

Each cell uses the same five-reading, three-motor body. For two readings
we show only the original two. For two motors the third motor always
receives zero. The same candidate commands are sliced identically. This
keeps all coefficients, the physical axes and the reward function fixed.
Neither model is told which of the visible readings determine reward.

The [order comparison](../../lab/continual/mixed.py) uses training seed
and stream 705 to permute the episode indices for each layout and
rotate that order by one. No episode donates to itself. For the first
eight queries after each cut, any part of the window predating the cut
comes from the donor episode. Other history slots and all query targets
are unchanged. Equal-size datasets use the same indices and cuts.

## Can the same learned readout decide which signals matter?

The matched channel check showed a positive benefit of reward memory
on both bodies with two readings at either motor count. The mean benefit
disappeared with five readings. This new development test asks whether
a single shared weighting of sensor features can recover some of that loss.
Give every channel the same trainable function of its eight recent
changes. It scales that channel's existing reward features in the
prediction and in the temporary fit. Initialize all gains at one. Use
only errors from the normal end-to-end objective. Never tell the model
which channels are relevant, provide masks, or condition on a body name.
This is one additional learned transformation with a fixed architecture.
Compare against the unweighted model with identical initial predictions.

Train on the original generated trajectories with varied objectives,
4,096 episodes, eight passes, slow lifetime updates and no online reset.
Use six new initializations 40–45, with four paired instances each on
seeds 11000–11023. Test the same four masked layouts on all four
development families, including rotors and lattice. Report the last
ten seconds of reward after the goal reversal separately in each
body and each layout, as well as mean differences at fixed sensor count.
Keep the two-reading cases as a check on regressions. Use the same
two-step action search as before. No new family is opened. Treat this
as development evidence even though the model and trial seeds are new.

## Does matching a gain to a particular sensor matter?

The shared weight improved the mean in all eight five-reading cells.
It could simply have changed the overall scale of the temporary fit.
Test the role of alignment **at inference** with identical pretrained
weights. Keep weights frozen in this diagnostic. The last eight
observations still update the temporary fit on every decision.

Train six new weighted models with seeds 50–55 and exactly the previous
data recipe, 4,096 episodes, eight passes. Use development seeds
12000–12023, four per initialization, on each of the four original
families. Each new body has five readings and three motors. Use the same
reversal and action search as before. Shuffle the five visible wires
for each instance using stream 707. The simulator still scores the same
two physical coordinates. The controller never receives the permutation.

Compare three uses of a single trained model on each instance.

- Use the learned gain on its own wire.
- Replace all five gains by their current arithmetic mean.
- Rotate the five gains one place after scrambling the visible wires.
  This preserves the complete set of values on the same input but breaks
  the match to their wires.

Apply each intervention to both the temporary fit and its query.
Use the same interventions again after dividing the three extra readings
by four. Keep commands, reward and underlying physics identical for a
given action. A change in scale tests reliance on units. Only the simulator
knows which three readings to rescale. The primary outcome is reward in
seconds 10–20. Average across all four families within each instance
before computing paired changes against the two interventions. Report
all six training-seed means and both unit settings. Do not select settings
on the tether. These diagnostics cannot establish causal understanding,
even if the alignment matters.

## Can varied training units prevent the loss?

A gain assigned to its own wire beat both interventions in each of six
training runs at the original units. Reducing the three extra readings
to one quarter of their size removed that consistent advantage. Make
one final development comparison without adding parameters. Compare the
same weighted model trained on the same physical episodes, commands and
reward labels with two ways of presenting the sensor readings.

- Use the original readings.
- For each wire in each episode independently, keep the original units
  half the time. Otherwise multiply all readings on that wire by a fixed
  factor sampled uniformly in log space from 0.25 to 4. Use stream 708
  keyed by training seed and layout. Generate the labels before this
  transformation. Apply it to every type of wire, including the two
  involved in the goal. The model never receives the factors.

Keep 4,096 episodes, eight passes, 4,058 parameters, and frozen deployment
with reward memory. Use training seeds 60–65, four matched instances each,
13000–13023. Scramble five readings as before. Use the same three motors,
four development families and reversal task. Test the original readings,
the three extras reduced to one quarter, and a fresh independent factor
on **every** wire from 0.25 to 4 using stream 709. Report paired change
in last-ten-second reward separately for each test, averaging within
instances across families. Improvement on the rescaled extras and on
fresh random units without losing performance in the original units
would support this data change.

Also report mean reward over fresh whole 20-second visits to every
public body in B using seeds 13100–13123 with the original native
rewards, wiring, exploration draws and two-step planner. A separate
comparison with zero commands gives an absolute reference. This check
asks whether the same change generalizes beyond these synthetic tasks.
It cannot validate deployment on hardware. The reserved cable remains
closed. Keep every result and leave the dashboard's reference model alone.

## Can one learner combine recurrence and flexible wiring?

The earlier [mixed comparison](../../lab/continual/mixed.py) exposed B
to body changes with its original eight-sample history. A's recurrent
version improved more consistently but required a fixed interface and
a supplied goal. Try replacing the history of the flexible model with a
learned recurrent state. Keep its prediction and reward functions and
the action search. Run four matched training conditions, crossing fixed
or learned history with ordinary or switching experience. The variable
units study above is complete. Use original units and the motion readout
here so we can isolate the change of memory.

The existing gated update is shared by every wire. It takes one scalar
and eight stored numbers at each step. Each motor receives the command
actually sent and each sensor its normalized change. The same update
runs in private on imagined commands and predictions. It has no body
identifier or reward label as input. The history supplied to the rest
of the controller has the same shape in both conditions. Use width 48
for fixed history and 46 for recurrence. This compensates for the 240
learned recurrent weights. Totals are 4,010 and 4,002. A comparison of
memory types at this budget includes the small change in width. Within
each type the training-order comparison isolates switches exactly.

Use 4,096 episodes across the original four layouts and four development
families, 32 decisions per episode, eight passes, 8,192 Adam updates at
0.002. Pair batches of four complete episodes, 128 decisions, for all four
conditions. Keep the same batch schedule. Switching permutes complete
suffixes within a layout and groups of 32 episodes after a common cut
between decisions 8 and 24. Use stream 710 and a random cycle so every
episode changes. Carry readings before action, command, real delta and
reward together, with no fictitious jump. Keep the same collection of
supervised transitions exactly once per pass.

Use six new training seeds 70–75 and four instances each, 14000–14023
for arm, raw drone and tracker and 14100–14123 for slide, contact and
rotors. The second route uses five readings and three motors throughout.
Follow the same order, 200-decision visits, paused copies, two-step
planning and exploration as the previous mixed test. Include neutral
commands for both routes. Test frozen weights and the same slow rate
of 0.0001, updating all parameters on the most recent 32 transitions.
For the recurrent learner, backpropagate through this real sequence
from the state saved before the oldest example. Shape changes discard
incompatible wire state and break the gradient sequence. The optimizer
and weights survive. Changes of body at constant shape are unannounced.

Report mean early return reward, the three individual returns, first
visits, gaps and crashes. Compare switched recurrent training against
ordinary recurrent training, switched fixed history and neutral on both
routes, reporting each training-seed mean. Keep all outcomes. These
are development bodies. The evidence cannot reopen the tether or
establish transfer to a new physical family. Save training seed 70 of
the switched recurrent model regardless of the result, to make its
decisions inspectable without selecting the best seed.

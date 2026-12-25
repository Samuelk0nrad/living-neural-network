# Live · One recurrent network

Open the [3D viewer](http://127.0.0.1:8770/live.html) with the live simulator running. The first eleven presets use training seed 1240, the first independent fit. Each comparison starts on the same body with matching wiring. The first 20 seconds use the study clock. The weights remain fixed, while the single recurrent state changes on every neural update. Restarting clears that state.

## Follow one command through the network

Open [the first changed feedback](http://127.0.0.1:8770/dashboard.html#model?memory=loop&packet=251&motor=1) on the dashboard. This recording uses the first Changing checkpoint on the sliding body. Use the slider to move through 500 commands or select **Goal flips** and **First new feedback** in sequence. Select a motor to see how its sensor weights and local outputs combine. **Watch this pair in 3D** runs the same two cases again in the simulator.

The goal changes at 10.00 s. Both copies still send the same command because the new reward has yet to arrive. At 10.04 s the two copies have identical sensor readings and identical incoming memory. One receives a score for the new goal and the other receives a score for the old goal. Motor 1 now sends +0.062 in the first case and −0.906 in the second. Both copies are judged against the new goal. From this point their movements can also change the readings and memories they get next.

The dashboard uses [recorded network values](../../lab/continual/loop/wire_trace.py). The program checks that combining the local outputs reproduces every command exactly before rounding for display. It also checks both score histories against the goal experiment. The two visits illustrate the effect of this information on one trained network. The [goal comparison](results.md) measures the effect across training runs.

## First comparisons

| Experiment | What to watch |
| --- | --- |
| [Physics + live practice vs Rank on cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-joint&reference=r10-rank&seed=420000&stop=1) | One network learns physics, then goals, then steering while receiving new information every 40 ms. |
| [Learned timing vs every reading on the telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=r12-budget&reference=r12-joint&seed=420000&delay=40&stop=1) | The same weights as the previous example. Only the allocation of update opportunities changes. |
| [Value of a reading on the delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-value&reference=r12-budget&seed=450000&delay=40&stop=1) | Compare two ways of learning to ask for a new packet. Only the first learned the gain from paired training continuations with and without that packet. |
| [Direct + live practice vs Physics + live practice on the rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-practiced&reference=r12-joint&seed=420000&stop=1) | The first learned to control directly. The second started with random commands and learned to predict what happens. Both use every reading. |
| [Stream vs Rank on a delayed rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-stream&reference=r10-rank&seed=400000&delay=40&stop=1) | One network sends a continuous action and can ask for a fresh reading halfway through each interval. Rank selects from a menu every 80 ms. |
| [Full rate vs Stream on cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-full&reference=r12-stream&seed=400000&stop=1) | Identical parameters in both controllers. The first gets every update opportunity. The second samples the learned request. |
| [Single pass vs Rank on the telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=r12-single&reference=r10-rank&seed=400000&stop=1) | Both act once every 80 ms. Single pass has no list of proposals or second scoring model. |
| [Direct training vs Single pass on the reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-base&reference=r12-single&seed=400000&stop=1) | Compare the first phase of goal training with the same model after practice with a wider mix of simulated worlds. |
| [Physics first vs Direct training on the tracker](http://127.0.0.1:8770/live.html?body=tracker&model=r12-physics&reference=r12-base&seed=410000&stop=1) | The same number of goal updates with or without a preceding stage of prediction practice. |

## Can an extra memory update improve the next command?

| Experiment | What to watch |
| --- | --- |
| [Allow extra updates on the cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-private&reference=r12-skip&seed=720000&stop=1) | Both copies take the same first action. Check the number of silent updates and see when the actions start to differ. |
| [Disable extra updates on a delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-skip&reference=r12-private&seed=720000&delay=40&stop=1) | Both receive one new packet every 40 ms. Only the reference can write to memory between packets. Commands take another 40 ms to reach the motors. |

These two presets share a [single frozen file](private-timing-design.md). The network can request up to two extra calls between readings. A call has no access to the next sensor packet and can only change memory. It cannot replace a command that has already been sent. The chart shows physical reward. The study also charges for the extra calls. The viewer omits the prediction and win estimates because this continuation trained on return and cost alone.

## Learning from goals that change

The [goal study](utility-design.md) uses five controllers from the same first parent, training seed 201260. All five receive fresh feedback every 40 ms. Start with **Quick trials → Changing vs visible goals · slider**. You see the orange target jump just after 10 s. The controllers get five shuffled sensor readings and reward. The target coordinates and change time stay hidden. Watch **Mean reward · 10–20 s** to see how quickly each recovers. The experiment ends at 20 s.

| Watch a hidden change | What to look for |
| --- | --- |
| [Changing vs visible goals · slider](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-changing&reference=r12-visible&seed=460000&stop=1) | Both controllers experience the same reward change. Their training differed. |
| [Fresh vs old feedback · slider](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-changing&reference=previous&seed=460000&stop=1) | The same weights drive both pucks. The ghost continues to receive feedback for the old goal. Both scores use the actual goal. They follow identical trajectories through 10.04 s, when feedback can first differ. |
| [Changing vs fixed hidden goals · springs](http://127.0.0.1:8770/live.html?body=hidden-lattice&model=r12-changing&reference=r12-fixed&seed=460000&stop=1) | Lines connect the masses that pull on each other. Only one has motors. |
| [Changing vs Rank · coupled angles](http://127.0.0.1:8770/live.html?body=hidden-rotors&model=r12-changing&reference=r10-rank&seed=460000&stop=1) | The two coordinates represent coupled angles. Rank receives feedback every 80 ms. |
| [Changing vs occasional change · contact](http://127.0.0.1:8770/live.html?body=hidden-contact&model=r12-changing&reference=r12-mixed&seed=460000&stop=1) | A collision can knock either driven puck off course. |

These are live simulations at the first start in the [dashboard traces](http://127.0.0.1:8770/dashboard.html#research?group=loop&topic=goals). The plot averages every 20 ms tick in each 80 ms interval. Each controller receives only its command’s final reward. **Last decision** compares the prediction to the reward at the first 40 ms endpoint. The old-feedback comparison changes only the signal sent to the ghost after the switch. Reversing motors by hand creates a different experiment.

### Keeping ordinary skills

The same five files can also control ordinary bodies with their native goals.

| Experiment | What changed in training |
| --- | --- |
| [Before goal variation · telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=r12-parent&reference=r10-rank&seed=460000&stop=1) | This is the common starting model before any of the four continuations. |
| [Visible goals · tracker](http://127.0.0.1:8770/live.html?body=tracker&model=r12-visible&reference=r12-parent&seed=460000&delay=40&stop=1) | More practice in worlds where approaching the visible goal always pays. |
| [Hidden goal · rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-fixed&reference=r12-visible&seed=460000&stop=1) | In 60% of training lives a hidden offset changes the best position. It stays fixed for that life. |
| [Changing hidden goal · cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-changing&reference=r12-visible&seed=460000&stop=1) | In 60% of training lives a hidden offset changes the best position, then changes again. |
| [Occasional hidden goals · reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-mixed&reference=r12-changing&seed=460000&delay=40&stop=1) | The same hidden change in 20% of training lives. The reference trains at 60%. |

## Does more experience carry over?

[Long](duration-design.md) uses the same 101,640 parameters as the first physics-first controller, with four times as many generated lives and updates. Long Mixed continues from that same file. These are the first paired fits, training seed 1240. All examples start with the first [fixed-file comparison](duration-fixed-design.md) seed. Each individual trajectory illustrates a particular starting condition.

| Experiment | What to watch |
| --- | --- |
| [Changing feedback · slider](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-long-mixed&reference=previous&seed=1090000&stop=1) | After the goal changes, only one copy learns about it through the rewards it receives. |
| [Before and after goal practice · contact](http://127.0.0.1:8770/live.html?body=hidden-contact&model=r12-long-mixed&reference=r12-long&seed=1090000&stop=1) | Both copies receive accurate feedback. Look for changes in direction after ten seconds. |
| [Training duration · cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-long&reference=r12-joint&seed=1090000&stop=1) | Same model size, seed and clock. Long had four times as much training. |
| [Additional goal variation · delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-long-mixed&reference=r12-long&seed=1090000&delay=40&stop=1) | The extra practice includes hidden changes. This test has an ordinary visible goal. |

## How much experience with change helps?

[Long Changing](frequency-design.md) starts at the same longer-trained parent as Long Mixed and gets the same additional practice. We raised the frequency of hidden goal changes from 20% to 60%. Only the reward reveals whether an action is serving the new goal. The examples use the first of [96 separate starts](frequency-fixed-design.md) and the first start where both controllers experience a collision. We chose the latter by physical contact, independently of the score. The comparison includes all 96 starts.

| Experiment | What to watch |
| --- | --- |
| [Same weights, different feedback · slider](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-long-changing&reference=previous&seed=1120000&stop=1) | Both copies have the same history when the goal changes. Only one receives updated feedback. |
| [60% vs 20% changes · no collision](http://127.0.0.1:8770/live.html?body=hidden-contact&model=r12-long-changing&reference=r12-long-mixed&seed=1120000&stop=1) | A second puck is present. Neither version hits it, so each follows its own sliding trajectory. |
| [60% vs 20% changes · both hit the second puck](http://127.0.0.1:8770/live.html?body=hidden-contact&model=r12-long-changing&reference=r12-long-mixed&seed=1120005&stop=1) | The first collisions occur at 0.32 and 0.34 seconds. Long Mixed hits the second puck again at 1.38 seconds. Both receive truthful feedback when the goal changes at 10 seconds. |
| [60% vs 20% changes · rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-long-changing&reference=r12-long-mixed&seed=1120000&stop=1) | Ordinary driving, with no change of goal. Check whether each model retains steady control. |

Across [twelve training runs](frequency.md) Long Changing gained 0.1601 on reward after a goal reversal relative to Long Mixed, while ordinary reward fell by 0.0260. The viewer uses one fixed file of each kind. The [96-start comparison](frequency-fixed.md) found the same tradeoff with different magnitudes. Fit 460 remains the default.

## Learning from alternatives

These are the first fit from the [action comparison](consequences.md). All three start from the original Physics + live practice weights. Here only the final stage grows. Changes receives the physical return. Together also sees measured alternatives during training. In the viewer, each sends its own two commands per 80 ms. The command change display shows their mean absolute difference across motors. These training methods no longer teach directly comparable 40 ms forecasts.

| Start a comparison | What to check |
| --- | --- |
| [Goal practice vs parent · rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-changes-short&reference=r12-joint&seed=570000&stop=1) | What happens to ordinary control after 3,072 updates with changing goals? |
| [Four times the practice · telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=r12-changes-long&reference=r12-changes-short&seed=570000&stop=1) | Both start from the same parent. The longer run has 12,288 final updates. |
| [Action lessons vs equal practice · delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-action-long&reference=r12-changes-long&seed=570000&delay=40&stop=1) | Both train for the same number of updates. Extra lessons cost additional training compute. |
| [Four times the practice · changing goal](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-changes-long&reference=r12-changes-short&seed=575000&stop=1) | Only reward indicates that the target moved at ten seconds. |
| [Action lessons vs equal practice · changing goal](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-action-long&reference=r12-changes-long&seed=575000&stop=1) | Check what happens when the same feedback has a new meaning. |

## Flight practice

Choose **Round 12 · Physical practice** in the controller list. These use the first training seed and the first start in the [physical practice test](coverage-design.md). The new worlds include signed motors and delays. The controller receives no flight mode, body name or instructions for staying upright.

| Experiment | What to watch |
| --- | --- |
| [Lag vs Long Changing · planar flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-lag&reference=r12-long-changing&seed=1300000&stop=1) | Lag spent half the continuation on new mechanics. Compare it with the original parent. |
| [Focus vs Lag · delayed flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-focus&reference=r12-lag&seed=1300000&delay=40&stop=1) | Focus spent every batch on the new mechanics. Both have a 40 ms motor delay here. |
| [Focus vs Lag · tray](http://127.0.0.1:8770/live.html?body=tray&model=r12-focus&reference=r12-lag&seed=1300000&stop=1) | Watch how the same controllers handle a different mechanism. |
| [Focus vs Lag · changing goal](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-focus&reference=r12-lag&seed=1300000&stop=1) | The networks receive true feedback. Only one continued to rehearse these goals. |

On the delayed flight above, Focus crashed twice and Lag five times. Their 20-second rewards were −0.309 and −0.746. On the slider, the same pair scored −0.456 and +0.623 in the ten seconds after reversal. These are individual examples. Both aircraft can still crash. Compare how often they recover and how close they get to the moving goal. A zero command already generates thrust. Surviving on its own does not show that the network can steer.

### Longer physical practice

All three use the same parent and network as Lag. The examples below use the first start of the [independent file comparison](physical-fixed-design.md). No training partner runs in the viewer. Changing the delay affects both bodies.

| Experiment | What to watch |
| --- | --- |
| [Extended vs Lag · planar flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-extended&reference=r12-lag&seed=1380000&stop=1) | Extended combines a lower learning rate with four times as much practice. |
| [Preserve vs Extended · delayed flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-preserve&reference=r12-extended&seed=1380000&delay=40&stop=1) | Preserve also tried to match the parent’s earlier commands on familiar worlds. |
| [Preserve vs Extended · tray](http://127.0.0.1:8770/live.html?body=tray&model=r12-preserve&reference=r12-extended&seed=1380000&stop=1) | Does it still balance the ball? |
| [Preserve vs Extended · changing goal](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-preserve&reference=r12-extended&seed=1380000&stop=1) | The controller gets feedback throughout, including after the goal reverses. |
| [Varied vs Preserve · planar flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-varied&reference=r12-preserve&seed=1380000&stop=1) | Half the flight groups were replaced with different mechanics. |

### Four times the practice of Extended

The [16,384-update file](flight-budget-design.md) comes from training run 1240. These examples use the first of the 24 development starts. Match the body, seed and delay when changing the controller. The first demonstration shows the original discovery file. It cannot represent the eight independent retrainings.

| Watch the same pair | What to look for |
|---|---|
| [16,384 vs 4,096 · planar flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-flight-long&reference=r12-extended&seed=1280000&stop=1) | Watch for a recovery after a crash. A good mean score can still include an impact. |
| [16,384 vs 4,096 · delayed flight](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-flight-long&reference=r12-extended&seed=1280000&delay=40&stop=1) | Does queuing each command for 40 ms change how long it stays airborne? |
| [16,384 vs 4,096 · rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-flight-long&reference=r12-extended&seed=1280000&stop=1) | Look for a controller that can drive through turns as well as fly. |
| [16,384 vs 4,096 · changing goal](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-flight-long&reference=r12-extended&seed=1280000&stop=1) | Only feedback reveals the change of goal. |

## Development pilots

These are exploratory models trained with seed 1200. Use the last two examples to isolate the effect of allowing extra forecasts with the same weights, sensory rate and motor timing. All three paths run through one set of weights. A path is a copy of part of the hidden state with its own random draw. The paths exchange information. They can converge on similar guesses.

| Experiment | What to watch |
| --- | --- |
| [Practice when to update on the telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=r12-measured&reference=r12-budget&seed=300100&stop=1) | AE trained with paired trials granting or skipping an update. The reference uses another training seed and objective. |
| [Project after the first command on the delayed rover](http://127.0.0.1:8770/live.html?body=rover&model=r12-prefix&reference=r12-measured&seed=300100&delay=40&stop=1) | AF can advance the paths before the correction, then takes a new reading. With this delay the outcomes of a different second command cannot appear until the third 40 ms interval. |
| [Projections on vs off on cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r12-ongoing&reference=r12-no-extra&seed=300100&stop=1) | AG can advance each path after both real commands. The comparison disables these updates. |
| [Projections off vs on on the delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r12-no-extra&reference=r12-ongoing&seed=300100&delay=40&stop=1) | Same experiment with the roles reversed on another body and motor delay. |

Open the details for an AF or AG run. The forecast column shows three estimates for the **same first action**, made before feedback. Their mean is displayed next to the observed reward. The two columns of counts are extra steps per path before each next observation. An em dash means that the second window is unavailable. Two paths advancing together count as one round and two path updates. Each new packet overrides the imagined inputs. Multiple projections by themselves do not establish that the network can use the best future.

## Let it run past a single round

Turn off **Pause at round end** to keep the body, memory and motor queue across 20-second score windows. The [eight-round measurement](endurance.md) used real viewer pilots with 96 starts and both motor delays. A crash can restart the simulated body while leaving the controller's history intact. The model weights stay frozen.

For a reproducible failure, [watch Long Changing on the planar drone](http://127.0.0.1:8770/live.html?body=raw_drone&model=r12-long-changing&reference=r12-long-mixed&seed=1260000&stop=1). This is the first registered start. Both aircraft crashed before 20 seconds on every start for each of the seven tested files. The [motor comparison](motor-strength.md) measures the effects of sending weaker, exchanged or zero commands on those same starts.

## Read the instruments

The chart always averages the **whole 80 ms**. When the viewer shows a prediction for a controller with 40 ms updates, the prediction and matching observation in Last decision cover just the **first 40 ms**. Another line shows the full interval reward. The motor bars show the most recent output. Open the model details to see both commands and, when trained, the estimated chance of outperforming a uniformly random command. Ties count as half a win. On a motor with 40 ms of lag the action has no influence yet. In that case the correct value is exactly 50%. The estimate can be wrong.

Direct controllers have no ranked menu to inspect. The dashboard hides the menu audit for these models. Single pass, Direct training and Physics first have no trained 40 ms prospective readout. The simulator makes no counterfactual queries during these live trials. Controller inputs are signed anonymous readings, recent changes, reward, the last command sent, elapsed time, cost and private random draws. Reversing motors changes the physical inputs after the model sends them. The viewer never tells the model about the reversal, body, target identity, failure count or motor delay.

The 40 and 80 ms intervals are simulation time. Browser speed changes how quickly the recorded poses play. Running a single seed gives an example, not an estimate of typical performance. Fit 460 remains the default.

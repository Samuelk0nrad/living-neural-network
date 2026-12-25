# Round 11 · Can a model generate its own motor commands?

**The model learned to offer better options. It struggled to choose and use them.** Both learned generators scored well in development, then lost to the existing Rank sampler in every one of the 12 main training blocks. Refining random commands with the model’s own predictions came closest to Rank. It won six blocks, lost six and caused more ordinary failures on all three bodies where we count them. **Keep Fit 460 as the default.**

[Explore the results](http://127.0.0.1:8770/dashboard.html#research?group=proposals) · [Watch the delayed arm](http://127.0.0.1:8770/live.html?body=arm&model=r11-refine-slope&reference=r10-rank&seed=210000&delay=40&stop=1) · [All eight Live 3D examples](live.md) · [Reproduce](reproduce.md)

## Three chances to get a decision right

Imagine moving the arm toward a target. First the network needs an option that will help. Then it needs to recognize that option. Finally it needs to keep making useful choices as the arm gains momentum and the consequences of earlier commands arrive. Measuring only the first step made each of our ideas look good.

| Method | Best option on identical states | Option actually picked | Autonomous reward over 20 s | Blocks beating Rank |
| --- | ---: | ---: | ---: | ---: |
| Rank | reference | reference | 0.04524 | — |
| Direct | +0.005970 | −0.001197 | 0.00351 | 0/12 |
| Refinement | +0.003032 | +0.000225 | 0.04550 | 6/12 |
| Hybrid | +0.002759 | −0.000958 | 0.01388 | 0/12 |

The middle columns compare 160 ms returns with Rank on [10,752 identical decisions](decisions.md). An isolated simulator copy measures each option. The model never sees these alternatives’ outcomes. The last columns measure a different question. Each method drives independently for 250 decisions and gets the mean reward over seven bodies under ordinary and 40 ms motor delays. Each fit uses eight starts. See [autonomous driving](driving.md) for intervals, failures, four transfer bodies, moving goals and hidden changes.

The [wider-search test](headroom.md) explains why the distinction matters. Adding 108 directions gave the model a better option on two thirds of the main states. It captured only 9.1% of the potential gain on average. On the reaching arm, a much better option became available while the average command actually selected got worse.

Timing mattered. Direct lost 0.02071 relative to Rank with ordinary motors and 0.06276 at 40 ms delay. Hybrid lost 0.01563 and 0.04708 respectively. Refinement helped the rover and tracker, while the other five main bodies lost ground. With the rover left out its average change fell to −0.00536. The simple uniform replacement scored 0.04976 and won seven blocks. Its interval included zero, and it was a diagnostic control.

## The most useful change was in the training data

The original target rewarded a command for what it accomplished in 160 ms. We tried letting the simulated body coast for another 480 ms and including those consequences in the training reward. The generator could learn about delayed motion and overshoot. We made no change to how often it could act.

On [96 new starts](horizon.md), **Hybrid improved in all 12 blocks**, from 0.00641 to 0.03093. Direct improved in 11, from −0.00196 to 0.02312. The gains were larger with 40 ms motor delay and persisted on average when we removed either arm from the analysis. Repeating the command for 640 ms during training also helped, to a lesser degree.

Rank scored 0.03483 on these same starts. Hybrid with the release target won only four blocks against Rank. Its relative change was −0.00390 with a paired 95% interval of [−0.01140, +0.00359]. The new data helped the generator recover much of the loss. We have no evidence here of a reliable advantage over the existing sampler. [Watch Hybrid with the two training targets](http://127.0.0.1:8770/live.html?body=polar&model=r11-release-hybrid-utility&reference=r11-hybrid-utility&seed=230000&delay=40&stop=1).

## What runs every 80 ms?

The [shared model from Round 10](../round-10/README.md) predicts the effect of a command from anonymous readings and past experience. Its 4,073 fitted parameters stay fixed. A temporary correction uses the latest feedback. Rank uses 801 shared weights to combine the original and corrected predictions for each option. **Rank is the experimental baseline. Fit 460 is the installed live controller.** They are different models.

We changed how the network gets its options. The standard sampler provides zero and randomly drawn opposite pairs. Each main alternative keeps nine of these probes and supplies ten or twelve new commands. All methods score 5,000 options per 20-second visit. They send one command, observe its effects, update the recent record and start again.

| Method | How it gets the remaining commands | New fitted parameters |
| --- | --- | ---: |
| [Direct](direct.md) | Generate motor values from up to 16 completed commands, their feedback and a random draw | 2,865 |
| [Refinement](refine.md) | Estimate a direction of improvement from the nine predicted scores and shift the new draws | 0 |
| [Hybrid](hybrid.md) | Learn how to generate commands from both the recent record and the nine probe forecasts | 1,969 |

Direct and Hybrid share their weights across motors. Refinement is a numerical search rule. It gives us a control for what can be gained by using predictions before sampling again. No controller gets the body name, target, hidden delay, motor order or simulator state. One control removes all external directions except zero. Others remove the generator’s history, draw uniformly or use only full motor strength.

## What the model learned

The main training run measured **25,559,040 alternatives** in generated worlds. Per fit we supplied 32,768 situations, each with 65 actions held for two 80 ms intervals. Training covered four physics families and four layouts with one to three motors. The original predictor and ranker stayed frozen. This isolates what changing the proposal mechanism can achieve. It leaves joint learning of dynamics, ranking and proposals open.

- **Many learned commands pushed motors close to their limits.** On the shared states, 64.1% of Direct’s added coordinates and 58.3% of Hybrid’s were within 1% of a limit. The corresponding rate for Rank was 0.4%. Full-strength draws alone improved the best available return and made actual selection worse. The history controls show why apparent success in development can overstate how much a generator learned about a particular body.
- **Recent experience still helped.** Direct gained 0.00757 and Hybrid 0.01224 over their own versions trained without the generator’s recent record. Removing all external directions except zero drove Direct’s score down to −0.04662. The learned generator still depended on the original sampler to propose useful alternatives.
- **Scaling helped different parts of the problem.** In [32 Direct fits](direct-scale.md) more optimizer updates helped consistently. In [32 Hybrid fits](hybrid-scale.md) more distinct experience helped at a fixed 1,024 updates. Tripling hidden width improved the best available return and hurt the selected return in that Hybrid comparison. These are development results on generated states.
- **The scorer has a measurable limit.** On [4,224 new states](selection.md) we tested five scorers with the same final options. On the seven main bodies, even an ideal blend chosen separately for every action with hindsight would leave **51.1% of the total gap** to the best measured action. Two wrong forecasts can put a good command out of reach. Retraining on a mixture of proposal sources gave no reliable gain.
- **A small search budget changes the comparison.** With 11 forecasts, Refinement beat the 11-forecast Rank sampler in 10 of 12 blocks. It still trailed standard Rank, which took 0.93 ms at the median compared with 1.20 ms for the reduced two-pass search. [Rank with 40 forecasts](budgets.md) scored 0.05323, largely because of the rover. Going to 128 forecasts brought the mean back down to 0.04570. The latter missed the [80 ms deadline](timing.md) on 60 of 3,000 decisions under load and none during the repeat.
- **Adaptation depends on the change.** Refinement gained 0.03628 after a target reversal and won 11 of 12 blocks. After an unexpected 60 ms motor delay it lost 0.03452 and won only two. The original Hybrid gained 0.01369 on the four transfer bodies, mostly from the tilting tray. Its ordinary main results and recovery after a reversed goal were worse.
- **A flexible scoring rule alone fell short.** A residual learned adjustment could score a command outside the range of the two supplied forecasts. It gained 0.00050 on the fixed decisions. When we let it drive, it failed to establish an improvement on any of the four proposal methods. On these starts the original Refinement averaged 0.03427 against Rank’s 0.03483.

## Does this transfer to more motors?

On the [cable simulator](cable.md), 2 to 16 anonymous motors combine into two force directions. Feedback can deteriorate or recover while a goal reverses. Hybrid benefited from its own history, yet trailed Rank in all 12 blocks overall. Refinement stayed near Rank. Neither result establishes reliable adaptation to arbitrary wiring.

The [independent sliders](axes.md) give each motor a separate physical axis. The best controllers handled four fixed goals well. With eight or sixteen axes they struggled after a reversal. Continuing to act sometimes helped compared with coasting from the same position, even when never moving from the start would have scored higher. The initial position at reversal matters.

## Decision and next question

Keep the existing live default and the simple sampler as a research comparison. The clearest next question is whether the same shared predictor can learn the consequences of **acting now and then correcting course**. A fixed hold or release label cannot observe how a later decision will respond. A useful experiment would branch from the same states, issue different first commands, let the same controller continue on each branch and train from measured differences in return. Test on new bodies and compare full drives, failure counts and time per decision at the same compute budget. This is a proposal for a separate experiment.

## Evidence map

- [Research and sources](research.md) · [Protocol](protocol.md) · [Candidate selection](nominations.md)
- [Cable design](cable-plan.md) · [Selector design](selection-plan.md) · [Budget design](budget-plan.md) · [Longer-label design](horizon-plan.md)
- [Checks and limits](audit.md) · [Per-fit analysis](data/analysis.json) · [Manifest](data/SHA256SUMS) · [Implementation](../../lab/continual/proposals)

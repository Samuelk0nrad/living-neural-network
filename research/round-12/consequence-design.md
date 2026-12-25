# Do better predictions lead to better actions across training runs?

Recorded 23 December 2026 after the first seven effect pilots, a look at BX and BY on fresh practice worlds, and an off-study motor memory check. No new continuation or test start below has been run. These experiments use the first study's parents again, so their results share those initializations. The new interventions and simulator starts are independent of the pilot trials. This is a local design record.

## First series · changing the learning objective

Start from each of the twelve [online physics models](online-design.md) 1240–1251. Continue training with [the matched effect schedule](effect-design.md), stream 930000 + training seed. Match the starting state, optimizer, 3,072 updates, physical draw order, training duration of 64 events, 48 lives per update, layouts, full-rate clock and alternative commands. A difference in behavior can still change which actual states a controller reaches. Only the return is computed on the real differentiable training path. Forecast labels come from training copies. The controller used to measure reward never enumerates alternatives.

| Short name | Pilot | What is trained during this continuation |
| --- | --- | --- |
| Parent | W | No additional training |
| Practice | CM | Real return only, keeping all random draws |
| Early | BM | Real return and 40 ms outcome |
| Outcome | BN | Real return and 160 ms outcome |
| Effect | BO | As Outcome with a baseline from other actions |
| Sensitive | BU | As Outcome with sensitivity-weighted sensor errors |
| Both | BV | As Effect with sensitivity weighting |
| Exchanged | BW | As Both with the same weights exchanged among lives |
| Amplified | BX | As Effect with 64 times the squared action gap loss |

These conditions measure the relative effect and sensor weighting ideas with a control for extra experience. The [gradient audit](interference.md) prompted Amplified. Early and Parent are important because learning a more difficult prediction might actually hurt steering. All models have 101,640 parameters. Only one shared network acts. Practice's inherited forecast coordinates can become stale, so its score on an auxiliary diagnostic does not measure learning that target.

## Independent measurements

Each training block has eight consecutive physical starts beginning at 500000 + 8 × block, where the blocks run from 0 to 11. Use both motor delays, fresh readings every 40 ms and 20 s visits on the seven main and four additional bodies. Report failures, body means and separate motor delays. Keep the primary endpoint the mean actual reward on the seven main bodies, with equal weight on both delays and all bodies. A prediction score cannot substitute for a gain on this measure.

Use the [seven-command questions](effect-design.md) and [small opposite nudges](direction-design.md) on the same starts. Ask every controller to predict the outcomes on exactly the same Parent history. Parent makes the subsequent decisions. Use weighted order at 160 ms as the secondary endpoint. Within each timing the weight of each pair is the absolute realized difference. Average the two timings equally. Also report the direct controller's own trajectories, the gain from following the highest forecast once, the best possible gain from those seven commands, the error of the predicted advantage compared with predicting zero, progress with a missing reading, sensor error, Brier score and action ordering by horizon. These predictions never reach the live control path. Do not equate ordering accuracy with decision quality.

For a separate [memory test](wiring-design.md) use eight new starts per block beginning at 520000 + 8 × block. Reverse all motor signs and match the issued history so that every earlier physical effect is the same. Measure matched minus exchanged memory with fresh readings over the next 160 ms, and the accuracy of the predicted signs for the two wirings. For Parent report 40 ms order at zero motor lag as its trained horizon and 160 ms as transfer. Treat the all-zero and unprobed histories as negative controls. These are forced histories. A useful motor memory need not be decodable by the network's private value query.

Finally, on [fresh practice worlds](order-design.md) use 745200 + 8 × block through 745207 + 8 × block as the eight layout draws. Keep one measurement of command ordering on the training distribution separate from the transfer scores. Do not count individual commands, worlds, motors, time steps or body types as independent training runs.

## Decision criteria

Use the [paired criteria](confirmation.md). The unit is a training block. Bootstrap 20,000 times with seed 12009. Require a positive mean and lower 95% percentile limit, at least ten paired improvements and a Holm-adjusted one-sided sign test below 0.05. Keep the following two families separate.

1. **Control.** Early − Practice, Effect − Outcome, Sensitive − Outcome, Both − Effect, Both − Exchanged, Amplified − Effect and Amplified − Practice.
2. **Ordering.** On the same Parent histories at 160 ms compare Outcome − Early, Effect − Outcome, Sensitive − Outcome, Both − Effect, Both − Exchanged and Amplified − Effect.

For evidence that the forecast loss improves the controller beyond additional driving practice, use a planned comparison to Practice. For evidence that a better forecast makes it act better, examine control **and** ordering. A shared improvement can result from the common training signal. Neither by itself proves the network consults its forecasts to select actions. No deployment decision is permitted from this study.

The two series of model-size and training-duration tests, the [memory pilots](credit-design.md) and [ordering pilots](order-design.md) answer different questions. We will record the selection of a combined recipe and the size of its further test before measuring any such new series. The first series retains every condition regardless of the pilots’ scores.

## Choosing the combination and scaling it

Added on 23 December before any training in the independent action series. The first seven effect pilots, the motor teaching pilots, the original cohort, the first few goal runs and the first pass of the fixed-file study were already available. None of the following selection starts had been used.

The [development comparison](selection.md) uses 32 fresh starts 339000–339031, both motor delays and seven primary bodies. All candidates use one development parent. Keep the 160 ms relative-action objectives, excluding diagnostic controls that exchange examples or suppress communication on purpose. The eligible set is fixed in `joint.SCREEN`. W and CM serve as references. All private forecasts use the same seven-command procedure. We choose training recipes globally, never motor commands for a live controller.

The [Prepare variants](coupling-design.md) CD, CF and CH remain eligible. Their first private call receives a zero command. All motor connections are still available. Local deliberately removes access to other motors’ proposed commands on the second call and is excluded. This clarifies the original list without changing it.

* **Steering** is the eligible training recipe with the highest mean reward over complete 20 s visits.
* **Reader** is the recipe with the highest mean gain over W’s issued command if we followed its best forecast once on the same W histories. W also drives every continuation. Restrict this choice to candidates with full-visit control at least as good as CM. If none qualify, include every eligible candidate and explicitly report that the control condition failed. Ties in either nomination use alphabetical order of pilot keys. If the two choices coincide we train that method once.

These are selections on a single development seed. They carry no independent statistical weight. A winning gain can be negative. An independent reviewer flagged that our initial idea, measuring improvement on each candidate’s own histories, could reward weaker actors for leaving more room to improve. We switched the nomination to the common actor before running the screen. We retain the own-history measure as a separate test.

### Selection recorded on 23 December at 14:26 UTC

The [development screen](selection.md) nominated **DF for steering** and **CX for reading consequences**. These choices precede training in the three independent action series. The report reconstructs the nominations from all 37 files and rejects a different choice.

* DF reached +0.305420 over complete visits. CM, the matched return-only continuation, reached +0.288623. DF uses [measured gains on broad alternatives](correction-design.md) to teach the motor output in training. Following DF’s own forecast on W’s histories would have **lost** 0.001020 of reward over the next 160 ms on average.
* Fourteen of 35 eligible recipes matched or beat CM’s ordinary control. Among those, CX gave the largest gain from following a forecast on W’s histories, +0.000376. Control reached +0.292052. CX uses [pairwise ordering](order-design.md), two passes through the same cell for a private query and gradients through the stored history during training. CZ had a larger single-choice gain of +0.000594, but its control of +0.264101 missed the criterion.

These are different kinds of success on one development parent. Neither selection puts a chooser into the controller. G tests both recipes. H scales the steering nomination and its matched control as specified below.

### G · combine exposure to changing goals with the best teaching methods

All cases start from the same twelve physics and live practice parents as in the first series. They receive 3,072 additional updates with 48 lives of 64 events, the full-rate clock and a shared stream 940000 plus the training seed. The two possible goal distributions use the same random draws. Visible ignores the offset. Changing displaces the preferred position in 60% of lives and then redraws that displacement, with no change signal. See the [utility protocol](utility-design.md). Comparing a row across columns changes only the goal distribution. Comparing down a column changes the learning signal.

| Teaching | Visible | Changing |
| --- | --- | --- |
| Real return | Practice | Changes |
| Steering nomination | Steering | Together |
| Reader nomination, if distinct | Reader | Paired |

Use the same physical starts for each file in a block. As in the first series, the block index advances the first seed in groups of eight. Start at 540000 for the native tests, 545000 for hidden goals, 550000 for small changes to each actor’s own output, 560000 for motor memory, and 745400 for the ordinary practice-world probes. Even the controllers trained with hidden goals face the ordinary visible practice probe. Only the two extension series include the additional joint-motor and own-command local tests.

Use three separate families of one-sided, Holm-adjusted comparisons, following the first series rules. Omit comparisons involving Reader or Paired if there is only one nomination.

1. **Control** compares Steering − Practice, Together − Changes, Changes − Practice, Together − Steering, Reader − Practice, Paired − Changes and Paired − Together.
2. **Ordering** compares Steering − Practice, Together − Changes, Together − Steering, Reader − Steering and Paired − Together on the same Parent histories at 160 ms.
3. **Hidden goal** compares Changes − Practice, Together − Steering, Together − Changes, Paired − Reader and Paired − Changes over the last ten seconds after reversal.

All three series repeat the [two feedback streams](preference-design.md) on the four scrambled families. Both are scored against the actual changed goal. The old-feedback copy only receives the old score. We verify equality of the two physical histories up to the first possible response. The first series uses 505000 for these diagnostics and makes no additional confirmatory claim about them.

### H · four times the practice

Use the two exact Changes and Together checkpoints from G, including the original short training schedules. Train two more models per seed, Long changes and Long together. They use the respective learning signals, 12,288 additional updates from the same original Parent, and the same random stream. The cosine learning-rate schedule extends over four times as many updates, so the first quarter of the long run need not match the parameters of the short run. Scaling refers to this continuation. It does not quadruple the earlier pretraining or change network size. The [capacity comparison](capacity-design.md) scales the earlier stages as well.

Measure the four files and Parent on new starts 570000, 575000, 580000, 590000 and 745600 for the five tests in the order used in G. Compare Long together − Together, Long changes − Changes and Long together − Long changes in each of the same three families. This choice is fixed by the development steering nomination. We do not pick a method using G’s independent tests. Results share original training seeds, so the series cannot be combined as independent evidence.

The [additional computation and disturbance tests](followthrough-design.md) use the exact trained files from all three series.

## Archive and replay

Each series has its own directory below `research/round-12/consequences`. The trial files contain the source identities and the starts. The native visit archives also retain the seven-way alternatives and the local perturbation measurements. The paired motor tests retain both physical histories, opposite motor outputs, exchanged actions and the control measurements. Fresh practice checks use the same simulator as training, which needs the [training environment](reproduce.md). They run on CPU. The normal report and all native visits load NumPy weights.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.loop.consequence --replay --parts native wiring preference --jobs 8
"$gpu" -W error -m lab.continual.loop.consequence --replay --parts practice --jobs 6
```

With the original post-training parents in place, train new continuations in a checkout with no previous continuation files. Use the same variable for the training interpreter as in the [environment instructions](reproduce.md).

```sh
"$gpu" -u -m lab.continual.loop.consequence --train --resume
"$gpu" -u -m lab.continual.loop.consequence --evaluate --resume --jobs 6
```

Use `--fits 1240` for one complete training block or `--cases amplified` to train that method alone. Evaluation requires every method within the chosen block so that all readers see the same history. Checkpoint loading verifies the complete schedule, final update, parent hash and training history. With `--resume`, existing files are validated before reuse. An independent replay remeasures each array in memory and compares all fields, including source identities, with absolute tolerance 10⁻⁸ and no relative tolerance for floating-point measurements.

# Round 7 · What should the model remember?

[Round 7 handoff and next steps](handoff.md) · [Try all 16 models in Live 3D](live.md)

**Keep fit 460 as the default.** Try **Adaptive 341** for higher
average reward. **Large 341** is particularly useful for studying
motor delay. Each controller uses one set of weights on every body.

[Watch Large 341 and Adaptive 341 on the delayed arm](http://127.0.0.1:8770/live.html?body=polar&model=gpu&reference=adaptive&seed=95000&delay=40&stop=1) ·
[Inspect the 96-start test](http://127.0.0.1:8770/dashboard.html#overview?set=gpu&body=polar&delay=40) ·
[Compare training runs](http://127.0.0.1:8770/dashboard.html#research?group=gpu) ·
[Inspect a decision](http://127.0.0.1:8770/dashboard.html#model)

## Which model should I try?

These are the [same 96 new starts](gpu-file-results.md) on each body
for all three saved files. Reward is the average across the seven primary
bodies. The three failure counts cover ordinary planar drone crashes,
cart falls and quadcopter crashes, including restarts during each visit.

| Model | Weights | Ordinary | 40 ms delay | Failures |
| --- | ---: | ---: | ---: | --- |
| [Fixed 460](../round-6/control.md) | 4,058 | +0.0018 | −0.1359 | 1,188 / 1,004 / 968 |
| [Adaptive 341](../round-6/adaptive-results.md) | 4,058 | +0.0671 | −0.0859 | 1,186 / 974 / 975 |
| [Large 341](gpu-files.md) | 277,818 | +0.0713 | −0.0244 | 1,180 / 1,003 / 993 |

Large 341 beat Adaptive 341 by **0.0614 under delay**. The 95% paired
interval was +0.0477 to +0.0753. It won 94 of 96 delayed trials on the
telescoping arm. Removing that arm reduced the mean gain to +0.0151.
With ordinary motors the lead was +0.0043 and its interval crossed
zero (−0.0066 to +0.0154). The larger file also lost 0.1115 on the
reaction wheel and had 25 more ordinary quadcopter crashes than 460.
It did not pass the requirements to replace either recommendation.

The GPU file was the [one choice](gpu-files-protocol.md) from 216
development options and [six finalists](gpu-shortlist.md). The earlier
[84 CPU options](checkpoint-choice.md) produced no file that beat
Adaptive 341 on both timings. Fit 341 identifies the initial seed.
The small and large files with that number have different weights,
training data volumes and batch sizes.

## How does it learn?

1. Generate many short lives with different bodies, wiring, motor delays
   and goals. At each training fork, try a command and zero from copies
   of exactly the same state. The model learns from both consequences.
2. **Two-step pretraining** describes the forecast horizon of a single
   training run. First predict how the readings and reward change after
   80 ms. Use that predicted movement in a private history and predict
   the outcome after 160 ms. Both errors update the shared network
   together. An error in the second forecast can change how it makes
   the first. [Follow the errors through the network](../round-6/two-step.md).
3. During control, compare 19 or 21 commands, apply just the first 80 ms
   and plan again from measured feedback. The model receives no body
   name. It adjusts its immediate forecasts using recent experience.
   It leaves its learned weights unchanged. Learning permanently across
   visits is still an open problem.

## How much did GPU training help?

- **Capacity.** We trained [108 networks](scale.md) with up to 1,079,610
  weights on an RTX 4080 SUPER. The most promising training recipe in
  that comparison used 4,073 weights and allowed past movements to
  add or cancel. The best individual file used 277,818 weights.
- **Cost.** With [four GPU seconds](compute.md) for optimization, all
  twelve settings came within 5% of the target. For the original
  architecture, Medium improved on Small in five of six pairs at each
  timing. Large and Largest lost ordinary reward relative to Small.
- **Forecasts.** Medium reduced [two-step validation loss](unseen.md)
  in 17 of 18 comparisons with Small. Only two improved control at both
  timings. [Checking real choices in simulation](transfer-audit.md)
  showed why predicting motion accurately can still mislead the planner.
- **Time to act.** Every [timed controller](model-latency.md) ran on a
  single CPU. None of the 216,000 warm decisions or 216 first decisions
  exceeded 80 ms. The worst warm decision took 73.531 ms on this system.
  Rendering and network transport are separate.
- **Experience.** At the same batch size, [eight times as many distinct
  worlds](volume.md) failed the improvement rule for every model. The
  most promising choice in this screen was a large attention model
  that practiced on the same 32,768 worlds more often.

## Did the gains survive retraining?

Each comparison below uses its own twelve new pairs of training runs
and 96 new simulation starts per body. Compare models **within each
study** because the starts differ between studies. The comparison with
the CPU control changes several things at once, including the training
data and batch size.

- **[Signed movement](scale-confirm.md).** Compared with Adaptive 8/16,
  allowing past movements to reinforce or cancel helped under 40 ms
  delay in all twelve pairs (+0.1073). Ordinary improvement was uncertain
  (+0.0091, nine wins). There were 62 extra cart falls and six extra
  quadcopter crashes in ordinary conditions. It also lost on the
  reaction wheel.
- **[Changing motor directions](physics-confirm.md).** The attention
  model beat the Adaptive CPU control by +0.0261 and +0.0937. The
  [initial evidence](physics.md) suggested that changing motor directions
  during training helped. Compared with otherwise identical GPU training
  on new seeds, the difference was +0.0006 with ordinary motors and
  −0.0064 with delay. **The advantage of changing direction did not
  repeat.**
- **[Larger batches and more practice](volume-confirm.md).** At 8,192
  updates, raising the batch size from 256 to 2,048 and repeating the
  same examples improved ordinary reward by +0.0171 over the matching
  GPU model. It reduced all three ordinary failure totals against that
  model. It won nine ordinary pairs and eight delayed pairs. The
  delayed gain of +0.0014 was uncertain. Against Adaptive 8/16 there
  were 20 extra cart falls and 16 extra quadcopter crashes.
- **[Smaller updates on the million-weight model](width-confirm.md).**
  In [development](width.md), smaller updates beat the original ones
  in six out of six pairs at both timings. On new fits, that fell to
  nine of twelve with ordinary motors and six of twelve under delay.
  The two mean gains (+0.0144 and +0.0020) both had intervals spanning
  zero. Against Adaptive 8/16 the same models earned +0.0197 and
  +0.1168, with 53 extra ordinary cart falls and 26 extra quad crashes.
  This supports the value of the larger training setup under delay.
  The evidence for changing the update size is weaker.

## What happened when we changed the sensors or the goal?

- **[Sensor count](density.md).** Adding more views of the same readings
  helped in zero of twelve matched comparisons under the full rule.
  Learning how much to divide by the sensor count sometimes improved
  the models trained with extra readings. None of the 21 changes beat
  all three controls at both timings.
- **[Paired goals](twins.md).** Mirroring the target during training
  made little difference. Changing which readings earned reward hurt
  ordinary control by about 0.25 for both Small and Large. The
  [short prediction test](twin-audit.md#which-goal-improved) initially
  looked better. Separating its two goals revealed a tradeoff. All 18
  small model and seed pairs reduced the cost of choosing the wrong
  command on the new goal. All 18 increased it on the original goal,
  even with perfect endpoint readings. The average reward range
  across commands was 0.238 for the new goal and 0.067 for the original.
  This difference helps explain why the combined score hid the loss.
  It does not establish what caused the loss during training.

## Where did attention help?

| Question | What the tests showed |
| --- | --- |
| [Which feedback should it trust?](memory.md) | The transformer lost to Adaptive in all six paired fits at each timing. It also trailed its equally sized feedforward control under delay. |
| [Which movements should it recall?](motion.md) | Matching earlier movements with positive and negative weights improved delayed control in all six fits. Most of the gain came from the telescoping arm. The cart fell 24 more times than with Adaptive. |
| [Is a longer history better?](horizon-results.md) | With otherwise identical training, 128 movements lost to eight in all 24 paired timing and model comparisons. Longer memory helped the cart and hurt the rover. |
| [Does the model choose the right command?](command-audit.md) | On generated states it usually ranked actions correctly. Predicting how much the command would help was harder, especially under delay. |
| [Do better short forecasts mean better control?](motion-command.md) | On shared 128-command training visits, reading 32 movements instead of eight improved local choices in every fit but reduced full-visit reward in every fit. |
| [What happens after a surprise?](recovery.md) | All eight feedback rules beat an unchanged twin's replay after goal and motor reversals. All eight lost to it after a delay appeared. The twin is available only in the experiment. |
| [Can it forecast physical equipment?](drives.md) | A simple average of recent speed changes beat the learned models on two long belt-drive recordings. No model controlled the equipment. |

## How to interpret these results

A **file comparison** holds one set of learned weights fixed across
all starts. A **training comparison** repeats learning from scratch,
then pairs the scores of controllers on the same starts. The many
development comparisons reuse the same six seeds and seven bodies.
They can suggest what to test. Independent training runs and fresh
starts are required before changing the general method.

A longer memory and a longer plan are separate decisions. A controller
can recall more than ten seconds of movement and still see only 160 ms
into its predicted future. The main open question is which histories
actually help it choose the next action on a new body.

## Research and reproduction

- [Research on adaptation from context](context-evidence.md) and
  [control with anonymous channels](channel-evidence.md) examine what
  published systems assume about wiring, data and supervision.
- [Limits of the earlier experiment](limits.md), [training on longer
  visits](streams.md) and [nested sets of generated worlds](scale-data.md)
  explain how to avoid giving the model future observations.
- [Decision time on one CPU](latency.md) measures the full scoring cycle.
  [The scaling protocol](scale-protocol.md) fixes the train and test budgets.
- [Let each controller choose the preceding actions](reached-states.md).
  The longer history still helped on the generated worlds. The same
  models lost on the seven evaluation bodies. This narrows the problem
  to transfer and differences between the two experiments.
- [Sensor duplication](redundancy.md) exposed a problem with how the
  network weights the number of readings. [The derivation](channel-density.md)
  separates this effect from changes in the underlying motion.
- [Update size](width-evidence.md), [hidden goals](reward-evidence.md)
  and [the choice of training loss](decision-evidence.md) motivate the
  [controlled comparisons of training methods](learning-protocol.md).
- [Reproduce the experiments](reproduce.md) · [Round 6 and the live files](../round-6/README.md)

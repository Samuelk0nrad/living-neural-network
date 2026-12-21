# Round 7 · What should the model remember?

**For mean reward, try Adaptive 341.** The same set of learned weights
drives each body. The last two measured rewards help it decide how much
older feedback to keep. Among [84 choices](checkpoint-choice.md) tested on
the same 16 starts, three alternatives scored higher with ordinary motors
and one improved on delayed motors. None did both. Fit 460 stays the live
default because Adaptive 341 had more ordinary drone crashes in the
[separate 96-start test](../round-6/adaptive-results.md).

[Watch Adaptive 341 and 460 on the rover](http://127.0.0.1:8770/live.html?body=rover&model=adaptive&reference=candidate&seed=88000&stop=1) ·
[Compare controllers by body](http://127.0.0.1:8770/dashboard.html#research) ·
[Inspect a decision](http://127.0.0.1:8770/dashboard.html#model)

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
  [The scaling study](scale-protocol.md) specifies how we test whether
  a larger GPU-trained model uses extra examples effectively.
- [Let each controller choose the preceding actions](reached-states.md).
  The longer history still helped on the generated worlds. The same
  models lost on the seven evaluation bodies. This narrows the problem
  to transfer and differences between the two experiments.
- [Reproduce the experiments](reproduce.md) · [Round 6 and the live files](../round-6/README.md)

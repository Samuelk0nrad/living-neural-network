# Round 12 · One recurrent controller

**Started 22 December 2026.** The question Samuel asked is whether a single, continuously updated network can learn to act, reason about its own actions, and respond to new information without our specifying ways of behaving.

## Research rule

No programmed reflexes, behavioral strategies, decision procedures for choosing movements, or named reasoning modes. First change the information, objective, data, capacity or computational opportunities available to the same neural network. An interface for reading sensors, issuing bounded commands, and spending a finite budget will still impose structure. Report those choices. A safety system for real hardware would be a separate responsibility. These experiments run only in simulation.

## Three proposals

1. **Learn by acting.** Use a single recurrent update to read a stream of anonymous scalars and recent outcomes and issue continuous motor values. Optimize the actual return of long sequences in random differentiable training worlds. This tests whether the separate sampler, predictor and ranker can all go away.
2. **Learn physics and action together.** First teach those same weights to forecast movement and feedback under varied commands. Continue to train the whole network as it drives. A prediction about a particular command is another invocation of the very same update, with that command supplied. The measurement of a prospective error must be made before the simulator responds. Check both accuracy and calibration.
3. **Learn what extra time buys.** Let the same recurrent update run again on its own proposed command. Permit a real reading on every invocation. Train with varying computation and measure the incremental benefit of spending more time against a real cost. An immediate output remains available. Examine whether a learned allocation improves on fixed and random budgets. Increased depth alone would establish neither searching distinct alternatives nor retaining a plan.

A conventional model-predictive controller with an external search loop is a useful reference. It would put the choice of search strategy back into our code. The comparison here starts with the existing Rank and Fit 460 controllers.

## Development and confirmation

Use generated mechanics for all gradients. Preserve the existing 20 s visits, including the seven main and four additional test bodies, for measuring transfer. We can inspect development starts to find design constraints. Report that the native **families** are familiar to us even though the simulator code and its demonstrations never train the model. Reserve fresh independent training runs and fresh simulator starts for confirmation. Document the frozen choices before measuring their results.

- Compare independent training seeds as the statistical units. Pair starts and wiring across approaches. Report the first five and last ten seconds as well as mean reward, and failures by body. Inspect steering, balance and flight separately. A gain in reward does not override more crashes.
- Separate model width from amount of experience, optimizer effort and extra computation at inference. Test persistent memory, motor symmetry, order of channels, hidden changes, stale or misleading information and actual measured inference time. Ensure that waiting can cost physical time.
- Check confidence on future outcomes. A tendency to wait in unfamiliar situations is useful only if it improves the measured result for its cost. Pretraining, thinking longer and using more parameters are all hypotheses.
- Weights remain fixed during a visit. Success would be evidence about learning from context. Offline post-training and transient memory do not establish lifelong learning. Distill extra computation only if we can verify its benefit.

### Measurement detail added after the independent timing check

The early reward in the direct and streaming control tables estimates the first five seconds from 80 ms averages. Five seconds falls halfway through cycle 63. We use 62 complete cycles and half the average of cycle 63. The exact mean of the first 40 ms of that cycle can differ. The full 20 s score and final 10 s score both end on cycle boundaries. The early column is descriptive and never selects a training recipe.

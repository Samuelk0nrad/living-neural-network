# Round 10 confirmation plan

22 December 2026. Recorded after the first synthetic pilot on fit 980 and before applying the learned methods to the fresh fits or evaluating the 170000 series of starts. Base training and generation can proceed independently. See the [common protocol](protocol.md).

## Primary contrasts

Use three primary comparisons with Live on the main seven-body decision cost.

1. `switch-value` predicts the signed difference in reward between the two recommended actions. This retains the original research question even though predicting who wins had a lower mean cost on the development simulator.
2. `sequence-value` estimates a common fraction of the live correction from a sequence of past outcomes. The first pilot nearly always chose Live. Keep it as a test of that tendency.
3. `relative-regret` can change the relative scores of individual commands. It had the lowest cost of its family on the first pilot. A comparison with `relative-regret-shared`, added after the pilot, separates using command-specific weights from changing the loss.

Require the primary tests and whole-visit conditions in the protocol. Apply Holm over these three comparisons. Test against the best constant blend and prior alone on the same histories. Require a consistent gain over the constant and over the matched history control before attributing a gain to the timing of adaptation. Shuffling reassigns histories over the eight starts within fit, body, delay and checkpoint, keeping the menu. For choice rules also compare with the exact expected reassignment of their binary switches among disagreements. For an order claim compare the ordered estimator to its order-free counterpart. Report uncertainty at the fit level. These additional controls and other methods, including subsequent responses to pilot saturation, are diagnostic.

## Data allocation and scoring

Each fit uses a fresh source model, identical example stream across methods and the same sequence of minibatch permutations keyed by fit. Choose the fixed weight on 16,384 separate generated examples per fit over 101 equally spaced weights from 0 to 1 inclusive, with the smaller weight winning exact ties. Compare to the controller using the smaller centered error of its forecasts for the last eight completed actions. These baselines have no access to the confirmation outcomes. All methods use the frozen Original base except Fit cross, which has its own matched training.

Use the same fresh starts for common decisions and controller-driven visits. Generate a separate stress visit on cable mechanics with new port layouts (3 sensors with 4 motors and 7 sensors with 3 motors), motor delays of 20 or 60 ms and later hidden changes. Pair actions and exogenous draws until evidence diverges. Report actual return separately from possibly corrupted feedback. In all stress comparisons identify the true event time offline only. A difference on the causal twin histories before conflicting evidence is a test failure.

The 160 ms decision cost, full driving, and stress tests answer different questions. Do not select one attractive subset. An extra model identified after opening the confirmation results needs new fits and starts for a new confirmatory claim. If no method qualifies, leave the live recommendation intact.

## Exploratory additions after the second pilot

The sequence estimator almost always took the correction in pilot 980. A second pilot on 981 compared a loss that penalizes mistakes at score crossings even for confident choices (`sequence-margin`) with an order-free control. An independent comparison allowed one further change in relative action values (`relative-residual` and `relative-direction`). These rules can extrapolate beyond the original forecasts. Include a second fixed control, `extended`, selected from −1 through 2 in increments of 0.01 on the same tuning split. These additions are diagnostic and do not change the three primary tests.

For the horizon comparison, duplicate the simulator and causal history for the two proposed commands. The first action is committed in each copy. All subsequent commands use the same frozen Live rule, responding only to outcomes within that copy, with a matching private sequence of menus. The two labels are average true reward over two and ten decisions (160 and 800 ms). Retrain `switch-value` on each label with identical batches and starting weights. Both future streams must match exactly when the two proposals coincide. Check the original visitor's complete dataset against its hash after the extra simulation.

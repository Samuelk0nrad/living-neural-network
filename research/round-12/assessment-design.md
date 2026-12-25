# Can it tell when its own forecast is likely to fail?

Added on 23 December after the independent reviewer checked the [development screen](selection.md), before training the three independent [action series](consequence-design.md). This is a descriptive reanalysis of those same questions. It adds no new outcomes to the training or selection rules. Keep the original action ordering and control comparisons.

## Ask the question the weights practiced

Each controller sends its direct command. Its immediate estimate is the probability of beating a random command. A separate call with the **same weights**, on a copy of the memory and the issued action, predicts the outcome and its own expected absolute error. That estimate includes uncertainty about unobserved physics, the accuracy of the model and, when applicable, the random baseline. No estimate reveals which of these caused the error.

For Parent and Early, measure the next 40 ms. For the other supervised forecasts use the next 160 ms. A 40 ms motor lag leaves no physical opportunity to change the first 40 ms, so every alternative ties on that horizon. We retain those questions and count a tie as half a win. For return-only continuations show the inherited 40 ms outputs as stale controls. Their readouts received no new prediction targets and the memory they read may have changed.

For an outcome target subtract the previous feedback. For a relative target subtract the realized mean of the final three independently sampled alternative commands. Compare the model's forecast with the result on its **own** trajectory. This random reference matches the training target. It adds irreducible sample noise to the measured miss. Different targets have different intrinsic difficulty. Compare each method with its own references.

## Accuracy, information and usefulness

1. Measure the average probability and actual fraction of wins, scoring each of the six comparisons separately by squared probability error (Brier score). Separately measure the predicted and actual size of the absolute forecast error and the squared difference between these sizes.
2. For each quantity predict a constant from all **other** starts of the same body, delay, model and training block. This baseline pools measurement times. It uses outcome labels that the live controller never sees.
3. Reassign predictions uniformly among starts at the **same** measurement time within each body, delay, model and training block. The expected increase in squared error is twice the mean product of centered predictions and centered observations within each group. This controls for age and body. A positive increase indicates local information even if the absolute level is wrong. A negative value means reassignment would help.
4. [Spending a search budget](breadth-design.md) is a separate test. Knowing that the first command is weak need not imply the model can choose a better alternative.

Report both delays separately. For intervals, first average the two delay results for a training block, then use the same paired 20,000-resample procedure as the action series. The twelve trained controllers are the independent units for each row. Comparisons among rows in the three series reuse parents. These are exploratory intervals without selection or new qualification tests.

## Do a few bodies dominate action ordering?

Use the same Parent histories, 21 unordered pairs of seven commands, 160 ms and actual absolute reward differences as the [primary ordering test](consequence-design.md). Compute each body's fraction of the sum of absolute differences. Then weight pairs by the same differences **within** a body and give each informative body equal weight. Report both the planned pooled score and the equal-body score. A zero-difference body has zero weight in the planned score and no identifiable order. A forecast tie gets half credit. This control uses the common history even for the methods above whose estimates of their own uncertainty are measured at 40 ms.

[Measurements](assessment.md) · [Action effects](consequences.md) · [Review](review.md)

# Follow-up plan for feedback reliability

22 December 2026, after inspecting the 170000 choice results. This is exploratory. The [original plan](confirmation.md) and its three tests stay fixed.

Switching from the prior's preferred command to the corrected one gained 5.01 units of short-term reward for each unit lost on the generated post-training histories. On the seven main transfer tests it gained 0.73 per unit lost. Even the centered generated goal favored the correction. Reweighting disagreements can make the learner more conservative and sacrifice recovery. This motivates an experiment on the data itself.

## Hold the learning algorithm fixed

Use separate development fits 984 and 985. Train the same three rules on 32,768 examples per treatment, with the same initial weights, minibatches, body draws, action proposals and visiting strategies. The chosen commands and the next observations can diverge. Keep the four generated physics families and all training layouts. No benchmark bodies, test scores, cable physics, extra features, event labels or method identifiers go into training.

1. Repeat the original generator as the control.
2. Vary how well the original model describes the task. Mix its fixed response to the actual sensor readings, with unit feature gain independent of history, into the objective by a continuous random amount. Keep the original hidden objective as the other endpoint. This deliberately favors the prior in some worlds. It is a teaching experiment, with circularity if tested only on the same reward generator.
3. Vary the reliability of the reports, independently of the true objective. Give each world an unknown level of persistent, temporally correlated reporting noise. Keep a fraction of completely clean reports.
4. Combine 2 and 3. Match all extra random numbers between treatments and between indistinguishable twins.

Measure held-out decisions on original targets and **independently defined** targets. For the latter, use a smooth Gaussian function of distance across all sensors with randomly drawn scale. Mix it with the original goal and use a separate noise stream. No teacher prediction enters this target. Evaluate on clean and uncertain reports separately. Preserve the two paired surprises in every treatment. The test of learning from history reassigns histories within the same fit, family, layout and decision checkpoint, leaving the current command scores untouched. It allows assignment across objectives and reliability levels. A winning target here could still exploit the body or situation rather than identifying a particular change.

Use mean missed reward against Live and against each rule trained normally. Also report costs versus prior alone and shuffled evidence. Treat agreement across both fits on the independent test and any deterioration on the original test as decision-relevant. A promising method would warrant a separate test on fresh controllers and starts. Two pilot fits cannot qualify a change to the live model.

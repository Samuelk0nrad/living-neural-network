# Round 11 candidate selection

22 December 2026. Recorded before running the native driving tests. See [protocol](protocol.md).

| Family | Nominee | Mean selected reward on the 4,096 development choices | Mechanism |
| --- | --- | ---: | --- |
| Frozen Rank | baseline | 0.291503 | Current symmetric radius-square directions |
| [Direct](direct.md) | direct-select | 0.294964 | Train the generator to improve the action likely to be selected |
| [Refinement](refine.md) | refine-slope | 0.293938 | Estimate a direction from nine rankings and shift the remaining draws |
| [Hybrid](hybrid.md) | hybrid-utility | 0.295754 | Learn a distribution from probe predictions and the recent record |

All nominations use fit 1000 and the `dev` simulator stream. Menus are evaluated from the same visited states. The development result favors commands near the motor limits. That may reflect a better marginal distribution, actual conditioning or overfitting. Later pilot repetitions and ablations cannot change these nominations.

For the diagnostic controls, replace the final positions with uniform draws, run direct-select with zero as its only external command, and retrain both learned rules while removing the completed record from the generator. The static hybrid still sees predictions that contain the world model’s memory. The static direct generator still sees random noise. All candidates use the same Rank rule for selection. All comparisons between these controls and the selected models are exploratory.

Before the first native evaluation, add one more diagnostic. The development pilots often chose nearly full motor strength. In the **corners** control send the same uniform draws as the uniform replacement through a sign function, giving each new motor coordinate either −1 or +1. This isolates an inexpensive distribution change. It is a control for the learning claim and is never a promotion candidate.

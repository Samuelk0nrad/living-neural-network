# Diagnostic · Does calibration switch off the correction?

This is a **post hoc** question, recorded on 22 December 2026 after
the main decision study and before collecting these measurements.
It cannot change the [calibration test](calibration-protocol.md)
or qualify a model. The forward and backward interventions there
are the controlled comparisons. These counts can help interpret them.

Take all seven frozen networks from each of the twelve calibration
seeds. Apply the same live computation everywhere, even for networks
trained with a different loss. Measure **the final fits used to rank
commands**. Exclude the two preliminary fits that estimate the mixing
weight. The prior and the mean adjustment remain active even if the
part of the correction that varies with the command is switched off.

- **Off** means the slope multiplier is zero for every window
  contributing to this decision.
- **Full** means it is one for every contributing window.
- **Partial** includes interior multipliers and mixtures of windows
  with different multipliers. Ignore a window with zero mixing weight.
  Before there is enough feedback, use only the short window.

Use exact clipping endpoints. Record prior and observed reward standard
deviations over the last eight valid outcomes as a scale check. Count
states separately with and without a complete eighteen-outcome history.

1. For each training seed, regenerate the first 1,024 visits in each
   of its four layouts. Take every sixteenth visit starting with
   index zero and all eight decision prefixes per visit. This gives
   24,576 training examples across all seeds, balanced over training
   families. The long histories are from the same real paths even
   when a network only used the short part during training.
2. Repeat those measurements on the 10,752 common evaluation choices.
   Verify the drivers and all scores, including the copies without
   slope calibration, against the saved decision experiment. For
   each model and state, measure its missed reward, the same cost
   with measured endpoints, and the difference from Original on
   those exact choices. Sum the signed differences across states
   to recover the full gap. Compare the same model with slope
   calibration bypassed, using the original state assignment.

A model changes its own state assignments when its features change.
State counts and conditional costs are descriptive, even on identical
decisions. A shift in the counts cannot prove a gradient shortcut.
The generated training paths and the driver's paths differ in many
ways, including goals, actions, mechanisms, timing and visit length.
These are frozen-weight measurements, not optimization traces.

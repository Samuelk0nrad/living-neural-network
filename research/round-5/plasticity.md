# Continual plasticity rules

This module compares six small update rules for the same predictor and one
continuous lifetime. Every update uses only an actual transition passed to
`Plasticity.observe(past, action, delta)`. Candidate or imagined transitions
must never be passed. `past` is the causal context that preceded the command;
the returned observation change is `delta`. The wrapper copies each transition
before retaining it, so callers can reuse their input buffers.

| Method | Rule | Control it provides |
|---|---|---|
| `online` | Pilot Adam at 0.001, fit the latest 32 transitions on every observation. | Exact pilot reference. |
| `frozen` | No optimizer or data retention; weights do not change. | Measures adaptation against the same starting predictor. |
| `slow` | Same rolling fit, with Adam rate 0.0001. | Tests whether smaller steps reduce destructive adaptation. |
| `replay` | Reservoir-sample up to 256 transitions from the lifetime; update on a seeded sample of up to 32. | Retains a bounded, approximately lifetime-wide memory. |
| `anchored` | Rolling fit plus an L2 gradient toward all weights at birth (coefficient 0.01). | Tests simple parameter anchoring as a forgetting control. |
| `adaptive` | Rolling fit with pilot Adam rate scaled by `clip(1/(1+loss), 0.1, 1)`. | Makes high-error batches cause smaller steps while retaining a nonzero learning rate. |

All weights and biases remain trainable in every non-frozen method. Adam state
starts fresh for each `Plasticity` instance, including when the predictor was
loaded from pretrained weights. The ring and reservoir are bounded. Replay
sampling is reproducible for a given seed. No method receives body identity,
phase labels, resets, or simulator state. `past` may be a flat vector or a
two-dimensional frame, which stays two-dimensional in each model example.
Replay keeps a single bounded reservoir across shapes and samples only rows
compatible with the current transition. Other methods also select compatible
rows from their bounded update history. Thus input and output channel counts
can change in one lifetime when the supplied model can accept those shapes;
the plasticity layer does not rebuild or reset a model whose architecture
cannot. An optional `rate=` overrides the Adam rate. The predictor's existing
loss and gradient routine defines the training objective.

These are controlled candidate strategies, not established improvements.
Anchoring can block useful movement as well as forgetting. The adaptive rule
uses in-sample batch loss as a conservative step-size signal, not a calibrated
uncertainty estimate. A bounded reservoir can omit rare but important events.
The experiment should compare prediction and behavior on separate held-out
panels, including retention of earlier skills after later bodies, before
selecting a default.

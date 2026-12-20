# Stream-state probe · carrying training state across minibatches

## Question

Does the existing two-wire GRU learn more useful recurrent state when training
carries its terminal state between minibatches instead of restarting each
minibatch from zero? Cross this with ordinary versus single-switch pretraining
to test whether cross-batch state helps independently of switch exposure or
specifically helps the model learn through changed contexts.

## Matched pretraining

Use the existing GRU with 3,750 parameters, six new initialization seeds
180–185, and the same 4,096 generated episodes of 32 transitions per seed in
all four conditions:

| Condition | Episode transform | Initial hidden state per minibatch |
| --- | --- | --- |
| `ordinary` | Original episodes | Zero |
| `single` | Existing one-suffix switch transform | Zero |
| `stream` | Original episodes | Carried across batches and epochs |
| `both` | Existing one-suffix switch transform | Carried across batches and epochs |

Keep the existing six epochs, batch size 32, learning rate, optimizer,
initialization, and deterministic episode order. Each epoch uses the existing
seeded permutation; the same permutation is used for corresponding conditions.
The 4,096 episodes make 128 batches per epoch and 768 optimizer updates total.

For `stream` and `both`, begin with 32 zero hidden vectors, one per lane. For
each batch, run `GatedModel.predict_sequence` with the incoming hidden states
and actual batch actions/observed changes. Save the batch's terminal states
from this pre-update forward pass, detached as ordinary NumPy values. Compute
the existing 32-step batch loss and gradients from the same incoming states,
apply one optimizer update, then pass the saved pre-update terminal states to
the next batch. Keep this state through epoch boundaries. Backpropagation ends
at each batch: no gradient crosses between the 32-step episodes or minibatches.
No state is derived from the next batch before it is encountered, and no
evaluation data or reward is used in training.

The carry conditions perform one additional `predict_sequence` forward pass
per minibatch to obtain terminal state using the pre-update weights. Report
this cost as 768 extra 32-step batch forwards for each carried-state model;
the reset conditions call the original fitter and add no forwards or state
bookkeeping.

## Evaluation

Evaluate every condition with frozen and slow online updates using four paired
cases per initialization:

- **Returns:** the existing A → B → A → C → B → A route, test seeds 25000–25023.
  Use the shared command schedules and report absolute first-five-second
  rewards on returns, actual-minus-no-gap reward, complete visits, crashes,
  and source RMSE before and after each life.
- **Fresh arrivals:** six new arm or delayed-arm bodies, test seeds
  25100–25123. Report continuing-minus-fresh early reward on every arrival.

The primary question is whether `stream` improves both slow-update return
control over `single` and carried-minus-fresh early reward on arrivals. The
other conditions and frozen evaluation identify main effects and separate
pretraining changes from online weight updates. Share each test seed across
conditions; report per-initialization results and paired outcomes.

## Research basis

Language-model training with truncated backpropagation through time commonly
passes recurrent state across sequence chunks while detaching the gradient at
chunk boundaries. This probe applies that established training pattern to the
existing GRU and asks whether the carried state improves physical-control
pretraining; the cited language-model results do not establish that it should
help here ([Merity, Keskar & Socher, *Regularizing and Optimizing LSTM Language
Models*, ICLR 2018](https://arxiv.org/abs/1708.02182)).

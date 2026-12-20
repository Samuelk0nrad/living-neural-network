# Memory probe · switch timescales and state carry

## Question

Does pretraining a shared two-wire GRU on unannounced changes at several
timescales improve control on later context changes? Separately, how much of
its return behavior comes from the recurrent state carried across visits,
compared with changes to its weights during the intervening visits?

## Matched pretraining

Use the existing width-32 GRU (3,750 parameters) and the existing generated
two-sensor/two-motor episode source. Every condition uses the same six
initialization seeds (80–85), 4,096 episodes of 32 transitions per seed, six
epochs, batch size 32, the same optimizer and learning rate, and the same
training sample generation. Compare:

1. **Ordinary:** intact episodes.
2. **Single switch:** the current Round 5 transform, swapping one complete
   action/change suffix at a random cut from 8 through 24 within groups of 32.
3. **Multiple switches:** divide each episode into four 8-transition blocks.
   At each block boundary, permute complete action/change blocks among the
   same group of 32 episodes with a seed-derived derangement. Keep each action
   paired with its observed change. Each time-position block contains the
   same multiset of training transitions as the ordinary condition.

The model sees no switch marker or body identity. For transformed episodes,
observations are reconstructed from the permuted changes starting at zero,
matching the current GRU fitter, which trains on changes rather than absolute
position. No artificial transition is added, dropped, or used as a target.

## Research basis

Fast-Slow RNN work motivates representing temporal structure at multiple
timescales, but it does so by adding a multiscale recurrent architecture. This
probe instead holds the GRU fixed and varies only the switch timescales in its
training sequences, testing whether the existing shared model can learn more
useful state without extra parameters ([Koutník et al., *Fast-Slow Recurrent
Neural Networks*, NeurIPS 2017](https://papers.nips.cc/paper/7173-fast-slow-recurrent-neural-networks)).

## Evaluation

For every trained model, evaluate frozen and slow online updates on four paired
lives per initialization for each of two settings:

- **Returns:** the existing A → B → A → C → B → A route, seeds 15000 onward,
  four lives per initialization. Use the existing fixed 15% exploration draws
  (first eight decisions random on the whole life), planning horizon, candidate
  grid, paused-body state and no-gap shadow comparisons.
- **Fresh arrivals:** six new arm or delayed-arm bodies per life, seeds 15100
  onward, four lives per initialization. Keep the existing fresh-start
  comparison and opening eight random actions.

The one-step returns, first five-second means, complete-visit means, no-gap
differences, arrival carried-minus-fresh differences, crashes, prediction
retention, and per-initialization results are retained. The primary return
outcome is the mean of first-five-second reward on the three returns. Arrival
outcome is reported separately.

## State-carry diagnostic

At the start of each returning visit, fork the continuing learner and a copy
of the exact paused body. One branch retains its recurrent hidden state; in
the other, clear only the hidden state. Both retain identical current weights,
optimizer state and recorded online-learning rows, and receive the same
pre-generated 50 real action/exploration draws for that visit. Run the reset
branch on its private body copy and never feed its observations or updates
back to the continuing learner. This is a diagnostic counterfactual, excluded
from the real lifetime score and from all future route state. It isolates the
short-horizon effect of carried recurrent state at return, conditional on the
weights already learned by that time. Both diagnostic branches hold weights
fixed for those 50 steps so their difference isolates hidden state; the normal
frozen/slow lifetime comparison remains the measure of online weight-update
effects.

No reset or switch information is provided to a scored controller. There are
no tether bodies, task labels, expert commands, or held-out evaluation data in
training. The study is a development follow-up and does not replace the
reserved-family confirmation.

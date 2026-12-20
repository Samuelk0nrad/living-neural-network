# Cadence probe · switch count versus switch timing

## Question

The first multi-switch follow-up found that one switch outperformed three
switches for slow-update return control across all six initializations. That
comparison confounded switch frequency with cadence: the single-switch cut was
random, while the three-switch cuts were fixed. This follow-up crosses those
two factors to test whether performance tracks the number of switches, the
regularity of their timing, or their interaction.

## Matched pretraining

Use the existing width-32 GRU with 3,750 parameters. For each of six new model
seeds, 140–145, generate the same 4,096 episodes of 32 transitions for all
conditions. Use six epochs, batch size 32, the existing optimizer, learning
rate, and random batch order. Include these five conditions:

| Condition | Switch boundaries (between transitions) |
| --- | --- |
| Ordinary anchor | None; intact episodes |
| One, fixed | 16 in every group |
| One, varied | One group-specific boundary sampled uniformly from 8, 12, 16, 20, 24 |
| Three, fixed | 8, 16, 24 in every group |
| Three, varied | Three group-specific boundaries sampled uniformly without replacement from 4, 8, 12, 16, 20, 24, 28, sorted into time order |

Every condition uses one common donor construction. Divide episodes into groups
of 32. At each boundary, draw a seeded derangement assigning each recipient
episode a different source episode for the next segment. At later boundaries,
also require each recipient's new donor to differ from its previous donor.
Copy complete action and observed-change pairs from that donor. At every
time-position, the source assignment is a permutation, preserving the
multiset of observed transitions and actions. Reconstruct each transformed
episode's positions by cumulative sum from zero, as the existing GRU fitter
trains on observed changes. No switch markers, labels, extra transitions, or
test observations enter training.

Donor permutations use a seed stream keyed by initialization, group and
boundary index. Cut schedules use an independent seed stream. Fixed and varied
timing conditions therefore use identical donor permutations at each shared
boundary index; only the cut positions change.

This gives a direct 2×2 comparison of switch count (one or three) and timing
(fixed or varied). The ordinary model is a reference for exposure to any
switching. Seeded data and donor streams are derived from initialization and
condition so results reproduce exactly; examples, optimizer steps, batch
size, passes, initialization, and network shape remain matched.

## Evaluation

For each model condition, run frozen and slow online updates on four paired
cases per initialization:

- **Returns:** the existing A → B → A → C → B → A route, test seeds 21000–21023.
  Compare the three return first-five-second means and actual reward minus the
  no-gap paused-copy reward. Keep absolute rewards, full visits, crashes, and
  source RMSE before and after each life.
- **Fresh arrivals:** six new arm or delayed-arm bodies, test seeds
  21100–21123. Compare the continuing learner with its independent fresh copy
  on every arrival, with identical eight-action opening warm-up and command
  draws.

Each test seed is shared across every cadence condition and both update rules.
The primary outcome is slow-update return reward and its no-gap difference;
fresh-arrival reward is reported separately. Frozen controls show the effect
of changing the pretraining cadence without online weight changes. Report
each initialization and all paired outcomes; visits within a life are not
independent replications.

## Research basis

Work on neural-network learning with interleaved tasks reports that the
sequence and spacing of training contexts can change retention and
switch-related costs. It motivates testing cadence as a separate factor, but
does not determine the expected result in this physical-control setting
([Mayo et al., *Multitask Learning Via Interleaving: A Neural Network
Investigation*, CogSci 2023](https://escholarship.org/uc/item/3tb956hb)).

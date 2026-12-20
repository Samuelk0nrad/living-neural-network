# Progression on new bodies

This paired development measurement asks whether one learner becomes a better
learner on later, previously unseen bodies. The uninterrupted learner visits
six independent arm and delayed-arm instances in alternating order. Seed parity
reverses the starting body. On each visit it is paired with an isolated clone
of the untouched birth agent on the same body seed and command schedule.

Both learners receive the same first eight random commands on every visit.
Those observations fill the eight-position causal history before either learner
can select active control. The continuing learner keeps its learned weights,
optimizer and recent transition history between visits. Each isolated learner
starts from the same pretrained weights and original optimizer state, with no
recent history. Isolated copies never update the continuing learner.

For each visit the record contains first-five-second mean reward, whole-visit
mean reward, late-visit mean reward and crashes for both learners. Exact
agreement on the first visit checks the paired implementation. Later differences
measure the effect of prior experience on control of new bodies.

This measurement does not establish that the update rule itself improves as a
learner. Prior experience can condition later responses through changed weights,
optimizer state or retained history without changing how the algorithm learns.
The paired difference also combines these effects. It covers only the ordinary
and delayed arms, six visits and the specified control budget.

The planned screen uses test seeds 7000 through 7047 with six new pretraining
seeds 10 through 15. Each test life uses six visits of 200 decisions. Keep all
per-visit outcomes and report each pretraining-seed mean.

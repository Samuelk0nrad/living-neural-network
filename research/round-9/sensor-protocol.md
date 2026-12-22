# Follow-up · Where should sensors interact?

22 December 2026. Registered before generating these new data. The
first seven complete [decision blocks](protocol.md) gave Cross lower
cost than Original in only two fits. This rules out ten wins in
twelve. Cross still looked better on average than Local, which
changes each sensor independently. The whole-visit sensor results
were incomplete. That distinction matters. Extra nonlinear features
could hurt both methods and still make Cross look useful relative to
Local. We need an improvement over the plain network.

## Split the change without adding another estimator

The shared features serve two roles. Their sum predicts a reward
before observing evidence from the current visit. Their inner
products also determine which real observations help correct
a new prediction. Modifying both roles together could improve one
and damage the other. We will separate these effects and also test
a single transformation after symmetric pooling.

For the existing 24 features hᵢ of reading i after the motion gain,
let uᵢ = hᵢ × (1 + tanh(cᵢ W)). The same matrix W starts at zero
for every treatment. Local takes cᵢ = hᵢ. Cross takes the average
over all other readings at that instant. Both use the same number
of weights. For Pool, average **all** the hᵢ, apply the shared gate
once and multiply the normalized sum by this vector. The operation
is equivalent to using this same average for every cᵢ. It lets the
network respond nonlinearly to the pooled set before the readout,
as motivated by [Deep Sets](https://arxiv.org/abs/1703.06114).
There is no ordering, sensor ID or body label.

| ID | Input to the prior | Input to the fitted correction |
| --- | --- | --- |
| original | h | h |
| local | Local | Local |
| cross | Cross | Cross |
| prior-local | Local | h |
| prior-cross | Cross | h |
| fit-local | h | Local |
| fit-cross | h | Cross |
| prior-pool | Pool | h |

The first three repeat the first study. The network jointly learns
the same movement and reward predictions in every case. The changing
features affect both training and deployment. The rule for fitting
the correction, applying the slope and selecting history length is
unchanged at deployment. We use **Original** training throughout
to avoid the known slope regression. No parameters or side inputs
are added beyond the same 576 weights. Check that the unmodified
branch yields the original values and gradients at fixed inputs,
that the two shared gates are symmetric under renaming sensors,
and that training matches the CPU estimator.

## Evidence required

Use training seeds 940–951, starts 148000–148095 and resampling
seed 9409. Use the same training resources, 10,752 paired decisions
with fresh Original drivers, 20,000 bootstrap samples of the twelve
whole fits, delays, transfers, goal changes, motor switches and failure
checks as [the main study](protocol.md).

Compare Prior cross, Fit cross and Prior pool against Original with
the same Holm-adjusted sign test across these three planned tests.
Each needs lower mean decision cost, a paired 95% interval below
zero, at least ten paired wins and adjusted p at most 0.05. Credit
interaction only if it also beats the corresponding Local version
with ten wins and an interval below zero. Pool’s same-size comparison
is Prior local. Also report the repeat controls, changes against
altering both roles and differences between the two shared priors.
These other comparisons are diagnostic. Check that a gain survives
omitting each body. A recommendation still requires both visit gains
with ten wins each, no protected loss and no extra ordinary failures.
Keep this evidence separate from the primary and calibration tests.

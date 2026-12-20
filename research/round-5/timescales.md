# Two-timescale online updates

## Objective

Test whether generic transient updates with selective persistence retain useful changes while reducing interference over a continuous life. The learner sees only the current real transition and a bounded recent window.

## Variants

Each parameter is the sum of a slow reference and a fast displacement. Fast displacement is decayed by 0.99 per observation, giving an e-folding time of about 100 transitions and a half-life of about 69 transitions. It receives a gradient update from at most the latest 32 compatible transitions using the same bias-corrected Adam arithmetic and 0.0001 default step as the plain slow learner.

`fast_only` keeps the slow reference fixed at birth. It tests whether a decaying transient can adapt briefly and return to the original predictor.

`consolidation` compares gradients from successive individual observations. For each parameter, nonzero sign agreement updates an exponential agreement estimate at rate 0.01. Agreement transfers a small fraction of fast displacement into the slow reference and reduces that displacement. The observations are disjoint, and the later observation is not available during the earlier update.

## Rationale and limits

Transient changes provide a reversible response to recent evidence. Consecutive gradient agreement is a cheap causal proxy for repeatable evidence and permits parameter-level persistence. Chance agreement is possible, especially with few or correlated observations, so persistence should be interpreted cautiously. Agreement is not proof of stable context or useful transfer. A single global parameter set may mix incompatible bodies. There is no body label, routing, task switch or special physical rule. No private exam or held-out evaluation data should be used.

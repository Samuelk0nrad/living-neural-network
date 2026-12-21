# Can past prediction errors tell us when to remember more?

21 December 2026. A [fixed reward window](reward-window.md) longer
than eight consistently improved ring feedback, yet every longer
choice reduced moving-goal benefit by more than 0.05. This follow-up
keeps the existing model, weights, sensor gains and motor history
fixed. It tests a change to the shared temporary regression.

## Estimate the useful contribution from older rewards

At a decision, hold out the last one, two or four measured outcomes.
Using the same current sensor gains, fit the reward correction on the
previous eight outcomes. Repeat with the previous 16 or 24 outcomes.
Neither fit uses the rewards held out. Predict the held-out rewards
given their recorded sensor values. This evaluates the reward map
conditional on the motion that actually occurred. It is not a forecast
of the sensor readings.

Fit one scalar coefficient by least squares to blend the short and
long estimates on these observed examples. Constrain it to [0,1] and
choose the short fit if both estimates coincide. Refit each horizon
up to the current time, including the formerly held-out outcomes,
and use their weighted correction in the existing planner. Use the
ordinary eight-row fit until a long fit can use an extra measurement.
No simulator copies, body identity, known target, command alternatives
or future measurements enter the coefficient. This changes neither
the network nor training. It does cost extra linear solves.

## Selection and testing

Compare six choices on the same six development weights and starts
as the [fixed windows](reward-window-protocol.md). Include eight
as the reference and nine as the intervening fixed length that was
missing between eight and ten. Require the exact same eligibility
criteria for all seven alternatives, including nine. Rank by the
smaller of the ring and ring benefit gains, then summed ordinary
and delayed improvements, then shorter history, then fewer held
observations. Report every setting and stop if none qualify.

If one qualifies, lock the choice before a test on 66000–66095.
These starts remain unused because no fixed window in the previous
study qualified. Use the same [independent comparison and decision
rule](reward-window-protocol.md) with fit 341, both original controls,
the same eleven bodies and the same resampling scheme. No further
tuning or fallback on these starts. A pass would apply only to the
specific combination of file and control rule.

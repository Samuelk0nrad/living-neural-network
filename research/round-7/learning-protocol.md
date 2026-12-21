# Can we improve transfer by changing how the same weights learn?

The [larger models](scale.md) often made [better forecasts](unseen.md)
without choosing better actions. We will test two explanations before
changing the planner or adding any new parts to the deployed network.
This protocol follows the first GPU comparisons. It uses their
development starts again and reserves fresh data for confirmation.

## Change the step size as the network gets wider

A hidden unit in a wider layer receives updates through many more
weights. A fixed Adam rate can change its output much more even when
the initial predictions are similar. The [first-update probe](width-evidence.md)
measures this effect on training data before any optimization.

For each of Medium, Large and Largest, train the original, attention
and signed predictors. Compare the saved common rate with the two
multipliers below. Change the step **after** Adam scales it, without
changing the moment estimates, initialization, schedule, loss or
precision. For each of these tensors multiply by
`(small fan-in / current fan-in) ** p`.

- Use the hidden width for the shared hidden matrix and the final
  movement readout. Small has 48 original or 41 retrieval units.
- Use the total projection width for the attention or signed output
  projection. Small has 16 projection units.
- Leave every other tensor alone. Compare `p = 0.5` and `p = 1` with
  the existing `p = 0` fits. Small would have identical steps.

This gives 108 new fits plus 54 controls. The main question is whether
an adjustment improves control over the same architecture at the same
size. Report the three sizes separately. Do the changes help both
timings more often as the networks get wider?

## Show the same experience with different goals

The ordinary two-step objective asks how one action changes reward
relative to zero drive. A model can often guess which action is better
using the current readings alone. Some goals require evidence from
past rewards. Test whether presenting *the same motion* with two
reward histories teaches the network to use this evidence.

For Small and Large, train all three predictors with two different
sources of additional labels. In all cases keep the original training
examples, motor commands, reads, hidden physics and split of centered,
shifted and reached objectives. No goal, channel index or variant flag
enters the controller. No later measurements enter a history.

- **Opposite**. Reverse the sign of the hidden displaced target.
  Centered and reached examples retain the same labels.
- **Source**. On the half with independent goals and at least four
  sensors, select two distinct readings uniformly, excluding both
  orders of the old pair. Use these two readings for the whole visit,
  with the original goal and distance function. This can change which
  aspect of the motion earns reward. Leave the other examples alone.

For each source compare the two losses below against unchanged training.
The motion forecast is shared. Each history has its own reward residual
and the same measured readings. Average the two squared reward errors.
Let `d` be the two-step error in the reward advantage, using the existing
factor 1/4. Use the same loss coefficient as before.

1. **Labels**. Average the two squared errors in advantage,
   `J = (d1² + d2²) / 2`. This is equivalent to training on both goals
   with the usual objective and no extra updates.
2. **Contrast**. Where the reward streams differ, use
   `J / 2 + (d1 − d2)² / 4`. For two uncorrelated errors with
   mean zero, this has the same expected value. This shifts
   emphasis from the shared error to the difference between goals.
   Preserve `J` exactly on unchanged rows.

This gives 144 new fits and 36 controls. Compare each treatment with
the saved single-goal model, and compare Contrast directly with Labels
on identical data. Require the same development checks against Labels
before attributing any advantage to the new loss. A gain in one of
these controlled comparisons does not by itself establish that the
model has learned to infer arbitrary goals.

## Compare under one control budget

Both studies reuse the [GPU study](scale-protocol.md) seeds 340–345
and their four starts each. All new fits see the same 32,768 generated
lives, eight passes, 8,192 updates, 256 paired forks per update. Save
the fingerprints of physical data, labels and weights, training times
and every evaluation record. Check all unchanged models against the
previous archive. Use Adaptive 8/16 for every GPU model. Each controller
chooses from the same proposals, once per 80 ms, for 20 seconds on each
of seven bodies under ordinary motors and a 40 ms motor delay.

Choose **at most one recipe in each study** using the existing
[three-reference rule](physics-protocol.md). The references are CPU
Fixed 8, CPU Adaptive 8/16 and the unchanged GPU model of the same
type and size. Against each require positive ordinary and delayed
mean changes, at least four of six positive paired fits at each
timing, and positive combined change after leaving out any one body.
Rank by fewer consistent losses, then fewer increases in ordinary
failure counts, then higher worst timing gain across these comparisons
and finally case name. No selection by forecast loss or by inspecting
the four additional bodies. Stop a study here if nothing qualifies.

## Reserve independent confirmation

Commit each choice before retraining. For width use training seeds
740–751, starts 102000–102095 and resampling seed 7325. For the
paired goals use 760–771, 104000–104095 and 7328. Use eight starts
per new fit across eleven bodies, with the same three independently
retrained references and zero commands. Apply the [independent
checks](scale-protocol.md) to all three comparisons, including
failures, timing and goal changes. Resample whole fits 20,000 times.
These are separate exploratory tests of two hypotheses. No saved
checkpoint or live default will be selected from either test.

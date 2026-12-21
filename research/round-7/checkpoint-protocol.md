# Is there a stronger existing model to watch?

This question concerns one trained file. A better file does not
establish a better training method. Keep the architecture and model
training tests separate. Do not select any of the new architectures
here or train anything new.

## Screen the existing controllers

Consider the three most recent sets of twelve independent
[control](../round-6/control.md), [motion reference](../round-6/motion.md)
and [history reference](../round-6/history-results.md) weights trained
by the same recipe, numbered 460–471, 480–491 and 520–531. Also include
all six 340–345 development files. Compare both the ordinary eight
outcomes and the adaptive 8/16 rule for every file. This gives
84 combinations including the two current leaders. The old tests
inform this design. Use 16 new shared starts, 88000–88015, for every
combination. Use seven equally weighted primary bodies, two timings,
20 seconds, 5,000 proposals and the existing 80 ms decision schedule.
Each file must drive every body with the same rule.

Rank by the smaller gain over **Adaptive 341** at the two timings.
Break ties by fewer kinds of increased ordinary failures versus
the default 460, then larger combined reward, smaller training seed
and finally prefer fixed eight. Report all candidates. Do not use
additional bodies or goal checks to select a checkpoint.

## Evaluate one challenger

If the leading combination improves both means over Adaptive 341,
commit it before testing. Otherwise keep Adaptive 341 as the model
to try for mean reward. Reserve 89000–89095 for one comparison of
the selected file against Adaptive 341 and the default 460. Use
[the earlier 11-body file protocol](../round-6/selection-protocol.md),
both timings, the same feedback tests and 20,000 paired resamples
of complete start IDs with `default_rng(7310)`. Show failures even
if the candidate loses. To recommend the new file for mean reward,
both seven-body gains versus Adaptive 341 must have positive lower
95% limits. To change the default, also require the original full
decision rule against 460 and no clear ordinary loss larger than
0.05 against Adaptive 341 on any body or changed-goal check. Do not
substitute a runner-up if the fresh test disappoints.

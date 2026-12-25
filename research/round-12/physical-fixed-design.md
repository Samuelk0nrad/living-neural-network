# How do the saved flight controllers compare on fresh starts?

[Physical practice](coverage-design.md) · [Refinements](refinement-design.md) · [Fixed-file rules](duration-fixed-design.md) · [Live examples](live.md)

Registered before scoring **1380000–1380095**. The first two coverage blocks, physical practice pilot, and interim development checks were available. Longer practice helped flight on the development starts while other skills deteriorated. At 512 updates the first rehearsal check showed no clear advantage. The [earlier reference experiment](frequency-fixed.md) showed that a particular saved file can behave differently from the average of twelve trained models. Use the exact files the viewer runs. The first training seed is fixed for each method irrespective of its result.

## One nominated file

Nominate **Preserve from fit 1240**. Its longer training includes a penalty for changing the parent's actions on ordinary practice histories. This is a plausible way to retain previous skills. The separate [blind test](blind-design.md) keeps Lag as its original candidate. These are different questions on different starts. A failure here cannot be rescued by choosing a different file afterward.

| Controller | Viewer key | Fit | Command interval |
| --- | --- | ---: | ---: |
| Fit 460 | `candidate` | 460 | 80 ms |
| Rank | `r10-rank` | 1020 | 80 ms |
| Long Changing | `r12-long-changing` | 1240 | 40 ms |
| Lag | `r12-lag` | 1240 | 40 ms |
| Focus | `r12-focus` | 1240 | 40 ms |
| Extended | `r12-extended` | 1240 | 40 ms |
| Preserve | `r12-preserve` | 1240 | 40 ms |
| Varied | `r12-varied` | 1240 | 40 ms |

## Fixed comparisons

Use the [ordinary fixed-file procedure](frequency-fixed-design.md), checking each direct controller's training ancestry, numerical arrays, time, number of updates and action history. Keep every controller's memory fresh on each visit. All files see the same starts, bodies, wiring and motor delays. Each contrast averages 20 seconds over the seven primary bodies at 0 and 40 ms. Use twelve consecutive groups of eight starts. Use one-sided exact sign tests dropping ties, Holm adjustment over all twelve direct-controller comparisons with the two older references, and 20,000 paired block resamples with seed 12009. Require positive mean and lower limit, at least ten wins and adjusted p below .05.

Against each reference require positive mean and at least ten wins at each delay separately. Veto a higher ordinary failure count for any body that counts failures, or a negative mean with at least ten losses on any of the [21 protected outcomes](confirmation.md), including hidden reversal. Show Preserve against the other continuous controllers on ordinary control, delayed and immediate planar flight, and the final ten seconds after reversal. These comparisons are descriptive. A fixed file comparison measures variation in starts. [Twelve independent training blocks](refinement-design.md) address repeatability across trained models. No result here changes the default.

A zero command still generates lift. Separate physical studies supply this reference, the privileged controls and the 60-second follow-up. This comparison uses the unchanged fixed-file evaluator for consistency with earlier controllers. New replays use `python -m lab.continual.loop.physical_fixed --replay --jobs 6` after setting the environment in the [reproduction guide](reproduce.md).

# Which files are compared after moving training to the GPU?

[Original coverage](coverage-design.md) · [Refinements](refinement-design.md) · [Learning from falls](recovery-design.md) · [Practice order](batching-design.md) · [Restarts](restart-design.md) · [Changes](changing-design.md)

Recorded on 25 December before running the new GPU implementation, before scoring any of the four follow-up panels and while the two unseen bodies remained sealed.

## Reason for the change

The processor reached 100°C under concurrent training and evaluation. We paused all five CPU training jobs. The three jobs feeding the GPU could run on one efficiency core while the card stayed busy. We reduced the load, kept the original CPU work on a restricted set of efficiency cores and moved the follow-up training to the GPU. This is a hardware decision. The controller, eligibility criteria, hypotheses, number of independent fits, training examples and evaluation starts remain the same.

At the change there were eight complete blocks of the original study, four more original weights from block 1248 and eleven completed but unscored follow-up weights. The latter are archived separately under `development/cpu-prefix` for provenance. Twin, Swing and Gentle finished on 1240, 1241 and 1246, Twin also finished on 1247 and Attached finished on 1240. Partial checkpoints for Twin 1242, Swing 1247 and Attached Focus 1240 reached 768, 768 and 128 steps respectively. We exclude every CPU follow-up from the registered comparisons and retrain every fit from its original parent. No follow-up result was used to choose which weights to keep.

## Two sets of controls

Numerical changes can change simulated contacts, commands and later states. The [precision check](review.md) demonstrates why a control needs the same execution path. A GPU run is a new fit even when its random inputs match.

| Measurement | Which Lag and Focus files it uses |
| --- | --- |
| Original six-way coverage, transfer, state distance, numerical derivative check and original history comparisons | Original CPU runs |
| Refinements, their transfer test, learning from falls, practice order, restarts and changing worlds, including their flight and adaptation visits | New GPU controls, paired by parent and exogenous draws |
| Fixed viewer files and the 19 sealed conditions | Original CPU Lag and Focus, plus the designated GPU follow-ups |

The new controls have distinct paths and digests. Share a control across follow-ups only when the recipe is identical. Never average CPU and GPU versions. Start all GPU runs from the same original frozen Long Changing weights, with fresh AdamW moments. Draw exogenous parameters and events on the CPU in the original order, including opportunity tapes and quotes. Keep the same world and record of the last packet across windows. Use the same objectives, bounds, 0.5 global clip, optimizer schedule, full 80 rows and 64 intervals as each registered recipe. Use the same GPU matrix precision and fused optimizer for both sides of each training contrast. Verify continuation from saved groups and compare captured and eager training before relying on the results.

Keep the sealed primary result tied to the original Lag files. The additional six conditions were already exploratory. The exact-file test assesses a particular set of installed files. Comparisons across devices in the development curves, exploratory history checks and fixed or sealed comparisons describe those files. They cannot isolate the effect of a training recipe. The two sets of controls add no new entrants to the sealed test. Keep its tasks hidden until the original panel of file hashes is frozen.

## Interpretation of the auxiliary loss

The collaborator revisited the proposed conflict between the flight and ordinary prediction gradients on one parent. When commands and context were controlled, even the sign of the estimate depended on the comparison. We withdraw that pilot as evidence for interference. The predeclared Quiet intervention remains an independent test of removing **all** auxiliary training on the rig. The experiment cannot by itself assign a result to particular forecasts.

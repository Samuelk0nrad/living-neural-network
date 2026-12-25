# Do longer training and goal variation work together?

Recorded on 23 December at 21:16 UTC before any of these continuations or measurements. We had results for six of eight [longer runs](capacity-design.md) and all twelve [goal comparisons](utility-design.md). The first six longer runs all improved steering. Occasional hidden goal changes during training gave better balance between ordinary steering and adapting to a reversal than frequent changes. We chose the combination on that evidence. These training families are familiar. All comparison starts here are new.

## Match the training histories

Use all twelve paired seeds 1240–1251. Short is the original 128-wide physics-first controller, with 2,048 physics, 6,144 goal and 3,072 online updates. Long stretches all three schedules by four. Reuse the eight existing Long parents. Train four more for this comparison only. Keep the eight-block scaling results and every earlier fixed-file comparison unchanged.

From each parent train two more files with the exact [goal study](utility-design.md) schedule. Reuse its 3,072 updates, 64 lives of 80 packets per update, layout cycle and learning rate. Use the same stream 1060000 + b for all four continuations in block b starting at zero. Visible uses variety 10. Mixed uses variety 13, with unannounced hidden offset changes in 20% of practice lives. The possible changes, input wires and random draws are matched within blocks. Actions, physical histories, rewards and gradients can diverge. There is no new inference input or module.

Keep the unchanged parents and the matched Rank reference in view. This tests the effect of **longer training before a fixed amount of additional practice**. It does not isolate additional examples from additional optimizer steps. The last stage is equally long in both cases. The original Mixed family started from independently trained parents, so only the new Short Mixed is the matched comparison here.

## Test the combination

Use eight starts per block beginning at 1070000 + 8b. Each network uses all readings and issues a continuous command every 40 ms. Rank uses its existing budget and clock. Measure the seven primary bodies equally across both delays, the four additional bodies, all 21 [protected outcomes](confirmation.md), failures and the consequence of an unannounced reversal. For the latter, replay the identical initial history against a copy that keeps receiving feedback from the earlier goal. Both copies are judged on the new goal. Keep every seed paired.

The three primary questions are whether Long Mixed improves ordinary reward over Short Mixed, whether it improves reversal reward over Long Visible, and whether it improves ordinary reward over Rank. Report all three together with the existing two-sided 95% paired block intervals, one-sided exact sign tests and Holm correction. A pass requires at least ten positive blocks, a positive lower bound and adjusted p below 0.05. Show the effect on the other outcome for each comparison. Also show the interaction between training duration and goal variation for both outcomes. Treat interactions, all other changes and the [second simulator](duration-transfer-design.md) as descriptive.

We nominate only **Long Mixed, seed 1240**, before seeing it. Compare that exact file and its Long parent with the installed Mixed, Rank and Fit 460 on [separate starts](duration-fixed-design.md). A recommendation needs both the existing across-training checks against Rank and the fixed-file checks against both references. Report regressions and uncertainty even when a check passes. A change to the live default is outside this experiment.

[Results](duration.md) · [Code](../../lab/continual/loop/duration.py) · [How to run the experiment](reproduce.md)

# Can more practice with hidden changes repair the remaining loss?

Recorded on 23 December at 22:44 UTC. We inspected the [first fixed-file measurements](duration-fixed.md) while their replay was in progress. Long Mixed improved ordinary reward over the installed Mixed on all twelve groups of starts. Its mean after a reversal was 0.4772 against Rank's 0.5191. It lost ten of twelve groups, which triggers the original veto. We also knew the first independent duration block and all the earlier [goal comparisons](utility-design.md). No training for this follow-up had begun.

## What changes?

Go back to the existing Changing curriculum. Hidden changes in 60% of lives helped most with reversals in the first goal study, at a cost on ordinary and external tasks. Does the extra practice before this stage leave enough ordinary control to keep both skills? The network and the evaluation rules stay fixed. This is a follow-up prompted by the earlier result, so it gets new starts and a separate report.

Use the twelve paired original and longer parents from the [duration comparison](duration-design.md). Keep their exact Mixed continuations and add two files per training seed using the Changing variant from the [original experiment](utility-design.md). All four continuations share stream 1060000 + b, 3,072 updates, 64 lives per batch and 80 packets per life. b is the index of the seed in 1240–1251. The eligibility test uses the same uniform draw, now compared to 0.6 instead of 0.2. The offset vectors, timing, layout sequence and initial physical worlds are unchanged at a fixed duration. Individual trajectories can diverge from the point the motors or rewards differ.

## What counts as improvement?

Retain the two unmodified parents, both versions of Mixed, both versions of Changing and the matched Rank reference. Run all measurements from the [duration comparison](duration-design.md), starting at 1100000 + 8b and using eight starts. Use the same twelve-block analysis of paired differences. In one family, test four improvements for Long Changing.

1. Ordinary reward over Short Changing, isolating the longer parent.
2. Reward after reversal over Long Mixed, isolating the more frequent changes.
3. Ordinary reward over Rank.
4. Reward after reversal over Rank.

Report all four contrasts, paired 95% resampling intervals, one-sided exact sign tests and Holm correction. Require a positive lower bound, at least ten positive blocks and adjusted p below 0.05 for each claim. Report the other outcomes, differences between the two curricula at each duration and their interaction as descriptive checks. Include [independent external tasks](frequency-transfer-design.md) on new starts. Neither the earlier comparison nor its failed checks are replaced.

Nominate only Long Changing, seed 1240. Check the [exact viewer files](frequency-fixed-design.md) separately, including the actual earlier Changing file, Long Mixed and both established references. Keep the 21 protected outcomes and failure-count vetoes for both the cohort and the nominated file. Show losses even when a threshold passes. No changes to the default or the deployment interface.

[Results](frequency.md) · [Code](../../lab/continual/loop/duration.py) · [Reproduction](reproduce.md)

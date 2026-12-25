# Is the physics advantage just more experience?

Recorded 23 December after the [online replication](online-design.md) and original [external comparison](external-design.md), before training this additional condition. The physics-first comparison before online practice already included a [matched update count](pretraining-design.md). After online practice, Physics had 2,048 more training updates than Direct. We now compare all three starting points after giving them the same final practice.

| Starting file | Physics prediction | Goal updates | Online updates | Total |
| --- | ---: | ---: | ---: | ---: |
| Direct | 0 | 6,144 | 3,072 | 9,216 |
| Equal | 2,048 | 4,096 | 3,072 | 9,216 |
| Physics | 2,048 | 6,144 | 3,072 | 11,264 |

In each of the twelve original training blocks use the 6,144-update physics-first snapshot already frozen in the archive. Keep the entire 3,072-update online schedule, initial optimizer, experience seeds, cell and loss fixed. Equal and Direct see the same number of generated lives. Their training objectives and action histories differ. The physics stage costs extra network calls per transition. The Equal snapshot was taken before the end of cosine learning-rate decay. The experiment controls the number of updates and lives. It does not isolate a unique gradient mechanism or equalize training time.

Evaluate every 40 ms on both motor delays. Reuse the original 420000 series of project starts so that each Direct and Physics trajectory has a paired Equal trajectory. Require exact policy identity and verify all native rewards against a second evaluation. Keep primary and extra bodies separate. For held-out physics, use the [crossed comparison](crossed-design.md). Compare Equal minus Direct and Physics minus Equal. Show intervals and the number of positive training blocks. These follow-ups reuse parents and already examined outcomes. They remain descriptive. The original qualification criteria and deployed controller stay unchanged.

## Reproduction

Run `"$gpu" -m lab.continual.loop.equal --train --resume` in a checkout with the original physics files and an empty equal directory. Use `"$py" -m lab.continual.loop.equal --evaluate --resume --jobs 6` to create the project trials, then `"$py" -m lab.continual.loop.equal --replay --jobs 6` to verify all of them. The external test uses the [same optional environment](external-design.md) and the crossed trial command.

[Project results](scaling.md) · [Transfer results](external.md)

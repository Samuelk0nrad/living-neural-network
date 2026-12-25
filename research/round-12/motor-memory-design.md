# Does time in a stable body make a wiring change harder?

[Practice design](coverage-design.md) · [Earlier checks](../../lab/continual/loop/guards.py) · [Rover histories](rover-history-design.md)

A collaborator examined the first six matched blocks of the existing physical practice trials. On the tracker the difference between unchanged wiring and a silent reversal looked larger after Continuous than after Clear. The same group of simulated worlds continues for four windows in both. Clear resets the neural state at the practice window boundaries. Continuous carries it. At evaluation every controller keeps its state. We will check the code for any additional differences before interpreting this as a test of what the network remembers.

## One replication before measuring the remaining six fits

The first six fits, 1240–1245, are discovery data. The six remaining trial files, 1246–1251, have not been collected at registration. Use each remaining training fit once with its own eight starts on the tracker. Use the existing switch trials and keep the original training and evaluation schedules.

For each controller take mean reward with unchanged motors minus reward with both signs reversed at 10 seconds, during seconds 10–12. For each fit take the paired difference in that cost, Continuous minus Clear, averaged over that fit's eight starts. Test the prediction of a higher cost after Continuous with one one-sided exact sign test at .05, dropping exact ties. With six nonzero differences this requires six positives. Show the difference in steady reward and the difference in reversed reward separately. A bigger cost alone can reflect a better score without the switch. Replication here concerns the measured cost, not a particular neural explanation.

Report both halves separately and all twelve together. Show the same quantities for the full ten seconds following the reversal, all three switch bodies, other continuations and the additional physical panels as descriptive diagnostics. These panels can reuse training fits. Do not pool them as independent replications. Intervals resample whole paired training blocks and are especially approximate for six blocks. The existing 21 checks already use the pooled scores for switched and unchanged wiring. This analysis separates the individual bodies and measures the paired cost directly. It changes no original test, deployment rule or sealed comparison.

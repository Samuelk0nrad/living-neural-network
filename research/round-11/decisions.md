# Better alternatives can still lead to worse decisions

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

**All three methods raised the best available return on the main bodies. Only refinement had a positive average change in the chosen command, and its uncertainty spans zero.** The reaching arm lost under all three methods. The pattern changed on the four transfer bodies.

Each method saw the exact same physical state, 16-row feedback record, command history and predictor. Rank drove the actual path. At decisions 9, 32, 33, 64, 65, 128, 129 and 224 we froze every choice, evaluated the union of commands in private simulator copies and checked that the original physical outcome reproduced. All 2,112 underlying visits match the mean, early and late rewards and failure counts of the independent Rank driver.

## On the same histories

The first two changes compare the best and selected rewards with Rank on 10,752 main decisions. Transfer is the selected change on 6,144 additional decisions. Intervals and wins use the 12 fitted blocks. Extra is the fraction of choices outside the shared probes. Limit counts coordinates at or above 99% of maximum absolute strength in the additional proposals. Distinct counts unique commands per menu. Repetitions still consume forecasts.

| Method | Best | Picked | 95% interval | Wins | Transfer | Extra | Limit | Distinct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | +0.000000 | +0.000000 | [+0.000000, +0.000000] | 0/12 | +0.000000 | 57.6% | 0.4% | 20.00 |
| Direct | +0.005970 | −0.001197 | [−0.001963, −0.000530] | 1/12 | +0.000203 | 66.3% | 64.1% | 20.00 |
| Refinement | +0.003032 | +0.000225 | [−0.000378, +0.000840] | 7/12 | +0.000305 | 78.9% | 2.1% | 20.00 |
| Hybrid | +0.002759 | −0.000958 | [−0.001722, −0.000231] | 2/12 | +0.000114 | 63.6% | 58.3% | 20.00 |
| Uniform draws | +0.001666 | −0.000472 | [−0.000933, −0.000066] | 3/12 | +0.000157 | 64.8% | 1.0% | 20.00 |
| Full strength | +0.005420 | −0.002133 | [−0.002892, −0.001441] | 0/12 | +0.000112 | 62.9% | 100.0% | 13.19 |
| Direct alone | +0.004750 | −0.002091 | [−0.002902, −0.001245] | 1/12 | +0.000015 | 87.3% | 63.8% | 20.00 |
| Direct without history | +0.005976 | −0.001945 | [−0.002602, −0.001319] | 0/12 | +0.000186 | 66.3% | 81.9% | 20.00 |
| Hybrid without history | +0.004317 | −0.001441 | [−0.002256, −0.000642] | 1/12 | +0.000130 | 70.8% | 74.7% | 20.00 |

For Rank, both deltas are zero by definition. Direct alone retains only zero. The static hybrid still reads probe forecasts that depend on the predictor’s history. Drop-history training changes the generator, leaving Rank intact.

## Which bodies explain the gap?

| Body | Direct best | Picked | Refine best | Picked | Hybrid best | Picked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.006808 | +0.001752 | +0.003630 | +0.001805 | +0.003735 | +0.001628 |
| Reaching arm | +0.014809 | −0.007143 | +0.007036 | −0.003338 | +0.006261 | −0.007011 |
| Drone | +0.001978 | −0.001162 | −0.000201 | −0.000055 | +0.000224 | −0.000114 |
| Cart and pole | +0.003525 | −0.001326 | +0.000333 | −0.000714 | +0.001150 | +0.000180 |
| Tracker | +0.008097 | +0.000067 | +0.006836 | +0.003644 | +0.004340 | −0.001135 |
| Quadcopter | +0.000614 | +0.000144 | +0.000178 | −0.000006 | +0.000185 | +0.000212 |
| Rover | +0.005959 | −0.000715 | +0.003414 | +0.000240 | +0.003416 | −0.000462 |
| Tilting tray | +0.001018 | −0.000030 | +0.000089 | +0.000004 | +0.000674 | +0.000049 |
| Overhead crane | +0.000103 | +0.000001 | +0.000017 | +0.000000 | +0.000064 | −0.000001 |
| Connected tanks | +0.004823 | +0.000791 | +0.002170 | +0.001152 | +0.002174 | +0.000316 |
| Wheel | +0.002003 | +0.000051 | +0.000507 | +0.000062 | +0.000918 | +0.000092 |

## What happened when we added commands?

The comparison below starts with Rank’s winner from the first nine probes. We compare that same command with the actual winner after scoring the final menu. Rank gain is a difference of **relative ranking scores** on the final menu. It need not equal a calibrated reward change. Measured gain is the true 160 ms reward difference. Extra only averages that difference when an added command won. Power is the selected command’s mean squared coordinate. Failure counts the fraction of selected two-interval branches with a reset.

| Method | Rank gain | Measured gain | Extra only | Power | Failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.002480 | +0.001786 | +0.002965 | 0.374523 | 3.80% |
| Direct | 0.005592 | +0.000589 | +0.000873 | 0.662186 | 3.92% |
| Refinement | 0.004799 | +0.002011 | +0.002569 | 0.489983 | 3.90% |
| Hybrid | 0.004996 | +0.000829 | +0.001338 | 0.616624 | 3.91% |
| Uniform draws | 0.003299 | +0.001315 | +0.001985 | 0.416336 | 3.79% |
| Full strength | 0.005833 | −0.000347 | −0.000469 | 0.709313 | 3.92% |
| Direct without history | 0.005882 | −0.000158 | −0.000213 | 0.696992 | 3.92% |
| Hybrid without history | 0.005880 | +0.000345 | +0.000587 | 0.696937 | 3.88% |

Direct alone has a different starting set and is excluded from that calculation. The high-power controls show that forcing all commands to the limits can expand the best available reward and still hurt the chosen command. Independent steering in [the driving test](driving.md) measures the consequences of repeating the choice.

[Decision arrays](data/paired.npz) · [Selection follow-up](selection.md) · [Generation experiments](nominations.md)

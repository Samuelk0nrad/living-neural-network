# Does older memory help the next twenty seconds?

[Intervention design](history-design.md) · [Uninterrupted visits](lifetime-design.md) · [Reproduction](reproduce.md)

We take the same body at the same instant, preserve the pending command, feedback, previous packet and both random streams, then change the recurrent tensor once. Full keeps it. Recent rebuilds it with the last 2.56 seconds of actual inputs and commands. Empty clears it. We let all three act freely from there.

The first Recent comparison reconstructs from birth. It must exactly reproduce Full. Older information can still enter through recent motor commands and observations. Within a model all three copies start together. The two widths can reach different physical states.

Every age uses the same eight blocks. Intervals describe paired differences across those blocks. They are exploratory and do not provide independent confirmation. The outcome covers the next 20 seconds, excluding the earlier history. Crashes are new events in that period.

## Seven main bodies

### Longer

| Age at fork | Full | Empty | Recent | Empty − Full [95% interval] | Recent − Full [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | 0.31637 | 0.30499 | 0.31637 | -0.01138 [-0.02481, -0.00049] | 0.00000 [0.00000, 0.00000] |
| 20 s | 0.29452 | 0.29211 | 0.29466 | -0.00241 [-0.01182, 0.00773] | 0.00014 [-0.01416, 0.01669] |
| 163.84 s | 0.27109 | 0.30174 | 0.28141 | 0.03064 [0.01318, 0.05204] | 0.01032 [-0.01118, 0.03703] |
| 327.68 s | 0.26648 | 0.30144 | 0.28118 | 0.03497 [0.01598, 0.05381] | 0.01470 [0.00231, 0.02854] |

| Age at fork | Change | First 2.56 s Δ | Last 10 s Δ | Requests Δ | Crashes Δ | 20 s wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | Empty | -0.04357 | -0.00673 | -0.00085 | -0.04018 | 2/8 |
| 2.56 s | Recent | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0/8 |
| 20 s | Empty | -0.02735 | -0.00557 | -0.00217 | 0.12835 | 3/8 |
| 20 s | Recent | -0.00643 | -0.00016 | -0.00012 | 0.02455 | 2/8 |
| 163.84 s | Empty | -0.00257 | 0.03367 | -0.00301 | -0.05246 | 7/8 |
| 163.84 s | Recent | -0.00164 | 0.01305 | -0.00158 | 0.00558 | 4/8 |
| 327.68 s | Empty | -0.02206 | 0.04974 | -0.00333 | -0.07478 | 7/8 |
| 327.68 s | Recent | -0.01758 | 0.02184 | -0.00180 | -0.04353 | 7/8 |

### Wider + longer

| Age at fork | Full | Empty | Recent | Empty − Full [95% interval] | Recent − Full [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | 0.26449 | 0.22719 | 0.26449 | -0.03730 [-0.06837, -0.00678] | 0.00000 [0.00000, 0.00000] |
| 20 s | 0.19335 | 0.22990 | 0.21269 | 0.03654 [0.02359, 0.04944] | 0.01934 [-0.00052, 0.03710] |
| 163.84 s | 0.12487 | 0.21795 | 0.21738 | 0.09308 [0.05965, 0.12453] | 0.09251 [0.05344, 0.12958] |
| 327.68 s | 0.12113 | 0.21920 | 0.21351 | 0.09807 [0.06285, 0.12782] | 0.09238 [0.06084, 0.11410] |

| Age at fork | Change | First 2.56 s Δ | Last 10 s Δ | Requests Δ | Crashes Δ | 20 s wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | Empty | -0.07890 | -0.03472 | 0.03690 | -0.11830 | 1/8 |
| 2.56 s | Recent | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0/8 |
| 20 s | Empty | -0.00815 | 0.02561 | 0.11308 | -0.04018 | 8/8 |
| 20 s | Recent | 0.00756 | 0.01005 | 0.07371 | -0.03906 | 6/8 |
| 163.84 s | Empty | 0.02823 | 0.08353 | 0.11838 | -0.10379 | 8/8 |
| 163.84 s | Recent | 0.05789 | 0.08207 | 0.08317 | -0.08929 | 7/8 |
| 327.68 s | Empty | 0.02124 | 0.10475 | 0.11725 | -0.12165 | 7/8 |
| 327.68 s | Recent | 0.05505 | 0.08725 | 0.08142 | -0.13616 | 7/8 |

## Four additional bodies

### Longer

| Age at fork | Full | Empty | Recent | Empty − Full [95% interval] | Recent − Full [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | 0.03025 | -0.03088 | 0.03025 | -0.06113 [-0.08363, -0.03830] | 0.00000 [0.00000, 0.00000] |
| 20 s | -0.05990 | -0.07523 | -0.08684 | -0.01532 [-0.04409, 0.01388] | -0.02694 [-0.04778, -0.00444] |
| 163.84 s | -0.13457 | -0.11804 | -0.11908 | 0.01654 [-0.01597, 0.05701] | 0.01549 [-0.00369, 0.03440] |
| 327.68 s | -0.17604 | -0.13589 | -0.15132 | 0.04015 [0.00807, 0.07294] | 0.02471 [0.00073, 0.05317] |

| Age at fork | Change | First 2.56 s Δ | Last 10 s Δ | Requests Δ | Crashes Δ | 20 s wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | Empty | -0.07224 | -0.02762 | 0.00060 | 0.00000 | 0/8 |
| 2.56 s | Recent | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0/8 |
| 20 s | Empty | -0.02586 | -0.02364 | 0.00213 | 0.00000 | 3/8 |
| 20 s | Recent | 0.00287 | -0.03182 | 0.00154 | 0.00000 | 1/8 |
| 163.84 s | Empty | -0.00423 | 0.00680 | 0.00117 | 0.00000 | 4/8 |
| 163.84 s | Recent | 0.02226 | -0.00143 | 0.00144 | 0.00000 | 5/8 |
| 327.68 s | Empty | 0.02094 | 0.04590 | 0.00067 | 0.00000 | 6/8 |
| 327.68 s | Recent | 0.03499 | 0.01977 | 0.00120 | 0.00000 | 7/8 |

### Wider + longer

| Age at fork | Full | Empty | Recent | Empty − Full [95% interval] | Recent − Full [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | 0.06287 | -0.12489 | 0.06287 | -0.18775 [-0.22951, -0.14690] | 0.00000 [0.00000, 0.00000] |
| 20 s | -0.03105 | -0.10177 | -0.09393 | -0.07072 [-0.12874, -0.01473] | -0.06288 [-0.10475, -0.00742] |
| 163.84 s | -0.18262 | -0.08976 | -0.12869 | 0.09286 [0.02537, 0.16624] | 0.05393 [0.00382, 0.10926] |
| 327.68 s | -0.22567 | -0.11087 | -0.14246 | 0.11479 [0.03168, 0.21023] | 0.08320 [0.02884, 0.13775] |

| Age at fork | Change | First 2.56 s Δ | Last 10 s Δ | Requests Δ | Crashes Δ | 20 s wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.56 s | Empty | -0.08078 | -0.22420 | 0.07923 | 0.00000 | 0/8 |
| 2.56 s | Recent | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0/8 |
| 20 s | Empty | -0.00181 | -0.11692 | 0.16075 | 0.00000 | 2/8 |
| 20 s | Recent | -0.00495 | -0.09656 | 0.12536 | 0.00000 | 1/8 |
| 163.84 s | Empty | 0.06032 | 0.08169 | 0.14993 | 0.00000 | 5/8 |
| 163.84 s | Recent | 0.04664 | 0.04674 | 0.14289 | 0.00000 | 6/8 |
| 327.68 s | Empty | 0.07045 | 0.08776 | 0.14884 | 0.00000 | 6/8 |
| 327.68 s | Recent | 0.05956 | 0.07015 | 0.13588 | 0.00000 | 7/8 |

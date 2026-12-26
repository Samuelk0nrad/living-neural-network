# What remains after the evidence agrees?

[Locked prediction](state-distance-design.md) · [Autonomous reward](motor-memory.md) · [State erasure](wiring-reset.md)

**The prediction did not pass.** Continuous had a higher distance ratio than Clear in 4 of five new runs on the tracker. We required all five. The one-sided sign probability was 0.18750. We use known starts and a different parent drive for each training run.

The two copies receive opposite command histories through the command issued at 9.96 seconds. They then receive the same evidence, including the same last command from packet 251. Each ratio divides the mean distance at 14–16 seconds by the distance at 9–10 seconds. A larger ratio means a bigger remaining difference relative to its own baseline. This is a measurement of state, not reward or information content.

| Training run | Continuous | Clear | Difference | Difference before rounding |
| --- | ---: | ---: | ---: | ---: |
| 1247 | 0.627856 | 0.434135 | 0.193721 | 0.193722 |
| 1248 | 0.485003 | 0.514844 | -0.029841 | -0.029838 |
| 1249 | 0.791585 | 0.526116 | 0.265469 | 0.265466 |
| 1250 | 0.757294 | 0.479334 | 0.277959 | 0.277960 |
| 1251 | 0.885561 | 0.567528 | 0.318032 | 0.318032 |

The locked calculation rounds each packet mean to five decimals first. The last column checks the same formula without rounding. The identical-history control required zero difference in state and commands on every replay.

## Seven runs used to choose the measure

### Tracker

| Controller | Distance before | Distance later | Mean ratio | Mean command gap later |
| --- | ---: | ---: | ---: | ---: |
| Long Changing | 0.470317 | 0.205616 | 0.437607 | 0.446211 |
| Familiar | 0.485345 | 0.221513 | 0.455332 | 0.396060 |
| Fresh | 0.524306 | 0.286722 | 0.547270 | 0.532261 |
| Continuous | 0.564508 | 0.415948 | 0.736746 | 0.648916 |
| Clear | 0.514698 | 0.300314 | 0.582279 | 0.541255 |
| Lag | 0.558538 | 0.422494 | 0.756076 | 0.721966 |
| Focus | 0.560581 | 0.527777 | 0.941652 | 0.947200 |

### Polar

| Controller | Distance before | Distance later | Mean ratio | Mean command gap later |
| --- | ---: | ---: | ---: | ---: |
| Long Changing | 0.496745 | 0.210234 | 0.418355 | 0.421999 |
| Familiar | 0.508410 | 0.235951 | 0.460980 | 0.408458 |
| Fresh | 0.561205 | 0.293031 | 0.509604 | 0.432124 |
| Continuous | 0.630061 | 0.447147 | 0.706413 | 0.715791 |
| Clear | 0.557227 | 0.304589 | 0.544692 | 0.490100 |
| Lag | 0.618901 | 0.467050 | 0.755239 | 0.744197 |
| Focus | 0.589907 | 0.543325 | 0.920983 | 0.821175 |

## Five subsequent runs

### Tracker

| Controller | Distance before | Distance later | Mean ratio | Mean command gap later |
| --- | ---: | ---: | ---: | ---: |
| Long Changing | 0.509667 | 0.214453 | 0.418721 | 0.452579 |
| Familiar | 0.539803 | 0.236419 | 0.436549 | 0.470153 |
| Fresh | 0.563186 | 0.292582 | 0.522046 | 0.460904 |
| Continuous | 0.587706 | 0.420080 | 0.709460 | 0.631174 |
| Clear | 0.542057 | 0.272617 | 0.504392 | 0.485982 |
| Lag | 0.580018 | 0.403707 | 0.693291 | 0.729872 |
| Focus | 0.605152 | 0.571312 | 0.943440 | 0.912189 |

### Polar

| Controller | Distance before | Distance later | Mean ratio | Mean command gap later |
| --- | ---: | ---: | ---: | ---: |
| Long Changing | 0.556804 | 0.238937 | 0.429083 | 0.510228 |
| Familiar | 0.565619 | 0.235167 | 0.414890 | 0.407423 |
| Fresh | 0.630767 | 0.257626 | 0.414776 | 0.383630 |
| Continuous | 0.674598 | 0.485467 | 0.718936 | 0.745688 |
| Clear | 0.575215 | 0.278566 | 0.484795 | 0.403865 |
| Lag | 0.654994 | 0.471842 | 0.717895 | 0.772112 |
| Focus | 0.622463 | 0.579899 | 0.931621 | 0.944782 |

Ratios are computed per training run before averaging. A small initial difference can produce a large ratio. The command gap is the mean absolute difference between proposals at 14–16 seconds. Only the parent drove. Replayed proposals cannot affect the world or supply an autonomous score.

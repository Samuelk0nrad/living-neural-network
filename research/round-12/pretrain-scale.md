# Does longer physics pretraining improve local control?

[Registered design](pretrain-scale-design.md) · [Scaling study](scaling.md) · [Round 12](README.md)

**The comparison did not pass the registered criteria.** On the seven main bodies, mean 20-second reward changed from 0.2509 to 0.2309. The paired gain was -0.01992 [-0.03839, -0.00105] with a 95% interval. 2/8 fits improved. Total failures increased for Raw drone, Cartpole, Quad.

The rule required at least seven positive fits, a mean gain of at least 0.01, a positive lower interval limit and no increase in total failures on any tracked body. The interval resamples the eight paired training fits 20,000 times. All differences subtract Short from Long.

## Equal goal and online practice

Both width-128 models received 6,144 goal updates and 3,072 online updates after physics. Each pair shared eight fresh starts and both motor delays. Each controller used every 40 ms packet.

| Policy | Mean | 0 ms | 40 ms | First ≈5 s | Last 10 s | Four more bodies | Calls per 80 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 updates | 0.2509 | 0.2582 | 0.2436 | 0.1708 | 0.2828 | 0.0196 | 2.0000 |
| 8,192 updates | 0.2309 | 0.2367 | 0.2252 | 0.1589 | 0.2525 | 0.0121 | 2.0000 |

| Fit | Short | Long | Gain on seven bodies |
| --- | ---: | ---: | ---: |
| 1240 | 0.23681 | 0.25876 | 0.02194 |
| 1241 | 0.31677 | 0.26949 | -0.04727 |
| 1242 | 0.20556 | 0.19634 | -0.00923 |
| 1243 | 0.23092 | 0.17554 | -0.05538 |
| 1244 | 0.22042 | 0.23430 | 0.01388 |
| 1245 | 0.27469 | 0.23756 | -0.03713 |
| 1246 | 0.27402 | 0.23438 | -0.03964 |
| 1247 | 0.24776 | 0.24120 | -0.00656 |

## Failures by body

| Body | Short 0 / 40 ms | Long 0 / 40 ms | Short total | Long total | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw drone | 688 / 739 | 718 / 750 | 1427 | 1468 | 41 |
| Cartpole | 314 / 298 | 332 / 308 | 612 | 640 | 28 |
| Quad | 567 / 600 | 602 / 622 | 1167 | 1224 | 57 |

## Reward by motor delay

The mean gain across the four additional bodies was -0.00756.

| Body | Short 0 ms | Long 0 ms | Gain 0 ms | Short 40 ms | Long 40 ms | Gain 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven main | 0.2582 | 0.2367 | -0.0215 | 0.2436 | 0.2252 | -0.0184 |
| Four additional | 0.0457 | 0.0590 | 0.0133 | -0.0064 | -0.0348 | -0.0284 |
| Polar | 0.7961 | 0.7609 | -0.0351 | 0.7324 | 0.7203 | -0.0122 |
| Arm | 0.3198 | 0.3042 | -0.0156 | 0.2940 | 0.2507 | -0.0433 |
| Raw drone | -0.7950 | -0.8148 | -0.0198 | -0.8298 | -0.8207 | 0.0091 |
| Cartpole | 0.4684 | 0.4419 | -0.0265 | 0.4826 | 0.4682 | -0.0143 |
| Tracker | 0.8507 | 0.8550 | 0.0043 | 0.8466 | 0.8407 | -0.0059 |
| Quad | -0.4624 | -0.4857 | -0.0233 | -0.4777 | -0.5107 | -0.0331 |
| Rover | 0.6297 | 0.5954 | -0.0343 | 0.6568 | 0.6278 | -0.0290 |
| Tray | 0.5447 | 0.6466 | 0.1020 | 0.3388 | 0.3510 | 0.0122 |
| Crane | -0.6681 | -0.6900 | -0.0219 | -0.7027 | -0.7833 | -0.0806 |
| Tanks | 0.8150 | 0.7791 | -0.0360 | 0.8041 | 0.7804 | -0.0237 |
| Wheel | -0.5087 | -0.4997 | 0.0089 | -0.4660 | -0.4874 | -0.0214 |

The secondary comparisons are descriptive. A longer physics schedule changes the number of examples, optimizer steps and learning-rate decay together. These visits do not select a controller for deployment.
